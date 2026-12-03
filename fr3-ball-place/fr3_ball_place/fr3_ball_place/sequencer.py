"""ball_place_sequencer: picks the ball and puts it on the support, through fr3_twin_commander.

Services (namespace ~ = /ball_place):
  ~/check  std_srvs/Trigger  plan the whole sequence from the robot's current pose and the latest
                             steady detection; nothing is sent to the commander
  ~/run    std_srvs/Trigger  plan, then send it step by step: goal -> commander plan -> execute
  ~/home   std_srvs/Trigger  from wherever the arm is: straight up, then the ready pose
  ~/stop   std_srvs/Trigger  stop the sequence and the commander (it brakes and disarms)
  ~/status std_msgs/String   JSON {"state", "step", "steps", "message"} (out, transient local)

Every step goes to the commander as a joint goal (~/goal), so its checks apply again and the
twin shows the robot moving. The RealSense detection is taken once, when the run starts (during
the run the arm hides the objects from it). Then, if the wrist camera is available (its image,
camera_info and TF fr3_link8 -> wrist_camera_optical_frame), the arm hovers with it aimed at the
support and at the ball, refines both positions from close up (wrist.py) and re-plans the rest of
the sequence. Without a usable wrist image the RealSense positions are kept (logged).

The commander decides whether anything moves: in a dry run it answers "DRY RUN" and the robot
stays still, so ~/run then only checks (like ~/check). With a commander that can move the robot,
~/run refuses unless this node was started with allow_motion:=true.
"""

from __future__ import annotations

import json
import os
import threading
import time

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger
from tf2_ros import Buffer, TransformListener

from fr3_twin_commander.kinematics import ARM_JOINTS, FINGER_JOINT

from . import wrist
from .detect import quat_matrix
from .task import OPEN, BallPlaceTask, load_model

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
# Where the arm must end each step (the arm controller leaves ~0.01 rad that fades as it settles).
SETTLED = 0.005          # rad: settled; no wait beyond this
SETTLE_TIME = 1.5        # s to wait for it
TCP_TOLERANCE = 0.005    # m: a farther TCP stops the run (the gripper has ~1 cm of slack around the ball)
JOINT_TOLERANCE = 0.05   # rad: any joint farther stops the run


class Stopped(Exception):
    pass


class Sequencer(Node):
    def __init__(self):
        super().__init__("ball_place")
        p = self.declare_parameter
        self.ns = p("commander", "/twin_commander").value
        self.allow_motion = p("allow_motion", False).value
        self.detection_timeout = p("detection_timeout", 1.0).value
        self.check_grasp = p("check_grasp", True).value  # false for mock_robot, whose gripper closes on nothing
        share = get_package_share_directory("fr3_twin_commander")
        self.model, pairs = load_model(os.path.join(share, "urdf", "fr3.urdf"), os.path.join(share, "urdf", "fr3.srdf"))
        self.task = BallPlaceTask(self.model, pairs)
        group = ReentrantCallbackGroup()
        # Wrist camera (refinement before the grasp); look:=false skips it.
        self.use_wrist = p("look", True).value
        self.wrist_frame = p("wrist_frame", "wrist_camera_optical_frame").value
        self.wrist_img, self.wrist_K, self.wrist_D = None, None, None
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.create_subscription(CompressedImage, p("wrist_topic", "/wrist_camera/image_raw/compressed").value,
                                 self._on_wrist, qos_profile_sensor_data, callback_group=group)
        self.create_subscription(CameraInfo, p("wrist_info_topic", "/wrist_camera/camera_info").value,
                                 self._on_wrist_info, 10, callback_group=group)
        self.objects = None  # the positions the run uses (RealSense, then refined)
        self.cstatus, self.cstatus_time, self.states = None, 0.0, []
        self.detections, self.det_time = None, 0.0
        self.create_subscription(String, f"{self.ns}/status", self._on_cstatus, LATCHED, callback_group=group)
        self.create_subscription(String, "/ball_place/detections", self._on_det, 10, callback_group=group)
        self.goal_pub = self.create_publisher(JointState, f"{self.ns}/goal", 1)
        self.cli = {name: self.create_client(t, f"{self.ns}/{name}", callback_group=group)
                    for name, t in (("arm", SetBool), ("execute", Trigger), ("stop", Trigger), ("mode/twin", Trigger))}
        self.status_pub = self.create_publisher(String, "~/status", LATCHED)
        self.create_service(Trigger, "~/check", self._on_check, callback_group=group)
        self.create_service(Trigger, "~/run", self._on_run, callback_group=group)
        self.create_service(Trigger, "~/home", self._on_home, callback_group=group)
        self.create_service(Trigger, "~/stop", self._on_stop, callback_group=group)
        self.state, self.step, self.steps, self.message = "idle", "", 0, "ready"
        self.thread, self.stop_flag = None, threading.Event()
        self._publish()

    # ------------------------------------------------------------------ inputs
    def _on_cstatus(self, msg):
        self.cstatus, self.cstatus_time = json.loads(msg.data), time.monotonic()
        self.states.append(self.cstatus.get("state"))
        del self.states[:-50]

    def _on_det(self, msg):
        self.detections, self.det_time = json.loads(msg.data), time.monotonic()

    def _on_wrist(self, msg):
        self.wrist_img = msg

    def _on_wrist_info(self, msg):
        self.wrist_K, self.wrist_D = np.array(msg.k, float).reshape(3, 3), np.array(msg.d, float)

    def _wrist_ready(self) -> str:
        """Set up the wrist camera for look steps: "" when usable, else why not."""
        if not self.use_wrist:
            return "look:=false"
        if self.wrist_K is None:
            return "no wrist camera_info (is fr3_cameras running?)"
        if self.task.tcp_T_cam is None:
            try:
                t = self.tf.lookup_transform("fr3_link8", self.wrist_frame, rclpy.time.Time()).transform
            except Exception as e:  # noqa: BLE001
                return f"no TF fr3_link8 -> {self.wrist_frame}: {e}"
            T = np.eye(4)
            T[:3, :3] = quat_matrix([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])
            T[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
            self.task.set_wrist_camera(T)
        return ""

    def _publish(self, message: str | None = None, warn: bool = False):
        if message is not None:
            self.message = message
            # rclpy fixes the severity per call site, so warnings and infos need separate calls.
            if warn:
                self.get_logger().warning(message)
            else:
                self.get_logger().info(message)
        self.status_pub.publish(String(data=json.dumps(
            {"state": self.state, "step": self.step, "steps": self.steps, "message": self.message})))

    # ------------------------------------------------------------------ planning
    def _plan(self):
        """(steps, "") or ([], why)."""
        st = self.cstatus
        if st is None or time.monotonic() - self.cstatus_time > 2.0:
            return [], f"no status from {self.ns} (is fr3twin running?)"
        age = st.get("robot_state_age")
        if st.get("robot_q") is None or age is None or age > 0.5:
            return [], "no fresh robot joint states"
        det = self.detections
        if det is None or time.monotonic() - self.det_time > self.detection_timeout:
            return [], "no detections (is ball_place_detector running, and are the cameras on?)"
        for name in ("ball", "support"):
            if not det.get(name):
                return [], f"no {name} in view"
            if not det[name]["steady"]:
                return [], f"{name} detection not steady yet"
        b, s = det["ball"], det["support"]
        finger = st.get("finger") if st.get("finger") is not None else 0.04
        no_wrist = self._wrist_ready()
        if no_wrist:
            self.get_logger().warning(f"no wrist-camera refinement ({no_wrist}): using the RealSense positions")
        self.objects = {"ball": np.array(b["centre"]), "ball_r": b["radius"],
                        "support": np.array(s["top"]), "support_r": s["radius"], "support_h": s["height"]}
        return self.task.plan(np.array(st["robot_q"]), finger, b["centre"], b["radius"], s["top"], s["radius"], s["height"],
                              look=not no_wrist)

    def _on_check(self, req, res):
        if self.state == "running":
            res.success, res.message = False, "a run is in progress"
            return res
        steps, why = self._plan()
        res.success = bool(steps)
        res.message = (f"{len(steps)} steps, {sum(s.duration for s in steps):.0f} s of motion: "
                       + ", ".join(s.name for s in steps)) if steps else f"cannot plan: {why}"
        self._publish(res.message, warn=not steps)
        return res

    # ------------------------------------------------------------------ run
    def _on_run(self, req, res):
        return self._start(res, self._plan, "done: the ball is on the support, the robot is home")

    def _on_home(self, req, res):
        def plan():
            st = self.cstatus
            if st is None or st.get("robot_q") is None:
                return [], f"no robot joints from {self.ns}"
            finger = st.get("finger") if st.get("finger") is not None else 0.04
            return self.task.plan_home(np.array(st["robot_q"]), finger)
        return self._start(res, plan, "done: the robot is home")

    def _start(self, res, plan, done_message: str):
        if self.state == "running":
            res.success, res.message = False, "already running"
            return res
        st = self.cstatus or {}
        if st.get("dry_run") is False and not self.allow_motion:
            res.success, res.message = False, ("the commander can move the robot: start this node with "
                                               "allow_motion:=true to let the demo run it")
            self._publish(res.message, warn=True)
            return res
        steps, why = plan()
        if not steps:
            res.success, res.message = why == "already home", why if why == "already home" else f"cannot plan: {why}"
            self._publish(res.message, warn=not res.success)
            return res
        self.stop_flag.clear()
        self.state, self.steps, self.step = "running", len(steps), ""
        self.thread = threading.Thread(target=self._run, args=(steps, bool(st.get("dry_run")), done_message), daemon=True)
        self.thread.start()
        res.success, res.message = True, f"running {len(steps)} steps" + (" (commander in DRY RUN: nothing moves)" if st.get("dry_run") else "")
        self._publish(res.message)
        return res

    def _on_stop(self, req, res):
        self.stop_flag.set()
        if self.cli["stop"].service_is_ready():
            self.cli["stop"].call_async(Trigger.Request())
        res.success, res.message = True, "stopped"
        return res

    def _run(self, steps, dry_run: bool, done_message: str):
        try:
            if (self.cstatus or {}).get("mode") not in (None, self.cstatus.get("twin_mode", "twin")):
                asked = time.monotonic()
                ok, msg = self._call("mode/twin", Trigger.Request())
                if not ok:
                    raise RuntimeError(f"switch to twin mode: {msg}")
                twin = self.cstatus.get("twin_mode", "twin")
                self._wait(lambda: self.cstatus.get("mode") == twin or (
                    self.cstatus_time > asked and "FAILED" in self.cstatus.get("message", "")),
                           8.0, "the switch to twin mode")
                if self.cstatus.get("mode") != twin:
                    raise RuntimeError(f"{self.cstatus.get('message')}. Is the robot stopped? Release its stop "
                                       "button (Desk: execution mode), then run again")
            ok, msg = self._call("arm", SetBool.Request(data=True))
            if not ok:
                raise RuntimeError(f"arm: {msg}")
            k = 0
            while k < len(steps):
                step = steps[k]
                self.step = f"{k + 1}/{len(steps)} {step.name}"
                self._publish(f"step {self.step}")
                self._do(step, f"ball_place-{k + 1}", dry_run)
                if step.look and not dry_run:
                    self._refine(step.look)
                    if not any(s.look for s in steps[k + 1:]):  # last look: re-plan the rest from here
                        steps = steps[:k + 1] + self._replan()
                        self.steps = len(steps)
                k += 1
            self.state = "done"
            self._publish(done_message if not dry_run else
                          "dry run done: every step was planned and accepted by the commander; nothing moved")
        except Stopped:
            self.state = "stopped"
            self._publish(f"stopped at {self.step}", warn=True)
        except Exception as e:  # noqa: BLE001
            if self.stop_flag.is_set():  # the commander disarmed because we asked it to stop
                self.state = "stopped"
                self._publish(f"stopped at {self.step}", warn=True)
                return
            self.state = "failed"
            self._publish(f"failed at {self.step}: {e}", warn=True)
            if self.cli["stop"].service_is_ready():
                self.cli["stop"].call_async(Trigger.Request())
        finally:
            if self.state in ("done", "stopped") and self.cli["arm"].service_is_ready():
                self.cli["arm"].call_async(SetBool.Request(data=False))

    def _do(self, step, goal_id: str, dry_run: bool):
        names, pos = list(ARM_JOINTS), [float(v) for v in step.q]
        if step.finger is not None:
            names.append(FINGER_JOINT)
            pos.append(float(step.finger))
        msg = JointState(name=names, position=pos)
        msg.header.frame_id = goal_id
        msg.header.stamp = self.get_clock().now().to_msg()
        self.goal_pub.publish(msg)
        last = lambda: (self.cstatus or {}).get("last_plan") or {}  # noqa: E731
        self._wait(lambda: last().get("id") == goal_id, 10.0, "the commander's plan")
        if not last().get("ok"):
            reason = last().get("reason", "")
            if dry_run and "already at this goal" in reason:
                return  # dry run: the robot never left the start, so some goals coincide with it
            raise RuntimeError(f"commander rejected the goal: {reason}")
        if dry_run:
            # The robot does not move in a dry run: plan only, the next goal is planned from the same pose.
            ok, why = self._call("execute", Trigger.Request())
            if not ok:
                raise RuntimeError(f"execute: {why}")
            return
        self.states.clear()
        ok, why = self._call("execute", Trigger.Request())
        if not ok:
            raise RuntimeError(f"execute: {why}")
        self._wait(lambda: "executing" in self.states, 3.0, "the motion to start")
        self._wait(lambda: self.cstatus.get("state") != "executing", 60.0, "the motion to finish")
        if self.cstatus.get("state") != "armed":
            raise RuntimeError(self.cstatus.get("message", "motion did not finish"))
        if step.finger is None:
            self._check_arrival(step)
        else:
            self._check_gripper(step.finger)

    def _check_gripper(self, goal: float):
        """The commander does not check the gripper's result: did it open, or close on the ball?"""
        finger = lambda: (self.cstatus or {}).get("finger") or 0.0  # noqa: E731
        if goal >= OPEN - 1e-4:
            try:
                self._wait(lambda: finger() >= OPEN - 0.004, 2.0, "the gripper to open")
            except RuntimeError:
                raise RuntimeError(f"the gripper did not open (at {2 * finger() * 1000:.0f} mm)") from None
        elif self.check_grasp:
            time.sleep(0.3)
            if finger() < 0.3 * self.objects["ball_r"]:
                raise RuntimeError(f"the gripper closed to {2 * finger() * 1000:.0f} mm: it missed the ball")

    def _check_arrival(self, step):
        """The arm is where the step wanted it. The arm controller ends a motion with a small
        residual that fades as the arm settles, so wait for it, then judge by the TCP (what
        matters for the grasp), not by single joints."""
        q_goal = np.asarray(step.q, float)
        err = lambda: np.abs(np.array(self.cstatus["robot_q"]) - q_goal)  # noqa: E731
        end = time.monotonic() + SETTLE_TIME
        while float(err().max()) > SETTLED and time.monotonic() < end:
            if self.stop_flag.is_set():
                raise Stopped()
            time.sleep(0.05)
        e = err()
        q = np.array(self.cstatus["robot_q"])
        tcp = float(np.linalg.norm(self.model.tcp(q)[:3, 3] - self.model.tcp(q_goal)[:3, 3]))
        where = f"{tcp * 1000:.1f} mm (TCP) / {e.max():.3f} rad (fr3_joint{int(e.argmax()) + 1}) from the goal"
        if tcp > TCP_TOLERANCE or e.max() > JOINT_TOLERANCE:
            raise RuntimeError(f"robot ended {where}")
        if e.max() > SETTLED:
            self.get_logger().info(f"{step.name}: ended {where}; within tolerance, continuing")

    def _refine(self, what: str):
        """Correct the position of `what` ("ball" / "support") from a wrist image taken here."""
        since = self.get_clock().now().nanoseconds * 1e-9 + 0.3  # an image taken after the arm settled
        stamp = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9  # noqa: E731
        try:
            self._wait(lambda: self.wrist_img is not None and stamp(self.wrist_img) > since, 3.0, "a wrist image")
        except RuntimeError:
            self._publish(f"{what}: no wrist image, keeping the RealSense position", warn=True)
            return
        img = cv2.imdecode(np.frombuffer(bytes(self.wrist_img.data), np.uint8), cv2.IMREAD_COLOR)
        cam = self.model.fk(np.array(self.cstatus["robot_q"]))["fr3_link8"] @ self.task.flange_T_cam
        o = self.objects
        if what == "ball":
            p, note = wrist.ball_in_wrist(img, self.wrist_K, self.wrist_D, cam, o["ball"], o["ball_r"])
        else:
            p, note = wrist.support_in_wrist(img, self.wrist_K, self.wrist_D, cam, o["support"], o["support_r"], o["support_h"])
        if p is None:
            self._publish(f"{what}: {note}; keeping the RealSense position", warn=True)
            return
        o[what] = p
        self._publish(f"wrist camera: {note} -> {np.round(p, 3).tolist()}")

    def _replan(self):
        o, st = self.objects, self.cstatus
        finger = st.get("finger") if st.get("finger") is not None else 0.04
        rest, why = self.task.plan(np.array(st["robot_q"]), finger, o["ball"], o["ball_r"], o["support"], o["support_r"],
                                   o["support_h"], look=False, yaw=self.task.yaw)
        if not rest:
            raise RuntimeError(f"cannot plan from the refined positions: {why}")
        self.get_logger().info(f"grasp the ball at {np.round(o['ball'], 3).tolist()}, "
                               f"place it on the support at {np.round(o['support'], 3).tolist()}")
        return rest

    # ------------------------------------------------------------------ helpers
    def _wait(self, cond, timeout: float, what: str):
        end = time.monotonic() + timeout
        while not cond():
            if self.stop_flag.is_set():
                raise Stopped()
            if time.monotonic() > end:
                raise RuntimeError(f"timed out waiting for {what}")
            time.sleep(0.02)

    def _call(self, name: str, req):
        cli = self.cli[name]
        if not cli.wait_for_service(timeout_sec=2.0):
            raise RuntimeError(f"{self.ns}/{name} not available")
        future = cli.call_async(req)
        self._wait(future.done, 10.0, f"{name}")
        r = future.result()
        return bool(r.success), r.message


def main():
    rclpy.init()
    node = Sequencer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_flag.set()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
