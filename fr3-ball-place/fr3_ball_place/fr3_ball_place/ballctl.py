"""ballctl: command-line access to the ball-place demo (used by the fr3ballplace script).

  ballctl status        what the camera sees and what the sequencer is doing
  ballctl wait-ready    wait until the ball and the support are detected steadily
  ballctl check         plan the whole sequence; nothing moves
  ballctl run           run it and follow the steps (Ctrl+C stops the robot)
  ballctl home          straight up, then the ready pose (e.g. after a stopped run)
  ballctl stop          stop the sequence and the commander
"""

import argparse
import json
import sys
import time

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String
from std_srvs.srv import Trigger

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
END_STATES = ("done", "failed", "stopped")


class Ctl:
    def __init__(self):
        self.node = rclpy.create_node("ballctl")
        self.det = self.seq = self.cmd = None
        self.det_time = 0.0
        self.node.create_subscription(String, "/ball_place/detections", self._on_det, 10)
        self.node.create_subscription(String, "/ball_place/status", lambda m: setattr(self, "seq", json.loads(m.data)), LATCHED)
        self.node.create_subscription(String, "/twin_commander/status", lambda m: setattr(self, "cmd", json.loads(m.data)), LATCHED)

    def _on_det(self, msg):
        self.det, self.det_time = json.loads(msg.data), time.monotonic()

    def wait(self, until, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if until():
                return True
        return False

    def call(self, service: str, timeout: float = 15.0):
        client = self.node.create_client(Trigger, f"/ball_place/{service}")
        if not client.wait_for_service(timeout_sec=5.0):
            return None
        future = client.call_async(Trigger.Request())
        self.wait(future.done, timeout)
        return future.result() if future.done() else None

    def detections_fresh(self) -> bool:
        return self.det is not None and time.monotonic() - self.det_time < 1.0

    def ready(self) -> bool:
        d = self.det or {}
        return self.detections_fresh() and all((d.get(k) or {}).get("steady") for k in ("ball", "support"))


def _fmt(obj, key) -> str:
    if not obj:
        return "not seen"
    p = obj[key]
    return f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) m, " + ("steady" if obj.get("steady") else "settling")


def print_status(c: Ctl) -> None:
    c.wait(lambda: c.detections_fresh() and c.seq is not None and c.cmd is not None, 6.0)
    if c.detections_fresh():
        print(f"ball:        {_fmt(c.det.get('ball'), 'centre')}")
        print(f"support:     {_fmt(c.det.get('support'), 'top')} (top)")
    else:
        print("camera:      no detections (is the demo running with the cameras? fr3ballplace start)")
    if c.seq:
        step = c.seq.get("step") if c.seq.get("state") == "running" else ""
        print(f"demo:        {c.seq['state']}" + (f", step {step}" if step else f": {c.seq['message']}"))
    else:
        print("demo:        sequencer not running")
    if c.cmd:
        print(f"commander:   {c.cmd.get('state')}, mode {c.cmd.get('mode')}, "
              + ("SIMULATION ONLY" if c.cmd.get("dry_run") else "LIVE (can move the robot)"))


def run(c: Ctl, service: str = "run") -> int:
    res = c.call(service)
    if res is None:
        print(f"no answer from /ball_place/{service} (fr3ballplace start)", file=sys.stderr)
        return 1
    print(res.message)
    if not res.success:
        return 1
    if res.message == "already home":
        return 0
    last = None
    try:
        while True:
            c.wait(lambda: False, 0.2)
            s = c.seq or {}
            line = s.get("message")
            if line and line != last:
                print(f"  {line}")
                last = line
            if s.get("state") in END_STATES:
                return 0 if s["state"] == "done" else 1
    except KeyboardInterrupt:
        try:
            r = c.call("stop", 5.0)
        except KeyboardInterrupt:
            r = None
        print("\nstopped" if r else "\nNO ANSWER to stop: use the twin's STOP or the robot's stop button", file=sys.stderr)
        return 130


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["status", "wait-ready", "check", "run", "home", "stop"])
    parser.add_argument("--timeout", type=float, default=30.0, help="wait-ready: seconds")
    args, ros_args = parser.parse_known_args()
    # Ctrl+C is ours: rclpy's handler would shut the context down before run() can send the stop.
    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    c = Ctl()
    code = 0
    try:
        if args.cmd == "status":
            print_status(c)
        elif args.cmd == "wait-ready":
            if c.wait(c.ready, args.timeout):
                print(f"ball:    {_fmt(c.det['ball'], 'centre')}\nsupport: {_fmt(c.det['support'], 'top')} (top)")
            else:
                d = c.det or {}
                missing = [k for k in ("ball", "support") if not (d.get(k) or {}).get("steady")]
                print(f"not ready after {args.timeout:.0f} s: " + (", ".join(missing) + " not seen steadily"
                      if c.detections_fresh() else "no detections (cameras running?)"), file=sys.stderr)
                code = 1
        elif args.cmd == "check":
            c.wait(c.ready, 10.0)
            res = c.call("check")
            print(res.message if res else "no answer from /ball_place/check", file=sys.stderr if not (res and res.success) else sys.stdout)
            code = 0 if res and res.success else 1
        elif args.cmd == "run":
            c.wait(c.ready, 10.0)
            code = run(c)
        elif args.cmd == "home":
            code = run(c, "home")
        elif args.cmd == "stop":
            res = c.call("stop", 5.0)
            print(res.message if res else "the demo is not running")
    finally:
        c.node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
