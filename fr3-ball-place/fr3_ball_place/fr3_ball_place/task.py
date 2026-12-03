"""The pick-and-place motion: TCP poses -> joint goals, checked before anything is sent.

Steps (gripper pointing straight down, the same yaw throughout):
  open        gripper fully open (if it is not)
  look at support / look at ball   (with the wrist camera) hover with the camera aimed at each
              object, so the sequencer can refine its position and re-plan the rest
  above ball  APPROACH above the ball's centre
  down        TCP at the ball's centre (fingers around its equator)
  grasp       close the gripper
  lift        back up to the approach height
  above support / down to release / release / retreat
  home        the FR3's ready pose (HOME)
The ball sits on top of the support: it is released with its bottom RELEASE_GAP above the
support's top and settles on the rim.

Every goal comes from FR3Model.ik (the commander's model) seeded with the previous one, so the arm
never flips between steps. The chain is then checked with the commander's own planner
(plan_motion: joint limits, table, workspace, self-collision, durations) plus what the commander
does not know: the hand must clear the support (always, and with the ball on it when going
home) and the ball (until it is grasped).
Vertical moves are split until the joint-space path stays within LINE_TOLERANCE of the line.
The commander checks every goal again when it gets it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from fr3_twin_commander.kinematics import TCP_LINK as TCP
from fr3_twin_commander.kinematics import FR3Model, self_collision_pairs
from fr3_twin_commander.planner import Limits, plan_motion

OPEN, CLOSED = 0.0395, 0.0    # m per finger (franka_gripper refuses more than its max width, ~79.8 mm)
APPROACH = 0.10               # m above the grasp / release pose
CARRY_CLEARANCE = 0.05        # m: ball bottom above the support's top while carrying
RELEASE_GAP = 0.003           # m: ball bottom above the support's top when released
HOME = np.array([0.0, -0.785398, 0.0, -2.356194, 0.0, 1.570796, 0.785398])  # FR3 ready pose
HOME_UP_Z = 0.25              # m: going home from lower, the TCP first rises straight to this height
OBJECT_MARGIN = 0.01          # m: hand / fingers clearance from the objects (outside the grasp)
LINE_TOLERANCE = 0.006        # m: vertical moves stay this close to the straight line
IK_TOLERANCE = (0.001, 0.01)  # m, rad
IK_MARGIN = 0.052             # rad inside the joint limits: just inside the commander's 0.05 (objects close to
                              # the base need joint 4 almost at its limit on the way down)
YAWS = np.radians(np.arange(-90, 91, 15))
HAND_LINKS = ["fr3_link7", "fr3_hand", "fr3_leftfinger", "fr3_rightfinger"]


@dataclass
class Step:
    name: str
    q: np.ndarray
    finger: float | None      # gripper goal of this step (None: keep)
    duration: float = 0.0
    look: str | None = None   # "support" / "ball": refine that object's position with the wrist camera here


def top_down(xyz, yaw: float) -> np.ndarray:
    """TCP pose at xyz with its z axis (the approach direction) pointing down."""
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = xyz
    return T


class BallPlaceTask:
    def __init__(self, model: FR3Model, pairs, limits: Limits | None = None):
        self.model, self.pairs, self.limits = model, pairs, limits or Limits()
        self.tcp_T_cam = None  # wrist camera in the TCP frame (set_wrist_camera); None: no look steps
        self.yaw = 0.0

    def set_wrist_camera(self, flange_T_cam: np.ndarray) -> None:
        """The wrist camera's pose on the flange (fr3_link8), from its hand-eye calibration."""
        self.flange_T_cam = np.asarray(flange_T_cam, float)
        poses = self.model.fk(HOME)
        self.tcp_T_cam = np.linalg.inv(poses[TCP]) @ poses["fr3_link8"] @ self.flange_T_cam

    # ------------------------------------------------------------------ public
    def plan(self, q_now, finger_now: float, ball_c, ball_r: float, sup_top, sup_r: float, sup_h: float,
             look: bool = True, yaw: float | None = None):
        """(steps, "") or ([], why not). Positions in the robot base frame (m). With look (and a wrist
        camera) the steps start with the two look poses; yaw: try this gripper yaw first."""
        from .wrist import look_tcp
        ball_c, sup_top = np.asarray(ball_c, float), np.asarray(sup_top, float)
        release = sup_top + [0.0, 0.0, ball_r + RELEASE_GAP]  # ball centre when it is let go
        carry_z = max(ball_c[2] + APPROACH, release[2] + CARRY_CLEARANCE + APPROACH * 0.5)
        poses = {  # name -> (TCP position, gripper)
            "above ball": (np.r_[ball_c[:2], carry_z], None),
            "down to the ball": (ball_c, None),
            "lift": (np.r_[ball_c[:2], carry_z], None),
            "above support": (np.r_[release[:2], carry_z], None),
            "down to release": (release, None),
            "retreat": (np.r_[release[:2], carry_z], None),
        }
        self.look = look and self.tcp_T_cam is not None
        self._look_targets = {"look at support": sup_top, "look at ball": ball_c}
        self._look_z, self._look_tcp = carry_z, look_tcp
        self.objects = {"ball": (ball_c, ball_r), "support": (sup_top, sup_r, sup_h)}
        # Start from the hand's current yaw (least wrist rotation); the gripper is symmetric, so
        # +-90 deg around it covers every grasp. First yaw whose whole chain passes wins.
        R = self.model.tcp(np.asarray(q_now, float))[:3, :3]
        yaw_now = float(np.arctan2(R[1, 0], R[0, 0])) if yaw is None else yaw
        why = "no yaw gives a reachable top-down grasp"
        for offset in sorted(YAWS, key=abs):
            y = (yaw_now + offset + np.pi / 2) % np.pi - np.pi / 2
            steps, problem = self._chain(np.asarray(q_now, float), finger_now, y, poses)
            if steps:
                self.yaw = y
                return steps, ""
            why = problem
        return [], why

    # ------------------------------------------------------------------ internals

    def plan_home(self, q_now, finger: float):
        """Back to HOME from wherever the arm stopped: straight up to HOME_UP_Z first if the TCP is
        lower (keeping its orientation), then a joint move. Objects are not known here: going up
        first keeps the hand clear of what it was working on."""
        q = np.asarray(q_now, float)
        steps: list[Step] = []
        T = self.model.tcp(q)
        if T[2, 3] < HOME_UP_Z:
            up = T.copy()
            up[2, 3] = HOME_UP_Z
            q_up = self._ik(up[:3, 3], up[:3, :3], q)
            parts = None if q_up is None else self._line(q, q_up, up[:3, :3])
            if parts is None:
                return [], "cannot move straight up from here: move the arm by hand (freedrive) or with the twin"
            for k, qg in enumerate(parts):
                plan = plan_motion(self.model, q, qg, self.limits, self.pairs, finger=finger)
                if not plan.ok:
                    return [], f"up: {plan.reason}"
                steps.append(Step("up" if len(parts) == 1 else f"up ({k + 1}/{len(parts)})", qg, None, plan.duration))
                q = qg
        if float(np.max(np.abs(HOME - q))) > 1e-3:
            plan = plan_motion(self.model, q, HOME, self.limits, self.pairs, finger=finger)
            if not plan.ok:
                return [], f"home: {plan.reason}"
            steps.append(Step("home", HOME.copy(), None, plan.duration))
        return steps, "" if steps else "already home"

    def _ik(self, xyz, yaw, seed):
        """IK for the TCP at xyz, pointing down with this yaw (or with rotation matrix `yaw`)."""
        R = np.asarray(yaw, float)
        target = top_down(xyz, float(yaw)) if R.ndim == 0 else np.r_[np.c_[R, xyz], [[0, 0, 0, 1]]]
        q, ep, er = self.model.ik(target, seed, iterations=200, margin=IK_MARGIN)
        return q if ep < IK_TOLERANCE[0] and er < IK_TOLERANCE[1] else None

    def _chain(self, q, finger, yaw, poses):
        steps: list[Step] = []
        if finger < OPEN - 0.002:
            steps.append(Step("open", q.copy(), OPEN))
            finger = OPEN
        sequence = [("look at support", None, "look"), ("look at ball", None, "look")] if self.look else []
        sequence += [("above ball", None, "transit"), ("down to the ball", None, "line"), ("grasp", CLOSED, None),
                    ("lift", None, "line"), ("above support", None, "transit"), ("down to release", None, "line"),
                    ("release", OPEN, None), ("retreat", None, "line"), ("home", None, "joints")]
        holding = False
        for name, grip, move in sequence:
            if grip is not None:
                steps.append(Step(name, q.copy(), grip))
                finger = grip if grip == OPEN else 0.03  # closing stops at the ball (checks use ~its width)
                holding = grip == CLOSED
                continue
            if move == "joints":
                q_goal = HOME.copy()
            elif move == "look":
                R = top_down([0, 0, 0], yaw)[:3, :3]
                xyz = self._look_tcp(self._look_targets[name], self._look_z, R, self.tcp_T_cam)
                q_goal = self._ik(xyz, yaw, q)
                if q_goal is None:
                    return [], f"{name}: no IK solution for {np.round(xyz, 3).tolist()} at yaw {np.degrees(yaw):.0f} deg"
            else:
                xyz = poses[name][0]
                q_goal = self._ik(xyz, yaw, q)
                if q_goal is None:
                    return [], (f"{name}: cannot reach {np.round(xyz, 3).tolist()} with the gripper pointing down "
                                f"({np.hypot(*xyz[:2]):.2f} m from the base; 0.32-0.55 m works)")
            if move == "joints" and float(np.max(np.abs(q_goal - q))) < 1e-3:
                continue  # already home
            parts = self._line(q, q_goal, yaw) if move == "line" else [q_goal]
            if parts is None:
                d = float(np.hypot(*self.model.tcp(q_goal)[:2, 3]))
                return [], (f"{name}: cannot go straight down {d:.2f} m from the robot's base (joint 4 at its limit): "
                            f"move the object farther out (0.32-0.55 m from the base works)")
            for k, qg in enumerate(parts):
                plan = plan_motion(self.model, q, qg, self.limits, self.pairs, finger=finger)
                if not plan.ok:
                    return [], f"{name}: {plan.reason}"
                hit = self._object_hit(plan.positions, finger, ball=not holding and move in ("transit", "look"),
                                       ball_on_support=name == "home")
                if hit:
                    return [], f"{name}: {hit}"
                label = name if len(parts) == 1 else f"{name} ({k + 1}/{len(parts)})"
                steps.append(Step(label, qg, None, plan.duration, look=name.split()[-1] if move == "look" else None))
                q = qg
        return steps, ""

    def _line(self, q0, q1, yaw, depth: int = 0):
        """Joint goals whose joint-space paths stay near the straight TCP line from q0 to q1."""
        p0, p1 = self.model.tcp(q0)[:3, 3], self.model.tcp(q1)[:3, 3]
        d = p1 - p0
        worst = 0.0
        for s in np.linspace(0.0, 1.0, 11)[1:-1]:
            p = self.model.tcp(q0 + s * (q1 - q0))[:3, 3]
            t = np.clip((p - p0) @ d / (d @ d or 1.0), 0.0, 1.0)
            worst = max(worst, float(np.linalg.norm(p - (p0 + t * d))))
        if worst <= LINE_TOLERANCE:
            return [q1]
        if depth > 4:
            return None
        qm = self._ik((p0 + p1) / 2.0, yaw, q0 + 0.5 * (q1 - q0))
        if qm is None:
            return None
        a, b = self._line(q0, qm, yaw, depth + 1), self._line(qm, q1, yaw, depth + 1)
        return None if a is None or b is None else a + b

    def _object_hit(self, positions, finger: float, ball: bool, ball_on_support: bool = False) -> str:
        """The hand passing through the support (or the ball, before grasping it / once it sits on top)."""
        sup_top, sup_r, sup_h = self.objects["support"]
        ball_c, ball_r = self.objects["ball"]
        if ball_on_support:
            sup_top, sup_r = sup_top + [0.0, 0.0, 2 * ball_r], max(sup_r, ball_r)
        for q in positions[:: max(1, len(positions) // 25)]:
            pts = self.model.world_points(q, finger)
            for link in HAND_LINKS:
                p = pts[link]
                near = np.hypot(p[:, 0] - sup_top[0], p[:, 1] - sup_top[1]) < sup_r + OBJECT_MARGIN
                if np.any(near & (p[:, 2] < sup_top[2] + OBJECT_MARGIN)):
                    return f"{link} would hit the support"
                if ball and np.any(np.linalg.norm(p - ball_c, axis=1) < ball_r + OBJECT_MARGIN):
                    return f"{link} would hit the ball"
        return ""


def load_model(urdf: str, srdf: str):
    """The commander's model and self-collision pairs (same files, same pairs as fr3_twin_commander)."""
    model = FR3Model.from_urdf(urdf)
    return model, self_collision_pairs(srdf, [f"fr3_link{i}" for i in range(8)] + ["fr3_hand"])
