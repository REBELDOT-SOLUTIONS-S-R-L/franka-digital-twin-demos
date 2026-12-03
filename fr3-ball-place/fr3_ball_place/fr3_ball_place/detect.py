"""Find the yellow ball and the grey support (an upright tube) in one RealSense frame.

Input: colour image (RGB), depth aligned to it (m), intrinsics K and base_T_cam (the colour optical
frame in the robot base frame, from the hand-eye calibration). Every pixel is lifted to the base
frame and heights are measured from a plane fitted to the table (it reads 0-2 cm off z = 0).

- Ball: yellow pixels (HSV) on the table. Its size comes from the pixel width at its depth; its
  centre is where the ray through the blob's middle is one radius above the table.
- Support: a cluster of points standing out of the table (not the ball, not the robot's base, no
  flying pixels from depth edges) that touches the table, is 5-25 cm tall, narrow and grey. Its axis
  is the centroid of its top rim, which the camera, looking down, sees all round.
Pure numpy + OpenCV, no ROS: tested offline on recorded frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

TABLE = {"x": (0.10, 0.75), "y": (-0.45, 0.45)}   # where objects may be (base frame, m)
BASE_KEEPOUT = 0.18          # m around the robot's base axis: its own base and cables
ABOVE = 0.015                # m: higher than this above the table counts as an object
BALL_HSV = ((18, 120, 110), (38, 255, 255))
BALL_DIAMETER = (0.035, 0.10)
SUPPORT_HEIGHT = (0.05, 0.25)
SUPPORT_WIDTH = (0.02, 0.09)
SUPPORT_MAX_SAT = 90         # grey: low saturation (0-255)


@dataclass
class Ball:
    centre: np.ndarray   # base frame, m
    radius: float
    pixels: int


@dataclass
class Support:
    top: np.ndarray      # centre of the top face, base frame, m
    radius: float
    height: float
    pixels: int


def quat_matrix(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / (np.linalg.norm(q) or 1.0)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def lift(depth: np.ndarray, K: np.ndarray, base_T_cam: np.ndarray) -> np.ndarray:
    """(H, W, 3) base-frame points of every pixel (NaN where depth is missing)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    d = np.where(depth > 0, depth, np.nan)
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
    return cam @ base_T_cam[:3, :3].T + base_T_cam[:3, 3]


def fit_table(P: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Table plane z = a x + b y + c from the points near z = 0, refitted on its inliers.
    The depth camera's error grows with distance, so the table can read 1-2 cm off z = 0."""
    p = P[mask & (np.abs(P[..., 2]) < 0.03)]
    if len(p) < 500:
        return np.zeros(3)
    p = p[:: max(1, len(p) // 20000)]
    A = np.c_[p[:, 0], p[:, 1], np.ones(len(p))]
    keep = np.ones(len(p), bool)
    coef = np.zeros(3)
    for tol in (0.012, 0.008, 0.006, 0.005):
        coef = np.linalg.lstsq(A[keep], p[keep, 2], rcond=None)[0]
        keep = np.abs(p[:, 2] - A @ coef) < tol
    return coef


def _horizontal_view_dir(cam: np.ndarray, p: np.ndarray) -> np.ndarray:
    d = p[:2] - cam[:2]
    return d / (np.linalg.norm(d) or 1.0)


def detect(color: np.ndarray, depth: np.ndarray, K: np.ndarray, base_T_cam: np.ndarray, depth_scale: float = 1.0):
    """(Ball | None, Support | None, debug masks) for one frame. depth in metres, as the camera
    reports it; depth_scale is the calibration's correction (base_T_cam was solved with it)."""
    depth = depth * depth_scale
    P = lift(depth, K, base_T_cam)
    cam = base_T_cam[:3, 3]
    valid = np.isfinite(P[..., 2])
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    with np.errstate(invalid="ignore"):
        on_table = valid & (x > TABLE["x"][0]) & (x < TABLE["x"][1]) & (y > TABLE["y"][0]) & (y < TABLE["y"][1]) \
            & (np.hypot(x, y) > BASE_KEEPOUT) & (z > -0.03) & (z < SUPPORT_HEIGHT[1] + 0.05)
    plane = fit_table(P, on_table)
    h = np.where(valid, z - (plane[0] * x + plane[1] * y + plane[2]), np.nan)  # height above the table
    with np.errstate(invalid="ignore"):
        above = on_table & (h > ABOVE)
    hsv = cv2.cvtColor(color, cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(hsv, BALL_HSV[0], BALL_HSV[1]).astype(bool)

    ball = None
    n, lab, st, cen = cv2.connectedComponentsWithStats((yellow & on_table).astype(np.uint8))
    best = None
    for i in range(1, n):
        m = lab == i
        if st[i, 4] < 60:
            continue
        core = cv2.erode(m.astype(np.uint8), np.ones((5, 5))).astype(bool) & valid
        if core.sum() < 30:
            continue
        p = P[core]
        dist = float(np.median(depth[core]))
        diameter = max(st[i, 2], st[i, 3]) * dist / K[0, 0]
        if not BALL_DIAMETER[0] <= diameter <= BALL_DIAMETER[1]:
            continue
        r = diameter / 2.0
        # The centre lies on the ray through the blob's middle, one radius above the table. (Depth
        # on the curved surface is noisy at its edges and pulled the estimate ~8 mm off.)
        ray = base_T_cam[:3, :3] @ np.array([(cen[i, 0] - K[0, 2]) / K[0, 0], (cen[i, 1] - K[1, 2]) / K[1, 1], 1.0])
        centre = np.median(p, 0)
        for _ in range(3):
            z = plane[0] * centre[0] + plane[1] * centre[1] + plane[2] + r
            centre = cam + ray * (z - cam[2]) / ray[2]
        if best is None or st[i, 4] > best.pixels:
            best = Ball(centre, r, int(st[i, 4]))
    ball = best

    support = None
    grey = hsv[..., 1] < SUPPORT_MAX_SAT
    # Flying pixels: at a depth edge the camera mixes foreground and background into points that
    # float in between. Drop pixels whose 5x5 neighbourhood spans more than 2 cm of depth.
    dd = np.where(depth > 0, depth, 0).astype(np.float32)
    span = cv2.dilate(dd, np.ones((5, 5))) - cv2.erode(np.where(dd > 0, dd, 99).astype(np.float32), np.ones((5, 5)))
    objects = above & (span < 0.02) & ~cv2.dilate(yellow.astype(np.uint8), np.ones((7, 7))).astype(bool)
    objects = cv2.morphologyEx(objects.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))).astype(bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats(objects.astype(np.uint8))
    for i in range(1, n):
        if st[i, 4] < 150:
            continue
        m = lab == i
        p = P[m]
        top_h = float(np.percentile(h[m], 97))
        low_h = float(np.percentile(h[m], 3))
        if not (SUPPORT_HEIGHT[0] <= top_h <= SUPPORT_HEIGHT[1]) or low_h > 0.035:
            continue  # not standing on the table (e.g. the gripper hovering), or too short / tall
        mid = p[:, :2].mean(0)
        view = _horizontal_view_dir(cam, np.r_[mid, 0.0])
        side = np.array([-view[1], view[0]])
        across = (p[:, :2] - mid) @ side
        width = float(np.percentile(across, 95) - np.percentile(across, 5))
        if not SUPPORT_WIDTH[0] <= width <= SUPPORT_WIDTH[1] or grey[m].mean() < 0.6:
            continue
        r = width / 2.0
        # The camera looks down on the tube, so its top rim is seen all round: the rim's centroid
        # is the axis (the side wall alone would be biased towards the camera).
        rim = p[h[m] > top_h - 0.015]
        axis = rim[:, :2].mean(0) if len(rim) >= 30 else mid + view * (2.0 * r / np.pi)
        top_z = float(np.percentile(p[:, 2], 97))  # base frame: where the robot will put the ball
        cand = Support(np.array([axis[0], axis[1], top_z]), r, top_h, int(st[i, 4]))
        if support is None or cand.pixels > support.pixels:
            support = cand
    return ball, support, {"yellow": yellow & on_table, "objects": objects, "plane": plane}


class Smoother:
    """Median of the last n detections; a jump larger than `jump` restarts the window."""

    def __init__(self, n: int = 7, jump: float = 0.03):
        self.n, self.jump, self.hist = n, jump, []

    def add(self, value: np.ndarray | None) -> np.ndarray | None:
        if value is None:
            return None
        if self.hist and np.linalg.norm(value - np.median(self.hist, 0)) > self.jump:
            self.hist = []
        self.hist = (self.hist + [np.asarray(value, float)])[-self.n:]
        return np.median(self.hist, 0)

    def value(self) -> np.ndarray | None:
        return np.median(self.hist, 0) if self.hist else None

    def steady(self) -> bool:
        return len(self.hist) >= min(3, self.n)
