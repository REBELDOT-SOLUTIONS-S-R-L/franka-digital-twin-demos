"""Refine the ball's and the support's positions with the wrist camera (eye in hand).

The fixed RealSense is ~1 m away; the wrist camera, aimed at an object from ~30 cm, sees it with
~2 mm accuracy (its hand-eye calibration). The arm hovers with the camera's optical axis on the
object (look_tcp), takes one image, and:
- ball: centroid of the yellow blob nearest to the expected position, intersected with the plane
  of the ball's centre (its height comes from the RealSense);
- support: the camera looks at it obliquely, so the tube's silhouette is the convex hull of its
  top and bottom circles. Its position is the one whose rendered silhouette best overlaps the
  dark pixels (coarse-to-fine search around the expected position).
A result farther than MAX_SHIFT from the RealSense estimate is rejected (wrong blob).
Pure numpy + OpenCV: tested offline with rendered images.
"""

from __future__ import annotations

import cv2
import numpy as np

from .detect import BALL_HSV

MAX_SHIFT = 0.04              # m: farther corrections are rejected
DARK_V, DARK_S = 110, 110     # support pixels: darker and greyer than these (HSV, 0-255)


def to_cam(base_T_cam: np.ndarray, p) -> np.ndarray:
    T = np.linalg.inv(base_T_cam)
    return np.asarray(p, float) @ T[:3, :3].T + T[:3, 3]


def project(base_T_cam, K, dist, pts) -> np.ndarray:
    """Pixels (N, 2) of base-frame points (all in front of the camera)."""
    pc = to_cam(base_T_cam, np.atleast_2d(pts))
    uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
    return uv.reshape(-1, 2)


def ray_plane(base_T_cam, K, dist, uv, z: float) -> np.ndarray:
    """Base-frame point where the ray through pixel uv meets the plane z."""
    n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(1, 1, 2), K, dist).reshape(2)
    d = base_T_cam[:3, :3] @ np.array([n[0], n[1], 1.0])
    o = base_T_cam[:3, 3]
    return o + d * (z - o[2]) / d[2]


def look_tcp(target, tcp_z: float, R_tcp: np.ndarray, tcp_T_cam: np.ndarray, iterations: int = 5) -> np.ndarray:
    """TCP position (at height tcp_z, orientation R_tcp) that puts the target on the camera's axis."""
    p = np.array([target[0], target[1], tcp_z], float)
    for _ in range(iterations):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_tcp, p
        cam = T @ tcp_T_cam
        o, a = cam[:3, 3], cam[:3, 2]
        hit = o + a * (target[2] - o[2]) / a[2]
        p[:2] += np.asarray(target[:2]) - hit[:2]
    return p


# ---------------------------------------------------------------------- ball
def ball_in_wrist(bgr, K, dist, base_T_cam, centre, radius: float):
    """(refined centre | None, note)."""
    centre = np.asarray(centre, float)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BALL_HSV[0], BALL_HSV[1])
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    rng = float(np.linalg.norm(to_cam(base_T_cam, centre)))
    area = np.pi * (radius * K[0, 0] / rng) ** 2
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    best, best_d = None, MAX_SHIFT
    for i in range(1, n):
        if not 0.25 * area <= st[i, 4] <= 3.0 * area:
            continue
        p = ray_plane(base_T_cam, K, dist, cen[i], centre[2])
        d = float(np.linalg.norm(p[:2] - centre[:2]))
        if d < best_d:
            best, best_d = np.array([p[0], p[1], centre[2]]), d
    if best is None:
        return None, f"no yellow blob of the ball's size within {MAX_SHIFT * 100:.0f} cm of the expected position"
    return best, f"ball moved {best_d * 1000:.1f} mm"


# ---------------------------------------------------------------------- support
def _cylinder_points(top, r: float, h: float, n: int = 40) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[r * np.cos(a), r * np.sin(a), np.zeros(n)]
    return np.r_[ring + top, ring + top - [0.0, 0.0, h]]


def support_in_wrist(bgr, K, dist, base_T_cam, top, radius: float, height: float):
    """(refined top centre | None, note)."""
    top = np.asarray(top, float)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    dark = ((hsv[..., 2] < DARK_V) & (hsv[..., 1] < DARK_S)).astype(np.uint8)
    # Region of interest: everywhere the tube could appear within MAX_SHIFT, plus a margin.
    corners = [top + [dx, dy, 0.0] for dx in (-MAX_SHIFT, MAX_SHIFT) for dy in (-MAX_SHIFT, MAX_SHIFT)]
    uv = project(base_T_cam, K, dist, np.vstack([_cylinder_points(c, radius, height, 16) for c in corners]))
    h_img, w_img = dark.shape
    x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int) - 10, 0)
    x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int) + 10, [w_img, h_img])
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None, "the support is not in the wrist camera's view"
    roi = dark[y0:y1, x0:x1]
    s = 0.5  # render at half resolution
    roi_s = cv2.resize(roi, (max(1, int((x1 - x0) * s)), max(1, int((y1 - y0) * s))), interpolation=cv2.INTER_NEAREST)
    if roi_s.sum() < 20:
        return None, "no dark pixels where the support should be"

    def score(xy):
        pts = project(base_T_cam, K, dist, _cylinder_points(np.r_[xy, top[2]], radius, height))
        hull = cv2.convexHull(((pts - [x0, y0]) * s).astype(np.int32))
        sil = np.zeros_like(roi_s)
        cv2.fillConvexPoly(sil, hull, 1)
        inter = int(np.count_nonzero(sil & roi_s))
        union = int(np.count_nonzero(sil | roi_s & cv2.dilate(sil, np.ones((15, 15), np.uint8))))
        return inter / union if union else 0.0

    best, best_s = top[:2].copy(), -1.0
    for span, step in ((MAX_SHIFT, 0.004), (0.005, 0.001), (0.0012, 0.0003)):
        centre = best.copy()
        for dx in np.arange(-span, span + 1e-9, step):
            for dy in np.arange(-span, span + 1e-9, step):
                v = score(centre + [dx, dy])
                if v > best_s:
                    best, best_s = centre + [dx, dy], v
    if best_s < 0.5:
        return None, f"the support's silhouette does not match the image (overlap {best_s:.2f})"
    d = float(np.linalg.norm(best - top[:2]))
    return np.r_[best, top[2]], f"support moved {d * 1000:.1f} mm (overlap {best_s:.2f})"
