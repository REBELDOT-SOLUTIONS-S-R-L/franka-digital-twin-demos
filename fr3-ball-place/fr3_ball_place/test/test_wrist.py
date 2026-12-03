"""Wrist-camera refinement on rendered images (the real camera model and mounting)."""

import os

import cv2
import numpy as np

from fr3_ball_place.task import HOME, load_model, top_down
from fr3_ball_place.wrist import _cylinder_points, ball_in_wrist, look_tcp, project, support_in_wrist

HERE = os.path.dirname(os.path.abspath(__file__))
COMMANDER = os.path.join(HERE, "..", "..", "..", "..", "franka-digital-twin", "robot_side", "fr3_twin_commander")
# The lab's wrist webcam calibration (telekinesis-fr3 wrist_camera_extrinsics.yaml, 2026-11-26)
K = np.array([[691.6385, 0.0, 657.5759], [0.0, 691.6385, 356.9279], [0.0, 0.0, 1.0]])
DIST = np.array([-0.391153, 0.168156, 0.0, 0.0, 0.0])
FLANGE_T_CAM = np.array([[0.74786246, -0.57713345, -0.32805292, 0.06093171],
                         [0.663772, 0.64233547, 0.38316038, -0.06363369],
                         [-0.01041465, -0.50430361, 0.86346361, 0.02903081],
                         [0.0, 0.0, 0.0, 1.0]])


def _setup():
    model, _ = load_model(os.path.join(COMMANDER, "urdf", "fr3.urdf"), os.path.join(COMMANDER, "urdf", "fr3.srdf"))
    poses = model.fk(HOME)
    tcp_T_cam = np.linalg.inv(poses["fr3_hand_tcp"]) @ poses["fr3_link8"] @ FLANGE_T_CAM
    return tcp_T_cam


def _camera_at(target, tcp_T_cam, yaw=0.3):
    R = top_down([0, 0, 0], yaw)[:3, :3]
    p = look_tcp(target, 0.24, R, tcp_T_cam)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T @ tcp_T_cam


def _render(base_T_cam, ball=None, tube=None, seed=0):
    img = np.full((720, 1280, 3), 225, np.uint8)
    # the gripper's fingers in the lower corners, dark like the tube
    cv2.rectangle(img, (300, 560), (430, 720), (60, 60, 60), -1)
    cv2.rectangle(img, (860, 560), (990, 720), (60, 60, 60), -1)
    if tube is not None:
        top, r, h = tube
        hull = cv2.convexHull(project(base_T_cam, K, DIST, _cylinder_points(top, r, h, 90)).astype(np.int32))
        cv2.fillConvexPoly(img, hull, (70, 70, 75))
        rim = cv2.convexHull(project(base_T_cam, K, DIST, _cylinder_points(top, r * 0.8, 0.0, 90)[:90]).astype(np.int32))
        cv2.fillConvexPoly(img, rim, (20, 20, 20))
    if ball is not None:
        c, r = ball
        u, v = np.meshgrid(np.linspace(0, np.pi, 30), np.linspace(0, 2 * np.pi, 60))
        pts = c + r * np.c_[(np.sin(u) * np.cos(v)).ravel(), (np.sin(u) * np.sin(v)).ravel(), np.cos(u).ravel()]
        hull = cv2.convexHull(project(base_T_cam, K, DIST, pts).astype(np.int32))
        cv2.fillConvexPoly(img, hull, (40, 200, 230))  # BGR yellow
    noise = np.random.default_rng(seed).normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def test_look_puts_target_on_axis():
    tcp_T_cam = _setup()
    target = np.array([0.30, -0.10, 0.03])
    cam = _camera_at(target, tcp_T_cam)
    uv = project(cam, K, np.zeros(5), target)[0]
    assert np.allclose(uv, K[:2, 2], atol=1.0)
    assert 0.2 < np.linalg.norm(cam[:3, 3] - target) < 0.45


def test_ball_refined():
    tcp_T_cam = _setup()
    truth = np.array([0.300, -0.100, 0.031])
    guess = truth + [-0.012, 0.009, 0.002]            # what the RealSense said
    cam = _camera_at(guess, tcp_T_cam)
    img = _render(cam, ball=(truth, 0.031), tube=(np.array([0.30, 0.03, 0.10]), 0.018, 0.10))
    p, note = ball_in_wrist(img, K, DIST, cam, guess, 0.031)
    assert p is not None, note
    assert np.linalg.norm(p[:2] - truth[:2]) < 0.002, (p, note)


def test_support_refined():
    tcp_T_cam = _setup()
    truth = np.array([0.290, 0.140, 0.104])
    guess = truth + [-0.010, -0.014, 0.0]
    cam = _camera_at(guess, tcp_T_cam)
    img = _render(cam, tube=(truth, 0.018, 0.10), ball=(np.array([0.29, -0.11, 0.031]), 0.031))
    cv2.imwrite(os.environ.get("WRIST_DEBUG", "/dev/null.png"), img) if os.environ.get("WRIST_DEBUG") else None
    p, note = support_in_wrist(img, K, DIST, cam, guess, 0.018, 0.10)
    assert p is not None, note
    assert np.linalg.norm(p[:2] - truth[:2]) < 0.002, (p, note)


def test_nothing_there():
    tcp_T_cam = _setup()
    guess = np.array([0.30, -0.10, 0.031])
    cam = _camera_at(guess, tcp_T_cam)
    img = _render(cam)
    assert ball_in_wrist(img, K, DIST, cam, guess, 0.031)[0] is None
    assert support_in_wrist(img, K, DIST, cam, np.array([0.3, 0.1, 0.1]), 0.018, 0.1)[0] is None
