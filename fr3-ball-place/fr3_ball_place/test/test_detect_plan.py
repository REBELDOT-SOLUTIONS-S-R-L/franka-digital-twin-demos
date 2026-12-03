"""Offline checks on a recorded frame (data/*.npz, not in git): detection, then the plan.

    PYTHONPATH=fr3_ball_place:../../franka-digital-twin/robot_side/fr3_twin_commander \
        python3 -m pytest fr3_ball_place/test -q
"""

import glob
import os

import numpy as np
import pytest

from fr3_ball_place.detect import detect, quat_matrix
from fr3_ball_place.task import HOME, RELEASE_GAP, BallPlaceTask, load_model

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES = sorted(glob.glob(os.path.join(HERE, "..", "..", "data", "*.npz")))
COMMANDER = os.path.join(HERE, "..", "..", "..", "..", "franka-digital-twin", "robot_side", "fr3_twin_commander")
READY = np.array([0.0, -0.785398, 0.0, -2.356194, 0.0, 1.570796, 0.785398])


def _frame(path):
    f = np.load(path)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_matrix(f["q"]), f["t"]
    return f["color"], f["depth"] / 1000.0, f["K"], T


@pytest.mark.skipif(not FRAMES, reason="no recorded frames in data/")
@pytest.mark.parametrize("path", FRAMES)
def test_detect(path):
    ball, sup, dbg = detect(*_frame(path))
    assert ball is not None and 0.025 < ball.radius < 0.035
    assert sup is not None and 0.08 < sup.height < 0.12 and 0.012 < sup.radius < 0.025
    assert abs(ball.centre[2] - dbg["plane"][2] - ball.radius) < 0.01  # resting on the table


def test_plan_from_ready():
    model, pairs = load_model(os.path.join(COMMANDER, "urdf", "fr3.urdf"), os.path.join(COMMANDER, "urdf", "fr3.srdf"))
    steps, why = BallPlaceTask(model, pairs).plan(READY, 0.04, [0.295, -0.086, 0.032], 0.03, [0.284, 0.188, 0.106], 0.018, 0.098)
    assert steps, why
    names = [s.name.split(" (")[0] for s in steps]
    assert names.index("grasp") < names.index("lift") < names.index("above support") < names.index("release")
    grasp = steps[names.index("grasp")]
    assert np.allclose(model.tcp(grasp.q)[:3, 3], [0.295, -0.086, 0.032], atol=0.002)
    assert model.tcp(grasp.q)[2, 2] < -0.999  # pointing straight down
    release = steps[names.index("release")]
    # ball (r 3 cm) released just above the support's top, centred on it
    assert np.allclose(model.tcp(release.q)[:3, 3], [0.284, 0.188, 0.106 + 0.03 + RELEASE_GAP], atol=0.002)
    assert names[-1] == "home" and np.allclose(steps[-1].q, HOME)


def test_wide_support_still_planned():
    """The ball sits on top of the support, whatever its opening."""
    model, pairs = load_model(os.path.join(COMMANDER, "urdf", "fr3.urdf"), os.path.join(COMMANDER, "urdf", "fr3.srdf"))
    steps, why = BallPlaceTask(model, pairs).plan(READY, 0.04, [0.295, -0.086, 0.032], 0.03, [0.284, 0.188, 0.106], 0.04, 0.098)
    assert steps, why


def test_plan_refuses_unreachable():
    model, pairs = load_model(os.path.join(COMMANDER, "urdf", "fr3.urdf"), os.path.join(COMMANDER, "urdf", "fr3.srdf"))
    steps, why = BallPlaceTask(model, pairs).plan(READY, 0.04, [1.2, 0.0, 0.03], 0.03, [0.284, 0.188, 0.106], 0.018, 0.098)
    assert not steps and why
