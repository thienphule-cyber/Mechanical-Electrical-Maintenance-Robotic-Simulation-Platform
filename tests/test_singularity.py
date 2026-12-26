"""Unit tests for singularity.py."""

import numpy as np
import pytest
from spatialmath import SE3

import config
import fk
import ik
import singularity as sing
import velocity

HOME = np.radians([-2, -57, 64, 83, 90, 88])
THRESHOLD = config.DLS.manipulability_threshold


@pytest.fixture(scope="module")
def robot():
    return fk.create_robot(SE3(2.4, 0.0, 0.7))


def near_wrist_singularity():
    q = HOME.copy()
    q[4] = 0.001
    return q


def test_matches_determinant_formula(robot):
    J = ik.jacobian(robot, HOME)
    expected = np.sqrt(np.linalg.det(J @ J.T))
    assert sing.manipulability(J) == pytest.approx(expected)


def test_home_is_well_conditioned(robot):
    state = sing.evaluate(robot, HOME)
    assert state.manipulability > THRESHOLD
    assert state.damping == 0.0
    assert not state.near_singularity


@pytest.mark.parametrize("joint", [2, 4])  # elbow and wrist
def test_singular_configurations(robot, joint):
    q = HOME.copy()
    q[joint] = 0.0
    state = sing.evaluate(robot, q)
    assert state.manipulability == pytest.approx(0.0, abs=1e-6)
    assert state.damping == pytest.approx(config.DLS.max_damping, rel=1e-3)
    assert state.near_singularity


def test_damping_factor_profile():
    values = [sing.damping_factor(w)
              for w in np.linspace(0.0, 2 * THRESHOLD, 21)]
    assert values[0] == pytest.approx(config.DLS.max_damping)
    assert values[-1] == 0.0
    assert np.all(np.diff(values) <= 0)
    assert sing.damping_factor(THRESHOLD) == 0.0


def test_prediction_finds_approaching_singularity(robot):
    qd = np.zeros(6)
    qd[4] = -np.pi / 2  # joint 5 reaches zero after 1 s
    result = sing.predict(robot, HOME, qd, horizon=1.0, steps=20)
    assert len(result.manipulability) == 21
    assert result.minimum < THRESHOLD
    assert 0.5 < result.time_to_threshold <= 1.0


def test_prediction_when_not_moving(robot):
    result = sing.predict(robot, HOME, np.zeros(6))
    assert result.time_to_threshold is None
    assert np.ptp(result.manipulability) == pytest.approx(0.0, abs=1e-12)


def test_no_correction_away_from_singularity(robot):
    twist = [0.0, 0.0, -0.05, 0.0, 0.0, 0.0]
    step, state = sing.dls_step(robot, HOME, twist)
    plain = velocity.rmrc_step(robot, HOME, twist)
    assert state.damping == 0.0
    np.testing.assert_allclose(step.q, plain.q)


def test_dls_reduces_joint_speed(robot):
    q = near_wrist_singularity()
    twist = [0.05, 0.05, 0.05, 0.2, 0.2, 0.2]
    step, state = sing.dls_step(robot, q, twist)
    plain = velocity.rmrc_step(robot, q, twist)

    assert state.near_singularity
    assert state.damping > 0
    assert np.linalg.norm(step.qd) < np.linalg.norm(plain.qd)
    limits = np.asarray(config.ROBOT.joint_speed_limits)
    assert np.all(np.abs(step.qd) <= limits + 1e-9)


def test_bad_jacobian_raises():
    with pytest.raises(ValueError):
        sing.manipulability(np.eye(3))


def test_bad_horizon_raises(robot):
    with pytest.raises(ValueError):
        sing.predict(robot, HOME, np.zeros(6), horizon=0.0)