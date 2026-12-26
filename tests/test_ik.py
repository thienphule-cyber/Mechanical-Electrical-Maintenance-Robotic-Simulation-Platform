"""Unit tests for ik.py."""

import numpy as np
import pytest
from spatialmath import SE3

import fk
import ik

BASE = SE3(2.4, 0.0, 0.7)
HOME = np.radians([-2, -57, 64, 83, 90, 88])


@pytest.fixture(scope="module")
def robot():
    return fk.create_robot()


def regular_configurations(count=10):
    """Random joint vectors kept away from the main singularities."""
    rng = np.random.default_rng(7)
    low = np.radians([-150, -90, 30, -90, 30, -150])
    high = np.radians([150, 30, 130, 90, 150, 150])
    return rng.uniform(low, high, size=(count, 6))


def test_pose_error_is_zero_for_same_pose():
    pose = SE3(1.0, 0.2, 0.3) * SE3.Rx(0.4)
    np.testing.assert_allclose(ik.pose_error(pose.A, pose.A), 0, atol=1e-10)


def test_jacobian_matches_finite_difference(robot):
    q = regular_configurations(1)[0]
    J = ik.jacobian(robot, q, "nut_runner")
    h = 1e-6
    for i in range(robot.n):
        dq = np.zeros(robot.n)
        dq[i] = h
        before = fk.forward_kinematics(robot, q - dq, "nut_runner").A
        after = fk.forward_kinematics(robot, q + dq, "nut_runner").A
        np.testing.assert_allclose(
            ik.pose_error(before, after) / (2 * h), J[:, i], atol=1e-5)


@pytest.mark.parametrize("q_true", regular_configurations())
def test_round_trip(robot, q_true):
    target = fk.forward_kinematics(robot, q_true)
    result = ik.inverse_kinematics(robot, target)
    assert result.success
    assert fk.within_joint_limits(result.q)
    reached = fk.forward_kinematics(robot, result.q)
    error = ik.pose_error(reached.A, target.A)
    assert np.linalg.norm(error[:3]) <= 1e-4
    assert np.linalg.norm(error[3:]) <= 1e-3


def test_nearby_seed_stays_close(robot):
    q_true = regular_configurations(1)[0]
    target = fk.forward_kinematics(robot, q_true)
    result = ik.inverse_kinematics(robot, target, q0=q_true + 0.05)
    assert result.success
    np.testing.assert_allclose(result.q, q_true, atol=0.01)


def test_engine_bay_target_with_tool():
    robot = fk.create_robot(BASE)
    target = SE3(1.6, -0.1, 0.9) * SE3.Rx(np.pi)  # tool pointing down
    result = ik.inverse_kinematics(robot, target, q0=HOME, tool="nut_runner")
    assert result.success
    tcp = fk.forward_kinematics(robot, result.q, "nut_runner")
    np.testing.assert_allclose(tcp.t, target.t, atol=1e-4)


def test_unreachable_target_fails(robot):
    result = ik.inverse_kinematics(
        robot, SE3(3.0, 0.0, 0.5), restarts=2, max_iterations=60)
    assert not result.success
    assert result.position_error > 1.0
    assert fk.within_joint_limits(result.q)


def test_apply_joint_limits():
    q = ik.apply_joint_limits(np.radians([300, 200, 200, 0, 0, -300]))
    np.testing.assert_allclose(
        np.degrees(q), [-60, -160, -160, 0, 0, 60], atol=1e-8)
    assert fk.within_joint_limits(q)


def test_invalid_target_raises(robot):
    with pytest.raises(ValueError):
        ik.inverse_kinematics(robot, np.eye(3))


def test_invalid_seed_raises(robot):
    with pytest.raises(ValueError):
        ik.inverse_kinematics(robot, SE3(0.5, 0.0, 0.5), q0=np.zeros(5))