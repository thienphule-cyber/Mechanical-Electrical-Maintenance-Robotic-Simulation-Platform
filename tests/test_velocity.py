"""Unit tests for velocity.py."""

import numpy as np
import pytest
from spatialmath import SE3

import config
import fk
import ik
import traj
import velocity

HOME = np.radians([-2, -57, 64, 83, 90, 88])
TOOL = "nut_runner"


@pytest.fixture(scope="module")
def robot():
    return fk.create_robot(SE3(2.4, 0.0, 0.7))


def test_clamp_twist():
    twist = velocity.clamp_twist([3.0, 4.0, 0.0, 0.0, 0.0, 2.0])
    assert np.linalg.norm(twist[:3]) == pytest.approx(
        config.RMRC.max_linear_speed)
    assert np.linalg.norm(twist[3:]) == pytest.approx(
        config.RMRC.max_angular_speed)
    np.testing.assert_allclose(twist[:2] / twist[1], [0.75, 1.0])


@pytest.mark.parametrize("axis", range(6))
def test_each_twist_component(robot, axis):
    twist = np.zeros(6)
    twist[axis] = 0.05
    dt = 0.01
    result = velocity.rmrc_step(robot, HOME, twist, dt, TOOL)
    assert result.scale == pytest.approx(1.0)
    np.testing.assert_allclose(result.twist, twist, atol=1e-8)

    before = fk.forward_kinematics(robot, HOME, TOOL).A
    after = fk.forward_kinematics(robot, result.q, TOOL).A
    np.testing.assert_allclose(
        ik.pose_error(before, after) / dt, twist, atol=1e-3)


def test_zero_twist_does_not_move(robot):
    result = velocity.rmrc_step(robot, HOME, np.zeros(6))
    np.testing.assert_allclose(result.q, HOME, atol=1e-12)


def test_speed_limit_keeps_direction(robot):
    twist = np.array([0.1, 0.0, 0.05, 0.0, 0.0, 0.0])
    result = velocity.rmrc_step(
        robot, HOME, twist, tool=TOOL, speed_scale=0.001)
    assert result.scale < 1
    limits = 0.001 * np.asarray(config.ROBOT.joint_speed_limits)
    assert np.all(np.abs(result.qd) <= limits + 1e-12)
    np.testing.assert_allclose(result.twist, twist * result.scale, atol=1e-8)


def test_speed_limits_near_singularity(robot):
    q = HOME.copy()
    q[4] = 0.001  # wrist close to singular
    limits = np.asarray(config.ROBOT.joint_speed_limits)
    for axis in range(6):
        result = velocity.rmrc_step(robot, q, 0.2 * np.eye(6)[axis])
        assert np.all(np.abs(result.qd) <= limits + 1e-9)


def test_damping_reduces_joint_speed(robot):
    q = HOME.copy()
    q[4] = 0.001
    J = ik.jacobian(robot, q)
    twist = np.array([0.0, 0.0, 0.0, 0.1, 0.1, 0.1])
    plain = velocity.joint_velocity(J, twist)
    damped = velocity.joint_velocity(J, twist, damping=0.1)
    assert np.linalg.norm(damped) < np.linalg.norm(plain)


def test_joint_position_limit(robot):
    q = HOME.copy()
    q[5] = config.ROBOT.joint_limits[5] - 1e-4
    scales = []
    for sign in (1.0, -1.0):
        twist = [0, 0, 0, 0, 0, sign * 0.5]
        result = velocity.rmrc_step(robot, q, twist, tool=TOOL)
        assert fk.within_joint_limits(result.q)
        scales.append(result.scale)
    assert min(scales) < 1


def test_move_velocity_straight_down(robot):
    q_path, qd_path = velocity.move_velocity(
        robot, HOME, [0, 0, -0.05, 0, 0, 0], duration=1.0, tool=TOOL)
    assert q_path.shape == (51, 6)
    assert qd_path.shape == (50, 6)

    start = fk.forward_kinematics(robot, q_path[0], TOOL).t
    end = fk.forward_kinematics(robot, q_path[-1], TOOL).t
    np.testing.assert_allclose(end - start, [0, 0, -0.05], atol=1e-3)


def test_follow_trajectory(robot):
    start = fk.forward_kinematics(robot, HOME, TOOL)
    end = SE3(0.05, 0.05, -0.10) * start
    path = traj.cartesian_trajectory(start, end)
    q_path = velocity.follow_trajectory(robot, path, HOME, TOOL)

    assert len(q_path) == len(path.t)
    reached = fk.forward_kinematics(robot, q_path[-1], TOOL)
    error = ik.pose_error(reached.A, end.A)
    assert np.linalg.norm(error[:3]) < 1e-3
    assert np.linalg.norm(error[3:]) < 0.01


@pytest.mark.parametrize("twist", [np.zeros(5), [np.nan] * 6])
def test_invalid_twist_raises(robot, twist):
    with pytest.raises(ValueError):
        velocity.rmrc_step(robot, HOME, twist)


def test_invalid_dt_raises(robot):
    with pytest.raises(ValueError):
        velocity.rmrc_step(robot, HOME, np.zeros(6), dt=0.0)