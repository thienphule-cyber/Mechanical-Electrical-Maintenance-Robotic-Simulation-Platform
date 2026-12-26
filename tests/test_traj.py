"""Unit tests for traj.py."""

import numpy as np
import pytest
from spatialmath import SE3

import config
import fk
import ik
import traj

HOME = np.radians([-2, -57, 64, 83, 90, 88])
GOAL = np.radians([30, -30, 80, 40, 90, 60])


def test_quintic_boundary_conditions():
    s, ds, dds = traj.quintic([0.0, 0.5, 1.0])
    np.testing.assert_allclose(s, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(ds, [0.0, traj.PEAK_RATE, 0.0])
    np.testing.assert_allclose(dds, [0.0, 0.0, 0.0], atol=1e-12)


def test_joint_endpoints_and_rest():
    path = traj.joint_trajectory(HOME, GOAL)
    np.testing.assert_allclose(path.q[0], HOME)
    np.testing.assert_allclose(path.q[-1], GOAL)
    for values in (path.qd, path.qdd):
        np.testing.assert_allclose(values[[0, -1]], 0, atol=1e-9)


def test_joint_time_spacing():
    path = traj.joint_trajectory(HOME, GOAL)
    np.testing.assert_allclose(np.diff(path.t), config.RMRC.dt)


def test_joint_speed_limits_respected():
    path = traj.joint_trajectory(HOME, GOAL, speed_scale=0.5)
    limits = 0.5 * np.asarray(config.ROBOT.joint_speed_limits)
    assert np.all(np.abs(path.qd) <= limits + 1e-9)


def test_joint_velocity_matches_positions():
    path = traj.joint_trajectory(HOME, GOAL)
    numeric = np.gradient(path.q, config.RMRC.dt, axis=0)
    np.testing.assert_allclose(numeric[1:-1], path.qd[1:-1], atol=0.01)


def test_zero_motion():
    path = traj.joint_trajectory(HOME, HOME)
    assert len(path.t) == 2
    np.testing.assert_allclose(path.qd, 0)


def test_short_duration_raises():
    with pytest.raises(ValueError):
        traj.joint_trajectory(HOME, GOAL, duration=0.05)


def test_outside_limits_raises():
    bad = HOME.copy()
    bad[2] = np.radians(170)
    with pytest.raises(ValueError):
        traj.joint_trajectory(HOME, bad)


@pytest.mark.parametrize("scale", [0.0, 1.5])
def test_bad_speed_scale_raises(scale):
    with pytest.raises(ValueError):
        traj.joint_trajectory(HOME, GOAL, speed_scale=scale)


def test_waypoints():
    path = traj.waypoint_trajectory([HOME, GOAL, HOME])
    np.testing.assert_allclose(path.q[0], HOME)
    np.testing.assert_allclose(path.q[-1], HOME)
    np.testing.assert_allclose(np.diff(path.t), config.RMRC.dt)
    assert np.any(np.all(np.isclose(path.q, GOAL), axis=1))


def test_one_waypoint_raises():
    with pytest.raises(ValueError):
        traj.waypoint_trajectory([HOME])


def test_cartesian_endpoints_and_straight_line():
    start = SE3(1.0, 0.0, 0.5) * SE3.Rx(np.pi)
    end = SE3(1.2, 0.3, 0.7) * SE3.Rx(np.pi) * SE3.Rz(0.5)
    path = traj.cartesian_trajectory(start, end)

    np.testing.assert_allclose(path.poses[0], start.A, atol=1e-9)
    np.testing.assert_allclose(path.poses[-1], end.A, atol=1e-9)

    direction = (end.t - start.t) / np.linalg.norm(end.t - start.t)
    offsets = path.poses[:, :3, 3] - start.t
    np.testing.assert_allclose(np.cross(offsets, direction), 0, atol=1e-9)


def test_cartesian_speed_limits():
    start = SE3(1.0, 0.0, 0.5)
    end = SE3(1.5, 0.2, 0.5) * SE3.Rz(1.0)
    path = traj.cartesian_trajectory(start, end)
    linear = np.linalg.norm(path.twist[:, :3], axis=1)
    angular = np.linalg.norm(path.twist[:, 3:], axis=1)
    assert linear.max() <= config.RMRC.max_linear_speed + 1e-9
    assert angular.max() <= config.RMRC.max_angular_speed + 1e-9


def test_cartesian_twist_matches_poses():
    start = SE3(1.0, 0.0, 0.5) * SE3.Rx(0.3)
    end = SE3(1.2, 0.1, 0.6) * SE3.Ry(0.4)
    path = traj.cartesian_trajectory(start, end)
    for i in range(1, len(path.t) - 1):
        numeric = ik.pose_error(
            path.poses[i - 1], path.poses[i + 1]) / (2 * config.RMRC.dt)
        np.testing.assert_allclose(numeric, path.twist[i], atol=0.01)


def test_cartesian_to_joint_follows_path():
    robot = fk.create_robot(SE3(2.4, 0.0, 0.7))
    start = fk.forward_kinematics(robot, HOME, "nut_runner")
    end = SE3(0.0, 0.0, -0.10) * start  # move 100 mm down in the world
    path = traj.cartesian_trajectory(start, end)
    q_path = traj.cartesian_to_joint(robot, path, HOME, "nut_runner")

    assert q_path.shape == (len(path.t), 6)
    assert np.max(np.abs(np.diff(q_path, axis=0))) < 0.1  # no jumps
    reached = fk.forward_kinematics(robot, q_path[-1], "nut_runner")
    np.testing.assert_allclose(reached.t, end.t, atol=1e-4)