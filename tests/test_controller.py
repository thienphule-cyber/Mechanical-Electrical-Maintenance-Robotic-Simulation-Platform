"""Unit tests for controller.py."""

import numpy as np
import pytest
from spatialmath import SE3

import collision
import config
import controller as ctl
import fk

HOME = np.radians([-2, -57, 64, 83, 90, 88])
GOAL = HOME + np.radians([20, 5, -5, 0, 0, 10])
TOOL = "nut_runner"


@pytest.fixture(scope="module")
def robot():
    return fk.create_robot(SE3(2.4, 0.0, 0.7))


def make(robot, **kwargs):
    kwargs.setdefault("obstacles", [])
    kwargs.setdefault("tool", TOOL)
    return ctl.MotionController(robot, HOME, **kwargs)


def test_pid_zero_error_gives_feedforward():
    pid = ctl.PIDController()
    ff = np.full(6, 0.1)
    np.testing.assert_allclose(pid.update(HOME, HOME, ff, ff, 0.02), ff)


def test_pid_output_is_limited_without_windup():
    pid = ctl.PIDController()
    zero = np.zeros(6)
    output = pid.update(np.full(6, 100.0), zero, zero, zero, 0.02)
    np.testing.assert_allclose(output, config.ROBOT.joint_speed_limits)
    np.testing.assert_allclose(pid.integral, 0)


def test_integral_removes_disturbance():
    errors = {}
    for ki in (0.0, 4.0):
        pid = ctl.PIDController(ki=np.full(6, ki))
        plant = ctl.JointPlant(np.zeros(6), disturbance=np.full(6, 0.05))
        zero = np.zeros(6)
        for _ in range(500):
            plant.step(pid.update(zero, plant.q, zero, plant.qd, 0.02), 0.02)
        errors[ki] = np.max(np.abs(plant.q))
    assert errors[4.0] < 0.1 * errors[0.0]


def test_move_joints_reaches_goal(robot):
    calls = []
    motion = make(robot, on_step=calls.append)
    result = motion.move_joints(GOAL)
    assert result.success
    assert result.max_error < 0.1
    np.testing.assert_allclose(motion.q, GOAL, atol=motion.tolerance)
    assert len(calls) == len(result.t) - 1


def test_move_to_pose(robot):
    motion = make(robot, obstacles=collision.maintenance_obstacles())
    target = SE3(1.6, -0.1, 0.95) * SE3.Rx(np.pi)
    assert motion.move_to_pose(target).success
    np.testing.assert_allclose(motion.pose().t, target.t, atol=5e-3)


def test_move_linear(robot):
    motion = make(robot)
    target = SE3(0.0, 0.0, -0.08) * motion.pose()
    assert motion.move_linear(target).success
    np.testing.assert_allclose(motion.pose().t, target.t, atol=5e-3)


def test_move_velocity(robot):
    motion = make(robot)
    start = motion.pose().t
    assert motion.move_velocity([0, 0, -0.05, 0, 0, 0], 1.0).success
    np.testing.assert_allclose(
        motion.pose().t - start, [0, 0, -0.05], atol=5e-3)


def test_collision_rejects_motion(robot):
    tcp = fk.forward_kinematics(robot, GOAL, TOOL).t
    ball = collision.Sphere("ball", tuple(tcp), 0.03)
    motion = make(robot, obstacles=[ball])
    with pytest.raises(ctl.MotionRejected):
        motion.move_joints(GOAL)
    np.testing.assert_allclose(motion.q, HOME)


def test_unreachable_pose_is_rejected(robot):
    with pytest.raises(ctl.MotionRejected):
        make(robot).move_to_pose(SE3(9.0, 0.0, 0.5))


def test_unknown_tool_raises(robot):
    with pytest.raises(ValueError):
        make(robot, tool="hammer")