"""Unit tests for config.py."""

import math
from dataclasses import FrozenInstanceError

import pytest

import config


def test_joint_tuples_match_dof():
    robot, pid = config.ROBOT, config.PID
    for values in (robot.joint_limits, robot.joint_speed_limits,
                pid.kp, pid.ki, pid.kd):
        assert len(values) == robot.dof


def test_robot_matches_datasheet():
    robot = config.ROBOT
    assert robot.reach == pytest.approx(1.300)
    assert robot.max_payload == pytest.approx(12.0)
    assert math.degrees(robot.joint_limits[2]) == pytest.approx(166)
    assert math.degrees(robot.joint_speed_limits[0]) == pytest.approx(120)


def test_link_lengths_match_workspace():
    robot, workspace = config.ROBOT, config.WORKSPACE
    arm = robot.upper_arm_length + robot.forearm_length
    assert arm == pytest.approx(workspace.max_radius_6dof)
    assert arm + robot.wrist_length == pytest.approx(robot.reach)


def test_camera_intrinsics_are_valid():
    camera = config.CAMERA
    assert camera.fx > 0 and camera.fy > 0
    assert 0 < camera.cx < camera.width
    assert 0 < camera.cy < camera.height
    assert camera.width * camera.height / 1e6 == pytest.approx(
        camera.megapixels, rel=0.02)


def test_control_parameters_are_positive():
    assert config.RMRC.dt > 0
    assert config.RMRC.max_linear_speed > 0
    assert config.RMRC.max_angular_speed > 0
    assert config.DLS.manipulability_threshold > 0
    assert config.DLS.max_damping > 0


def test_ekf_thresholds_are_ordered():
    ekf = config.EKF
    assert 0 < ekf.fault_condition < ekf.warning_condition < 1
    assert ekf.measurement_noise > 0


def test_five_unique_tasks_within_payload():
    names = [task.name for task in config.TASKS]
    assert len(names) == 5
    assert len(set(names)) == 5
    for task in config.TASKS:
        assert task.total_mass <= config.ROBOT.max_payload, task.name


def test_config_is_read_only():
    with pytest.raises(FrozenInstanceError):
        config.ROBOT.reach = 2.0