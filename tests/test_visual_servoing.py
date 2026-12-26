"""Unit tests for visual_servoing.py."""

import numpy as np
import pytest
from spatialmath import SE3

import config
import fk
import ik
import velocity
import visual_servoing as vs


@pytest.fixture(scope="module")
def robot():
    return fk.create_robot(SE3(*vs.ROBOT_BASE))


@pytest.fixture(scope="module")
def q0(robot):
    return vs.start_configuration(robot)


@pytest.fixture(scope="module")
def sensor():
    return vs.BoardCamera()


def test_camera_offset(robot, q0):
    flange = fk.forward_kinematics(robot, q0).t
    camera = vs.camera_pose(robot, q0)[:3, 3]
    assert np.linalg.norm(camera - flange) == pytest.approx(
        np.linalg.norm(config.CAMERA.flange_to_camera_xyz))


def test_zero_error_at_goal():
    translation, rotation = vs.pbvs_error(vs.desired_view())
    np.testing.assert_allclose(translation, 0, atol=1e-12)
    np.testing.assert_allclose(rotation, 0, atol=1e-12)


def test_image_pose_matches_truth(robot, q0, sensor):
    T_wc = vs.camera_pose(robot, q0)
    estimate, corners = sensor.measure(sensor.capture(T_wc))
    assert estimate is not None
    assert len(corners) == len(vs.cal.board_points())

    error = ik.pose_error(estimate, sensor.true_view(T_wc))
    assert np.linalg.norm(error[:3]) < 0.003
    assert np.linalg.norm(error[3:]) < np.radians(1.0)


def test_blank_image_gives_no_pose(sensor):
    width, height = sensor.camera.image_size
    blank = np.full((height, width), 255, np.uint8)
    assert sensor.measure(blank) == (None, None)


def test_camera_rotates_about_its_own_origin(robot, q0):
    dt = 0.01
    twist = vs.flange_twist(robot, q0, np.array([0, 0, 0, 0, 0, 0.3]))
    q1 = velocity.rmrc_step(robot, q0, twist, dt).q
    moved = vs.camera_pose(robot, q1)[:3, 3] - vs.camera_pose(robot, q0)[:3, 3]
    assert np.linalg.norm(moved) < 1e-4


def test_control_converges_with_true_pose(robot, q0, sensor):
    result = vs.run(robot, q0, sensor, use_images=False)
    assert result.success, result.reason
    assert result.position_errors[-1] <= config.SERVO.position_tolerance
    assert result.orientation_errors[-1] <= config.SERVO.orientation_tolerance
    assert result.position_errors[-1] < result.position_errors[0]


def test_control_converges_with_images(robot, q0, sensor):
    frames = []
    result = vs.run(robot, q0, sensor, dt=0.05, gain=3.0, max_steps=120,
                    on_frame=lambda q, view: frames.append(view.shape))
    assert result.success, result.reason
    width, height = sensor.camera.image_size
    assert frames[0] == (height, width, 3)


def test_callback_can_stop(robot, q0, sensor):
    result = vs.run(robot, q0, sensor, use_images=False,
                    on_frame=lambda q, view: False)
    assert not result.success
    assert result.reason == "stopped"


def test_lost_target(robot, q0):
    far_board = vs.BoardCamera(vs.board_pose((3.5, 2.0, 0.0)))
    result = vs.run(robot, q0, far_board)
    assert result.reason == "target lost"
    assert len(result.q_path) == 1