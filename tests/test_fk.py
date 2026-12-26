"""Unit tests for fk.py."""

import numpy as np
import pytest
from spatialmath import SE3

import config
import fk


@pytest.fixture(scope="module")
def robot():
    return fk.create_robot()


def random_configurations(count=50):
    """Reproducible random joint vectors inside the datasheet limits."""
    rng = np.random.default_rng(42)
    limits = np.asarray(config.ROBOT.joint_limits)
    return rng.uniform(-limits, limits, size=(count, config.ROBOT.dof))


def test_dh_transform_identity():
    np.testing.assert_allclose(fk.dh_transform(0, 0, 0, 0), np.eye(4))


def test_model_has_six_joints(robot):
    assert robot.n == config.ROBOT.dof


def test_matches_toolbox_fkine(robot):
    for q in random_configurations():
        np.testing.assert_allclose(
            fk.forward_kinematics(robot, q).A, robot.fkine(q).A, atol=1e-8)


def test_model_link_lengths_match_datasheet(robot):
    links = robot.links
    assert abs(links[0].d) == pytest.approx(config.ROBOT.base_height, abs=1e-3)
    assert abs(links[1].a) == pytest.approx(
        config.ROBOT.upper_arm_length, abs=1e-3)
    assert abs(links[2].a) == pytest.approx(
        config.ROBOT.forearm_length, abs=1e-3)


def test_zero_pose(robot):
    position = fk.forward_kinematics(robot, np.zeros(6)).t
    assert position[0] == pytest.approx(-1.194, abs=1e-3)
    assert position[2] == pytest.approx(0.059, abs=1e-3)


def test_base_offset_is_applied():
    offset = np.array([2.4, 0.0, 0.7])
    q = np.radians([10, -30, 60, 20, 90, 0])
    at_origin = fk.forward_kinematics(fk.create_robot(), q).t
    moved = fk.forward_kinematics(fk.create_robot(SE3(*offset)), q).t
    np.testing.assert_allclose(moved, at_origin + offset, atol=1e-8)


def test_simulation_home_pose():
    robot = fk.create_robot(SE3(2.4, 0.0, 0.7))
    pose = fk.forward_kinematics(robot, np.radians([-2, -57, 64, 83, 90, 88]))
    np.testing.assert_allclose(pose.t, [1.6, -0.1, 1.1], atol=0.03)
    np.testing.assert_allclose(pose.A[:3, 2], [0, 0, -1], atol=0.05)


@pytest.mark.parametrize("tool", fk.TOOL_LENGTHS)
def test_tool_offset_along_flange_z(robot, tool):
    q = random_configurations(1)[0]
    flange = fk.forward_kinematics(robot, q)
    tcp = fk.forward_kinematics(robot, q, tool)
    expected = flange.t + fk.TOOL_LENGTHS[tool] * flange.A[:3, 2]
    np.testing.assert_allclose(tcp.t, expected, atol=1e-8)


def test_rotation_matrix_is_valid(robot):
    for q in random_configurations(10):
        R = fk.forward_kinematics(robot, q).A[:3, :3]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-8)
        assert np.linalg.det(R) == pytest.approx(1.0)


def test_joint_positions_shape(robot):
    assert fk.joint_positions(robot, np.zeros(6)).shape == (7, 3)


def test_joint_limits():
    assert fk.within_joint_limits(np.zeros(6))
    q = np.zeros(6)
    q[2] = np.radians(170)  # joint 3 limit is +/-166 degrees
    assert not fk.within_joint_limits(q)


@pytest.mark.parametrize("bad_q", [np.zeros(5), [np.nan] * 6])
def test_invalid_q_raises(robot, bad_q):
    with pytest.raises(ValueError):
        fk.forward_kinematics(robot, bad_q)


def test_unknown_tool_raises(robot):
    with pytest.raises(ValueError):
        fk.forward_kinematics(robot, np.zeros(6), "hammer")