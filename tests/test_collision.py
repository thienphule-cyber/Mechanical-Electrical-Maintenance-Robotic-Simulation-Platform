"""Unit tests for collision.py."""

import numpy as np
import pytest
from spatialmath import SE3

import collision as col
import fk

FLOOR = col.Plane("floor", (0, 0, 0), (0, 0, 1))
UNIT_BOX = col.Box("box", (0, 0, 0), (1, 1, 1))
HOME = np.radians([-2, -57, 64, 83, 90, 88])


@pytest.fixture(scope="module")
def robot():
    return fk.create_robot(SE3(2.4, 0.0, 0.7))


def test_segment_plane_crossing():
    point = col.segment_plane_intersection((0, 0, -1), (0, 0, 1), FLOOR)
    np.testing.assert_allclose(point, [0, 0, 0])


def test_segment_plane_miss():
    assert col.segment_plane_intersection((0, 0, 1), (1, 0, 2), FLOOR) is None


@pytest.mark.parametrize("y, count", [(0.0, 2), (1.0, 1), (2.0, 0)])
def test_segment_sphere(y, count):
    points = col.segment_sphere_intersection(
        (-2, y, 0), (2, y, 0), (0, 0, 0), 1.0)
    assert len(points) == count


def test_point_segment_distance_uses_endpoint():
    assert col.point_segment_distance(
        (3, 0, 0), (0, 0, 0), (1, 0, 0)) == pytest.approx(2.0)


@pytest.mark.parametrize("p2, q2, expected", [
    ((0, -1, 1), (0, 1, 1), 1.0),   # skew
    ((-1, 2, 0), (1, 2, 0), 2.0),   # parallel
    ((0, -1, 0), (0, 1, 0), 0.0),   # crossing
    ((3, 0, 0), (4, 0, 0), 2.0),    # collinear, apart
])
def test_segment_segment_distance(p2, q2, expected):
    distance = col.segment_segment_distance((-1, 0, 0), (1, 0, 0), p2, q2)
    assert distance == pytest.approx(expected)


@pytest.mark.parametrize("p0, p1, expected", [
    ((-2, 0, 0), (2, 0, 0), True),        # through
    ((0, 0, 0), (0.1, 0, 0), True),       # inside
    ((-2, 2, 0), (2, 2, 0), False),       # beside
    ((0.6, 0, 0), (2, 0, 0), False),      # stops short
])
def test_segment_box(p0, p1, expected):
    assert col.segment_intersects_box(p0, p1, UNIT_BOX) is expected


def test_margin_and_radius_are_used():
    segment = col.Segment("s", np.array([0, 0, 0.1]),
                        np.array([1, 0, 0.1]), radius=0.05)
    assert not col.segment_collides(segment, FLOOR, margin=0.01)
    assert col.segment_collides(segment, FLOOR, margin=0.06)


def test_self_collision_detected():
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 0.5, 0],
                    [0.5, 0.5, 0], [0.5, -0.5, 0]], dtype=float)
    segments = [col.Segment(f"s{i}", points[i], points[i + 1], 0.05)
                for i in range(4)]
    assert ("s0", "s3") in col.self_collisions(segments)


def test_home_pose_is_clear(robot):
    hits = col.check_configuration(
        robot, HOME, col.maintenance_obstacles(), "nut_runner")
    assert hits == []


def test_obstacle_on_elbow_is_detected(robot):
    elbow = fk.joint_positions(robot, HOME)[2]
    sphere = col.Sphere("ball", tuple(elbow), 0.05)
    hits = col.check_configuration(robot, HOME, [sphere])
    assert any(name == "ball" for _, name in hits)


def test_tool_adds_a_segment(robot):
    assert len(col.robot_segments(robot, HOME)) == 6
    assert len(col.robot_segments(robot, HOME, "nut_runner")) == 7


def test_check_path_reports_first_hit(robot):
    turned = HOME.copy()
    turned[0] += np.radians(90)
    tcp = fk.forward_kinematics(robot, turned, "nut_runner").t
    sphere = col.Sphere("ball", tuple(tcp), 0.02)
    index, hits = col.check_path(
        robot, [HOME, turned], [sphere], "nut_runner")
    assert index == 1
    assert ("tool", "ball") in hits


def test_zero_normal_raises():
    with pytest.raises(ValueError):
        col.signed_distance((0, 0, 0), col.Plane("bad", (0, 0, 0), (0, 0, 0)))


def test_unknown_obstacle_raises():
    segment = col.Segment("s", np.zeros(3), np.ones(3), 0.05)
    with pytest.raises(TypeError):
        col.segment_collides(segment, "wall")