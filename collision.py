"""Collision detection with line, plane and sphere intersections.

The robot is approximated by line segments with a radius (capsules).
This is a simplified model, not an exact mesh check. Units: metres.
"""

from dataclasses import dataclass

import numpy as np

import config
import fk

EPS = 1e-12
# Assumed radius of each of the six links, base to wrist
LINK_RADII = (0.09, 0.09, 0.07, 0.055, 0.055, 0.045)
TOOL_RADIUS = 0.035


@dataclass(frozen=True)
class Plane:
    name: str
    point: tuple
    normal: tuple  # points towards the free side


@dataclass(frozen=True)
class Sphere:
    name: str
    center: tuple
    radius: float


@dataclass(frozen=True)
class Box:
    """Axis-aligned box, bounded by six planes."""
    name: str
    center: tuple
    size: tuple


@dataclass(frozen=True)
class Segment:
    name: str
    start: np.ndarray
    end: np.ndarray
    radius: float


def _vec(value):
    return np.asarray(value, dtype=float)


def _unit(normal):
    n = _vec(normal)
    length = np.linalg.norm(n)
    if length < EPS:
        raise ValueError("plane normal must not be zero")
    return n / length


# ------------------------------------------------------------ intersections
def signed_distance(point, plane):
    """Positive on the free side of the plane."""
    return float(np.dot(_vec(point) - _vec(plane.point), _unit(plane.normal)))


def segment_plane_intersection(p0, p1, plane):
    """Intersection point of a segment and a plane, or None.

    A segment lying in the plane returns its start point.
    """
    d0 = signed_distance(p0, plane)
    d1 = signed_distance(p1, plane)
    if abs(d0) < EPS:
        return _vec(p0).copy()
    if d0 * d1 > 0:
        return None
    t = d0 / (d0 - d1)
    return _vec(p0) + t * (_vec(p1) - _vec(p0))


def segment_sphere_intersection(p0, p1, center, radius):
    """Points where a segment crosses the sphere surface (0, 1 or 2)."""
    p0, d, center = _vec(p0), _vec(p1) - _vec(p0), _vec(center)
    f = p0 - center
    a = d @ d
    if a < EPS:
        return []
    b = 2 * f @ d
    c = f @ f - radius**2
    disc = b * b - 4 * a * c
    if disc < 0:
        return []
    root = np.sqrt(disc)
    values = {(-b - root) / (2 * a), (-b + root) / (2 * a)}
    return [p0 + t * d for t in sorted(values) if 0 <= t <= 1]


def point_segment_distance(point, p0, p1):
    point, p0, d = _vec(point), _vec(p0), _vec(p1) - _vec(p0)
    a = d @ d
    t = 0.0 if a < EPS else np.clip((point - p0) @ d / a, 0.0, 1.0)
    return float(np.linalg.norm(point - (p0 + t * d)))


def segment_segment_distance(p1, q1, p2, q2):
    """Shortest distance between two segments."""
    p1, q1, p2, q2 = map(_vec, (p1, q1, p2, q2))
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < EPS:
        return point_segment_distance(p1, p2, q2)
    if e < EPS:
        return point_segment_distance(p2, p1, q1)

    b, c = d1 @ d2, d1 @ r
    denom = a * e - b * b
    s = np.clip((b * f - c * e) / denom, 0, 1) if denom > EPS else 0.0
    t = (b * s + f) / e
    if t < 0:
        t, s = 0.0, np.clip(-c / a, 0, 1)
    elif t > 1:
        t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm((p1 + s * d1) - (p2 + t * d2)))


def segment_intersects_box(p0, p1, box, inflate=0.0):
    """Clip the segment against the six planes of an inflated box."""
    p0, p1 = _vec(p0), _vec(p1)
    half = _vec(box.size) / 2 + inflate
    t_min, t_max = 0.0, 1.0

    for axis in range(3):
        for sign in (-1.0, 1.0):
            normal = np.zeros(3)
            normal[axis] = sign  # outward normal of this face
            face = Plane("face", _vec(box.center) + normal * half[axis],
                        normal)
            d0 = signed_distance(p0, face)
            d1 = signed_distance(p1, face)
            if d0 > 0 and d1 > 0:
                return False  # completely outside this face
            if d0 > 0:
                t_min = max(t_min, d0 / (d0 - d1))
            elif d1 > 0:
                t_max = min(t_max, d0 / (d0 - d1))
    return t_min <= t_max


# -------------------------------------------------------------------- robot
def segment_collides(segment, obstacle,
                    margin=config.WORKSPACE.safety_distance):
    """True if the capsule comes within 'margin' of the obstacle."""
    clearance = segment.radius + margin
    if isinstance(obstacle, Plane):
        lowest = min(signed_distance(segment.start, obstacle),
                    signed_distance(segment.end, obstacle))
        return lowest <= clearance
    if isinstance(obstacle, Sphere):
        distance = point_segment_distance(
            obstacle.center, segment.start, segment.end)
        return distance <= obstacle.radius + clearance
    if isinstance(obstacle, Box):
        return segment_intersects_box(
            segment.start, segment.end, obstacle, inflate=clearance)
    raise TypeError(f"Unsupported obstacle: {type(obstacle).__name__}")


def robot_segments(robot, q, tool="flange"):
    """Segments joining the joint frames, plus the tool if fitted."""
    points = fk.joint_positions(robot, q)
    segments = [Segment(f"link{i + 1}", points[i], points[i + 1], radius)
                for i, radius in enumerate(LINK_RADII)]
    if fk.TOOL_LENGTHS[tool] > 0:
        tcp = fk.forward_kinematics(robot, q, tool).t
        segments.append(Segment("tool", points[-1], tcp, TOOL_RADIUS))
    return segments


def self_collisions(segments):
    """Pairs of segments that overlap and are far apart along the arm."""
    lengths = [np.linalg.norm(s.end - s.start) for s in segments]
    hits = []
    for i, first in enumerate(segments):
        for j in range(i + 2, len(segments)):
            second = segments[j]
            reach = first.radius + second.radius
            # Close neighbours always overlap near their joints
            if sum(lengths[i + 1:j]) <= reach:
                continue
            distance = segment_segment_distance(
                first.start, first.end, second.start, second.end)
            if distance < reach:
                hits.append((first.name, second.name))
    return hits


def check_configuration(robot, q, obstacles, tool="flange",
                        margin=config.WORKSPACE.safety_distance):
    """Return a list of colliding (name, name) pairs. Empty means clear."""
    segments = robot_segments(robot, q, tool)
    hits = self_collisions(segments)
    # link1 sits on the stand, so it is not checked against the environment
    for segment in segments[1:]:
        for obstacle in obstacles:
            if segment_collides(segment, obstacle, margin):
                hits.append((segment.name, obstacle.name))
    return hits


def check_path(robot, q_path, obstacles, tool="flange",
            margin=config.WORKSPACE.safety_distance):
    """Return (index, hits) of the first colliding sample, or None."""
    for index, q in enumerate(q_path):
        hits = check_configuration(robot, q, obstacles, tool, margin)
        if hits:
            return index, hits
    return None


def maintenance_obstacles():
    """Simplified obstacles that follow the layout in simulation.py."""
    return [
        Plane("floor", (0.0, 0.0, config.WORKSPACE.floor_z), (0.0, 0.0, 1.0)),
        Box("cabin", (0.0, 0.0, 0.94), (1.80, 1.34, 0.90)),
        Box("front_panel", (1.86, 0.0, 0.64), (0.08, 1.22, 0.30)),
        Box("left_fender", (1.39, 0.64, 0.67), (1.02, 0.08, 0.36)),
        Box("right_fender", (1.39, -0.64, 0.67), (1.02, 0.08, 0.36)),
        Box("engine_block", (1.15, 0.0, 0.60), (0.30, 0.40, 0.20)),
        Box("battery", (1.45, 0.30, 0.61), (0.24, 0.13, 0.21)),
    ]