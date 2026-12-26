"""Forward kinematics for the OMRON TM12 (standard DH convention).

Units: metres and radians.
"""

import numpy as np
from spatialmath import SE3

from ir_support_extra_robots.robots import OmronTM12

import config

# Distance from the flange to the tool centre point, along the flange Z axis.
# Values follow the models in get_stl.py.
TOOL_LENGTHS = {
    "flange": 0.0,
    "nut_runner": 0.200,
    "fine_gripper": 0.112,
    "wide_gripper": 0.201,
}


def create_robot(base=None):
    """Return a TM12 model, optionally placed at the SE3 pose 'base'."""
    if base is None:
        return OmronTM12()
    return OmronTM12(base=base)


def validate_q(q, dof=config.ROBOT.dof):
    """Return q as a float array, or raise ValueError."""
    q = np.asarray(q, dtype=float)
    if q.shape != (dof,):
        raise ValueError(f"q must have shape ({dof},), got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("q must contain only finite values")
    return q


def within_joint_limits(q):
    """True if every joint is inside the datasheet range."""
    q = validate_q(q)
    limits = np.asarray(config.ROBOT.joint_limits)
    return bool(np.all(np.abs(q) <= limits + 1e-9))


def dh_transform(theta, d, a, alpha):
    """Standard DH matrix: Rz(theta) Tz(d) Tx(a) Rx(alpha)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def link_frames(robot, q):
    """Return the 4x4 world poses of the base and of every joint frame."""
    q = validate_q(q, robot.n)
    T = np.array(robot.base.A)
    frames = [T.copy()]
    for link, qi in zip(robot.links, q):
        T = T @ dh_transform(qi + link.offset, link.d, link.a, link.alpha)
        frames.append(T.copy())
    return frames


def forward_kinematics(robot, q, tool="flange"):
    """Return the SE3 world pose of the tool centre point."""
    if tool not in TOOL_LENGTHS:
        raise ValueError(f"Unknown tool: {tool}")
    flange = link_frames(robot, q)[-1] @ np.array(robot.tool.A)
    tool_offset = np.eye(4)
    tool_offset[2, 3] = TOOL_LENGTHS[tool]
    return SE3(flange @ tool_offset, check=False)


def joint_positions(robot, q):
    """Return an (n + 1, 3) array of frame origins, for collision checks."""
    return np.array([T[:3, 3] for T in link_frames(robot, q)])