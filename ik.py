"""Numerical inverse kinematics using damped least squares.

Units: metres and radians. Targets are SE3 poses in the world frame.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from spatialmath import SE3

import config
import fk


@dataclass(frozen=True)
class IKResult:
    success: bool
    q: np.ndarray
    position_error: float     # metres
    orientation_error: float  # radians
    iterations: int           # total over all attempts


def pose_error(current, target):
    """6-vector [position, rotation vector] from current to target (world)."""
    Tc, Tt = np.asarray(current), np.asarray(target)
    position = Tt[:3, 3] - Tc[:3, 3]
    rotation = Rotation.from_matrix(Tt[:3, :3] @ Tc[:3, :3].T).as_rotvec()
    return np.concatenate([position, rotation])


def jacobian(robot, q, tool="flange"):
    """Geometric Jacobian (6 x n) of the tool point, in the world frame."""
    frames = fk.link_frames(robot, q)
    p_tool = fk.forward_kinematics(robot, q, tool).t
    J = np.zeros((6, robot.n))
    for i in range(robot.n):
        axis = frames[i][:3, 2]  # joint i rotates about z of frame i-1
        J[:3, i] = np.cross(axis, p_tool - frames[i][:3, 3])
        J[3:, i] = axis
    return J


def apply_joint_limits(q):
    """Wrap by one turn where that helps, then clip to the joint limits."""
    limits = np.asarray(config.ROBOT.joint_limits)
    q = np.array(q, dtype=float)
    wrapped = q - 2 * np.pi * np.sign(q)
    use_wrapped = (np.abs(q) > limits) & (np.abs(wrapped) <= limits)
    q[use_wrapped] = wrapped[use_wrapped]
    return np.clip(q, -limits, limits)


def _solve_from(robot, target, q, tool, max_iterations,
                position_tol, orientation_tol):
    """One damped least squares attempt from the starting vector q."""
    damping = 0.05
    error = pose_error(fk.forward_kinematics(robot, q, tool).A, target)
    iteration = 0

    for iteration in range(1, max_iterations + 1):
        if (np.linalg.norm(error[:3]) <= position_tol
                and np.linalg.norm(error[3:]) <= orientation_tol):
            break

        J = jacobian(robot, q, tool)
        step = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), error)

        # Limit the step size to keep the linear approximation valid
        largest = np.max(np.abs(step))
        if largest > 0.3:
            step *= 0.3 / largest

        q_new = apply_joint_limits(q + step)
        new_error = pose_error(
            fk.forward_kinematics(robot, q_new, tool).A, target)

        # Accept the step only if it helps, and adapt the damping
        if np.linalg.norm(new_error) < np.linalg.norm(error):
            q, error = q_new, new_error
            damping = max(damping * 0.5, 1e-4)
        else:
            damping = min(damping * 4.0, 10.0)

    return q, error, iteration


def inverse_kinematics(robot, target, q0=None, tool="flange",
                    position_tol=1e-4, orientation_tol=1e-3,
                    max_iterations=150, restarts=20, seed=0):
    """Solve IK. The first attempt starts at q0, later ones are random."""
    target = np.asarray(target.A if isinstance(target, SE3) else target,
                        dtype=float)
    if target.shape != (4, 4) or not np.all(np.isfinite(target)):
        raise ValueError("target must be a finite 4x4 pose")

    start = np.zeros(robot.n) if q0 is None else fk.validate_q(q0, robot.n)
    limits = np.asarray(config.ROBOT.joint_limits)
    rng = np.random.default_rng(seed)

    best = None
    total = 0
    for attempt in range(restarts + 1):
        if attempt > 0:
            start = rng.uniform(-0.9 * limits, 0.9 * limits)

        q, error, used = _solve_from(
            robot, target, apply_joint_limits(start), tool,
            max_iterations, position_tol, orientation_tol)
        total += used

        position_error = float(np.linalg.norm(error[:3]))
        orientation_error = float(np.linalg.norm(error[3:]))
        success = (position_error <= position_tol
                and orientation_error <= orientation_tol)
        result = IKResult(success, q, position_error, orientation_error, total)

        if success:
            return result
        if best is None or np.linalg.norm(error) < best[0]:
            best = (np.linalg.norm(error), result)

    failed = best[1]
    return IKResult(False, failed.q, failed.position_error,
                    failed.orientation_error, total)