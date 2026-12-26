"""Resolved Motion Rate Control (RMRC).

A twist is [vx, vy, vz, wx, wy, wz] of the tool point, expressed in the
world frame. Units: metres, radians, seconds.
"""

from dataclasses import dataclass

import numpy as np

import config
import fk
import ik


@dataclass(frozen=True)
class RMRCStep:
    q: np.ndarray      # joint positions after the step
    qd: np.ndarray     # joint velocities that were applied
    twist: np.ndarray  # twist produced by qd at the start of the step
    scale: float       # 1.0 if no speed or position limit was active


def _validate_twist(twist):
    twist = np.asarray(twist, dtype=float)
    if twist.shape != (6,) or not np.all(np.isfinite(twist)):
        raise ValueError("twist must be 6 finite values")
    return twist


def clamp_twist(twist):
    """Limit the linear and angular speed, keeping their directions."""
    twist = _validate_twist(twist).copy()
    for part, limit in ((slice(0, 3), config.RMRC.max_linear_speed),
                        (slice(3, 6), config.RMRC.max_angular_speed)):
        speed = np.linalg.norm(twist[part])
        if speed > limit:
            twist[part] *= limit / speed
    return twist


def joint_velocity(J, twist, damping=0.0):
    """Solve J qd = twist by least squares, optionally damped."""
    if damping < 0:
        raise ValueError("damping must not be negative")
    if damping == 0:
        return np.linalg.lstsq(J, twist, rcond=None)[0]
    return J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), twist)


def rmrc_step(robot, q, twist, dt=config.RMRC.dt, tool="flange",
            damping=0.0, speed_scale=1.0):
    """Advance the joints by one control period."""
    if dt <= 0:
        raise ValueError("dt must be positive")
    if not 0 < speed_scale <= 1:
        raise ValueError("speed_scale must be in (0, 1]")
    q = fk.validate_q(q, robot.n)
    if not fk.within_joint_limits(q):
        raise ValueError("q is outside the joint limits")

    J = ik.jacobian(robot, q, tool)
    qd = joint_velocity(J, clamp_twist(twist), damping)

    # Scale all joints together so the direction of motion is kept
    speed_limits = speed_scale * np.asarray(config.ROBOT.joint_speed_limits)
    ratio = np.max(np.abs(qd) / speed_limits)
    scale = 1.0 if ratio <= 1 else 1.0 / ratio
    qd = qd * scale

    # Stop at the first joint position limit
    limits = np.asarray(config.ROBOT.joint_limits)
    step = qd * dt
    over = np.abs(q + step) > limits
    if np.any(over):
        room = np.sign(step[over]) * limits[over] - q[over]
        fraction = float(np.clip(np.min(room / step[over]), 0.0, 1.0))
        qd = qd * fraction
        scale *= fraction

    q_new = np.clip(q + qd * dt, -limits, limits)
    return RMRCStep(q_new, qd, J @ qd, float(scale))


def move_velocity(robot, q0, twist, duration, dt=config.RMRC.dt,
                tool="flange", damping=0.0):
    """Hold a constant twist. Returns (q_path, qd_path)."""
    if duration <= 0 or dt <= 0:
        raise ValueError("duration and dt must be positive")
    q = fk.validate_q(q0, robot.n)
    q_path, qd_path = [q], []
    for _ in range(int(round(duration / dt))):
        result = rmrc_step(robot, q, twist, dt, tool, damping)
        q = result.q
        q_path.append(q)
        qd_path.append(result.qd)
    return np.array(q_path), np.array(qd_path).reshape(-1, robot.n)


def follow_trajectory(robot, trajectory, q0, tool="flange", gain=5.0,
                    damping=0.0):
    """Track a traj.CartesianTrajectory with feedforward and feedback."""
    q = fk.validate_q(q0, robot.n)
    q_path = [q]
    for i in range(len(trajectory.t) - 1):
        dt = trajectory.t[i + 1] - trajectory.t[i]
        current = fk.forward_kinematics(robot, q, tool).A
        feedforward = ik.pose_error(
            trajectory.poses[i], trajectory.poses[i + 1]) / dt
        feedback = gain * ik.pose_error(current, trajectory.poses[i])
        q = rmrc_step(robot, q, feedforward + feedback, dt, tool,
                    damping).q
        q_path.append(q)
    return np.array(q_path)