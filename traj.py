"""Trajectory generation and interpolation.

All motions use a quintic time scaling: velocity and acceleration are zero
at both ends. Units: metres, radians, seconds.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from spatialmath import SE3

import config
import fk
import ik

# Peak of ds/dt for a quintic scaling with unit duration
PEAK_RATE = 1.875


@dataclass(frozen=True)
class JointTrajectory:
    t: np.ndarray    # (N,)
    q: np.ndarray    # (N, 6)
    qd: np.ndarray   # (N, 6)
    qdd: np.ndarray  # (N, 6)


@dataclass(frozen=True)
class CartesianTrajectory:
    t: np.ndarray      # (N,)
    poses: np.ndarray  # (N, 4, 4) world poses
    twist: np.ndarray  # (N, 6) [vx, vy, vz, wx, wy, wz] in the world frame


def quintic(tau):
    """Return s, ds/dtau, d2s/dtau2 for normalised time tau in [0, 1]."""
    tau = np.clip(np.asarray(tau, dtype=float), 0.0, 1.0)
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
    dds = 60 * tau - 180 * tau**2 + 120 * tau**3
    return s, ds, dds


def _time_vector(minimum, duration, dt):
    """Sample times with exact spacing dt, lasting at least 'minimum'."""
    if dt <= 0:
        raise ValueError("dt must be positive")
    if duration is not None:
        if duration <= 0 or duration < minimum - 1e-9:
            raise ValueError(
                f"duration {duration} s is too short, need {minimum:.3f} s")
        minimum = duration
    steps = max(int(np.ceil(minimum / dt - 1e-9)), 1)
    return np.arange(steps + 1) * dt


def joint_trajectory(q_start, q_end, duration=None, dt=config.RMRC.dt,
                    speed_scale=0.5):
    """Synchronised point-to-point motion in joint space."""
    if not 0 < speed_scale <= 1:
        raise ValueError("speed_scale must be in (0, 1]")
    q_start = fk.validate_q(q_start)
    q_end = fk.validate_q(q_end)
    for q in (q_start, q_end):
        if not fk.within_joint_limits(q):
            raise ValueError("q is outside the joint limits")

    delta = q_end - q_start
    speed = speed_scale * np.asarray(config.ROBOT.joint_speed_limits)
    minimum = float(np.max(PEAK_RATE * np.abs(delta) / speed))

    t = _time_vector(minimum, duration, dt)
    T = t[-1]
    s, ds, dds = quintic(t / T)

    return JointTrajectory(
        t=t,
        q=q_start + np.outer(s, delta),
        qd=np.outer(ds / T, delta),
        qdd=np.outer(dds / T**2, delta),
    )


def waypoint_trajectory(waypoints, dt=config.RMRC.dt, speed_scale=0.5):
    """Chain joint motions through waypoints, stopping at each one."""
    if len(waypoints) < 2:
        raise ValueError("at least two waypoints are required")

    parts = [joint_trajectory(a, b, dt=dt, speed_scale=speed_scale)
            for a, b in zip(waypoints[:-1], waypoints[1:])]

    t, q, qd, qdd = [parts[0].t], [parts[0].q], [parts[0].qd], [parts[0].qdd]
    for part in parts[1:]:
        t.append(t[-1][-1] + part.t[1:])  # skip the repeated sample
        q.append(part.q[1:])
        qd.append(part.qd[1:])
        qdd.append(part.qdd[1:])

    return JointTrajectory(np.concatenate(t), np.vstack(q),
                        np.vstack(qd), np.vstack(qdd))


def cartesian_trajectory(start, end, duration=None, dt=config.RMRC.dt):
    """Straight-line motion with constant-axis rotation."""
    A = np.asarray(start.A if isinstance(start, SE3) else start, dtype=float)
    B = np.asarray(end.A if isinstance(end, SE3) else end, dtype=float)

    dp = B[:3, 3] - A[:3, 3]
    rotvec = Rotation.from_matrix(B[:3, :3] @ A[:3, :3].T).as_rotvec()

    minimum = PEAK_RATE * max(
        np.linalg.norm(dp) / config.RMRC.max_linear_speed,
        np.linalg.norm(rotvec) / config.RMRC.max_angular_speed)

    t = _time_vector(float(minimum), duration, dt)
    T = t[-1]
    s, ds, _ = quintic(t / T)

    poses = np.tile(np.eye(4), (len(t), 1, 1))
    poses[:, :3, 3] = A[:3, 3] + np.outer(s, dp)
    rotations = Rotation.from_rotvec(np.outer(s, rotvec)).as_matrix()
    poses[:, :3, :3] = rotations @ A[:3, :3]

    twist = np.outer(ds / T, np.concatenate([dp, rotvec]))
    return CartesianTrajectory(t, poses, twist)


def cartesian_to_joint(robot, trajectory, q0, tool="flange"):
    """Solve IK along a Cartesian path, seeding from the previous sample."""
    q = fk.validate_q(q0, robot.n)
    path = []
    for index, pose in enumerate(trajectory.poses):
        # No random restarts: they could make the arm jump
        result = ik.inverse_kinematics(robot, pose, q0=q, tool=tool,
                                    restarts=0)
        if not result.success:
            raise RuntimeError(f"IK failed at sample {index}")
        q = result.q
        path.append(q)
    return np.array(path)