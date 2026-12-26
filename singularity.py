"""Manipulability prediction and damped least squares (DLS) correction.

The manipulability measure is w = sqrt(det(J J^T)). It approaches zero
near a singularity. Units: metres, radians, seconds.
"""

from dataclasses import dataclass

import numpy as np

import config
import fk
import ik
import velocity


@dataclass(frozen=True)
class SingularityState:
    manipulability: float
    damping: float
    near_singularity: bool


@dataclass(frozen=True)
class Prediction:
    manipulability: np.ndarray  # one value per predicted sample
    minimum: float
    time_to_threshold: float    # seconds, or None if never crossed


def manipulability(J):
    """Yoshikawa measure, computed from the singular values of J."""
    J = np.asarray(J, dtype=float)
    if J.ndim != 2 or J.shape[0] != 6:
        raise ValueError("J must have 6 rows")
    if J.shape[1] < 6:
        return 0.0
    return float(np.prod(np.linalg.svd(J, compute_uv=False)))


def damping_factor(w, threshold=config.DLS.manipulability_threshold,
                max_damping=config.DLS.max_damping):
    """Zero above the threshold, rising smoothly to max_damping at w = 0."""
    if threshold <= 0 or max_damping < 0:
        raise ValueError("invalid DLS parameters")
    if w >= threshold:
        return 0.0
    return float(max_damping * (1.0 - max(w, 0.0) / threshold) ** 2)


def evaluate(robot, q, tool="flange"):
    """Manipulability and required damping at one configuration."""
    w = manipulability(ik.jacobian(robot, q, tool))
    return SingularityState(
        manipulability=w,
        damping=damping_factor(w),
        near_singularity=w < config.DLS.manipulability_threshold)


def predict(robot, q, qd, horizon=0.5, steps=10, tool="flange"):
    """Look ahead, assuming the joint velocity stays constant."""
    if horizon <= 0 or steps < 1:
        raise ValueError("horizon and steps must be positive")
    q = fk.validate_q(q, robot.n)
    qd = fk.validate_q(qd, robot.n)
    limits = np.asarray(config.ROBOT.joint_limits)

    times = np.linspace(0.0, horizon, steps + 1)
    values = np.array([
        manipulability(ik.jacobian(
            robot, np.clip(q + qd * t, -limits, limits), tool))
        for t in times])

    below = np.nonzero(values < config.DLS.manipulability_threshold)[0]
    crossing = float(times[below[0]]) if below.size else None
    return Prediction(values, float(values.min()), crossing)


def dls_step(robot, q, twist, dt=config.RMRC.dt, tool="flange",
            horizon=0.2):
    """RMRC step whose damping also reacts to the predicted motion.

    Returns (velocity.RMRCStep, SingularityState).
    """
    state = evaluate(robot, q, tool)

    # First estimate of the joint velocity, then look ahead along it
    trial = velocity.rmrc_step(robot, q, twist, dt, tool, state.damping)
    ahead = predict(robot, q, trial.qd, horizon=horizon, steps=4, tool=tool)

    worst = min(state.manipulability, ahead.minimum)
    damping = damping_factor(worst)
    step = velocity.rmrc_step(robot, q, twist, dt, tool, damping)

    return step, SingularityState(
        manipulability=state.manipulability,
        damping=damping,
        near_singularity=worst < config.DLS.manipulability_threshold)