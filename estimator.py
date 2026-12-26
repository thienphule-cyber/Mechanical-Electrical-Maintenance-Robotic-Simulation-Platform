"""EKF estimation of fault position, component condition and next action.

Position: a static 3D point observed by a camera (nonlinear pinhole model).
Condition: state [c, r] with c_next = c * exp(-r * dt).
Sensor data is simulated. Time is in arbitrary operating units.
"""

from dataclasses import dataclass

import cv2
import numpy as np

import config

GATE = 13.8  # chi-square limit, 2 degrees of freedom, 99.9 %

# Component: (maintenance task, nominal world position from simulation.py)
COMPONENTS = {
    "battery": ("battery_replacement", (1.45, 0.30, 0.70)),
    "fuse_box": ("fuse_replacement", (1.45, -0.30, 0.53)),
    "engine_bolts": ("bolt_tightening", (1.15, 0.00, 0.71)),
    "front_left_wheel": ("wheel_nut_service", (1.25, 0.90, 0.32)),
}


@dataclass(frozen=True)
class FaultReport:
    component: str
    task: str
    status: str            # "ok", "warning" or "fault"
    condition: float       # 0 (failed) to 1 (new)
    time_to_fault: float   # None if no degradation is detected
    position: np.ndarray   # estimated world position
    position_std: np.ndarray


class PositionEKF:
    """Estimate a fixed 3D point from pixel observations."""

    def __init__(self, initial_position, initial_std=0.05, pixel_std=1.0,
                 process_std=1e-5):
        self.x = np.asarray(initial_position, dtype=float).copy()
        self.P = np.eye(3) * initial_std**2
        self.Q = np.eye(3) * process_std**2
        self.R = np.eye(2) * pixel_std**2
        self.updates = 0

    @property
    def std(self):
        return np.sqrt(np.diag(self.P))

    def predict(self):
        self.P = self.P + self.Q

    def update(self, pixel, T_world_camera, camera):
        """Fuse one observation. Returns False if it was rejected.

        'camera' is a calibration.CameraModel.
        """
        pixel = np.asarray(pixel, dtype=float)
        if pixel.shape != (2,) or not np.all(np.isfinite(pixel)):
            raise ValueError("pixel must be two finite values")
        self.predict()

        R_wc = T_world_camera[:3, :3]
        x, y, z = R_wc.T @ (self.x - T_world_camera[:3, 3])
        if z <= 0.05:
            return False  # behind or too close to the camera

        K = camera.K
        fx, fy = K[0, 0], K[1, 1]
        expected = np.array([fx * x / z + K[0, 2], fy * y / z + K[1, 2]])
        measured = cv2.undistortPoints(
            pixel.reshape(1, 1, 2), K, camera.dist, P=K).reshape(2)

        H = np.array([[fx / z, 0.0, -fx * x / z**2],
                      [0.0, fy / z, -fy * y / z**2]]) @ R_wc.T
        innovation = measured - expected
        S = H @ self.P @ H.T + self.R
        if innovation @ np.linalg.solve(S, innovation) > GATE:
            return False  # outlier

        gain = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + gain @ innovation
        A = np.eye(3) - gain @ H
        self.P = A @ self.P @ A.T + gain @ self.R @ gain.T  # Joseph form
        self.updates += 1
        return True


class ConditionEKF:
    """Estimate component condition and degradation rate."""

    def __init__(self):
        cfg = config.EKF
        self.x = np.array(cfg.initial_state, dtype=float)
        self.P = np.diag(cfg.initial_covariance).astype(float)
        self.Q = np.diag(cfg.process_noise).astype(float)
        self.R = float(cfg.measurement_noise)

    @property
    def condition(self):
        return float(self.x[0])

    @property
    def rate(self):
        return float(self.x[1])

    def predict(self, dt=1.0):
        if dt <= 0:
            raise ValueError("dt must be positive")
        c, r = self.x
        decay = np.exp(-r * dt)
        F = np.array([[decay, -dt * c * decay], [0.0, 1.0]])
        self.x = np.array([c * decay, r])
        self.P = F @ self.P @ F.T + self.Q * dt

    def update(self, measurement):
        """Fuse a condition measurement between 0 and 1."""
        if not np.isfinite(measurement):
            raise ValueError("measurement must be finite")
        H = np.array([1.0, 0.0])
        S = H @ self.P @ H + self.R
        gain = self.P @ H / S
        self.x = self.x + gain * (measurement - self.x[0])
        A = np.eye(2) - np.outer(gain, H)
        self.P = A @ self.P @ A.T + np.outer(gain, gain) * self.R
        self.x = np.array([np.clip(self.x[0], 0.0, 1.0), max(self.x[1], 0.0)])

    def status(self):
        if self.condition <= config.EKF.fault_condition:
            return "fault"
        if self.condition <= config.EKF.warning_condition:
            return "warning"
        return "ok"

    def time_to_fault(self):
        """Predicted time until the fault threshold, or None."""
        threshold = config.EKF.fault_condition
        if self.condition <= threshold:
            return 0.0
        if self.rate <= 1e-6:
            return None
        return float(np.log(self.condition / threshold) / self.rate)


class MaintenanceEstimator:
    """Track all components and choose the next maintenance action."""

    def __init__(self):
        self.condition = {name: ConditionEKF() for name in COMPONENTS}
        self.position = {name: PositionEKF(nominal)
                        for name, (_task, nominal) in COMPONENTS.items()}

    def observe_condition(self, component, measurement, dt=1.0):
        self.condition[component].predict(dt)
        self.condition[component].update(measurement)

    def observe_position(self, component, pixel, T_world_camera, camera):
        return self.position[component].update(pixel, T_world_camera, camera)

    def report(self, component):
        health = self.condition[component]
        location = self.position[component]
        return FaultReport(
            component=component,
            task=COMPONENTS[component][0],
            status=health.status(),
            condition=health.condition,
            time_to_fault=health.time_to_fault(),
            position=location.x.copy(),
            position_std=location.std)

    def faults(self):
        """Components that need attention, worst first."""
        reports = [self.report(name) for name in COMPONENTS]
        return sorted((r for r in reports if r.status != "ok"),
                    key=lambda r: r.condition)

    def next_action(self):
        """(task name, component). Inspect if nothing needs service."""
        faults = self.faults()
        if not faults:
            return "component_inspection", None
        return faults[0].task, faults[0].component