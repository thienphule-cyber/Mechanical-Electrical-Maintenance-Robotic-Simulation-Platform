"""Central configuration for the maintenance robotic simulation platform.

Units: metres, radians, seconds, kilograms (unless stated otherwise).
Source tags:
    DATASHEET  - OMRON Cat. No. I837-E-17 (TM12)
    ASSUMPTION - not in the datasheet, verify before relying on it
    TUNING     - starting value, adjust during simulation
"""

import math
from dataclasses import dataclass


def _rad(*degrees):
    """Convert several angles from degrees to a tuple of radians."""
    return tuple(math.radians(d) for d in degrees)


@dataclass(frozen=True)
class RobotConfig:
    # DATASHEET
    name: str = "OmronTM12"
    dof: int = 6
    reach: float = 1.300
    max_payload: float = 12.0
    repeatability: float = 0.0001
    joint_limits: tuple = _rad(270, 180, 166, 180, 180, 270)  # symmetric, +/-
    joint_speed_limits: tuple = _rad(120, 120, 180, 180, 180, 180)  # rad/s
    base_height: float = 0.1652
    upper_arm_length: float = 0.6361
    forearm_length: float = 0.5579
    wrist_length: float = 0.106


@dataclass(frozen=True)
class WorkspaceConfig:
    # DATASHEET (radii measured around the shoulder joint)
    max_radius_5dof: float = 1.300
    max_radius_6dof: float = 1.194
    inner_cylinder_radius: float = 0.1563
    # TUNING
    floor_z: float = 0.0
    safety_distance: float = 0.05


@dataclass(frozen=True)
class CameraConfig:
    # DATASHEET
    megapixels: float = 5.0
    color: bool = True
    flange_offset: float = 0.075  # lateral distance, flange axis to camera
    # ASSUMPTION: resolution and nominal intrinsics for the simulation
    width: int = 2592
    height: int = 1944
    fx: float = 2300.0
    fy: float = 2300.0
    cx: float = 1296.0
    cy: float = 972.0
    distortion: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)  # k1, k2, p1, p2, k3
    # ASSUMPTION: offset axis and direction are not verified
    flange_to_camera_xyz: tuple = (0.075, 0.0, 0.0)


@dataclass(frozen=True)
class CalibrationConfig:
    # TUNING: Zhang checkerboard calibration
    board_inner_corners: tuple = (9, 6)
    square_size: float = 0.025
    min_images: int = 15
    max_reprojection_error_px: float = 0.5


@dataclass(frozen=True)
class PIDConfig:
    # TUNING: one gain per joint
    kp: tuple = (4.0, 4.0, 4.0, 3.0, 3.0, 3.0)
    ki: tuple = (0.05, 0.05, 0.05, 0.02, 0.02, 0.02)
    kd: tuple = (0.2, 0.2, 0.2, 0.1, 0.1, 0.1)
    integral_limit: float = 0.5


@dataclass(frozen=True)
class RMRCConfig:
    # TUNING
    dt: float = 0.02
    max_linear_speed: float = 0.25   # m/s, for vx, vy, vz
    max_angular_speed: float = 0.50  # rad/s, for wx, wy, wz


@dataclass(frozen=True)
class DLSConfig:
    # TUNING
    manipulability_threshold: float = 0.02
    max_damping: float = 0.10


@dataclass(frozen=True)
class ServoConfig:
    # TUNING: position-based visual servoing (PBVS)
    linear_gain: float = 1.0
    angular_gain: float = 1.0
    position_tolerance: float = 0.002
    orientation_tolerance: float = math.radians(1.0)


@dataclass(frozen=True)
class EKFConfig:
    # TUNING: state = [condition (0..1), degradation rate]
    initial_state: tuple = (1.0, 0.0)
    initial_covariance: tuple = (0.01, 0.001)  # diagonal of P
    process_noise: tuple = (1e-5, 1e-7)        # diagonal of Q
    measurement_noise: float = 4e-4            # R
    warning_condition: float = 0.60
    fault_condition: float = 0.35


@dataclass(frozen=True)
class MaintenanceTask:
    name: str
    tool: str
    tool_mass: float  # ASSUMPTION
    part_mass: float  # ASSUMPTION, mass carried by the robot

    @property
    def total_mass(self):
        return self.tool_mass + self.part_mass


# ASSUMPTION: the five operations. The integrated camera adds no payload.
# A typical car battery or wheel may exceed the payload limit, so this uses
# a small battery and only services the wheel nuts.
TASKS = (
    MaintenanceTask("component_inspection", "camera", 0.0, 0.0),
    MaintenanceTask("bolt_tightening", "nut_runner", 2.5, 0.0),
    MaintenanceTask("fuse_replacement", "fine_gripper", 1.0, 0.05),
    MaintenanceTask("battery_replacement", "wide_gripper", 2.0, 7.0),
    MaintenanceTask("wheel_nut_service", "nut_runner", 2.5, 0.0),
)

ROBOT = RobotConfig()
WORKSPACE = WorkspaceConfig()
CAMERA = CameraConfig()
CALIBRATION = CalibrationConfig()
PID = PIDConfig()
RMRC = RMRCConfig()
DLS = DLSConfig()
SERVO = ServoConfig()
EKF = EKFConfig()