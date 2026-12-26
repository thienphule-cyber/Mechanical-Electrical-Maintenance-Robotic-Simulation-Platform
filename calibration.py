"""Camera calibration: Zhang intrinsics, PnP extrinsics, hand-eye.

Frames: T_a_b is the pose of frame b expressed in frame a.
Camera frame: +X right, +Y down, +Z forward (OpenCV convention).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import config


@dataclass(frozen=True)
class CameraModel:
    K: np.ndarray     # 3x3 intrinsic matrix
    dist: np.ndarray  # k1, k2, p1, p2, k3
    image_size: tuple  # (width, height)


@dataclass(frozen=True)
class CalibrationResult:
    camera: CameraModel
    rms_error: float             # pixels
    per_view_errors: np.ndarray  # RMS pixels for each view
    extrinsics: list             # one T_camera_board (4x4) per view

    @property
    def acceptable(self):
        return self.rms_error <= config.CALIBRATION.max_reprojection_error_px


def nominal_camera():
    """Camera model from the assumed values in config.py."""
    c = config.CAMERA
    K = np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]], dtype=float)
    return CameraModel(K, np.array(c.distortion, dtype=float),
                    (c.width, c.height))


def board_points(board=config.CALIBRATION.board_inner_corners,
                square=config.CALIBRATION.square_size):
    """Inner corners (N, 3) in the board frame, on the plane Z = 0."""
    cols, rows = board
    points = np.zeros((cols * rows, 3))
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return points


def make_transform(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def project(points, T_camera_board, camera):
    """Project 3D board points to pixels, returns (N, 2)."""
    rvec = Rotation.from_matrix(T_camera_board[:3, :3]).as_rotvec()
    pixels, _ = cv2.projectPoints(
        np.asarray(points, dtype=float), rvec, T_camera_board[:3, 3].copy(),
        camera.K, camera.dist)
    return pixels.reshape(-1, 2)


# ---------------------------------------------------------- synthetic data
def synthetic_poses(count=20, seed=0):
    """Random tilted board poses that stay inside the image."""
    rng = np.random.default_rng(seed)
    centre = board_points().mean(axis=0)
    poses = []
    for _ in range(count):
        angles = rng.uniform([-35, -35, -20], [35, 35, 20])
        R = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        position = rng.uniform([-0.12, -0.08, 0.55], [0.12, 0.08, 0.75])
        poses.append(make_transform(R, position - R @ centre))
    return poses


def synthetic_views(camera, poses, noise_px=0.0, seed=0):
    """Corner pixels for each pose, with optional Gaussian noise."""
    rng = np.random.default_rng(seed)
    points = board_points()
    return [project(points, T, camera)
            + rng.normal(0.0, noise_px, (len(points), 2)) for T in poses]


def render_checkerboard(camera, T_camera_board, pixels_per_metre=4000):
    """Grayscale image of the board (lens distortion is not rendered)."""
    cols, rows = config.CALIBRATION.board_inner_corners
    square = config.CALIBRATION.square_size
    size = int(round(square * pixels_per_metre))

    # One square of white margin around (cols + 1) x (rows + 1) squares
    board = np.full(((rows + 3) * size, (cols + 3) * size), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                board[(r + 1) * size:(r + 2) * size,
                      (c + 1) * size:(c + 2) * size] = 0

    offset = 0.5 / pixels_per_metre - 2 * square
    to_metres = np.array([[1 / pixels_per_metre, 0, offset],
                        [0, 1 / pixels_per_metre, offset],
                        [0, 0, 1]])
    H = camera.K @ T_camera_board[:3, [0, 1, 3]] @ to_metres
    return cv2.warpPerspective(board, H, camera.image_size,
                            flags=cv2.INTER_LINEAR, borderValue=255)


# --------------------------------------------------------------- detection
def detect_corners(image):
    """Sub-pixel checkerboard corners (N, 2), or None if not found."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(
        image, config.CALIBRATION.board_inner_corners, flags=flags)
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    corners = cv2.cornerSubPix(image, corners, (11, 11), (-1, -1), criteria)
    return corners.reshape(-1, 2).astype(float)


# ------------------------------------------------------------- calibration
def calibrate_intrinsics(views, image_size,
                        min_views=config.CALIBRATION.min_images):
    """Zhang's method with radial and tangential distortion (k3 fixed)."""
    if len(views) < min_views:
        raise ValueError(f"need at least {min_views} views, got {len(views)}")

    points = board_points()
    object_points = [points.astype(np.float32)] * len(views)
    image_points = []
    for view in views:
        view = np.asarray(view, dtype=np.float32)
        if view.shape != (len(points), 2):
            raise ValueError("each view must contain every board corner")
        image_points.append(view.reshape(-1, 1, 2))

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, tuple(image_size), None, None,
        flags=cv2.CALIB_FIX_K3)
    camera = CameraModel(K, dist.ravel()[:5], tuple(image_size))

    extrinsics, errors = [], []
    for view, rvec, tvec in zip(views, rvecs, tvecs):
        T = make_transform(
            Rotation.from_rotvec(rvec.ravel()).as_matrix(), tvec)
        residual = project(points, T, camera) - view
        errors.append(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        extrinsics.append(T)

    return CalibrationResult(camera, float(rms), np.array(errors), extrinsics)


def calibrate_from_images(images, **kwargs):
    """Detect corners in every image, then calibrate the intrinsics."""
    if not images:
        raise ValueError("no images given")
    views = [v for v in (detect_corners(i) for i in images) if v is not None]
    height, width = images[0].shape[:2]
    return calibrate_intrinsics(views, (width, height), **kwargs)


def estimate_pose(image_points, camera, object_points=None):
    """Extrinsics by PnP: return T_camera_board."""
    if object_points is None:
        object_points = board_points()
    object_points = np.asarray(object_points, dtype=float)
    image_points = np.asarray(image_points, dtype=float)
    if len(image_points) != len(object_points) or len(object_points) < 4:
        raise ValueError("need at least 4 matching points")

    found, rvec, tvec = cv2.solvePnP(
        object_points, image_points, camera.K, camera.dist,
        flags=cv2.SOLVEPNP_ITERATIVE)
    if not found:
        raise RuntimeError("PnP failed")
    return make_transform(
        Rotation.from_rotvec(rvec.ravel()).as_matrix(), tvec)


def hand_eye_calibration(T_base_flange, T_camera_board):
    """Eye-in-hand calibration: return T_flange_camera.

    The board must stay fixed while the flange moves with varied rotations.
    """
    if len(T_base_flange) != len(T_camera_board) or len(T_base_flange) < 3:
        raise ValueError("need at least 3 matching pose pairs")
    R, t = cv2.calibrateHandEye(
        [T[:3, :3] for T in T_base_flange],
        [T[:3, 3] for T in T_base_flange],
        [T[:3, :3] for T in T_camera_board],
        [T[:3, 3] for T in T_camera_board],
        method=cv2.CALIB_HAND_EYE_PARK)
    return make_transform(R, t)


def board_in_base(T_base_flange, T_flange_camera, T_camera_board):
    """Locate the board (workpiece) in the robot base or world frame."""
    return T_base_flange @ T_flange_camera @ T_camera_board


# ------------------------------------------------------------------ storage
def save_camera(camera, path):
    data = {"K": camera.K.tolist(), "dist": camera.dist.tolist(),
            "image_size": list(camera.image_size)}
    Path(path).write_text(json.dumps(data, indent=2))


def load_camera(path):
    data = json.loads(Path(path).read_text())
    return CameraModel(np.array(data["K"]), np.array(data["dist"]),
                    tuple(data["image_size"]))