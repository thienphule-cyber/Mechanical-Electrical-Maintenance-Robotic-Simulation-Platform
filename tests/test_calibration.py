"""Unit tests for calibration.py."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import calibration as cal
import config
import ik

TRUE_DIST = np.array([-0.12, 0.08, 0.001, -0.001, 0.0])


@pytest.fixture(scope="module")
def true_camera():
    nominal = cal.nominal_camera()
    K = nominal.K.copy()
    K[0, 0], K[1, 1], K[0, 2], K[1, 2] = 2350, 2340, 1310, 960
    return cal.CameraModel(K, TRUE_DIST, nominal.image_size)


@pytest.fixture(scope="module")
def result(true_camera):
    views = cal.synthetic_views(
        true_camera, cal.synthetic_poses(25), noise_px=0.1)
    return cal.calibrate_intrinsics(views, true_camera.image_size)


def test_board_points():
    points = cal.board_points()
    cols, rows = config.CALIBRATION.board_inner_corners
    assert points.shape == (cols * rows, 3)
    assert np.all(points[:, 2] == 0)
    assert np.linalg.norm(points[1] - points[0]) == pytest.approx(
        config.CALIBRATION.square_size)


def test_views_are_inside_image(true_camera):
    width, height = true_camera.image_size
    for view in cal.synthetic_views(true_camera, cal.synthetic_poses(25)):
        assert np.all(view > 0)
        assert np.all(view < [width, height])


def test_intrinsics(result, true_camera):
    K, true_K = result.camera.K, true_camera.K
    assert K[0, 0] == pytest.approx(true_K[0, 0], rel=0.01)
    assert K[1, 1] == pytest.approx(true_K[1, 1], rel=0.01)
    np.testing.assert_allclose(K[:2, 2], true_K[:2, 2], atol=15)
    assert result.camera.dist[0] == pytest.approx(TRUE_DIST[0], abs=0.03)


def test_reprojection_error(result):
    assert result.acceptable
    assert result.rms_error < 0.3
    assert len(result.per_view_errors) == 25
    assert len(result.extrinsics) == 25


def test_too_few_views_raises(true_camera):
    views = cal.synthetic_views(true_camera, cal.synthetic_poses(3))
    with pytest.raises(ValueError):
        cal.calibrate_intrinsics(views, true_camera.image_size)


def test_pnp_recovers_pose(true_camera):
    T = cal.synthetic_poses(1, seed=3)[0]
    view = cal.synthetic_views(true_camera, [T])[0]
    error = ik.pose_error(cal.estimate_pose(view, true_camera), T)
    assert np.linalg.norm(error[:3]) < 1e-4
    assert np.linalg.norm(error[3:]) < 1e-3


def test_detect_rendered_board():
    camera = cal.nominal_camera()
    R = Rotation.from_euler("xy", [15, -10], degrees=True).as_matrix()
    T = cal.make_transform(R, [-0.10, -0.06, 0.60])
    corners = cal.detect_corners(cal.render_checkerboard(camera, T))
    assert corners is not None

    expected = cal.project(cal.board_points(), T, camera)
    error = min(np.abs(corners - expected).max(),
                np.abs(corners[::-1] - expected).max())  # order may flip
    assert error < 0.6


def test_blank_image_has_no_corners():
    assert cal.detect_corners(np.full((480, 640), 255, np.uint8)) is None


def test_hand_eye_and_workpiece_pose():
    X = cal.make_transform(
        Rotation.from_euler("z", 5, degrees=True).as_matrix(),
        config.CAMERA.flange_to_camera_xyz)
    T_base_board = cal.make_transform(np.eye(3), [1.4, 0.0, 0.5])
    observed = cal.synthetic_poses(12, seed=5)
    flange = [T_base_board @ np.linalg.inv(T) @ np.linalg.inv(X)
            for T in observed]

    estimate = cal.hand_eye_calibration(flange, observed)
    np.testing.assert_allclose(estimate, X, atol=1e-5)
    np.testing.assert_allclose(
        cal.board_in_base(flange[0], estimate, observed[0]),
        T_base_board, atol=1e-5)


def test_hand_eye_needs_three_poses():
    with pytest.raises(ValueError):
        cal.hand_eye_calibration([np.eye(4)] * 2, [np.eye(4)] * 2)


def test_save_and_load(tmp_path, true_camera):
    path = tmp_path / "camera.json"
    cal.save_camera(true_camera, path)
    loaded = cal.load_camera(path)
    np.testing.assert_allclose(loaded.K, true_camera.K)
    np.testing.assert_allclose(loaded.dist, true_camera.dist)
    assert loaded.image_size == true_camera.image_size