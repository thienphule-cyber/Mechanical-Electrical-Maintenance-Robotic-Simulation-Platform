"""Unit tests for estimator.py."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import calibration as cal
import config
import estimator as est

TRUE_POINT = np.array([1.48, 0.28, 0.715])
NOMINAL = np.array([1.45, 0.30, 0.70])
OFFSETS = [(-0.2, -0.1), (0.2, -0.1), (0.2, 0.15), (-0.2, 0.15),
        (0.0, 0.0), (0.1, -0.15), (-0.1, 0.1), (0.15, 0.05)]


@pytest.fixture(scope="module")
def camera():
    return cal.nominal_camera()


def camera_pose(offset):
    """Camera 0.6 m above the point, looking straight down."""
    R = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    position = TRUE_POINT + [offset[0], offset[1], 0.6]
    return cal.make_transform(R, position)


def pixel_of(point, T_world_camera, camera):
    T_camera_point = np.linalg.inv(T_world_camera) @ cal.make_transform(
        np.eye(3), point)
    return cal.project(np.zeros((1, 3)), T_camera_point, camera)[0]


def observe(ekf, camera, noise=0.5):
    rng = np.random.default_rng(1)
    for offset in OFFSETS:
        T = camera_pose(offset)
        pixel = pixel_of(TRUE_POINT, T, camera) + rng.normal(0, noise, 2)
        assert ekf.update(pixel, T, camera)


def test_position_converges(camera):
    ekf = est.PositionEKF(NOMINAL)
    before = ekf.std.copy()
    observe(ekf, camera)
    assert np.linalg.norm(ekf.x - TRUE_POINT) < 0.005
    assert np.all(ekf.std < 0.1 * before)


def test_position_rejects_outlier(camera):
    ekf = est.PositionEKF(NOMINAL)
    observe(ekf, camera)
    saved = ekf.x.copy()
    T = camera_pose((0.0, 0.0))
    bad = pixel_of(TRUE_POINT, T, camera) + 500
    assert not ekf.update(bad, T, camera)
    np.testing.assert_allclose(ekf.x, saved)


def test_point_behind_camera_is_ignored(camera):
    ekf = est.PositionEKF(NOMINAL)
    T = cal.make_transform(np.eye(3), TRUE_POINT + [0, 0, 0.6])  # looks up
    assert not ekf.update([100.0, 100.0], T, camera)


def test_invalid_pixel_raises(camera):
    with pytest.raises(ValueError):
        est.PositionEKF(NOMINAL).update(
            [np.nan, 0.0], camera_pose((0, 0)), camera)


def test_condition_and_rate_estimation():
    rng = np.random.default_rng(3)
    ekf = est.ConditionEKF()
    true_rate, true_condition = 0.02, 1.0
    for _ in range(80):
        true_condition *= np.exp(-true_rate)
        ekf.predict()
        ekf.update(true_condition + rng.normal(0, 0.02))
    assert ekf.condition == pytest.approx(true_condition, abs=0.03)
    assert ekf.rate == pytest.approx(true_rate, rel=0.25)
    assert ekf.status() == "fault"


@pytest.mark.parametrize("condition, status", [
    (0.9, "ok"), (0.5, "warning"), (0.2, "fault")])
def test_status(condition, status):
    ekf = est.ConditionEKF()
    ekf.x = np.array([condition, 0.01])
    assert ekf.status() == status


def test_time_to_fault():
    ekf = est.ConditionEKF()
    assert ekf.time_to_fault() is None  # no degradation yet
    ekf.x = np.array([0.7, 0.01])
    expected = np.log(0.7 / config.EKF.fault_condition) / 0.01
    assert ekf.time_to_fault() == pytest.approx(expected)


def test_components_match_config_tasks():
    tasks = {task.name for task in config.TASKS}
    assert {task for task, _ in est.COMPONENTS.values()} <= tasks


def test_next_action_selects_worst_component():
    estimator = est.MaintenanceEstimator()
    assert estimator.next_action() == ("component_inspection", None)

    for _ in range(10):
        estimator.observe_condition("fuse_box", 0.5)
        estimator.observe_condition("battery", 0.2)

    assert estimator.next_action() == ("battery_replacement", "battery")
    assert [r.component for r in estimator.faults()] == [
        "battery", "fuse_box"]


def test_report_contains_position(camera):
    estimator = est.MaintenanceEstimator()
    T = camera_pose((0.0, 0.0))
    assert estimator.observe_position(
        "battery", pixel_of(TRUE_POINT, T, camera), T, camera)
    report = estimator.report("battery")
    assert report.position.shape == (3,)
    assert report.position_std.shape == (3,)