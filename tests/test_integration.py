"""Integration tests for the complete maintenance process."""

import numpy as np
import pytest

import config
import main
import visual_servoing as vs


def make(**kwargs):
    kwargs.setdefault("render", False)
    kwargs.setdefault("dt", 0.05)
    return main.MaintenanceModel(**kwargs)


def run(model, limit=30000):
    for _ in range(limit):
        if model.mode != "running":
            return
        model.tick()
    pytest.fail(f"process did not finish: {model.message}")


def test_camera_calibration():
    model = make()
    for _q in main.calibrate_camera(model):
        pass
    K = model.sensor.camera.K
    truth = model.sensor.optics.camera.K
    assert K[0, 0] == pytest.approx(truth[0, 0], rel=0.02)
    assert K[1, 1] == pytest.approx(truth[1, 1], rel=0.02)


def test_estimation_orders_the_faults():
    estimator = main.estimate_components(make())
    names = [report.component for report in estimator.faults()]
    assert names == list(main.SCENARIO)  # worst first


def test_full_process_runs_five_operations():
    model = make()
    model.start()
    run(model)
    assert model.mode == "done", model.message
    tasks = [task for task, _component in model.history]
    assert sorted(tasks) == sorted(t.name for t in config.TASKS)
    assert model.station == "engine"
    np.testing.assert_allclose(model.q, vs.HOME, atol=5e-3)
    np.testing.assert_allclose(
        model.parts["new_battery"][1][:3, 3], [1.45, 0.30, 0.512], atol=0.03)


def test_estop_stops_the_process():
    model = make(calibrate=False)
    model.start()
    for _ in range(100):
        model.tick()
    model.estop()
    saved = model.q.copy()
    for _ in range(10):
        model.tick()
    assert model.mode == "estop"
    np.testing.assert_allclose(model.q, saved)


def test_reset_restores_the_scene():
    model = make(calibrate=False)
    model.set_station("wheel")
    model.parts["old_battery"] = ("battery", np.eye(4), "BLACK")
    model.reset()
    assert model.station == "engine"
    assert model.mode == "idle"
    np.testing.assert_allclose(
        model.parts["old_battery"][1], main.initial_parts()["old_battery"][1])


def test_start_command_from_gui():
    model = make(calibrate=False)
    assert model.command({"action": "start"}) == (True, "ok")
    assert model.mode == "running"