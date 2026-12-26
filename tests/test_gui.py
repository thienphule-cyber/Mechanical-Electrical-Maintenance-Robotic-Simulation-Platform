"""Unit tests for gui.py."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

import gui
import visual_servoing as vs


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def short_workflow(model):
    for i in range(1, 4):
        q = vs.HOME.copy()
        q[0] += 0.01 * i
        yield q


def make(**kwargs):
    kwargs.setdefault("render", False)
    kwargs.setdefault("workflow", short_workflow)
    return gui.GuiModel(**kwargs)


def run(model, limit=1000):
    for _ in range(limit):
        if model.mode not in ("running", "manual"):
            return
        model.tick()
    pytest.fail("motion did not finish")


def test_start_runs_to_done():
    model = make()
    model.start()
    run(model)
    assert model.mode == "done"
    assert model.q[0] == pytest.approx(vs.HOME[0] + 0.03)


def test_pause_and_resume():
    model = make()
    model.start()
    model.tick()
    model.pause()
    saved = model.q.copy()
    model.tick()
    np.testing.assert_allclose(model.q, saved)
    model.pause()
    run(model)
    assert model.mode == "done"


def test_estop_latches_until_reset():
    model = make()
    model.start()
    model.tick()
    model.estop()
    for command in ({"action": "start"}, {"action": "pause"},
                    {"action": "joint", "index": 0, "value": 10},
                    {"action": "twist", "values": [0, 0, -0.1, 0, 0, 0]}):
        ok, _message = model.command(command)
        assert not ok
    assert model.mode == "estop"

    model.reset()
    assert model.mode == "idle"
    np.testing.assert_allclose(model.q, vs.HOME)


def test_joint_slider_moves_at_limited_speed():
    model = make()
    goal = np.degrees(vs.HOME[0]) + 20
    model.set_joint(0, goal)
    model.tick()
    assert 0 < np.degrees(model.q[0] - vs.HOME[0]) < 20
    run(model)
    assert np.degrees(model.q[0]) == pytest.approx(goal)


def test_velocity_moves_and_times_out():
    clock = Clock()
    model = make(clock=clock)
    start = model.state()["position"]
    model.set_twist([0, 0, -0.1, 0, 0, 0])
    for _ in range(10):
        model.tick()
    assert model.state()["position"][2] < start[2]

    clock.now += gui.TWIST_TIMEOUT + 0.1
    model.tick()
    assert model.mode == "idle"
    assert not np.any(model.twist)


def test_collision_stops_the_robot():
    model = make()
    model.set_joint(1, 90)  # drives the arm down into the scene
    run(model)
    assert model.mode == "error"
    assert "collision" in model.message


@pytest.mark.parametrize("data", [
    {}, {"action": "fly"}, {"action": "joint", "index": 9, "value": 0},
    {"action": "twist", "values": [1, 2]}])
def test_bad_commands(data):
    ok, _message = make().command(data)
    assert not ok


def test_camera_frame_is_jpeg():
    model = make(render=True)
    assert model.frame.startswith(b"\xff\xd8")


def test_default_process_completes():
    model = make(workflow=gui.inspection_workflow, dt=0.05)
    model.start()
    run(model, limit=1500)
    assert model.mode == "done", model.message
    np.testing.assert_allclose(model.q, vs.HOME, atol=1e-6)


def test_http_server():
    model = make(render=True)
    server = gui.make_server(model, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path):
        with urllib.request.urlopen(url + path, timeout=5) as reply:
            return reply.read()

    def post(data, content_type="application/json"):
        request = urllib.request.Request(
            url + "/command", data=json.dumps(data).encode(),
            headers={"Content-Type": content_type})
        with urllib.request.urlopen(request, timeout=5) as reply:
            return json.load(reply)

    try:
        assert b"E-STOP" in get("/")
        assert get("/camera.jpg").startswith(b"\xff\xd8")
        assert post({"action": "estop"})["ok"]
        assert json.loads(get("/state"))["mode"] == "estop"
        with pytest.raises(urllib.error.HTTPError):
            post({"action": "reset"}, content_type="text/plain")
    finally:
        server.shutdown()
        server.server_close()