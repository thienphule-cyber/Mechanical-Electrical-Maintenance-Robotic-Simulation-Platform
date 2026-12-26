"""Browser GUI: joint and velocity sliders, run controls and hand camera.

Run:
    python gui.py            (GUI and Swift 3D view)
    python gui.py --no-3d    (GUI only)

The server listens on this computer only. The E-stop here is part of the
simulation and is not a safety device for real hardware.
"""

import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from spatialmath import SE3

import collision
import config
import fk
import singularity
import traj
import velocity
import visual_servoing as vs

HOST, PORT = "127.0.0.1", 8000
TWIST_TIMEOUT = 0.5  # seconds without a refresh before velocity stops
MANUAL_STATES = ("idle", "manual", "done", "error")


def inspection_workflow(model):
    """Default process run by Start. Yields one joint vector per tick."""
    model.message = "Moving to the observation pose"
    start = vs.start_configuration(model.robot)
    path = traj.joint_trajectory(model.q, start, dt=model.dt, speed_scale=0.25)
    yield from path.q[1:]

    model.message = "PBVS: aligning with the target"
    for _ in range(900):
        image = model.sensor.capture(vs.camera_pose(model.robot, model.q))
        T_camera_board, _corners = model.sensor.measure(image)
        if T_camera_board is None:
            raise RuntimeError("target lost")
        translation, rotation = vs.pbvs_error(T_camera_board)
        if (np.linalg.norm(translation) <= config.SERVO.position_tolerance
                and np.linalg.norm(rotation)
                <= config.SERVO.orientation_tolerance):
            break
        yield vs.servo_step(
            model.robot, model.q, T_camera_board, model.dt, gain=3.0)
    else:
        raise RuntimeError("PBVS did not converge")

    model.message = "Returning home"
    path = traj.joint_trajectory(model.q, vs.HOME, dt=model.dt,
                                speed_scale=0.25)
    yield from path.q[1:]


class GuiModel:
    """Thread-safe state of the simulation behind the web page."""

    def __init__(self, robot=None, sensor=None, obstacles=None,
                workflow=inspection_workflow, dt=config.RMRC.dt,
                render=True, on_update=None, clock=time.monotonic):
        self.robot = (fk.create_robot(SE3(*vs.ROBOT_BASE))
                    if robot is None else robot)
        self.sensor = vs.BoardCamera() if sensor is None else sensor
        self.obstacles = (collision.maintenance_obstacles()
                        if obstacles is None else obstacles)
        self.workflow = workflow
        self.dt = dt
        self.render = render
        self.on_update = on_update
        self.clock = clock
        self.lock = threading.RLock()
        self.frame = b""
        self._frame_time = 0.0
        self.reset()

    # ------------------------------------------------------------ commands
    def reset(self):
        with self.lock:
            self.q = vs.HOME.copy()
            self.mode = "idle"
            self.message = "Ready"
            self._cancel_motion()
            self._publish(force=True)

    def _cancel_motion(self):
        self.target = self.q.copy()
        self.twist = np.zeros(6)
        self.deadline = 0.0
        self.task = None
        self.resume_mode = None

    def start(self):
        with self.lock:
            self._require(MANUAL_STATES)
            self._cancel_motion()
            self.task = self.workflow(self)
            self.mode = "running"
            self.message = "Process started"

    def pause(self):
        """Toggle between paused and the previous mode."""
        with self.lock:
            if self.mode == "paused":
                self.mode, self.resume_mode = self.resume_mode, None
                self.message = "Resumed"
                return
            self._require(("running", "manual"))
            self.resume_mode, self.mode = self.mode, "paused"
            self.twist = np.zeros(6)
            self.message = "Paused"

    def estop(self):
        with self.lock:
            self._cancel_motion()
            self.mode = "estop"
            self.message = "E-STOP active. Press Reset to continue."

    def set_joint(self, index, degrees):
        with self.lock:
            self._require(MANUAL_STATES)
            if index not in range(6) or not np.isfinite(degrees):
                raise ValueError("invalid joint command")
            limit = config.ROBOT.joint_limits[index]
            if self.mode != "manual":
                self.target = self.q.copy()
            self.target[index] = np.clip(np.radians(degrees), -limit, limit)
            self.twist = np.zeros(6)
            self.mode, self.message = "manual", "Joint control"

    def set_twist(self, values):
        with self.lock:
            self._require(MANUAL_STATES)
            twist = velocity.clamp_twist(values)
            self.twist = twist
            self.target = self.q.copy()
            self.deadline = self.clock() + TWIST_TIMEOUT
            if np.any(twist):
                self.mode, self.message = "manual", "Velocity control"

    def _require(self, modes):
        if self.mode not in modes:
            raise RuntimeError(f"not allowed while {self.mode}")

    def command(self, data):
        """Apply one command from the page. Returns (ok, message)."""
        try:
            action = data["action"]
            if action in ("start", "pause", "estop", "reset"):
                getattr(self, action)()
            elif action == "joint":
                self.set_joint(data["index"], float(data["value"]))
            elif action == "twist":
                self.set_twist(data["values"])
            else:
                raise ValueError(f"unknown action: {action}")
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            return False, str(error)
        return True, "ok"

    # ---------------------------------------------------------- simulation
    def tick(self):
        """Advance the simulation by one control period."""
        with self.lock:
            try:
                if self.mode == "running":
                    self._tick_process()
                elif self.mode == "manual":
                    self._tick_manual()
            except (RuntimeError, ValueError) as error:
                self._cancel_motion()
                self.mode, self.message = "error", str(error)
            self._publish()

    def _move(self, q):
        """Accept q only if it is inside limits and free of collision."""
        if not fk.within_joint_limits(q):
            raise RuntimeError("joint limit")
        hits = collision.check_configuration(self.robot, q, self.obstacles)
        if hits:
            raise RuntimeError(f"collision: {hits[0][0]} / {hits[0][1]}")
        self.q = np.array(q, dtype=float)

    def _tick_process(self):
        q = next(self.task, None)
        if q is None:
            self._cancel_motion()
            self.mode, self.message = "done", "Process complete"
        else:
            self._move(q)

    def _tick_manual(self):
        if np.any(self.twist):
            if self.clock() > self.deadline:
                self.twist = np.zeros(6)
            else:
                step, _state = singularity.dls_step(
                    self.robot, self.q, self.twist, self.dt)
                self._move(step.q)
                self.target = self.q.copy()
                return

        delta = self.target - self.q
        limit = 0.5 * np.asarray(config.ROBOT.joint_speed_limits) * self.dt
        ratio = np.max(np.abs(delta) / limit)
        if ratio <= 1:
            self._move(self.target)
            self.mode, self.message = "idle", "Ready"
        else:
            self._move(self.q + delta / ratio)

    def _publish(self, force=False):
        """Update the 3D view, and the camera image a few times a second."""
        if self.on_update is not None:
            self.on_update(self.q)
        if not self.render:
            return
        if not force and self.clock() - self._frame_time < 0.2:
            return
        image = self.sensor.capture(vs.camera_pose(self.robot, self.q))
        T_camera_board, corners = self.sensor.measure(image)
        errors = None
        if T_camera_board is not None:
            translation, rotation = vs.pbvs_error(T_camera_board)
            errors = (np.linalg.norm(translation), np.linalg.norm(rotation))
        view = vs.annotate(
            image, self.sensor, T_camera_board, corners, errors)
        view = cv2.resize(view, None, fx=0.5, fy=0.5)
        ok, encoded = cv2.imencode(".jpg", view)
        if ok:
            self.frame = encoded.tobytes()
        self._frame_time = self.clock()

    def state(self):
        with self.lock:
            info = singularity.evaluate(self.robot, self.q)
            return {
                "mode": self.mode,
                "message": self.message,
                "joints": np.degrees(self.q).round(2).tolist(),
                "position": fk.forward_kinematics(
                    self.robot, self.q).t.round(4).tolist(),
                "manipulability": round(info.manipulability, 4),
                "damping": round(info.damping, 4),
                "near_singularity": info.near_singularity,
            }


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Maintenance Robot</title>
<style>
 body{font-family:sans-serif;margin:16px;background:#15181c;color:#eee}
 main{display:flex;flex-wrap:wrap;gap:16px}
 section{background:#22272e;border-radius:8px;padding:12px;min-width:300px}
 label{display:grid;grid-template-columns:40px 200px 70px;gap:8px;margin:8px 0}
 button{font-size:16px;padding:10px 18px;margin-right:8px;cursor:pointer}
 #estop{background:#c62828;color:#fff;font-weight:bold}
 img{max-width:100%;width:640px}
</style></head><body>
<h2>Maintenance Robot Simulation</h2>
<p><button id="start">Start</button><button id="pause">Pause / Resume</button>
<button id="reset">Reset</button><button id="estop">E-STOP</button></p><button id="record">Record</button>
<p id="status">Connecting...</p>
<main>
 <section><h3>Joints (deg)</h3><div id="joints"></div></section>
 <section><h3>Velocity (hold to move)</h3><div id="twist"></div></section>
 <section><h3>Hand camera</h3><img id="camera" alt="camera view"></section>
</main>
<script>
const CFG = __CONFIG__;
const joints = [], twist = [];
let held = null;
const $ = id => document.getElementById(id);

async function send(data) {
  const reply = await fetch("/command", {method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(data)});
  const result = await reply.json();
  if (!result.ok) $("status").textContent = result.message;
}

function slider(parent, name, min, max, step) {
  const row = document.createElement("label");
  const input = document.createElement("input");
  const out = document.createElement("output");
  Object.assign(input, {type: "range", min, max, step});
  input.value = 0;
  out.textContent = "0";
  row.append(name, input, out);
  $(parent).append(row);
  return {input, out};
}

const sendTwist = () =>
  send({action: "twist", values: twist.map(s => Number(s.input.value))});

CFG.jointLimits.forEach((limit, i) => {
  const s = slider("joints", "J" + (i + 1), -limit, limit, 0.5);
  s.input.addEventListener("pointerdown", () => held = s);
  s.input.addEventListener("input", () => {
    s.out.textContent = s.input.value;
    send({action: "joint", index: i, value: Number(s.input.value)});
  });
  joints.push(s);
});

["vx", "vy", "vz", "wx", "wy", "wz"].forEach((name, i) => {
  const max = i < 3 ? CFG.maxLinear : CFG.maxAngular;
  const s = slider("twist", name, -max, max, max / 50);
  s.input.addEventListener("input", () => {
    s.out.textContent = Number(s.input.value).toFixed(2);
    sendTwist();
  });
  s.input.addEventListener("change", () => {
    s.input.value = 0;
    s.out.textContent = "0";
    sendTwist();
  });
  twist.push(s);
});

window.addEventListener("pointerup", () => held = null);
["start", "pause", "reset", "estop"].forEach(
  id => $(id).addEventListener("click", () => send({action: id})));

// Keep a held velocity slider alive
setInterval(() => {
  if (twist.some(s => Number(s.input.value) !== 0)) sendTwist();
}, 150);

setInterval(async () => {
  try {
    const s = await (await fetch("/state")).json();
    $("status").textContent = `${s.mode.toUpperCase()} | ${s.message} | ` +
      `xyz ${s.position.join(", ")} m | w ${s.manipulability} | ` +
      `damping ${s.damping}`;
    s.joints.forEach((value, i) => {
      if (held !== joints[i]) {
        joints[i].input.value = value;
        joints[i].out.textContent = value.toFixed(1);
      }
    });
  } catch (error) {
    $("status").textContent = "Server not reachable";
  }
}, 200);

setInterval(() => $("camera").src = "/camera.jpg?t=" + Date.now(), 250);
// Screen recording in the browser, independent of the simulation
let recorder = null;

$("record").addEventListener("click", async () => {
  if (recorder) { recorder.stop(); return; }
  let stream;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({video: true});
  } catch (error) {
    $("status").textContent = "Recording was not allowed";
    return;
  }

  const type = MediaRecorder.isTypeSupported("video/webm") ?
    "video/webm" : "video/mp4";
  const chunks = [];
  let started = false;
  recorder = new MediaRecorder(stream, {mimeType: type});
  recorder.ondataavailable = event => chunks.push(event.data);

  // Stop automatically when the process ends
  const watcher = setInterval(async () => {
    const state = await (await fetch("/state")).json();
    if (state.mode === "running") started = true;
    else if (started && ["done", "error", "estop", "idle"].includes(state.mode)
             && recorder && recorder.state === "recording") recorder.stop();
  }, 500);

  recorder.onstop = () => {
    clearInterval(watcher);
    stream.getTracks().forEach(track => track.stop());
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob(chunks, {type}));
    link.download = "maintenance_simulation." + type.split("/")[1];
    link.click();
    recorder = null;
    $("record").textContent = "Record";
  };

  recorder.start(1000);
  $("record").textContent = "Stop recording";
});
</script></body></html>
"""


def page_html():
    settings = {
        "jointLimits": [round(float(np.degrees(v)))
                        for v in config.ROBOT.joint_limits],
        "maxLinear": config.RMRC.max_linear_speed,
        "maxAngular": config.RMRC.max_angular_speed,
    }
    return PAGE.replace("__CONFIG__", json.dumps(settings))


def make_server(model, host=HOST, port=PORT):
    """Create the HTTP server without starting it."""

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status=200):
            self._reply(json.dumps(data).encode(), "application/json", status)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self._reply(page_html().encode(), "text/html; charset=utf-8")
            elif path == "/state":
                self._json(model.state())
            elif path == "/camera.jpg" and model.frame:
                self._reply(model.frame, "image/jpeg")
            else:
                self._json({"ok": False, "message": "not found"}, 404)

        def do_POST(self):
            # Requiring JSON blocks simple cross-site form posts
            if (self.path != "/command"
                    or self.headers.get("Content-Type") != "application/json"):
                self._json({"ok": False, "message": "bad request"}, 400)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 4096:
                    raise ValueError
                data = json.loads(self.rfile.read(length))
            except ValueError:
                self._json({"ok": False, "message": "bad request"}, 400)
                return
            ok, message = model.command(data)
            self._json({"ok": ok, "message": message})

        def log_message(self, *args):
            pass  # keep the terminal quiet

    return ThreadingHTTPServer((host, port), Handler)


def swift_view():
    """Open the Swift scene. Returns a function that moves the robot."""
    import swift

    import get_stl
    import simulation

    env = swift.Swift()
    env.launch(realtime=False)
    paths = get_stl.generate()
    simulation.add_vehicle(env, paths)
    simulation.add_components(env, paths)
    simulation.add_tool_station(env, paths)
    simulation.add_safety_objects(env)
    simulation.add_stl(env, paths, "robot_stand",
                       SE3(vs.ROBOT_BASE[0], vs.ROBOT_BASE[1], 0.0),
                       simulation.DARK)
    vs.add_board(env, vs.board_pose())

    robot = fk.create_robot(SE3(*vs.ROBOT_BASE))
    robot.q = vs.HOME.copy()
    robot.add_to_env(env)
    env.set_camera_pose([3.4, 1.6, 2.0], [1.5, 0.0, 0.6])

    def update(q):
        robot.q = q.copy()
        env.step(config.RMRC.dt)

    return update


def main(workflow=inspection_workflow, show_3d=True):
    update = swift_view() if show_3d else None
    model = GuiModel(workflow=workflow, on_update=update)
    server = make_server(model)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    url = f"http://{HOST}:{server.server_address[1]}"
    print(f"GUI: {url}  (Ctrl+C to stop)")
    webbrowser.open(url)

    try:
        # The simulation and Swift stay on the main thread
        while True:
            started = time.monotonic()
            model.tick()
            time.sleep(max(0.005, model.dt - (time.monotonic() - started)))
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main(show_3d="--no-3d" not in sys.argv)