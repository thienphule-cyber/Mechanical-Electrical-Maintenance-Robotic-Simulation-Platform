"""Run the whole maintenance process from the GUI Start button.

Run:
    python main.py            (GUI and Swift 3D view)
    python main.py --no-3d    (GUI only)

Simplifications: tool changes and moving the stand are instantaneous, sensor
data is simulated, and carried parts are not included in collision checks.
"""

import sys
import threading
import time
import webbrowser

import numpy as np
from scipy.spatial.transform import Rotation
from spatialmath import SE3

import calibration as cal
import collision
import config
import controller as ctl
import estimator as est
import fk
import gui
import ik
import traj
import visual_servoing as vs
import planner

STATIONS = {"engine": (2.25, 0.0, 0.70), "wheel": (1.25, 1.80, 0.70)}
APPROACH = 0.15  # metres, straight line approach distance

DOWN = SE3.Rx(np.pi)                      # tool pointing down
DOWN_TURNED = SE3.Rx(np.pi) * SE3.Rz(np.pi / 2)
SIDE = SE3.Rx(np.pi / 2)                  # tool pointing towards -Y

SHELVES = (
    collision.Box("shelf_old", (2.20, -0.75, 0.25), (0.45, 0.35, 0.50)),
    collision.Box("shelf_new", (2.20, 0.75, 0.25), (0.45, 0.35, 0.50)),
)

# Simulated condition of each component at the start (1 = new)
SCENARIO = {"battery": 0.20, "fuse_box": 0.30,
            "engine_bolts": 0.48, "front_left_wheel": 0.50}

# Grip height above the bottom face of a part
BATTERY_GRIP, FUSE_GRIP = 0.148, 0.015


def at(x, y, z):
    return SE3(x, y, z).A


def initial_parts():
    """name: (STL name, world pose, colour name)."""
    return {
        "old_battery": ("battery", at(1.45, 0.30, 0.512), "BLACK"),
        "new_battery": ("battery", at(2.25, 0.80, 0.50), "DARK"),
        "old_fuse": ("fuse", at(1.42, -0.30, 0.51), "RED"),
        "new_fuse": ("fuse", at(2.08, 0.88, 0.50), "AMBER"),
    }


class CalibratedSensor(vs.BoardCamera):
    """Images come from the true optics, poses use the calibrated model."""

    def __init__(self):
        super().__init__()
        self.optics = vs.BoardCamera(self.T_world_board, self.camera)

    def capture(self, T_world_camera):
        return self.optics.capture(T_world_camera)


class MaintenanceModel(gui.GuiModel):
    def __init__(self, calibrate=True, **kwargs):
        self.calibrate = calibrate
        self.station = None
        self.tool = "flange"
        self.parts, self.held, self.grip = initial_parts(), None, None
        self.history = []
        self.margin = config.WORKSPACE.safety_distance
        kwargs.setdefault("sensor", CalibratedSensor())
        super().__init__(workflow=maintenance_workflow, **kwargs)

    def reset(self):
        with self.lock:
            self.set_station("engine")
            self.tool = "flange"
            self.parts, self.held, self.grip = initial_parts(), None, None
            self.history = []
            self.restore_obstacles()
            super().reset()

    def set_station(self, name):
        """Move the stand. The arm restarts from the home pose."""
        if name != self.station:
            self.station = name
            self.robot.base = SE3(*STATIONS[name])
            self.q = vs.HOME.copy()
            self.target = self.q.copy()

    def restore_obstacles(self, exclude=()):
        everything = collision.maintenance_obstacles() + list(SHELVES)
        self.obstacles = [o for o in everything if o.name not in exclude]
        self.margin = config.WORKSPACE.safety_distance

    def _move(self, q):
        if not fk.within_joint_limits(q):
            raise RuntimeError("joint limit")
        hits = collision.check_configuration(
            self.robot, q, self.obstacles, self.tool, self.margin)
        if hits:
            raise RuntimeError(f"collision: {hits[0][0]} / {hits[0][1]}")
        self.q = np.array(q, dtype=float)

    def tool_pose(self):
        return fk.forward_kinematics(self.robot, self.q, self.tool)

    def pick(self, name):
        self.held = name
        self.grip = np.linalg.inv(self.tool_pose().A) @ self.parts[name][1]

    def place(self):
        mesh, _pose, colour = self.parts[self.held]
        self.parts[self.held] = (
            mesh, self.tool_pose().A @ self.grip, colour)
        self.held, self.grip = None, None


# ------------------------------------------------------------------- motion
def track(model, q_ref, qd_ref):
    """Follow a joint path with PID control. Yields one q per period."""
    pid, plant = ctl.PIDController(), ctl.JointPlant(model.q)
    for q, qd in zip(q_ref, qd_ref):
        yield plant.step(
            pid.update(q, plant.q, qd, plant.qd, model.dt), model.dt)
    goal, still = q_ref[-1], np.zeros(6)
    for _ in range(int(round(3.0 / model.dt))):
        if np.max(np.abs(goal - plant.q)) <= 2e-3:
            return
        yield plant.step(
            pid.update(goal, plant.q, still, plant.qd, model.dt), model.dt)
    raise RuntimeError("PID did not settle")


def clear_path(model, waypoints):
    """Joint trajectories through the waypoints, or None on collision."""
    paths = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        path = traj.joint_trajectory(a, b, dt=model.dt, speed_scale=0.3)
        if collision.check_path(model.robot, path.q, model.obstacles,
                                model.tool, model.margin) is not None:
            return None
        paths.append(path)
    return paths


def transit(model, target):
    """Plan and follow a collision free motion to a pose or joint vector."""
    steps = planner.plan(model, target)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            waypoints = done.value
            break
        yield model.q  # keeps the GUI responsive while planning

    paths = clear_path(model, waypoints)
    if paths is None:
        raise RuntimeError("planned path is in collision")
    for path in paths:
        yield from track(model, path.q[1:], path.qd[1:])


def linear(model, target):
    """Straight line motion of the tool."""
    path = traj.cartesian_trajectory(model.tool_pose(), target, dt=model.dt)
    q = traj.cartesian_to_joint(model.robot, path, model.q, model.tool)
    qd = np.gradient(q, model.dt, axis=0)
    qd[0] = qd[-1] = 0.0
    yield from track(model, q[1:], qd[1:])


def dwell(model, seconds=0.5):
    for _ in range(int(round(seconds / model.dt))):
        yield model.q


def visit(model, point, orientation, action=None, exclude=()):
    """Approach, move in, act, and move back out."""
    target = SE3(*point) * orientation
    above = np.asarray(point) - APPROACH * orientation.A[:3, 2]
    approach = SE3(*above) * orientation

    model.restore_obstacles(exclude=("battery",) if "battery" in exclude
                            else ())
    yield from transit(model, approach)

    model.restore_obstacles(exclude=exclude)
    model.margin = 0.0  # contact work
    yield from linear(model, target)
    yield from dwell(model)
    if action is not None:
        action()
    yield from linear(model, approach)


# -------------------------------------------------------------------- tasks
def replace_part(model, old, new, grip, orientation, offset, drop, seat,
                obstacle):
    """Move the old part to the shelf and seat the new one."""
    exclude = (obstacle,) if obstacle else ()

    def grip_point(pose):
        return pose[:3, 3] + [0.0, 0.0, grip]

    yield from visit(model, grip_point(model.parts[old][1]) + offset,
                    orientation, lambda: model.pick(old), exclude)
    yield from visit(model, np.add(drop, [0, 0, grip]), orientation,
                    model.place, ("shelf_old",) + exclude)
    yield from visit(model, grip_point(model.parts[new][1]), orientation,
                    lambda: model.pick(new), ("shelf_new",) + exclude)
    yield from visit(model, np.add(seat, [0, 0, grip]) + offset,
                    orientation, model.place, exclude)


def service(model, component, offset):
    """Carry out the repair for one component."""
    if component == "battery":
        model.tool = "wide_gripper"
        yield from replace_part(
            model, "old_battery", "new_battery", BATTERY_GRIP, DOWN_TURNED,
            offset * [1, 1, 0], (2.25, -0.80, 0.50), (1.45, 0.30, 0.512),
            "battery")
    elif component == "fuse_box":
        model.tool = "fine_gripper"
        yield from replace_part(
            model, "old_fuse", "new_fuse", FUSE_GRIP, DOWN,
            offset * [1, 1, 0], (2.08, -0.64, 0.50), (1.42, -0.30, 0.51),
            None)
    elif component == "engine_bolts":
        model.tool = "nut_runner"
        for x, y in ((1.05, -0.14), (1.25, -0.14),
                    (1.25, 0.14), (1.05, 0.14)):
            point = np.array([x, y, 0.712]) + offset * [1, 1, 0]
            yield from visit(model, point, DOWN, exclude=("engine_block",))
    elif component == "front_left_wheel":
        model.set_station("wheel")
        model.tool = "nut_runner"
        for angle in np.linspace(0, 2 * np.pi, 5, endpoint=False):
            point = np.array([1.25 + 0.05 * np.cos(angle), 0.912,
                              0.32 + 0.05 * np.sin(angle)])
            yield from visit(model, point + offset * [1, 0, 1], SIDE)
    else:
        raise RuntimeError(f"no procedure for {component}")


# ----------------------------------------------------------- whole workflow
def calibrate_camera(model):
    """Zhang calibration from rendered checkerboard images."""
    truth = model.sensor.optics.camera
    views = []
    for index, pose in enumerate(cal.synthetic_poses(20)):
        model.message = f"Calibrating camera: image {index + 1}/20"
        corners = cal.detect_corners(cal.render_checkerboard(truth, pose))
        if corners is not None:
            views.append(corners)
        yield model.q
    result = cal.calibrate_intrinsics(views, truth.image_size)
    if not result.acceptable:
        raise RuntimeError(f"calibration error {result.rms_error:.2f} px")
    model.sensor.camera = result.camera


def estimate_components(model, seed=1):
    """Feed simulated condition and camera data into the EKFs."""
    rng = np.random.default_rng(seed)
    estimator = est.MaintenanceEstimator()
    R = Rotation.from_euler("x", 180, degrees=True).as_matrix()

    for name, final in SCENARIO.items():
        rate = -np.log(final) / 30
        for step in range(1, 31):
            value = np.exp(-rate * step) + rng.normal(0, 0.01)
            estimator.observe_condition(name, np.clip(value, 0, 1))

        true_point = (np.array(est.COMPONENTS[name][1])
                    + rng.uniform(-0.005, 0.005, 3))
        for dx, dy in ((-0.2, -0.1), (0.2, -0.1), (0.2, 0.15),
                    (-0.2, 0.15), (0.0, 0.0)):
            T_wc = cal.make_transform(R, true_point + [dx, dy, 0.6])
            T_cp = np.linalg.inv(T_wc) @ at(*true_point)
            pixel = cal.project(
                np.zeros((1, 3)), T_cp, model.sensor.optics.camera)[0]
            estimator.observe_position(
                name, pixel + rng.normal(0, 0.5, 2), T_wc,
                model.sensor.camera)
    return estimator


def inspect(model):
    """PBVS on the checkerboard target in the engine bay."""
    model.message = "Inspection: moving to the observation pose"
    start = vs.start_configuration(model.robot)
    paths = clear_path(model, [model.q, start])
    if paths is None:
        raise RuntimeError("observation path is blocked")
    yield from track(model, paths[0].q[1:], paths[0].qd[1:])

    model.message = "Inspection: visual servoing (PBVS)"
    for _ in range(900):
        image = model.sensor.capture(vs.camera_pose(model.robot, model.q))
        T_camera_board, _corners = model.sensor.measure(image)
        if T_camera_board is None:
            raise RuntimeError("target lost")
        translation, rotation = vs.pbvs_error(T_camera_board)
        if (np.linalg.norm(translation) <= config.SERVO.position_tolerance
                and np.linalg.norm(rotation)
                <= config.SERVO.orientation_tolerance):
            return
        yield vs.servo_step(
            model.robot, model.q, T_camera_board, model.dt, gain=3.0)
    raise RuntimeError("PBVS did not converge")


def go_home(model):
    model.restore_obstacles()
    yield from transit(model, vs.HOME.copy())


def maintenance_workflow(model):
    """Generator used by the GUI: one joint vector per control period."""
    # Every Start begins from the initial scene
    model.set_station("engine")
    model.tool = "flange"
    model.parts, model.held, model.grip = initial_parts(), None, None
    model.history = []
    yield from go_home(model)

    if model.calibrate:
        yield from calibrate_camera(model)

    model.message = "Estimating component conditions (EKF)"
    estimator = estimate_components(model)
    yield model.q

    yield from inspect(model)
    model.history.append(("component_inspection", None))
    yield from go_home(model)

    for _ in range(len(SCENARIO)):
        task, component = estimator.next_action()
        if component is None:
            break
        report = estimator.report(component)
        model.message = (f"{task}: {component} "
                        f"(condition {report.condition:.2f})")
        offset = report.position - est.COMPONENTS[component][1]

        yield from service(model, component, offset)
        yield from go_home(model)

        # Verify with new measurements after the repair
        estimator.condition[component] = est.ConditionEKF()
        for _sample in range(5):
            estimator.observe_condition(component, 0.98)
        if estimator.report(component).status != "ok":
            raise RuntimeError(f"verification failed: {component}")
        model.history.append((task, component))

        model.set_station("engine")
        model.tool = "flange"

    if estimator.faults():
        raise RuntimeError("some faults remain")


# ------------------------------------------------------------------ 3D view
def swift_view(model):
    """Build the Swift scene and return its update function."""
    import spatialgeometry as sg
    import swift

    import get_stl
    import simulation

    env = swift.Swift()
    env.launch(realtime=False)
    paths = get_stl.generate()

    def stl(name, pose, colour):
        return simulation.add_stl(
            env, paths, name, SE3(pose, check=False), colour)

    simulation.add_vehicle(env, paths)
    simulation.add_tool_station(env, paths)
    simulation.add_safety_objects(env)
    vs.add_board(env, vs.board_pose())

    env.add(sg.Cuboid(scale=[0.30, 0.40, 0.20], pose=SE3(1.15, 0, 0.60),
                    color=simulation.DARK))
    for x in (1.05, 1.25):
        for y in (-0.14, 0.14):
            stl("bolt", at(x, y, 0.70), simulation.STEEL)
    stl("battery_tray", at(1.45, 0.30, 0.50), simulation.DARK)
    stl("fuse_box", at(1.45, -0.30, 0.50), simulation.BLACK)
    for shelf in SHELVES:
        env.add(sg.Cuboid(scale=list(shelf.size), pose=SE3(*shelf.center),
                        color=simulation.DARK))

    stands = stl("robot_stand", at(*STATIONS["engine"][:2], 0),
                simulation.DARK)
    parts = {name: stl(mesh, pose, getattr(simulation, colour))
            for name, (mesh, pose, colour) in model.parts.items()}

    # Tool meshes: (shape, pose relative to the flange)
    hidden = at(0, 0, -5)

    def gripper(kind, spread, height):
        items = [(stl(f"{kind}_gripper_body", hidden, simulation.DARK),
                np.eye(4))]
        for sign, yaw in ((-1, 0.0), (1, np.pi)):
            local = (SE3(sign * spread, 0, height) * SE3.Rz(yaw)).A
            items.append(
                (stl(f"{kind}_finger", hidden, simulation.STEEL), local))
        return items

    tools = {
        "nut_runner": [(stl("nut_runner", hidden, simulation.AMBER),
                        np.eye(4))],
        "fine_gripper": gripper("fine", 0.012, 0.061),
        "wide_gripper": gripper("wide", 0.070, 0.066),
    }

    robot = fk.create_robot(SE3(*STATIONS["engine"]))
    robot.q = model.q.copy()
    robot.add_to_env(env)
    env.set_camera_pose([3.8, 2.6, 2.4], [1.5, 0.0, 0.6])

    def update(q):
        robot.base = model.robot.base
        robot.q = q.copy()
        stands.T = at(model.robot.base.t[0], model.robot.base.t[1], 0)

        flange = fk.forward_kinematics(model.robot, q).A
        for name, items in tools.items():
            for shape, local in items:
                shape.T = flange @ local if name == model.tool else hidden

        for name, shape in parts.items():
            if name == model.held:
                tcp = fk.forward_kinematics(model.robot, q, model.tool).A
                shape.T = tcp @ model.grip
            else:
                shape.T = model.parts[name][1]
        env.step(config.RMRC.dt)

    return update


def main(show_3d=True):
    model = MaintenanceModel()
    if show_3d:
        model.on_update = swift_view(model)
    server = gui.make_server(model)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    url = f"http://{gui.HOST}:{server.server_address[1]}"
    print(f"GUI: {url}  (press Start, Ctrl+C to stop)")
    webbrowser.open(url)

    try:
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