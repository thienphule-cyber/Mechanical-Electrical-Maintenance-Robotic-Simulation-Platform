"""Position-based visual servoing (PBVS) with a camera on the robot hand.

Demo:
    python visual_servoing.py      (press q in the camera window to stop)

The simulated camera only renders the checkerboard target, not the scene.
T_a_b is the pose of frame b expressed in frame a. Units: metres, radians.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from spatialmath import SE3

import calibration as cal
import collision
import config
import fk
import ik
import singularity
import velocity

STANDOFF = 0.45                      # camera to board distance at the goal
BOARD_CENTRE = (1.50, 0.0, 0.501)    # on the engine bay floor
ROBOT_BASE = (2.40, 0.0, 0.70)
HOME = np.radians([-2, -57, 64, 83, 90, 88])


@dataclass(frozen=True)
class ServoResult:
    success: bool
    reason: str
    q_path: np.ndarray
    position_errors: np.ndarray
    orientation_errors: np.ndarray


# ----------------------------------------------------------------- geometry
def flange_to_camera():
    """T_flange_camera. The optical axis is parallel to the flange Z axis."""
    return cal.make_transform(np.eye(3), config.CAMERA.flange_to_camera_xyz)


def camera_pose(robot, q):
    """T_world_camera from forward kinematics."""
    return fk.forward_kinematics(robot, q).A @ flange_to_camera()


def scaled_camera(scale=0.5):
    """Nominal camera at a lower resolution, to keep the simulation fast."""
    camera = cal.nominal_camera()
    K = camera.K.copy()
    K[:2] *= scale
    size = tuple(int(round(v * scale)) for v in camera.image_size)
    return cal.CameraModel(K, camera.dist, size)


def board_middle():
    """Middle of the inner corners, in the board frame."""
    return cal.board_points().mean(axis=0)


def board_pose(centre=BOARD_CENTRE):
    """T_world_board for a board lying flat, printed side up."""
    R = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    return cal.make_transform(R, np.asarray(centre) - R @ board_middle())


def desired_view(standoff=STANDOFF):
    """Desired T_camera_board: board centred and facing the camera."""
    return cal.make_transform(
        np.eye(3), np.array([0.0, 0.0, standoff]) - board_middle())


def start_configuration(robot, T_world_board=None):
    """Joint vector that sees the board from an offset, rotated pose."""
    if T_world_board is None:
        T_world_board = board_pose()
    goal = T_world_board @ np.linalg.inv(desired_view())
    R = Rotation.from_euler("zx", [15, 4], degrees=True).as_matrix()
    camera = cal.make_transform(
        R @ goal[:3, :3], goal[:3, 3] + [0.03, -0.02, 0.10])
    flange = camera @ np.linalg.inv(flange_to_camera())
    result = ik.inverse_kinematics(robot, flange, q0=HOME)
    if not result.success:
        raise RuntimeError("no IK solution for the start pose")
    return result.q


# ------------------------------------------------------------------- sensor
class BoardCamera:
    """Simulated eye-in-hand camera looking at a checkerboard."""

    def __init__(self, T_world_board=None, camera=None):
        self.T_world_board = (board_pose() if T_world_board is None
                            else T_world_board)
        self.camera = scaled_camera() if camera is None else camera

    def true_view(self, T_world_camera):
        return np.linalg.inv(T_world_camera) @ self.T_world_board

    def capture(self, T_world_camera):
        """Grayscale camera image."""
        view = self.true_view(T_world_camera)
        points = cal.board_points()
        depths = (points @ view[:3, :3].T + view[:3, 3])[:, 2]
        facing = view[2, 2] > 0.1  # printed side towards the camera
        if depths.min() <= 0.10 or not facing:
            width, height = self.camera.image_size
            return np.full((height, width), 255, np.uint8)
        return cal.render_checkerboard(self.camera, view)

    def measure(self, image):
        """Return (T_camera_board, corners), or (None, None)."""
        corners = cal.detect_corners(image)
        if corners is None:
            return None, None

        half = config.CALIBRATION.square_size / 2
        probe = np.array([[-half, -half, 0.0]])  # must be a black square
        for ordered in (corners, corners[::-1].copy()):
            T = cal.estimate_pose(ordered, self.camera)
            u, v = np.round(cal.project(probe, T, self.camera)[0]).astype(int)
            inside = 0 <= v < image.shape[0] and 0 <= u < image.shape[1]
            if inside and image[v, u] < 128:
                return T, ordered
        return None, None


def annotate(image, sensor, T_camera_board, corners, errors):
    """Draw detections, goal points and errors on the camera view."""
    view = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    camera = sensor.camera

    for u, v in cal.project(cal.board_points(), desired_view(), camera):
        cv2.circle(view, (int(u), int(v)), 4, (0, 200, 0), -1)

    if T_camera_board is None:
        text = "TARGET LOST"
    else:
        cv2.drawChessboardCorners(
            view, config.CALIBRATION.board_inner_corners,
            corners.astype(np.float32).reshape(-1, 1, 2), True)
        rvec = Rotation.from_matrix(T_camera_board[:3, :3]).as_rotvec()
        cv2.drawFrameAxes(view, camera.K, camera.dist, rvec,
                        T_camera_board[:3, 3].copy(), 0.05)
        text = (f"pos {errors[0] * 1000:.1f} mm  "
                f"rot {np.degrees(errors[1]):.2f} deg")

    cv2.putText(view, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 0, 255), 2)
    return view


# -------------------------------------------------------------- PBVS control
def pbvs_error(T_camera_board, standoff=STANDOFF):
    """Desired camera pose seen from the current camera frame.

    Returns (translation, rotation vector).
    """
    T = T_camera_board @ np.linalg.inv(desired_view(standoff))
    return T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_rotvec()


def flange_twist(robot, q, camera_twist):
    """Convert a camera twist (world axes) into the flange twist."""
    offset = fk.forward_kinematics(robot, q).A[:3, :3] @ flange_to_camera()[:3, 3]
    v, w = camera_twist[:3], camera_twist[3:]
    return np.concatenate([v - np.cross(w, offset), w])


def servo_step(robot, q, T_camera_board, dt=config.RMRC.dt, gain=1.0):
    """One PBVS control period. 'gain' scales the configured gains."""
    translation, rotation = pbvs_error(T_camera_board)
    R = camera_pose(robot, q)[:3, :3]
    twist = np.concatenate([
        R @ translation * config.SERVO.linear_gain * gain,
        R @ rotation * config.SERVO.angular_gain * gain])
    twist = velocity.clamp_twist(twist)
    step, _state = singularity.dls_step(
        robot, q, flange_twist(robot, q, twist), dt)
    return step.q


def run(robot, q0, sensor, dt=config.RMRC.dt, gain=1.0, max_steps=600,
        use_images=True, obstacles=None, on_frame=None):
    """Servo until the errors are within tolerance.

    use_images=False uses the true board pose, to test the control alone.
    on_frame(q, image) may return False to stop.
    """
    q = fk.validate_q(q0, robot.n)
    if obstacles is None:
        obstacles = collision.maintenance_obstacles()
    q_path, position_errors, orientation_errors = [q], [], []

    def finish(success, reason):
        return ServoResult(success, reason, np.array(q_path),
                        np.array(position_errors),
                        np.array(orientation_errors))

    for _ in range(max_steps):
        T_wc = camera_pose(robot, q)
        image, corners = None, None
        if use_images:
            image = sensor.capture(T_wc)
            T_cb, corners = sensor.measure(image)
        else:
            T_cb = sensor.true_view(T_wc)

        errors = None
        if T_cb is not None:
            translation, rotation = pbvs_error(T_cb)
            errors = (np.linalg.norm(translation), np.linalg.norm(rotation))
            position_errors.append(errors[0])
            orientation_errors.append(errors[1])

        if on_frame is not None:
            view = (annotate(image, sensor, T_cb, corners, errors)
                    if use_images else None)
            if on_frame(q, view) is False:
                return finish(False, "stopped")

        if T_cb is None:
            return finish(False, "target lost")
        if (errors[0] <= config.SERVO.position_tolerance
                and errors[1] <= config.SERVO.orientation_tolerance):
            return finish(True, "converged")

        q_next = servo_step(robot, q, T_cb, dt, gain)
        if collision.check_configuration(robot, q_next, obstacles):
            return finish(False, "collision")
        q = q_next
        q_path.append(q)

    return finish(False, "step limit reached")


# --------------------------------------------------------------------- demo
def add_board(env, T_world_board):
    """Show the checkerboard in Swift using thin cuboids."""
    import spatialgeometry as sg

    cols, rows = config.CALIBRATION.board_inner_corners
    s = config.CALIBRATION.square_size

    def tile(x, y, z, size, color):
        pose = SE3(T_world_board @ cal.make_transform(np.eye(3), [x, y, z]),
                check=False)
        env.add(sg.Cuboid(scale=[size[0], size[1], 0.001], pose=pose,
                        color=color))

    middle = board_middle()
    tile(middle[0], middle[1], 0.0, ((cols + 3) * s, (rows + 3) * s),
        (1.0, 1.0, 1.0, 1.0))
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:  # board -Z is the visible side
                tile((c - 0.5) * s, (r - 0.5) * s, -0.001, (s, s),
                    (0.0, 0.0, 0.0, 1.0))


def demo():
    import swift

    import get_stl
    import simulation

    env = swift.Swift()
    env.launch(realtime=True)
    paths = get_stl.generate()
    simulation.add_vehicle(env, paths)
    simulation.add_components(env, paths)
    simulation.add_tool_station(env, paths)
    simulation.add_safety_objects(env)
    simulation.add_stl(env, paths, "robot_stand",
                    SE3(ROBOT_BASE[0], ROBOT_BASE[1], 0.0), simulation.DARK)

    sensor = BoardCamera()
    add_board(env, sensor.T_world_board)

    robot = fk.create_robot(SE3(*ROBOT_BASE))
    q0 = start_configuration(robot)
    robot.q = q0
    robot.add_to_env(env)
    tool = simulation.add_stl(
        env, paths, "nut_runner", robot.fkine(q0), simulation.AMBER)

    def show(q, view):
        robot.q = q
        tool.T = fk.forward_kinematics(robot, q).A
        env.step(config.RMRC.dt)
        cv2.imshow("Hand camera", view)
        return (cv2.waitKey(1) & 0xFF) != ord("q")

    env.set_camera_pose([3.4, 1.6, 2.0], [1.5, 0.0, 0.6])
    result = run(robot, q0, sensor, on_frame=show)
    print(f"PBVS: {result.reason} after {len(result.q_path) - 1} steps")

    print("Press any key in the camera window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    demo()