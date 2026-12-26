"""Static visual scene of the maintenance cell. No control logic.

Run:
    python simulation.py

Units are metres. World origin: ground, centre of the car, +X forward.
Positions are a first layout and are not yet checked for reach or collision.
"""

import numpy as np
import spatialgeometry as sg
import swift
from spatialmath import SE3

from ir_support_extra_parts.parts import part_mesh
from ir_support_extra_robots.robots import OmronTM12

import get_stl

# Colours (RGBA)
CAR = (0.15, 0.35, 0.70, 1.0)
TYRE = (0.08, 0.08, 0.08, 1.0)
STEEL = (0.75, 0.76, 0.78, 1.0)
DARK = (0.25, 0.26, 0.28, 1.0)
BLACK = (0.12, 0.12, 0.12, 1.0)
RED = (0.85, 0.15, 0.10, 1.0)
AMBER = (0.95, 0.65, 0.05, 1.0)
CREAM = (0.90, 0.88, 0.75, 1.0)

ROBOT_BASE = SE3(2.40, 0.0, 0.70)
# Display pose only (degrees): tool pointing down over the engine bay
ROBOT_HOME = np.radians([-2, -57, 64, 83, 90, 88])
BENCH_TOP = 0.93


def add_stl(env, paths, name, pose, color):
    """Add one generated STL model to the scene."""
    shape = sg.Mesh(filename=str(paths[name]), pose=pose, color=color)
    env.add(shape)
    return shape


def add_part(env, name, pose):
    """Add one model from the ir-support parts library."""
    shape = part_mesh(name, pose=pose)
    env.add(shape)
    return shape


def add_vehicle(env, paths):
    add_stl(env, paths, "vehicle_body", SE3(), CAR)

    # Four wheels, five nuts on each outer face
    for x in (1.25, -1.25):
        for side in (1, -1):
            y = 0.80 * side
            add_stl(env, paths, "wheel", SE3(x, y, 0.32), TYRE)
            for angle in np.linspace(0, 2 * np.pi, 5, endpoint=False):
                pose = SE3(x + 0.05 * np.cos(angle),
                           y + 0.103 * side,
                           0.32 + 0.05 * np.sin(angle)) * SE3.Rx(np.pi / 2)
                add_stl(env, paths, "wheel_nut", pose, STEEL)


def add_components(env, paths):
    """Engine bay: engine block with bolts, battery and fuse box."""
    env.add(sg.Cuboid(scale=[0.30, 0.40, 0.20],
                    pose=SE3(1.15, 0.0, 0.60), color=DARK))
    for x in (1.05, 1.25):
        for y in (-0.14, 0.14):
            add_stl(env, paths, "bolt", SE3(x, y, 0.70), STEEL)

    add_stl(env, paths, "battery_tray", SE3(1.45, 0.30, 0.50), DARK)
    add_stl(env, paths, "battery", SE3(1.45, 0.30, 0.512), BLACK)

    add_stl(env, paths, "fuse_box", SE3(1.45, -0.30, 0.50), BLACK)
    for dx, color in zip((-0.03, 0.0, 0.03), (RED, AMBER, CREAM)):
        add_stl(env, paths, "fuse", SE3(1.45 + dx, -0.30, 0.51), color)


def add_robot(env, paths):
    """Stand, TM12 arm and the nut runner mounted on the flange."""
    add_stl(env, paths, "robot_stand",
            SE3(ROBOT_BASE.t[0], ROBOT_BASE.t[1], 0.0), DARK)

    robot = OmronTM12(base=ROBOT_BASE)
    robot.q = ROBOT_HOME
    robot.add_to_env(env)

    add_stl(env, paths, "nut_runner", robot.fkine(robot.q), AMBER)
    return robot


def add_tool_station(env, paths):
    """Workbench with spare tools and spare parts."""
    add_part(env, "Workbench", SE3(2.40, -1.50, 0.0))

    def on_bench(x, y):
        return SE3(x, y, BENCH_TOP)

    # Fine gripper with two mirrored fingers
    add_stl(env, paths, "fine_gripper_body", on_bench(1.55, -1.50), DARK)
    for sign, yaw in ((-1, 0.0), (1, np.pi)):
        pose = on_bench(1.55 + 0.012 * sign, -1.50) * SE3(0, 0, 0.061)
        add_stl(env, paths, "fine_finger", pose * SE3.Rz(yaw), STEEL)

    # Wide gripper with two mirrored fingers
    add_stl(env, paths, "wide_gripper_body", on_bench(1.90, -1.50), DARK)
    for sign, yaw in ((-1, 0.0), (1, np.pi)):
        pose = on_bench(1.90 + 0.070 * sign, -1.50) * SE3(0, 0, 0.066)
        add_stl(env, paths, "wide_finger", pose * SE3.Rz(yaw), STEEL)

    add_stl(env, paths, "battery", on_bench(2.30, -1.50), BLACK)
    add_part(env, "Toolbox", on_bench(3.00, -1.50))
    add_part(env, "emergencyStopButton", on_bench(3.48, -1.50))


def add_safety_objects(env):
    add_part(env, "SafetyRailing", SE3(1.3, 2.30, 0.0))
    add_part(env, "SafetyRailing", SE3(-1.3, 2.30, 0.0))
    add_part(env, "SafetyLightCurtain", SE3(3.50, 1.20, 0.0))
    add_part(env, "SafetyLightCurtain", SE3(3.50, -0.70, 0.0))
    add_part(env, "FireExtinguisher", SE3(-2.40, -1.60, 0.0))
    add_part(env, "LightTower", SE3(3.50, 1.80, 0.0))


def build_scene(env):
    """Load every visual object and return the robot."""
    paths = get_stl.generate()
    add_vehicle(env, paths)
    add_components(env, paths)
    robot = add_robot(env, paths)
    add_tool_station(env, paths)
    add_safety_objects(env)
    return robot


def main():
    env = swift.Swift()
    env.launch(realtime=True)
    build_scene(env)
    env.set_camera_pose([5.0, 3.2, 3.0], [1.2, 0.0, 0.6])
    env.step()
    env.hold()


if __name__ == "__main__":
    main()