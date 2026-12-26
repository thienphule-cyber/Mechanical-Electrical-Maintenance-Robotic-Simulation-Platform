"""Generate the custom STL models that the robot libraries do not provide.

Run:
    python get_stl.py

Units are metres. STL stores no colour, so colours are set in simulation.py.
All dimensions are simplified assumptions for visualisation only.

Local frames:
    vehicle_body : ground level, centre of the car, +X forward, +Z up
    wheel        : hub centre, axle along Y, outer face towards +Y
    wheel_nut    : centre of the nut, axis along Z
    components   : centre of the bottom face, +Z up
    tools        : robot flange face, tool points along +Z
    fingers      : mounting face, finger points along +Z
"""

from pathlib import Path

import numpy as np
import trimesh
from trimesh.creation import annulus, box, cylinder
from trimesh.transformations import rotation_matrix, translation_matrix

OUTPUT_DIR = Path(__file__).resolve().parent / "assets" / "stl"
SECTIONS = 40
FLANGE_RADIUS = 0.0315  # TM flange diameter 63 mm (datasheet)

# Axis along Y instead of Z
ALONG_Y = rotation_matrix(-np.pi / 2, [1, 0, 0])


def cube(size, center):
    """Box of the given size, centred at 'center'."""
    return box(extents=size, transform=translation_matrix(center))


def rod(radius, height, center, sections=SECTIONS):
    """Cylinder along Z, centred at 'center'."""
    return cylinder(radius=radius, height=height, sections=sections,
                    transform=translation_matrix(center))


def merge(*parts):
    """Combine several solids into one mesh."""
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------- vehicle
def vehicle_body():
    """Simplified car with an open engine bay at the front."""
    return merge(
        cube((3.80, 1.36, 0.12), (0.0, 0.0, 0.44)),     # floor pan
        cube((1.80, 1.34, 0.45), (0.0, 0.0, 0.72)),     # lower cabin
        cube((1.30, 1.26, 0.45), (-0.15, 0.0, 1.16)),   # roof section
        cube((1.02, 1.34, 0.40), (-1.39, 0.0, 0.69)),   # trunk
        cube((1.02, 0.08, 0.36), (1.39, 0.64, 0.67)),   # left fender
        cube((1.02, 0.08, 0.36), (1.39, -0.64, 0.67)),  # right fender
        cube((0.08, 1.22, 0.30), (1.86, 0.0, 0.64)),    # front panel
    )


def wheel():
    """Tyre, rim disc and hub."""
    tyre = annulus(r_min=0.21, r_max=0.32, height=0.22,
                sections=SECTIONS, transform=ALONG_Y)
    rim = cylinder(radius=0.215, height=0.14, sections=SECTIONS,
                transform=ALONG_Y)
    hub = cylinder(radius=0.08, height=0.19, sections=SECTIONS,
                transform=ALONG_Y)
    return merge(tyre, rim, hub)


def wheel_nut():
    """Hexagonal nut."""
    return annulus(r_min=0.006, r_max=0.012, height=0.016, sections=6)


# ------------------------------------------------------------- components
def bolt():
    """Hex-head bolt. The origin is the underside of the head."""
    return merge(
        rod(0.012, 0.010, (0, 0, 0.005), sections=6),
        rod(0.006, 0.032, (0, 0, -0.015)),
    )


def battery():
    """Small battery, narrow enough for a 140 mm gripper."""
    return merge(
        cube((0.24, 0.13, 0.19), (0, 0, 0.095)),
        rod(0.010, 0.022, (-0.08, 0.03, 0.199)),
        rod(0.010, 0.022, (0.08, 0.03, 0.199)),
    )


def battery_tray():
    """Base plate with two end stops."""
    return merge(
        cube((0.28, 0.17, 0.012), (0, 0, 0.006)),
        cube((0.015, 0.17, 0.040), (-0.131, 0, 0.030)),
        cube((0.015, 0.17, 0.040), (0.131, 0, 0.030)),
    )


def fuse():
    """Blade fuse with two terminals."""
    return merge(
        cube((0.019, 0.006, 0.013), (0, 0, 0.0145)),
        cube((0.003, 0.001, 0.009), (-0.006, 0, 0.0045)),
        cube((0.003, 0.001, 0.009), (0.006, 0, 0.0045)),
    )


def fuse_box():
    """Open box with four slot dividers."""
    parts = [
        cube((0.16, 0.10, 0.010), (0, 0, 0.005)),
        cube((0.16, 0.006, 0.040), (0, 0.047, 0.028)),
        cube((0.16, 0.006, 0.040), (0, -0.047, 0.028)),
        cube((0.006, 0.088, 0.040), (0.077, 0, 0.028)),
        cube((0.006, 0.088, 0.040), (-0.077, 0, 0.028)),
    ]
    parts += [cube((0.004, 0.06, 0.014), (x, 0, 0.016))
            for x in (-0.045, -0.015, 0.015, 0.045)]
    return merge(*parts)


# ------------------------------------------------------------------ tools
def adapter():
    """Flange adapter shared by all tools."""
    return rod(FLANGE_RADIUS, 0.012, (0, 0, 0.006))


def nut_runner():
    """Motor housing, spindle and socket. Tool tip at z = 0.20 m."""
    socket = annulus(r_min=0.012, r_max=0.018, height=0.035, sections=SECTIONS,
                    transform=translation_matrix((0, 0, 0.1825)))
    return merge(
        adapter(),
        rod(0.030, 0.110, (0, 0, 0.066)),
        rod(0.012, 0.050, (0, 0, 0.143)),
        socket,
    )


def fine_gripper_body():
    return merge(adapter(), cube((0.070, 0.040, 0.050), (0, 0, 0.036)))


def fine_finger():
    """One finger for fuses. Use two, mirrored."""
    return merge(
        cube((0.006, 0.010, 0.030), (0, 0, 0.015)),
        cube((0.003, 0.006, 0.022), (0, 0, 0.040)),
    )


def wide_gripper_body():
    return merge(adapter(), cube((0.180, 0.060, 0.055), (0, 0, 0.0385)))


def wide_finger():
    """One finger for the battery. Use two, mirrored."""
    return merge(
        cube((0.015, 0.040, 0.120), (0, 0, 0.060)),
        cube((0.020, 0.040, 0.020), (0, 0, 0.125)),
    )


# ------------------------------------------------------------ environment
def robot_stand():
    """Pedestal for the robot. Mounting face at z = 0.70 m."""
    return merge(
        cube((0.60, 0.60, 0.04), (0, 0, 0.02)),
        cube((0.16, 0.16, 0.64), (0, 0, 0.355)),
        cube((0.30, 0.30, 0.03), (0, 0, 0.685)),
    )


MODELS = (
    vehicle_body, wheel, wheel_nut, bolt, battery, battery_tray, fuse,
    fuse_box, nut_runner, fine_gripper_body, fine_finger,
    wide_gripper_body, wide_finger, robot_stand,
)


def generate(output_dir=OUTPUT_DIR):
    """Export every model as binary STL and return {name: path}."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for builder in MODELS:
        name = builder.__name__
        path = output_dir / f"{name}.stl"
        builder().export(path)
        paths[name] = path
    return paths


if __name__ == "__main__":
    for name, path in generate().items():
        mesh = trimesh.load_mesh(path)
        size = ", ".join(f"{v:.3f}" for v in mesh.extents)
        print(f"{name:20s} size (m): {size}")
    print(f"Saved to: {OUTPUT_DIR}")