# Mechanical & Electrical Maintenance Robotic Simulation Platform

A Python simulation in which one OMRON TM12 robot arm inspects and services a
simplified vehicle. The whole process is started from a single button in a
browser interface.

## 1. Overview

The platform combines three areas:

- **Engineering prediction:** estimate component condition and fault location.
- **Robotic control:** kinematics, planning, motion control and visual servoing.
- **Simulation and visualisation:** 3D scene, hand camera and web GUI.

### Maintenance operations

| Task | Tool | Target |
|---|---|---|
| Component inspection | Integrated camera | Checkerboard target in the engine bay |
| Battery replacement | Wide gripper | Battery and tray |
| Fuse replacement | Fine gripper | Fuse box |
| Bolt tightening | Nut runner | Four engine block bolts |
| Wheel nut service | Nut runner | Five nuts on the front left wheel |

## 2. Workflow

```mermaid
flowchart TD
    A[Start] --> B[Camera calibration]
    B --> C[EKF condition and position estimation]
    C --> D[Inspection with PBVS]
    D --> E[Select the worst component]
    E --> F[Plan and execute the repair]
    F --> G[Verify with new measurements]
    G -->|faults remain| E
    G -->|no faults| H[Done]
```

## 3. Architecture

| Module | Responsibility |
|---|---|
| `config.py` | Robot, camera, control and estimation parameters |
| `fk.py` | Forward kinematics (standard DH) |
| `ik.py` | Inverse kinematics (damped least squares) |
| `traj.py` | Quintic joint and straight-line Cartesian trajectories |
| `collision.py` | Line, plane, sphere and box intersection checks |
| `planner.py` | Bidirectional RRT path planning |
| `velocity.py` | Resolved Motion Rate Control (RMRC) |
| `singularity.py` | Manipulability prediction and DLS correction |
| `calibration.py` | Zhang calibration, PnP and hand-eye calibration |
| `estimator.py` | EKF estimation and maintenance prioritisation |
| `controller.py` | PID control and motion execution |
| `visual_servoing.py` | Position-Based Visual Servoing and hand camera |
| `get_stl.py` | Generation of custom STL models |
| `simulation.py` | Static 3D scene viewer, without control logic |
| `gui.py` | Web server, sliders, run controls and camera view |
| `main.py` | Full maintenance workflow |

Tests are in `tests/`. `conftest.py` makes the project root importable.

## 4. Technical Notes

### Conventions

- Units are metres, radians, seconds and kilograms, unless stated otherwise.
- `T_a_b` is the pose of frame `b` expressed in frame `a`.
- World origin: ground level at the centre of the vehicle, `+X` forward,
  `+Z` up.
- Twists are `[vx, vy, vz, wx, wy, wz]` in the world frame.

### Methods

- **Motion planning:** a direct joint motion is tried first. If it is blocked,
  a bidirectional RRT searches for a path and shortcuts it.
- **Contact motions:** straight-line approach and retract.
- **Singularity handling:** `w = sqrt(det(J J^T))`. Damping rises when `w`
  falls below the configured threshold.
- **Control:** joint PID with velocity feedforward and anti-windup, applied to
  a first-order joint model.
- **Estimation:** one EKF for condition and degradation rate, one for the 3D
  fault position. Default warning and fault limits are 0.60 and 0.35.
- **Calibration:** the reprojection error must not exceed 0.5 px.

### Robot base positions in `main.py`

| Station | Position (x, y, z) | Used for |
|---|---|---|
| Engine | (2.25, 0.00, 0.70) | Inspection, battery, fuse, bolts |
| Wheel | (1.25, 1.80, 0.70) | Wheel nuts |

`simulation.py`, `gui.py` and `visual_servoing.py` use their own display or
demonstration base position.

## 5. Installation

Requirements: Python 3.12 and a modern web browser.

`requirements.txt`:

```text
ir-support-full==0.2.4
roboticstoolbox-python==1.3.1
spatialgeometry==1.4.2
swift-sim==1.1.0
opencv-python==4.11.0.86
scipy
trimesh
pytest
```

```bash
python3.12 -m venv venv
source venv/bin/activate        # Windows: .\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 6. Usage

| Command | Purpose |
|---|---|
| `python main.py` | Full process with GUI and Swift view |
| `python main.py --no-3d` | Full process with GUI only |
| `python gui.py` | Manual control and inspection demo |
| `python visual_servoing.py` | PBVS demo |
| `python simulation.py` | View the scene only |
| `python get_stl.py` | Regenerate the STL models |
| `pytest -v` | Run all tests |

### GUI controls

| Control | Behaviour |
|---|---|
| Start | Runs the process |
| Pause / Resume | Holds or continues the motion |
| Reset | Restores the initial state |
| E-STOP | Stops the simulation until Reset |
| Joint sliders | Move individual joints |
| Velocity sliders | Move the flange while held |
| Record | Records the screen and downloads the video |

The GUI listens on `127.0.0.1:8000`.

## 7. Limitations

- This is a kinematic simulation. Forces, torque and contact are not modelled.
- Sensor data for condition and fault position is simulated.
- The hand camera renders only the checkerboard target.
- Tool changes and stand relocation are instantaneous.
- Collision checking uses simplified shapes and does not include carried parts.
- The vehicle and components are simplified models.
- The robot model has not been fully verified against the manufacturer data.
- The E-STOP is a software function, not a safety device for real hardware.

## 8. Acknowledgements

Built with Robotics Toolbox for Python, Spatial Math, Swift, IR Support,
NumPy, SciPy, OpenCV and trimesh. Robot dimensions were taken from the OMRON
collaborative robot datasheet (Cat. No. I837-E-17).

## 9. License

See [LICENSE.md](LICENSE.md). Third-party libraries, models and documents keep
their own licenses.