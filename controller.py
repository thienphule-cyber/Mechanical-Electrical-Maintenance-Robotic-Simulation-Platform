"""Main motion control: PID, kinematics integration and execution.

The joints are simulated as velocity-controlled actuators with a first
order lag. Units: radians, metres, seconds.
"""

from dataclasses import dataclass

import numpy as np

import collision
import config
import fk
import ik
import singularity
import traj


class MotionRejected(RuntimeError):
    """A motion was refused before execution."""


@dataclass(frozen=True)
class ExecutionResult:
    success: bool
    t: np.ndarray          # (N,)
    q: np.ndarray          # (N, 6) measured
    reference: np.ndarray  # (N, 6)
    final_error: float     # largest joint error at the end, rad
    max_error: float       # largest joint error during the motion, rad


class PIDController:
    """Independent PID loop for each joint, with velocity feedforward."""

    def __init__(self, kp=config.PID.kp, ki=config.PID.ki,
                kd=config.PID.kd, integral_limit=config.PID.integral_limit,
                output_limit=config.ROBOT.joint_speed_limits):
        self.kp = np.asarray(kp, dtype=float)
        self.ki = np.asarray(ki, dtype=float)
        self.kd = np.asarray(kd, dtype=float)
        self.integral_limit = float(integral_limit)
        self.output_limit = np.asarray(output_limit, dtype=float)
        self.reset()

    def reset(self):
        self.integral = np.zeros_like(self.kp)

    def update(self, q_ref, q, qd_ref, qd, dt):
        """Return the joint velocity command."""
        if dt <= 0:
            raise ValueError("dt must be positive")
        error = np.asarray(q_ref, dtype=float) - q
        rate_error = np.asarray(qd_ref, dtype=float) - qd

        integral = np.clip(self.integral + error * dt,
                        -self.integral_limit, self.integral_limit)
        output = (qd_ref + self.kp * error + self.ki * integral
                  + self.kd * rate_error)

        # Anti-windup: freeze the integral while pushing into saturation
        saturated = (np.abs(output) > self.output_limit) & (output * error > 0)
        self.integral = np.where(saturated, self.integral, integral)
        return np.clip(output, -self.output_limit, self.output_limit)


class JointPlant:
    """Simulated joints: the velocity follows the command with a lag."""

    def __init__(self, q0, time_constant=0.05, disturbance=None):
        self.q = fk.validate_q(q0).copy()
        self.qd = np.zeros_like(self.q)
        self.time_constant = float(time_constant)
        self.disturbance = (np.zeros_like(self.q) if disturbance is None
                            else np.asarray(disturbance, dtype=float))

    def step(self, command, dt):
        alpha = dt / (self.time_constant + dt)
        self.qd += alpha * (command + self.disturbance - self.qd)
        limits = np.asarray(config.ROBOT.joint_limits)
        q = self.q + self.qd * dt
        self.q = np.clip(q, -limits, limits)
        self.qd[self.q != q] = 0.0  # stopped by a joint limit
        return self.q.copy()


class MotionController:
    def __init__(self, robot, q0, obstacles=None, tool="flange",
                on_step=None, dt=config.RMRC.dt, tolerance=2e-3,
                settle_time=3.0):
        """on_step(q) is called after every control period."""
        if tool not in fk.TOOL_LENGTHS:
            raise ValueError(f"Unknown tool: {tool}")
        self.robot = robot
        self.obstacles = (collision.maintenance_obstacles()
                        if obstacles is None else list(obstacles))
        self.tool = tool
        self.on_step = on_step
        self.dt = dt
        self.tolerance = tolerance
        self.settle_time = settle_time
        self.pid = PIDController()
        self.plant = JointPlant(q0)

    @property
    def q(self):
        return self.plant.q.copy()

    def pose(self):
        return fk.forward_kinematics(self.robot, self.q, self.tool)

    def _check(self, q_path):
        hit = collision.check_path(
            self.robot, q_path, self.obstacles, self.tool)
        if hit is not None:
            raise MotionRejected(f"collision at sample {hit[0]}: {hit[1]}")

    def execute(self, trajectory):
        """Track a joint trajectory, then settle on its last point."""
        self._check(trajectory.q)
        self.pid.reset()
        log_t, log_q, log_ref = [0.0], [self.q], [trajectory.q[0]]

        def advance(q_ref, qd_ref):
            command = self.pid.update(
                q_ref, self.plant.q, qd_ref, self.plant.qd, self.dt)
            q = self.plant.step(command, self.dt)
            log_t.append(log_t[-1] + self.dt)
            log_q.append(q)
            log_ref.append(q_ref)
            if self.on_step is not None:
                self.on_step(q)

        for q_ref, qd_ref in zip(trajectory.q[1:], trajectory.qd[1:]):
            advance(q_ref, qd_ref)

        goal = trajectory.q[-1]
        for _ in range(int(round(self.settle_time / self.dt))):
            if np.max(np.abs(goal - self.plant.q)) <= self.tolerance:
                break
            advance(goal, np.zeros_like(goal))

        q_log, ref_log = np.array(log_q), np.array(log_ref)
        final_error = float(np.max(np.abs(goal - q_log[-1])))
        return ExecutionResult(
            success=final_error <= self.tolerance,
            t=np.array(log_t), q=q_log, reference=ref_log,
            final_error=final_error,
            max_error=float(np.max(np.abs(ref_log - q_log))))

    def move_joints(self, q_goal, speed_scale=0.5):
        path = traj.joint_trajectory(
            self.q, q_goal, dt=self.dt, speed_scale=speed_scale)
        return self.execute(path)

    def move_to_pose(self, target, speed_scale=0.5):
        """Point-to-point motion: IK, then a joint space trajectory."""
        solution = ik.inverse_kinematics(
            self.robot, target, q0=self.q, tool=self.tool)
        if not solution.success:
            raise MotionRejected("target pose has no IK solution")
        return self.move_joints(solution.q, speed_scale)

    def _execute_path(self, t, q_path):
        qd = np.gradient(q_path, self.dt, axis=0)
        qd[0] = qd[-1] = 0.0
        return self.execute(
            traj.JointTrajectory(t, q_path, qd, np.zeros_like(qd)))

    def move_linear(self, target):
        """Straight line motion of the tool point."""
        path = traj.cartesian_trajectory(self.pose(), target, dt=self.dt)
        try:
            q_path = traj.cartesian_to_joint(
                self.robot, path, self.q, self.tool)
        except RuntimeError as error:
            raise MotionRejected(str(error)) from error
        return self._execute_path(path.t, q_path)

    def move_velocity(self, twist, duration):
        """RMRC with DLS correction for [vx, vy, vz, wx, wy, wz]."""
        if duration <= 0:
            raise ValueError("duration must be positive")
        steps = max(int(round(duration / self.dt)), 1)
        q_path = [self.q]
        for _ in range(steps):
            step, _state = singularity.dls_step(
                self.robot, q_path[-1], twist, self.dt, self.tool)
            q_path.append(step.q)
        return self._execute_path(
            np.arange(steps + 1) * self.dt, np.array(q_path))