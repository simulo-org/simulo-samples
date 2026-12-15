"""Train a 21-DOF humanoid with an Engine locomotion reward adaptation.

The task keeps the public sample API torch-free during discovery. At execution it uses
a 75-value observation layout, a 15-second episode, and fall termination.
The effort gears come from MuJoCo's ``humanoid:v3`` model. The Engine public robot
state supplies joint limits, so the reward also uses an explicit near-limit cost.
Its positive progress reward caps at 0.15 m/s, enough to cover 2.25 m in a 15-second
episode; the reward cap does not limit mechanical speed.
"""

from __future__ import annotations

from typing import Tuple

import simulo

# The humanoid robot — a validated, version-pinned global-catalog asset.
humanoid = simulo.Asset.from_registry("simulo/robot/humanoid:v3")

# Advanced: pick a different Simulo runtime with
# App("name", runtime=simulo.Runtime.from_registry("simulo/simulo-engine:2026.10"));
# see the Runtimes docs.
app = simulo.App("humanoid")

# The ONE module-level heavy import — deferred under the runtime guard so discovery
# records it as a remote import instead of resolving it.
with app.runtime.imports():
    import torch  # noqa: F401  (resolved only in execution mode)


def _quat_rotate(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate one per-environment vector by one wxyz quaternion."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    vx, vy, vz = vec[:, 0], vec[:, 1], vec[:, 2]
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    rx = vx + w * tx + (y * tz - z * ty)
    ry = vy + w * ty + (z * tx - x * tz)
    rz = vz + w * tz + (x * ty - y * tx)
    return torch.stack([rx, ry, rz], dim=-1)


def _normalize_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _heading_features(
    root_quat: torch.Tensor,
    to_target: torch.Tensor,
    up_vec: torch.Tensor,
    heading_vec: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return yaw, roll, target angle, up projection, and heading projection."""
    heading_world = _quat_rotate(root_quat, heading_vec)
    up_world = _quat_rotate(root_quat, up_vec)
    target_angle = torch.atan2(to_target[:, 2], to_target[:, 0])
    flat_target = to_target.clone()
    flat_target[:, 2] = 0.0
    target_direction = flat_target / torch.clamp(
        torch.linalg.vector_norm(flat_target, dim=-1, keepdim=True), min=1e-6
    )

    w, x, y, z = root_quat[:, 0], root_quat[:, 1], root_quat[:, 2], root_quat[:, 3]
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return (
        _normalize_angle(yaw),
        _normalize_angle(roll),
        _normalize_angle(target_angle - yaw),
        up_world[:, 2],
        torch.sum(heading_world * target_direction, dim=-1),
    )


@app.runtime.torch_jit
def _compute_rewards(
    up_weight: float,
    heading_weight: float,
    actions_cost_scale: float,
    energy_cost_scale: float,
    dof_vel_scale: float,
    alive_reward_scale: float,
    death_cost: float,
    near_joint_limit_cost_scale: float,
    progress_reward_weight: float,
    progress_reward_speed_cap: float,
    progress: torch.Tensor,
    heading_projection: torch.Tensor,
    up_projection: torch.Tensor,
    joint_pos: torch.Tensor,
    soft_joint_pos_limits: torch.Tensor,
    joint_vel: torch.Tensor,
    prev_actions: torch.Tensor,
    reset_terminated: torch.Tensor,
) -> torch.Tensor:
    """Calculate the Engine dense reward with an explicit near-joint-limit cost."""
    shaped_progress = progress_reward_weight * torch.clamp(progress, max=progress_reward_speed_cap)
    heading_reward = torch.where(
        heading_projection > 0.8,
        torch.full_like(heading_projection, heading_weight),
        heading_weight * heading_projection / 0.8,
    )
    up_reward = torch.where(
        up_projection > 0.93,
        torch.full_like(up_projection, up_weight),
        torch.zeros_like(up_projection),
    )
    energy = torch.sum(torch.abs(prev_actions * joint_vel * dof_vel_scale), dim=-1)
    action_norm = torch.sum(torch.square(prev_actions), dim=-1)
    lower = soft_joint_pos_limits[:, :, 0]
    upper = soft_joint_pos_limits[:, :, 1]
    joint_pos_normalized = 2.0 * (joint_pos - lower) / (upper - lower) - 1.0
    near_joint_limit_cost = torch.sum(torch.abs(joint_pos_normalized) > 0.98, dim=-1)
    reward = (
        shaped_progress
        + alive_reward_scale
        + up_reward
        + heading_reward
        - actions_cost_scale * action_norm
        - energy_cost_scale * energy
        - near_joint_limit_cost_scale * near_joint_limit_cost
    )
    return torch.where(reset_terminated, torch.full_like(reward, death_cost), reward).view(-1)


class HumanoidTask(simulo.Task):
    """Walk a 21-DOF bipedal humanoid forward while staying upright.

    Observation (75-dim): torso height, base-frame linear and angular velocities,
    yaw, roll, target angle, up and heading projections, joint positions and velocities,
    and previous actions. The reward uses public soft limits for a near-joint-limit cost.
    Action (21-dim): per-joint efforts scaled by ``joint_gears``.
    """

    observation_dim = 75
    action_dim = 21

    episode_length_s = 15.0
    action_scale = 1.0
    engine_setup = {"motor_spec": "reference", "catalog_version": "humanoid:v3"}

    # Output torque per unit action from humanoid:v3's source MJCF actuators.
    # Resolve by name because the source tree order differs from the old USD.
    joint_gears = {
        "abdomen_z": 40.0,
        "abdomen_y": 40.0,
        "abdomen_x": 40.0,
        "hip_x_right": 40.0,
        "hip_z_right": 40.0,
        "hip_y_right": 120.0,
        "knee_right": 80.0,
        "ankle_y_right": 20.0,
        "ankle_x_right": 20.0,
        "hip_x_left": 40.0,
        "hip_z_left": 40.0,
        "hip_y_left": 120.0,
        "knee_left": 80.0,
        "ankle_y_left": 20.0,
        "ankle_x_left": 20.0,
        "shoulder1_right": 20.0,
        "shoulder2_right": 20.0,
        "elbow_right": 40.0,
        "shoulder1_left": 20.0,
        "shoulder2_left": 20.0,
        "elbow_left": 40.0,
    }

    # humanoid:v3 gives its joints no speed or effort limit, so the task sets both. Neither ever
    # binds. apply_actions clamps each action to [-1, 1], so a joint pushes with at most its gear
    # torque, and the effort limit is 1.5 times that. Under saturated random actions no joint
    # passed 220 rad/s, and the speed limit is 300 rad/s.
    joint_speed_limit = 300.0  # [rad/s]
    joint_effort_limit_per_gear = 1.5

    heading_weight = 0.5
    up_weight = 0.1
    energy_cost_scale = 0.05
    actions_cost_scale = 0.01
    alive_reward_scale = 2.0
    death_cost = -1.0
    near_joint_limit_cost_scale = 0.25
    progress_reward_weight = 20.0
    progress_reward_speed_cap = 0.15

    dof_vel_scale = 0.1
    angular_velocity_scale = 0.25

    termination_height = 0.8  # [m] — torso height below this counts as "fallen"

    # Framework-injected at runtime by ``simulo.core.Task`` / ``LearningEnv`` (declared
    # here only so the type checker sees the names the methods read; PEP 563 strings).
    device: str
    num_envs: int
    max_episode_length: int
    episode_length_buf: torch.Tensor
    reset_terminated: torch.Tensor

    def __init__(self, with_camera: bool = False):
        super().__init__()
        self._with_camera = with_camera

    def build(self, scene: simulo.Scene) -> None:
        scene.add(
            simulo.Light.dome(name="light", intensity=2000.0, color=(0.75, 0.75, 0.75)),
            at="/World",
            per_environment=False,
        )
        self.robot = simulo.Robot(
            asset=humanoid,
            initial_pose=simulo.Pose.identity(),
            # The MJCF includes its floor; retain contacts within that asset.
            articulation=simulo.ArticulationConfig(enable_self_collision=True),
            joint_config=[
                simulo.JointConfig(
                    name=name,
                    velocity_limit=self.joint_speed_limit,
                    effort_limit=self.joint_effort_limit_per_gear * gear,
                )
                for name, gear in self.joint_gears.items()
            ],
        )
        scene.add(self.robot, at="/World/Robot")
        # The heading command: role "command" and no color, so the viewer draws command
        # chevrons in its own accent color.
        self.command_marker = simulo.Visual.arrow(
            name="command", length=0.6, radius=0.025, color=None, role="command"
        )
        scene.add(self.command_marker, at="/World/markers/command")
        if self._with_camera:
            scene.add(
                simulo.Camera(
                    width=640,
                    height=480,
                    data_types=["rgb"],
                    update_period=1.0 / 30.0,
                    offset=simulo.SensorOffset.look_at(pos=(8.0, 6.0, 4.0), target=(2.0, 0.0, 1.0)),
                ),
                at="/World/play_camera",
                per_environment=False,
            )

    def on_start(self, env: simulo.LearningEnv) -> None:
        joint_names = self.robot.get_joint_names()
        # Names for the viewer's Motors panel, in action order: the robot's own joint order,
        # the order ``_joint_gears`` and ``apply_actions`` use. Each action is the share of that
        # joint's gear torque, and ``apply_actions`` applies the gear. The channels declare no
        # scale and no unit, so they only name
        # the values and invent none. The engine reads the channels after this method runs.
        self.action_channels = tuple(
            simulo.ActionChannel(name=f"{joint} torque share", joint=joint, kind="command")
            for joint in joint_names
        )
        self._joint_gears = torch.tensor(
            [self.joint_gears[name] for name in joint_names],
            device=self.device,
            dtype=torch.float32,
        )
        self._prev_actions = torch.zeros(
            (self.num_envs, self.action_dim), device=self.device, dtype=torch.float32
        )

        self._up_vec = torch.zeros((self.num_envs, 3), device=self.device)
        self._up_vec[:, 2] = 1.0
        self._heading_vec = torch.zeros((self.num_envs, 3), device=self.device)
        self._heading_vec[:, 0] = 1.0
        self._targets = env.scene.env_origins.clone()
        self._targets[:, 0] += 1000.0
        self._update_command_marker()
        self._potential = self._potential_at(self.robot.state.pose[:, :3])

    def _potential_at(self, position: torch.Tensor) -> torch.Tensor:
        return (
            -torch.linalg.vector_norm((self._targets - position)[:, :2], dim=-1) / self.physics_dt
        )

    def get_observations(self) -> torch.Tensor:
        state = self.robot.state
        yaw, roll, target_angle, up_projection, heading_projection = _heading_features(
            state.pose[:, 3:7],
            self._targets - state.pose[:, :3],
            self._up_vec,
            self._heading_vec,
        )
        joint_pos_rel = state.joint_positions - self.robot.default_joint_positions

        return torch.cat(
            [
                state.pose[:, 2:3],
                state.linear_velocity_in_base_frame,
                state.angular_velocity_in_base_frame * self.angular_velocity_scale,
                yaw.unsqueeze(-1),
                roll.unsqueeze(-1),
                target_angle.unsqueeze(-1),
                up_projection.unsqueeze(-1),
                heading_projection.unsqueeze(-1),
                joint_pos_rel,
                state.joint_velocities * self.dof_vel_scale,
                self._prev_actions,
            ],
            dim=-1,
        )

    def get_rewards(self) -> torch.Tensor:
        state = self.robot.state
        potential = self._potential_at(state.pose[:, :3])
        _, _, _, up_projection, heading_projection = _heading_features(
            state.pose[:, 3:7],
            self._targets - state.pose[:, :3],
            self._up_vec,
            self._heading_vec,
        )
        progress_speed = (potential - self._potential) / self.physics_steps_per_action
        rewards = _compute_rewards(
            self.up_weight,
            self.heading_weight,
            self.actions_cost_scale,
            self.energy_cost_scale,
            self.dof_vel_scale,
            self.alive_reward_scale,
            self.death_cost,
            self.near_joint_limit_cost_scale,
            self.progress_reward_weight,
            self.progress_reward_speed_cap,
            progress_speed,
            heading_projection,
            up_projection,
            state.joint_positions,
            state.soft_joint_position_limits,
            state.joint_velocities,
            self._prev_actions,
            self.reset_terminated,
        )
        self._potential.copy_(potential)
        return rewards

    def get_dones(self) -> Tuple[dict[str, torch.Tensor], torch.Tensor]:
        # robot.state.pose is [x, y, z, qw, qx, qy, qz]; z (height) is column 2.
        terminated = {"robot fell over": self.robot.state.pose[:, 2] < self.termination_height}
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, truncated

    def apply_actions(self, actions: torch.Tensor) -> None:
        # Trained policies can emit values outside the range; clamp before scaling so the robot
        # isn't over-driven.
        actions = torch.clamp(actions, -1.0, 1.0)
        self._prev_actions = actions.clone()
        scaled_efforts = self.action_scale * actions * self._joint_gears
        self.robot.set_joint_effort_target(scaled_efforts)

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        num_resets = len(env_ids)
        if num_resets == 0:
            return
        self.robot.reset(env_ids)
        joint_pos = self.robot.default_joint_positions[env_ids]
        joint_vel = self.robot.default_joint_velocities[env_ids]
        self.robot.set_joint_state(joint_pos, joint_vel, env_ids=env_ids)
        self._prev_actions[env_ids] = 0.0
        self._potential[env_ids] = -1000.0 / self.physics_dt
        self._update_command_marker()

    def _update_command_marker(self) -> None:
        position = self.robot.state.pose[:, :3].clone()
        heading = self._targets[:, :2] - position[:, :2]
        position[:, 2] += 0.5
        half_yaw = torch.atan2(heading[:, 1], heading[:, 0]) / 2.0
        zero = torch.zeros_like(half_yaw)
        quaternion = torch.stack([torch.cos(half_yaw), zero, zero, torch.sin(half_yaw)], dim=-1)
        self.command_marker.set_pose(position, quaternion)

    def on_post_physics_step(self) -> None:
        self._update_command_marker()
