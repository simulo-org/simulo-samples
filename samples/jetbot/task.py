"""Train a JetBot to turn to a commanded direction and drive along it.

The task is shared by every version of this app: ``preview.py``, ``train.py``, ``eval.py``
and ``play.py`` are thin entry files over it. The robot is the catalog
``jetbot:v9``. Its wheels keep the catalog torque limit (0.039 N*m stall torque,
2 N*m*s/rad velocity gain) and use wheel-joint damping derived from the motor's published
stall torque and no-load speed. The recipe keeps a margin for heading control:

* The episode lasts 10 s, so a half turn still leaves time to drive.
* The wheel target scale is 6 rad/s, about 0.18 m/s. The catalog actuator allows
  10 rad/s, but policies trained at that scale held a heading error of more than
  30 degrees while they moved.
* Reward: 3 times heading alignment plus 3 times the speed along the command. At
  0.18 m/s the speed term is worth 0.54, far less than the 6 that a half turn gains
  in alignment, so driving backward toward the command does not pay.

Observation (6-dim): the robot's forward direction as a unit vector (3) and the commanded
direction as a unit vector (3, XY plane, re-randomized each episode). Action (2-dim): left
and right wheel angular velocity, scaled by the declared action channels. The command arrow in
live view and recordings shows the commanded direction; it is visual only.

An episode succeeds when, over its last 0.5 s, the mean heading is within 30 degrees
of the command and the mean speed along it is at least 0.05 m/s.
"""

from __future__ import annotations

import math
from typing import Tuple

import simulo

# An episode succeeds when these hold on average over its last half second.
SUCCESS_WINDOW_S = 0.5
SUCCESS_MIN_ALIGNMENT = math.cos(math.radians(30.0))
SUCCESS_MIN_SPEED = 0.05  # [m/s] along the commanded direction

# The JetBot robot — a validated, version-pinned global-catalog asset.
jetbot = simulo.Asset.from_registry("simulo/robot/jetbot:v9")

# Advanced: pick a different Simulo runtime with
# App("name", runtime=simulo.Runtime.from_registry("simulo/simulo-engine:2026.10"));
# see the Runtimes docs.
app = simulo.App("jetbot")

# The ONE module-level heavy import — deferred under the runtime guard so discovery
# records it as a remote import instead of resolving it.
with app.runtime.imports():
    import torch  # noqa: F401  (resolved only in execution mode)


def _quat_to_forward(quat: torch.Tensor) -> torch.Tensor:
    """Rotate the unit X vector ``[1, 0, 0]`` by a per-env quaternion (wxyz).

    Plain typed module-level helper (not itself decorated) — ``torch.jit.script``
    recursively compiles it when it is called from the ``@app.runtime.torch_jit`` reward
    kernel below, and it also runs eagerly when called directly from
    ``JetbotTask.get_observations``.
    """
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    forward_x = 1.0 - 2.0 * (y * y + z * z)
    forward_y = 2.0 * (x * y + w * z)
    forward_z = 2.0 * (x * z - w * y)
    return torch.stack([forward_x, forward_y, forward_z], dim=-1)


@app.runtime.torch_jit
def _compute_rewards(
    rew_scale_alignment: float,
    rew_scale_velocity: float,
    root_quat: torch.Tensor,
    root_lin_vel: torch.Tensor,
    commands: torch.Tensor,
) -> torch.Tensor:
    """JIT-compiled alignment + velocity reward kernel.

    ``@app.runtime.torch_jit`` is a no-op marker at submit and real ``torch.jit.script`` during
    execution, so this lives at module level and is torch-free to *define* during
    discovery (its body never runs at submit). ``_quat_to_forward`` is compiled
    transitively — TorchScript recursively scripts plain typed functions it calls.
    """
    forward = _quat_to_forward(root_quat)
    alignment = (forward * commands).sum(dim=-1)
    velocity_in_cmd_dir = (root_lin_vel[:, :2] * commands[:, :2]).sum(dim=-1)
    reward = rew_scale_alignment * alignment + rew_scale_velocity * velocity_in_cmd_dir
    # ``.view(-1)`` is harmless belt-and-braces here — nothing above ``.squeeze()``s,
    # so ``reward`` is already (num_envs,) even when num_envs == 1 — but it locks in
    # the per-env reward contract explicitly rather than relying on that being true.
    return reward.view(-1)


class JetbotTask(simulo.Task):
    """Drive a two-wheeled Jetbot in a commanded direction, as fast as possible.

    Observation (6-dim): forward direction unit vector (3) + commanded direction unit
    vector (3, XY-plane). Action (2-dim): left / right wheel angular velocity.
    """

    observation_dim = 6
    action_dim = 2
    action_channels = (
        simulo.ActionChannel(
            name="left wheel velocity",
            joint="left_wheel_joint",
            kind="velocity",
            scale=6.0,
        ),
        simulo.ActionChannel(
            name="right wheel velocity",
            joint="right_wheel_joint",
            kind="velocity",
            scale=6.0,
        ),
    )
    engine_setup = {"motor_spec": "reference"}

    episode_length_s = 10.0
    rew_scale_alignment = 3.0
    rew_scale_velocity = 3.0

    # Framework-injected at runtime by ``simulo.core.Task`` / ``LearningEnv`` (declared
    # here only so the type checker sees the names the methods read; PEP 563 strings).
    device: str
    num_envs: int
    max_episode_length: int
    episode_length_buf: torch.Tensor

    def __init__(self, with_camera: bool = False):
        super().__init__()
        self._with_camera = with_camera

    def build(self, scene: simulo.Scene) -> None:
        scene.add(simulo.Terrain.plane(name="ground"), at="/World", per_environment=False)
        scene.add(
            simulo.Light.dome(name="light", intensity=2000.0, color=(0.75, 0.75, 0.75)),
            at="/World",
            per_environment=False,
        )
        self.robot = simulo.Robot(
            asset=jetbot,
            initial_pose=simulo.Pose.identity(),
        )
        scene.add(self.robot, at="/World/Robot")
        # The heading command: the viewer draws it as chevrons on the floor that point the
        # commanded way, next to the robot's actual heading, in the viewer's accent color.
        self.command_marker = simulo.Visual.arrow(
            name="command", length=0.25, radius=0.01, color=None, role="command"
        )
        scene.add(self.command_marker, at="/World/markers/command")
        if self._with_camera:
            scene.add(
                simulo.Camera(
                    width=640,
                    height=480,
                    data_types=["rgb"],
                    update_period=1.0 / 30.0,
                    offset=simulo.SensorOffset.look_at(pos=(0.0, 0.0, 5.0), target=(0.0, 0.0, 0.0)),
                ),
                at="/World/overhead_cam",
                per_environment=False,
            )

    def on_start(self, env: simulo.LearningEnv) -> None:
        left = self.robot.find_joints("left_wheel_joint")
        right = self.robot.find_joints("right_wheel_joint")
        self._wheel_joint_ids = left + right

        window = round(SUCCESS_WINDOW_S / env.dt)
        self._recent_alignment = torch.zeros((self.num_envs, window), device=self.device)
        self._recent_speed = torch.zeros((self.num_envs, window), device=self.device)
        self._recent_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.commands = torch.zeros((self.num_envs, 3), device=self.device)
        self._randomize_commands(torch.arange(self.num_envs, device=self.device))

    def get_observations(self) -> torch.Tensor:
        # pose is [x, y, z, qw, qx, qy, qz]; the quaternion is the last four columns.
        forward = _quat_to_forward(self.robot.state.pose[:, 3:7])
        return torch.cat([forward, self.commands], dim=-1)

    def get_rewards(self) -> torch.Tensor:
        return _compute_rewards(
            self.rew_scale_alignment,
            self.rew_scale_velocity,
            self.robot.state.pose[:, 3:7],
            self.robot.state.linear_velocity,
            self.commands,
        )

    def get_dones(self) -> Tuple[dict[str, torch.Tensor], torch.Tensor]:
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        terminated = {}
        return terminated, truncated

    def apply_actions(self, actions: torch.Tensor) -> None:
        # LearningEnv has already scaled the policy output by the declared velocity
        # channels. Clamp in those mapped units, preserving the frozen task's
        # raw-action clamp to [-1, 1] without applying the scale twice.
        mapped_limit = 6.0
        actions = torch.clamp(actions, -mapped_limit, mapped_limit)
        self.robot.set_joint_velocity_target(actions, joint_ids=self._wheel_joint_ids)

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        num_resets = len(env_ids)
        if num_resets == 0:
            return
        self.robot.reset(env_ids)
        self._recent_count[env_ids] = 0
        self._randomize_commands(env_ids)

    def _randomize_commands(self, env_ids: torch.Tensor) -> None:
        """Generate new random XY-plane unit-vector direction commands."""
        n = len(env_ids)
        angles = torch.rand(n, device=self.device) * 2 * math.pi
        self.commands[env_ids, 0] = torch.cos(angles)
        self.commands[env_ids, 1] = torch.sin(angles)
        self.commands[env_ids, 2] = 0.0
        self._update_command_marker()

    def _update_command_marker(self) -> None:
        position = self.robot.state.pose[:, :3].clone()
        position[:, 2] += 0.25
        half_yaw = torch.atan2(self.commands[:, 1], self.commands[:, 0]) / 2.0
        zero = torch.zeros_like(half_yaw)
        quaternion = torch.stack([torch.cos(half_yaw), zero, zero, torch.sin(half_yaw)], dim=-1)
        self.command_marker.set_pose(position, quaternion)

    def on_post_physics_step(self) -> None:
        self._update_command_marker()
        self._record_recent_motion()

    def _record_recent_motion(self) -> None:
        forward = _quat_to_forward(self.robot.state.pose[:, 3:7])
        speed = (self.robot.state.linear_velocity[:, :2] * self.commands[:, :2]).sum(dim=-1)
        self._recent_alignment = torch.roll(self._recent_alignment, -1, dims=1)
        self._recent_speed = torch.roll(self._recent_speed, -1, dims=1)
        self._recent_alignment[:, -1] = (forward * self.commands).sum(dim=-1)
        self._recent_speed[:, -1] = speed
        self._recent_count = torch.clamp(self._recent_count + 1, max=self._recent_speed.shape[1])

    def drove_along_command(self) -> torch.Tensor:
        """Return whether the mean heading and speed over a full success window meet the bar."""
        full = self._recent_count >= self._recent_speed.shape[1]
        aligned = self._recent_alignment.mean(dim=1) >= SUCCESS_MIN_ALIGNMENT
        moving = self._recent_speed.mean(dim=1) >= SUCCESS_MIN_SPEED
        return full & aligned & moving
