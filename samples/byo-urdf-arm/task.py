"""Define a trainable reaching task for an organization-published URDF arm.

The task observes three joint positions, velocities, target positions, and commanded
positions. Each of the three actions names the angle one joint should hold: a value
from -1 to 1 becomes a joint target from -target_amplitude to +target_amplitude.
"""

from __future__ import annotations

from typing import Tuple

import simulo

# Your URDF-derived robot, published to your OWN org catalog. No publisher segment =>
# resolved against the caller's own org, not "simulo/...".
byo_arm = simulo.Asset.from_registry("robot/byo-urdf-arm:v1")

# Advanced: pick a different Simulo runtime with
# App("name", runtime=simulo.Runtime.from_registry("simulo/simulo-engine:2026.10"));
# see the Runtimes docs.
app = simulo.App("byo-urdf-arm")

# The ONE module-level heavy import — deferred under the runtime guard so discovery
# records it as a remote import instead of resolving it.
with app.runtime.imports():
    import torch  # noqa: F401  (resolved only in execution mode)


@app.runtime.torch_jit
def _compute_rewards(
    rew_scale_distance: float,
    rew_scale_velocity: float,
    rew_scale_settling: float,
    position_tolerance: float,
    settling_tolerance: float,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    target_pos: torch.Tensor,
) -> torch.Tensor:
    """JIT-compiled distance + velocity reward kernel.

    ``@app.runtime.torch_jit`` is a no-op marker at submit (no ``torch`` locally) and
    real ``torch.jit.script`` during execution — so this lives at module level and is
    still torch-free to *define* during discovery (its body never runs at submit).
    """
    pos_error = joint_pos - target_pos
    dist_sq = torch.sum(torch.square(pos_error), dim=-1)
    vel_sq = torch.sum(torch.square(joint_vel), dim=-1)
    within_position_tolerance = torch.amax(torch.abs(pos_error), dim=-1) < position_tolerance
    settling_quality = torch.exp(-vel_sq / (settling_tolerance * settling_tolerance))
    reward = (
        rew_scale_distance * dist_sq
        + rew_scale_velocity * vel_sq
        + rew_scale_settling * within_position_tolerance * settling_quality
    )
    # Keep the (num_envs,) per-env reward contract even when num_envs == 1.
    return reward.view(-1)


class ByoArmTask(simulo.Task):
    """Reach a randomized target joint configuration with your converted URDF arm.

    Observation (12-dim): joint angles (3) + joint velocities (3) + target joint
    angles (3) + commanded joint angles (3), ordered
    ``[shoulder_pan, shoulder_lift, elbow]`` within each group. Action (3-dim): the
    joint angle to command for the same three joints, scaled to the target range.

    Defined at module level: ``simulo.Task`` is a torch-free contract stand-in at
    submit and the real ``simulo.core.Task`` during execution, so the same class authors
    lean and trains heavy.
    """

    observation_dim = 12
    action_dim = 3

    episode_length_s = 5.0
    actuator_stiffness = 40.0  # [N m/rad]
    # The 5.0 value came from an empirical sweep of 1.1, 4.0, and 5.0 damping
    # with exact target commands. That sweep does not measure policy accuracy.
    # Catalog robots use these task drive gains only on runtimes that apply a
    # task's configured joint stiffness and damping; older runtimes use asset damping.
    # [N m s/rad]. The PD settles near (stiffness / damping) * error rad/s, so 14 keeps a
    # 1 rad target change near the URDF's 3 rad/s rating; at 5 the 30 N m drives reached
    # 15 to 33 rad/s once the engine stopped capping speed.
    # An older runtime caps joint speed itself and keeps the swept 5.0.
    # Detected from the Task base: only the Engine Task has ``update_markers``.
    actuator_damping = 14.0 if hasattr(simulo.Task, "update_markers") else 5.0

    #: Per-episode target sampled uniformly in [-target_amplitude, +target_amplitude]
    #: for each of the three joints — comfortably inside all three URDF joint limits
    #: (the narrowest is shoulder_lift at +-1.9 rad).
    target_amplitude = 1.0  # [rad]

    # Names for the viewer's Input values and Motors panels. They name what the task already
    # reads and applies, in the same order. Each action is the joint angle to hold; one action
    # unit is ``target_amplitude`` (1.0) rad, so each channel's scale stays 1.0 and the engine
    # passes the action through.
    _JOINTS = ("shoulder_pan", "shoulder_lift", "elbow")
    policy_input_schema = simulo.PolicyInputSchema(
        actor=(
            simulo.PolicyInput(
                name="joint_position",
                shape=(3,),
                element_labels=(
                    "shoulder pan angle (rad)",
                    "shoulder lift angle (rad)",
                    "elbow angle (rad)",
                ),
            ),
            simulo.PolicyInput(
                name="joint_velocity",
                shape=(3,),
                element_labels=(
                    "shoulder pan speed (rad/s)",
                    "shoulder lift speed (rad/s)",
                    "elbow speed (rad/s)",
                ),
            ),
            simulo.PolicyInput(
                name="target_position",
                shape=(3,),
                element_labels=(
                    "shoulder pan target (rad)",
                    "shoulder lift target (rad)",
                    "elbow target (rad)",
                ),
            ),
            simulo.PolicyInput(
                name="held_target",
                shape=(3,),
                element_labels=(
                    "shoulder pan held angle (rad)",
                    "shoulder lift held angle (rad)",
                    "elbow held angle (rad)",
                ),
            ),
        ),
    )
    action_channels = tuple(
        simulo.ActionChannel(
            name=f"{joint.replace('_', ' ')} angle target", joint=joint, kind="position"
        )
        for joint in _JOINTS
    )

    rew_scale_distance = -1.0
    rew_scale_velocity = -0.01
    rew_scale_settling = 0.1
    position_tolerance = 0.1  # [rad], matches the unchanged success rule
    settling_tolerance = 0.1  # [rad/s], matches the unchanged success rule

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
        scene.add(
            simulo.Terrain.plane(name="ground"),
            at="/World/ground",
            per_environment=False,
        )
        scene.add(
            simulo.Light.dome(name="light", intensity=2000.0, color=(0.75, 0.75, 0.75)),
            at="/World/Light",
            per_environment=False,
        )
        # Your converted URDF arm (fixed base — bolted at the origin).
        self.robot = simulo.Robot(
            asset=byo_arm,
            initial_pose=simulo.Pose.identity(),
            actuator_gains={
                "all_joints": simulo.ActuatorGainsConfig(
                    stiffness=self.actuator_stiffness,
                    damping=self.actuator_damping,
                )
            },
        )
        scene.add(self.robot, at="/World/Arm")
        # The goal role and no color: the viewer draws a goal by its role. The outline line
        # below stays a plain guide line.
        self.goal_marker = simulo.Visual.sphere("goal", radius=0.02, color=None, role="goal")
        self.goal_arm = simulo.Visual.line(
            "goal_arm",
            points=[(0.0, 0.0, 0.0)] * 4,
            width=0.008,
            color=(0.2, 1.0, 0.35),
        )
        scene.add(self.goal_marker, at="/World/markers/goal")
        scene.add(self.goal_arm, at="/World/markers/goal_arm")
        if self._with_camera:
            scene.add(
                simulo.Camera(
                    width=640,
                    height=480,
                    data_types=["rgb"],
                    update_period=1.0 / 30.0,
                    offset=simulo.SensorOffset.look_at(pos=(2.0, 2.0, 1.5), target=(0.0, 0.0, 0.5)),
                ),
                at="/World/play_camera",
                per_environment=False,
            )

    def on_start(self, env: simulo.LearningEnv) -> None:
        pan = self.robot.find_joints("shoulder_pan")
        lift = self.robot.find_joints("shoulder_lift")
        elbow = self.robot.find_joints("elbow")
        self._joint_ids = pan + lift + elbow

        self.target = torch.zeros((self.num_envs, 3), device=self.device)
        self._position_targets = self.robot.state.joint_positions[:, self._joint_ids].clone()
        self._randomize_target(torch.arange(self.num_envs, device=self.device))

    def get_policy_inputs(self) -> dict[str, torch.Tensor]:
        return {
            "joint_position": self.robot.state.joint_positions[:, self._joint_ids],
            "joint_velocity": self.robot.state.joint_velocities[:, self._joint_ids],
            "target_position": self.target,
            "held_target": self._position_targets,
        }

    def get_observations(self) -> torch.Tensor:
        # The declared input order is the observation order.
        return torch.cat(tuple(self.get_policy_inputs().values()), dim=-1)

    def get_rewards(self) -> torch.Tensor:
        return _compute_rewards(
            self.rew_scale_distance,
            self.rew_scale_velocity,
            self.rew_scale_settling,
            self.position_tolerance,
            self.settling_tolerance,
            self.robot.state.joint_positions[:, self._joint_ids],
            self.robot.state.joint_velocities[:, self._joint_ids],
            self.target,
        )

    def get_dones(self) -> Tuple[dict[str, torch.Tensor], torch.Tensor]:
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        terminated = {}
        return terminated, truncated

    def apply_actions(self, actions: torch.Tensor) -> None:
        # Each action is the joint angle to hold, scaled so 1.0 means
        # +target_amplitude. The policy reaches a target by naming it, instead of
        # adding small steps that must stop at exactly the right place.
        self._position_targets = self.target_amplitude * torch.clamp(actions, -1.0, 1.0)
        self.robot.set_joint_position_target(self._position_targets, joint_ids=self._joint_ids)

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        num_resets = len(env_ids)
        if num_resets == 0:
            return
        self.robot.reset(env_ids)
        self._position_targets[env_ids] = self.robot.default_joint_positions[env_ids][
            :, self._joint_ids
        ]
        self._randomize_target(env_ids)

    def _randomize_target(self, env_ids: torch.Tensor) -> None:
        """Sample a new per-joint target angle, uniform in +-target_amplitude."""
        n = len(env_ids)
        self.target[env_ids] = (
            torch.rand((n, 3), device=self.device) * 2.0 - 1.0
        ) * self.target_amplitude
        self._update_goal_marker()

    def _update_goal_marker(self) -> None:
        """Draw the target configuration of the demo README's three-link URDF."""
        pan, lift, elbow = self.target.unbind(dim=-1)
        # Link origins and lengths from byo-urdf-arm/robot.urdf. The desired
        # outline is visual data only; no robot state is written to compute it.
        points = torch.zeros((self.num_envs, 4, 3), device=self.device)
        points[:, :, 2] = 0.06
        points[:, 1:, 2] += 0.12
        for index, length, angle in ((2, 0.12, lift), (3, 0.09, lift + elbow)):
            delta = torch.stack(
                [
                    length * torch.sin(angle) * torch.cos(pan),
                    length * torch.sin(angle) * torch.sin(pan),
                    length * torch.cos(angle),
                ],
                dim=-1,
            )
            points[:, index] = points[:, index - 1] + delta
        points += self.robot.state.pose[:, None, :3]
        self.goal_arm.set_points(points)
        self.goal_marker.set_pose(points[:, -1])
