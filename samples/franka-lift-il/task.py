"""Franka lift task declarations for imitation learning from joint targets."""

from __future__ import annotations

import simulo

ARM_JOINTS = tuple(f"panda_joint{index}" for index in range(1, 8))
FINGER_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")
STATE_JOINTS = (*ARM_JOINTS, FINGER_JOINTS[0])
HOME_ARM = (0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741)

franka = simulo.Asset.from_registry("simulo/robot/franka-panda:v4")
app = simulo.App("franka-lift-il")

with app.runtime.imports():
    import torch


class FrankaLiftILTask(simulo.Task):
    """Describe the recorded Panda lift scene without an RL reward."""

    end_effector = "panda_hand"
    action_joint_pattern = "panda_(joint[1-7]|finger_joint1)"
    action_dim = 8
    physics_dt = 1.0 / 120.0
    physics_steps_per_action = 12
    episode_length_s = 5.0
    table_height = 0.10
    block_size = 0.05
    success_height = 0.05
    ending_name = "block lifted"

    observations = simulo.Observations(
        simulo.Observation("front", sensor="FrontCamera"),
        simulo.Observation("wrist", sensor="WristCamera"),
        simulo.Observation(
            "state", origin="ground_truth", frame="none", shape=(8,), element_labels=STATE_JOINTS
        ),
        simulo.Observation("instruction", kind="text"),
        policy=("front", "wrist", "state", "instruction"),
    )
    action_channels = tuple(
        simulo.ActionChannel(name=joint, joint=joint, kind="position") for joint in STATE_JOINTS
    )

    def __init__(self, *, near_edge: bool = False) -> None:
        super().__init__()
        self.near_edge = near_edge
        self._last_applied_targets = None

    def build(self, scene: simulo.Scene) -> None:
        scene.add(
            simulo.Terrain.plane(name="ground"),
            at="/World/Ground",
            per_environment=False,
        )
        scene.add(
            simulo.Light.dome(name="light", intensity=2500.0, color=(0.75, 0.75, 0.75)),
            at="/World/Light",
            per_environment=False,
        )
        self.robot = simulo.Robot(asset=franka, initial_pose=simulo.Pose.identity())
        scene.add(self.robot, at="/World/Robot")
        scene.add(
            simulo.Cuboid(
                name="Table",
                size=(0.60, 1.20, self.table_height),
                pose=simulo.Pose(position=(0.55, 0.0, self.table_height / 2)),
                material=simulo.Material.surface(color=(0.35, 0.30, 0.26)),
                physics=simulo.Physics.rigid(kinematic=True, collision=simulo.Collision.enabled()),
            ),
            at="/World/Table",
        )
        self.block = simulo.Prop(
            simulo.Cuboid(
                name="Block",
                size=(self.block_size,) * 3,
                pose=simulo.Pose(position=(0.5, 0.0, self.resting_height())),
                material=simulo.Material.surface(color=(0.9, 0.35, 0.15)),
                physics=simulo.Physics.rigid(mass=0.05),
            )
        )
        scene.add(self.block, at="/World/Block")
        self.front_camera = simulo.Camera(
            purpose="policy",
            width=640,
            height=480,
            data_types=["rgb"],
            update_period=0.1,
            offset=simulo.SensorOffset.look_at(pos=(1.3, -1.2, 0.9), target=(0.5, 0.0, 0.15)),
            spawn=simulo.CameraSpawnConfig(
                focal_length=24.0,
                horizontal_aperture=20.955,
                clipping_range=(0.01, 10.0),
            ),
        )
        self.wrist_camera = simulo.Camera(
            purpose="policy",
            width=640,
            height=480,
            data_types=["rgb"],
            update_period=0.1,
            offset=simulo.SensorOffset.look_at(pos=(0.06, 0.0, 0.02), target=(0.0, 0.0, 0.15)),
            spawn=simulo.CameraSpawnConfig(
                focal_length=24.0,
                horizontal_aperture=20.955,
                clipping_range=(0.01, 10.0),
            ),
        )
        scene.add(self.front_camera, at="/World/FrontCamera")
        scene.add(self.wrist_camera, at=f"/World/Robot/{self.end_effector}/WristCamera")

    def on_start(self, _env: simulo.LearningEnv) -> None:
        def joint_id(name: str) -> int:
            found = self.robot.find_joints(f"^{name}$")
            if len(found) != 1:
                raise ValueError(f"Expected one joint named {name}, found {found}")
            return found[0]

        self._arm = [joint_id(name) for name in ARM_JOINTS]
        self._fingers = [joint_id(name) for name in FINGER_JOINTS]
        joint_names = self.robot.get_joint_names()
        matched_names = {
            joint_names[index] for index in self.robot.find_joints(self.action_joint_pattern)
        }
        assert matched_names == set(STATE_JOINTS), (
            f"Action joint pattern {self.action_joint_pattern!r} matched {sorted(matched_names)}, "
            f"expected {sorted(STATE_JOINTS)}"
        )
        self._state = [joint_id(name) for name in STATE_JOINTS]
        if len(self._state) != self.action_dim:
            raise ValueError(f"Expected {self.action_dim} action joints, found {self._state}")
        self._home = torch.tensor(HOME_ARM, device=self.device)
        self.reset_idx(torch.arange(self.num_envs, device=self.device))

    def resting_height(self) -> float:
        return self.table_height + self.block_size / 2

    def get_observations(self):
        return {
            "front": self.front_camera.read_rgb(),
            "wrist": self.wrist_camera.read_rgb(),
            "state": self.robot.state.joint_positions[:, self._state],
            "instruction": "lift the block",
        }

    def apply_actions(self, targets) -> None:
        if targets.shape != (self.num_envs, self.action_dim):
            raise ValueError("Expected eight joint targets per environment")
        if not torch.isfinite(targets).all():
            raise ValueError("Joint targets must be finite")
        self.robot.set_joint_position_target(targets[:, :7], joint_ids=self._arm)
        self.robot.set_joint_position_target(targets[:, 7:8].expand(-1, 2), joint_ids=self._fingers)
        self._last_applied_targets = targets.clone()

    def get_recording_applied_action(self, env_indices, raw_actions, step_index, sim_time_s):
        """Read the eight joint targets accepted by the Engine for this policy tick."""
        del raw_actions, step_index, sim_time_s
        if self._last_applied_targets is None:
            raise RuntimeError("no Franka joint target has been applied")
        entity = self.robot._engine_entity_or_none()
        if entity is None:
            raise RuntimeError("the Engine entity is unavailable for applied-target recording")
        # The Engine has no public target readback yet, so this reads the targets from its
        # own storage.
        state_ids = torch.as_tensor(self._state, device=self.device, dtype=torch.long)
        state_columns = entity._columns.coordinate_columns(state_ids)
        applied = entity._runtime.target_q[:, entity._q_start + state_columns].clone()
        finger_ids = torch.as_tensor(self._fingers, device=self.device, dtype=torch.long)
        finger_columns = entity._columns.coordinate_columns(finger_ids)
        physical_fingers = entity._runtime.target_q[:, entity._q_start + finger_columns]
        if not torch.equal(applied[:, 7], physical_fingers[:, 1]):
            raise RuntimeError("the recorded Franka finger target does not match the Engine target")
        selected = torch.as_tensor(env_indices, device=applied.device, dtype=torch.long)
        return {
            "command_type": "joint_position_target",
            "values": applied.index_select(0, selected).detach().to("cpu").tolist(),
            "joint_ids": list(self._state),
        }

    def get_dones(self):
        height = self.block.state.pose[:, 2] - self.robot.state.pose[:, 2]
        endings = {self.ending_name: height > self.resting_height() + self.success_height}
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        return endings, truncated

    def reset_idx(self, env_ids) -> None:
        if len(env_ids) == 0:
            return
        self.robot.reset(env_ids)
        positions = self.robot.default_joint_positions[env_ids].clone()
        positions[:, self._arm] = self._home + self.random_uniform(-0.05, 0.05, (7,), env_ids)
        positions[:, self._fingers] = 0.04
        self.robot.set_joint_state(
            positions, velocities=torch.zeros_like(positions), env_ids=env_ids
        )
        self.robot.set_joint_position_target(positions, env_ids=env_ids)
        pose = self.block.default_pose[env_ids].clone()
        pose[:, 0] += self.random_uniform(-0.10, 0.10, env_ids=env_ids)
        if self.near_edge:
            edge_distance = self.random_uniform(0.47, 0.53, env_ids=env_ids)
            edge_side = self.random_uniform(-1.0, 1.0, env_ids=env_ids)
            pose[:, 1] += torch.where(edge_side < 0.0, -edge_distance, edge_distance)
        else:
            pose[:, 1] += self.random_uniform(-0.20, 0.20, env_ids=env_ids)
        self.block.set_pose(pose, env_ids=env_ids)
        self.block.set_velocity(torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids)
