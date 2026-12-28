"""Race an F1TENTH car around tracks it has never seen, steering from its lidar scan.

``preview.py``, ``train.py``, ``eval.py`` and ``play.py`` are thin entry files over this module.
The car is ``robot/f1tenth:v1``, published to your own organization's catalog (the global catalog
has no F1TENTH car); see ``README.md``.

* Every copy holds a library of 16 procedural training tracks side by side (``track.py``):
  rounded rectangles with their own corner radii, straight lengths, lane width and chicanes,
  about half of them clockwise. Every reset puts the car on a track drawn at random from the
  library. ``eval.py`` builds a library of 16 held-out tracks that training never builds.
* Observation (112 values, named in ``observations``): 108 lidar ranges over a 270 degree
  field of view from the engine's ray sensor, divided by the 10 m range; the car's forward speed;
  its yaw rate; and its last action. The policy gets no position, no track coordinate and no map.
* Action (2): throttle and steering. Throttle sets the wheel speed from 0 to 2 m/s.
* Reward: progress along the centerline in m/s, minus 2 times the squared lateral offset as a
  fraction of the half-width, minus the squared steering change, and 25 for leaving the lane.
  The reward reads the track geometry; the policy does not.

An episode ends when the car's base comes within 0.25 m of a lane edge, or the chassis lifts
above 0.35 m. It succeeds when the car completes a lap and stays on the track for 20 s.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import simulo

from track import (
    CELL,
    EDGE_POINTS,
    Track,
    held_out_tracks,
    library_offsets,
    training_tracks,
    walls_mjcf,
)

f1tenth = simulo.Asset.from_registry("robot/f1tenth:v1")
app = simulo.App("f1tenth-lidar")

# The module-level heavy imports, deferred under the runtime guard so discovery records them as
# remote imports instead of resolving them.
with app.runtime.imports():
    import torch  # noqa: F401  (resolved only in execution mode)
    from simulo.engine.assets.f1tenth import rest_pose, rest_root_pose

LIDAR_BEAMS = 108
LIDAR_FOV_DEG = 270.0
LIDAR_RANGE = 10.0  # [m]
WALL_HEIGHT = 0.3  # [m]
WALL_COLOR = (0.85, 0.32, 0.22, 1.0)
ENV_SPACING = 4 * CELL + 2.0  # [m] between copies; each copy's library is 4 tracks wide
TRACK_SETS = {"training": training_tracks, "held_out": held_out_tracks}


class TrackPool:
    """A library's tracks as tensors in the copy's frame, for the reward, resets and markers."""

    def __init__(self, tracks: list[Track], device: str) -> None:
        offsets = torch.tensor(library_offsets(len(tracks)), device=device)
        self.centerline = (
            torch.tensor([track.centerline for track in tracks], device=device) + offsets[:, None]
        )
        self.segment = torch.roll(self.centerline, -1, dims=1) - self.centerline
        self.segment_length = self.segment.norm(dim=-1)
        self.start = torch.cumsum(self.segment_length, dim=1) - self.segment_length
        self.length = self.segment_length.sum(dim=1)
        self.half_width = torch.tensor([track.half_width for track in tracks], device=device)
        self.edges = (
            torch.tensor([track.edge_lines() for track in tracks], device=device)
            + offsets[:, None, None]
        )

    def __len__(self) -> int:
        return len(self.length)

    def project(self, xy: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Each point's distance along its track's centerline and its distance from it."""
        start, segment = self.centerline[ids], self.segment[ids]
        relative = xy[:, None] - start
        along = (
            (relative * segment).sum(-1) / self.segment_length[ids].square().clamp_min(1e-12)
        ).clamp(0, 1)
        gap, nearest = (relative - along[..., None] * segment).norm(dim=-1).min(dim=-1)
        rows = torch.arange(len(ids), device=xy.device)
        progress = (
            self.start[ids, nearest] + along[rows, nearest] * self.segment_length[ids, nearest]
        )
        return progress, gap

    def point_ahead(self, ids: torch.Tensor, progress: torch.Tensor, ahead: float) -> torch.Tensor:
        """The centerline point ``ahead`` meters further along; the points are evenly spaced."""
        points = self.centerline.shape[1]
        index = torch.round((progress + ahead) / self.length[ids] * points).long() % points
        return self.centerline[ids, index]


class F1TenthLidarTask(simulo.Task):
    """Drive laps of a track the policy only knows through its lidar scan."""

    observation_dim = LIDAR_BEAMS + 4
    action_dim = 2
    action_channels = (
        simulo.ActionChannel(name="throttle", joint=None, kind="command"),
        simulo.ActionChannel(name="steering", joint=None, kind="command"),
    )
    episode_length_s = 20.0
    physics_dt = 1 / 120
    physics_steps_per_action = 4  # actions and scans at 30 Hz

    max_speed = 2.0  # [m/s] wheel surface speed at full throttle
    wheel_radius = 0.055  # [m] the car's wheel collision radius
    max_steer = 0.488  # [rad]
    sensor_offset = (0.10, 0.0, 0.101)  # [m] scan origin from base_link
    clearance = 0.25  # [m] the base must stay this far inside each lane edge
    max_height = 0.35  # [m] a chassis above this has flipped or launched
    spawn_lateral = 0.15  # [m] start offset either side of the centerline
    spawn_yaw = 0.15  # [rad] start heading error either way

    # robot/f1tenth:v1 gives its wheels no effort limit, so the task sets one. At 1000 N*m it
    # never binds: under saturated random actions no wheel pushed harder than 13 N*m.
    wheel_joints = ("wheel_front_left", "wheel_front_right", "wheel_back_left", "wheel_back_right")
    wheel_effort_limit = 1000.0  # [N*m]

    rew_scale_lateral = -2.0
    rew_scale_steering_change = -1.0
    rew_scale_left_track = -25.0

    command_lookahead = 0.8  # [m] the command arrow points at the centerline this far ahead
    command_height = 0.16  # [m] above the car's base

    observations = simulo.Observations(
        simulo.Observation("lidar_ranges", origin="measured", frame="none", shape=(LIDAR_BEAMS,)),
        simulo.Observation(
            "speed",
            origin="ground_truth",
            frame="/f1tenth/base_link",
            quantity="linear_velocity",
            shape=(1,),
            element_labels=("forward speed (m/s)",),
        ),
        simulo.Observation(
            "yaw_rate",
            origin="ground_truth",
            frame="/f1tenth/base_link",
            quantity="angular_velocity",
            shape=(1,),
            element_labels=("yaw rate (rad/s)",),
        ),
        simulo.Observation(
            "last_action",
            origin="ground_truth",
            frame="none",
            shape=(2,),
            element_labels=("throttle", "steering"),
        ),
        policy=("lidar_ranges", "speed", "yaw_rate", "last_action"),
    )

    # Framework-injected at runtime by ``simulo.core.Task`` / ``LearningEnv``.
    device: str
    num_envs: int
    max_episode_length: int
    episode_length_buf: torch.Tensor
    reset_terminated: torch.Tensor

    def __init__(self, tracks: str = "training") -> None:
        super().__init__()
        if tracks not in TRACK_SETS:
            raise ValueError(f"tracks must be one of {sorted(TRACK_SETS)}, got {tracks!r}")
        self.track_set = tracks
        self._tracks = TRACK_SETS[tracks]()

    def build(self, scene: simulo.Scene) -> None:
        scene.add(simulo.Terrain.plane(name="ground"), at="/World", per_environment=False)
        scene.add(
            simulo.Light.dome(name="light", intensity=2000.0),
            at="/World",
            per_environment=False,
        )
        self.robot = simulo.Robot(
            asset=f1tenth,
            initial_pose=rest_pose(),
            joint_config=[
                simulo.JointConfig(name=name, effort_limit=self.wheel_effort_limit)
                for name in self.wheel_joints
            ],
        )
        scene.add(self.robot, at="/World/Robot")
        self._add_walls(scene, self._tracks)
        self.scanner = simulo.RayCaster(
            pattern=simulo.RayPattern(
                type="lidar",
                horizontal_fov_deg=LIDAR_FOV_DEG,
                vertical_fov_deg=0,
                horizontal_samples=LIDAR_BEAMS,
                vertical_samples=1,
            ),
            offset=simulo.SensorOffset(pos=self.sensor_offset),
            mesh_paths=["/World/walls"],
            ray_alignment="base",
            update_period=self.physics_dt * self.physics_steps_per_action,
        )
        self.robot.add_sensor(self.scanner, attach_to="base_link")
        self._add_markers(scene)

    @staticmethod
    def _add_walls(scene: simulo.Scene, tracks: list[Track]) -> None:
        """Every library wall as one fixed body; the lidar sees it.

        The walls have no collision: an episode ends before the car's base gets within 0.25 m of
        a lane edge, and leaving them out of contact keeps the physics as light as one car.
        """
        path = Path(tempfile.mkdtemp(prefix="f1tenth-lidar-")) / "walls.xml"
        path.write_text(walls_mjcf(tracks, WALL_HEIGHT, WALL_COLOR))
        scene.add(simulo.Robot(asset=simulo.Asset.mjcf(str(path))), at="/World/walls")

    def _add_markers(self, scene: simulo.Scene) -> None:
        """Viewer-only markers; ``update_markers`` draws them for a viewer or recording."""
        self.command_arrow = simulo.Visual.arrow(
            "command", length=0.3, radius=0.012, color=None, role="command"
        )
        scene.add(self.command_arrow, at="/World/markers/command")
        self.edge_lines = []
        for side in ("left", "right"):
            line = simulo.Visual.line(
                f"track_{side}",
                points=torch.zeros(EDGE_POINTS + 1, 3),
                width=0.035,
                color=(0.62, 0.72, 0.85),
            )
            scene.add(line, at=f"/World/markers/track_{side}")
            self.edge_lines.append(line)
        # Out and back along every beam, so one thin, faint polyline draws the whole scan.
        self.lidar_rays = simulo.Visual.line(
            "lidar_rays",
            points=torch.zeros(3 * LIDAR_BEAMS, 3),
            width=0.004,
            color=(0.2, 0.9, 1.0, 0.3),
        )
        scene.add(self.lidar_rays, at="/World/markers/lidar_rays")

    def on_start(self, env: simulo.LearningEnv) -> None:
        self.origins = env.scene.env_origins[:, :2].clone()
        self.pool = TrackPool(self._tracks, self.device)
        self.steer_ids = self.robot.find_joints("rotator_left") + self.robot.find_joints(
            "rotator_right"
        )
        self.wheel_ids = sum(
            (
                self.robot.find_joints(f"wheel_{name}")
                for name in ("front_left", "front_right", "back_left", "back_right")
            ),
            [],
        )
        self.track_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.last_action = torch.zeros(self.num_envs, 2, device=self.device)
        self.steering_change = torch.zeros(self.num_envs, device=self.device)
        self.distance = torch.zeros(self.num_envs, device=self.device)
        self.progress = torch.zeros(self.num_envs, device=self.device)
        self.lateral = torch.zeros(self.num_envs, device=self.device)
        self.delta = torch.zeros(self.num_envs, device=self.device)

    def _xy(self) -> torch.Tensor:
        return self.robot.state.pose[:, :2] - self.origins

    def get_observations(self) -> dict[str, torch.Tensor]:
        ranges = self.scanner.read_distances().nan_to_num(nan=LIDAR_RANGE, posinf=LIDAR_RANGE)
        state = self.robot.state
        return {
            "lidar_ranges": ranges.clamp(0, LIDAR_RANGE) / LIDAR_RANGE,
            "speed": state.linear_velocity_in_base_frame[:, :1],
            "yaw_rate": state.angular_velocity_in_base_frame[:, 2:],
            "last_action": self.last_action.clone(),
        }

    def apply_actions(self, actions: torch.Tensor) -> None:
        applied = actions.clamp(-1, 1)
        self.steering_change = applied[:, 1] - self.last_action[:, 1]
        self.last_action = applied
        speed = (applied[:, :1] + 1) * (self.max_speed / 2)
        steer = applied[:, 1:] * self.max_steer
        self.robot.set_joint_position_target(
            steer.expand(-1, 2).contiguous(), joint_ids=self.steer_ids
        )
        self.robot.set_joint_velocity_target(
            (speed / self.wheel_radius).expand(-1, 4).contiguous(),
            joint_ids=self.wheel_ids,
        )

    def on_post_physics_step(self) -> None:
        current, self.lateral = self.pool.project(self._xy(), self.track_ids)
        length = self.pool.length[self.track_ids]
        self.delta = torch.remainder(current - self.progress + length / 2, length) - length / 2
        self.distance = self.distance + self.delta
        self.progress = current

    def get_rewards(self) -> torch.Tensor:
        offset = self.lateral / self.pool.half_width[self.track_ids]
        return (
            self.delta / self.env.dt
            + self.rew_scale_lateral * offset.square()
            + self.rew_scale_steering_change * self.steering_change.square()
            + self.rew_scale_left_track * self.reset_terminated.float()
        )

    def get_dones(self) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        terminated = {
            "car left the track": self.lateral
            > self.pool.half_width[self.track_ids] - self.clearance,
            "car lifted off the ground": self.robot.state.pose[:, 2] > self.max_height,
        }
        return terminated, self.episode_length_buf >= self.max_episode_length - 1

    def completed_laps(self) -> torch.Tensor:
        """Whole laps driven in the track's direction this episode."""
        return torch.div(self.distance, self.pool.length[self.track_ids], rounding_mode="floor")

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        if not len(env_ids):
            return
        self.robot.reset(env_ids)
        ids = torch.randint(len(self.pool), (len(env_ids),), device=self.device)
        self.track_ids[env_ids] = ids
        x, y, yaw = self._spawn(ids)
        pose = rest_root_pose(x + self.origins[env_ids, 0], y + self.origins[env_ids, 1], yaw)
        self.robot.set_root_pose(pose, env_ids=env_ids)
        self.robot.set_root_velocity(
            torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids
        )
        self.progress[env_ids], self.lateral[env_ids] = self.pool.project(
            torch.stack((x, y), -1), ids
        )
        self.last_action[env_ids] = 0
        self.steering_change[env_ids] = 0
        self.distance[env_ids] = 0
        self.delta[env_ids] = 0

    def _spawn(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A random centerline point of each track, offset sideways, facing along the track."""
        count = len(ids)
        index = torch.randint(self.pool.centerline.shape[1], (count,), device=self.device)
        point, segment = self.pool.centerline[ids, index], self.pool.segment[ids, index]
        heading = torch.atan2(segment[:, 1], segment[:, 0])
        offset = (torch.rand(count, device=self.device) * 2 - 1) * self.spawn_lateral
        x = point[:, 0] - heading.sin() * offset
        y = point[:, 1] + heading.cos() * offset
        yaw = heading + (torch.rand(count, device=self.device) * 2 - 1) * self.spawn_yaw
        return x, y, yaw

    def update_markers(self) -> None:
        """Draw the command, the lane edges and the scan; training never calls it unviewed."""
        pose = self.robot.state.pose
        target = (
            self.pool.point_ahead(self.track_ids, self.progress, self.command_lookahead)
            + self.origins
        )
        direction = target - pose[:, :2]
        half_yaw = torch.atan2(direction[:, 1], direction[:, 0]) / 2
        zeros = torch.zeros_like(half_yaw)
        position = torch.cat((pose[:, :2], pose[:, 2:3] + self.command_height), -1)
        self.command_arrow.set_pose(
            position, torch.stack((half_yaw.cos(), zeros, zeros, half_yaw.sin()), -1)
        )
        edges = self.pool.edges[self.track_ids] + self.origins[:, None, None]
        for side, line in enumerate(self.edge_lines):
            line.set_points(
                torch.cat((edges[:, side], torch.full_like(edges[:, side, :, :1], 0.02)), -1)
            )
        self._draw_rays()

    def _draw_rays(self) -> None:
        hits = self.scanner.read_hits()
        pose = self.robot.state.pose
        mount = torch.tensor(self.sensor_offset, device=self.device).expand(self.num_envs, -1)
        origin = (pose[:, :3] + _quat_rotate(pose[:, 3:7], mount))[:, None].expand_as(hits)
        ends = torch.where(torch.isfinite(hits).all(-1, keepdim=True), hits, origin)
        self.lidar_rays.set_points(torch.stack((origin, ends, origin), 2).flatten(1, 2))


def _quat_rotate(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate per-environment vectors by wxyz quaternions."""
    w, xyz = quat[:, :1], quat[:, 1:]
    t = 2 * torch.cross(xyz, vec, dim=-1)
    return vec + w * t + torch.cross(xyz, t, dim=-1)


def make_env(
    *, num_envs: int, seed: int, tracks: str = "training", device: str = "cuda"
) -> simulo.LearningEnv:
    """The learning environment every job builds."""
    return simulo.LearningEnv(
        task=F1TenthLidarTask(tracks=tracks),
        num_envs=num_envs,
        seed=seed,
        device=device,
        env_spacing=ENV_SPACING,
        headless=True,
    )
