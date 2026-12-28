# F1TENTH lidar racing

## What this shows

Learn to steer from a range sensor by training an F1TENTH-compatible race car to drive laps of
closed tracks from a lidar scan and its own motion. The focused lesson is generalization: every
reset puts the car on a different track, and evaluation drives tracks that training never builds.

## Prerequisites

- Python 3.11 or newer with the Simulo client 0.41.0 or newer installed.
- A Simulo account and `simulo login`.
- Permission to publish assets to your organization.
- Run every command below from the repository root.

## Assets

- `assets/robot/f1tenth/f1tenth.usd` is the source package included in this repository. It is the
  same car that the Bring your own F1TENTH-compatible car sample uses.
- `robot/f1tenth:v1` is the organization-scoped catalog reference used by the task after
  publication. The global catalog has no F1TENTH car.

The task needs the steering joints `rotator_left` and `rotator_right`, the wheels
`wheel_front_left`, `wheel_front_right`, `wheel_back_left`, and `wheel_back_right`, and the 0.055 m
wheel collision radius of that asset.

## Files and APIs

- `task.py` defines `F1TenthLidarTask`: the lidar (`simulo.RayCaster`), the observation, the
  throttle and steering mapping, the reward, the markers, and the training environment helper.
- `track.py` draws the procedural tracks and builds their walls. A seed alone fixes a track.
- `preview.py` checks the published robot, joints, action mapping, resets, and training loop.
- `train.py` declares the `train` PPO job.
- `eval.py` drives 16 held-out tracks and counts a lap without leaving the track.
- `eval.md` states what the evaluation must show. Its written analysis reads the file.
- `play.py` plays a saved checkpoint on a held-out track and records the lidar scan.
- `.simuloignore` excludes local files from submitted packages.

The policy observes 112 values, named in the task's `observations`: 108 lidar ranges over a
270 degree field of view (each divided by the 10 m range, and 1 for a beam that hits nothing), the
car's forward speed, its yaw rate, and its last action. It gets no position, no map, and no track
coordinate. The action is throttle and steering. Throttle sets the wheel speed from 0 to 2 m/s, and
steering sets both front wheels up to 0.488 rad. Actions and scans update at 30 Hz, and physics
runs at 120 Hz.

The reward reads the track geometry, which the policy never sees. It is the progress along the
centerline in m/s, minus 2 times the squared lateral offset as a fraction of the half-width, minus
the squared steering change. Leaving the lane costs 25.

## Run it

Publish and inspect the asset before using any job:

```bash
simulo asset publish assets/robot/f1tenth \
  --kind robot --name f1tenth --entry f1tenth.usd --base floating
simulo asset inspect robot/f1tenth:v1
```

If your organization already has the asset with the same content, publishing again does nothing.
A changed file publishes as `:v2`, and this sample remains pinned to `:v1` unless you update
`task.py`.

### Preview

```bash
simulo run samples/f1tenth-lidar/preview.py
simulo recordings <job-id>
```

### Train

```bash
simulo run samples/f1tenth-lidar/train.py --num-envs 256 --max-iterations 400 --seed 42
simulo policy list
```

The defaults are 256 copies and 400 iterations of 32 steps each. More than 256 copies does not
help, because the lidar cost grows with copies times the number of wall boxes. Training takes
`--seed` (default 42). The same seed repeats a run on the same hardware, and a different seed gives
an independent run. Use the policy ID printed by training in the remaining commands.

### Evaluate

```bash
simulo run samples/f1tenth-lidar/eval.py --policy <policy-id>:best --episodes 100 --num-envs 32
```

Each numbered episode draws one held-out track and a start on it. The report has two checks:
"completed at least one lap" gives the lap completion, and "stayed on the track for 20 s" gives
the laps without leaving the track. An episode succeeds when both pass.

### Play

```bash
simulo run samples/f1tenth-lidar/play.py --policy <policy-id>:best --seconds 20 --seed 42
simulo recordings <job-id>
```

Play records one car on a held-out track; the seed picks the track. The recording includes the
lidar scan.

#### Try this

- Change the track family in `track.py`, for example the corner radii, then evaluate the same
  policy to see how it copes with tracks it has not seen.
- Compare the saved checkpoints with
  `simulo run samples/f1tenth-lidar/eval.py --policy <policy-id>:best --compare <policy-id>:latest`.

## What to expect

One staging run on 2026-11-22 with `simulo 0.38.0` on a T4 trained this sample (job
`job_successful-drywall-3ge1tm`). It ran `train.py --num-envs 256 --max-iterations 80`, a shorter
budget than the default 400 iterations, with seed 42. It trained 80 of 80 iterations in 382
seconds and completed. The best mean episode reward was about 938, at iteration 50, and
`policy_successful-drywall-3ge1tm` saved `best` at iteration 50 and `latest` at iteration 80.
That run did not run preview, evaluation, or play. It published the car from a copy of
`f1tenth.usd` that also carried editor camera settings and an editor camera, which the file in
this repository omits, so the file here has a different content digest.

On a local RTX 3090, which is not a platform run, the default budget of 256 copies and 400
iterations took about 18 minutes of training. Seed 42 raised the mean episode reward from -38 at
step 100 to 1,110 at step 12,800 of each copy, and the mean episode length from 45 to 599 of 600
steps. Evaluation on the 16 held-out tracks completed a lap and stayed on the track for all 20 s in
100 of 100 episodes. Run the sample yourself before you rely on a figure here.

### Why it generalizes

`track.py` draws each track from one family. Each track is a rounded rectangle whose four corners
have their own centerline radius, from 1.1 m to 2.2 m. The straights vary from 0.3 m to about 4.5
m, and the lane is 1.2 m to 1.6 m wide. A straight of 2.5 m or longer has a 50 percent chance of a
chicane, an S-bend out by up to 0.6 m and back. About half the tracks run clockwise.

Each environment copy holds a library of 16 training tracks (seeds 0 to 15), side by side on a
grid. Each reset puts the car on a random track from the library, at a random point up to 0.15 m
to either side of the centerline, with a heading error of up to 0.15 rad. Evaluation builds a
separate library of 16 held-out tracks (seeds 1,000,000 to 1,000,015), which training never builds.

### The walls do not collide

The walls are visual only. They have no collision, so nothing physically stops the car at a wall.
The lidar senses the walls, and the episode ends before contact can happen: when the car's base
comes within 0.25 m of a lane edge, the episode ends as "car left the track". Leaving the track is
the crash, and it costs 25 reward points. Colliding walls that move at every reset would cost too
much time and memory with many copies.

### Markers

The markers are visual only. They are drawn only when a viewer or a recording reads them, and they
change no observation and no reward. An arrow above the car points at the centerline 0.8 m ahead
and has `role="command"`, so the viewer draws it as command chevrons. Two lines mark the lane edges
of the car's current track. A thin cyan line marks every lidar beam from the sensor to its hit.
Turn **Lines** off in **Layers** to hide the beams and the edge lines.

## Inspecting results

```bash
simulo asset inspect robot/f1tenth:v1
simulo jobs
simulo logs <job-id> --follow
simulo result <job-id>
simulo policy list
simulo recordings <job-id>
```

Use the asset inspection output to verify the version used by the job. Use the play recording to
see the lidar scan and the path the car takes around a held-out track.

## Troubleshooting

If the asset cannot be resolved, confirm that it was published in the organization you are
currently using and that `task.py` names the published version. If preview reports a scene, joint,
or action problem, follow the public
[scene troubleshooting guide](https://docs.simulo.ai/guides/troubleshoot-a-scene-with-preview/)
before training. Building 1,024 copies takes about 5 minutes, so a larger run can sit for a while
before any training output appears.

## Extending it

Change the track family in `track.py`, the lidar beam count or range in `task.py`, or the reward
weights, then rerun preview before training. Keep the held-out seeds out of the training library, so
that evaluation stays a test of tracks the policy has never seen.

## Assets, licensing, attribution

The race-car asset in `assets/robot/f1tenth/` is ported from
[WheeledLab](https://github.com/UWRobotLearning/WheeledLab), an open-source robotics research
project from the University of Washington, under its BSD 3-Clause license:

> Copyright (c) 2025-2027, The Wheeled Lab Project Developers.
> All rights reserved.
>
> Redistribution and use in source and binary forms, with or without modification, are permitted
> provided that the following conditions are met:
>
> 1. Redistributions of source code must retain the above copyright notice, this list of
>    conditions and the following disclaimer.
> 2. Redistributions in binary form must reproduce the above copyright notice, this list of
>    conditions and the following disclaimer in the documentation and/or other materials
>    provided with the distribution.
> 3. Neither the name of the copyright holder nor the names of its contributors may be used to
>    endorse or promote products derived from this software without specific prior written
>    permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
> IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
> FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
> CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
> DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
> DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
> IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
> OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"F1TENTH-compatible" describes physical compatibility with the open F1TENTH platform. It does
not assert rights to the F1TENTH trademark.

The car's port is also available under the repository's [MIT License](../../LICENSE). The sample
code is available under the same license.

Sample code: Copyright (c) 2026 Simulo LLC.
