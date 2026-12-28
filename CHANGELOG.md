# Changelog

All notable changes to this repository are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Releases are
tagged by calendar version, `vYYYY.MM.N`, because this repository publishes samples rather
than an interface: there is no API here whose compatibility a semantic version could describe.

## [Unreleased]

### Added

- `eval.md` beside `eval.py` in every sample. The file states the goal, the target, the conditions
  the policy must handle, the known problems and what is out of scope. `simulo` 0.41.0 or newer
  sends it with the evaluation, and the written analysis reads it. The structure check requires it.
- `records/`: four synthetic robot record folders to check, upload and evaluate with `simulo record`.
  `records/edge-case/` holds one trial of a robot arm with four episodes, and `records/field-week/`
  holds two production incidents and a count of the tasks. They need `simulo` 0.41.0 or newer.
- Cartpole, Cartpole from a camera, Franka reach, Franka reach from a camera, Bring your own URDF,
  F1TENTH lidar racing and Block Lifter declare the origin and frame of each numeric observation
  and need `simulo` 0.41.0 or newer.
- Block Lifter from demonstrations (`samples/franka-lift-il/`): fine-tune SmolVLA with
  `simulo.ILTrainer` on 100 scripted demonstrations of a Franka arm lifting a block, then
  evaluate it on 100 starts the demonstrations never used. It needs `simulo` 0.41.0 or newer.
- The structure check accepts catalog references to `demonstrations` and `model` assets, and
  skips the training spacing comparison for a sample that trains with `simulo.ILTrainer`,
  which builds no environment.
- `simulo install samples` as a documented way to get this repository, alongside
  `git clone`, with options to choose a destination and a Git branch, tag, or commit.
- `preview.py`, `eval.py`, and `play.py` beside `train.py` in every sample. Preview checks the
  task before training, evaluation scores a saved checkpoint against a sample-specific success
  rule, and play records a trained policy.
- Document the preview, train, evaluate, and play lifecycle.
- Franka reach adds `anomaly.py`, a training job that shows the anomaly guard. One reward term
  divides by zero on the first step a policy puts the hand on the goal, the guard names the term
  and stops training, and `--fixed` runs the same budget with the fix.
- F1TENTH lidar racing. A race car learns to drive laps of tracks it has never seen, steering from
  a lidar scan alone, and evaluation drives 16 held-out tracks. It uses the F1TENTH car in
  `assets/robot/f1tenth/`.

### Changed

- Move the Cartpole, Cartpole from a camera, Franka reach, Franka reach from a camera, Bring your
  own URDF, and F1TENTH lidar racing samples to `simulo.Observations`. Each task declares its
  observations once, selects what the policy and the critic read, and returns them all from one
  `get_observations()`. `simulo.PolicyInputSchema` no longer exists in `simulo` 0.40.0, and the
  origin declarations above need a newer client, so these six samples need `simulo` 0.41.0 or
  newer. The observation names, sizes, order, and rewards are
  unchanged, and the earlier run results stay as historical evidence pending a complete new run.
- Sync the Cartpole, JetBot, Franka reach, Humanoid, Bring your own URDF, and Bring your own
  F1TENTH-compatible car samples with the current demo apps. Cartpole uses `cartpole:v7` with
  wider copy spacing. JetBot uses `jetbot:v9` with a heading-and-speed success rule and trains
  256 copies for 500 updates by default. Humanoid uses `humanoid:v3` and asks for a Tier 1 GPU.
  Every training job takes `--seed`, every play job records one continuous rollout of `--seconds`
  (20 by default), and tasks name their motors, and Cartpole, Franka reach, and Bring your own URDF
  name their policy inputs, for the viewer. Task markers carry roles: Franka reach and Bring your
  own URDF mark their goal with `role="goal"`, Franka reach marks its IK target with
  `role="command"`, and JetBot, Humanoid, and the F1TENTH drift car mark their commanded direction
  with `role="command"`, so the viewer draws each marker by its role. The markers are visual only.
  They need the `simulo` 0.38.0 client or newer. The earlier run results stay as historical
  evidence pending a complete new run.
- `tools/validate_samples.py` accepts a named `env_spacing` that a sample's modules define as a
  number, so training and evaluation can share one constant. It also accepts two optional
  modules in a sample directory: `anomaly.py`, a second training job, and `track.py`, a helper.
  Discovery packages `anomaly.py` too.
- Update samples to the current catalog assets and a version-pinned runtime.
  Keep earlier run results as historical evidence pending a complete new run.

- Every sample uses the current client's one-job-per-file layout. Each file declares one job, and
  you submit the training job with `simulo run samples/<slug>/train.py`; `--job` no longer exists.
  Every sample keeps its application and task in `task.py`, which the other files import. The
  Cartpole training job is now named `train`.
- Training jobs save their policy's `best` and `latest` checkpoints automatically, so the
  samples no longer declare checkpoint volumes. The READMEs use `simulo policy list`,
  `simulo policy get <policy-id>:best`, and `--policy <policy-id>:best` in place of
  `simulo models` and `--from <job-id>`.
- Every task returns named end conditions as the dictionary half of `get_dones()`; tasks
  without an early end condition return `{}`.
- Clamp actions before they reach each task.
- Make evaluation spacing match training, and check that every sample keeps it matched.
- The structure check requires `task.py`, `preview.py`, `train.py`, `eval.py`, and `play.py` in
  every sample and exactly one job in each catalog row, and discovery compares that job with
  the one the client packages from `train.py`.
- Removed the declared Simulo client compatibility range. The samples are written for the
  latest client, and a scheduled weekly check packages every declared job with the latest
  published client.
- Bring back Humanoid, with normalised observations. With the default training, the robot
  stays upright and ends at least 1 m forward in 99 of 100 evaluation episodes, and seeds 1, 2,
  and 3 also pass that rule. The rule does not check for stepping, so the motion can look like a
  shuffle or a drag rather than a walk.
- Bring back Franka reach. It trains longer by default so it reaches the goal reliably, and
  the arm now observes its own target.
- Bring back Bring your own URDF. Each action now names the angle a joint should hold, and the
  default training reaches every joint target in 98 of 100 evaluation episodes.
- Bring back Install a PyPI dependency. Its reward is now computed by Shapely for all robots
  at once, and a stronger reward for reaching the target zone lets the default training
  learn to arrive.
- Update the Cartpole, JetBot, and F1TENTH results from a staging run on 2026-10-06 with
  simulo 0.32.0.
- Name the source and license of every catalog robot in each sample's "Assets,
  licensing, attribution" section, and credit the upstream recipe that Humanoid follows.

### Removed

- Hello. Its job printed greetings, trained nothing, and saved no checkpoint.
- Cartpole Eval. `eval.py` and `play.py` beside every sample now evaluate and play a policy.
- The `rollout` job of Bring your own F1TENTH-compatible car. Its `play.py` now plays and
  records a trained policy.

### Fixed

- Every job requests its GPU with a `system=simulo.SystemType` tier instead of the removed
  `@app.job(gpu=...)` parameter, which the current client no longer accepts.
- Bring your own F1TENTH-compatible car spawns the car inside the track corridor. The spawn
  offset is now across the racing line and keeps 0.15 m plus half the car width from each
  corridor edge. Before, independent x and y noise could place the car outside the corridor in a
  corner, and that episode ended as "car left the track" on its first step.

## [2026.09.1] - 2026-09-06

### Added

- Repository scaffold and structural checks for the sample catalog.
- Hello: submit a job, follow its log, and read its result. Requests no GPU.
- Cartpole: train a balancing policy and read the reward trend and saved checkpoint.
- Cartpole Eval: train, score over several rounds, then play the policy back and record it.
- Humanoid: train a 21-joint biped to stay upright and read the reward climbing toward zero.
- JetBot: train a two-wheeled robot to drive in a commanded direction.
- Franka reach: train an arm onto a moving goal with a differential IK controller.
- Install a PyPI dependency: compute a reward with a third-party library installed into
  the job's runtime.
- Bring your own URDF: publish a robot you wrote to your organization's catalog, then
  train a reaching policy on it.
- A repository-level `assets/` tree holding the files a sample tells the reader to
  publish to their own catalog. A directory's path is the reference it publishes as:
  `assets/robot/byo-urdf-arm/` becomes `robot/byo-urdf-arm:v1`.
- Bring your own F1TENTH-compatible car: publish a USD race car to your organization's
  catalog, then train a drifting policy around a stadium-shaped track and record a lap.
- Samples declare compatibility with Simulo client versions `>=0.23.1,<0.25`.
