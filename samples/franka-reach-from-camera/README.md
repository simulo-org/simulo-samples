# Franka reach from camera

## What this shows

Train a Franka Panda arm to put its fingertips over a cube it can only see. Each episode a
red cube appears at a random spot on a table. The policy gets one fixed camera image of the
scene plus the arm's own joint positions and velocities. It never receives the cube's
coordinates.

The focused lessons are:

- declaring observations with `simulo.Observations`: an image from a
  `simulo.Camera(purpose="policy")` and a numeric joint vector, all returned from one
  `get_observations()`;
- giving the critic, which only exists during training, extra observations the policy never
  sees. Here the critic also gets the cube's true position, which makes learning faster,
  and the trained policy still runs from the camera and joints alone.

## Prerequisites

- Python 3.11 or newer with the Simulo client 0.40.0 or newer installed from the public package index.
- A Simulo account and `simulo login`.
- Run commands from the repository root.

## Assets

The task uses the version-pinned catalog robot `simulo/robot/franka-panda:v3`,
the Franka Panda model converted to USD. Submission with
`--frozen` requires an explicit version and records the resolved content digest
on the job. Check that version 3 is available to your account before training.

## Files and APIs

- `task.py` defines `FrankaReachFromCameraTask`: the table, the cube, the policy camera,
  the policy and critic observations, and the fingertip motion through
  `simulo.DifferentialIKController`.
- `preview.py` checks the scene, the camera input, and the action mapping before training.
- `train.py` declares the `train_franka_reach_from_camera` PPO job with a typed `seed`.
- `eval.py` evaluates deterministic actions on numbered episode starts and defines the success rule.
- `eval.md` states what the evaluation must show. Its written analysis reads the file.
- `play.py` plays a saved policy and records each episode in a separate MCAP file.
- `.simuloignore` excludes local files from submitted packages.

The policy inputs are:

| Input | Shape | Contents |
| --- | --- | --- |
| `camera` | 100 x 100 x 3, uint8 | RGB image from the fixed camera in front of the table |
| `joints` | 14, float | 7 arm joint positions relative to the home pose, then 7 joint velocities |

The critic gets `joints` and `privileged`: the fingertip point, the target point, and the
vector between them.

The arm starts angled across the table, with the hand pointing down. Its seven
home joint angles are `(-1.9670, -1.0720, 0.9882, -1.0661, 1.3236, 0.8577, -0.9218)`
radians. The pose sets the starting hand position relative to the camera and command
workspace. Use preview to check table and floor clearance with this model. Reset adds up to 0.05 radians of noise
per arm joint. Each action requests at most 0.03 metres along each fingertip axis;
a zero action holds the current fingertip point while correcting the small
orientation difference from reset noise.

The scene defines the table, camera, workspace, robot base and shared drive settings.
Table, floor and self collisions remain enabled.

## Run it

### Preview

```bash
simulo run samples/franka-reach-from-camera/preview.py --frozen
simulo recordings <job-id> --all
```

### Train

```bash
simulo run samples/franka-reach-from-camera/train.py --frozen --num-envs 128 --max-iterations 600 --seed 42
simulo policy list
```

Use `--seed 43` for an independent second run.

The default configuration uses 128 environments, 600 PPO updates, 24 rollout
steps per environment, five learning epochs and eight minibatches. The job has
a 45-minute timeout. That timeout is a limit, not a measured training duration.

### Resume

```bash
simulo run samples/franka-reach-from-camera/train.py --frozen --from <policy-id>:latest --num-envs 128 --max-iterations 650 --seed 42
```

`--max-iterations` is the total update count, including the checkpoint's completed
updates. For a checkpoint at update 600, this command adds 50 updates. Use the
same environment count, task, camera and PPO settings as the original run.
The continued run creates a new policy; keep the original policy ID for the
baseline evaluation below.

### Evaluate

```bash
simulo run samples/franka-reach-from-camera/eval.py --frozen --policy <policy-id>:latest --episodes 100 --num-envs 100
simulo result <eval-job-id>
```

This evaluates numbered starts 0 through 99 with deterministic actions. Episode
numbers determine starts independently of training's seed. `:latest` selects the
final saved checkpoint; `:best` selects the checkpoint with the highest recorded
training reward. Use `:latest` when comparing complete training budgets.

An episode succeeds when the point midway between the fingertips finishes within 5 cm of
the target point, 6 cm above the cube's centre, so the open fingers end just over the
cube's top face.

### Live play

```bash
simulo run samples/franka-reach-from-camera/play.py --frozen --policy <policy-id>:latest --episodes 20 --seed 42 --record false --viewstream --detach
```

Submission prints the play job ID and returns without waiting for logs.
Open the viewer while that job is running:

```bash
simulo view <play-job-id>
```

Playback is paced to simulation time; 20 episodes provide about one minute of
live play after setup. Live play keeps the policy camera's training render
settings. The human view is separate from the 100 x 100 camera input; changing
the human view does not move that policy camera.

### Record each episode

```bash
simulo run samples/franka-reach-from-camera/play.py --frozen --policy <policy-id>:latest --episodes 3 --seed 42
simulo recordings <play-job-id> --all
```

Recording is enabled by default. Each episode produces a separate MCAP containing
environment 0, policy actions, numeric inputs and the policy camera video. Policy
camera metadata identifies the `camera` input and `policy_camera` camera. Frames
are sampled every policy step, including the terminal frame before reset.

### Export and replay

```bash
simulo export <policy-id>:latest --format onnx -o exported
cd <downloaded-bundle-directory>
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python verify.py
```

Use the bundle directory printed by `simulo export` for the `cd` command. The
version-2 bundle takes `camera` as uint8 NHWC and `joints` as float32. It needs
no critic inputs. `verify.py` replays the included test vectors through the
exported model and compares its actions with the saved expected actions. It
prints a local validation result and exits 0 when they agree. This checks model
conversion on that machine; it does not measure task success.

## What to expect

The runs below used an earlier sample configuration. These historical results do not
validate the current asset and runtime settings. Run preview and train a new policy
before evaluation or playback; an earlier checkpoint may use a different model.


_Measured in one seeded staging run with the candidate `simulo` 0.33.0 client.
These results are not a guarantee._

Training (job `job_modern-chamfer-d2pda5`) completed 600 PPO updates with
128 environments and seed 42 on Tier 1 (T4) in 28.02 minutes. This wall time includes
startup and artifact sealing and excludes queue wait. Observed peak job RAM
was 8.05 GiB against the 12 GiB cap, with no observed swap use. The final
unsampled interval may have had a higher memory peak. GPU memory was not measured.

Evaluating the latest checkpoint at update 600 (job `job_patient-cupola-t007bg`)
reported 88 of 100 episodes succeeded on numbered starts 0 through 99:
the fingertips finished within 5 cm of the target point above the cube.
One seeded run does not establish the average score or results for other seeds.
Full training on other GPU tiers was not measured.

For a cost estimate, use the measured 28.02 minutes of T4 execution at your
applicable rate, plus provisioning, queue-related fleet time and fixed services.
The 45-minute job timeout is a runtime limit, not a spend cap.

## Inspecting results

```bash
simulo jobs
simulo logs <job-id> --follow
simulo result <job-id>
simulo policy list
simulo recordings <job-id> --all
```

Use the training job's policy ID with either `:best` or `:latest`.

## Troubleshooting

If the preview reports a scene, joint, or action problem, follow the public
[scene troubleshooting guide](https://docs.simulo.ai/guides/troubleshoot-a-scene-with-preview/)
before training.

Each environment renders its own camera image, which uses host memory. If a job runs out
of memory, lower `--num-envs`.

## Extending it

Change the cube's sampling region, the camera pose, or the resolution in
`FrankaReachFromCameraTask`. If you change the resolution, change the `camera` input's
shape to match. A policy trained with one camera setup will not work with another.

## Assets, licensing, attribution

The `simulo/robot/franka-panda:v3` catalog robot is the Franka Emika Panda model from MuJoCo
Menagerie (commit `0059d4335f8156206f63a35662313385f7ad6d74`), released under the Apache License
2.0. Simulo converted it to USD and tuned its home pose, joint limits, drives, and friction for
training. Menagerie derives the model from Franka Emika's public robot description.

The PPO settings started from an Apache License 2.0 vision PPO configuration for
a Panda cube task and were then tuned for this task.

The sample code is available under the [MIT License](https://opensource.org/license/mit).

Sample code: Copyright (c) 2026 Simulo LLC.
