# Block Lifter from demonstrations

## What this shows

Teach a Franka Panda arm to lift a block from recorded demonstrations instead of a reward.
The demonstrations are 100 scripted lifts of a block that starts at a random spot on a table.
`simulo.ILTrainer` fine-tunes SmolVLA, a vision-language-action model, on them. The trained
policy reads two camera images, the arm's joint positions, and the instruction
`lift the block`, and commands eight joint targets 10 times a second.

The focused lessons are:

- declaring what a policy reads with `simulo.Observations`: two camera images, a labeled
  joint vector, and a text instruction;
- training with `simulo.ILTrainer` from a `demonstrations` asset and a `model` asset, and
  checking the task against the recording with `simulo prepare` before any GPU time;
- evaluating the trained policy on fixed starts the demonstrations never used.

## Prerequisites

- Python 3.11 or newer with `simulo` 0.41.0 or newer installed from the public package index.
- A Simulo account and `simulo login`.
- A Simulo deployment that offers imitation-learning training. Elsewhere `simulo run` refuses
  the training job with `IL training is not available in this Simulo runtime yet.`
- Tier 2 (A10G) for training, as the commands below request.
- Run commands from the repository root.

## Assets

All three assets come from the Simulo global catalog. This repository ships no asset files for
this sample.

- `simulo/robot/franka-panda:v4`, the Franka Panda arm.
- `simulo/demonstrations/franka-lift-scripted:v2`, 120 scripted episodes recorded in this
  task: episodes 0-99 are ordinary lifts, and episodes 100-119 start the block near the
  table's edge. Each episode has the front and wrist camera videos at 640 x 480, the eight
  joint positions, the eight joint targets, and the instruction, at 10 frames per second.
- `simulo/model/smolvla`, the SmolVLA base model. `model="smolvla"` in `train.py` selects its
  newest published version.

## Files and APIs

- `task.py` defines `FrankaLiftILTask`: the table, the block, the front and wrist cameras, the
  observations the policy reads, and the `block lifted` ending when the block rises more than
  5 cm. The task has no reward.
- `preview.py` checks the robot, the cameras, and the action mapping before training.
- `train.py` declares the `train_franka_lift` job, which trains with `simulo.ILTrainer`.
- `eval.py` evaluates a policy on numbered starts with `simulo.evaluate` and defines the success
  rule.
- `eval.md` states what the evaluation must show. Its written analysis reads the file.
- `play.py` plays a policy for a set time with `simulo.play_policy` and records it.
- `.simuloignore` excludes local files from submitted packages.

The policy reads:

| Observation | Contents |
| --- | --- |
| `front` | RGB image, 480 x 640, from a fixed camera in front of the table |
| `wrist` | RGB image, 480 x 640, from a camera on the hand |
| `state` | The seven arm joint positions in radians and one finger position in meters |
| `instruction` | The text `lift the block` |

Each action is eight absolute joint targets: seven arm joints in radians and one finger target
in meters, which both fingers follow. `units={"state": "rad", "action": "rad"}` in `train.py`
says the recording is already in these units.

## Run it

### Preview

```bash
simulo run samples/franka-lift-il/preview.py
```

### Check the task against the demonstrations

```bash
simulo prepare samples/franka-lift-il/train.py --episodes 0-99
```

`simulo prepare` compares the task's cameras, joints, widths, frame rate, and units with the
published facts of the demonstrations, without downloading them and without starting a job.

### Train

```bash
simulo run samples/franka-lift-il/train.py --episodes 0-99 --max-iterations 20000 --system tier2
simulo policy list
```

`--episodes 0-99` trains on the 100 ordinary lifts and leaves out the near-edge episodes. By
default the trainer keeps 10 of those episodes aside to measure how well the policy predicts
actions it did not train on, and trains on the other 90. The job declares an 8-hour time limit.

### Evaluate

```bash
simulo run samples/franka-lift-il/eval.py --policy <policy-id>:latest --episodes 100
simulo result <eval-job-id>
```

This evaluates numbered starts 0 through 99. An episode succeeds when the task ends with
`block lifted`. Use `:latest`, the final saved checkpoint: `:best` follows a training reward,
and this task has none.

### Play

```bash
simulo run samples/franka-lift-il/play.py --policy <policy-id>:latest --seconds 15
simulo recordings <play-job-id> --all
```

## What to expect

_Measured in one staging run on 2026-12-09, with a development build of the `simulo` client
before 0.40.0. These results are not a guarantee._

Training (job `job_clay-penny-qagraq`) ran 20,000 iterations on episodes 0-99 on Tier 2
(A10G) in 129 minutes 51 seconds. Evaluating its latest checkpoint (job
`job_fast-flute-pxk441`) lifted the block on 88 of 100 numbered starts 0 through 99. One run
does not establish the average score or the result with another seed. Training on other GPU
tiers was not measured.

## Inspecting results

```bash
simulo jobs
simulo logs <job-id> --follow
simulo result <job-id>
simulo policy list
simulo recordings <job-id> --all
```

The Simulo Console shows the training job's held-aside loss as it falls, and **Watch now**
plays the newest weights in the scene while training runs.

## Troubleshooting

If `simulo prepare` reports a mismatch, its message names both sides and links to the section
of the public [Providing demonstrations](https://docs.simulo.ai/guides/provide-demonstrations/)
guide that explains it.

If preview reports a scene, joint, or action problem, follow the public
[scene troubleshooting guide](https://docs.simulo.ai/guides/troubleshoot-a-scene-with-preview/)
before training.

## Extending it

- Change `model="smolvla"` in `train.py` to `model="groot"` to fine-tune GR00T N1.7 instead.
  GR00T needs Tier 3: pass `--system tier3` to `train.py`, `eval.py`, and `play.py`.
- Train a second round from your policy with `--from <policy-id>:latest`, adding the near-edge
  episodes with `--episodes 0-119`.
- Record your own demonstrations of this task and publish them with
  `simulo asset publish <folder> --kind demonstrations`, then change the demonstrations
  reference in `train.py`.

## Assets, licensing, attribution

The `simulo/robot/franka-panda:v4` catalog robot is the Franka Emika Panda model from MuJoCo
Menagerie (commit `0059d4335f8156206f63a35662313385f7ad6d74`), released under the Apache License
2.0. Simulo converted it to USD and tuned its home pose, joint limits, drives, friction, and
colors for training. Menagerie derives the model from Franka Emika's public robot description.

The `simulo/demonstrations/franka-lift-scripted:v2` demonstrations are released under the MIT
License. The SmolVLA base model is released under the Apache License 2.0; a trained policy keeps
the license and attribution files of the model and the demonstrations.

The sample code is available under the [MIT License](https://opensource.org/license/mit).

Sample code: Copyright (c) 2026 Simulo LLC.
