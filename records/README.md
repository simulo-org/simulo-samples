# Sample robot records

How do you check, upload and evaluate what a robot recorded? These four record folders let you try it
without a robot.

**The records are synthetic.** RoboDreamer, a program that stands in for a robot, wrote them, and no
real robot was involved. Each record says so itself, and Simulo marks every evaluation of it as
synthetic robot data.

## What each set shows

`edge-case/` holds one trial of a robot arm with four short episodes. They cover the cases that make a
trial hard to score:

| Episode | Who drove the arm | Judgment |
| --- | --- | --- |
| 0 | A policy | Pass |
| 1 | A person, by remote control, until an emergency stop | Fail |
| 2 | A script | Discarded, with a note |
| 3 | A policy, until a person took over | Not judged yet |

`field-week/` holds three records from the production work of a legged robot. In the first incident a
person took over the robot, and in the second the robot reported a dropped cup. The third record counts
1,240 finished tasks, so an evaluation of all three can say how often an incident happened.

Each folder is named after the ID of its record and holds two files. `record.mcap` is what the robot
recorded, and `judgments.csv` says which episodes succeeded.

## Try one set

The commands need `simulo` 0.41.0 or newer. Run them from the root of this repository, in a macOS or
Linux shell.

```bash
python -m pip install --upgrade "simulo>=0.41.0"
simulo record check records/edge-case/*/
```

The check runs on your computer, sends nothing, and ends with `passed`; any `warning:` or
`info:` lines before that do not stop an upload. Next, sign in and upload the record. An upload
starts no evaluation.

```bash
simulo login
simulo record upload records/edge-case/*/
```

Then evaluate the record by its ID, which is the name of its folder:

```bash
simulo record eval $(basename -a records/edge-case/*/) --wait
```

The command prints the ID of the evaluation, waits for the result, and prints it. For the other set,
use `records/field-week/*/` in the same commands.

The guide [Evaluate a policy on your robot](https://docs.simulo.ai/guides/evaluate-a-policy-on-your-robot/)
continues from here: it explains the result, corrects a judgment, and downloads the record again.

## License

These records are available under the [MIT License](../LICENSE). Copyright (c) 2026 Simulo LLC.
