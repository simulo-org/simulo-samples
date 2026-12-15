"""Evaluate a Franka lift policy on the evaluator's fixed numbered starts."""

from __future__ import annotations

import simulo

from task import FrankaLiftILTask, app

#: The 200 evaluation starts, by evaluator start number: the 100 fixed starts 0-99, then
#: 170-269. The demonstrations were recorded on other start numbers, so no evaluation start
#: is a recorded one.
EVALUATION_STARTS = (*range(0, 100), *range(170, 270))


@app.job(type="eval", system=simulo.SystemType.TIER_1, timeout=2 * 60 * 60)
def evaluate(
    policy: simulo.PolicyCheckpoint,
    episodes: int = 200,
    num_envs: int = 1,
    actions: str = "best",
):
    """Run the first ``episodes`` of the evaluation starts, in list order."""
    return simulo.evaluate(
        FrankaLiftILTask(),
        policy,
        episodes=episodes,
        start_numbers=EVALUATION_STARTS[:episodes],
        num_envs=num_envs,
        actions=actions,
        env_spacing=2.5,
    )


@app.success
def lifted(task):
    """Count the task's named lift ending as an evaluation success."""
    return task.ended_by("block lifted")
