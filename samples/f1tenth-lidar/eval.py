"""Evaluate a lidar policy on the held-out tracks, which training never builds."""

from __future__ import annotations

import simulo

from task import ENV_SPACING, F1TenthLidarTask, app


@app.job(type="eval", system=simulo.SystemType.TIER_1, timeout=60 * 60)
def evaluate(
    policy: simulo.PolicyCheckpoint,
    episodes: int = 100,
    num_envs: int = 32,
    actions: str = "best",
):
    """Each numbered episode draws one of the 16 held-out tracks and a start on it."""
    return simulo.evaluate(
        F1TenthLidarTask(tracks="held_out"),
        policy,
        episodes=episodes,
        num_envs=num_envs,
        actions=actions,
        env_spacing=ENV_SPACING,
    )


@app.success
def lap_without_leaving_the_track(task):
    """Count an episode when the car completes a lap and stays on the track for all 20 s."""
    lap = task.check("completed at least one lap", task.completed_laps() >= 1)
    stayed = task.check("stayed on the track for 20 s", task.survived())
    return lap & stayed
