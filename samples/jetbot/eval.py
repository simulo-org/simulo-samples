"""Evaluate a JetBot policy for driving in its commanded direction."""

from __future__ import annotations

import simulo

from task import JetbotTask, app


@app.job(type="eval", system=simulo.SystemType.TIER_1, timeout=8 * 60 * 60)
def evaluate(
    policy: simulo.PolicyCheckpoint,
    episodes: int = 100,
    num_envs: int = 16,
    actions: str = "best",
):
    return simulo.evaluate(
        JetbotTask(),
        policy,
        episodes=episodes,
        num_envs=num_envs,
        actions=actions,
        env_spacing=2.0,
    )


@app.success
def drove_along_command(task):
    """Count an episode when the robot faced its command and drove along it for the last 0.5 s."""
    return task.check(
        "faced and drove along the command for the last 0.5 s", task.drove_along_command()
    )
