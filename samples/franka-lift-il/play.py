"""Play a trained Franka lift policy and record it."""

from __future__ import annotations

import simulo

from task import FrankaLiftILTask, app


@app.job(type="play", system=simulo.SystemType.TIER_1, timeout=15 * 60)
def play(policy: simulo.PolicyCheckpoint, seconds: float = 15.0, seed: int = 42) -> None:
    """Watch or record a policy: simulo run play.py --policy policy_x:latest."""
    simulo.play_policy(
        FrankaLiftILTask(),
        policy,
        seconds=seconds,
        seed=seed,
        env_spacing=2.5,
    )
