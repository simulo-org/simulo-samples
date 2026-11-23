"""Play a lidar policy on a held-out track and record it."""

from __future__ import annotations

import simulo

from task import app, make_env


@app.job(type="play", system=simulo.SystemType.TIER_1, timeout=15 * 60)
def play(policy: simulo.PolicyCheckpoint, seconds: float = 20.0, seed: int = 42) -> None:
    """Play a policy: simulo run play.py --policy policy_x:best; the seed picks the track."""
    env = make_env(num_envs=1, seed=seed, tracks="held_out")
    player = simulo.RLPlayer(env=env, policy=policy, device="cuda")
    try:
        player.play(
            seconds=seconds,
            deterministic=True,
            record=simulo.RecordConfig(include_lidar=True),
        )
    finally:
        player.close()
        env.close()
