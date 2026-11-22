"""Play a trained Cartpole policy and record it."""

# Keep imports in source order so the public sample remains statement-for-statement aligned.
# ruff: noqa: I001

from __future__ import annotations

from task import ENV_SPACING_M, CartpoleTask, app

import simulo


@app.job(type="play", system=simulo.SystemType.TIER_1, timeout=15 * 60)
def play(policy: simulo.PolicyCheckpoint, seconds: float = 20.0, seed: int = 42) -> None:
    """Play a policy: simulo run play.py --policy policy_x:best."""
    env = simulo.LearningEnv(
        task=CartpoleTask(with_camera=True),
        num_envs=1,
        device="cuda",
        dt=1.0 / 120.0,
        physics_steps_per_action=2,
        env_spacing=ENV_SPACING_M,
        headless=True,
        seed=seed,
        enable_cameras=True,
    )
    player = simulo.RLPlayer(env=env, policy=policy, device="cuda")
    try:
        player.play(seconds=seconds, record=simulo.RecordConfig(include_video=True))
    finally:
        player.close()
        env.close()
