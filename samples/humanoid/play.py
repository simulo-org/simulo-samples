"""Play a trained Humanoid policy and record it."""

from __future__ import annotations

import simulo

from task import HumanoidTask, app


@app.job(type="play", system=simulo.SystemType.TIER_1, timeout=15 * 60)
def play(policy: simulo.PolicyCheckpoint, seconds: float = 20.0, seed: int = 42) -> None:
    """Watch or record a policy: simulo run play.py --policy policy_x:best."""
    env = simulo.LearningEnv(
        task=HumanoidTask(with_camera=True),
        num_envs=1,
        device="cuda",
        env_spacing=4.0,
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
