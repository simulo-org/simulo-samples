"""Play a trained F1TENTH drift policy and record it."""

from __future__ import annotations

from task import _make_env, app, simulo


@app.job(type="play", system=simulo.SystemType.TIER_1, timeout=60 * 60)
def play(policy: simulo.PolicyCheckpoint, seconds: float = 20.0, seed: int = 42) -> None:
    """Play a policy: simulo run play.py --policy policy_x:best."""
    env = _make_env(num_envs=1, camera=True, seed=seed)
    player = simulo.RLPlayer(env=env, policy=policy, device="cuda")
    try:
        player.play(
            seconds=seconds,
            record=simulo.RecordConfig(
                include_video=True,
                video_fps=30,
                video_bitrate="4M",
                robot_model="f1tenth",
            ),
        )
    finally:
        player.close()
        env.close()
