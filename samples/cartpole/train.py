"""Train the Cartpole task."""

from __future__ import annotations

from typing import Any

import simulo

from task import ENV_SPACING_M, CartpoleTask, app


@app.job(
    type="train",
    system=simulo.SystemType.TIER_1,
    timeout=8 * 60 * 60,
    retries=2,
)
def train(num_envs: int = 4096, max_iterations: int = 200, seed: int = 42) -> dict[str, Any]:
    """Train Cartpole with PPO."""
    env = simulo.LearningEnv(
        task=CartpoleTask(),
        num_envs=num_envs,
        device="cuda",
        env_spacing=ENV_SPACING_M,
        headless=True,
        seed=seed,
    )
    trainer = simulo.RLTrainer(env=env, algorithm="PPO", device="cuda", seed=seed)
    try:
        stats = trainer.train(max_iterations=max_iterations)
        return {"num_envs": num_envs, **stats}
    finally:
        trainer.close()
        env.close()
