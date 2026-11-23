"""Train the lidar racer on the procedural training tracks."""

from __future__ import annotations

from typing import Any

import simulo

from task import app, make_env

# The PPO recipe of the engine's single-track lidar example.
PPO_CONFIG = {
    "rollouts": 32,
    "learning_epochs": 4,
    "mini_batches": 4,
    "learning_rate": 3e-4,
    "entropy_loss_scale": 0.001,
    "time_limit_bootstrap": True,
}


@app.job(type="train", system=simulo.SystemType.TIER_1, timeout=4 * 60 * 60, retries=2)
def train(num_envs: int = 256, max_iterations: int = 400, seed: int = 42) -> dict[str, Any]:
    """Train with PPO; every reset puts each car on a new training track."""
    env = make_env(num_envs=num_envs, seed=seed)
    trainer = simulo.RLTrainer(
        env=env, algorithm="PPO", device="cuda", seed=seed, agent_cfg=PPO_CONFIG.copy()
    )
    try:
        stats = trainer.train(max_iterations=max_iterations)
        return {"num_envs": num_envs, "seed": seed, **stats}
    finally:
        trainer.close()
        env.close()
