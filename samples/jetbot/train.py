"""Train the JetBot direction-following task."""

from __future__ import annotations

from typing import Any

import simulo

from task import JetbotTask, app


@app.job(
    type="train",
    system=simulo.SystemType.TIER_1,
    timeout=8 * 60 * 60,
    retries=2,
)
def train_jetbot(num_envs: int = 256, max_iterations: int = 500, seed: int = 42) -> dict[str, Any]:
    """Train the Jetbot direction-following policy with PPO.

    Args:
        num_envs: Number of parallel environments to simulate. More environments give
            the trainer more experience per iteration and use more memory. Choose it by
            testing your workload with the live-view setting you will use.
        max_iterations: Number of PPO policy-update iterations.
        seed: The same seed repeats a run; a different seed gives an independent run.

    Returns:
        A JSON-serialisable dict with training ``stats``.
    """
    env = simulo.LearningEnv(
        task=JetbotTask(),
        num_envs=num_envs,
        device="cuda",
        env_spacing=2.0,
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
