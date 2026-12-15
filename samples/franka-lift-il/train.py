"""Fine-tune SmolVLA on scripted demonstrations of a Franka arm lifting a block.

Episodes 0-99 of ``simulo/demonstrations/franka-lift-scripted:v2`` are ordinary lifts;
episodes 100-119 start the block near the table's edge and are kept for a second round.
Train on the lifts only::

    simulo run samples/franka-lift-il/train.py --episodes 0-99 --system tier2
"""

from __future__ import annotations

from typing import Any

import simulo

from task import FrankaLiftILTask, app

demonstrations = simulo.Asset.from_registry("simulo/demonstrations/franka-lift-scripted:v2")


@app.job(type="train", timeout=8 * 60 * 60, retries=2)
def train_franka_lift(max_iterations: int = 20_000, seed: int = 42) -> dict[str, Any]:
    """Fine-tune SmolVLA on the Franka lift demonstrations and save the policy."""
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be a positive integer, got {max_iterations}")
    trainer = simulo.ILTrainer(
        task=FrankaLiftILTask(),
        demonstrations=demonstrations,
        model="smolvla",
        units={"state": "rad", "action": "rad"},
        device="cuda",
        seed=seed,
    )
    try:
        return trainer.train(max_iterations=max_iterations)
    finally:
        trainer.close()
