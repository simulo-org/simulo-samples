"""Train Franka reach with a reward mistake that breaks the moment the hand succeeds.

This is the reach task of ``task.py`` with one reward term added, ``near_goal``, written the way
a user plausibly writes it: it pays ``NEAR_GOAL_SCALE / remaining``, where ``remaining`` is how
far the hand still is from the success sphere around the goal. To keep ``remaining`` from going
negative, the term clamps it at 0. Nothing else is wrong, and nothing is injected.

The mistake: once the hand is inside the success sphere, ``remaining`` is exactly 0 and the
term divides by zero. Its reward is infinite on the first step that any copy's policy brings
the hand within ``SUCCESS_RADIUS`` of its goal. The anomaly guard, ``DebugOnAnomaly``, catches
the non-finite reward on that step and names the term: ``near_goal``. Its capture keeps the
steps before it: the scene and poses of the recorded copies, each step's reward terms, and the
overhead camera's video. ``on_anomaly="stop"`` then ends training before the infinite reward
reaches a PPO update.

The fix is one line: add an epsilon, so the term peaks at ``NEAR_GOAL_SCALE / EPSILON`` instead
of dividing by zero. ``--fixed`` runs the same app with it.

Submit::

    simulo run samples/franka-reach/anomaly.py --num-envs 256 --max-iterations 300
    simulo run samples/franka-reach/anomaly.py --num-envs 256 --max-iterations 300 --fixed
"""

from __future__ import annotations

from typing import Any

import simulo

from task import FrankaReachTask, app

with app.runtime.imports():
    import torch  # noqa: F401  (resolved only in execution mode)

#: The hand counts as on the goal inside this radius [m].
SUCCESS_RADIUS = 0.005
#: Reward of the near-goal term 1 cm from the success sphere, per step.
NEAR_GOAL_SCALE = 0.01
#: The fix: the near-goal term never divides by less than this [m].
EPSILON = 0.01
#: Copies 2 m apart: the arm reaches less than 1 m, and the overhead camera sees more of them.
ENV_SPACING = 2.0
CAMERA = "overhead_cam"

# window_steps bounds the evidence kept before the anomaly, and max_captures=1 writes one capture.
# The policy that first reaches a goal can run on any copy, so the capture records the poses of
# the first 256 copies (env_indices), every copy at the default --num-envs. The video shows the
# overhead camera. on_anomaly="stop" ends training after the capture.
debug_cb = simulo.callbacks.DebugOnAnomaly(
    window_steps=96,
    env_indices=tuple(range(256)),
    check_every_n_steps=1,
    max_captures=1,
    video=CAMERA,
    on_anomaly="stop",
)


def near_goal_reward(remaining: torch.Tensor) -> torch.Tensor:
    """The mistake: pays more the closer the hand gets, and divides by zero once it is there."""
    return NEAR_GOAL_SCALE / remaining


def near_goal_reward_fixed(remaining: torch.Tensor) -> torch.Tensor:
    """The fix: the same term with an epsilon, so it peaks at ``NEAR_GOAL_SCALE / EPSILON``."""
    return NEAR_GOAL_SCALE / (remaining + EPSILON)


class RewardTerms:
    """The task's reward terms of its last step, read only, as a ``RewardSet`` exposes them.

    The anomaly guard reads ``task.rewards.get_last_breakdown()`` to name the term that went bad.
    """

    def __init__(self) -> None:
        self.last: dict[str, torch.Tensor] = {}

    def get_last_breakdown(self) -> dict[str, torch.Tensor]:
        return dict(self.last)


class ReachWithNearGoalTerm(FrankaReachTask):
    """The reach task plus a ``near_goal`` reward term, with or without the fix."""

    def __init__(self, fixed: bool = False) -> None:
        super().__init__(with_camera=False)
        self._near_goal = near_goal_reward_fixed if fixed else near_goal_reward
        self.rewards = RewardTerms()

    def build(self, scene: simulo.Scene) -> None:
        super().build(scene)
        # One camera high above the grid of copies, so the video shows the copies around the middle.
        scene.add(
            simulo.Camera(
                width=640,
                height=480,
                data_types=["rgb"],
                update_period=1.0 / 30.0,
                offset=simulo.SensorOffset.look_at(pos=(0.0, -6.0, 7.0), target=(0.0, 0.0, 0.0)),
            ),
            at=f"/World/{CAMERA}",
            per_environment=False,
        )

    def get_rewards(self) -> torch.Tensor:
        reach = super().get_rewards()
        distance = torch.norm(self.goal_pos - self.hand_position(), dim=-1)
        # How far the hand still is from the success sphere; never negative.
        remaining = (distance - SUCCESS_RADIUS).clamp(min=0.0)
        near_goal = self._near_goal(remaining)
        self.rewards.last = {"reach": reach, "near_goal": near_goal}
        return reach + near_goal


@app.job(type="train", system=simulo.SystemType.TIER_1, timeout=60 * 60, callbacks=[debug_cb])
def train_with_near_goal_term(
    num_envs: int = 256, max_iterations: int = 300, fixed: bool = False, seed: int = 42
) -> dict[str, Any]:
    """Train reach with the ``near_goal`` term: as written (the default) or with ``--fixed``.

    As written, the guard stops training on the step a policy first reaches a goal, and the
    result says ``stopped_after_anomaly: non_finite_reward``. With ``--fixed`` the same budget
    trains to the end.
    """
    if num_envs < 1 or max_iterations < 1:
        raise ValueError("num_envs and max_iterations must be positive")
    env = simulo.LearningEnv(
        task=ReachWithNearGoalTerm(fixed=fixed),
        num_envs=num_envs,
        device="cuda",
        env_spacing=ENV_SPACING,
        headless=True,
        seed=seed,
        enable_cameras=True,
    )
    trainer = simulo.RLTrainer(env=env, algorithm="PPO", device="cuda", seed=seed)
    try:
        # A checkpoint after every update: the run keeps the last one written before the anomaly.
        stats = trainer.train(max_iterations=max_iterations, checkpoint_every=1)
        return {"num_envs": num_envs, "fixed": fixed, **stats}
    finally:
        trainer.close()
        env.close()
