## Goal

Move the arm's hand to a goal point in front of the robot within 4 seconds.

## Target

All 100 episodes succeed with the best checkpoint, which is the result this sample's README documents for an earlier configuration. An episode succeeds when the hand finishes within 5 cm of its goal.

## Conditions the policy must handle

Every goal in a box in front of the arm: 0.35 m to 0.60 m forward, up to 0.25 m to either side, and 0.20 m to 0.50 m high. Each arm joint starts up to 0.05 rad away from its rest position.

## Known problems from the field

No field problem is known yet, because this policy has run only in simulation. In an earlier simulated run, the latest checkpoint reached the goal less often than the best checkpoint of the same training, so evaluate the best one.

## Out of scope

The gripper, the orientation of the hand, training settings, and the reward mistake that `anomaly.py` adds on purpose.
