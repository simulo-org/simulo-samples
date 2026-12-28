## Goal

Balance the pole on the cart for the full 5 seconds, from any starting pole angle the task draws.

## Target

All 100 episodes succeed, which is the result this sample's README documents for an earlier configuration. An episode succeeds when it lasts to the time limit and the pole ends within 10 degrees of upright.

## Conditions the policy must handle

Every starting angle the task draws, up to 45 degrees to either side of upright. The cart must stay within 3 m of the center of its track.

## Known problems from the field

No field problem is known yet, because this policy has run only in simulation.

## Out of scope

Training settings, the reward weights, and any change to the robot model.
