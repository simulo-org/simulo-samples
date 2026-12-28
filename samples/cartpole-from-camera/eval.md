## Goal

Balance the pole on the cart for the full 5 seconds, from a fixed camera image and two joint velocities.

## Target

Every episode meets the success rule: it lasts to the time limit, and the pole ends within 10 degrees of upright. This sample's README documents no evaluation score yet, so there is no earlier result to match.

## Conditions the policy must handle

Every starting angle the task draws, up to 45 degrees to either side of upright. The cart must stay within 3 m of the center of its track. The policy never receives the cart position or the pole angle as a number.

## Known problems from the field

No field problem is known yet, because this policy has run only in simulation, with one camera setup.

## Out of scope

Another camera position or resolution, training settings, and the reward weights.
