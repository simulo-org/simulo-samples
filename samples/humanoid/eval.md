## Goal

Move the 21-joint humanoid forward for 15 seconds without a fall.

## Target

At least 99 of 100 episodes succeed with the best checkpoint, which is the result this sample's README documents for an earlier configuration. An episode succeeds when the robot stays upright to the time limit and ends at least 1 m forward of its start.

## Conditions the policy must handle

Every episode starts from the robot's default pose on flat ground, with no random change. An episode ends as a fall when the torso drops below 0.8 m.

## Known problems from the field

No field problem is known yet, because this policy has run only in simulation. There, the motion can look like a shuffle or a drag, and the success rule still counts it.

## Out of scope

The style of the walk, turning, uneven ground, training settings, and any change to the robot model.
