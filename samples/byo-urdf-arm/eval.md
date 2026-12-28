## Goal

Move the three joints of the arm to a target angle each, and hold them still there.

## Target

At least 98 of 100 episodes succeed, which is the result this sample's README documents for an earlier configuration. An episode succeeds when every joint ends within 0.1 rad of its target and the arm moves slower than 0.1 rad/s.

## Conditions the policy must handle

Every combination of targets from -1 rad to +1 rad for `shoulder_pan`, `shoulder_lift` and `elbow`. Each episode draws new targets and lasts 5 seconds.

## Known problems from the field

No field problem is known yet, because this policy has run only in simulation. In the documented runs, every failed episode missed a target angle, and the arm settled each time.

## Out of scope

Targets beyond 1 rad, loads on the arm, training settings, and any change to the robot model.
