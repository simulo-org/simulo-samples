## Goal

Turn the two-wheeled robot toward a commanded direction and drive along it.

## Target

Every episode meets the success rule: over its last 0.5 seconds, the robot faces within 30 degrees of the command and drives at least 0.05 m/s along it. The scores in this sample's README come from an older rule, so they are not a target for this one.

## Conditions the policy must handle

A command in any direction on the floor, straight behind the robot included. Each episode draws one direction and keeps it for 10 seconds.

## Known problems from the field

No field problem is known yet, because this policy has run only in simulation.

## Out of scope

Training settings, the reward weights, the wheel speed scale, and any change to the robot model.
