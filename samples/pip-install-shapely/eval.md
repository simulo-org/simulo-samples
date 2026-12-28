## Goal

Drive the robot forward into a square target zone on the floor within 10 seconds.

## Target

All 100 episodes succeed, which is the result this sample's README documents for an earlier configuration. An episode succeeds when the robot finishes inside the zone, which is 1 m on each side.

## Conditions the policy must handle

A start up to 0.1 m away from the spawn point along each axis, and up to 0.05 rad away from facing the zone. The center of the zone is 2.5 m ahead, as `DEMO_ZONE_CENTER_X` sets it.

## Known problems from the field

No field problem is known yet, because this policy has run only in simulation.

## Out of scope

Steering, because one action drives both wheels. Another zone position is also out of scope, because it needs a new policy.
