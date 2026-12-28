## Goal

Drive laps of a track the policy has never seen, from a lidar scan and the car's own motion.

## Target

All 100 episodes succeed, which is the result this sample's README documents for a run on a local GPU. An episode succeeds when the car completes at least one lap and stays on the track for 20 seconds.

## Conditions the policy must handle

The 16 held-out tracks, which training never builds. They differ in corner radius, lane width, direction and S-bends. The car starts at any point of a track, up to 0.15 m to either side of the centerline and up to 0.15 rad away from the driving direction.

## Known problems from the field

No field problem is known yet, because this policy has run only in simulation, where the walls are visual and do not collide.

## Out of scope

Lap times, other cars or obstacles on the track, contact with a wall, and training settings.
