## Goal

Drive the race car counter-clockwise around the oval track for 5 seconds without leaving it.

## Target

At least 92 of 100 episodes succeed, which is the result this sample's README documents for an earlier configuration. An episode succeeds when the car stays on the track for 5 seconds, still moves at 1 m/s or more at the end, and moves counter-clockwise.

## Conditions the policy must handle

A start at rest anywhere along the track, to either side of the racing line, and up to 1 rad away from the driving direction. Small random pushes change the car's speed and turn rate during the episode.

## Known problems from the field

No field problem is known yet, because this policy has run only in simulation. In the documented run, every failed episode left the track.

## Out of scope

How much the car drifts, because the success rule does not measure it. Lap times, other tracks, and training settings are also out of scope.
