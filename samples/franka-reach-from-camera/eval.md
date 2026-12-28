## Goal

Move the open fingertips to a point just above a red cube that the policy sees only through a fixed camera, within 3 seconds.

## Target

At least 88 of 100 episodes succeed with the latest checkpoint, on starts 0 through 99. This is the result this sample's README documents for an earlier configuration. An episode succeeds when the point midway between the fingertips finishes within 5 cm of the target, which is 6 cm above the center of the cube.

## Conditions the policy must handle

Every cube position in a region of the table: 0.35 m to 0.60 m in front of the arm and up to 0.25 m to either side. Each arm joint starts up to 0.05 rad away from its home position.

## Known problems from the field

No field problem is known yet, because this policy has run only in simulation, with one camera setup.

## Out of scope

Touching or grasping the cube, another camera position or resolution, and training settings.
