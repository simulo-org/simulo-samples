## Goal

Lift the block from the table within 5 seconds, from two camera images, the joint positions and the instruction `lift the block`.

## Target

At least 88 of 100 episodes succeed with the latest checkpoint, on starts 0 through 99, which is the result this sample's README documents. An episode succeeds when it ends with `block lifted`, which means that the block rose more than 5 cm.

## Conditions the policy must handle

Every ordinary block position the task draws: up to 0.10 m forward or back and up to 0.20 m to either side of the middle of the start region. The demonstrations use none of the evaluated starts. Each arm joint starts up to 0.05 rad away from its home position.

## Known problems from the field

No field problem is known yet, because this policy has run only in simulation.

## Out of scope

Blocks near the edge of the table, other objects, other instructions, and holding or placing the block after the lift.
