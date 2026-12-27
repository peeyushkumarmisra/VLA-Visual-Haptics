# 007: Give the network positions and scaled readings

**Date:** 27 Dec 2026

**In short:** the model now knows where things are in the picture and sees its readings at a useful
scale. It went from 13 to 26 of 32 blocks.

## Context

My earlier model was trained on the same 301 varied recordings and sorted 13 of 32 blocks with the
shield and 15 of 32 without. No block went into a wrong bin, so it understood the prompt and the
block type. But the gripper typically closed 6 to 8 mm beside the block, at worst up to 6 cm.

I ruled these causes out by measurement:

- Labels: the recordings are correct and do not pull to one side.
- Execution: the arm does what the model commands, with a new step every 0.200 s.
- Speed: the model answers in 18 ms or less in 95 % of the steps.

What was left is the model itself. It corrected only about a sixth of a sideways error, and it
ignored the joint angles when it moved the arm.

## Decision

- Position in the picture: each picture token also carries the x and y position of what it
  looked at. Before, the network knew that there was a block, but not where.
- Scaled robot state: each value is centred, divided by its typical spread and cut off at 5.
  Before, joint 1 was divided by 3.14, so a 6 mm miss was close to zero.
- Four tokens for the readings: joints, grip, joint torques and gripper position each get their
  own token. Before, all 16 values shared one token next to 8 picture tokens.
- Average joint step: the joints use the mean over all 256 bins instead of the most likely one.
  The grip force keeps the most likely bin.
- Same start in training and test: the picture history starts at the first approach step.

## Alternatives

- A larger network: refused for now. The model already memorises 301 recordings after 9 epochs.
- Only more expert recordings: they contain few states far from the path. Only 1.7 % of the
  steps near the block were more than 8 mm off.
- Learning from its own mistakes (DAgger): I tried one round and removed the mode. The model
  drove, and the expert labelled every state. After training on those labels the model sorted only
  3 of 32 blocks. The watching expert had fallen behind the model, so its labels called the arm
  back.

## Consequences

- It works in simulation: 26 of 32 blocks with the shield and 27 of 32 without. The gripper
  closes 2 to 3 mm beside the block.
- I don't know which change helped most, because I trained them together. In a small training
  on 48 recordings, positions and scaling lowered the error, and four tokens were no better than
  one.
- A model only works with the inputs it was trained with. After a change to them, train again.
- Still open: in all 11 failures the model carried the block with 3 or 4.5 N instead of 7 N.
