# 007: Give the network positions, and drop the first correction round

**Date:** 27 Dec 2026

## Context

The model trained on 301 varied recordings sorted 13 of 32 blocks with the shield and 15 of 32
without. No block went into a wrong bin, so the prompt and the block type were understood. The
gripper closed up to 6 cm beside the block, mostly to the same side, and did not recover.

These causes were ruled out by measurement:

- **Labels:** the recordings are correct and do not pull to one side.
- **Execution:** the arm does what the model commands, with a new step every 0.200 s.
- **Speed:** the model answers in 18 ms or less in 95 % of the steps.

What was left is the model itself. In the test runs it corrected about a sixth of a sideways error,
and it ignored the joint angles completely when it moved the arm.

## Decision

- **Position in the picture:** each picture token also carries the x and y position of what it looked
  at. Before, the network knew that there was a block, but not where.
- **Scaled robot state:** each value is centred and divided by its real spread, and cut off at 5.
  Before, joint 1 was divided by 3.14, so a 6 mm miss was close to zero.
- **Four tokens for the readings:** joints, grip, joint torques and gripper position each get their
  own token. Before, all 16 values shared one token next to 8 picture tokens.
- **Average joint step:** the joints use the mean over all 256 bins instead of the most likely one,
  and small steps are no longer set to zero. The grip force keeps the most likely bin.
- **Same start in training and test:** the picture history starts at the first approach step.
- **No corrections for now:** in `dagger` mode the model drives and the expert labels every state.
  It was tried once and made the model much worse, so the model without it is the one to use.

## Alternatives

- **A larger network:** refused for now. The model already memorises 301 recordings after 9 epochs.
- **Only more expert recordings:** they contain few states far from the path. Only 1.7 % of the steps
  near the block were more than 8 mm off.

## Consequences

- Older models do not fit and must be trained again. Older recordings with 16 state values still fit.
- **It works in simulation:** 26 of 32 blocks with the shield and 27 of 32 without, against 13 and 15
  before. The gripper closes 2 to 3 mm beside the block instead of 6 to 8 mm.
- **It is not known which change helped most.** They were trained together. In a small training on 48
  recordings, positions and scaling lowered the error, and four tokens were no better than one.
- **The correction round failed:** trained with 128 more episodes from `dagger` mode, the model sorted
  only 3 of 32 blocks. The watching expert had fallen behind the model, and half of its labels for the
  lift were jumps at the limit of 0.4 rad, against a normal step of 0.03 rad.
- **Still open:** all 11 failures held the block too weakly on the way to the bin.
