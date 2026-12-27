# 005: Carry heavy blocks with 7 N

**Date:** 25 Dec 2026

**In short:** heavy blocks are carried with 7 N, because that was the steadiest grip in the
simulator. On a real arm, start with 6 N or less.

## Context

With the contact slip in place ([004](004-contact-slip-for-rigid-pads.md)), I had to choose the
grip force again. Simple physics says that 6 N is enough. Two pads with a friction of 0.8 hold 2 x
0.8 x 6 N = 9.6 N, and the heaviest test block weighs 4.9 N. That is about twice the weight.

The simulation still showed a small difference between 6 N and 7 N.

## Decision

`heavy_carry_force` is 7.0 N, together with `contact_slip`. It is the best result I measured.
I ran the expert tests outside the Docker image, with software rendering, at 0.5 to 0.95 x real time.

| 24 runs each: 8 heavy, centred blocks, three times, with the slip | 6 N | 7 N |
|---|---|---|
| Sorted into the right bin | 24 | 24 |
| Tipped in the grip | 1 (by 60°) | 0 |
| Wobbled by more than 0.05° | 9 | 0 (at most 0.04°) |
| Holds, compared with the heaviest test block (4.9 N) | 1.96 times | 2.29 times |
| Holds, compared with the heaviest training block (5.4 N) | 1.8 times | 2.1 times |

## Alternatives

- 6 N: by simple physics it is enough, and it leaves 1 N below the safety limit. To use it,
  change one line in `params.yaml`: `heavy_carry_force: 6.0`.
- More than 7 N: refused at startup, because `max_squeeze_force` is 7.0. I did not want to
  raise a safety limit just to hide a simulator problem.

## Consequences

- 7 N sits exactly at the safety limit, so there is no reserve above it.
- One tipped block against none is too few to prove that 7 N is better. The wobble is the clearer
  sign: 9 of 24 runs against 0 of 24.
- I used only 8 different heavy blocks. The runs show that the result repeats. Other blocks could
  still behave differently: with 8 blocks and no failure, the true failure rate could be up to
  about 31 % (95 % confidence).
- The block that tipped at 6 N was stiff and weighed 0.471 kg. A heavier one (0.499 kg) held in the
  same run, so weight alone does not explain it. In the other two 6 N runs the same block stayed
  below 0.03°, so tipping depends on tiny differences between runs. I did not record its forces.
- It holds only for centred blocks, see below.
- Stiff light blocks are also carried with 7 N. Soft light blocks stay at 3 N.
- A soft heavy block is squeezed to the end of its 8 mm springs. A real soft object could be
  crushed.
- On a real arm, start with 6 N or less, measure the friction, and repeat the 2 N weight test first.

## When the block is not centred

In the runs above, the block always stood at exactly the same spot, so "24 of 24" only holds for
centred blocks. To see what happens otherwise, I moved 16 heavy blocks by up to 1 mm and turned
them by up to about 1° in a small, fast copy of the lift and swing (no camera, not the full
simulation):

| Setting | Tilted more than 1° | Tilted more than 10° | Largest tilt |
|---|---|---|---|
| 7 N, contact slip off | 16 of 16 | 15 of 16 | turned over |
| 6 N, contact slip `1e-5` | 12 of 16 | 6 of 16 | 15° |
| 7 N, contact slip `1e-5` | 12 of 16 | 6 of 16 | 15° |
| 7 N, contact slip `1e-5`, second grip 5.5 N | 14 of 16 | 6 of 16 | turned over |

The contact slip setting helps here too, but a stronger grip does not. The tilt starts when the
block leaves the table, at the second grip of 4.5 N, before the 6 or 7 N grip begins. Raising that
second grip made it worse. So a small placing error is still an unsolved problem, and it is the
first thing to test before trusting this on a real arm. In the full arena I tested the learned model
with moved blocks, but did not measure the tilt there.
