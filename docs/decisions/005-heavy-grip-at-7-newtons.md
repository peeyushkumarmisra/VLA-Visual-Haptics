# 005: Carry heavy blocks with 7 N

**Date:** 25 Dec 2026

## Context

With the contact slip in place ([004](004-contact-slip-for-rigid-pads.md)), the grip force had to be
chosen again. Simple physics says that 6 N is enough. Two pads with a friction of 0.8 hold 2 x 0.8 x
6 N = 9.6 N, and the heaviest test block weighs 4.9 N. That is about twice the weight.

The simulation still showed a small difference between 6 N and 7 N.

## Decision

`heavy_carry_force` is 7.0 N, together with `contact_slip`. It is the best result we measured.

| 24 runs each: 8 heavy, centred blocks, three times, with the slip | 6 N | 7 N |
|---|---|---|
| Sorted into the right bin | 24 | 24 |
| Tipped in the grip | 1 (by 60°) | 0 |
| Wobbled by more than 0.05° | 9 | 0 |
| Holds, compared with the heaviest test block | 1.96 times | 2.29 times |

## Alternatives

- **6 N:** by simple physics it is enough, and it leaves 1 N below the safety limit. To use it,
  change one line in `params.yaml`: `heavy_carry_force: 6.0`.
- **More than 7 N:** refused at startup, because `max_squeeze_force` is 7.0. Raising the safety
  limit just to hide a simulator problem would be wrong.

## Consequences

- 7 N sits exactly at the safety limit, so there is no reserve above it.
- One tipped block against none is too few to prove that 7 N is better. The wobble is the clearer
  sign: 9 of 24 runs against 0 of 24.
- Only 8 different heavy blocks were used. The runs show that the result repeats, not that it holds
  for every block.
- The block that tipped at 6 N was stiff and weighed 0.471 kg. A heavier one (0.499 kg) held in the
  same run, so weight alone does not explain it. In the other two 6 N runs the same block
  stayed below 0.03°, so tipping depends on tiny differences between runs. Its forces were not
  recorded.
- **It holds only for centred blocks.** The arena always spawns the block at the same spot. In a
  reduced copy of the lift and swing (no camera, not the full simulation), 16 blocks were misplaced
  by up to 1 mm and about 1°. With the slip, 12 tilted by more than 1° and 6 by more than 10° (15°
  at most), and none dropped. The numbers were the same at 6 N and 7 N, because the tilt happens as
  the block leaves the table, still held with the 4.5 N regrasp force. Without the slip, at 7 N, all
  16 tilted and 15 passed 10°.
- Stiff light blocks are also carried with 7 N. Soft light blocks stay at 3 N.
- A soft heavy block is squeezed to the end of its 8 mm springs. A real soft object could be
  crushed.
- On a real arm, start with 6 N, measure the friction, and repeat the 2 N weight test first.
