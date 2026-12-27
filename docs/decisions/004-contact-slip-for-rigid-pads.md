# 004: A tiny contact slip for the rigid pads

**Date:** 25 Dec 2026

**In short:** heavy blocks tipped because two rigid pads pushed them against each other. A
contact slip of `0.00001` lets the pads relax, and the tipping stopped at 7 N.

## Context

Heavy blocks suddenly tipped over in the middle of the swing, although the grip force never dropped
and friction could hold about twice their weight. At 6 N, 4 of 8 recorded heavy blocks fell over.

I recorded the forces inside the physics solver, and they showed the likely cause. The two pads are
perfectly rigid, so they push the block against each other, front to back. During the carry this
hidden push rose to 96 to 98 % of the friction limit in that direction (95th percentile), so almost
nothing was left there to stop the block from turning. All 8 recorded blocks had this push, but
only 4 tipped, so it also takes a small disturbance.

A real contact could not do this either. The simulator limits friction separately in each
direction. In 26 to 35 % of the simulation steps, the total friction was more than a real contact
could give.

## Decision

The block's surface gets a contact slip of `0.00001` m/s per newton (`contact_slip` in
`params.yaml`, used as `slip1` and `slip2` in the block's SDF). It lets the pads creep by a
fraction of a millimetre, so the push relaxes. It stands in for the give of real rubber pads.

## Alternatives

Without the slip, 6 N sorted 21 of 24 heavy blocks, and at least 11 of the 24 tipped or were lost.
A tipped block (more than 10° in the grip) can still fall into the right bin by luck.

I ran all of these on the 8 heavy test blocks in the full simulation, without the slip:

| Tried | Result |
|---|---|
| Only more force (7 N, two runs) | 15 of 16 sorted, but at least 3 tipped or lost, all stiff |
| Grip 5 mm lower (7 N) | 8 of 8 sorted, but blocks tilted by up to 2.4° |
| Slower swing (4.5 s, at 6 N) | 6 of 8 sorted |
| At most 4 contact points (7 N) | 3 of 8 sorted |
| Another contact solver (PGS) | 0 of 8, the arm could not lift the block |
| Bullet contact detection | about 14 times slower than real time, stopped |

Ten times more slip front to back (`0.0001`) also held 16 of 16 blocks at 6 N, but they wobbled a
little more (up to 0.44°).

## Consequences

- The hidden push fell from about 97 % to under 30 % of the limit (95th percentile), and only 1 to
  3 % of the steps are still above what a real contact allows.
- With the slip, a heavy block tipped in 1 of 24 runs at 6 N and in 0 of 24 at 7 N (8 different
  blocks, three runs each).
- The 2 N weight test still works: every heavy block slipped and no light block did.
- It works for centred blocks. Misplaced blocks still tilt, see
  [005](005-heavy-grip-at-7-newtons.md).
- I chose the value by testing and have not measured real pads. Setting it to `0.0` brings the
  tipping back.
