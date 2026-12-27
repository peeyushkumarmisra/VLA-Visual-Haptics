# 003: A safety shield between the model and the arm

**Date:** 13 Dec 2026

**In short:** the model only asks. A C++ shield checks every arm step and every grip force before
anything moves.

## Context

A learned model can send unsafe commands, so I don't let it control the arm directly. It also runs
at only 5 Hz.

## Decision

The model only sends a wish, and a C++ shield checks it before anything moves. Between two wishes,
the grip force is checked again at 50 Hz.

- Arm: the shield limits how far a command may run ahead of the measured pose, then applies the
  joint limits, then the floor check. Less than 15 mm above the floor limit, a dive freezes base
  yaw too, so the fingers can't swipe sideways into the block. If the arm starts below the limit,
  only upward moves pass, so it can free itself.
- Force: never above 7 N. At most 0.3 N before the start width is measured, and at most 3 N on
  a block that felt soft and did not slip. At least 4.5 N once a block has slipped. No increase
  above 0.3 N without a fresh, valid picture, except during the carry.

The scripted expert passes the same joint, floor and force rules, so its demonstrations follow
them.

## Alternatives

- Let the model control the arm directly: refused, for the reasons above.
- Turn the force rules off: possible with `--disable-shield`, to compare results. The floor and
  joint limits stay on.

## Consequences

- A test sends 80 episodes of hostile random commands, and the rules hold.
- With the trained model, 26 of 32 blocks were sorted with the force rules on and 27 of 32 with
  them off, so I see no clear effect on success.
- I know of three open gaps:
  - If the start width is not measured within 2 s, the 0.3 N limit ends and the model may ask for
    up to 7 N.
  - The floor check looks at the end point of each step, not at the path. In my test of 40,752
    random steps near the floor, 268 dipped below the 24 mm limit on the way, at worst down to 11
    mm above the table.
  - After a regrasp, the tracker can measure the start width again too early, from the block that
    already slipped.
