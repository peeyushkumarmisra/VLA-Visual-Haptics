# 003: A safety shield between the model and the arm

**Date:** the floor shield is from 13 Dec 2026 (step 5), the force rules from step 6. Written down
on 25 Dec 2026 from the step log, the README and the code.

## Context

A learned model can send unsafe commands, so it should never control the arm directly. It also runs
at only 5 Hz.

## Decision

The model only sends a wish, and a C++ shield checks it before anything moves. Between two wishes,
the grip force is checked again at 50 Hz.

- **Arm:** the shield limits how far a command may run ahead of the measured pose, then applies the
  joint limits, then the floor check. Less than 15 mm above the floor limit, a dive freezes base yaw
  too, so the fingers can't swipe sideways into the block. If the arm starts below the limit, only
  upward moves pass, so it can free itself.
- **Force:** never above 7 N. At most 0.3 N before the start width is measured, and at most 3 N on a
  block that felt soft and did not slip. At least 4.5 N once a block has slipped. No increase while
  the camera data is old.

The scripted expert passes the same joint, floor and force rules, so its demonstrations follow them.

## Alternatives

- **Let the model control the arm directly:** refused, for the reasons above.
- **Turn the force rules off:** possible with `--disable-shield`, to compare results. The floor and
  joint limits stay on.

## Consequences

- A test sends 80 episodes of hostile random commands, and the rules hold.
- The shield has only met the expert and random commands so far. No trained model exists yet.
- Three known gaps are still open:
  - If the start width is not measured within 2 s, the 0.3 N limit ends and the model may ask for up
    to 7 N.
  - The floor check looks at the end point of each step, not at the path. In 40,752 random steps
    near the floor, 268 dipped below the 24 mm limit on the way, at worst down to 11 mm above the
    table.
  - After a regrasp, the tracker can measure the start width again too early, from the block that
    already slipped.
