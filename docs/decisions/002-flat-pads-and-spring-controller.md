# 002: Flat finger pads, and a controller as the block's spring

**Date:** 13 Dec 2026. Written down on 25 Dec 2026 from the step log.

## Context

The robot measures softness by squeezing with a known force and watching how far the fingers close.
Two things in the standard setup disturbed the simulated contact:

- The inner corner of the finger mesh made the contact unpredictable.
- A spring written directly in SDF gets biased by the DART physics engine.

## Decision

- **Flat pads:** a simple box (45 x 29 mm, 4 mm thick) replaces the finger mesh for contact. The
  mesh is still what you see.
- **Equal fingers:** both fingers have the same damping (0.1) and the same mass (0.02 kg). With this
  mass, the solver's damping changes the contact force by only 0.5 % at a 1 ms step.
- **The spring is a controller:** each side plate of the block slides up to 8 mm, and a Gazebo joint
  controller pushes it back with the block's stiffness and critical damping.

## Alternatives

- **Keep the finger mesh for contact:** refused because of its inner corner.
- **Keep the stock finger damping (0.1 and 0.7):** refused, because the gripper closes unevenly.
- **Use the spring in SDF:** refused because of the DART bias.
- **Weld the plates of the stiffest blocks:** decided in step 2, because a very stiff spring would
  be unstable at 1 ms. The block model still supports it (`rigid`), but the arena doesn't use it
  today. Every block gets a spring.

## Consequences

- Soft and stiff are easy to separate. In 160 recorded episodes with 48 different blocks, the 2 N
  squeeze gave a strain of 0.120 to 0.154 on soft blocks and 0.008 to 0.022 on stiff blocks. The
  limit between them is 0.06.
- Stiff blocks up to 3896 N/m ran with the spring in those episodes. Training goes up to 5000 N/m,
  which has not been recorded in the arena yet.
- Flat, rigid pads have a side effect: they can push against each other through the block. That is
  the likely reason why heavy blocks tipped, see [004](004-contact-slip-for-rigid-pads.md).
- Real pads are rubber and deform, and a real soft object is not a linear spring. This is one of the
  gaps between the simulation and a real robot.
