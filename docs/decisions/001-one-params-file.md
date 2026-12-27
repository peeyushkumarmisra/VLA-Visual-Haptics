# 001: One file holds every number

**Date:** 13 Dec 2026, moved to `params.yaml` on 18 Dec 2026

**In short:** every shared number lives in `params.yaml`. C++ and Python read the same file and
stop at startup if a value is missing or breaks the physics.

## Context

C++ and Python both need the same physics and control values. If a missing value is filled with a
default, the program keeps running and records a wrong dataset.

## Decision

I keep tunable and fixed values in `params.yaml`, and robot sizes in the URDF. A C++ loader and a
Python loader read the same file and apply the same force, mass and stiffness checks:

- No default values. A missing key stops the program at startup.
- No loose types. Duplicate keys are refused, and so is 2.7 where a whole number is needed.
- Physics is checked too. At the 2 N probe force, light blocks must hold and heavy blocks must
  slip. Otherwise the robot could never tell them apart.
- Text becomes an enum once, at startup, so a typo can't travel further.

## Alternatives

- Default values in the code: refused, because a forgotten key would go unnoticed.
- `assert` for the checks: refused, because `python -O` removes every assert. The project uses
  its own `invariant()`.
- A library to read the file in C++: refused. My own small reader adds no dependency and is
  stricter.

## Consequences

- One changed line reaches the controller, the safety shield, the simulation and the training code.
- After a change, run `cb` again and restart the launch.
- Bad combinations fail at startup. For example, a friction of 0.86 is refused, because heavy
  blocks might not slip in the 2 N weight test. A friction of 0.70 is refused, because the 4.5 N
  second grip would hold the heaviest block with too little margin.
- There are two loaders to maintain. Some limits, such as `cmd_timeout` and `metrics_max_age`, are
  checked only by the C++ one, so Python alone would accept a wrong value.
- `contact_slip` is read only by the Python loader, because only the block spawner uses it.
- Update rates in `controllers.yaml` and sizes in the xacro files are still outside `params.yaml`.
