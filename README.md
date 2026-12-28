# Visual-Haptics VLA

A vision-language-action (VLA) model that handles an object to sense how soft and heavy it is, then
sorts it from a written instruction. It uses two cameras and the arm's own joint
and force readings, with no tactile sensor. On blocks it had never seen, it sorts 81% correctly.

Built by Piyush Mishra. Building robots? [Message me on LinkedIn](https://www.linkedin.com/in/pkm29).

[![CI](https://github.com/peeyushkumarmisra/VLA-Visual-Haptics/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/peeyushkumarmisra/VLA-Visual-Haptics/actions/workflows/ci.yml) ![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2-Jazzy-14432F) ![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-14432F) ![C++17](https://img.shields.io/badge/C%2B%2B-17-B5532A) ![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5-B5532A) [![MIT licence](https://img.shields.io/badge/licence-MIT-E3B94A)](LICENSE)

![The trained model sorting blocks from a sentence](media/demo.gif)

*The trained model sorting blocks from a sentence.*

[How the code fits together](docs/ARCHITECTURE.md) · [Design decisions](docs/decisions) · [Run it](#how-to-run)

## The tripwire

A C++ shield sits between the model and the arm. It checks every step and every squeeze, and caps the grip on anything that felt soft and hasn't slipped.

[![Tripwire 2 of 5. AI proposes, physics checks, robot acts, sensors report. This project asks: Is this grip safe for this object?](media/tripwire.png)](https://github.com/peeyushkumarmisra)

One of five projects that guard the same loop: [Packing](https://github.com/peeyushkumarmisra/Physics-Aware-VLM-Packing) · **VLA** · [Ten controllers](https://github.com/peeyushkumarmisra/Fault-Tolerant-Controllers-Broken-Elbow) · [Navigation](https://github.com/peeyushkumarmisra/Autonomous-Navigation-Security) · [Dissertation](https://github.com/peeyushkumarmisra/Physics-Informed-Manipulator-IDS)

## Results (Gazebo)

- **81% success on 32 blocks it had never seen** (26 of 32), and **zero drops in a wrong bin**
- **Twice the success rate of my earlier model** (13 of 32), after I redesigned its inputs
- Grasp error down from between 6 and 8 mm to between 2 and 3 mm
- Runs at 5 commands a second, with the model answering in 18 ms or less in 95% of steps
- Trained and tested on a 4 GB GTX 1650

## The problem

Two packages can look identical and still need different handling. Most VLA models only look at a
scene, so they have no way to tell a soft object from a stiff one, or a light one from a heavy one.
This one finds out by touching the object and watching what happens.

## How it works

1. **Squeeze.** The gripper closes with 2 N. How far the fingers travel, seen by the camera, shows
   the softness.
2. **Lift.** A short lift follows. If the camera sees the block slip, it is heavy.
3. **Read.** The model takes an instruction such as "sort by stiffness - put soft blocks in the blue
   bin".
4. **Carry.** It moves the block to the right bin and releases it.

The policy is a compact RT-1 style model, trained on 301 demonstrations from a scripted C++ expert.
It reads two camera views in one picture and the state of the robot. A learned model can ask for
something unsafe, so every arm step and every squeeze passes a C++ safety shield first. A custom
`ros2_control` plugin then runs the gripper at 1 kHz.

## Engineering decisions

**Fix the inputs before growing the network.** My earlier model understood the task but closed beside
the block. Measurements cleared the labels, the arm and the timing, which left the inputs. I gave
each picture token its position and rescaled the robot readings
([decision 007](docs/decisions/007-positions-as-network-inputs.md)):

| Model inputs | Sorted, shield on | Sorted, shield off | Sideways miss at the grasp |
|---|---:|---:|---:|
| Before | 13 of 32 | 15 of 32 | 6 to 8 mm |
| **Positions and scaled readings** | **26 of 32 (81%)** | **27 of 32 (84%)** | **2 to 3 mm** |

**Trace a falling block to the solver.** Heavy blocks tipped in mid-swing with enough grip on paper.
The contact forces showed two rigid pads pushing against each other through the block. A tiny contact
slip lets them relax, as rubber would ([decision 004](docs/decisions/004-contact-slip-for-rigid-pads.md)).
With that and a 7 N grip, the expert sorted all 24 heavy runs and all 8 light blocks from the centre
position ([decision 005](docs/decisions/005-heavy-grip-at-7-newtons.md)).

**Drop what doesn't pay.** One round of DAgger, where the expert labels the model's own runs, took
success down to 3 of 32, because the watching expert lagged behind the model. I removed it.

## How to run

You need Docker, VS Code and an NVIDIA graphics card. I trained and tested the model
inside this container on a 4 GB GTX 1650.

### 1. Build and test

Open the folder in VS Code and click **Reopen in Container**. Then, in the VS Code terminal:

```bash
python3 .devcontainer/verify_env.py                  # check the container
cb                                                   # build every ROS package
colcon test && colcon test-result --verbose          # ROS package tests
PYTHONPATH=src/vh_vla python3 src/vh_vla/test/test_contracts.py  # config tests
```

### 2. Start the arena

Leave it running. Every command below that places blocks needs it:

```bash
ros2 launch vh_vla sim_arena.launch.py gui:=true     # arena, robot, cameras and control
```

### 3. Watch the scripted expert

In a second terminal:

```bash
ros2 run vh_vla arena_supervisor.py --mode expert --split eval --episodes-per-cell 1 \
    --out-dir /workspace/data                        # 16 blocks, one of each kind and instruction
```

The block is moved by up to 10 mm. Add `--no-variation` to keep it in the centre, as in my expert
tests.

### 4. Record, train and export

The recordings and the trained weights are too large for the repository. These commands generate
them:

```bash
ros2 run vh_vla arena_supervisor.py --mode expert --split train --out-dir /workspace/data/varied
ros2 run vh_vla audit_dataset.py --split-dir /workspace/data/varied/train --write-limits
python3 -m vh_vla.ml.tokenizer_and_data              # prompt embeddings
python3 -m vh_vla.ml.train --train-dir /workspace/data/varied/train --run-name position_run
python3 -m vh_vla.ml.export_onnx --run-dir /workspace/data/runs/position_run
```

### 5. Test the model

The policy client keeps running, so it needs its own terminal:

```bash
# terminal 2
ros2 run vh_vla onnx_policy_client.py --run-dir /workspace/data/runs/position_run
# terminal 3
ros2 run vh_vla arena_supervisor.py --mode policy --split eval --episodes-per-cell 2 \
    --out-dir /workspace/data/position_run/shield_on
```

For the test without the shield, add `--disable-shield` and use another `--out-dir`. Finished
episodes in the same folder are skipped.

To change a grip force, a limit or a speed, edit `params.yaml` and build again. The values worth
trying are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#values-to-tune).

## Scope

- Everything runs in Gazebo. The [sim-to-real gap](docs/ARCHITECTURE.md#sim-to-real-gap) section lists
  what I expect to differ on hardware, and the order in which I would test it.
- The evaluation covers 32 blocks, moved by up to 10 mm. The 95% confidence range for the 81% is
  about 65 to 91%. The one-block difference with the shield off is within chance.
- By weight, 30 of 32 light and 23 of 32 heavy blocks were sorted, both tests together. In all 11
  failures the model carried the block with 3 or 4.5 N, where the expert uses 7 N.
- Heavy blocks away from the centre can tilt during the lift, and a block that turns inside the grip
  goes unnoticed.
- The input changes were trained together with a few smaller ones, so their separate effects are not
  measured.

The limits of the code are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#known-limits).

## Built with

Ubuntu 24.04 (Docker) · ROS 2 Jazzy · Gazebo Harmonic · C++17 · Python 3.12 · PyTorch 2.5.1
(CUDA 12.1) · ONNX Runtime

Released under the [MIT licence](LICENSE).
