# Visual-Haptics VLA

I built a simulated robot arm that feels whether a block is soft or heavy, then sorts it by a
written instruction. **The trained model sorts 26 of 32 new blocks and never picked a wrong bin.**

![The trained model sorts blocks from a sentence, in simulation](media/demo.gif)

*The trained model sorts blocks from a sentence, in simulation.*

- Try it: [How to run](#how-to-run)
- See how the code fits together: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- See why I made each big choice: [docs/decisions/](docs/decisions/)

Everything here runs in simulation. I have not tried it on a real arm.

## Problem

All blocks look the same, so a picture alone can't tell which one is soft or heavy. Most
vision-language-action (VLA) models only look and never touch anything to find out.

## How it works

1. **Squeeze** the block with 2 N and watch through the camera. If the fingers close far, it is
   soft.
2. **Lift** it a little. If the camera sees it slip, it is heavy.
3. **Read** the instruction, for example "sort by stiffness - put soft blocks in the blue bin".
4. **Carry** the block to the right bin and drop it.

A scripted C++ expert shows these steps in Gazebo, and a small RT-1 style model learns them from
301 recordings. The model sends 5 commands per second. A C++ safety shield checks each one before
the arm moves, because a learned model can ask for something unsafe.

## Results

I tested the trained model on 32 blocks it had never seen, moved by up to 10 mm, once with the
safety shield and once without.

| | With shield | Without shield |
|---|---|---|
| Sorted into the right bin | **26 of 32 (81 %)** | **27 of 32 (84 %)** |
| Dropped into a wrong bin | 0 | 0 |

- **Light blocks:** 30 of 32 sorted, both tests together.
- **Heavy blocks:** 23 of 32. This is the weak spot. In all 11 failures the model carried the block
  with 3 or 4.5 N, where the expert uses 7 N.
- **Shield:** one block of difference is chance, so I can't say that it changes the success rate.
- **How sure:** 32 blocks are few. The true rate with the shield is somewhere between about 65 and
  91 % (95 % confidence).

### What made the model better

My earlier model did not know where in the picture a block was, and it barely used its robot
readings, because they were scaled too small.

| Inputs of the model | Sorted, with shield | Sorted, without | Sideways miss at the grasp |
|---|---|---|---|
| Before | 13 of 32 | 15 of 32 | 6 to 8 mm |
| **With picture positions and scaled readings** | **26 of 32** | **27 of 32** | **2 to 3 mm** |

I made a few smaller changes in the same training, so I can't say how much each one helped. All of
them are in [decision 007](docs/decisions/007-positions-as-network-inputs.md).

### What the expert taught me about grip

With the block in the centre, the scripted expert sorted all 24 heavy test runs (8 blocks, three
times each) and all 8 light blocks. Getting there took two fixes:

- **Heavy blocks tipped over.** The two rigid finger pads pushed the block against each other. A
  tiny contact slip lets them relax, as rubber would. See
  [decision 004](docs/decisions/004-contact-slip-for-rigid-pads.md).
- **6 N wobbled.** By simple physics it is enough, but 7 N was steadier in the simulator. See
  [decision 005](docs/decisions/005-heavy-grip-at-7-newtons.md).

### What did not work

I let the model drive while the expert wrote down the right next step (DAgger). After training on
those labels the model sorted only 3 of 32 blocks. The watching expert had fallen behind the model,
so its labels called the arm back. I removed this mode.

## What is still open

1. The model sometimes grips heavy blocks too weakly.
2. Nothing has run on a real arm. Friction, motor force and camera noise will differ there, see
   [the sim-to-real gap](docs/ARCHITECTURE.md#sim-to-real-gap).
3. Heavy blocks that are not centred tilt during the lift, see
   [decision 005](docs/decisions/005-heavy-grip-at-7-newtons.md).
4. A block that turns but stays in the grip is not noticed.

The limits of the code are listed in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#known-limits).

## How to run

You need Docker, VS Code and an NVIDIA graphics card. I trained and tested the model
inside this container on a GTX 1650 with 4 GB.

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

The recordings and the trained model are too big for this repository, so make your own:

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

## Tech stack

Ubuntu 24.04 (Docker) · ROS 2 Jazzy · Gazebo Harmonic · C++17 · Python 3.12 · PyTorch 2.5.1
(CUDA 12.1) · ONNX Runtime
