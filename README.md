# Visual-Haptics VLA

> **Status:** 🚧 Work in progress

**Goal:** A small robot arm that feels if a block is soft or heavy, then sorts it by a written
instruction.

## Problem

All blocks look the same, so a camera picture alone can't tell which one is soft or heavy. Most
vision-language-action (VLA) models only look; they never use touch to find out. A learned model can
also send unsafe commands, so it should never control the arm directly.

## Planned approach

- **Touch through the camera:** squeeze with a known force and watch the fingers move closer (soft),
  then lift a little and watch the block slip (heavy).
- **Learn from an expert:** a scripted C++ expert records demonstrations in Gazebo, and a small
  RT-1 style model learns from them.
- **Check every command:** the model runs at 5 Hz. A C++ safety shield checks its commands at 50 Hz
  before the arm moves.
- **Write every value once:** tunable and fixed numeric values live in `params.yaml`, robot sizes in
  the URDF.

## Roadmap

- [x] Step 0: Docker environment with ROS 2, Gazebo and CUDA
- [x] Step 1: Shared `params.yaml` config and Python checks
- [x] Step 2: Robot and block models
- [x] Step 3: ROS 2 messages and service
- [x] Step 4: C++ config loader and checks
- [x] Step 5: C++ kinematics and floor shield
- [x] Step 6: Haptic tracker and force shield
- [x] Step 7: Scripted expert, tested on a mock robot
- [x] Step 8: 1 kHz gripper controller and 50 Hz executor node
- [x] Step 9: Camera stitching and marker detection
- [x] Step 10: Gazebo arena, episode supervisor and dataset recording
- [x] Step 11: Model, action tokens and physics loss
- [x] Step 12: Training on 4 GB, ONNX export and closed-loop tests

## Tech stack

Ubuntu 24.04 (Docker) · ROS 2 Jazzy · Gazebo Harmonic · C++17 · Python 3.12 · PyTorch 2.5.1
(CUDA 12.1) · ONNX Runtime

## How to run

Open the folder in VS Code and click **Reopen in Container**. Then, in the VS Code terminal:

```bash
python3 .devcontainer/verify_env.py                  # check the container
cb                                                   # build every ROS package
colcon test && colcon test-result --verbose          # ROS package tests
PYTHONPATH=src/vh_vla python3 src/vh_vla/test/test_contracts.py  # config tests
```
