# Visual-Haptics VLA

> **Status:** ✅ Scripted expert and learned model finished and measured in simulation · 🚧 Not tried
> on a real arm

**Goal:** A small robot arm that feels if a block is soft or heavy, then sorts it by a written
instruction.

![The arm squeezes a block, lifts it a little, grips it again and drops it in the blue bin](media/demo.gif)

*The scripted expert sorting a soft, heavy block in Gazebo. The captions show what it decides at
each step.*

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (modules, calls, data flow) and
[docs/decisions/](docs/decisions/) (why each big choice was made).

## Problem

All blocks look the same, so a camera picture alone can't tell which one is soft or heavy. Most
vision-language-action (VLA) models only look; they never use touch to find out. A learned model can
also send unsafe commands, so it should never control the arm directly.

## Approach

- **Touch through the camera:** squeeze with a known force and watch the fingers move closer (soft),
  then lift a little and watch the block slip (heavy).
- **Learn from an expert:** a scripted C++ expert records demonstrations in Gazebo, and a small
  RT-1 style model learns from them.
- **Check every command:** the model runs at 5 Hz. A C++ safety shield checks each arm step before
  it is sent, and the grip force at 50 Hz.
- **Write every value once:** tunable and fixed numeric values live in `params.yaml`, robot sizes in
  the URDF, and block sizes in the block's SDF.

## Results

Everything here was measured **in simulation**, on the evaluation blocks. The recordings and the
trained models are too big for this repository, so only the code and the numbers are here.

### The learned model

The model sees two cameras and the robot's own readings, gets a written instruction and drives the
arm by itself. It was trained on 301 recordings of the expert and tested on 32 blocks it had never
seen, moved by up to 10 mm. Every block was tried once with and once without the safety shield.

| Model | Sorted, with shield | Sorted, without shield | Typical sideways miss at the grasp |
|---|---|---|---|
| Before 27 Dec: no picture positions, readings scaled too small | 13 of 32 | 15 of 32 | 6 to 8 mm |
| **Now** | **26 of 32 (81 %)** | **27 of 32 (84 %)** | **2 to 3 mm** |

| Block (now, both tests together) | Sorted |
|---|---|
| Light | 30 of 32 |
| Heavy | 23 of 32 |

How to read this:

- **No block went into a wrong bin.** All 11 failures dropped the block or ran out of time.
- **The grip force is the weak spot.** In the failed runs, the model carried the block with 3 to
  4.5 N, or dropped to that on the way, where the expert uses 7 N.
- **The shield did not change the success rate.** A difference of one block is chance. The shield is
  there to stop unsafe commands, not to sort better.
- **32 blocks are few.** The true success rate with the shield could be anywhere from about 65 to
  91 % (95 % confidence).
- **Four things changed together**, so the gain can't be split between them. They are listed in
  [decision 007](docs/decisions/007-positions-and-corrections.md).

### Sorting with the scripted expert

With the values now in `params.yaml` (7 N grip and the contact slip setting), 8 heavy blocks were
sorted in three runs each. **All 24 runs ended in the right bin**, and no block tilted more than
0.04° in the grip. All 8 light blocks were sorted too.

| Grip for heavy blocks | Contact slip | Runs with heavy blocks | Right bin | Tipped or lost |
|---|---|---|---|---|
| 6 N (the first version) | off | 24 (24 blocks, once each) | 21 | at least 11 |
| 7 N | off | 16 (8 blocks, twice) | 15 | at least 3 |
| 6 N | `1e-5` | 24 (8 blocks, three times) | 24 | 1 |
| **7 N (now)** | **`1e-5`** | **24 (8 blocks, three times)** | **24** | **0** |

*Tipped* means turned by more than 10° in the grip, *lost* means the fingers closed on nothing. Such
a block can still fall into the right bin by luck, so the last two columns do not have to add up.
"At least" means that the tilt was not recorded in every run. Light blocks were sorted in every run
that had them.

### What the robot feels

These numbers come from 160 recorded episodes with 48 different blocks, half of them heavy. The
robot judged the weight correctly in all 160.

| Test | Measured | Decision line in `params.yaml` |
|---|---|---|
| Squeeze a soft block with 2 N | gap closes by 12 to 15 % | `soft_eps_threshold: 0.06` (6 %) |
| Squeeze a stiff block with 2 N | gap closes by 1 to 2 % | same line |
| Lift a light block a little | moves at most 2.1 px in the picture | `slip_threshold: 6.0` px |
| Lift a heavy block a little | slips past 6 px every time | same line |

### Why heavy blocks tipped over

The first version sometimes lost a heavy block in the middle of the swing. A stronger grip helped,
but did not explain it: 6 N should hold about twice the weight. So the forces inside the simulator's
contact solver were recorded.

- **The grip was never too weak.** The squeeze stayed constant and the solver never failed.
- **The two finger pads were pushing the block against each other.** Both pads are perfectly rigid
  in the simulator, so they built up a hidden forward-backward push. During the carry it rose to 96
  to 98 % of the friction limit in that direction (95th percentile). The likely reading is that too
  little friction was left to stop the block from turning, so a small disturbance tipped it. All 8
  recorded blocks had this push, but only 4 tipped.
- **Part of this is impossible on a real robot.** The simulator limits friction separately in each
  direction. In 26 to 35 % of the time steps it used more friction in total than real friction
  allows.
- **The fix lets the pads relax.** `contact_slip: 0.00001` allows a very small sliding speed for
  each newton of friction, as a rubber pad would. The hidden push fell to under 30 % of the limit,
  and the impossible time steps to 1 to 3 %.

So this setting makes the simulation *more* realistic. Its exact value was found by testing in the
simulator, not measured on real pads.

### 6 N or 7 N

**The files use 7 N**, because it gave the steadiest grip in simulation.

| | 6 N | 7 N |
|---|---|---|
| Weight it can hold, 2 × 0.8 × force | 9.6 N | 11.2 N |
| Safety factor, heaviest evaluation block (4.9 N) | 2.0 | 2.3 |
| Safety factor, heaviest training block (5.4 N) | 1.8 | 2.1 |
| Runs where a heavy block tipped, with contact slip | 1 of 24 | 0 of 24 |
| Runs where it tilted more than 0.05° | 9 of 24 | 0 of 24 |
| Room below the 7 N safety limit | 1 N | none |

How to read this:

- **By simple physics 6 N is enough.** It already holds about twice the weight. The extra newton
  covers what is left of the simulator problem; the blocks do not need it.
- **7 N is steadier in the simulator.** The wobble shows this clearly. One tipped block against zero
  is too few to prove it alone.
- **7 N has a price.** It is exactly the safety limit `max_squeeze_force`. The soft evaluation
  blocks are already squeezed to their 8 mm end stop at the second grip of 4.5 N, so a real soft
  object could be damaged.
- **On a real arm, start at 6 N or lower.** The reason for 7 N is in the simulator.

The one block that tipped at 6 N was stiff, 0.471 kg, and turned by 60° in the second half of the
swing. In the other two 6 N runs the same block stayed below 0.03°. So tipping depends on tiny
differences between runs, not on that block. Its forces were not recorded, so the exact cause is
unknown.

### What was changed and what was not

| Before | Change | Effect |
|---|---|---|
| The code did not build | Three build errors fixed (gripper controller, camera node, `vh_vla` CMake) | All 5 packages build |
| Rigid pads pushed against each other | `contact_slip: 0.00001` on the block surface | Far less tipping at 6 N: at least 11 of 24 runs before, 1 of 24 after |
| Heavy grip of 6 N | `heavy_carry_force: 7.0` | Steadier in simulation, no room to the limit |
| A block dropped in the swing could still count as a success | Checked during the carry, reported as `GRIP_LOST` | Results are stricter |
| A silent policy blocked the run forever | The episode fails after 10 s, then the next one starts | Counted as a failure |
| An old "done" message could end the next episode | Old messages are ignored | No false failures |
| One broken episode could stop a run | It is saved as failed; three in a row stop the run | Every failure stays visible |
| Expert and policy results shared one folder | Policy results go to `<split>_policy` | They never mix |
| Pixel values were scaled twice before training | Scaled once, with a test | Input range 4.4 instead of 0.017 |

**Not changed:** friction 0.8, block masses and stiffness, the 2 N weight test, the thresholds, the
swing time, and how the gripper controller works (only its build error was fixed).

### Tried and not used

| Tried | Result | Why not |
|---|---|---|
| At most 4 contact points, at 7 N | 5 of 8 heavy blocks lost from the grip | Worse |
| PGS contact solver, at 7 N | 0 of 8, the arm can't lift the block | Friction too weak |
| Bullet contact detection | 0.07 × real time | Too slow |
| Grip 5 mm lower (`grasp_z: 0.030`), at 7 N | 8 of 8 sorted, but tilts up to 2.4° | Hides the problem |
| Slower swing (4.5 s) at 6 N | 6 of 8 sorted | No clear improvement |
| 10 × more slip, front to back only, at 6 N | 16 of 16 sorted, at most 0.44° tilt | Promising, but it wobbles more often, and it is only tuned in simulation |

The first five were tested without the contact slip setting.

## Which numbers to change

All of these are in [`params.yaml`](params.yaml). After a change, run `cb` again (the build command
from [How to run](#how-to-run)) and restart the launch. The loader refuses values that break the
physics, and says why.

| Name | Now | Try | Allowed | What happens |
|---|---|---|---|---|
| `heavy_carry_force` | `7.0` N | `6.0` | above `regrasp_force`, up to `max_squeeze_force` | Less squeeze and more room to the limit, but a rare tipped block in simulation |
| `max_squeeze_force` | `7.0` N | `8.0` | from `heavy_carry_force` up to 10.0 | Raises the safety limit. Needed before the grip can go above 7 N |
| `contact_slip` | `0.00001` | `0.0` | 0 or more | `0.0` brings the tipping back. With `0.0001`, 1 of 16 blocks fell at 6 N in a small, fast copy of the lift and swing |
| `probe_force` | `2.0` N | `1.8` | 1.74 to 2.05 | Changes the weight test. Below it, light blocks may slip. Above it, raise `soft_probe_max_force` too, up to 2.13 |
| `regrasp_force` | `4.5` N | `5.0` | 4.22 up to below `heavy_carry_force` | Second grip after a slip. In the [small test](#when-the-block-is-not-centred), 5.5 made tilting worse |
| `soft_carry_force` | `3.0` N | `2.5` | above 2.05, below `regrasp_force` | Gentler carry for soft, light blocks |
| `soft_eps_threshold` | `0.06` | `0.04` | useful from 0.035 to 0.095 | Lower: more blocks count as soft. The range is calculated for the training blocks |
| `slip_threshold` | `5.5` px | `4.0` | useful above 2.1 | Lower: more blocks count as heavy |
| `swing_to_bin_duration` | `2.5` s | `4.0` | keep above 0, not checked | Slower swing. Did not cure the tipping |
| `policy_action_timeout` | `10.0` s | `5.0` | above 0 | How long a silent policy may block an episode |

For example, to go back to 6 N, change only this line:

```yaml
heavy_carry_force: 6.0 # N, heavy or stiff blocks
```

`friction_mu`, the masses and the arena sizes are under `fixed`, because they describe the simulated
world and must match the URDF and SDF files. They are not knobs for a better score.

## Sim-to-real gap

The result above is a simulation result. This is where a real arm would most likely differ, with the
biggest risks first.

| In the simulator | On a real arm | What it could do |
|---|---|---|
| Friction is always 0.8. This value is assumed, not measured | Depends on material, dust, wear and pressure | The weight test only works for friction of about 0.59 to 0.98. Outside that, light blocks slip or heavy ones don't. `params.yaml` accepts only 0.75 to 0.85, to keep a margin here and at the second grip |
| The block is moved by at most 10 mm and always faces the arm | A few centimetres off and at any angle | The block tilts while it is lifted. See the test below |
| Rigid, flat pads that touch at points | Rubber that bends and touches over an area | A real pad [resists turning better](https://roam.me.columbia.edu/sites/default/files/content/papers/haptics07_contact.pdf), so tipping should be rarer |
| Two fingers with perfect force control at 1 kHz | One motor moves both fingers through gears, with backlash and friction | 2 N at the motor is not 2 N at the pad. The force has to be calibrated |
| Friction starts and slides with the same value | Often sticks first, then slides more easily | The first slip can be sudden and larger |
| A little picture noise, constant light, exact cameras | Shadows, blur, reflections, cameras that move a little | A 5.5 px threshold can be crossed by camera noise alone |
| Blocks are perfect springs with 8 mm of travel | Foam and rubber react slowly and not evenly | The measured softness depends on squeeze time |
| The arm follows its path almost perfectly | It bends and lags with 0.5 kg at the tip | OpenManipulator-X is [rated for 0.5 kg](https://emanual.robotis.com/docs/en/platform/openmanipulator_x/specification/), and training blocks go up to 0.55 kg |

### When the block is not centred

In the expert tests above, the block always stood at exactly the same spot, so "24 of 24" only holds
for centred blocks. To see what happens otherwise, 16 heavy blocks were moved by up to 1 mm and
turned by up to about 1° in a small, fast copy of the lift and swing:

| Setting | Tilted more than 1° | Tilted more than 10° | Largest tilt |
|---|---|---|---|
| 7 N, contact slip off | 16 of 16 | 15 of 16 | turned over |
| 6 N, contact slip `1e-5` | 12 of 16 | 6 of 16 | 15° |
| 7 N, contact slip `1e-5` | 12 of 16 | 6 of 16 | 15° |
| 7 N, contact slip `1e-5`, second grip 5.5 N | 14 of 16 | 6 of 16 | turned over |

The contact slip setting helps here too, but **a stronger grip does not**. The tilt starts when the
block leaves the table, at the second grip of 4.5 N, before the 6 or 7 N grip begins. Raising that
second grip made it worse. So a small placing error is still an unsolved problem, and it is the
first thing to test before trusting this on a real arm.

Before trying this on a real arm:

1. Measure the friction between the pads and the blocks.
2. Calibrate motor current against the real force at the pads.
3. Repeat the 2 N weight test alone, without carrying anything.
4. Start with a 6 N grip or less, and blocks under 0.5 kg.
5. Repeat every test with the block moved and turned a little.

## Not proven yet

- **Learning from its own mistakes.** In `dagger` mode the model drives and the expert writes down
  the right next step. In the first try, the expert fell behind the model and told it to go back
  while it was already carrying the block. A model trained on those labels sorted only 3 of 32
  blocks, so this mode must be repaired before it is used again.
- **Holding heavy blocks.** The model sometimes picks a grip that is too weak for the swing.
- **Blocks that are not centred.** They tilt during the lift in the small copy. In the full arena the
  learned model was tested with moved blocks, but the tilt was not measured there.
- **A block that turns but stays in the grip** is not noticed. `GRIP_LOST` only sees a block that
  leaves the fingers.
- **Few different blocks.** The final setting was tested on 8 heavy blocks, three times each. That
  shows the result repeats. With 8 different blocks and no failure, the true failure rate could
  still be up to about 31 % (95 % confidence).
- **Open code findings** are listed at the end of [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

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
- [x] Step 12: Code for training on 4 GB, ONNX export and the closed-loop policy client
- [x] Expert measured in Gazebo, heavy blocks no longer tip in the test runs
- [x] Record 301 varied episodes and train the first model on them
- [x] First closed-loop tests with and without the shield: 13 and 15 of 32 blocks
- [x] Second model with picture positions and scaled readings: 26 and 27 of 32 blocks
- [ ] Stronger grip for heavy blocks
- [ ] Repair the `dagger` mode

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

Start the arena first, and leave it running. It is needed for every command below that places
blocks:

```bash
ros2 launch vh_vla sim_arena.launch.py gui:=true     # arena, robot, cameras and control
```

Run the scripted expert in a second terminal:

```bash
ros2 run vh_vla arena_supervisor.py --mode expert --split eval --episodes-per-cell 1 \
    --out-dir /workspace/data                        # 16 blocks, one of each kind and instruction
```

Record the training data, then train and export the model:

```bash
ros2 run vh_vla arena_supervisor.py --mode expert --split train --out-dir /workspace/data/varied
ros2 run vh_vla audit_dataset.py --split-dir /workspace/data/varied/train --write-limits
python3 -m vh_vla.ml.tokenizer_and_data              # prompt embeddings
python3 -m vh_vla.ml.train --train-dir /workspace/data/varied/train --run-name position_run
python3 -m vh_vla.ml.export_onnx --run-dir /workspace/data/runs/position_run
```

Test the model. The policy client keeps running, so it needs its own terminal:

```bash
# terminal 2
ros2 run vh_vla onnx_policy_client.py --run-dir /workspace/data/runs/position_run
# terminal 3
ros2 run vh_vla arena_supervisor.py --mode policy --split eval --episodes-per-cell 2 \
    --out-dir /workspace/data/position_run
```

The scripted expert was measured outside this Docker image, with ROS 2 Jazzy, Gazebo Harmonic and
software rendering, at 0.5 to 0.95 × real time. The learned model was trained and tested inside the
image, on a GTX 1650 with 4 GB.
