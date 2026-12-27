# Architecture

How the code of [Visual-Haptics VLA](../README.md) fits together: which file does what, who calls
whom, how fast data moves, and what the safety shield promises. The results are in the
[README](../README.md), and the reasons behind the big choices are in [decisions/](decisions/).

- [Overview](#overview)
- [Module map](#module-map)
- [Call graph](#call-graph)
- [Data flow](#data-flow)
- [Latency budget](#latency-budget)
- [Safety shield](#safety-shield)
- [Contracts between modules](#contracts-between-modules)
- [Known limits](#known-limits)

## Overview

The arm can be driven in two ways, and both go through the same safety shield.

```mermaid
flowchart TB
    subgraph gz["Gazebo"]
        cams["Two cameras"]
        robot["Arm, gripper and block"]
    end
    subgraph exec["Executor node, 50 Hz"]
        tracker["Haptic tracker<br/>softness and slip"]
        expert["Scripted expert"]
        shield["Safety shield"]
    end
    percep["Camera node<br/>finds fingers and block"]
    policy["Policy client, 5 Hz<br/>learned model"]
    superv["Arena supervisor<br/>places blocks, records data"]

    cams --> percep
    percep -->|"finger gap, block position"| tracker
    percep -->|"224x224 picture"| policy
    percep -->|"224x224 picture"| superv
    tracker --> expert
    tracker --> shield
    expert -->|"next pose and force"| shield
    policy -->|"arm step and force"| shield
    shield -->|"safe pose and force"| robot
    robot -->|"joint positions"| tracker
    superv -->|"start episode"| exec
    superv -->|"new block"| robot
```

| | Expert | Policy |
|---|---|---|
| Who decides | Fixed steps in `expert_fsm.cpp` | The learned model, through `onnx_policy_client.py` |
| What it sees | Joint angles, squeeze and slip in pixels, the prompt | The last 6 pictures and robot states, the prompt |
| How often | 50 Hz | 5 Hz |
| What it sends | Next pose, move time and grip force | A small step for each joint and a grip force |
| What it is for | Recording demonstrations | Closed-loop tests of the model |
| Saved in | `<out-dir>/<split>` | `<out-dir>/<split>_policy` |

In a third mode, `dagger`, the policy drives and the expert only watches. The expert follows the
commanded pose along its own path and reports the step it would take next. The recorder saves that
step as the label, in `<out-dir>/<split>_dagger`. The idea is that the model sees its own mistakes
together with the right correction. **This mode does not work yet**,
see [Known limits](#known-limits).

The expert has been measured in simulation. The policy has been trained on 301 varied
recordings and sorted 26 of 32 blocks with the shield and 27 of 32 without.

The expert always runs the same phases. Only the slip check can send it back, and only once:

```mermaid
stateDiagram-v2
    [*] --> HOMING
    HOMING --> APPROACH
    APPROACH --> PINCH_PROBE: fingers around the block
    PINCH_PROBE --> MICRO_LIFT: soft or stiff decided at 2 N
    MICRO_LIFT --> MICRO_LIFT: slipped, so heavy, grip again at 4.5 N
    MICRO_LIFT --> CARRY_TO_BIN: held, bin decided
    MICRO_LIFT --> FAILED: slipped twice
    CARRY_TO_BIN --> RELEASE
    CARRY_TO_BIN --> FAILED: grip lost
    RELEASE --> RETREAT
    RETREAT --> DONE
    DONE --> [*]
    FAILED --> [*]
```

A step that takes too long also ends in `FAILED`, with the code `TIMEOUT_<step>`. Only the lowering
into the bin simply ends, at the latest after 1.25 s. A policy episode only uses `HOMING`,
`APPROACH`, `DONE` and `FAILED`.

## Module map

Five ROS packages. The C++ core has no ROS inside, so it can be tested without a simulator.

### vh_control: kinematics, touch, safety and control (C++)

Core, in `src/core/` with headers in `include/vh_control/core/`:

- **`contracts.hpp`**: shared types and checks.
  `invariant`, `require_finite`, `require_joint_angles`, `require_finger_pair`, `opposite_bin`
- **`system_config.cpp`**: reads and checks `params.yaml`.
  `from_yaml_file`, `from_yaml_text`, `validate`, `prompt_rule`, `target_bin_for`. Helpers:
  `parse_flat_yaml`, `strip_yaml_line`, `parse_strict_double`, `split_flat_array`, `trim`,
  `req_raw`, `req_double`, `req_int`, `req_string`, `req_double_array`, `req_intervals`,
  `load_ik_spec`, `load_expert_spec`, `load_perception_spec`, `max_high`, `min_low`, `join_msg`
- **`urdf_kinematics.cpp`**: arm geometry from the URDF, inverse kinematics and the floor rule.
  `from_urdf_xml`, `from_urdf_file`, `default_arm_joints`, `forward_kinematics`,
  `geometric_jacobian`, `pad_center_pose`, `tip_pose`, `tip_z`, `solve_task_ik`, `solve_pose_ik`,
  `project_arm_command`, `clamp_windup_and_limits`, `is_in_carry_zone`, `so3_log`, `has_frame`,
  `find_frame`, `joint_limit`, and the general versions `forward_kinematics_n`,
  `geometric_jacobian_n`, `solve_pose_ik_n`. Helpers: `eval_fk_raw`, `eval_jacobian_raw`,
  `check_frame_id`, `compute_dls_step`, `backtrack_ik_step`, `pose_error_world`, `from_spec`,
  `urdf_pose_to_isometry`, `parse_joint_kind_and_axis`, `parse_active_joint_limit`
- **`haptic_tracker.cpp`**: turns pixels into squeeze (`eps_vis`) and slip (`dy_rel_px`).
  `update_kinematics`, `update_observation`, `evaluate`, `is_grip_lost`, `clear_reference`, `reset`,
  `try_latch` (not used by any node). Helpers: `can_latch_sample`, `latch_from_sample`,
  `fingers_clear_of_stops`, `validate_probe_sample`
- **`simplex_shield.cpp`**: the safety shield.
  `step_force`, `step_policy_arm`, `command_arm_waypoint`, `reset`. Helpers:
  `update_haptic_belief`, `apply_force_rules`
- **`expert_fsm.cpp`**: the scripted expert.
  `start_episode`, `tick`, `is_resting`. Helpers: `solve_arena_waypoints`, `solve_checked_waypoint`,
  `enter_phase`, `on_phase_complete`, `advance_fsm_queue`, `run_single_fsm_step`, `fail_episode`,
  `queue_homing_steps`, `queue_approach_steps`, `queue_pinch_probe_steps`,
  `queue_micro_lift_steps`, `queue_carry_steps`, `queue_release_steps`, `queue_retreat_steps`,
  `make_arm_step`, `make_grip_step`, `make_wait_step`, `make_wait_latch_step`,
  `make_measure_stiffness_step`, `cubic_hermite_interpolate`, `max_joint_error`, `join_msg`
- **`gripper_law.hpp`**: the force law for the two fingers. `compute_gripper_efforts`
- **`mock_plant.hpp`**: a small fake robot and block for tests.
  `command_trajectory`, `step`, `observe_camera`, `landed_bin`, `holding_block`. Helpers:
  `step_arm_servo`, `step_gripper_and_slip`, `update_held_block_physics`, `handle_open_release`

ROS shells around the core:

- **`src/nodes/simplex_executor_node.cpp`**: the 50 Hz node.
  `on_control_tick`, `step_expert_tick`, `step_policy_tick`, `on_start_episode`, `on_joint_state`,
  `on_probe_observation`, `on_desired_action`, `update_policy_completion`, `finish_policy_episode`,
  `publish_trajectory`, `publish_grip_force`, `publish_status`, `init_runtime_limits`,
  `wire_ros_interfaces`, `is_resting_phase`. Helpers: `decode_probe_status`, `probe_fields_finite`,
  `to_ros_duration`, `join_parts`
- **`src/controllers/gripper_centering_controller.cpp`**: the 1 kHz `ros2_control` plugin.
  `on_init`, `on_configure`, `on_activate`, `on_deactivate`, `update`,
  `command_interface_configuration`, `state_interface_configuration`. Helpers:
  `find_interface_index`, `join_parts`

Tests: `test_contracts_config.cpp`, `test_urdf_kinematics.cpp`, `test_haptics_and_shield.cpp`,
`test_expert_and_fuzz.cpp` (120 expert episodes and 80 episodes of random commands on the fake
robot).

### vh_perception: cameras (C++)

- **`src/hsv_probe_geometry.cpp`**: finds the green finger markers and the purple block by colour.
  `from_system_config`, `measure_side_tile`. Helpers: `extract_blobs`, `touches_border`, `to_scalar`
- **`src/dual_cam_perception_node.cpp`**: pairs the two cameras, measures the side picture and
  stacks both into one 224x224 picture. `on_synced_pair`

Test: `test_hsv_probe_geometry.cpp`.

### vh_interfaces: messages

- **`ProbeObservation.msg`**: what one side picture shows, in raw pixels.
- **`DesiredAction.msg`**: one step from the policy.
- **`ExecutorStatus.msg`**: full state of the arm, the shield and the touch decisions. It also has
  the expert's undisturbed path (`q_ref_rad`) and what the arm feels: the force of
  each finger (`finger_force_n`), the torque of each joint (`joint_torque_nm`) and the position
  between the pads (`pad_xyz_m`).
- **`StartEpisode.srv`**: starts one episode, with the block position and the seed for the variation.

Test: `test_interfaces.py` checks that the message constants match the enums in `contracts.py`.

### vh_description: robot and block models

- **`open_manipulator_x_arm.urdf.xacro`**: the arm, the fingers and their flat pads.
- **`open_manipulator_dual_cam.urdf.xacro`**: the full robot with controllers and both cameras.
- **`mystery_block.sdf.xacro`**: the block. Mass, stiffness, friction and contact slip are set when
  it is placed.

Test: `test_description.py`.

### vh_vla: arena, data and learning (Python)

Running the arena:

- **`launch/sim_arena.launch.py`**: starts Gazebo, the controllers and all nodes.
  `_make_spawner`, `_build_nodes`, `generate_launch_description`
- **`scripts/arena_supervisor.py`**: places blocks, starts episodes, watches for faults and records
  data. `build_schedule`, `_sample_intervals`, `_img_to_bgr`, `_resolve_params_yaml`, `main`, and in
  `ArenaSupervisor`: `run`, `_run_one_episode`, `_wait_executor_resting`, `_respawn_block`,
  `_check_watchdog`, `_landed_bin`, `_save_episode_atomic`, `_on_sample_tick`, `_on_status`,
  `_on_canvas`, `_on_gz_poses`, `_on_gz_stats`. A broken episode raises `EpisodeFaultError`
- **`scripts/audit_dataset.py`**: checks a recorded dataset and writes the action limits.
  `audit_split`, `_default_params_yaml`, `main`
- **`scripts/onnx_policy_client.py`**: runs the exported model at 5 Hz.
  `_image_msg_to_rgb`, `_resolve_params_yaml`, `main`, and in `OnnxPolicyClientNode`:
  `_on_policy_tick`, `_on_canvas`, `_on_status`
- **`config/controllers.yaml`**, **`config/gz_bridge.yaml`**, **`worlds/sorting_arena.sdf`**:
  controller rates, the Gazebo to ROS topics, and the table with both bins.

Shared config and learning, in `vh_vla/`:

- **`core/contracts.py`**: the Python twin of `contracts.hpp` and `system_config.cpp`.
  `from_yaml`, `from_yaml_text`, `__post_init__` (the physics checks), `target_bin_for`, `opposite`,
  `invariant`, `require_finite`, `parse_strict_yaml`. Helpers: `_strip_yaml_comment`,
  `_parse_yaml_scalar`, `_parse_yaml_value`, `_req`, `_module_split`, `_float`, `_int`,
  `_float_list`, `_intervals`, `_parse_prompts`, `_build_ik_spec`, `_build_expert_spec`,
  `_build_perception_spec`, `_build_supervisor_spec`, `_build_ml_spec`. Types: `SystemConfig` with
  one part per module (`PromptRuleSpec`, `IkSpec`, `ExpertSpec`, `PerceptionSpec`, `SupervisorSpec`,
  `MlSpec`), the enums such as `PromptId` and `ShieldRule`, and `ContractViolationError`
- **`ml/tokenizer_and_data.py`**: prepares pictures, states, action tokens and prompts.
  `preprocess_frames`, `preprocess_state`, `window_indices`, `cache_prompt_embeddings`,
  `load_embeddings`, `load_usable_episodes`, `split_by_episode`, `_compute_route_labels`,
  `_default_params_yaml`, `main`; `ActionTokenizer`: `encode`, `decode`, `bin_centers`,
  `decode_logits`, `from_limits_files`, `save`, `load`, `to_dict`, `from_dict`; and `EpisodeWindowDataset`
- **`ml/rt1_lite.py`**: the model. `RT1Lite` (`from_ml_spec`, `forward`, `forward_with_route`,
  `_pooled_last_frame`, `model_config`, `parameter_groups`), `FilmBackbone`, `TokenLearner`,
  `CausalSelfAttention`, `PreNormTransformerBlock`, `frame_causal_mask`, `expected_grip_force`,
  `overgrip_penalty`
- **`ml/train.py`**: training. `main`, `compute_batch_loss`, `evaluate_loader`,
  `recalibrate_precise_bn`, `load_trained_run`, `_run_overfit_check`, `_parse_args`,
  `_default_params_yaml`
- **`ml/export_onnx.py`**: export to ONNX and a speed test. `main`, `export_onnx_graph`,
  `audit_and_benchmark`, `create_ort_session`, `Fp16GraphWrapper`, `_default_params_yaml`

Tests: `test_contracts.py`, `test_arena_supervisor.py`, `test_ml_pipeline.py`.

## Call graph

The module map and these graphs were cross-checked with Doxygen for C++ and pyreverse for Python.
Calls through a pointer, such as `shield_->step_force`, were checked by reading the source.

### Executor node and C++ core

```mermaid
flowchart LR
    subgraph node["simplex_executor_node.cpp"]
        tick["on_control_tick"]
        exptick["step_expert_tick"]
        poltick["step_policy_tick"]
        start["on_start_episode"]
        action["on_desired_action"]
        joints["on_joint_state"]
        probe["on_probe_observation"]
        polend["update_policy_completion"]
        finish["finish_policy_episode"]
    end
    subgraph trk["haptic_tracker.cpp"]
        evaluate["evaluate"]
        updkin["update_kinematics"]
        updobs["update_observation"]
        clear["clear_reference"]
    end
    subgraph fsm["expert_fsm.cpp"]
        fsmstart["start_episode"]
        fsmtick["tick"]
    end
    subgraph shd["simplex_shield.cpp"]
        force["step_force"]
        polarm["step_policy_arm"]
        waypoint["command_arm_waypoint"]
    end
    subgraph kin["urdf_kinematics.cpp"]
        zone["is_in_carry_zone"]
        project["project_arm_command"]
        tipz["tip_z"]
    end

    tick --> evaluate
    tick --> zone
    tick --> exptick
    tick --> poltick
    exptick --> fsmtick
    exptick --> clear
    exptick --> waypoint
    exptick --> force
    poltick --> force
    poltick --> polend
    poltick --> finish
    polend --> finish
    polend --> tipz
    finish --> waypoint
    start --> fsmstart
    start --> waypoint
    action --> polarm
    action --> finish
    joints --> updkin
    probe --> updobs
    polarm --> project
    waypoint --> project
    project --> tipz
    zone --> tipz
```

### Inside the expert, the tracker and the shield

```mermaid
flowchart LR
    subgraph fsm["expert_fsm.cpp"]
        ctor["ExpertFsm"] --> solve["solve_arena_waypoints"]
        solve --> checked["solve_checked_waypoint"]
        tick["tick"] --> advance["advance_fsm_queue"]
        tick --> fail["fail_episode"]
        advance --> single["run_single_fsm_step"]
        single --> complete["on_phase_complete"]
        single --> fail
        complete --> enter["enter_phase"]
        complete --> fail
        enter --> queues["queue_*_steps"]
        queues --> makes["make_*_step"]
    end
    subgraph trk["haptic_tracker.cpp"]
        evaluate["evaluate"] --> lost["is_grip_lost"]
        updobs["update_observation"] --> can["can_latch_sample"]
        updobs --> latch["latch_from_sample"]
        updkin["update_kinematics"] --> stops["fingers_clear_of_stops"]
    end
    subgraph shd["simplex_shield.cpp"]
        force["step_force"] --> belief["update_haptic_belief"]
        force --> rules["apply_force_rules"]
    end
    subgraph kin["urdf_kinematics.cpp"]
        task["solve_task_ik"] --> pose["solve_pose_ik"]
        pose --> posen["solve_pose_ik_n"]
    end
    subgraph conf["system_config.cpp"]
        rule["prompt_rule"]
        target["target_bin_for"]
    end
    checked --> task
    complete --> rule
    complete --> target
```

### Config, camera node and gripper controller

```mermaid
flowchart LR
    execnode["SimplexExecutorNode"] --> file["from_yaml_file"]
    execnode --> urdf["from_urdf_xml or from_urdf_file"]
    camnode["DualCamPerceptionNode"] --> file
    camnode --> probecfg["from_system_config"]
    conf["GripperCenteringController<br/>on_configure"] --> file
    file --> text["from_yaml_text"]
    text --> parse["parse_flat_yaml"]
    text --> loads["load_*_spec, req_*"]
    text --> validate["validate"]
    probecfg --> validate
    pair["on_synced_pair"] --> measure["measure_side_tile"]
    measure --> blobs["extract_blobs"]
    measure --> border["touches_border"]
    update["GripperCenteringController<br/>update"] --> law["compute_gripper_efforts"]
```

### Python imports

An arrow means "imports from". The labels name what is used.

```mermaid
flowchart LR
    superv["arena_supervisor.py"] -->|"SystemConfig, enums"| contracts["contracts.py"]
    audit["audit_dataset.py"] -->|"SystemConfig, invariant"| contracts
    client["onnx_policy_client.py"] -->|"SystemConfig, PromptId"| contracts
    client -->|"create_ort_session"| export["export_onnx.py"]
    client -->|"ActionTokenizer, load_embeddings,<br/>preprocess_frames, preprocess_state"| data["tokenizer_and_data.py"]
    export -->|"load_trained_run"| train["train.py"]
    export -->|"SystemConfig, MlSpec, invariant"| contracts
    train -->|"RT1Lite, overgrip_penalty"| model["rt1_lite.py"]
    train -->|"ActionTokenizer, EpisodeWindowDataset,<br/>load_embeddings, load_usable_episodes,<br/>split_by_episode"| data
    train -->|"SystemConfig"| contracts
    model -->|"MlSpec"| contracts
    data -->|"SystemConfig, MlSpec, EpisodePhase,<br/>PromptId, invariant"| contracts
```

### One recorded episode

```mermaid
flowchart LR
    run["run"] --> sched["build_schedule"]
    run --> one["_run_one_episode"]
    run --> save["_save_episode_atomic"]
    sched --> sample["_sample_intervals"]
    one --> rest["_wait_executor_resting"]
    one --> spawn["_respawn_block"]
    one --> dog["_check_watchdog"]
    one --> row["_on_sample_tick"]
    one --> landed["_landed_bin"]
    row --> bgr["_img_to_bgr"]
```

## Data flow

Rates are in simulation time. The labels show the configured rate.

```mermaid
flowchart TB
    subgraph gz["Gazebo, 1 ms physics step"]
        cams["cam_side and cam_top"]
        mgr["Controller manager, 1000 Hz"]
        world["World"]
    end
    percep["dual_cam_perception_node"]
    executor["simplex_executor_node"]
    policy["onnx_policy_client"]
    superv["arena_supervisor"]
    disk[("Episode folders")]

    cams -->|"/cam_side/image, /cam_top/image<br/>30 Hz"| percep
    percep -->|"/perception/probe_observation<br/>30 Hz"| executor
    percep -->|"/perception/stitched_canvas<br/>30 Hz"| policy
    percep -->|"/perception/stitched_canvas<br/>30 Hz"| superv
    mgr -->|"/joint_states<br/>100 Hz"| executor
    executor -->|"/arm_controller/joint_trajectory<br/>once per move, or 5 Hz with a policy"| mgr
    executor -->|"/gripper/force_cmd<br/>50 Hz"| mgr
    executor -->|"/control/status<br/>50 Hz"| policy
    executor -->|"/control/status<br/>50 Hz"| superv
    policy -->|"/policy/desired_action<br/>5 Hz"| executor
    superv -->|"/control/start_episode<br/>once per episode"| executor
    superv -->|"remove and create the block<br/>once per episode"| world
    world -->|"block position and simulator speed"| superv
    superv -->|"picture and robot state<br/>5 Hz"| disk
```

| Topic | Type | Configured | Measured |
|---|---|---|---|
| `/cam_side/image` | `sensor_msgs/Image` | 30 Hz | 30.0 Hz |
| `/cam_top/image` | `sensor_msgs/Image` | 30 Hz | not measured |
| `/perception/probe_observation` | `ProbeObservation` | 30 Hz | 30.0 Hz |
| `/perception/stitched_canvas` | `sensor_msgs/Image` | 30 Hz | 30.0 Hz |
| `/joint_states` | `sensor_msgs/JointState` | 100 Hz | 97.3 Hz |
| `/control/status` | `ExecutorStatus` | 50 Hz | 50.0 Hz |
| `/gripper/force_cmd` | `std_msgs/Float64` | 50 Hz | 50.0 Hz |
| `/arm_controller/joint_trajectory` | `trajectory_msgs/JointTrajectory` | once per move | 45 in 48 s |
| `/policy/desired_action` | `DesiredAction` | 5 Hz | not measured, no trained model |

Inside the controller manager, the arm controller runs at 100 Hz and the gripper controller at
1000 Hz. These two are configured rates and were not measured.

The measurement is one run of the expert, 48 s of simulation time, on a 4-core machine without a
graphics card. That machine was also doing other work, and the run reached only 0.48 × real time.
The small gap between 97.3 and 100 Hz was not looked into.

## Latency budget

How old is a picture when the robot acts on it? "Designed" is the longest wait that the configured
rates allow. "Measured" comes from the same 48 s run, in simulation time.

### From picture to finger force

This is the fastest loop, and it runs for the expert and the policy.

| Stage | Designed | Measured, age of the picture |
|---|---|---|
| A new picture is taken | every 33 ms | 30.0 Hz |
| The picture reaches ROS | no limit set | 11 ms median, 22 ms at the 95th percentile |
| Both pictures are paired, measured and sent | pair at most 10 ms apart | 29 ms median, 48 ms at the 95th percentile |
| The executor uses it in its next tick | up to 20 ms | ticks at 50.0 Hz |
| The gripper controller applies the force | up to 1 ms | not measured |

Adding the measured 95th percentile to the designed waits gives 48 + 20 + 1 = **69 ms**. This is a
calculated sum, not an end-to-end measurement, and it leaves out the message time to the gripper
controller. If no newer picture has arrived, the picture in use can be one camera period older:
48 + 33 = 81 ms. The limit is 100 ms (`metrics_max_age`), so the margin is small.

In wall-clock time, the camera node needed 37 ms (median) and 61 ms (95th percentile) from the
camera picture to its own output. This includes the delay of the Python listener that measured it.
The run was at about half speed, so each of these milliseconds cost only half a millisecond of
simulation time. **A simulation at full speed with the same computing delay has a smaller margin**,
so repeat this measurement on the machine you use.

### From picture to arm motion, with a policy

| Stage | Designed | Measured |
|---|---|---|
| Picture ready for the policy | as above | 29 ms median, 48 ms at the 95th percentile |
| The policy takes the newest picture | one tick every 200 ms, picture at most 33 ms older | not measured |
| The model computes | must stay below 200 ms to keep 5 Hz | not measured, no trained model |
| The shield checks the step | at once, when the message arrives | not measured |
| The arm controller follows it | up to 10 ms, then the step is spread over 200 ms | not measured |

`export_onnx.py` prints the model's median and 95th percentile time, so this gap can be filled once
a model is trained. Each step also carries a slower half step after it, so the arm runs out smoothly
if the next action is late.

### What happens when something is late

| Setting in `params.yaml` | Value | Effect |
|---|---|---|
| `sync_slop` | 0.010 s | Two pictures further apart are not paired |
| `metrics_max_age` | 0.10 s | An older camera measurement can't raise the grip force above 0.3 N |
| `max_frame_age` | 0.25 s | The recorder drops the picture, the policy client skips its turn |
| `cmd_timeout` | 0.25 s | The gripper opens if no force command arrives |
| `soft_cooldown_ticks` | 4 ticks, 80 ms | After a hard squeeze, softness is not judged from late pictures |
| `policy_action_timeout` | 10.0 s | The episode fails if the policy stays silent |

## Safety shield

Every arm pose and every squeeze goes through the shield; only opening the gripper does not. The
policy's request is never trusted, and the expert goes through the same checks.

### Force rules, 50 Hz

`apply_force_rules` checks these from top to bottom. Each rule works on the result of the one
before it.

| Rule | When | Result |
|---|---|---|
| `FORCE_CAP` | More than 7.0 N is asked for (`max_squeeze_force`) | 7.0 N |
| `PRE_LATCH_CAP` | The finger gap at first touch is not known yet, near the table, for up to 2 s | At most 0.3 N (`contact_force`) |
| `SLIP_FLOOR` | The block slipped more than 6 px while held | At least 4.5 N (`regrasp_force`) |
| `SOFT_OVERGRIP` | The block looked soft at 2.05 N or less, and never slipped | At most 3.0 N (`soft_carry_force`) |
| `STALE_HOLD` | The force would rise, but there is no fresh and valid picture | Keeps the last force, or 0.3 N if that is higher |

- Lowering the force is always allowed.
- During the carry the block leaves the side camera's view. `STALE_HOLD` does not apply there, as
  long as pictures still arrive and the grip was measured before.
- `--disable-shield` turns off only these force rules, for comparison tests. The arm rules stay on.
- After the shield, the gripper controller limits the squeeze to 7.0 N again and each finger to
  10.0 N, and opens if commands stop.

### Arm rules

Every pose passes these checks before it is sent. The first is in `step_policy_arm`, the others in
`project_arm_command`:

1. A policy step is cut to 0.40 rad per joint (`max_policy_step`).
2. With a policy, the command stays within 0.50 rad of the measured joints (`windup_guard`). Expert
   moves skip this limit, because one move covers a longer way.
3. Joint limits come from the URDF, less a margin of 0.05 rad (`joint_limit_margin`). In Gazebo, a
   joint that rests exactly on its limit can stick there.
4. The fingertips stay at least 24 mm above the table (`workspace_floor_z`). The checked point is
   the middle of the pads' front edge. The pads are 29 mm high, so their lower edge can come to
   about 9.5 mm above the table. If a step would go lower, only the turn of the base is kept, and
   close to the table not even that. A step that moves up from below the floor is allowed.

### How a policy episode ends

The policy can't declare itself done. `update_policy_completion` waits until it has seen a grip, a
turn to a bin, a release and the way back. Otherwise the episode fails with `POLICY_ACTION_TIMEOUT`
(10 s without an action) or `POLICY_MAX_STEPS` (200 actions, 40 s at 5 Hz).

## Contracts between modules

- **One file for the shared values.** C++ and Python each read `params.yaml` with their own strict
  reader. A missing key, a double key or a wrong type stops the start. Both check the forces,
  masses, friction and stiffness in the same way. Some limits, such as `cmd_timeout`,
  `metrics_max_age` and `pre_latch_timeout`, are checked only by C++, and `contact_slip` only by
  Python. The arena and learning values are checked for type, but mostly not for range.
- **Hidden block properties stay hidden.** Mass and stiffness go only from the supervisor to Gazebo
  and into the saved episode. `StartEpisode` has no field for them, so the executor can't cheat.
- **`ProbeObservation` has no memory.** It carries raw pixels and the older of the two camera times.
  All memory, such as the finger gap at first touch, lives in `HapticTracker`.
- **`DesiredAction` belongs to one episode.** The executor drops it if the `episode_id` is wrong, if
  a value is not finite, or outside the policy phase. Arm steps are added to the last safe command,
  not to the measured pose.
- **`ExecutorStatus` reports the safe command.** Training labels come from it, so the model learns
  from what the shield let through and not from what was asked.
- **An episode folder is complete or absent.** `frames/`, `steps.npz`, `meta.json` and `result.json`
  are written to a temporary folder and then renamed. The label of step *t* is the change of the
  joint command up to step *t + 1* and the force at step *t + 1*.
- **Varied recordings push the arm, but save the correction.** In the train split, the block moves by
  up to 10 mm and is turned to face the arm, because the arm can't turn its gripper. The arm starts up to 0.10 rad off, and the expert is pushed off its path by small
  random amounts (`disturb_*_max`). The saved arm label is the step that leads back to the clean
  path, not the push. `--no-variation` turns this off, and the eval split never uses it.
- **Expert recordings must be clean successes.** `load_usable_episodes` skips episodes that failed
  or have a flag, such as a dropped picture. A `dagger` episode may fail, because its labels come from
  the expert. A label is dropped if the expert judged the block wrong or the block was pushed more
  than `label_block_shift_max` before the grasp.
- **Every input has a similar size.** `preprocess_state` subtracts `state_center`, divides by
  `state_scale` and cuts off at `state_clip`, so a joint error of 0.03 rad stays visible and a
  jammed joint can't drown the rest. A model only works with the values it was trained with.
- **Readings are four tokens per picture**, one each for joints, grip, joint torques and gripper
  position (`state_groups`), next to the 8 picture tokens.
- **Picture tokens carry their position.** `TokenLearner` adds the x and y position of the cells it
  looked at.
- **Joint steps are averages, the grip force is a choice.** `decode_logits` takes the mean over all
  bins for the joints and the most likely bin for the force, which has clear levels.
- **The model has a fixed shape.** Inputs are 6 pictures (3 x 224 x 224), 6 states and one prompt vector (384). A state has 16 values: 4 joints, 2 finger
  positions, the commanded grip force, the measured force of each finger, the torque of each arm
  joint and the x, y, z position between the pads. The latest state also goes
  straight to the output layer. The output is 5 actions with 256 bins each: 4 joint steps and the
  grip force. The bin limits come from `action_limits.json`, which
  `audit_dataset.py --write-limits` writes.

## Known limits

These are open. None of them is fixed yet.

**Shield and tracker**

- **The first-touch cap ends after 2 s.** If the finger gap was never measured, `apply_force_rules`
  then allows up to 7 N on a block whose softness is unknown. This matters for a policy; the expert
  stays at 0.3 N and gives up after 3 s. The comment on `pre_latch_timeout` in `params.yaml` says
  "before failing", which is not what the shield does.
- **An old grip can be measured as new.** `clear_reference` forgets the finger gap, but not that the
  fingers were still. A picture that arrives before the next joint message can set the reference
  again from the slipped grip. This was reproduced with a small C++ test.
- **Only the end points of a step are checked against the floor.** On the way, the fingertips can
  dip lower than the 24 mm limit. In a test of 40,752 random policy steps near the floor, 268 did,
  at worst down to 11 mm above the table. The expert's own moves from the approach to the bin stay
  above 32 mm.
- **A block that turns in the grip is not noticed.** `is_grip_lost` only sees fingers that closed
  completely.
- **Silent joint data is not noticed.** The executor keeps using the last `/joint_states` message,
  whatever its age. The comment on `metrics_max_age` in `params.yaml` speaks of joint states, but
  the code uses it for camera measurements.

**Expert**

- **The arm does not stop when the block slips.** `make_arm_step` ends the lift inside the expert,
  but sends no new path, so the arm keeps lifting until the next move is sent. The recorded command
  says that it stopped, and training labels are made from that command.

**Learning**

- **The `dagger` labels are wrong after the grasp.** `shadow_move_done` waits until the policy
  reaches the end of each move. The policy rarely stops there, so the expert falls behind: in 90 % of
  the steps where the policy swung the block, the expert was still before the carry. Its labels then
  ask to go back or to open. It also ends good runs as `BLOCK_RELEASED`. `audit_dataset.py` does not
  notice either.
- **The model sometimes grips too weakly.** It carried blocks with 3 to 4.5 N instead of 7 N in the
  runs that failed, mostly heavy ones.
- **The arm lags more in tests than in recordings.** When the next answer is due, it has finished
  about 66 % of the last step, against 87 % in the recordings.

**Project setup**

- `pyproject.toml` looks for tests in `tests/`, but they are in `src/*/test/`. Use `colcon test`.
- No automatic test run (CI) is set up.
- `HapticTracker::try_latch` is not used anywhere.
