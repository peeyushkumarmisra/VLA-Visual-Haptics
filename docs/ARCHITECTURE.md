# Architecture

How the code of [Visual-Haptics VLA](../README.md) fits together. New here? Read the
[Overview](#overview) first, then jump to what you need. The reasons behind my big choices are in
[decisions/](decisions/).

- [Overview](#overview)
- [Module map](#module-map)
- [Call graph](#call-graph)
- [Data flow](#data-flow)
- [Latency budget](#latency-budget)
- [Safety shield](#safety-shield)
- [Contracts between modules](#contracts-between-modules)
- [Values to tune](#values-to-tune)
- [Sim-to-real gap](#sim-to-real-gap)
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

I trained the policy on 301 varied recordings of the expert. In simulation it sorted 26 of 32 test
blocks with the shield and 27 of 32 without.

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
into the bin simply ends, at the latest after 1.25 s, or 1.65 s when the move is disturbed. A
policy episode only uses `HOMING`, `APPROACH`, `DONE` and `FAILED`.

## Module map

Five ROS packages. The C++ core has no ROS inside, so I can test it without a simulator. The lists
leave out constructors and one-line getters.

### vh_control: kinematics, touch, safety and control (C++)

Core, in `src/core/` with headers in `include/vh_control/core/`:

- **`contracts.hpp`**: shared types and checks. `invariant`, `require_finite`,
  `require_joint_angles`, `require_finger_pair`, `opposite_bin`
- **`system_config.cpp`**: reads and checks `params.yaml`. `from_yaml_file`, `from_yaml_text`,
  `validate`, `prompt_rule`, `target_bin_for`. Helpers: `parse_flat_yaml`, `strip_yaml_line`,
  `parse_strict_double`, `split_flat_array`, `trim`, `req_raw`, `req_double`, `req_int`,
  `req_string`, `req_double_array`, `req_intervals`, `load_ik_spec`, `load_expert_spec`,
  `load_perception_spec`, `max_high`, `min_low`, `join_msg`
- **`urdf_kinematics.cpp`**: arm geometry from the URDF, inverse kinematics and the floor rule.
  `from_urdf_xml`, `from_urdf_file`, `default_arm_joints`, `forward_kinematics`,
  `geometric_jacobian`, `pad_center_pose`, `tip_pose`, `tip_z`, `solve_task_ik`, `solve_pose_ik`,
  `project_arm_command`, `clamp_windup_and_limits`, `is_in_carry_zone`, `so3_log`, `has_frame`,
  `find_frame`, `joint_limit`, and the general versions `forward_kinematics_n`,
  `geometric_jacobian_n`, `solve_pose_ik_n`. Helpers: `eval_fk_raw`, `eval_jacobian_raw`,
  `check_frame_id`, `compute_dls_step`, `backtrack_ik_step`, `pose_error_world`, `from_spec`,
  `urdf_pose_to_isometry`, `parse_joint_kind_and_axis`, `parse_active_joint_limit`
- **`haptic_tracker.cpp`**: turns pixels into squeeze (`eps_vis`) and slip (`dy_rel_px`).
  `update_kinematics`, `update_observation`, `evaluate`, `is_grip_lost`, `clear_reference`,
  `reset`. Helpers: `can_latch_sample`, `latch_from_sample`, `fingers_clear_of_stops`,
  `validate_probe_sample`
- **`simplex_shield.cpp`**: the safety shield. `step_force`, `step_policy_arm`,
  `command_arm_waypoint`, `command_arm_path`, `track_arm_path`, `reset`. Helpers:
  `update_haptic_belief`, `apply_force_rules`, `sample_trajectory`
- **`expert_fsm.cpp`**: the scripted expert. `start_episode`, `tick`, `is_resting`. One arm move is
  an `ArmMove` with `clean_pose`, `executed_state` and `sample_path`. Helpers:
  `solve_arena_waypoints`, `solve_block_waypoints`, `solve_checked_waypoint`,
  `require_inside_margin`, `begin_move`, `draw_offsets`, `smooth_blend`, `smooth_blend_rate`,
  `enter_phase`, `on_phase_complete`, `advance_fsm_queue`, `run_single_fsm_step`, `fail_episode`,
  `queue_homing_steps`, `queue_approach_steps`, `queue_pinch_probe_steps`,
  `queue_micro_lift_steps`, `queue_carry_steps`, `queue_release_steps`, `queue_retreat_steps`,
  `make_arm_step`, `make_grip_step`, `make_wait_step`, `make_wait_latch_step`,
  `make_measure_stiffness_step`, `max_joint_error`, `join_msg`
- **`gripper_law.hpp`**: the force law for the two fingers. `compute_gripper_efforts`
- **`mock_plant.hpp`**: a small fake robot and block for tests. `command_trajectory`, `step`,
  `observe_camera`, `landed_bin`. Helpers: `step_arm_servo`, `step_gripper_and_slip`,
  `update_held_block_physics`, `handle_open_release`

ROS shells around the core:

- **`src/nodes/simplex_executor_node.cpp`**: the 50 Hz node. `on_control_tick`, `step_expert_tick`,
  `step_policy_tick`, `on_start_episode`, `on_joint_state`, `on_probe_observation`,
  `on_desired_action`, `update_policy_completion`, `finish_policy_episode`, `publish_trajectory`,
  `publish_grip_force`, `publish_status`, `init_runtime_limits`, `wire_ros_interfaces`,
  `is_resting_phase`. Helpers: `decode_probe_status`, `probe_fields_finite`, `to_ros_duration`,
  `join_parts`
- **`src/controllers/gripper_centering_controller.cpp`**: the 1 kHz `ros2_control` plugin.
  `on_init`, `on_configure`, `on_activate`, `on_deactivate`, `update`,
  `command_interface_configuration`, `state_interface_configuration`. Helpers:
  `find_interface_index`, `join_parts`

Tests: `test_contracts_config.cpp`, `test_urdf_kinematics.cpp`, `test_haptics_and_shield.cpp`,
`test_expert_and_fuzz.cpp` (120 plain and 120 varied expert episodes, and 80 episodes of random
commands on the fake robot).

### vh_perception: cameras (C++)

- **`src/hsv_probe_geometry.cpp`**: finds the green finger markers and the purple block by colour.
  `from_system_config`, `measure_side_tile`. Helpers: `extract_blobs`, `touches_border`,
  `to_scalar`
- **`src/dual_cam_perception_node.cpp`**: pairs the two cameras, measures the side picture and
  stacks both into one 224x224 picture. `on_synced_pair`

Test: `test_hsv_probe_geometry.cpp`.

### vh_interfaces: messages

- **`ProbeObservation.msg`**: what one side picture shows, in raw pixels.
- **`DesiredAction.msg`**: one step from the policy.
- **`ExecutorStatus.msg`**: full state of the arm, the shield and the touch decisions. It also has
  the expert's undisturbed path (`q_ref_rad`) and what the arm feels: the force of each finger
  (`finger_force_n`), the torque of each joint (`joint_torque_nm`) and the position between the
  pads (`pad_xyz_m`).
- **`StartEpisode.srv`**: starts one episode, with the block position and the seed for the
  variation.

Test: `test_interfaces.py` checks that the message constants match the enums in `contracts.py`.

### vh_description: robot and block models

- **`open_manipulator_x_arm.urdf.xacro`**: the arm, the fingers and their flat pads.
- **`open_manipulator_dual_cam.urdf.xacro`**: the full robot with controllers and both cameras.
- **`mystery_block.sdf.xacro`**: the block. Mass, stiffness, friction and contact slip are set when
  it is placed.

Test: `test_description.py`.

### vh_vla: arena, data and learning (Python)

Running the arena:

- **`launch/sim_arena.launch.py`**: starts Gazebo, the controllers and all nodes. `_make_spawner`,
  `_build_nodes`, `generate_launch_description`
- **`scripts/arena_supervisor.py`**: places blocks, starts episodes, watches for faults and records
  data. `build_schedule`, `corrective_actions`, `_sample_intervals`, `_img_to_bgr`,
  `_resolve_params_yaml`, `main`, and in `ArenaSupervisor`: `run`, `_run_one_episode`,
  `_write_schedule`, `_wait_executor_resting`, `_respawn_block`, `_check_watchdog`, `_landed_bin`,
  `_save_episode_atomic`, `_on_sample_tick`, `_on_status`, `_on_canvas`, `_on_gz_poses`,
  `_on_gz_stats`. A broken episode raises `EpisodeFaultError`
- **`scripts/audit_dataset.py`**: checks a recorded dataset and writes the action limits.
  `audit_split`, `_report_variety`, `_default_params_yaml`, `main`
- **`scripts/onnx_policy_client.py`**: runs the exported model at 5 Hz. `_image_msg_to_rgb`,
  `_resolve_params_yaml`, `main`, and in `OnnxPolicyClientNode`: `_on_policy_tick`, `_on_canvas`,
  `_on_status`
- **`config/controllers.yaml`**, **`config/gz_bridge.yaml`**, **`worlds/sorting_arena.sdf`**:
  controller rates, the Gazebo to ROS topics, and the table with both bins.

Shared config and learning, in `vh_vla/`:

- **`core/contracts.py`**: the Python twin of `contracts.hpp` and `system_config.cpp`. `from_yaml`,
  `from_yaml_text`, `__post_init__` (the physics checks), `target_bin_for`, `opposite`,
  `invariant`, `require_finite`, `parse_strict_yaml`. Helpers: `_strip_yaml_comment`,
  `_parse_yaml_scalar`, `_parse_yaml_value`, `_req`, `_module_split`, `_float`, `_int`,
  `_float_list`, `_group_sizes`, `_intervals`, `_parse_prompts`, `_build_ik_spec`,
  `_build_expert_spec`, `_build_perception_spec`, `_build_supervisor_spec`, `_build_ml_spec`.
  Types: `SystemConfig` with one part per module (`PromptRuleSpec`, `IkSpec`, `ExpertSpec`,
  `PerceptionSpec`, `SupervisorSpec`, `MlSpec`), the enums (`PromptId`, `ShieldRule`,
  `ProbeStatus`, `StiffnessClass`, `MassClass`, `SortingAxis`, `BinId`, `ExecutionMode`,
  `EpisodePhase`), and `ContractViolationError`
- **`ml/tokenizer_and_data.py`**: prepares pictures, states, action tokens and prompts.
  `preprocess_frames`, `preprocess_state`, `window_indices`, `cache_prompt_embeddings`,
  `load_embeddings`, `is_usable_episode`, `load_usable_episodes`, `split_by_episode`,
  `_compute_route_labels`, `_default_params_yaml`, `main`; `ActionTokenizer`: `encode`, `decode`,
  `decode_logits`, `bin_centers`, `from_limits_file`, `save`, `load`, `to_dict`, `from_dict`; and
  `EpisodeWindowDataset`
- **`ml/rt1_lite.py`**: the model. `RT1Lite` (`from_ml_spec`, `forward`, `forward_with_route`,
  `_pooled_last_frame`, `model_config`, `parameter_groups`), `FilmBackbone`, `TokenLearner`,
  `cell_grid`, `CausalSelfAttention`, `PreNormTransformerBlock`, `frame_causal_mask`,
  `expected_grip_force`, `overgrip_penalty`
- **`ml/train.py`**: training. `main`, `compute_batch_loss`, `evaluate_loader`,
  `recalibrate_precise_bn`, `load_trained_run`, `_run_overfit_check`, `_parse_args`,
  `_default_params_yaml`
- **`ml/export_onnx.py`**: export to ONNX and a speed test. `main`, `export_onnx_graph`,
  `audit_and_benchmark`, `create_ort_session`, `Fp16GraphWrapper`, `_default_params_yaml`

Tests: `test_contracts.py`, `test_arena_supervisor.py`, `test_ml_pipeline.py`.

## Call graph

These graphs show the calls that drive the control flow and leave out small helpers.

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
        path["command_arm_path, track_arm_path"]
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
    exptick --> path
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
    path --> project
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
    audit -->|"is_usable_episode"| data["tokenizer_and_data.py"]
    client["onnx_policy_client.py"] -->|"SystemConfig, PromptId"| contracts
    client -->|"create_ort_session"| export["export_onnx.py"]
    client -->|"ActionTokenizer, load_embeddings,<br/>preprocess_frames, preprocess_state"| data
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
| `/policy/desired_action` | `DesiredAction` | 5 Hz | one action every 0.200 s |

Inside the controller manager, the arm controller runs at 100 Hz and the gripper controller at 1000
Hz. These two are configured rates and were not measured.

I measured these rates in one run of the expert, 48 s of simulation time, on a 4-core machine
without a graphics card. The policy rate comes from the closed-loop tests. The expert run reached
only 0.48 × real time, because the machine was also doing other work. I did not look into the small
gap between 97.3 and 100 Hz.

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
controller. If no newer picture has arrived, the picture in use can be one camera period older: 48
ms plus 33 ms is 81 ms. The limit is 100 ms (`metrics_max_age`), so the margin is small.

In wall-clock time, the camera node needed 37 ms (median) and 61 ms (95th percentile) from the
camera picture to its own output. This includes the delay of the Python listener that measured it.
The run was at about half speed, so each of these milliseconds cost only half a millisecond of
simulation time. A simulation at full speed with the same computing delay has a smaller margin,
so repeat this measurement on your own machine.

### From picture to arm motion, with a policy

| Stage | Designed | Measured |
|---|---|---|
| Picture ready for the policy | as above | 29 ms median, 48 ms at the 95th percentile |
| The policy takes the newest picture | one tick every 200 ms, picture at most 33 ms older | not measured |
| The model computes | must stay below 200 ms to keep 5 Hz | 18 ms or less in 95 % of the steps |
| The shield checks the step | at once, when the message arrives | not measured |
| The arm controller follows it | up to 10 ms, then the step is spread over 200 ms | not measured |

`export_onnx.py` prints the model's median and 95th percentile time for your own machine. Each step
also carries a slower half step after it, so the arm runs out smoothly if the next action is late.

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

Every arm pose and every squeeze goes through the shield, for the policy and for the expert. Only
opening the gripper does not.

### Force rules, 50 Hz

`apply_force_rules` checks these from top to bottom. Each rule works on the result of the one
before it.

| Rule | When | Result |
|---|---|---|
| `FORCE_CAP` | More than 7.0 N is asked for (`max_squeeze_force`) | 7.0 N |
| `PRE_LATCH_CAP` | The finger gap at first touch is not known yet, near the table, for up to 2 s | At most 0.3 N (`contact_force`) |
| `SLIP_FLOOR` | The block slipped more than 5.5 px while held (`slip_threshold`) | At least 4.5 N (`regrasp_force`) |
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

- One file for the shared values. C++ and Python each read `params.yaml` with their own strict
  reader. A missing key, a double key or a wrong type stops the start. Both check the forces,
  masses, friction and stiffness in the same way. Some limits, such as `cmd_timeout`,
  `metrics_max_age` and `pre_latch_timeout`, are checked only by C++, and `contact_slip` only by
  Python. The arena and learning values are checked for type, but mostly not for range.
- Hidden block properties stay hidden. Mass and stiffness go only from the supervisor to Gazebo
  and into the saved episode. `StartEpisode` has no field for them, so the executor can't cheat.
- `ProbeObservation` has no memory. It carries raw pixels and the older of the two camera
  times. All memory, such as the finger gap at first touch, lives in `HapticTracker`.
- `DesiredAction` belongs to one episode. The executor drops it if the `episode_id` is wrong,
  if a value is not finite, or outside the policy phase. Arm steps are added to the last safe
  command, not to the measured pose.
- `ExecutorStatus` reports the safe command and the clean path of the expert. Force labels use the
  first, arm labels use both.
- An episode folder is complete or absent. `frames/`, `steps.npz`, `meta.json` and
  `result.json` are written to a temporary folder and then renamed. The arm label of step
  *t* is the clean pose at *t + 1* minus the command at *t* (`q_ref_rad`, `q_cmd_rad`). The force
  label is the safe force at *t + 1*.
- Varied recordings push the arm, but save the correction. The block moves by up to 10 mm in
  both splits and is turned to face the arm, because the arm can't turn its gripper. In the train
  split, the arm also starts up to 0.10 rad off, and small random amounts push the expert off its
  path (`disturb_*_max`). The saved arm label is the step that leads back to the clean path, not
  the push. `--no-variation` turns all of this off.
- Expert recordings must be clean successes. `load_usable_episodes` skips episodes that failed
  or have a flag, such as a dropped picture.
- Every input has a similar size. `preprocess_state` subtracts `state_center`, divides by
  `state_scale` and cuts off at `state_clip`, so a joint error of 0.03 rad stays visible and a
  jammed joint can't drown the rest. A model only works with the values it was trained with.
- Readings are four tokens per picture, one each for joints, grip, joint torques and gripper
  position (`state_groups`), next to the 8 picture tokens.
- Picture tokens carry their position. `TokenLearner` adds the x and y position of the cells it
  looked at.
- Joint steps are averages, but the grip force is one clear level. `decode_logits` takes the mean
  over all bins for the joints and the most likely bin for the force.
- The model has a fixed shape. Inputs are 6 pictures (3 x 224 x 224), 6 states and one prompt
  vector (384). A state has 16 values: 4 joints, 2 finger positions, the commanded grip force, the
  measured force of each finger, the torque of each arm joint and the x, y, z position between the
  pads. The latest state also goes straight to the output layer. The output is 5 actions with 256
  bins each: 4 joint steps and the grip force. The bin limits come from `action_limits.json`, which
  `audit_dataset.py --write-limits` writes.

## Values to tune

All of these are in [`params.yaml`](../params.yaml). After a change, run `cb` again (the build
command from [How to run](../README.md#how-to-run)) and restart the launch. The loader refuses
values that break the physics, and says why.

| Name | Now | Try | Allowed | What happens |
|---|---|---|---|---|
| `heavy_carry_force` | `7.0` N | `6.0` | above `regrasp_force`, up to `max_squeeze_force` | Less squeeze and more room to the limit, but a rare tipped block in simulation |
| `max_squeeze_force` | `7.0` N | `8.0` | from `heavy_carry_force` up to 10.0 | Raises the safety limit. Needed before the grip can go above 7 N |
| `contact_slip` | `0.00001` | `0.0` | 0 or more | `0.0` brings the tipping back. With `0.0001`, 1 of 16 blocks fell at 6 N in a small, fast copy of the lift and swing |
| `probe_force` | `2.0` N | `1.8` | 1.74 to 2.05 | Changes the weight test. Below it, light blocks may slip. Above it, raise `soft_probe_max_force` too, up to 2.13 |
| `regrasp_force` | `4.5` N | `5.0` | 4.22 up to below `heavy_carry_force` | Second grip after a slip. In a [small test](decisions/005-heavy-grip-at-7-newtons.md), 5.5 made tilting worse |
| `soft_carry_force` | `3.0` N | `2.5` | above 2.05, below `regrasp_force` | Gentler carry for soft, light blocks |
| `soft_eps_threshold` | `0.06` | `0.04` | useful from 0.035 to 0.095 | Lower: more blocks count as soft. The range is calculated for the training blocks |
| `slip_threshold` | `5.5` px | `4.0` | useful above 2.1 | Lower: more blocks count as heavy |
| `swing_to_bin_duration` | `2.5` s | `4.0` | keep above 0, not checked | Slower swing. Did not cure the tipping |
| `policy_action_timeout` | `10.0` s | `5.0` | above 0 | How long a silent policy may block an episode |

For example, to go back to 6 N, change only this line:

```yaml
heavy_carry_force: 6.0 # N, heavy or stiff blocks
```

`friction_mu`, the masses and the arena sizes are under `fixed`, because they describe the
simulated world and must match the URDF and SDF files.

## Sim-to-real gap

These are the places where I expect a real arm to differ most, biggest risks first.

| In the simulator | On a real arm | What it could do |
|---|---|---|
| Friction is always 0.8. This value is assumed, not measured | Depends on material, dust, wear and pressure | The weight test only works for friction of about 0.59 to 0.98. Outside that, light blocks slip or heavy ones don't. `params.yaml` accepts only 0.75 to 0.85, to keep a margin here and at the second grip |
| The block is moved by at most 10 mm and always faces the arm | A few centimetres off and at any angle | The block tilts while it is lifted. See [005](decisions/005-heavy-grip-at-7-newtons.md) |
| Rigid, flat pads that touch at points | Rubber that bends and touches over an area | A real pad [resists turning better](https://roam.me.columbia.edu/sites/default/files/content/papers/haptics07_contact.pdf), so tipping should be rarer |
| Two fingers with perfect force control at 1 kHz | One motor moves both fingers through gears, with backlash and friction | 2 N at the motor is not 2 N at the pad. The force has to be calibrated |
| The model reads an exact force for each finger and an exact torque for each joint | Both are estimates from motor current, and one motor drives both fingers | The model gets inputs it never saw in training |
| Friction starts and slides with the same value | Often sticks first, then slides more easily | The first slip can be sudden and larger |
| A little picture noise, constant light, exact cameras | Shadows, blur, reflections, cameras that move a little | A 5.5 px threshold can be crossed by camera noise alone |
| Blocks are perfect springs with 8 mm of travel | Foam and rubber react slowly and not evenly | The measured softness depends on squeeze time |
| The arm follows its path almost perfectly | It bends and lags with 0.5 kg at the tip | OpenManipulator-X is [rated for 0.5 kg](https://emanual.robotis.com/docs/en/platform/openmanipulator_x/specification/), and training blocks go up to 0.55 kg |

Before I try this on a real arm, I would:

1. Measure the friction between the pads and the blocks.
2. Calibrate motor current against the real force at the pads.
3. Repeat the 2 N weight test alone, without carrying anything.
4. Start with a 6 N grip or less, and blocks under 0.5 kg.
5. Repeat every test with the block moved and turned a little.

## Known limits

I know about these limits and have not solved them.

**Shield and tracker**

- The first-touch cap ends after 2 s. If the finger gap was never measured, `apply_force_rules`
  then allows up to 7 N on a block whose softness is unknown. This matters for a policy; the expert
  stays at 0.3 N and gives up after 3 s.
- An old grip can be measured as new. `clear_reference` forgets the finger gap, but not that
  the fingers were still. A picture that arrives before the next joint message can set the
  reference again from the slipped grip. I reproduced this with a small C++ test.
- Only the end points of a step are checked against the floor. On the way, the fingertips can
  dip lower than the 24 mm limit. I tested 40,752 random policy steps near the floor, and 268 did,
  at worst down to 11 mm above the table. The expert's own moves from the approach to the bin stay
  above 32 mm.
- A block that turns in the grip is not noticed. `is_grip_lost` only sees fingers that closed
  completely.
- Silent joint data is not noticed. The executor keeps using the last `/joint_states` message,
  whatever its age. `metrics_max_age` only covers camera measurements.

**Expert**

- The arm does not stop when the block slips. `make_arm_step` ends the lift inside the expert,
  but sends no new path, so the arm keeps lifting until the next move is sent. The recorded command
  says that it stopped, and training labels are made from that command.

**Learning**

- The model sometimes grips too weakly. In all 11 failed runs it carried the block with 3 or
  4.5 N instead of 7 N.
