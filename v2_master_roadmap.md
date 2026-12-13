# Visual-Haptics VLA v2 — Industry C++17 & Real-URDF Master Roadmap

> [!IMPORTANT]
> **Industry Robotics Split:**
> - **Modern C++17 owns 100% of the real-time robot stack:** General URDF $SE(3)$ Kinematics & Damped-Least-Squares Jacobian IK (`urdfdom` + `Eigen3`), Haptic Belief Tracker, 50 Hz Simplex Control-Barrier Safety Shield, Expert Demonstrator FSM, 1 kHz `ros2_control` Gripper Centering Controller, and Single-Process Zero-Copy Dual-Camera Vision.
> - **URDF is the mechanical Single Source of Truth:** TCP frames (`gripper_pad_center_link`, `gripper_tip_link`), collision pads, and joint limits live in `vh_description` Xacro — **zero** robot link offsets are ever hardcoded in C++ or Python.
> - **Python is used strictly where industry uses Python:** `system_spec.toml` validation, `gz.transport13` episode supervision & atomic dataset writing, PyTorch `RT1Lite` training, and the untrusted 5 Hz ONNX inference client (whose outputs are still gated at 50 Hz by the C++17 Simplex Shield).

## 1. v2 System Architecture (5 Clean Packages)

```mermaid
flowchart TD
    SPEC["system_spec.toml\n(Physics & Control Single Source of Truth)"] --> CTRL
    SPEC --> PERC
    SPEC --> VLA
    DESC["1. vh_description\nReal Robot URDF/Xacro (TCP frames, eq-damped pads)\n+ Mystery Block SDF/Xacro"] --> CTRL
    DESC --> GZ

    subgraph SIM["Gazebo Harmonic + 1 kHz ros2_control"]
        GZ["Gazebo DART 1 ms Physics + Dual RGB Cams"]
        GCC["GripperCenteringController (C++17, 1 kHz)\n• u_L + u_R = -2F invariant\n• Command-timeout fail-safe watchdog"]
        ARM["JointTrajectoryController (100 Hz)"]
    end

    subgraph PERC["4. vh_perception (C++17 Single-Process Zero-Copy)"]
        SYNC["ApproxTime Sync + 224x224 Canvas Stitcher"]
        BLOB["Stateless HSV Geometry + Border Margin Check\nVALID | NOT_FOUND | OCCLUDED | FOV_CLIPPED"]
        SYNC --> BLOB
    end

    subgraph CTRL["3. vh_control (Modern C++17 Real-Time Core & Simplex Node)"]
        KIN["UrdfKinematics (Eigen3 + urdfdom)\nGeneral SE(3) FK, 6xN Jacobian & DLS IK"]
        HT["HapticTracker (C++17)\nStamp-deterministic W0 latch, eps_vis, dy_rel"]
        EXP["ExpertFsm (C++17)\nTask-space waypoints via UrdfKinematics IK"]
        SHIELD["SimplexShield & ExecutorNode (C++17, 50 Hz)\n• Setpoint Integration + F6 Velocity Spline\n• URDF SE(3) Floor Barrier + Wind-Up Clamp\n• Rule-A Haptic Force Guardrail"]
        KIN --> EXP
        KIN --> SHIELD
        HT --> EXP
        HT --> SHIELD
        EXP -. "Expert Mode (In-Process C++)" .-> SHIELD
    end

    subgraph VLA["5. vh_vla (Python ML & Sim Orchestration)"]
        ONNX["5 Hz ONNX Policy Client\n(Untrusted ML Brain)"]
        SUP["arena_supervisor.py\n• In-process gz.transport13 spawner & pose check\n• Live RTF & z_min watchdog\n• Atomic .tmp -> episode_XXXXX writer"]
        TRAIN["PyTorch RT1Lite + Rule-A Physics Loss\n4 GB AMP + Precise BatchNorm + ONNX Export"]
    end

    IFACE["2. vh_interfaces\nTyped Enum .msg & .srv Contracts"] -.-> CTRL
    IFACE -.-> PERC
    IFACE -.-> VLA

    ONNX -. "Policy Mode (DesiredAction.msg)" .-> SHIELD
    GZ -->|"cam_side + cam_top"| SYNC
    BLOB -->|"ProbeObservation.msg"| SHIELD
    SYNC -->|"224x224 Canvas"| ONNX
    SYNC -->|"224x224 Canvas"| SUP
    SHIELD -->|"Safe JointTrajectory"| ARM
    SHIELD -->|"Safe Force"| GCC
    SUP <-->|"StartEpisode.srv + Status"| SHIELD
    SUP <-->|"gz.transport13"| GZ
```

---

## 2. Step-by-Step Build-It-Yourself Curriculum

> **Workflow Rule:** Edit code **outside** the container in `C:\Projects\VLA_Haptic` (VS Code). Build, test (`colcon build`, `colcon test`, `unittest`), and run **inside** the container (`vla@...:/workspace/ws$`). All source lines **≤ 100 characters**.

### Phase 0 & 1 — Foundation, Master Config & Real Robot Description
- [x] **Step 0:** Git repo (`peeyushkumarmisra/VLA-Visual-Haptics`), CRLF guards, Docker + ROS 2 Jazzy + Gazebo Harmonic + CUDA container verified
- [x] **Step 1:** Master Config (`system_spec.toml`) + Python Negative-Space Contracts (`contracts.py`)
- [x] **Step 2:** Real Robot & Object Description Package (`vh_description` — modular OpenManipulator-X Xacro with URDF TCP frames & flat pads, compliant Mystery Block SDF Xacro, and automated `xacro` physics/inertia test suite)
- [x] **Step 3:** Strongly-Typed ROS 2 Interfaces Package (`vh_interfaces` — `ProbeObservation.msg`, `DesiredAction.msg`, `ExecutorStatus.msg`, `StartEpisode.srv`)

### Phase 2 — Modern C++17 Sans-I/O Robotics Core (`vh_control` Core Library + GoogleTests)
- [ ] **Step 4 (Current):** C++17 Negative-Space Contracts & Zero-Default `system_spec.toml` Loader (`vh_control/core/contracts.hpp`, `system_config.hpp/.cpp` + GTest)
- [ ] **Step 5:** General URDF $SE(3)$ Forward Kinematics, $6 \times N$ Geometric Jacobian, Damped-Least-Squares IK & Control-Barrier Workspace Shield (`urdf_kinematics.hpp/.cpp` — tested against the real `vh_description` URDF!)
- [ ] **Step 6:** C++17 Stamp-Deterministic Haptic Tracker & Unified Simplex Force/Trajectory Shield (`haptic_tracker.hpp/.cpp`, `simplex_shield.hpp/.cpp` + GTest)
- [ ] **Step 7:** C++17 Task-Space Expert Demonstrator FSM + Mock Physics Plant Fuzz Suite (`expert_fsm.hpp/.cpp`, `mock_plant.hpp` + 200-episode C++ GTest fuzzing)

### Phase 3 — Real-Time 1 kHz C++ Controller, Zero-Copy C++ Vision & Gazebo Bringup
- [ ] **Step 8:** 1 kHz C++17 `GripperCenteringController` (`ros2_control` plugin with command-timeout watchdog) & 50 Hz C++17 `SimplexExecutorNode`
- [ ] **Step 9:** Single-Process Zero-Copy C++17 Stitcher + Stateless FOV-Aware HSV Geometry Node (`vh_perception`)
- [ ] **Step 10:** Gazebo Harmonic Sorting Arena Bringup + In-Process `gz.transport13` Episode Supervisor, Watchdog & Atomic Dataset Pipeline (`arena_supervisor.py`, `audit_dataset.py`)

### Phase 4 — Physics-Informed RT-1 Lite VLA & Closed-Loop C++-Shielded Evaluation
- [ ] **Step 11:** Action Tokenizer, Window Dataset, FiLM-TokenLearner-Transformer (`RT1Lite`) & Rule-A Physics Loss
- [ ] **Step 12:** 4 GB-Safe AMP Training (with Precise BatchNorm), ONNX Export & Closed-Loop Evaluation (5 Hz ONNX client -> 50 Hz C++17 Simplex Shield)
