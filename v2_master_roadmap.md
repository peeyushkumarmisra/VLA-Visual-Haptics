# Visual-Haptics VLA v2 — Master Architecture & Step-by-Step Roadmap

> [!IMPORTANT]
> **Design Philosophy:** Lightweight (only **4 packages, 3 runtime processes**, zero bloated third-party frameworks) + Failure-Proof (**Negative Space Programming**, **Parse Don't Validate**, **Sans-I/O Functional Core**, and a **Unified Simplex Safety Executor** shared by both the Expert and the Neural Policy).

## 1. v2 System Architecture

```mermaid
flowchart TD
    CFG["system_spec.toml\n(Single Source of Truth + Physics Invariants)"] --> SIM
    CFG --> PERC
    CFG --> CORE

    subgraph SIM["1. vh_sim (Gazebo Harmonic + 1 kHz ros2_control)"]
        GZ["Gazebo DART Physics + Dual RGB Cams"]
        GCC["GripperCenteringController (1 kHz C++17)\n• Zero hidden defaults\n• u_L + u_R = -2F invariant\n• Command-timeout fail-safe"]
        ARM["JointTrajectoryController (100 Hz)"]
    end

    subgraph PERC["2. vh_perception (Single-Process Zero-Copy C++17)"]
        SYNC["ApproxTime Sync + 224x224 Canvas Stitcher"]
        BLOB["Stateless HSV Geometry + Border Margin Check\nOutputs: VALID | NOT_FOUND | OCCLUDED | FOV_CLIPPED"]
        SYNC --> BLOB
    end

    subgraph BRAIN["3. vh_vla (Sans-I/O Functional Core + Thin ROS Shell)"]
        subgraph CORE["Pure Functional Core (Zero ROS / Zero Threads)"]
            HT["HapticTracker\nStamp-deterministic W0 latch, eps_vis, dy_rel"]
            EXP["ExpertPolicy (Pure FSM)"]
            VLA["OnnxVlaPolicy (RT-1 Lite)"]
            SHIELD["SimplexExecutor & Safety Shield\n• Setpoint Integration + Velocity Spline\n• URDF-verified FK Floor + Windup Clamp\n• Rule-A Force Guardrail"]
            HT --> EXP
            HT --> SHIELD
            EXP -. "Phase 2" .-> SHIELD
            VLA -. "Phase 4" .-> SHIELD
        end
        SHELL["executor_node.py (Single-Lock Imperative Shell)"]
        SUP["arena_supervisor.py\n• In-process gz.transport13 spawner & pose check\n• Live RTF & z_min watchdog\n• Atomic .tmp -> episode_XXXXX writer"]
    end

    GZ -->|"cam_side + cam_top"| SYNC
    BLOB -->|"ProbeObservation.msg"| SHELL
    SYNC -->|"224x224 Canvas"| SHELL
    SHELL <--> CORE
    SHELL -->|"Trajectories + Safe Force"| ARM
    SHELL -->|"Safe Force"| GCC
    SUP -->|"StartEpisode.srv (carries EpisodeSpec)"| SHELL
    SUP <-->|"gz.transport13"| GZ
```

## 2. How Every v1 Failure Mode Is Eliminated

| v1 Failure / Patch | Root Cause in v1 | Structural Fix in v2 |
|---|---|---|
| Train/Eval action skew (`F5`, `F6`) | Logger recorded *measured* joint deltas; policy integrated *commanded* setpoints | Expert & VLA Policy emit identical `DesiredAction` into one shared `SimplexExecutor`; logger records exact commands |
| Table penetration & RTF 0.05 (`F7`) | Policy pushed tip `< 0 m`; hardcoded magic link lengths in `live_inference_node.py` | `kinematics.py` parses/verifies link transforms against the URDF and projects unsafe commands inside `SimplexExecutor` |
| Async `W0` latch race (`F2`, `F3`) | `/probe/latch_reference` `Trigger` RPC latched arbitrary frame on arrival | `vh_perception` is 100% stateless; `HapticTracker` latches `W0` locally on the exact contact-settled frame timestamp |
| False slip during soft carry | `cam_side` top border cropped block -> shifted centroid down -> fake `dy_rel > 6 px` | `vision_geometry.cpp` checks bounding-box border margins and emits `STATUS_FOV_CLIPPED` explicitly |
| Config drift (`K=150` vs `400`, `5 N` vs `7 N`) | Duplicated defaults across C++, Python, YAML, and `.msg` strings | Zero fallback defaults in code; all physics/prompts/limits validated once from `system_spec.toml` |
| Corrupted episodes / `meta.json` polling | Multi-node race writing `NaN`s and polling disk for `meta.json` | Atomic staging directory `.tmp_episode_XXXXX/` + zero-`NaN` pre-commit assertions + `os.replace()` |
| `gz` CLI 30s hangs & bash `pkill` scripts | `subprocess.run(["gz", ...])` + regex parsing stdout + `ps \| grep` | Direct in-process `gz.transport13` protobuf calls & built-in RTF/`z_min` health monitor |

---

## 3. 12-Step Build-It-Yourself Curriculum

### Phase 1 — Pure Sans-I/O Core & Offline Physics Fuzzing (No ROS/Gazebo Needed)
- [ ] **Step 1 (Current):** Clean-slate workspace setup + Master Config (`system_spec.toml`) + Negative-Space Contracts & Domain Types (`contracts.py`)
- [ ] **Step 2:** URDF-Verified Forward Kinematics & Workspace Safety Envelope (`kinematics.py`)
- [ ] **Step 3:** Stamp-Deterministic Haptic Belief Tracker (`haptic_tracker.py`)
- [ ] **Step 4:** Unified Simplex Action Executor & Haptic Force Shield (`simplex_executor.py`)
- [ ] **Step 5:** Pure-Function Expert Policy + 1-Second Mock Physics Plant & Fuzz Suite (`expert_policy.py`, `mock_plant.py`, `test_core_fuzz.py`)

### Phase 2 — Typed ROS 2 Contracts, 1 kHz Controller & Zero-Copy Vision
- [ ] **Step 6:** Strongly-Typed Enum ROS 2 Interfaces (`vh_interfaces`)
- [ ] **Step 7:** Negative-Space 1 kHz `GripperCenteringController` & Sim Arena Bringup (`vh_sim`)
- [ ] **Step 8:** Single-Process Zero-Copy Stitcher + FOV-Aware Geometry Node (`vh_perception`)

### Phase 3 — Thin ROS 2 Shell, Native `gz.transport` Supervisor & Atomic Data Pipeline
- [ ] **Step 9:** Single-Lock ROS 2 Imperative Shell (`executor_node.py`)
- [ ] **Step 10:** In-Process `gz.transport13` Episode Supervisor, Watchdog & Atomic Dataset Writer + Gate Audit (`arena_supervisor.py`, `audit_dataset.py`)

### Phase 4 — Physics-Informed RT-1 Lite VLA & Closed-Loop Evaluation
- [ ] **Step 11:** Action Tokenizer, Window Dataset, FiLM-TokenLearner-Transformer (`RT1Lite`) & Rule-A Physics Loss
- [ ] **Step 12:** 4 GB-Safe AMP Training (with Precise BatchNorm), ONNX Export & Plug-and-Play Closed-Loop Evaluation
