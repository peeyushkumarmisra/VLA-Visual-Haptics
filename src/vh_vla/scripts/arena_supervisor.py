#!/usr/bin/env python3
"""
arena_supervisor.py
What:  Crash-atomic Gazebo Harmonic + ROS 2 episode supervisor, watchdog, pose oracle and 5 Hz
       demonstration dataset writer for MODE_EXPERT collection, MODE_POLICY evaluation and
       MODE_DAGGER collection, where the policy drives and the expert labels every state.
Core:  _sample_intervals, build_schedule, corrective_actions, _img_to_bgr
Shell: ArenaSupervisor (Gazebo gz.transport13 spawn/stats/poses, ROS 2 service/topics, atomic IO)
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rclpy
import xacro
from ament_index_python.packages import get_package_share_directory
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.world_stats_pb2 import WorldStatistics
from gz.transport13 import Node as GzNode
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from vh_vla.core.contracts import BinId, MassClass, PromptId, StiffnessClass, SystemConfig

from vh_interfaces.msg import ExecutorStatus
from vh_interfaces.srv import StartEpisode

ROBOT_LINKS = frozenset(
    {"link1", "link2", "link3", "link4", "link5", "gripper_left_link", "gripper_right_link"}
)
CRITICAL_DAMPING_FACTOR = 2.0
NS_TO_SEC = 1.0e-9
HALF_FACTOR = 0.5
GZ_REMOVE_TIMEOUT_MS = 2500
GZ_CREATE_TIMEOUT_MS = 5000
GZ_SUBPROC_TIMEOUT_S = 30
WATCHDOG_EXIT_CODE = 3
MIN_TRANSITION_STEPS = 2
MIN_USABLE_STEPS = 10
TRAIN_SCHEDULE_SEED = 1234
EVAL_SCHEDULE_SEED = 5678
DEFAULT_EPISODES_PER_CELL = 20
ROUND_STIFFNESS_DIGITS = 2
ROUND_PHYSICS_DIGITS = 4
VARIATION_SEED_OFFSET = 1_000_003
MAX_VARIATION_SEED = 2**32 - 1
JSON_INDENT = 2
ZERO_EPS = 0
TERMINAL_PHASES = (ExecutorStatus.PHASE_DONE, ExecutorStatus.PHASE_FAILED)
MODE_CONSTANTS = {
    "expert": StartEpisode.Request.MODE_EXPERT,
    "policy": StartEpisode.Request.MODE_POLICY,
    "dagger": StartEpisode.Request.MODE_DAGGER,
}
RESTING_PHASES = (ExecutorStatus.PHASE_IDLE, *TERMINAL_PHASES)


class EpisodeFaultError(RuntimeError):
    """One episode broke (rejected, timed out or block fell); the run itself can go on."""


def _resolve_params_yaml(explicit_path: str | None) -> Path:
    """
    Purpose:    Resolves the single-source-of-truth params.yaml path from CLI, installed share,
                or repository root.
    Input:      explicit_path str | None, optional CLI override path.
    Output:     Path pointing to an existing params.yaml file.
    Complexity: O(d) time, O(1) memory, d = directory depth.
    Hazards:    FileNotFoundError if params.yaml cannot be located in any standard path.
    """
    if explicit_path:
        path = Path(explicit_path)
        if path.is_file():
            return path
        raise FileNotFoundError(f"params.yaml not found at {path}")
    installed = Path(get_package_share_directory("vh_vla")) / "config" / "params.yaml"
    if installed.is_file():
        return installed
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "params.yaml"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"params.yaml not found at {installed} or any parent directory")


def _sample_intervals(
    rng: random.Random, intervals: tuple[tuple[float, float], ...], log_scale: bool
) -> float:
    """
    Purpose:    Samples uniformly (in linear or log space) across disjoint physical intervals.
    Input:      rng random.Random, intervals tuple of (low, high) pairs, log_scale bool.
    Output:     float sampled value inside one of the given intervals.
    Complexity: O(n) in number of intervals n.
    Hazards:    ValueError when log_scale is True and any interval bound is <= 0.
    """
    weights = [(math.log(hi) - math.log(lo)) if log_scale else (hi - lo) for lo, hi in intervals]
    low, high = rng.choices(intervals, weights=weights, k=1)[0]
    if log_scale:
        return math.exp(rng.uniform(math.log(low), math.log(high)))
    return rng.uniform(low, high)


def build_schedule(
    cfg: SystemConfig,
    split: str,
    episodes_per_cell: int,
    seed: int,
    jitter_block: bool,
    disturb_expert: bool,
) -> list[dict[str, Any]]:
    """
    Purpose:    Pre-samples a balanced (prompt x stiffness x mass) episode schedule strictly from
                params.yaml intervals and critical damping ratio. Block position and disturbance
                seed come from their own generator, so they never change the physics draws.
    Input:      cfg SystemConfig, split ("train" or "eval"), episodes_per_cell int, seed int,
                jitter_block bool, disturb_expert bool.
    Output:     list[dict[str, Any]] shuffled schedule with physical parameters, target bin,
                block_xy_m in m, block_yaw_rad and variation_seed (0 = no disturbance). The block
                faces the arm, because the arm has no joint to turn the gripper to the block.
    Complexity: O(E) time and memory in total episodes E = 16 * episodes_per_cell.
    Hazards:    None.
    """
    rng = random.Random(seed)
    var_rng = random.Random(seed + VARIATION_SEED_OFFSET)
    is_train = split == "train"
    stiff_map = {
        StiffnessClass.SOFT: cfg.train_soft if is_train else cfg.eval_soft,
        StiffnessClass.STIFF: cfg.train_stiff if is_train else cfg.eval_stiff,
    }
    mass_map = {
        MassClass.LIGHT: cfg.train_light_mass if is_train else cfg.eval_light_mass,
        MassClass.HEAVY: cfg.train_heavy_mass if is_train else cfg.eval_heavy_mass,
    }

    cells = list(
        itertools.product(
            (PromptId.P_STIFF_0, PromptId.P_STIFF_1, PromptId.P_MASS_0, PromptId.P_MASS_1),
            (StiffnessClass.SOFT, StiffnessClass.STIFF),
            (MassClass.LIGHT, MassClass.HEAVY),
        )
    )
    seq = [cell for cell in cells for _ in range(episodes_per_cell)]
    rng.shuffle(seq)

    axis_x, axis_y = cfg.supervisor.arm_axis_xy
    schedule: list[dict[str, Any]] = []
    for ep_id, (p_id, s_cls, m_cls) in enumerate(seq):
        k_val = _sample_intervals(rng, stiff_map[s_cls], log_scale=True)
        m_val = _sample_intervals(rng, mass_map[m_cls], log_scale=False)
        # CONTRACT
        c_val = (
            CRITICAL_DAMPING_FACTOR
            * cfg.supervisor.block_damping_ratio
            * math.sqrt(k_val * cfg.plate_mass)
        )
        rule = cfg.prompts[p_id]
        tgt_bin = rule.target_bin_for(s_cls, m_cls)
        jitter = cfg.supervisor.spawn_jitter_xy
        offset_xy = [var_rng.uniform(-jitter, jitter) for _ in range(cfg.spatial_xy_dim)]
        drawn_seed = var_rng.randint(1, MAX_VARIATION_SEED)
        block_xy = [
            round(base + (off if jitter_block else 0.0), ROUND_PHYSICS_DIGITS)
            for base, off in zip(
                cfg.supervisor.spawn_xyz[: cfg.spatial_xy_dim], offset_xy, strict=True
            )
        ]
        schedule.append(
            {
                "episode_id": ep_id,
                "prompt_id": int(p_id),
                "prompt_name": p_id.name,
                "prompt_text": rule.text,
                "stiffness_class": "soft" if s_cls == StiffnessClass.SOFT else "stiff",
                "mass_class": "light" if m_cls == MassClass.LIGHT else "heavy",
                "stiffness_n_per_m": round(k_val, ROUND_STIFFNESS_DIGITS),
                "damping_n_s_per_m": round(c_val, ROUND_PHYSICS_DIGITS),
                "mass_kg": round(m_val, ROUND_PHYSICS_DIGITS),
                "target_bin": "blue" if tgt_bin == BinId.BLUE else "red",
                "target_bin_id": int(tgt_bin),
                "block_xy_m": block_xy,
                "block_yaw_rad": round(
                    math.atan2(block_xy[1] - axis_y, block_xy[0] - axis_x), ROUND_PHYSICS_DIGITS
                ),
                "variation_seed": drawn_seed if disturb_expert else 0,
            }
        )
    return schedule


def corrective_actions(
    q_ref: np.ndarray, q_cmd: np.ndarray, force: np.ndarray, max_step_rad: float
) -> np.ndarray:
    """
    Purpose:    Labels every step with the move back to the clean expert path, so a disturbed arm
                shows how to correct itself. Without disturbance this is the plain command step.
    Input:      q_ref (T, dof) clean pose in rad, q_cmd (T, dof) executed pose in rad,
                force (T,) safe grip force in N, max_step_rad float, limit the executor applies.
    Output:     np.ndarray (T, dof + 1), joint steps in rad and next grip force in N. The last
                row has no next step and stays zero.
    Complexity: O(T) time and memory.
    Hazards:    ValueError if the arrays have different lengths.
    """
    n_steps, arm_dof = q_cmd.shape
    action = np.zeros((n_steps, arm_dof + 1), dtype=np.float64)
    if n_steps >= MIN_TRANSITION_STEPS:
        action[:-1, :arm_dof] = np.clip(q_ref[1:] - q_cmd[:-1], -max_step_rad, max_step_rad)
        action[:-1, arm_dof] = force[1:]
    return action


def shadow_actions(
    q_label: np.ndarray, q_cmd: np.ndarray, force_label: np.ndarray, max_step_rad: float
) -> np.ndarray:
    """
    Purpose:    Labels every state the policy visited with the step the expert would take from it.
    Input:      q_label (T, dof) expert pose one policy period ahead in rad, q_cmd (T, dof)
                commanded pose in rad, force_label (T,) grip force the expert wants in N,
                max_step_rad float, limit the executor applies.
    Output:     np.ndarray (T, dof + 1), joint steps in rad and next grip force in N, as in
                corrective_actions. The last row repeats its own force.
    Complexity: O(T) time and memory.
    Hazards:    ValueError if the arrays have different lengths.
    """
    steps = np.clip(q_label - q_cmd, -max_step_rad, max_step_rad)
    next_force = np.concatenate([force_label[1:], force_label[-1:]])
    return np.concatenate([steps, next_force[:, None]], axis=1)


def label_is_trusted(
    st: ExecutorStatus,
    ep: dict[str, Any],
    block_xyz: tuple[float, float, float] | None,
    cfg: SystemConfig,
) -> bool:
    """
    Purpose:    Checks one expert label against the true block. A badly driven probe can make the
                labelling expert judge the block wrong, and it does not notice a pushed block.
                Used for the data only.
    Input:      st ExecutorStatus, ep schedule entry with the true block, block_xyz latest block
                position in m or None, cfg SystemConfig.
    Output:     bool, False when the label is invalid, steers to a spot the block was pushed away
                from, follows a wrong judgement or squeezes a soft and light block harder than
                soft_carry_force.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Only meaningful in MODE_DAGGER, label_valid is false in the other modes.
    """
    if not st.label_valid:
        return False
    if block_xyz is not None and st.shadow_phase == ExecutorStatus.PHASE_APPROACH:
        shift_m = math.dist(block_xyz[: cfg.spatial_xy_dim], ep["block_xy_m"])
        if shift_m > cfg.supervisor.label_block_shift_max:
            return False
    soft, light = ep["stiffness_class"] == "soft", ep["mass_class"] == "light"
    stiffness = ExecutorStatus.STIFFNESS_SOFT if soft else ExecutorStatus.STIFFNESS_STIFF
    mass = ExecutorStatus.MASS_LIGHT if light else ExecutorStatus.MASS_HEAVY
    unknown = ExecutorStatus.CLASS_UNKNOWN
    judged_right = st.decided_stiffness in (unknown, stiffness) and st.decided_mass in (
        unknown,
        mass,
    )
    return judged_right and not (soft and light and st.force_label_n > cfg.soft_carry_force)


def _img_to_bgr(msg: Image, channels: int) -> np.ndarray:
    """
    Purpose:    Converts an incoming RGB8 ROS Image message into a contiguous OpenCV BGR array.
    Input:      msg sensor_msgs.msg.Image and channels int (3 for RGB8).
    Output:     np.ndarray uint8 BGR image of shape (height, width, channels).
    Complexity: O(W * H) time and memory.
    Hazards:    ValueError if raw image buffer size does not match height * step.
    """
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    rgb = raw[:, : msg.width * channels].reshape(msg.height, msg.width, channels)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class ArenaSupervisor(Node):
    """Coordinates block spawning, watchdogs, episode lifecycle and atomic 5 Hz dataset writes."""

    def __init__(self, args: argparse.Namespace) -> None:
        """
        Purpose:    Loads params.yaml, subscribes to Gazebo stats/poses and ROS canvas/status
                    topics, and creates the 5 Hz sampling timer.
        Input:      args argparse.Namespace from CLI.
        Output:     Initialized ArenaSupervisor node.
        Complexity: O(n) in params.yaml size.
        Hazards:    FileNotFoundError or ContractViolationError on invalid params.yaml.
        """
        super().__init__(
            "arena_supervisor",
            parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)],
        )
        self.args = args
        desc_share = Path(get_package_share_directory("vh_description"))
        self.cfg = SystemConfig.from_yaml(_resolve_params_yaml(args.params))
        self.block_xacro = str(desc_share / "urdf" / "mystery_block.sdf.xacro")
        self.bin_centers_m = {
            BinId.BLUE: (self.cfg.expert.blue_bin_xy[0], self.cfg.expert.blue_bin_xy[1]),
            BinId.RED: (self.cfg.expert.red_bin_xy[0], self.cfg.expert.red_bin_xy[1]),
        }

        self.lock = threading.Lock()
        self.latest_canvas: Image | None = None
        self.latest_status: ExecutorStatus | None = None
        self.gz_rtf: float | None = None
        self.gz_zmin: float | None = None
        self.gz_block_xyz: tuple[float, float, float] | None = None

        self.recording = False
        self.awaiting_start = False
        self.active_episode_id: int | None = None
        self.active_episode: dict[str, Any] = {}
        self.frames_bgr: list[np.ndarray] = []
        self.step_rows: list[dict[str, Any]] = []
        self.dropped_frames = 0

        qos_depth = self.cfg.perception.qos_depth
        self.create_subscription(Image, "/perception/stitched_canvas", self._on_canvas, qos_depth)
        self.create_subscription(ExecutorStatus, "/control/status", self._on_status, qos_depth)
        self.start_cli = self.create_client(StartEpisode, "/control/start_episode")
        self.create_timer(1.0 / self.cfg.policy_rate, self._on_sample_tick)

        self.gz = GzNode()
        self.gz.subscribe(WorldStatistics, f"/world/{args.world}/stats", self._on_gz_stats)
        self.gz.subscribe(Pose_V, f"/world/{args.world}/dynamic_pose/info", self._on_gz_poses)

    def _on_gz_stats(self, msg: WorldStatistics) -> None:
        """
        Purpose:    Caches the latest Gazebo real-time factor for watchdog monitoring.
        Input:      msg gz.msgs10.world_stats_pb2.WorldStatistics.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        with self.lock:
            self.gz_rtf = float(msg.real_time_factor)

    def _on_gz_poses(self, msg: Pose_V) -> None:
        """
        Purpose:    Tracks mystery_block 3D position and minimum Z across robot links and block.
        Input:      msg gz.msgs10.pose_v_pb2.Pose_V.
        Output:     None.
        Complexity: O(P) over published Gazebo poses P.
        Hazards:    None.
        """
        lowest: float | None = None
        block_xyz: tuple[float, float, float] | None = None
        for pose in msg.pose:
            if pose.name == "mystery_block":
                block_xyz = (
                    float(pose.position.x),
                    float(pose.position.y),
                    float(pose.position.z),
                )
            if pose.name in ROBOT_LINKS or pose.name == "mystery_block":
                lowest = pose.position.z if lowest is None else min(lowest, pose.position.z)
        with self.lock:
            if lowest is not None:
                self.gz_zmin = float(lowest)
            if block_xyz is not None:
                self.gz_block_xyz = block_xyz

    def _on_canvas(self, msg: Image) -> None:
        """
        Purpose:    Stores the latest 224x224 stitched camera canvas thread-safely.
        Input:      msg sensor_msgs.msg.Image.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        with self.lock:
            self.latest_canvas = msg

    def _on_status(self, msg: ExecutorStatus) -> None:
        """
        Purpose:    Stores the latest 50 Hz ExecutorStatus telemetry thread-safely. After a start
                    request, drops leftovers of the previous episode until the new one moves.
        Input:      msg vh_interfaces.msg.ExecutorStatus.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        with self.lock:
            if self.awaiting_start:
                if msg.episode_id != self.active_episode_id or msg.phase in RESTING_PHASES:
                    return
                self.awaiting_start = False
            self.latest_status = msg

    def _on_sample_tick(self) -> None:
        """
        Purpose:    Samples one synchronized 5 Hz observation frame and ExecutorStatus row during
                    active episode recording, rejecting stale or duplicate-timestamp frames.
        Input:      None.
        Output:     None.
        Complexity: O(W * H) when encoding one canvas frame.
        Hazards:    Increments dropped_frames if canvas is missing or exceeds cfg.max_frame_age.
        """
        with self.lock:
            if not self.recording:
                return
            ep_id = self.active_episode_id
            img = self.latest_canvas
            st = self.latest_status
            block_xyz = self.gz_block_xyz
        if st is None or st.episode_id != ep_id:
            return
        if img is None:
            self.dropped_frames += 1
            return
        now = self.get_clock().now()
        t_sim = now.nanoseconds * NS_TO_SEC
        if self.step_rows and (t_sim - self.step_rows[-1]["t_sim"]) < (
            HALF_FACTOR / self.cfg.policy_rate
        ):
            return
        age_s = (now - Time.from_msg(img.header.stamp)).nanoseconds * NS_TO_SEC
        # NEGATIVE SPACE
        if age_s > self.cfg.max_frame_age:
            self.dropped_frames += 1
            return
        self.frames_bgr.append(_img_to_bgr(img, self.cfg.ml.image_channels))
        self.step_rows.append(
            {
                "t_sim": t_sim,
                "q_cmd": list(st.q_cmd_rad),
                "q_ref": list(st.q_ref_rad),
                "q_meas": list(st.q_measured_rad),
                "joint_torque": list(st.joint_torque_nm),
                "pad_xyz": list(st.pad_xyz_m),
                "fingers": list(st.finger_pos_m),
                "finger_force": list(st.finger_force_n),
                "safe_force": float(st.safe_force_n),
                "req_force": float(st.requested_force_n),
                "phase": int(st.shadow_phase if self.args.mode == "dagger" else st.phase),
                "q_label": list(st.q_label_rad),
                "force_label": float(st.force_label_n),
                "label_valid": label_is_trusted(st, self.active_episode, block_xyz, self.cfg),
                "shield_rule": int(st.shield_rule),
                "probe_status": int(st.probe_status),
                "eps_vis": float(st.eps_vis),
                "dy_rel": float(st.dy_rel_px),
            }
        )

    def _respawn_block(self, ep: dict[str, Any]) -> None:
        """
        Purpose:    Removes any previous mystery_block, expands mystery_block.sdf.xacro with this
                    episode's hidden physics, and spawns it on the pedestal via gz.transport13.
        Input:      ep dict containing mass_kg, stiffness_n_per_m, damping_n_s_per_m,
                    block_xy_m and block_yaw_rad.
        Output:     None.
        Complexity: O(n) in Xacro expansion size plus Gazebo settle delays.
        Hazards:    subprocess.CalledProcessError if both gz.transport and CLI fallback fail.
        """
        sup = self.cfg.supervisor
        req_rm = Entity(name="mystery_block", type=Entity.MODEL)
        self.gz.request(
            f"/world/{self.args.world}/remove", req_rm, Entity, Boolean, GZ_REMOVE_TIMEOUT_MS
        )
        time.sleep(sup.post_remove_settle)

        sdf_xml = xacro.process_file(
            self.block_xacro,
            mappings={
                "name": "mystery_block",
                "mass": f"{ep['mass_kg']:.4f}",
                "k": f"{ep['stiffness_n_per_m']:.2f}",
                "c": f"{ep['damping_n_s_per_m']:.4f}",
                "mu": f"{self.cfg.friction_mu:.3f}",
                "slip": f"{self.cfg.contact_slip:.3e}",
                "rigid": "false",
            },
        ).toxml()

        sx, sy = ep["block_xy_m"]
        sz = sup.spawn_xyz[-1]
        yaw = ep["block_yaw_rad"]
        req_sp = EntityFactory()
        req_sp.sdf = sdf_xml
        req_sp.name = "mystery_block"
        req_sp.pose.position.x = sx
        req_sp.pose.position.y = sy
        req_sp.pose.position.z = sz
        req_sp.pose.orientation.z = math.sin(yaw * HALF_FACTOR)
        req_sp.pose.orientation.w = math.cos(yaw * HALF_FACTOR)
        ok, rep = self.gz.request(
            f"/world/{self.args.world}/create",
            req_sp,
            EntityFactory,
            Boolean,
            GZ_CREATE_TIMEOUT_MS,
        )
        if not (ok and rep.data):
            subprocess.run(
                [
                    "ros2",
                    "run",
                    "ros_gz_sim",
                    "create",
                    "-world",
                    self.args.world,
                    "-name",
                    "mystery_block",
                    "-string",
                    sdf_xml,
                    "-x",
                    f"{sx}",
                    "-y",
                    f"{sy}",
                    "-z",
                    f"{sz}",
                    "-Y",
                    f"{yaw}",
                ],
                check=True,
                capture_output=True,
                timeout=GZ_SUBPROC_TIMEOUT_S,
            )
        time.sleep(sup.post_spawn_settle)
        with self.lock:
            self.gz_zmin = None

    def _check_watchdog(self, low_rtf_since: float | None) -> float | None:
        """
        Purpose:    Faults the episode if any entity falls below entity_fall_z_min, and aborts the
                    run if Gazebo RTF stays below min_rtf_threshold for low_rtf_max_duration.
        Input:      low_rtf_since float | None, monotonic timestamp when low RTF started.
        Output:     float | None updated low-RTF start timestamp.
        Complexity: O(1) time, O(1) memory.
        Hazards:    EpisodeFaultError on a fall. Calls sys.exit(WATCHDOG_EXIT_CODE) on low RTF.
        """
        sup = self.cfg.supervisor
        with self.lock:
            rtf, zmin = self.gz_rtf, self.gz_zmin
        now = time.monotonic()
        # NEGATIVE SPACE
        if zmin is not None and zmin < sup.entity_fall_z_min:
            raise EpisodeFaultError("ENTITY_FELL")
        if rtf is not None and rtf < sup.min_rtf_threshold:
            low_rtf_since = low_rtf_since or now
            if (now - low_rtf_since) > sup.low_rtf_max_duration:
                self.get_logger().error(
                    f"WATCHDOG TRIP: RTF={rtf:.3f} < {sup.min_rtf_threshold:.2f} "
                    f"for > {sup.low_rtf_max_duration:.1f} s"
                )
                sys.exit(WATCHDOG_EXIT_CODE)
            return low_rtf_since
        return None

    def _landed_bin(self) -> tuple[str, tuple[float, float, float] | None]:
        """
        Purpose:    Checks whether mystery_block landed inside the blue bin, red bin or neither.
        Input:      None (reads cached gz_block_xyz).
        Output:     (bin_name, xyz) tuple.
        Complexity: O(1) time, O(1) memory.
        Hazards:    Returns ("unknown", None) if no Gazebo pose has arrived yet.
        """
        with self.lock:
            xyz = self.gz_block_xyz
        if xyz is None:
            return "unknown", None
        half_ext = self.cfg.supervisor.bin_half_extent
        for b_id, (cx, cy) in self.bin_centers_m.items():
            if abs(xyz[0] - cx) <= half_ext and abs(xyz[1] - cy) <= half_ext:
                return ("blue" if b_id == BinId.BLUE else "red"), xyz
        return "none", xyz

    def _save_episode_atomic(
        self,
        split_dir: Path,
        ep: dict[str, Any],
        final_st: ExecutorStatus,
        landed: str,
        success: bool,
    ) -> None:
        """
        Purpose:    Writes PNG frames, compressed steps.npz with expert action labels,
                    meta.json and result.json into a staging directory then renames atomically.
        Input:      split_dir Path, ep dict, final_st ExecutorStatus, landed str, success bool.
        Output:     None.
        Complexity: O(T * W * H) in recorded frames T.
        Hazards:    Replaces any pre-existing episode directory of the same id.
        """
        ep_name = f"episode_{ep['episode_id']:05d}"
        tmp_dir = split_dir / f".tmp_{ep_name}"
        final_dir = split_dir / ep_name
        for directory in (tmp_dir, final_dir):
            if directory.exists():
                shutil.rmtree(directory)

        (tmp_dir / "frames").mkdir(parents=True)
        for idx, bgr in enumerate(self.frames_bgr):
            cv2.imwrite(str(tmp_dir / "frames" / f"{idx:03d}.png"), bgr)

        n_steps = len(self.step_rows)
        arm_dof = self.cfg.arm_dof
        finger_dof = self.cfg.finger_dof
        q_cmd = np.array([r["q_cmd"] for r in self.step_rows], dtype=np.float64).reshape(
            -1, arm_dof
        )
        q_meas = np.array([r["q_meas"] for r in self.step_rows], dtype=np.float64).reshape(
            -1, arm_dof
        )
        q_ref = np.array([r["q_ref"] for r in self.step_rows], dtype=np.float64).reshape(
            -1, arm_dof
        )
        fingers = np.array([r["fingers"] for r in self.step_rows], dtype=np.float64).reshape(
            -1, finger_dof
        )
        force = np.array([r["safe_force"] for r in self.step_rows], dtype=np.float64)
        phase = np.array([r["phase"] for r in self.step_rows], dtype=np.uint8)

        # CONTRACT
        max_step_rad = self.cfg.expert.max_policy_step
        if self.args.mode == "dagger":
            q_label = np.array([r["q_label"] for r in self.step_rows], dtype=np.float64).reshape(
                -1, arm_dof
            )
            force_label = np.array([r["force_label"] for r in self.step_rows], dtype=np.float64)
            action = shadow_actions(q_label, q_cmd, force_label, max_step_rad)
            trusted = np.array([r["label_valid"] for r in self.step_rows], dtype=bool)
            action_valid = trusted & np.append(trusted[1:], False)
        else:
            action = corrective_actions(q_ref, q_cmd, force, max_step_rad)
            action_valid = np.zeros(n_steps, dtype=bool)
            if n_steps >= MIN_TRANSITION_STEPS:
                action_valid[:-1] = True

        np.savez_compressed(
            tmp_dir / "steps.npz",
            t_sim=np.array([r["t_sim"] for r in self.step_rows]),
            q_cmd=q_cmd,
            q_ref=q_ref,
            q_meas=q_meas,
            fingers=fingers,
            finger_force=np.array(
                [r["finger_force"] for r in self.step_rows], dtype=np.float64
            ).reshape(-1, finger_dof),
            joint_torque=np.array(
                [r["joint_torque"] for r in self.step_rows], dtype=np.float64
            ).reshape(-1, self.cfg.arm_dof),
            pad_xyz=np.array([r["pad_xyz"] for r in self.step_rows], dtype=np.float64).reshape(
                -1, self.cfg.spatial_xyz_dim
            ),
            grip_force_cmd=force,
            phase=phase,
            shield_rule=np.array([r["shield_rule"] for r in self.step_rows], dtype=np.uint8),
            probe_status=np.array([r["probe_status"] for r in self.step_rows], dtype=np.uint8),
            eps_vis=np.array([r["eps_vis"] for r in self.step_rows]),
            dy_rel=np.array([r["dy_rel"] for r in self.step_rows]),
            action=action,
            action_valid=action_valid,
        )

        flags: list[str] = []
        if final_st.phase != ExecutorStatus.PHASE_DONE:
            flags.append(f"failed:{final_st.failure_code}")
        if self.dropped_frames > 0:
            flags.append(f"dropped_frames:{self.dropped_frames}")
        if n_steps < MIN_USABLE_STEPS:
            flags.append("too_short")

        (tmp_dir / "meta.json").write_text(
            json.dumps(
                {"episode": ep, "mode": self.args.mode, "num_steps": n_steps, "flags": flags},
                indent=JSON_INDENT,
            ),
            encoding="utf-8",
        )
        (tmp_dir / "result.json").write_text(
            json.dumps(
                {
                    "episode_id": ep["episode_id"],
                    "landed_bin": landed,
                    "target_bin": ep["target_bin"],
                    "final_phase": int(final_st.phase),
                    "failure_code": final_st.failure_code,
                    "regrasp_count": int(final_st.regrasp_count),
                    "success": bool(success),
                },
                indent=JSON_INDENT,
            ),
            encoding="utf-8",
        )
        os.replace(tmp_dir, final_dir)

    def _wait_executor_resting(self) -> None:
        """
        Purpose:    Spins until the executor reports a resting phase, so a start is not rejected
                    because an earlier episode is still finishing.
        Input:      None.
        Output:     None.
        Complexity: O(T) over spin ticks.
        Hazards:    EpisodeFaultError when the executor stays busy or silent for episode_timeout.
        """
        sup = self.cfg.supervisor
        with self.lock:
            self.awaiting_start = False
            self.latest_status = None
        deadline = time.monotonic() + sup.episode_timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=sup.spin_step)
            with self.lock:
                st = self.latest_status
            if st is not None and st.phase in RESTING_PHASES:
                return
        raise EpisodeFaultError("EXECUTOR_BUSY")

    def _run_one_episode(
        self, ep: dict[str, Any], mode_const: int, low_rtf_since: float | None
    ) -> tuple[ExecutorStatus, str, bool, float | None]:
        """
        Purpose:    Spawns the episode block, calls /control/start_episode, records until terminal
                    phase and evaluates physical bin landing.
        Input:      ep schedule dict, mode_const StartEpisode mode, low_rtf_since watchdog timer.
        Output:     (final_status, landed_bin_name, success_bool, updated_low_rtf_since).
        Complexity: O(T) over episode spin ticks.
        Hazards:    EpisodeFaultError when StartEpisode is rejected, the block falls or the episode
                    exceeds episode_timeout.
        """
        sup = self.cfg.supervisor
        with self.lock:
            self.frames_bgr.clear()
            self.step_rows.clear()
            self.dropped_frames = 0
        self._wait_executor_resting()
        self._respawn_block(ep)
        req = StartEpisode.Request()
        req.episode_id = ep["episode_id"]
        req.mode = mode_const
        req.prompt_id = ep["prompt_id"]
        req.enable_shield = not self.args.disable_shield
        req.block_xy_m = ep["block_xy_m"]
        req.variation_seed = ep["variation_seed"]
        with self.lock:
            self.active_episode_id = ep["episode_id"]
            self.active_episode = ep
            self.latest_status = None
            self.awaiting_start = True
        fut = self.start_cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=sup.call_timeout)
        if not fut.done() or not fut.result().accepted:
            raise EpisodeFaultError("START_REJECTED")

        with self.lock:
            self.recording = True

        deadline = time.monotonic() + sup.episode_timeout
        final_st: ExecutorStatus | None = None
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=sup.spin_step)
            low_rtf_since = self._check_watchdog(low_rtf_since)
            with self.lock:
                st = self.latest_status
            if (
                st is not None
                and st.episode_id == ep["episode_id"]
                and st.phase in TERMINAL_PHASES
            ):
                final_st = st
                break

        self._on_sample_tick()
        with self.lock:
            self.recording = False
        if final_st is None:
            raise EpisodeFaultError("SUPERVISOR_TIMEOUT")

        time.sleep(sup.post_episode_settle)
        rclpy.spin_once(self, timeout_sec=sup.spin_step)
        landed, _ = self._landed_bin()
        ok = (final_st.phase == ExecutorStatus.PHASE_DONE) and (landed == ep["target_bin"])
        return final_st, landed, ok, low_rtf_since

    def _write_schedule(self, split_dir: Path, schedule: list[dict[str, Any]]) -> None:
        """
        Purpose:    Saves schedule.json, and refuses to mix episodes of two different schedules in
                    one folder, for example old recordings without variation and new ones with it.
        Input:      split_dir Path, schedule list from build_schedule.
        Output:     None.
        Complexity: O(E) over scheduled episodes E.
        Hazards:    RuntimeError if the folder holds episodes of another schedule and --overwrite
                    is not set.
        """
        path = split_dir / "schedule.json"
        # NEGATIVE SPACE
        if (
            path.is_file()
            and any(split_dir.glob("episode_*"))
            and not self.args.overwrite
            and json.loads(path.read_text(encoding="utf-8")) != schedule
        ):
            raise RuntimeError(
                f"{split_dir} holds episodes of a different schedule; "
                "use a new --out-dir, or --overwrite to replace them"
            )
        path.write_text(json.dumps(schedule, indent=JSON_INDENT), encoding="utf-8")

    def run(self) -> None:
        """
        Purpose:    Executes the scheduled train or eval run, saving each episode atomically and
                    appending per-episode outcomes to summary.csv. Policy and DAgger rollouts go
                    to <split>_policy and <split>_dagger, so they never mix with expert
                    demonstrations.
        Input:      None.
        Output:     None.
        Complexity: O(E * T) over episodes E and per-episode ticks T.
        Hazards:    RuntimeError when the folder holds another schedule, when
                    /control/start_episode is unavailable within timeout, or after
                    max_consecutive_faults broken episodes in a row. Policy and DAgger mode need
                    onnx_policy_client running, otherwise every episode times out.
        """
        is_expert = self.args.mode == "expert"
        suffix = "" if is_expert else f"_{self.args.mode}"
        split_dir = Path(self.args.out_dir) / (self.args.split + suffix)
        split_dir.mkdir(parents=True, exist_ok=True)
        seed = TRAIN_SCHEDULE_SEED if self.args.split == "train" else EVAL_SCHEDULE_SEED
        varied = not self.args.no_variation
        schedule = build_schedule(
            self.cfg,
            self.args.split,
            self.args.episodes_per_cell,
            seed,
            jitter_block=varied,
            disturb_expert=varied and is_expert and self.args.split == "train",
        )
        self._write_schedule(split_dir, schedule)

        if not self.start_cli.wait_for_service(
            timeout_sec=self.cfg.supervisor.service_wait_timeout
        ):
            raise RuntimeError("/control/start_episode service not available")

        csv_path = split_dir / "summary.csv"
        write_hdr = not csv_path.exists()
        mode_const = MODE_CONSTANTS[self.args.mode]

        limit = len(schedule) if self.args.max_episodes <= ZERO_EPS else self.args.max_episodes
        low_rtf_since: float | None = None
        wins = 0
        skipped = 0
        faults_in_row = 0

        for ep in schedule[:limit]:
            ep_dir = split_dir / f"episode_{ep['episode_id']:05d}"
            if ep_dir.exists() and not self.args.overwrite:
                skipped += 1
                continue

            try:
                final_st, landed, ok, low_rtf_since = self._run_one_episode(
                    ep, mode_const, low_rtf_since
                )
                faults_in_row = 0
            except EpisodeFaultError as fault:
                with self.lock:
                    self.recording = False
                self.get_logger().error(f"[ep {ep['episode_id']:03d}] fault: {fault}")
                final_st = ExecutorStatus(
                    episode_id=ep["episode_id"],
                    phase=ExecutorStatus.PHASE_FAILED,
                    failure_code=str(fault),
                )
                landed, ok = "none", False
                faults_in_row += 1
            wins += int(ok)
            self._save_episode_atomic(split_dir, ep, final_st, landed, ok)

            with csv_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                if write_hdr:
                    writer.writerow(
                        ["episode_id", "prompt", "stiff", "mass", "target", "landed", "ok"]
                    )
                    write_hdr = False
                writer.writerow(
                    [
                        ep["episode_id"],
                        ep["prompt_name"],
                        ep["stiffness_class"],
                        ep["mass_class"],
                        ep["target_bin"],
                        landed,
                        int(ok),
                    ]
                )
            self.get_logger().info(
                f"[ep {ep['episode_id']:03d}] {ep['prompt_name']} "
                f"{ep['stiffness_class']}/{ep['mass_class']} -> {landed} (ok={ok})"
            )
            if faults_in_row >= self.cfg.supervisor.max_consecutive_faults:
                raise RuntimeError(f"Stopping run: {faults_in_row} broken episodes in a row")

        self.get_logger().info(
            f"Completed run: {wins} successful episodes in {split_dir}, "
            f"{skipped} skipped because they already exist (--overwrite redoes them)"
        )


def main() -> None:
    """
    Purpose:    CLI entry point parsing supervisor arguments and spinning ArenaSupervisor.
    Input:      None (reads sys.argv).
    Output:     None.
    Complexity: O(E * T) over scheduled episodes.
    Hazards:    Propagates RuntimeError or exits with WATCHDOG_EXIT_CODE on sim faults.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=tuple(MODE_CONSTANTS), default="expert")
    parser.add_argument("--split", choices=("train", "eval"), default="train")
    parser.add_argument("--episodes-per-cell", type=int, default=DEFAULT_EPISODES_PER_CELL)
    parser.add_argument("--max-episodes", type=int, default=ZERO_EPS)
    parser.add_argument("--out-dir", default="/workspace/data")
    parser.add_argument("--world", default="sorting_arena")
    parser.add_argument("--params", default=None)
    parser.add_argument("--disable-shield", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-variation", action="store_true")
    args = parser.parse_args()

    rclpy.init()
    node = ArenaSupervisor(args)
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
