#!/usr/bin/env python3
"""
onnx_policy_client.py
What:  Untrusted 5 Hz ONNX VLA inference client publishing episode-tagged DesiredAction messages
       to /policy/desired_action while C++17 SimplexExecutorNode enforces all safety invariants.
Core:  _image_msg_to_rgb
Shell: OnnxPolicyClientNode (ROS 2 subscriptions, ONNX Runtime inference session, 5 Hz timer)
"""

from __future__ import annotations

import argparse
import collections
import threading
from pathlib import Path

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from vh_vla.core.contracts import PromptId, SystemConfig
from vh_vla.ml.export_onnx import create_ort_session
from vh_vla.ml.tokenizer_and_data import (
    ActionTokenizer,
    load_embeddings,
    preprocess_frames,
    preprocess_state,
)

from vh_interfaces.msg import DesiredAction, ExecutorStatus

NS_TO_SEC = 1.0e-9
DRIVEN_MODES = (ExecutorStatus.MODE_POLICY, ExecutorStatus.MODE_DAGGER)
PROMPT_ID_TO_NAME = {int(pid): pid.name for pid in PromptId}


def _resolve_params_yaml(explicit_path: str | None) -> Path:
    """
    Purpose:    Resolves params.yaml from explicit CLI path, installed vh_vla share or repo root.
    Input:      explicit_path str | None.
    Output:     Path to params.yaml.
    Complexity: O(d) time, O(1) memory, d = directory depth.
    Hazards:    FileNotFoundError if params.yaml cannot be found.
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


def _image_msg_to_rgb(msg: Image, channels: int) -> np.ndarray:
    """
    Purpose:    Unpacks an RGB8 ROS Image message into a writable (height, width, channels) array.
    Input:      msg sensor_msgs.msg.Image and channels int (3 for RGB8).
    Output:     np.ndarray uint8 RGB image.
    Complexity: O(W * H) time and memory.
    Hazards:    ValueError if raw image buffer does not match height * step.
    """
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    return rows[:, : msg.width * channels].reshape(msg.height, msg.width, channels).copy()


class OnnxPolicyClientNode(Node):
    """Runs 5 Hz ONNX Runtime inference and emits episode-tagged DesiredAction packets."""

    def __init__(self, args: argparse.Namespace) -> None:
        """
        Purpose:    Loads params.yaml, ONNX session, tokenizer and whitened prompt embeddings,
                    then wires /perception/stitched_canvas, /control/status and 5 Hz timer.
        Input:      args argparse.Namespace from CLI.
        Output:     Initialized OnnxPolicyClientNode.
        Complexity: O(model size) ONNX session initialization.
        Hazards:    FileNotFoundError or ContractViolationError if artifacts or params are missing.
        """
        super().__init__(
            "onnx_policy_client",
            parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)],
        )
        self.cfg = SystemConfig.from_yaml(_resolve_params_yaml(args.params))

        run_dir = Path(args.run_dir)
        onnx_path = run_dir / f"model_{args.precision}.onnx"
        providers = (
            ["CPUExecutionProvider"]
            if args.cpu_only
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self.session = create_ort_session(onnx_path, providers=providers)
        self.tokenizer = ActionTokenizer.load(run_dir / "tokenizer.json")
        self.embeddings = load_embeddings(Path(args.embeddings), whiten=True)

        num_frames = self.cfg.ml.num_frames
        self.lock = threading.Lock()
        self.latest_canvas: Image | None = None
        self.latest_status: ExecutorStatus | None = None
        self.active_episode_id: int | None = None
        self.frame_ring: collections.deque[np.ndarray] = collections.deque(maxlen=num_frames)
        self.state_ring: collections.deque[np.ndarray] = collections.deque(maxlen=num_frames)

        qos_depth = self.cfg.perception.qos_depth
        self.create_subscription(Image, "/perception/stitched_canvas", self._on_canvas, qos_depth)
        self.create_subscription(ExecutorStatus, "/control/status", self._on_status, qos_depth)
        self.action_pub = self.create_publisher(DesiredAction, "/policy/desired_action", qos_depth)

        period_s = 1.0 / self.cfg.policy_rate
        self.create_timer(period_s, self._on_policy_tick)
        provider = self.session.get_providers()[0]
        self.get_logger().info(f"5 Hz ONNX Policy Client ready ({onnx_path.name} on {provider})")

    def _on_canvas(self, msg: Image) -> None:
        """
        Purpose:    Caches the latest 224x224 stitched camera canvas thread-safely.
        Input:      msg sensor_msgs.msg.Image.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        with self.lock:
            self.latest_canvas = msg

    def _on_status(self, msg: ExecutorStatus) -> None:
        """
        Purpose:    Updates cached executor telemetry and clears causal history rings on episode
                    transitions or outside PHASE_APPROACH.
        Input:      msg vh_interfaces.msg.ExecutorStatus.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        with self.lock:
            if (
                msg.episode_id != self.active_episode_id
                or msg.phase != ExecutorStatus.PHASE_APPROACH
            ):
                self.active_episode_id = int(msg.episode_id)
                self.frame_ring.clear()
                self.state_ring.clear()
            self.latest_status = msg

    def _on_policy_tick(self) -> None:
        """
        Purpose:    Executes one 5 Hz ONNX inference pass in a policy-driven mode + PHASE_APPROACH,
                    decodes the action and publishes an episode-tagged DesiredAction.
        Input:      None.
        Output:     None.
        Complexity: O(ONNX forward).
        Hazards:    Skips publishing if inputs are missing, stale (> max_frame_age) or unknown.
        """
        with self.lock:
            st = self.latest_status
            img = self.latest_canvas
        if st is None or img is None:
            return
        if st.mode not in DRIVEN_MODES or st.phase != ExecutorStatus.PHASE_APPROACH:
            return

        now = self.get_clock().now()
        age_s = (now - Time.from_msg(img.header.stamp)).nanoseconds * NS_TO_SEC
        # NEGATIVE SPACE
        if age_s > self.cfg.max_frame_age:
            return

        prompt_name = PROMPT_ID_TO_NAME.get(int(st.prompt_id))
        if prompt_name is None or prompt_name not in self.embeddings:
            return

        rgb = _image_msg_to_rgb(img, self.cfg.ml.image_channels)
        raw_state = np.array(
            [
                *st.q_measured_rad,
                *st.finger_pos_m,
                float(st.safe_force_n),
                *st.finger_force_n,
                *st.joint_torque_nm,
                *st.pad_xyz_m,
            ],
            dtype=np.float32,
        )
        self.frame_ring.append(rgb)
        self.state_ring.append(raw_state)

        num_frames = self.cfg.ml.num_frames
        frames_pad = [self.frame_ring[0]] * (num_frames - len(self.frame_ring)) + list(
            self.frame_ring
        )
        states_pad = [self.state_ring[0]] * (num_frames - len(self.state_ring)) + list(
            self.state_ring
        )

        feed = {
            "frames": preprocess_frames(np.stack(frames_pad, axis=0), self.cfg.ml)[None],
            "states": preprocess_state(np.stack(states_pad, axis=0), self.cfg.ml)[None],
            "prompt_embedding": self.embeddings[prompt_name][None],
        }
        logits = self.session.run(None, feed)[0]
        arm_dof = self.cfg.arm_dof
        action = self.tokenizer.decode_logits(logits[0], arm_dof)

        cmd = DesiredAction(check_fields=True)
        cmd.header.stamp = now.to_msg()
        cmd.header.frame_id = "world"
        cmd.episode_id = int(st.episode_id)
        cmd.delta_q_rad = [float(v) for v in action[:arm_dof]]
        cmd.grip_force_n = float(action[arm_dof])
        self.action_pub.publish(cmd)


def main() -> None:
    """
    Purpose:    CLI entry point parsing ONNX client arguments and spinning OnnxPolicyClientNode.
    Input:      None (reads sys.argv).
    Output:     None.
    Complexity: O(1) startup plus ROS 2 spin loop.
    Hazards:    None.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--embeddings", default="/workspace/data/prompt_embeddings.npz")
    parser.add_argument("--params", default=None)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()

    rclpy.init()
    node = OnnxPolicyClientNode(args)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
