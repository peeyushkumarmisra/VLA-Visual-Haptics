"""
test_arena_supervisor.py
What:  Offline tests that the supervisor ignores leftover status of an earlier episode, keeps
       policy rollouts apart from demonstrations, survives a broken episode, and labels disturbed
       demonstrations with the move back to the clean path.
Core:  TestArenaSupervisor, TestVariedRecording
Shell: Writes episodes to a temporary folder. Needs no Gazebo or running executor.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from arena_supervisor import ArenaSupervisor, EpisodeFaultError, build_schedule, corrective_actions
from audit_dataset import audit_split
from vh_vla.core.contracts import SystemConfig

from vh_interfaces.msg import ExecutorStatus

PARAMS_PATH = Path(__file__).resolve().parents[3] / "params.yaml"
EPISODE_ID = 4
EPISODES_PER_CELL = 2
SCHEDULE_SEED = 1234
MAX_STEP_RAD = 0.4
FORCE_N = 2.0
OFFSET_RAD = 0.1
CLEAN_STEP_RAD = 0.05
VARIED_KEYS = ("block_xy_m", "block_yaw_rad", "variation_seed")


class TestArenaSupervisor(unittest.TestCase):
    def _make_supervisor(self, out_dir: str, mode: str, max_episodes: int) -> ArenaSupervisor:
        """
        Purpose:    Builds a supervisor without ROS or Gazebo connections.
        Input:      out_dir str, mode str ("expert" or "policy"), max_episodes int.
        Output:     ArenaSupervisor with only the state these tests use.
        Complexity: O(n) time, n = size of params.yaml.
        Hazards:    Skips __init__, so new state added there must be added here too.
        """
        sup = ArenaSupervisor.__new__(ArenaSupervisor)
        sup.cfg = SystemConfig.from_yaml(PARAMS_PATH)
        sup.args = argparse.Namespace(
            mode=mode,
            split="eval",
            episodes_per_cell=1,
            max_episodes=max_episodes,
            out_dir=out_dir,
            overwrite=False,
            no_variation=False,
        )
        sup.lock = threading.Lock()
        sup.latest_status = None
        sup.awaiting_start = False
        sup.active_episode_id = None
        sup.recording = False
        sup.frames_bgr, sup.step_rows, sup.dropped_frames = [], [], 0
        sup.start_cli = SimpleNamespace(wait_for_service=lambda timeout_sec: True)
        sup.get_logger = mock.MagicMock()
        return sup

    def test_leftover_done_status_of_same_episode_is_ignored(self) -> None:
        """
        Purpose:    Proves a DONE left from an earlier run of the same episode can't end the new
                    one, while its real statuses are accepted.
        Input:      None.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        sup = self._make_supervisor("", "expert", 1)
        sup.active_episode_id = EPISODE_ID
        sup.awaiting_start = True

        done = ExecutorStatus(episode_id=EPISODE_ID, phase=ExecutorStatus.PHASE_DONE)
        homing = ExecutorStatus(episode_id=EPISODE_ID, phase=ExecutorStatus.PHASE_HOMING)
        sup._on_status(done)
        self.assertIsNone(sup.latest_status)
        sup._on_status(homing)
        self.assertIs(sup.latest_status, homing)
        sup._on_status(done)
        self.assertIs(sup.latest_status, done)

    def test_broken_episode_is_recorded_and_run_continues(self) -> None:
        """
        Purpose:    Proves one broken policy episode is saved as failed, the next one still runs,
                    and both land in the policy folder with their mode recorded.
        Input:      None.
        Output:     None.
        Complexity: O(E) time, E = episodes.
        Hazards:    None.
        """
        done = ExecutorStatus(phase=ExecutorStatus.PHASE_DONE)
        with tempfile.TemporaryDirectory() as tmp:
            sup = self._make_supervisor(tmp, "policy", 2)
            sup._run_one_episode = mock.Mock(
                side_effect=[EpisodeFaultError("SUPERVISOR_TIMEOUT"), (done, "red", True, None)]
            )
            sup.run()

            self.assertFalse((Path(tmp) / "eval").exists())
            root = Path(tmp) / "eval_policy"
            broken = json.loads((root / "episode_00000" / "result.json").read_text("utf-8"))
            self.assertFalse(broken["success"])
            self.assertEqual(broken["failure_code"], "SUPERVISOR_TIMEOUT")
            good = json.loads((root / "episode_00001" / "result.json").read_text("utf-8"))
            self.assertTrue(good["success"])
            meta = json.loads((root / "episode_00001" / "meta.json").read_text("utf-8"))
            self.assertEqual(meta["mode"], "policy")

    def test_run_stops_after_too_many_broken_episodes_in_a_row(self) -> None:
        """
        Purpose:    Proves a dead executor stops the run instead of failing every episode slowly.
        Input:      None.
        Output:     None.
        Complexity: O(E) time, E = max_consecutive_faults.
        Hazards:    None.
        """
        with tempfile.TemporaryDirectory() as tmp:
            sup = self._make_supervisor(tmp, "expert", 0)
            sup._run_one_episode = mock.Mock(side_effect=EpisodeFaultError("EXECUTOR_BUSY"))
            with self.assertRaisesRegex(RuntimeError, "broken episodes in a row"):
                sup.run()
            limit = sup.cfg.supervisor.max_consecutive_faults
            self.assertEqual(sup._run_one_episode.call_count, limit)

    def test_episodes_of_two_schedules_are_not_mixed(self) -> None:
        """
        Purpose:    Proves a folder with episodes of another schedule stops the run, while the same
                    schedule can be continued.
        Input:      None.
        Output:     None.
        Complexity: O(E) time, E = scheduled episodes.
        Hazards:    None.
        """
        done = ExecutorStatus(phase=ExecutorStatus.PHASE_DONE)
        with tempfile.TemporaryDirectory() as tmp:
            sup = self._make_supervisor(tmp, "policy", 1)
            sup._run_one_episode = mock.Mock(return_value=(done, "red", True, None))
            sup.run()
            sup.run()
            sup.args.no_variation = True
            with self.assertRaisesRegex(RuntimeError, "different schedule"):
                sup.run()
            sup._run_one_episode.assert_called_once()


class TestVariedRecording(unittest.TestCase):
    def _schedule(self, cfg: SystemConfig, varied: bool) -> list[dict]:
        """
        Purpose:    Builds the training schedule with or without variation.
        Input:      cfg SystemConfig, varied bool for block position and disturbance.
        Output:     list of episode dictionaries.
        Complexity: O(E) time, E = episodes.
        Hazards:    None.
        """
        return build_schedule(cfg, "train", EPISODES_PER_CELL, SCHEDULE_SEED, varied, varied)

    def test_label_without_disturbance_is_the_plain_command_step(self) -> None:
        """
        Purpose:    Proves undisturbed recordings are labelled with the command step.
        Input:      None.
        Output:     None.
        Complexity: O(T) time, T = steps.
        Hazards:    None.
        """
        q_cmd = np.array([[0.0, -1.0, 0.3, 0.7], [0.0, -0.9, 0.4, 0.5], [0.1, -0.7, 0.6, 0.2]])
        force = np.array([-1.0, -1.0, FORCE_N])
        action = corrective_actions(q_cmd, q_cmd, force, MAX_STEP_RAD)
        np.testing.assert_allclose(action[:-1, :-1], np.diff(q_cmd, axis=0))
        np.testing.assert_allclose(action[:, -1], [-1.0, FORCE_N, 0.0])
        self.assertFalse(np.any(action[-1]))

    def test_label_points_back_to_the_clean_path_and_is_clipped(self) -> None:
        """
        Purpose:    Proves a disturbed step is labelled with the full correction, never above the
                    step limit of the executor.
        Input:      None.
        Output:     None.
        Complexity: O(T) time, T = steps.
        Hazards:    None.
        """
        q_ref = np.array([[0.0] * 4, [CLEAN_STEP_RAD] * 4])
        force = np.full(len(q_ref), FORCE_N)
        for offset in (OFFSET_RAD, -OFFSET_RAD, MAX_STEP_RAD + OFFSET_RAD):
            q_cmd = q_ref + offset
            action = corrective_actions(q_ref, q_cmd, force, MAX_STEP_RAD)
            expected = max(CLEAN_STEP_RAD - offset, -MAX_STEP_RAD)
            np.testing.assert_allclose(action[0, :-1], expected)
            if abs(CLEAN_STEP_RAD - offset) < MAX_STEP_RAD:
                np.testing.assert_allclose(q_cmd[0] + action[0, :-1], q_ref[1])

    def test_schedule_repeats_and_variation_keeps_the_physics_draws(self) -> None:
        """
        Purpose:    Proves the same seed gives the same schedule, variation never changes block
                    physics, and blocks stay inside the allowed jitter.
        Input:      None.
        Output:     None.
        Complexity: O(E) time, E = episodes.
        Hazards:    None.
        """
        cfg = SystemConfig.from_yaml(PARAMS_PATH)
        varied, plain = self._schedule(cfg, True), self._schedule(cfg, False)
        self.assertEqual(varied, self._schedule(cfg, True))
        for new, old in zip(varied, plain, strict=True):
            self.assertEqual(
                {k: v for k, v in new.items() if k not in VARIED_KEYS},
                {k: v for k, v in old.items() if k not in VARIED_KEYS},
            )
        base = np.array(cfg.supervisor.spawn_xyz[: cfg.spatial_xy_dim])
        blocks = np.array([ep["block_xy_m"] for ep in varied])
        rounding_m = 1.0e-4
        self.assertLessEqual(
            np.max(np.abs(blocks - base)), cfg.supervisor.spawn_jitter_xy + rounding_m
        )
        self.assertGreater(np.min(np.std(blocks, axis=0)), 0.0)
        self.assertTrue(all(ep["variation_seed"] > 0 for ep in varied))
        self.assertEqual(len({ep["variation_seed"] for ep in varied}), len(varied))
        facing = np.arctan2(*(blocks - np.array(cfg.supervisor.arm_axis_xy)).T[::-1])
        yaws = np.array([ep["block_yaw_rad"] for ep in varied])
        np.testing.assert_allclose(yaws, facing, atol=rounding_m)
        for ep in plain:
            np.testing.assert_allclose(ep["block_xy_m"], base)
            self.assertEqual(ep["block_yaw_rad"], 0.0)
            self.assertEqual(ep["variation_seed"], 0)

    def test_policy_run_moves_the_block_but_never_disturbs_the_arm(self) -> None:
        """
        Purpose:    Proves a policy test varies the block position with variation_seed 0.
        Input:      None.
        Output:     None.
        Complexity: O(E) time, E = episodes.
        Hazards:    None.
        """
        cfg = SystemConfig.from_yaml(PARAMS_PATH)
        done = ExecutorStatus(phase=ExecutorStatus.PHASE_DONE)
        with tempfile.TemporaryDirectory() as tmp:
            sup = TestArenaSupervisor()._make_supervisor(tmp, "policy", 0)
            sup._run_one_episode = mock.Mock(return_value=(done, "red", True, None))
            sup.run()
            episodes = [call.args[0] for call in sup._run_one_episode.call_args_list]
        self.assertTrue(all(ep["variation_seed"] == 0 for ep in episodes))
        base = list(cfg.supervisor.spawn_xyz[: cfg.spatial_xy_dim])
        self.assertTrue(any(ep["block_xy_m"] != base for ep in episodes))

    def test_audit_warns_only_when_every_grasp_is_identical(self) -> None:
        """
        Purpose:    Proves saved episodes keep q_ref, and the audit warns about identical paths but
                    not about varied ones.
        Input:      None.
        Output:     None.
        Complexity: O(E * T) time, E = episodes, T = steps.
        Hazards:    None.
        """
        done = ExecutorStatus(phase=ExecutorStatus.PHASE_DONE)
        n_steps = 12
        for offsets, warns in (((0.0, 0.0), True), ((0.0, OFFSET_RAD), False)):
            with self.subTest(offsets=offsets), tempfile.TemporaryDirectory() as tmp:
                sup = TestArenaSupervisor()._make_supervisor(tmp, "expert", 0)
                schedule = self._schedule(sup.cfg, True)
                for ep, offset in zip(schedule, offsets, strict=False):
                    sup.frames_bgr = [np.zeros((2, 2, 3), dtype=np.uint8)] * n_steps
                    sup.step_rows = [
                        {
                            "t_sim": float(k),
                            "q_cmd": [offset] * 4,
                            "q_ref": [0.0] * 4,
                            "q_meas": [offset] * 4,
                            "fingers": [0.0] * 2,
                            "finger_force": [0.0] * 2,
                            "joint_torque": [0.0] * 4,
                            "pad_xyz": [0.0] * 3,
                            "safe_force": 0.0,
                            "phase": int(ExecutorStatus.PHASE_PINCH_PROBE),
                            "shield_rule": 0,
                            "probe_status": 0,
                            "eps_vis": 0.0,
                            "dy_rel": 0.0,
                        }
                        for k in range(n_steps)
                    ]
                    sup._save_episode_atomic(Path(tmp), ep, done, ep["target_bin"], True)
                with self.assertLogs("audit_dataset", level="INFO") as logs:
                    audit_split(Path(tmp), sup.cfg, write_limits=False)
                self.assertEqual(any("WARNING:" in line for line in logs.output), warns)


if __name__ == "__main__":
    unittest.main()
