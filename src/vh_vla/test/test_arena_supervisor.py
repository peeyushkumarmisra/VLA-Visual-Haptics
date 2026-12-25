"""
test_arena_supervisor.py
What:  Offline tests that the supervisor ignores leftover status of an earlier episode, keeps
       policy rollouts apart from demonstrations and survives a broken episode.
Core:  TestArenaSupervisor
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

from arena_supervisor import ArenaSupervisor, EpisodeFaultError
from vh_vla.core.contracts import SystemConfig

from vh_interfaces.msg import ExecutorStatus

PARAMS_PATH = Path(__file__).resolve().parents[3] / "params.yaml"
EPISODE_ID = 4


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


if __name__ == "__main__":
    unittest.main()
