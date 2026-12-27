"""
test_interfaces.py
What:  Checks that ROS 2 message and service constants match contracts.py and that fixed-size
       array dimensions match params.yaml.
Core:  none
Shell: _find_params_yaml, TestVhInterfaces
"""

import unittest
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from vh_vla.core.contracts import (
    BinId,
    EpisodePhase,
    ExecutionMode,
    MassClass,
    ProbeStatus,
    PromptId,
    ShieldRule,
    StiffnessClass,
    SystemConfig,
)

from vh_interfaces.msg import DesiredAction, ExecutorStatus, ProbeObservation
from vh_interfaces.srv import StartEpisode


def _find_params_yaml() -> Path:
    """
    Purpose:    Locates root params.yaml from the workspace or installed vh_vla share folder.
    Input:      None.
    Output:     Path, existing params.yaml file.
    Complexity: O(d) time, O(1) memory, d = directory depth.
    Hazards:    AssertionError when params.yaml cannot be found in source or install share.
    """
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "params.yaml"
        if candidate.is_file():
            return candidate
    installed_params = Path(get_package_share_directory("vh_vla")) / "config" / "params.yaml"
    # CONTRACT
    if not installed_params.is_file():
        raise AssertionError(f"Missing params.yaml in workspace or at {installed_params}")
    return installed_params


class TestVhInterfaces(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        """
        Purpose:    Loads typed params.yaml once so array dimensions come from fixed parameters.
        Input:      None.
        Output:     None, sets cls.cfg.
        Complexity: O(n) time, O(n) memory, n = size of params.yaml.
        Hazards:    AssertionError or ContractViolationError if params.yaml is missing or invalid.
        """
        cls.cfg = SystemConfig.from_yaml(_find_params_yaml())

    def test_probe_observation_constants_match_domain_enums(self) -> None:
        """
        Purpose:    Proves ProbeObservation.msg and ProbeStatus use the exact same wire codes.
        Input:      None.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    Add a comparison whenever a new ProbeStatus member is introduced.
        """
        self.assertEqual(ProbeObservation.STATUS_VALID, int(ProbeStatus.VALID))
        self.assertEqual(ProbeObservation.STATUS_NOT_FOUND, int(ProbeStatus.NOT_FOUND))
        self.assertEqual(ProbeObservation.STATUS_OCCLUDED, int(ProbeStatus.OCCLUDED))
        self.assertEqual(ProbeObservation.STATUS_FOV_CLIPPED, int(ProbeStatus.FOV_CLIPPED))

    def test_executor_status_constants_match_domain_enums(self) -> None:
        """
        Purpose:    Proves ExecutorStatus.msg matches ExecutionMode, EpisodePhase, ShieldRule and
                    all block and bin classification enums.
        Input:      None.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    Add a comparison whenever a new ExecutorStatus constant is introduced.
        """
        self.assertEqual(ExecutorStatus.MODE_EXPERT, int(ExecutionMode.EXPERT))
        self.assertEqual(ExecutorStatus.MODE_POLICY, int(ExecutionMode.POLICY))
        self.assertEqual(ExecutorStatus.MODE_DAGGER, int(ExecutionMode.DAGGER))

        self.assertEqual(ExecutorStatus.PHASE_IDLE, int(EpisodePhase.IDLE))
        self.assertEqual(ExecutorStatus.PHASE_HOMING, int(EpisodePhase.HOMING))
        self.assertEqual(ExecutorStatus.PHASE_APPROACH, int(EpisodePhase.APPROACH))
        self.assertEqual(ExecutorStatus.PHASE_PINCH_PROBE, int(EpisodePhase.PINCH_PROBE))
        self.assertEqual(ExecutorStatus.PHASE_MICRO_LIFT, int(EpisodePhase.MICRO_LIFT))
        self.assertEqual(ExecutorStatus.PHASE_CARRY_TO_BIN, int(EpisodePhase.CARRY_TO_BIN))
        self.assertEqual(ExecutorStatus.PHASE_RELEASE, int(EpisodePhase.RELEASE))
        self.assertEqual(ExecutorStatus.PHASE_RETREAT, int(EpisodePhase.RETREAT))
        self.assertEqual(ExecutorStatus.PHASE_DONE, int(EpisodePhase.DONE))
        self.assertEqual(ExecutorStatus.PHASE_FAILED, int(EpisodePhase.FAILED))

        self.assertEqual(ExecutorStatus.RULE_NONE, int(ShieldRule.NONE))
        self.assertEqual(ExecutorStatus.RULE_FORCE_CAP, int(ShieldRule.FORCE_CAP))
        self.assertEqual(ExecutorStatus.RULE_PRE_LATCH_CAP, int(ShieldRule.PRE_LATCH_CAP))
        self.assertEqual(ExecutorStatus.RULE_STALE_HOLD, int(ShieldRule.STALE_HOLD))
        self.assertEqual(ExecutorStatus.RULE_SLIP_FLOOR, int(ShieldRule.SLIP_FLOOR))
        self.assertEqual(ExecutorStatus.RULE_SOFT_OVERGRIP, int(ShieldRule.SOFT_OVERGRIP))

        self.assertEqual(ExecutorStatus.STIFFNESS_SOFT, int(StiffnessClass.SOFT))
        self.assertEqual(ExecutorStatus.STIFFNESS_STIFF, int(StiffnessClass.STIFF))
        self.assertEqual(ExecutorStatus.MASS_LIGHT, int(MassClass.LIGHT))
        self.assertEqual(ExecutorStatus.MASS_HEAVY, int(MassClass.HEAVY))
        self.assertEqual(ExecutorStatus.BIN_BLUE, int(BinId.BLUE))
        self.assertEqual(ExecutorStatus.BIN_RED, int(BinId.RED))
        self.assertEqual(ExecutorStatus.CLASS_UNKNOWN, int(StiffnessClass.UNKNOWN))
        self.assertEqual(ExecutorStatus.CLASS_UNKNOWN, int(MassClass.UNKNOWN))
        self.assertEqual(ExecutorStatus.CLASS_UNKNOWN, int(BinId.UNKNOWN))

    def test_start_episode_service_constants_and_anti_cheating_schema(self) -> None:
        """
        Purpose:    Proves StartEpisode.srv matches PromptId and ExecutionMode and never carries
                    the block's hidden stiffness, mass or target bin.
        Input:      None.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    Finds forbidden fields by exact name; a new spelling would slip through.
        """
        req = StartEpisode.Request()
        self.assertEqual(req.PROMPT_P_STIFF_0, int(PromptId.P_STIFF_0))
        self.assertEqual(req.PROMPT_P_STIFF_1, int(PromptId.P_STIFF_1))
        self.assertEqual(req.PROMPT_P_MASS_0, int(PromptId.P_MASS_0))
        self.assertEqual(req.PROMPT_P_MASS_1, int(PromptId.P_MASS_1))
        self.assertEqual(req.MODE_EXPERT, int(ExecutionMode.EXPERT))
        self.assertEqual(req.MODE_POLICY, int(ExecutionMode.POLICY))
        self.assertEqual(req.MODE_DAGGER, int(ExecutionMode.DAGGER))

        forbidden_fields = (
            "stiffness",
            "stiffness_n_per_m",
            "mass",
            "mass_kg",
            "stiffness_class",
            "mass_class",
            "target_bin",
        )
        slot_names = set(req.get_fields_and_field_types().keys())
        # NEGATIVE SPACE
        for field_name in forbidden_fields:
            self.assertNotIn(field_name, slot_names)

    def test_fixed_size_array_fields_reject_wrong_dimensions(self) -> None:
        """
        Purpose:    Proves fixed-length joint and finger arrays match params.yaml DOFs and fail on
                    wrong-length assignment instead of later during serialization.
        Input:      None.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ROS 2 Jazzy skips field checks unless check_fields=True or
                    ROS_PYTHON_CHECK_FIELDS=1 is set.
        """
        act = DesiredAction(check_fields=True)
        self.assertEqual(len(act.delta_q_rad), self.cfg.arm_dof)
        short_pose = list(self.cfg.pose_home[:-1])
        with self.assertRaises((AssertionError, ValueError, TypeError)):
            act.delta_q_rad = short_pose

        status = ExecutorStatus(check_fields=True)
        self.assertEqual(len(status.q_ref_rad), self.cfg.arm_dof)
        self.assertEqual(len(status.q_cmd_rad), self.cfg.arm_dof)
        self.assertEqual(len(status.q_measured_rad), self.cfg.arm_dof)
        self.assertEqual(len(status.finger_pos_m), self.cfg.finger_dof)
        self.assertEqual(len(status.finger_force_n), self.cfg.finger_dof)
        self.assertEqual(len(status.joint_torque_nm), self.cfg.arm_dof)
        self.assertEqual(len(status.pad_xyz_m), self.cfg.spatial_xyz_dim)
        self.assertEqual(len(status.windup_clamped), self.cfg.arm_dof)


if __name__ == "__main__":
    unittest.main()
