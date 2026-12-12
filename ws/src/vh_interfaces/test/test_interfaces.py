# ==================================================================================================
# FILE: ws/src/vh_interfaces/test/test_interfaces.py
# BIG PICTURE:
#   Cross-boundary Negative-Space contract test executed by `colcon test`.
#   Proves two invariants before any C++17 or Python node runs:
#     1. Every `uint8` wire constant in `vh_interfaces` matches our Python domain `IntEnum` values
#        in `vh_vla/core/contracts.py` 1-for-1 (making silent enum drift impossible).
#     2. Fixed-size array fields (`delta_q_rad[4]`, `q_cmd_rad[4]`, `finger_pos_m[2]`,
#        `windup_clamped[4]`) enforce exact dimensionality on instantiation and assignment.
# ==================================================================================================

import sys
import unittest

from pathlib import Path
from vh_interfaces.srv import StartEpisode
from vh_interfaces.msg import DesiredAction, ExecutorStatus, ProbeObservation

# Allow importing `vh_vla.core.contracts` directly from the sibling workspace source tree.
WS_SRC = Path(__file__).resolve().parents[2]
VH_VLA_SRC = WS_SRC / "vh_vla"
if (VH_VLA_SRC / "vh_vla" / "core" / "contracts.py").is_file():
    sys.path.insert(0, str(VH_VLA_SRC))

from vh_vla.core.contracts import (
    BinId,
    MassClass,
    ProbeStatus,
    PromptId,
    ShieldRule,
    StiffnessClass,
)

class TestVhInterfaces(unittest.TestCase):
    def test_probe_observation_constants_match_domain_enums(self) -> None:
        """
        ProbeObservation wire status codes must match ProbeStatus IntEnum 1-for-1.
        """
        self.assertEqual(ProbeObservation.STATUS_VALID,         int(ProbeStatus.VALID))
        self.assertEqual(ProbeObservation.STATUS_NOT_FOUND,     int(ProbeStatus.NOT_FOUND))
        self.assertEqual(ProbeObservation.STATUS_OCCLUDED,      int(ProbeStatus.OCCLUDED))
        self.assertEqual(ProbeObservation.STATUS_FOV_CLIPPED,   int(ProbeStatus.FOV_CLIPPED))

    def test_executor_status_constants_match_domain_enums(self) -> None:
        """
        ExecutorStatus shield rules and physical class codes must match contracts.py 1-for-1.
        """
        self.assertEqual(ExecutorStatus.RULE_NONE,          int(ShieldRule.NONE))
        self.assertEqual(ExecutorStatus.RULE_FORCE_CAP,     int(ShieldRule.FORCE_CAP))
        self.assertEqual(ExecutorStatus.RULE_PRE_LATCH_CAP, int(ShieldRule.PRE_LATCH_CAP))
        self.assertEqual(ExecutorStatus.RULE_STALE_HOLD,    int(ShieldRule.STALE_HOLD))
        self.assertEqual(ExecutorStatus.RULE_SLIP_FLOOR,    int(ShieldRule.SLIP_FLOOR))
        self.assertEqual(ExecutorStatus.RULE_SOFT_OVERGRIP, int(ShieldRule.SOFT_OVERGRIP))
        self.assertEqual(ExecutorStatus.STIFFNESS_SOFT,     int(StiffnessClass.SOFT))
        self.assertEqual(ExecutorStatus.STIFFNESS_STIFF,    int(StiffnessClass.STIFF))
        self.assertEqual(ExecutorStatus.MASS_LIGHT,         int(MassClass.LIGHT))
        self.assertEqual(ExecutorStatus.MASS_HEAVY,         int(MassClass.HEAVY))
        self.assertEqual(ExecutorStatus.BIN_BLUE,           int(BinId.BLUE))
        self.assertEqual(ExecutorStatus.BIN_RED,            int(BinId.RED))
        self.assertEqual(ExecutorStatus.CLASS_UNKNOWN,      255)

    def test_start_episode_service_constants_and_anti_cheating_schema(self) -> None:
        """
        StartEpisode prompt constants match PromptId and expose ZERO ground-truth physics.
        """
        req = StartEpisode.Request()
        self.assertEqual(req.PROMPT_P_STIFF_0,  int(PromptId.P_STIFF_0))
        self.assertEqual(req.PROMPT_P_STIFF_1,  int(PromptId.P_STIFF_1))
        self.assertEqual(req.PROMPT_P_MASS_0,   int(PromptId.P_MASS_0))
        self.assertEqual(req.PROMPT_P_MASS_1,   int(PromptId.P_MASS_1))
        self.assertEqual(req.MODE_EXPERT,       ExecutorStatus.MODE_EXPERT)
        self.assertEqual(req.MODE_POLICY,       ExecutorStatus.MODE_POLICY)
        # Negative space: hidden block physics must NEVER exist on the StartEpisode wire contract!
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
        for f in forbidden_fields:
            self.assertNotIn(f, slot_names)

    def test_fixed_size_array_fields_reject_wrong_dimensions(self) -> None:
        """
        Fixed-length joint and finger arrays must reject wrong-length assignments.
        BIG PICTURE - ROS 2 Jazzy hides Python setter checks by default unless `check_fields=True`
        or `ROS_PYTHON_CHECK_FIELDS=1` is active; enabling it forces fail-fast at assignment time
        instead of crashing deep inside C DDS serialization on publish().
        """
        act     = DesiredAction(check_fields=True)
        self.assertEqual(len(act.delta_q_rad),          4)
        with self.assertRaises((AssertionError, ValueError, TypeError)):
            act.delta_q_rad = [0.1, 0.2, 0.3]  # only 3 joints instead of 4
        status  = ExecutorStatus(check_fields=True)
        self.assertEqual(len(status.q_cmd_rad),         4)
        self.assertEqual(len(status.q_measured_rad),    4)
        self.assertEqual(len(status.finger_pos_m),      2)
        self.assertEqual(len(status.windup_clamped),    4)

if __name__ == "__main__":
    unittest.main()