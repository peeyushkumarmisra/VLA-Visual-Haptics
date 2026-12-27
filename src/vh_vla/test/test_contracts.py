"""
test_contracts.py
What:  Checks that params.yaml loads with tunable and fixed splits and broken configs fail.
Core:  none
Shell: TestStep1Contracts
"""

import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

from vh_vla.core.contracts import (
    BinId,
    ContractViolationError,
    MassClass,
    PromptId,
    StiffnessClass,
    SystemConfig,
    parse_strict_yaml,
    require_finite,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PARAMS_PATH = REPO_ROOT / "params.yaml"


class TestStep1Contracts(unittest.TestCase):
    def test_valid_params_loads_tunable_and_fixed_and_routes_prompts(self) -> None:
        """
        Purpose:    Proves root params.yaml loads every tunable and fixed section and routes all
                    prompts consistently.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    Fails if params.yaml is moved away from the repository root.
        """
        raw = parse_strict_yaml(PARAMS_PATH.read_text(encoding="utf-8"))
        cfg = SystemConfig.from_yaml(PARAMS_PATH)
        expected_max_force = raw["shared_contracts"]["ros__parameters"]["tunable"][
            "max_squeeze_force"
        ]
        self.assertEqual(cfg.max_squeeze_force, expected_max_force)
        self.assertGreater(cfg.max_finger_effort, cfg.probe_force)
        self.assertEqual(len(cfg.pose_home), cfg.arm_dof)

        rule_stiff = cfg.prompts[PromptId.P_STIFF_0]
        self.assertEqual(
            rule_stiff.target_bin_for(StiffnessClass.SOFT, MassClass.HEAVY), BinId.BLUE
        )
        self.assertEqual(
            rule_stiff.target_bin_for(StiffnessClass.STIFF, MassClass.LIGHT), BinId.RED
        )

        rule_mass = cfg.prompts[PromptId.P_MASS_1]
        self.assertEqual(rule_mass.target_bin_for(StiffnessClass.SOFT, MassClass.LIGHT), BinId.RED)
        self.assertEqual(
            rule_mass.target_bin_for(StiffnessClass.SOFT, MassClass.HEAVY), BinId.BLUE
        )

    def test_config_is_strictly_immutable(self) -> None:
        """
        Purpose:    Proves no module can overwrite a shared tunable or fixed value at runtime.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    None.
        """
        cfg = SystemConfig.from_yaml(PARAMS_PATH)
        with self.assertRaises(FrozenInstanceError):
            cfg.probe_force = cfg.heavy_carry_force

    def test_missing_key_fails_loudly_no_hidden_defaults(self) -> None:
        """
        Purpose:    Proves deleting a tunable or fixed key stops startup instead of using defaults.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    Writes a temporary file and deletes it in finally.
        """
        text = PARAMS_PATH.read_text(encoding="utf-8")
        broken = "\n".join(line for line in text.splitlines() if "max_squeeze_force:" not in line)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
            tmp.write(broken)
            tmp_path = Path(tmp.name)
        try:
            with self.assertRaisesRegex(
                ContractViolationError, "shared_contracts.tunable.max_squeeze_force"
            ):
                SystemConfig.from_yaml(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_wrong_type_and_duplicate_keys_are_rejected(self) -> None:
        """
        Purpose:    Proves a float for an integer key and a duplicated YAML key are both rejected.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    Expects `border_margin: 2` to appear in params.yaml.
        """
        text = PARAMS_PATH.read_text(encoding="utf-8")
        broken_type = text.replace("border_margin: 2", "border_margin: 2.7")
        self.assertNotEqual(text, broken_type)
        with self.assertRaisesRegex(ContractViolationError, "must be an integer"):
            SystemConfig.from_yaml_text(broken_type)

        duplicate_block = text + "\nvla_ml:\n    ros__parameters:\n"
        with self.assertRaisesRegex(ContractViolationError, "Duplicate YAML key"):
            SystemConfig.from_yaml_text(duplicate_block)

    def test_coulomb_physics_violation_is_rejected(self) -> None:
        """
        Purpose:    Proves params.yaml refuses a negative contact_slip and a probe_force so high
                    that heavy blocks stop slipping.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    None.
        """
        cfg = SystemConfig.from_yaml(PARAMS_PATH)
        too_high_probe = (cfg.probe_force + cfg.soft_carry_force) / float(cfg.contact_faces)
        with self.assertRaisesRegex(ContractViolationError, "will fail to slip"):
            replace(cfg, probe_force=too_high_probe, soft_probe_max_force=too_high_probe)
        with self.assertRaisesRegex(ContractViolationError, "contact_slip"):
            replace(cfg, contact_slip=-cfg.contact_slip)

    def test_disturbance_outside_safe_range_is_rejected(self) -> None:
        """
        Purpose:    Proves params.yaml refuses negative disturbances, ones the windup guard would
                    cut, and a block jitter larger than the bin tolerance.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    None.
        """
        cfg = SystemConfig.from_yaml(PARAMS_PATH)
        for name in (
            "home_jitter_max",
            "disturb_approach_max",
            "disturb_grasp_max",
            "disturb_carry_max",
        ):
            for value in (-1.0, cfg.windup_guard):
                with self.assertRaisesRegex(ContractViolationError, name):
                    replace(cfg, expert=replace(cfg.expert, **{name: value}))
        for name in ("joint_limit_margin", "disturb_settle_time", "max_policy_step"):
            with self.assertRaisesRegex(ContractViolationError, name):
                replace(cfg, expert=replace(cfg.expert, **{name: -1.0}))
        with self.assertRaisesRegex(ContractViolationError, "spawn_jitter_xy"):
            too_far = replace(cfg.supervisor, spawn_jitter_xy=cfg.supervisor.bin_half_extent)
            replace(cfg, supervisor=too_far)

    def test_nan_inf_and_unknown_classes_are_rejected_at_boundary(self) -> None:
        """
        Purpose:    Proves NaN, Inf and UNKNOWN routing classes fail immediately at the boundary.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    None.
        """
        with self.assertRaises(ContractViolationError):
            require_finite(float("nan"), "joint_pos")
        with self.assertRaises(ContractViolationError):
            require_finite(float("inf"), "grip_force")
        with self.assertRaises(ContractViolationError):
            BinId.UNKNOWN.opposite()
        cfg = SystemConfig.from_yaml(PARAMS_PATH)
        with self.assertRaises(ContractViolationError):
            cfg.prompts[PromptId.P_STIFF_0].target_bin_for(StiffnessClass.UNKNOWN, MassClass.LIGHT)


if __name__ == "__main__":
    unittest.main()
