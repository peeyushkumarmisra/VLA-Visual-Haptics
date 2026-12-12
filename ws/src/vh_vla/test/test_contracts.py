# ==================================================================================================
# FILE: ws/src/vh_vla/test/test_step1_contracts.py
# BIG PICTURE:
#   Negative-Space tests do not only check the "happy path" (a valid config loads). They also prove
#   that missing keys, NaNs, mutations and broken Coulomb-slip physics fail loudly at startup,
#   before any motor could move.
# ==================================================================================================

import tempfile
import unittest
from pathlib import Path
from dataclasses import FrozenInstanceError, replace

from vh_vla.core.contracts import (
    BinId,
    ContractViolationError,
    MassClass,
    PromptId,
    StiffnessClass,
    SystemConfig,
    require_finite,
)

# ws/src/vh_vla/config/system_spec.toml, located relative to this test file.
PKG_ROOT    = Path(__file__).resolve().parents[1]
SPEC_PATH   = PKG_ROOT / "config" / "system_spec.toml"


class TestStep1Contracts(unittest.TestCase):
    def test_valid_spec_loads_and_routes_prompts(self) -> None:
        """
        Happy path: the master config passes every physics rule and routes prompts.
        """
        cfg     = SystemConfig.from_toml(SPEC_PATH)
        self.assertEqual(cfg.max_squeeze_force, 7.0)
        # P_STIFF_0 = "put soft blocks in the blue bin": SOFT -> BLUE, STIFF -> RED.
        rule    = cfg.prompts[PromptId.P_STIFF_0]
        self.assertEqual(rule.target_bin_for(StiffnessClass.SOFT, MassClass.HEAVY), BinId.BLUE)
        self.assertEqual(rule.target_bin_for(StiffnessClass.STIFF, MassClass.LIGHT), BinId.RED)
        # P_MASS_1 = "put light blocks in the red bin": LIGHT -> RED, HEAVY -> BLUE.
        rule    = cfg.prompts[PromptId.P_MASS_1]
        self.assertEqual(rule.target_bin_for(StiffnessClass.SOFT, MassClass.LIGHT), BinId.RED)
        self.assertEqual(rule.target_bin_for(StiffnessClass.SOFT, MassClass.HEAVY), BinId.BLUE)

    def test_config_is_strictly_immutable(self) -> None:
        """
        Negative space: no node can accidentally overwrite a shared threshold.
        """
        cfg     = SystemConfig.from_toml(SPEC_PATH)
        with self.assertRaises(FrozenInstanceError):
            cfg.probe_force = 5.0  # type: ignore[misc]

    def test_missing_key_fails_loudly_no_hidden_defaults(self) -> None:
        """
        Negative space: deleting a parameter must fail startup, never fall back silently.
        """
        text    = SPEC_PATH.read_text(encoding="utf-8")
        broken  = "\n".join(
            line for line in text.splitlines() if not line.startswith("max_squeeze_force")
        )
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as tmp:
            tmp.write(broken)
            tmp_path = Path(tmp.name)
        try:
            with self.assertRaisesRegex(ContractViolationError, "forces.max_squeeze_force"):
                SystemConfig.from_toml(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_wrong_type_is_rejected(self) -> None:
        """
        Negative space: a float where an integer is required must not be truncated silently.
        """
        text    = SPEC_PATH.read_text(encoding="utf-8")
        broken  = text.replace("border_margin = 2", "border_margin = 2.7")
        self.assertNotEqual(text, broken)
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as tmp:
            tmp.write(broken)
            tmp_path = Path(tmp.name)
        try:
            with self.assertRaisesRegex(ContractViolationError, "must be an integer"):
                SystemConfig.from_toml(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_coulomb_physics_violation_is_rejected(self) -> None:
        """
        Negative space: at probe_force = 2.6 N the lightest heavy block (0.40 kg) would no longer
        slip during MICRO_LIFT, so the config must refuse to construct.
        """
        cfg = SystemConfig.from_toml(SPEC_PATH)
        with self.assertRaisesRegex(ContractViolationError, "will fail to slip"):
            replace(cfg, probe_force=2.6, soft_probe_max_force=2.65)

    def test_nan_and_inf_are_rejected_at_boundary(self) -> None:
        """
        Negative space: NaNs and Infs cannot enter the Functional Core.
        """
        with self.assertRaises(ContractViolationError):
            require_finite(float("nan"), "joint_pos")
        with self.assertRaises(ContractViolationError):
            require_finite(float("inf"), "grip_force")

if __name__ == "__main__":
    unittest.main()