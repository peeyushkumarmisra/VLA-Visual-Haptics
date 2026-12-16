"""
test_contracts.py
What:  Checks that a good config loads and that every broken one fails at startup.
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
    require_finite,
)

PKG_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = PKG_ROOT / "config" / "system_spec.toml"


class TestStep1Contracts(unittest.TestCase):
    def test_valid_spec_loads_and_routes_prompts(self) -> None:
        """
        Purpose:    Proves the real system_spec.toml loads and prompts pick the right bin.
                    P_STIFF_0: soft to blue, stiff to red. P_MASS_1: light to red, heavy to blue.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    Fails when max_squeeze_force is changed in system_spec.toml on purpose.
        """
        cfg = SystemConfig.from_toml(SPEC_PATH)
        self.assertEqual(cfg.max_squeeze_force, 7.0)

        rule = cfg.prompts[PromptId.P_STIFF_0]
        self.assertEqual(rule.target_bin_for(StiffnessClass.SOFT, MassClass.HEAVY), BinId.BLUE)
        self.assertEqual(rule.target_bin_for(StiffnessClass.STIFF, MassClass.LIGHT), BinId.RED)

        rule = cfg.prompts[PromptId.P_MASS_1]
        self.assertEqual(rule.target_bin_for(StiffnessClass.SOFT, MassClass.LIGHT), BinId.RED)
        self.assertEqual(rule.target_bin_for(StiffnessClass.SOFT, MassClass.HEAVY), BinId.BLUE)

    def test_config_is_strictly_immutable(self) -> None:
        """
        Purpose:    Proves no module can overwrite a shared threshold by accident.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    None.
        """
        cfg = SystemConfig.from_toml(SPEC_PATH)
        with self.assertRaises(FrozenInstanceError):
            cfg.probe_force = 5.0  # type: ignore[misc]

    def test_missing_key_fails_loudly_no_hidden_defaults(self) -> None:
        """
        Purpose:    Proves a deleted key stops startup instead of falling back to a default.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    Writes a temporary file and deletes it. The key must start its own line in
                    system_spec.toml.
        """
        text = SPEC_PATH.read_text(encoding="utf-8")
        broken = "\n".join(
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
        Purpose:    Proves 2.7 px is rejected instead of being cut down to 2.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    Searches for the exact text "border_margin = 2" in system_spec.toml. Writes a
                    temporary file and deletes it.
        """
        text = SPEC_PATH.read_text(encoding="utf-8")
        broken = text.replace("border_margin = 2", "border_margin = 2.7")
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
        Purpose:    Proves a probe force of 2.6 N is refused: the lightest heavy block (0.40 kg)
                    would no longer slip, so light and heavy could not be told apart.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    None.
        """
        cfg = SystemConfig.from_toml(SPEC_PATH)
        with self.assertRaisesRegex(ContractViolationError, "will fail to slip"):
            replace(cfg, probe_force=2.6, soft_probe_max_force=2.65)

    def test_nan_and_inf_are_rejected_at_boundary(self) -> None:
        """
        Purpose:    Proves NaN and Inf are stopped before they reach any calculation.
        Input:      None.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        with self.assertRaises(ContractViolationError):
            require_finite(float("nan"), "joint_pos")
        with self.assertRaises(ContractViolationError):
            require_finite(float("inf"), "grip_force")


if __name__ == "__main__":
    unittest.main()
