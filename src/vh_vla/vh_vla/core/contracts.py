"""
contracts.py
What:  Shared enums, checks and the typed config that every Python module here relies on.
Core:  invariant, require_finite, _req, _float, _int, _float_list, _intervals,
       BinId.opposite, PromptRuleSpec.target_bin_for, SystemConfig.__post_init__
Shell: SystemConfig.from_toml
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Mapping


class ContractViolationError(RuntimeError):
    """Raised when our own code or config breaks a rule that must always hold."""


def invariant(condition: bool, message: str) -> None:
    """
    Purpose:    Stops the robot the moment a rule breaks. `python -O` removes assert, not this.
    Input:      condition bool, must be True.
                message str, says what went wrong.
    Output:     None.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError when condition is False. Python builds the message
                text on every call, even when the check passes.
    """
    # NEGATIVE SPACE
    if not condition:
        raise ContractViolationError(f"INVARIANT VIOLATED: {message}")


def require_finite(value: float, name: str) -> float:
    """
    Purpose:    Keeps NaN and Inf out of the config, where they would spread silently.
    Input:      value float, any unit.
                name str, label used in the error.
    Output:     float, same value and unit.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError on NaN, Inf, bool or anything that isn't a number.
    """
    # CONTRACT
    invariant(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
        f"{name} must be a finite number, got {value!r}",
    )
    return float(value)


# TYPED
class ProbeStatus(IntEnum):
    """
    Result of measuring one cam_side frame. Same values as ProbeObservation.msg.

    VALID:       both markers and the block are fully inside the image.
    NOT_FOUND:   a marker or the block is missing.
    OCCLUDED:    a marker shrank below min_marker_area_ratio of its latched area.
    FOV_CLIPPED: a marker or the block touches the image border, which can look like a slip.
    """

    VALID = 0
    NOT_FOUND = 1
    OCCLUDED = 2
    FOV_CLIPPED = 3


# TYPED
class StiffnessClass(IntEnum):
    """Soft or stiff block. The exact spring constant is never needed."""

    SOFT = 0
    STIFF = 1


# TYPED
class MassClass(IntEnum):
    """Light or heavy block, told apart by slip during the micro-lift."""

    LIGHT = 0
    HEAVY = 1


# TYPED
class SortingAxis(IntEnum):
    """The property a prompt asks the robot to sort by."""

    STIFFNESS = 0
    MASS = 1


# TYPED
class BinId(IntEnum):
    """Target bin: BLUE sits at +Y, RED at -Y."""

    BLUE = 0
    RED = 1

    def opposite(self) -> BinId:
        """
        Purpose:    Picks the bin for blocks outside the prompt's special class.
        Input:      None.
        Output:     BinId, the other bin.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        return BinId.RED if self is BinId.BLUE else BinId.BLUE


# TYPED
class PromptId(IntEnum):
    """ID of each language instruction. Its wording lives only in system_spec.toml."""

    P_STIFF_0 = 0
    P_STIFF_1 = 1
    P_MASS_0 = 2
    P_MASS_1 = 3


# TYPED
class ShieldRule(IntEnum):
    """
    Which safety-shield rule changed the command. Same values as ExecutorStatus.msg.

    NONE:          the command passed unchanged.
    FORCE_CAP:     the force was above max_squeeze_force.
    PRE_LATCH_CAP: held at contact_force until the start width W0 is latched.
    STALE_HOLD:    no further closing on old or invalid camera data.
    SLIP_FLOOR:    grip raised to at least regrasp_force after a slip.
    SOFT_OVERGRIP: soft block without a slip, capped at soft_carry_force (Rule A).
    """

    NONE = 0
    FORCE_CAP = 1
    PRE_LATCH_CAP = 2
    STALE_HOLD = 3
    SLIP_FLOOR = 4
    SOFT_OVERGRIP = 5


def _req(mapping: Mapping[str, Any], key: str, section: str) -> Any:
    """
    Purpose:    Makes every config key mandatory, so no default can hide a missing value.
    Input:      mapping dict, one TOML section.
                key str, section str, both used in the error.
    Output:     Any, the raw TOML value.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError when the key is missing.
    """
    # CONTRACT
    invariant(key in mapping, f"Missing required key '{section}.{key}' in system_spec.toml")
    return mapping[key]


def _float(mapping: Mapping[str, Any], key: str, section: str) -> float:
    """
    Purpose:    Single path through which every decimal number enters the config.
    Input:      mapping dict, one TOML section.
                key str, section str.
    Output:     float, unit as noted in system_spec.toml.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError on a missing key, NaN, Inf, bool or string.
    """
    return require_finite(_req(mapping, key, section), f"{section}.{key}")


def _int(mapping: Mapping[str, Any], key: str, section: str) -> int:
    """
    Purpose:    Reads tick counts and pixel margins, which must be whole numbers.
    Input:      mapping dict, one TOML section.
                key str, section str.
    Output:     int, ticks or px.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError on a missing key, a bool or a float, even 4.0.
    """
    value = _req(mapping, key, section)
    # CONTRACT
    invariant(
        isinstance(value, int) and not isinstance(value, bool),
        f"{section}.{key} must be an integer, got {value!r}",
    )
    return value


def _float_list(
    mapping: Mapping[str, Any], key: str, section: str, size: int
) -> tuple[float, ...]:
    """
    Purpose:    Reads fixed-length lists, so a wrong-length pose fails here and not mid-motion.
    Input:      mapping dict, one TOML section.
                key str, section str.
                size int, exact length expected.
    Output:     tuple of size floats, unit as noted in system_spec.toml.
    Complexity: O(n) time, O(n) memory, n = size.
    Hazards:    ContractViolationError on a missing key, wrong length, NaN or Inf.
    """
    raw = _req(mapping, key, section)
    # CONTRACT
    invariant(
        isinstance(raw, list) and len(raw) == size,
        f"{section}.{key} must be a list of {size} numbers, got {raw!r}",
    )
    return tuple(require_finite(v, f"{section}.{key}") for v in raw)


def _intervals(
    mapping: Mapping[str, Any], key: str, section: str
) -> tuple[tuple[float, float], ...]:
    """
    Purpose:    Reads the stiffness and mass ranges that blocks may be drawn from.
    Input:      mapping dict, one TOML section holding [[low, high], ...].
                key str, section str.
    Output:     tuple of (low, high) float pairs, N/m or kg.
    Complexity: O(n) time, O(n) memory, n = number of intervals.
    Hazards:    ContractViolationError on an empty list, a bad pair, or unless 0 < low < high.
    """
    name = f"{section}.{key}"
    raw = _req(mapping, key, section)
    # CONTRACT
    invariant(isinstance(raw, list) and len(raw) > 0, f"{name} must be a non-empty list")
    parsed: list[tuple[float, float]] = []
    for pair in raw:
        invariant(
            isinstance(pair, list) and len(pair) == 2, f"{name} entry {pair!r} must be [low, high]"
        )
        low = require_finite(pair[0], f"{name}.low")
        high = require_finite(pair[1], f"{name}.high")
        invariant(0.0 < low < high, f"{name} requires 0 < low < high, got [{low}, {high}]")
        parsed.append((low, high))
    return tuple(parsed)


# TYPED
@dataclass(frozen=True)
class PromptRuleSpec:
    """
    Links one prompt to its target-bin rule.

    special_class_name is SOFT or STIFF for STIFFNESS prompts, LIGHT or HEAVY for MASS prompts.
    """

    prompt_id: PromptId
    axis: SortingAxis
    special_class_name: str
    special_bin: BinId
    text: str

    def target_bin_for(self, stiffness: StiffnessClass, mass: MassClass) -> BinId:
        """
        Purpose:    The one rule for "which bin is correct?", so labels and scoring can't disagree.
        Input:      stiffness StiffnessClass.
                    mass MassClass.
        Output:     BinId, special_bin for the special class, the opposite bin for the rest.
        Complexity: O(1) time, O(1) memory.
        Hazards:    Only the property named by axis is used; the other one is ignored.
        """
        if self.axis is SortingAxis.STIFFNESS:
            matches = (
                (stiffness is StiffnessClass.SOFT)
                if self.special_class_name == "SOFT"
                else (stiffness is StiffnessClass.STIFF)
            )
        else:
            matches = (
                (mass is MassClass.LIGHT)
                if self.special_class_name == "LIGHT"
                else (mass is MassClass.HEAVY)
            )
        return self.special_bin if matches else self.special_bin.opposite()


# TYPED
@dataclass(frozen=True)
class SystemConfig:
    """
    Every value of system_spec.toml: typed, checked and frozen.

    Units: forces N, masses kg, stiffness N/m, damping N*s/m, lengths m, angles rad, rates Hz,
    ages and timeouts s, slip_threshold and border_margin px, areas px^2.
    """

    gravity: float
    plate_mass: float
    friction_mu: float

    open_force: float
    contact_force: float
    probe_force: float
    soft_probe_max_force: float
    soft_carry_force: float
    regrasp_force: float
    heavy_carry_force: float
    max_squeeze_force: float

    centering_stiffness: float
    centering_damping: float
    max_finger_effort: float
    cmd_timeout: float

    soft_eps_threshold: float
    slip_threshold: float
    min_grip_eps: float
    soft_cooldown_ticks: int
    metrics_max_age: float
    max_frame_age: float
    border_margin: int
    min_marker_area: float
    min_block_area: float
    min_marker_area_ratio: float

    control_rate: float
    policy_rate: float
    windup_guard: float
    workspace_floor_z: float
    carry_z: float
    carry_yaw: float
    pose_home: tuple[float, ...]
    finger_limits: tuple[float, ...]
    finger_stop_margin: float
    finger_still: float
    arm_still: float
    finger_still_ticks: int

    train_soft: tuple[tuple[float, float], ...]
    train_stiff: tuple[tuple[float, float], ...]
    eval_soft: tuple[tuple[float, float], ...]
    eval_stiff: tuple[tuple[float, float], ...]
    train_light_mass: tuple[tuple[float, float], ...]
    train_heavy_mass: tuple[tuple[float, float], ...]
    eval_light_mass: tuple[tuple[float, float], ...]
    eval_heavy_mass: tuple[tuple[float, float], ...]
    prompts: Mapping[PromptId, PromptRuleSpec]

    def __post_init__(self) -> None:
        """
        Purpose:    Rejects a config the robot could not work with: wrong force order, blocks that
                    slip or hold when they shouldn't, soft and stiff too close, bad timing or
                    geometry. Friction margins: at probe_force light blocks hold and heavy ones
                    slip (15 % each), and regrasp_force holds the heaviest block (25 %).
        Input:      None, uses the typed fields.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = number of dataset intervals.
        Hazards:    ContractViolationError on the first broken rule. Runs on every construction,
                    dataclasses.replace included.
        """
        # CONTRACT
        invariant(self.open_force < 0.0, "open_force must be negative (outward effort)")
        invariant(
            0.0
            < self.contact_force
            < self.probe_force
            <= self.soft_probe_max_force
            < self.soft_carry_force
            < self.regrasp_force
            < self.heavy_carry_force
            <= self.max_squeeze_force
            <= self.max_finger_effort,
            "Force hierarchy violated! Expected: 0 < contact < probe <= soft_probe_max "
            "< soft_carry < regrasp < heavy_carry <= max_squeeze <= max_finger_effort",
        )

        max_light = max(hi for _, hi in self.train_light_mass + self.eval_light_mass)
        min_heavy = min(lo for lo, _ in self.train_heavy_mass + self.eval_heavy_mass)
        max_heavy = max(hi for _, hi in self.train_heavy_mass + self.eval_heavy_mass)
        probe_hold = 2.0 * self.friction_mu * self.probe_force
        regrasp_hold = 2.0 * self.friction_mu * self.regrasp_force
        invariant(
            max_light * self.gravity < 0.85 * probe_hold,
            f"Light block ({max_light} kg) is too close to slipping at "
            f"probe_force={self.probe_force} N!",
        )
        invariant(
            min_heavy * self.gravity > 1.15 * probe_hold,
            f"Heavy block ({min_heavy} kg) will fail to slip at "
            f"probe_force={self.probe_force} N!",
        )
        invariant(
            regrasp_hold > 1.25 * (max_heavy * self.gravity),
            f"regrasp_force={self.regrasp_force} N cannot reliably hold the heaviest block ({max_heavy} kg)!",
        )

        max_soft_k = max(hi for _, hi in self.train_soft + self.eval_soft)
        min_stiff_k = min(lo for lo, _ in self.train_stiff + self.eval_stiff)
        invariant(
            max_soft_k * 2.0 <= min_stiff_k,
            f"Soft k_max ({max_soft_k}) and stiff k_min ({min_stiff_k}) lack 2x separation!",
        )

        invariant(
            self.control_rate >= self.policy_rate > 0.0, "control_rate must be >= policy_rate > 0"
        )
        invariant(
            0.0 < self.workspace_floor_z < self.carry_z,
            "workspace_floor_z must stay strictly above the tabletop (z = 0) and below carry_z",
        )
        invariant(len(self.pose_home) == 4, "pose_home must have exactly 4 joint values")
        invariant(
            len(self.finger_limits) == 2
            and self.finger_limits[0] < self.finger_limits[1]
            and (self.finger_limits[1] - self.finger_limits[0]) > 2.0 * self.finger_stop_margin,
            "Invalid finger_limits or finger_stop_margin",
        )
        invariant(self.border_margin >= 1, "border_margin must be >= 1 px to catch FOV clipping")

    @classmethod
    def from_toml(cls, path: str | Path) -> SystemConfig:
        """
        Purpose:    The only place that reads the raw config file. After it, everything is typed.
        Input:      path str or Path, location of system_spec.toml.
        Output:     SystemConfig, frozen.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    ContractViolationError on a missing file, missing key, wrong type or broken
                    rule. TOMLDecodeError when the file isn't valid TOML.
        """
        toml_path = Path(path)
        # CONTRACT
        invariant(toml_path.is_file(), f"Config file does not exist: {toml_path}")
        raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        phys = _req(raw, "physics", "root")
        frc = _req(raw, "forces", "root")
        grip = _req(raw, "gripper_controller", "root")
        vis = _req(raw, "haptics_and_vision", "root")
        ctrl = _req(raw, "control_and_kinematics", "root")
        rng = _req(raw, "dataset_ranges", "root")
        raw_prompts = _req(raw, "prompts", "root")
        parsed_prompts: dict[PromptId, PromptRuleSpec] = {}
        for pid in PromptId:
            section = f"prompts.{pid.name}"
            p_sec = _req(raw_prompts, pid.name, "prompts")
            axis_name = str(_req(p_sec, "axis", section))
            bin_name = str(_req(p_sec, "special_bin", section))
            invariant(axis_name in SortingAxis.__members__, f"{section}.axis invalid: {axis_name}")
            invariant(bin_name in BinId.__members__, f"{section}.special_bin invalid: {bin_name}")
            axis = SortingAxis[axis_name]
            special_class = str(_req(p_sec, "special_class", section))
            invariant(
                (axis is SortingAxis.STIFFNESS and special_class in ("SOFT", "STIFF"))
                or (axis is SortingAxis.MASS and special_class in ("LIGHT", "HEAVY")),
                f"Invalid special_class {special_class!r} for axis {axis.name}",
            )
            text = str(_req(p_sec, "text", section)).strip()
            invariant(len(text) > 0, f"Prompt {pid.name} text cannot be empty")
            parsed_prompts[pid] = PromptRuleSpec(
                prompt_id=pid,
                axis=axis,
                special_class_name=special_class,
                special_bin=BinId[bin_name],
                text=text,
            )
        return cls(
            gravity=_float(phys, "gravity", "physics"),
            plate_mass=_float(phys, "plate_mass", "physics"),
            friction_mu=_float(phys, "friction_mu", "physics"),
            open_force=_float(frc, "open_force", "forces"),
            contact_force=_float(frc, "contact_force", "forces"),
            probe_force=_float(frc, "probe_force", "forces"),
            soft_probe_max_force=_float(frc, "soft_probe_max_force", "forces"),
            soft_carry_force=_float(frc, "soft_carry_force", "forces"),
            regrasp_force=_float(frc, "regrasp_force", "forces"),
            heavy_carry_force=_float(frc, "heavy_carry_force", "forces"),
            max_squeeze_force=_float(frc, "max_squeeze_force", "forces"),
            centering_stiffness=_float(grip, "centering_stiffness", "gripper_controller"),
            centering_damping=_float(grip, "centering_damping", "gripper_controller"),
            max_finger_effort=_float(grip, "max_finger_effort", "gripper_controller"),
            cmd_timeout=_float(grip, "cmd_timeout", "gripper_controller"),
            soft_eps_threshold=_float(vis, "soft_eps_threshold", "haptics_and_vision"),
            slip_threshold=_float(vis, "slip_threshold", "haptics_and_vision"),
            min_grip_eps=_float(vis, "min_grip_eps", "haptics_and_vision"),
            soft_cooldown_ticks=_int(vis, "soft_cooldown_ticks", "haptics_and_vision"),
            metrics_max_age=_float(vis, "metrics_max_age", "haptics_and_vision"),
            max_frame_age=_float(vis, "max_frame_age", "haptics_and_vision"),
            border_margin=_int(vis, "border_margin", "haptics_and_vision"),
            min_marker_area=_float(vis, "min_marker_area", "haptics_and_vision"),
            min_block_area=_float(vis, "min_block_area", "haptics_and_vision"),
            min_marker_area_ratio=_float(vis, "min_marker_area_ratio", "haptics_and_vision"),
            control_rate=_float(ctrl, "control_rate", "control_and_kinematics"),
            policy_rate=_float(ctrl, "policy_rate", "control_and_kinematics"),
            windup_guard=_float(ctrl, "windup_guard", "control_and_kinematics"),
            workspace_floor_z=_float(ctrl, "workspace_floor_z", "control_and_kinematics"),
            carry_z=_float(ctrl, "carry_z", "control_and_kinematics"),
            carry_yaw=_float(ctrl, "carry_yaw", "control_and_kinematics"),
            pose_home=_float_list(ctrl, "pose_home", "control_and_kinematics", 4),
            finger_limits=_float_list(ctrl, "finger_limits", "control_and_kinematics", 2),
            finger_stop_margin=_float(ctrl, "finger_stop_margin", "control_and_kinematics"),
            finger_still=_float(ctrl, "finger_still", "control_and_kinematics"),
            arm_still=_float(ctrl, "arm_still", "control_and_kinematics"),
            finger_still_ticks=_int(ctrl, "finger_still_ticks", "control_and_kinematics"),
            train_soft=_intervals(rng, "train_soft", "dataset_ranges"),
            train_stiff=_intervals(rng, "train_stiff", "dataset_ranges"),
            eval_soft=_intervals(rng, "eval_soft", "dataset_ranges"),
            eval_stiff=_intervals(rng, "eval_stiff", "dataset_ranges"),
            train_light_mass=_intervals(rng, "train_light_mass", "dataset_ranges"),
            train_heavy_mass=_intervals(rng, "train_heavy_mass", "dataset_ranges"),
            eval_light_mass=_intervals(rng, "eval_light_mass", "dataset_ranges"),
            eval_heavy_mass=_intervals(rng, "eval_heavy_mass", "dataset_ranges"),
            prompts=parsed_prompts,
        )
