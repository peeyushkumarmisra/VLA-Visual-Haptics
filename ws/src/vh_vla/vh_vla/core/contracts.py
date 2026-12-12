# ==================================================================================================
# FILE: ws/src/vh_vla/vh_vla/core/contracts.py
# BIG PICTURE:
#   This file is the bedrock of our "Negative Space" and "Parse, Don't Validate" architecture.
#   There is ZERO `rclpy`, `gz` or `torch` imported here!
#   Everything in the robot's brain (Expert FSM, Haptic Tracker, Simplex Shield and Dataset
#   Auditor) communicates ONLY through the immutable types and runtime invariants defined here.
#
#   What failures does this make impossible?
#     1. Python `assert` statements silently vanish under `python -O`. Our `invariant()` function
#        NEVER turns off in production.
#     2. String typos ("blue_bin" vs "blue", "soft" vs "Soft") cannot happen, because strings are
#        parsed ONCE at startup into strict IntEnums.
#     3. Invalid physics regimes (e.g. tuning `probe_force` so light blocks slip or heavy blocks
#        fail to slip) are rejected before any motor moves.
# ==================================================================================================

from __future__ import annotations

import math
import tomllib
from enum import IntEnum
from pathlib import Path
from typing import Any, Mapping
from dataclasses import dataclass


# 1. NEGATIVE SPACE PRIMITIVES (Production Assertions) ---------------------------------------------
class ContractViolationError(RuntimeError):
    """
    Raised immediately when an internal promise or physics invariant breaks.
    BIG PICTURE - Unlike expected external faults (e.g. a camera frame arriving late, which the
    Simplex Shield handles gracefully), a ContractViolationError means our code or config entered
    a state that should be PHYSICALLY OR LOGICALLY IMPOSSIBLE. Failing loudly and close to the
    source stops corrupted data from poisoning a 300-episode dataset or driving the arm into the
    table.
    """

def invariant(condition: bool, message: str) -> None:
    """
    Enforce a Negative-Space rule that stays active even under `python -O`.
    BIG PICTURE - Unlike `assert`, this function is never disabled in production. It enforces the
    physics, geometry and control rules that must never be violated. If a contract is broken, the
    robot stops immediately and loudly so the operator can investigate.
    """
    if not condition:
        raise ContractViolationError(f"INVARIANT VIOLATED: {message}")

def require_finite(value: float, name: str) -> float:
    """
    Reject NaN / Inf at module boundaries so NaNs never enter trajectories or logs.
    BIG PICTURE - If a NaN or Inf ever enters the robot's state it silently propagates through the
    whole system and eventually causes a crash. This function validates every numeric parameter
    parsed from `system_spec.toml` and (later) every numeric sensor reading before it is logged or
    used in control.
    """
    invariant(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value),
        f"{name} must be a finite number, got {value!r}",
    )
    return float(value)


# 2. STRICT DOMAIN ENUMS - IntEnum values match our ROS 2 `.msg` uint8 constants 1-for-1 -----------
class ProbeStatus(IntEnum):
    """
    Mutually exclusive outcome of measuring one `cam_side` frame.
    BIG PICTURE - A single boolean `valid` hides WHY geometry changed. For instance, cropping the
    top of the block during carry shifts its centroid down and mimics physical slip. Giving
    `FOV_CLIPPED` its own enum state lets our Haptic Tracker ignore border-cropping artifacts.
    """
    VALID       = 0    # Both markers + block whole and strictly inside the camera FOV
    NOT_FOUND   = 1    # Missing marker(s) or block in HSV segmentation
    OCCLUDED    = 2    # Marker area shrank below min_marker_area_ratio * latched area
    FOV_CLIPPED = 3    # Marker or block bounding box touched the image border margin

class StiffnessClass(IntEnum):
    """
    Hidden (or visually inferred) compliance category of the mystery block.
    BIG PICTURE - The robot never needs the exact spring constant, only which of two buckets the
    block falls into. Dropping the continuous value is a "negative space" simplification.
    """
    SOFT        = 0
    STIFF       = 1

class MassClass(IntEnum):
    """
    Hidden (or visually inferred) weight category of the mystery block.
    BIG PICTURE - The robot never needs the exact mass, only which of two buckets the block falls
    into (it feels this through slip during the micro-lift).
    """
    LIGHT       = 0
    HEAVY       = 1

class SortingAxis(IntEnum):
    """
    Which physical property the language prompt asks the robot to sort by.
    BIG PICTURE - The prompt text reduces to one of two questions: "is it soft?" or "is it light?".
    The expert and the VLA only need to decide which question is being asked.
    """
    STIFFNESS   = 0
    MASS        = 1

class BinId(IntEnum):
    """
    Physical destination bin in the sorting arena (+Y = BLUE, -Y = RED).
    BIG PICTURE - Routing is a choice between exactly two bins, so a typo such as "blue_bn" is
    impossible once the name has been parsed into this enum.
    """
    BLUE        = 0
    RED         = 1

    def opposite(self) -> BinId:
        """
        Deterministic complement bin so routing rules never hardcode strings.
        """
        return BinId.RED if self is BinId.BLUE else BinId.BLUE

class PromptId(IntEnum):
    """
    Canonical ID of each language instruction in the experiment design.
    BIG PICTURE - Datasets, the expert and the VLA all refer to a prompt by this ID. The long text
    lives only in `system_spec.toml`, so the wording is defined in exactly one place.
    """
    P_STIFF_0   = 0
    P_STIFF_1   = 1
    P_MASS_0    = 2
    P_MASS_1    = 3

class ShieldRule(IntEnum):
    """
    Which Simplex Safety Shield rule (if any) modified the policy/expert command.
    BIG PICTURE - Logged on every 50 Hz tick so we have 100% auditability into when and why the
    safety envelope intervened during closed-loop VLA runs.
    """
    NONE            = 0
    FORCE_CAP       = 1     # Requested force exceeded max_squeeze_force (7 N)
    PRE_LATCH_CAP   = 2     # Capped at contact_force (0.3 N) until W0 is latched
    STALE_HOLD      = 3     # Prevented closing further on stale/invalid camera data
    SLIP_FLOOR      = 4     # Raised grip to >= regrasp_force (4.5 N) upon slip
    SOFT_OVERGRIP   = 5     # Capped a soft block without slip evidence at 3.0 N (Rule A)


# 3. PARSED, IMMUTABLE CONFIGURATION ("Parse, Don't Validate" + Zero Defaults) ---------------------
def _req(mapping: Mapping[str, Any], key: str, section: str) -> Any:
    """
    Fetch a required config key. Forbids `.get(key, default)` hidden fallbacks!
    BIG PICTURE - Every parameter in `system_spec.toml` is required and has no default. If a key
    is missing, the robot fails at startup instead of silently using a default value and producing
    a corrupted dataset or unsafe behaviour.
    """
    invariant(
        key in mapping, 
        f"Missing required key '{section}.{key}' in system_spec.toml"
    )
    return mapping[key]

def _float(mapping: Mapping[str, Any], key: str, section: str) -> float:
    """
    Fetch a required key and prove it is a finite number (no NaN, no Inf, no bool, no string).
    BIG PICTURE - Keeps `from_toml` short and guarantees every number entering the system passes
    through exactly one validation path.
    """
    return require_finite(_req(mapping, key, section), f"{section}.{key}")

def _int(mapping: Mapping[str, Any], key: str, section: str) -> int:
    """
    Fetch a required key and prove it is a genuine integer (not a float such as 4.0, not a bool).
    BIG PICTURE - Tick counts and pixel margins must be whole numbers; `int(4.7)` would silently
    truncate a typo, so we reject it instead.
    """
    value       = _req(mapping, key, section)
    invariant(
        isinstance(value, int) and not isinstance(value, bool),
        f"{section}.{key} must be an integer, got {value!r}",
    )
    return value

def _float_list(mapping: Mapping[str, Any], key: str, section: str, size: int) -> tuple[float, ...]:
    """
    Fetch a required fixed-length list of finite numbers (e.g. the 4 home joint angles).
    BIG PICTURE - A wrong-length pose would otherwise surface much later as a confusing joint
    index error in the middle of a trajectory.
    """
    raw         = _req(mapping, key, section)
    invariant(
        isinstance(raw, list) and len(raw) == size,
        f"{section}.{key} must be a list of {size} numbers, got {raw!r}",
    )
    return tuple(require_finite(v, f"{section}.{key}") for v in raw)

def _intervals(mapping: Mapping[str, Any], key: str, section: str) -> tuple[tuple[float, float], ...]:
    """
    Fetch [[low, high], ...] and prove every interval is strictly positive and ordered.
    BIG PICTURE - These intervals define which stiffnesses and masses the spawner may draw for the
    train and eval datasets. A reversed or negative interval would silently produce impossible
    blocks (negative mass) in the simulator.
    """
    name        = f"{section}.{key}"
    raw         = _req(mapping, key, section)
    invariant(
        isinstance(raw, list) and len(raw) > 0, f"{name} must be a non-empty list")
    parsed: list[tuple[float, float]] = []
    for pair in raw:
        invariant(
            isinstance(pair, list) and len(pair) == 2,
            f"{name} entry {pair!r} must be [low, high]",
        )
        low     = require_finite(pair[0], f"{name}.low")
        high    = require_finite(pair[1], f"{name}.high")
        invariant(
            0.0 < low < high, 
            f"{name} requires 0 < low < high, got [{low}, {high}]"
        )
        parsed.append((low, high))
    return tuple(parsed)

@dataclass(frozen=True)
class PromptRuleSpec:
    """
    Immutable routing rule linking a language prompt to its target-bin logic.
    BIG PICTURE - This one rule is the ground truth for "which bin is correct?". The dataset
    spawner, the scripted expert and the closed-loop evaluator all call it, so they can never
    disagree about what the right answer is.
    """
    prompt_id           : PromptId
    axis                : SortingAxis
    special_class_name  : str           # "SOFT" (axis == STIFFNESS) or "LIGHT" (axis == MASS)
    special_bin         : BinId
    text                : str

    def target_bin_for(self, stiffness: StiffnessClass, mass: MassClass) -> BinId:
        """
        Pure routing function: blocks of the special class go to `special_bin`, the rest go to
        the opposite bin. No string comparisons happen on the hot path.
        BIG PICTURE - Used for the dataset's ground-truth label and for scoring the robot.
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

@dataclass(frozen=True)
class SystemConfig:
    """
    Immutable, physics-verified configuration shared across every v2 module.
    BIG PICTURE - Once `SystemConfig.from_toml()` succeeds, downstream code never needs to wonder
    whether parameters drifted, whether a key is missing, or whether force/mass thresholds
    contradict Coulomb friction physics.
    """
    # Physics -------------------------------------------------------------------------------------
    gravity                 : float
    plate_mass              : float
    friction_mu             : float
    # Forces [N] ----------------------------------------------------------------------------------
    open_force              : float
    contact_force           : float
    probe_force             : float
    soft_probe_max_force    : float
    soft_carry_force        : float
    regrasp_force           : float
    heavy_carry_force       : float
    max_squeeze_force       : float
    # 1 kHz Gripper Controller --------------------------------------------------------------------
    centering_stiffness     : float
    centering_damping       : float
    max_finger_effort       : float
    cmd_timeout             : float
    # Haptics & Vision ----------------------------------------------------------------------------
    soft_eps_threshold      : float
    slip_threshold          : float
    min_grip_eps            : float
    soft_cooldown_ticks     : int
    metrics_max_age         : float
    max_frame_age           : float
    border_margin           : int
    min_marker_area         : float
    min_block_area          : float
    min_marker_area_ratio   : float
    # Control & Kinematics ------------------------------------------------------------------------
    control_rate            : float
    policy_rate             : float
    windup_guard            : float
    workspace_floor_z       : float
    carry_z                 : float
    carry_yaw               : float
    pose_home               : tuple[float, ...]
    finger_limits           : tuple[float, ...]
    finger_stop_margin      : float
    finger_still            : float
    arm_still               : float
    finger_still_ticks      : int
    # Dataset Intervals & Prompts -----------------------------------------------------------------
    train_soft              : tuple[tuple[float, float], ...]
    train_stiff             : tuple[tuple[float, float], ...]
    eval_soft               : tuple[tuple[float, float], ...]
    eval_stiff              : tuple[tuple[float, float], ...]
    train_light_mass        : tuple[tuple[float, float], ...]
    train_heavy_mass        : tuple[tuple[float, float], ...]
    eval_light_mass         : tuple[tuple[float, float], ...]
    eval_heavy_mass         : tuple[tuple[float, float], ...]
    prompts                 : Mapping[PromptId, PromptRuleSpec]

    def __post_init__(self) -> None:
        """
        Enforce cross-field Negative-Space physics and control invariants.
        BIG PICTURE - Runs on every construction (including `dataclasses.replace`), so even a
        hand-edited config in a unit test cannot create a physically impossible robot.
        """
        # 1. Monotonic force hierarchy ------------------------------------------------------------
        invariant(
            self.open_force < 0.0, 
            "open_force must be negative (outward effort)"
        )
        invariant(
            0.0
            <  self.contact_force
            <  self.probe_force
            <= self.soft_probe_max_force
            <  self.soft_carry_force
            <  self.regrasp_force
            <  self.heavy_carry_force
            <= self.max_squeeze_force
            <= self.max_finger_effort,
            "Force hierarchy violated! Expected: 0 < contact < probe <= soft_probe_max "
            "< soft_carry < regrasp < heavy_carry <= max_squeeze <= max_finger_effort",
        )
        # 2. Coulomb friction probing separability ------------------------------------------------
        #    For visual mass probing (MICRO_LIFT at probe_force) to work physically:
        #      - the heaviest LIGHT block must NOT slip at probe_force (15% margin),
        #      - the lightest HEAVY block MUST slip at probe_force (15% margin),
        #      - the heaviest HEAVY block must be held securely at regrasp_force (25% margin).
        max_light   = max(hi for _, hi in self.train_light_mass + self.eval_light_mass)
        min_heavy   = min(lo for lo, _ in self.train_heavy_mass + self.eval_heavy_mass)
        max_heavy   = max(hi for _, hi in self.train_heavy_mass + self.eval_heavy_mass)
        probe_hold  = 2.0 * self.friction_mu * self.probe_force
        regrasp_hold= 2.0 * self.friction_mu * self.regrasp_force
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
        # 3. Stiffness separability (soft class strictly below stiff class) -----------------------
        max_soft_k  = max(hi for _, hi in self.train_soft  + self.eval_soft)
        min_stiff_k = min(lo for lo, _ in self.train_stiff + self.eval_stiff)
        invariant(
            max_soft_k * 2.0 <= min_stiff_k,
            f"Soft k_max ({max_soft_k}) and stiff k_min ({min_stiff_k}) lack 2x separation!",
        )
        # 4. Timing and geometry ------------------------------------------------------------------
        invariant(
            self.control_rate >= self.policy_rate > 0.0,
            "control_rate must be >= policy_rate > 0",
        )
        invariant(
            0.0 < self.workspace_floor_z < self.carry_z,
            "workspace_floor_z must stay strictly above the tabletop (z = 0) and below carry_z",
        )
        invariant(
            len(self.pose_home) == 4,
            "pose_home must have exactly 4 joint values",
        )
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
        Load and validate `system_spec.toml` into an immutable `SystemConfig`.
        BIG PICTURE - This is the ONLY place the raw file is read. Everything after this point
        works with typed, validated, frozen values.
        """
        toml_path = Path(path)
        invariant(
            toml_path.is_file(), 
            f"Config file does not exist: {toml_path}"
        )
        raw         = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        phys        = _req(raw, "physics", "root")
        frc         = _req(raw, "forces", "root")
        grip        = _req(raw, "gripper_controller", "root")
        vis         = _req(raw, "haptics_and_vision", "root")
        ctrl        = _req(raw, "control_and_kinematics", "root")
        rng         = _req(raw, "dataset_ranges", "root")
        raw_prompts = _req(raw, "prompts", "root")
        parsed_prompts: dict[PromptId, PromptRuleSpec] = {}
        for pid in PromptId:
            section     = f"prompts.{pid.name}"
            p_sec       = _req(raw_prompts, pid.name, "prompts")
            axis_name   = str(_req(p_sec, "axis", section))
            bin_name    = str(_req(p_sec, "special_bin", section))
            invariant(
                axis_name in SortingAxis.__members__, 
                f"{section}.axis invalid: {axis_name}"
            )
            invariant(
                bin_name in BinId.__members__, 
                f"{section}.special_bin invalid: {bin_name}"
            )
            axis    = SortingAxis[axis_name]
            special_class = str(_req(p_sec, "special_class", section))
            invariant(
                (axis is SortingAxis.STIFFNESS and special_class in ("SOFT", "STIFF"))
                or (axis is SortingAxis.MASS and special_class in ("LIGHT", "HEAVY")),
                f"Invalid special_class {special_class!r} for axis {axis.name}",
            )
            text    = str(_req(p_sec, "text", section)).strip()
            invariant(
                len(text) > 0, 
                f"Prompt {pid.name} text cannot be empty"
            )
            parsed_prompts[pid] = PromptRuleSpec(
                                        prompt_id=pid,
                                        axis=axis,
                                        special_class_name=special_class,
                                        special_bin=BinId[bin_name],
                                        text=text,
                                    )
        return cls(
            gravity                 = _float(phys, "gravity", "physics"),
            plate_mass              = _float(phys, "plate_mass", "physics"),
            friction_mu             = _float(phys, "friction_mu", "physics"),
            open_force              = _float(frc , "open_force", "forces"),
            contact_force           = _float(frc , "contact_force", "forces"),
            probe_force             = _float(frc , "probe_force", "forces"),
            soft_probe_max_force    = _float(frc , "soft_probe_max_force", "forces"),
            soft_carry_force        = _float(frc , "soft_carry_force", "forces"),
            regrasp_force           = _float(frc , "regrasp_force", "forces"),
            heavy_carry_force       = _float(frc , "heavy_carry_force", "forces"),
            max_squeeze_force       = _float(frc , "max_squeeze_force", "forces"),
            centering_stiffness     = _float(grip, "centering_stiffness", "gripper_controller"),
            centering_damping       = _float(grip, "centering_damping", "gripper_controller"),
            max_finger_effort       = _float(grip, "max_finger_effort", "gripper_controller"),
            cmd_timeout             = _float(grip, "cmd_timeout", "gripper_controller"),
            soft_eps_threshold      = _float(vis , "soft_eps_threshold", "haptics_and_vision"),
            slip_threshold          = _float(vis , "slip_threshold", "haptics_and_vision"),
            min_grip_eps            = _float(vis , "min_grip_eps", "haptics_and_vision"),
            soft_cooldown_ticks     = _int(vis   , "soft_cooldown_ticks", "haptics_and_vision"),
            metrics_max_age         = _float(vis , "metrics_max_age", "haptics_and_vision"),
            max_frame_age           = _float(vis , "max_frame_age", "haptics_and_vision"),
            border_margin           = _int(vis   , "border_margin", "haptics_and_vision"),
            min_marker_area         = _float(vis , "min_marker_area", "haptics_and_vision"),
            min_block_area          = _float(vis , "min_block_area", "haptics_and_vision"),
            min_marker_area_ratio   = _float(vis , "min_marker_area_ratio", "haptics_and_vision"),
            control_rate            = _float(ctrl, "control_rate", "control_and_kinematics"),
            policy_rate             = _float(ctrl, "policy_rate", "control_and_kinematics"),
            windup_guard            = _float(ctrl, "windup_guard", "control_and_kinematics"),
            workspace_floor_z       = _float(ctrl, "workspace_floor_z", "control_and_kinematics"),
            carry_z                 = _float(ctrl, "carry_z", "control_and_kinematics"),
            carry_yaw               = _float(ctrl, "carry_yaw", "control_and_kinematics"),
            pose_home               = _float_list(ctrl, "pose_home", "control_and_kinematics", 4),
            finger_limits           = _float_list(ctrl, "finger_limits", "control_and_kinematics", 2),
            finger_stop_margin      = _float(ctrl, "finger_stop_margin", "control_and_kinematics"),
            finger_still            = _float(ctrl, "finger_still", "control_and_kinematics"),
            arm_still               = _float(ctrl, "arm_still", "control_and_kinematics"),
            finger_still_ticks      = _int(ctrl, "finger_still_ticks", "control_and_kinematics"),
            train_soft              = _intervals(rng, "train_soft", "dataset_ranges"),
            train_stiff             = _intervals(rng, "train_stiff", "dataset_ranges"),
            eval_soft               = _intervals(rng, "eval_soft", "dataset_ranges"),
            eval_stiff              = _intervals(rng, "eval_stiff", "dataset_ranges"),
            train_light_mass        = _intervals(rng, "train_light_mass", "dataset_ranges"),
            train_heavy_mass        = _intervals(rng, "train_heavy_mass", "dataset_ranges"),
            eval_light_mass         = _intervals(rng, "eval_light_mass", "dataset_ranges"),
            eval_heavy_mass         = _intervals(rng, "eval_heavy_mass", "dataset_ranges"),
            prompts                 = parsed_prompts,
        )