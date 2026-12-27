"""
contracts.py
What:  Shared enums, strict YAML reader, physics checks and typed config loaded from params.yaml.
Core:  every function and method except SystemConfig.from_yaml
Shell: SystemConfig.from_yaml
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

_DISTURB_SCALES = ("disturb_approach_max", "disturb_grasp_max", "disturb_carry_max")
_INT_PATTERN = re.compile(r"[+-]?[0-9]+")
_FLOAT_PATTERN = re.compile(
    r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[+-]?[0-9]+[eE][+-]?[0-9]+"
)


class ContractViolationError(RuntimeError):
    """Raised when our own code or params.yaml breaks a rule that must always hold."""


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
    Purpose:    Keeps NaN and Inf out of commands and config, where they would spread silently.
    Input:      value float, any unit.
                name str, label used in the error.
    Output:     float, same value and unit.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError on NaN, Inf, bool or anything that is not a number.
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
    """Soft or stiff block. UNKNOWN matches ExecutorStatus.CLASS_UNKNOWN."""

    SOFT = 0
    STIFF = 1
    UNKNOWN = 255


# TYPED
class MassClass(IntEnum):
    """Light or heavy block, told apart by slip during the micro-lift."""

    LIGHT = 0
    HEAVY = 1
    UNKNOWN = 255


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
    UNKNOWN = 255

    def opposite(self) -> BinId:
        """
        Purpose:    Picks the bin for blocks outside the prompt's special class.
        Input:      None.
        Output:     BinId, the other bin.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ContractViolationError when called on BinId.UNKNOWN.
        """
        # CONTRACT
        invariant(self in (BinId.BLUE, BinId.RED), "Cannot invert BinId.UNKNOWN")
        return BinId.RED if self is BinId.BLUE else BinId.BLUE


# TYPED
class PromptId(IntEnum):
    """ID of each language instruction. Its wording lives only in params.yaml."""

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


# TYPED
class ExecutionMode(IntEnum):
    """Who drives the arm: the scripted expert or the trained policy."""

    EXPERT = 0
    POLICY = 1


# TYPED
class EpisodePhase(IntEnum):
    """Steps of one pick-and-place episode. Same values as ExecutorStatus.msg."""

    IDLE = 0
    HOMING = 1
    APPROACH = 2
    PINCH_PROBE = 3
    MICRO_LIFT = 4
    CARRY_TO_BIN = 5
    RELEASE = 6
    RETREAT = 7
    DONE = 8
    FAILED = 9


def _strip_yaml_comment(raw_line: str, line_no: int) -> tuple[int, str]:
    """
    Purpose:    Measures leading spaces and strips a trailing `#` comment outside quotes.
    Input:      raw_line str, one line from params.yaml.
                line_no int, 1-based line number for errors.
    Output:     (indent, content) tuple of leading space count and trimmed text.
    Complexity: O(n) time, O(n) memory, n = line length.
    Hazards:    ContractViolationError on tab indentation or an unclosed double quote.
    """
    # CONTRACT
    invariant("\t" not in raw_line, f"Tab character forbidden in params.yaml at line {line_no}")
    stripped_left = raw_line.lstrip(" ")
    indent = len(raw_line) - len(stripped_left)
    in_quotes = False
    out_chars: list[str] = []
    escaped = False
    for ch in stripped_left:
        if escaped:
            out_chars.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_quotes:
            out_chars.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_quotes = not in_quotes
            out_chars.append(ch)
            continue
        if ch == "#" and not in_quotes:
            break
        out_chars.append(ch)
    # NEGATIVE SPACE
    invariant(not in_quotes, f"Unclosed double quote in params.yaml at line {line_no}")
    return indent, "".join(out_chars).strip()


def _parse_yaml_scalar(token: str, line_no: int) -> int | float | str:
    """
    Purpose:    Converts one YAML scalar token into a strict int, finite float or string.
    Input:      token str, trimmed value text.
                line_no int, 1-based line number for errors.
    Output:     int, float or str.
    Complexity: O(n) time, O(n) memory, n = token length.
    Hazards:    ContractViolationError on booleans, NaN, Inf or unquoted text.
    """
    if len(token) >= len('""') and token.startswith('"') and token.endswith('"'):
        return token[1:-1]
    if _INT_PATTERN.fullmatch(token):
        return int(token)
    if _FLOAT_PATTERN.fullmatch(token):
        parsed = float(token)
        # NEGATIVE SPACE
        invariant(math.isfinite(parsed), f"Non-finite number in params.yaml at line {line_no}")
        return parsed
    raise ContractViolationError(
        f"INVARIANT VIOLATED: Unsupported YAML scalar {token!r} at line {line_no}"
    )


def _parse_yaml_value(value_text: str, line_no: int) -> Any:
    """
    Purpose:    Parses either a 1D flow list `[a, b, ...]` or a single scalar in params.yaml.
    Input:      value_text str, trimmed right-hand side after `:`.
                line_no int, 1-based line number for errors.
    Output:     list of scalars, or a single scalar.
    Complexity: O(n) time, O(n) memory, n = value_text length.
    Hazards:    ContractViolationError on nested lists, malformed brackets or empty list items.
    """
    if value_text.startswith("[") or value_text.endswith("]"):
        # CONTRACT
        invariant(
            value_text.startswith("[") and value_text.endswith("]"),
            f"Malformed YAML list at line {line_no}",
        )
        inner = value_text[1:-1].strip()
        invariant(len(inner) > 0, f"Empty YAML list forbidden at line {line_no}")
        items: list[int | float | str] = []
        for part in inner.split(","):
            item_token = part.strip()
            invariant(len(item_token) > 0, f"Empty list entry at line {line_no}")
            invariant(
                not item_token.startswith("[") and not item_token.endswith("]"),
                f"Nested 2D lists break ROS 2 parameter files at line {line_no}",
            )
            items.append(_parse_yaml_scalar(item_token, line_no))
        return items
    return _parse_yaml_scalar(value_text, line_no)


def parse_strict_yaml(yaml_text: str) -> dict[str, Any]:
    """
    Purpose:    Reads params.yaml without external libraries while rejecting duplicate keys,
                tabs, booleans, NaN, Inf and broken indentation that lax parsers let slip by.
    Input:      yaml_text str, full text of params.yaml.
    Output:     nested dict[str, Any] mirroring the YAML hierarchy.
    Complexity: O(n) time, O(n) memory, n = length of yaml_text.
    Hazards:    ContractViolationError on any syntax error, duplicate key or bad scalar.
    """
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    pending_parent: tuple[int, dict[str, Any], str] | None = None

    for line_no, raw_line in enumerate(yaml_text.splitlines(), start=1):
        indent, content = _strip_yaml_comment(raw_line, line_no)
        if not content:
            continue
        if pending_parent is not None:
            p_indent, p_map, p_key = pending_parent
            # CONTRACT
            invariant(
                indent > p_indent, f"Expected indented block under '{p_key}' at line {line_no}"
            )
            child_map: dict[str, Any] = {}
            p_map[p_key] = child_map
            stack.append((indent, child_map))
            pending_parent = None
        else:
            while len(stack) > 1 and indent < stack[-1][0]:
                stack.pop()
            invariant(
                indent == stack[-1][0] or stack[-1][0] < 0,
                f"Misaligned indentation in params.yaml at line {line_no}",
            )
            if stack[-1][0] < 0:
                stack[-1] = (indent, root)

        colon_idx = content.find(":")
        invariant(colon_idx > 0, f"Expected 'key: value' in params.yaml at line {line_no}")
        key = content[:colon_idx].strip()
        rest = content[colon_idx + 1 :].strip()
        current_map = stack[-1][1]
        # NEGATIVE SPACE
        invariant(
            key not in current_map, f"Duplicate YAML key '{key}' in params.yaml at line {line_no}"
        )
        if not rest:
            pending_parent = (indent, current_map, key)
        else:
            current_map[key] = _parse_yaml_value(rest, line_no)

    invariant(pending_parent is None, "Empty mapping block at end of params.yaml")
    return root


def _req(mapping: Mapping[str, Any], key: str, section: str) -> Any:
    """
    Purpose:    Makes every config key mandatory, so no default can hide a missing value.
    Input:      mapping Mapping, one YAML block.
                key str, section str, both used in the error.
    Output:     Any, the raw YAML value.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError when mapping is not a dict or key is missing.
    """
    # CONTRACT
    invariant(isinstance(mapping, Mapping), f"Section '{section}' must be a mapping")
    invariant(key in mapping, f"Missing required key '{section}.{key}' in params.yaml")
    return mapping[key]


def _module_split(
    root: Mapping[str, Any], module: str
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """
    Purpose:    Extracts the mandatory `ros__parameters.tunable` and `ros__parameters.fixed`
                blocks of one module in params.yaml.
    Input:      root Mapping, parsed top-level params.yaml.
                module str, top-level module name.
    Output:     (tunable, fixed) pair of mappings.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError when ros__parameters, tunable or fixed is missing.
    """
    mod_map = _req(root, module, "root")
    ros_params = _req(mod_map, "ros__parameters", module)
    tunable = _req(ros_params, "tunable", f"{module}.ros__parameters")
    fixed = _req(ros_params, "fixed", f"{module}.ros__parameters")
    # CONTRACT
    invariant(
        isinstance(tunable, Mapping) and isinstance(fixed, Mapping),
        f"{module}.ros__parameters must contain tunable and fixed mappings",
    )
    return tunable, fixed


def _float(mapping: Mapping[str, Any], key: str, section: str) -> float:
    """
    Purpose:    Single path through which every decimal number enters the config.
    Input:      mapping Mapping, one tunable or fixed block.
                key str, section str.
    Output:     float, unit as noted in params.yaml.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError on a missing key, NaN, Inf, bool or string.
    """
    return require_finite(_req(mapping, key, section), f"{section}.{key}")


def _int(mapping: Mapping[str, Any], key: str, section: str) -> int:
    """
    Purpose:    Reads tick counts, DOFs and pixel sizes, which must be whole numbers.
    Input:      mapping Mapping, one tunable or fixed block.
                key str, section str.
    Output:     int.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError on a missing key, a bool or a float such as 2.7.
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
    Purpose:    Reads fixed-length vectors, so a wrong-length pose fails here and not mid-motion.
    Input:      mapping Mapping, one tunable or fixed block.
                key str, section str.
                size int, exact length expected (loaded from params.yaml).
    Output:     tuple of size floats.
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


def _group_sizes(
    mapping: Mapping[str, Any], key: str, section: str, total: int
) -> tuple[int, ...]:
    """
    Purpose:    Reads how many neighbouring state entries form one token.
    Input:      mapping Mapping, key str, section str, total int that the sizes must add up to.
    Output:     tuple of positive ints.
    Complexity: O(n) time, O(n) memory, n = number of groups.
    Hazards:    ContractViolationError if a size is no positive int or the sum is not total.
    """
    raw = _req(mapping, key, section)
    # CONTRACT
    invariant(
        isinstance(raw, list) and all(type(v) is int and v > 0 for v in raw) and sum(raw) == total,
        f"{section}.{key} must be positive whole numbers adding up to {total}, got {raw!r}",
    )
    return tuple(raw)


def _intervals(
    mapping: Mapping[str, Any], key: str, section: str
) -> tuple[tuple[float, float], ...]:
    """
    Purpose:    Reads flat `[low_0, high_0, low_1, high_1, ...]` stiffness and mass ranges while
                staying compatible with ROS 2 1D double-array parameters.
    Input:      mapping Mapping, one fixed block.
                key str, section str.
    Output:     tuple of (low, high) float pairs, N/m or kg.
    Complexity: O(n) time, O(n) memory, n = number of bounds.
    Hazards:    ContractViolationError on an empty list, an odd count or unless 0 < low < high.
    """
    name = f"{section}.{key}"
    raw = _req(mapping, key, section)
    # CONTRACT
    invariant(isinstance(raw, list) and len(raw) > 0, f"{name} must be a non-empty list")
    it = iter(raw)
    try:
        raw_pairs = list(zip(it, it, strict=True))
    except ValueError as err:
        raise ContractViolationError(
            f"INVARIANT VIOLATED: {name} must hold even [low, high, ...] pairs"
        ) from err
    parsed: list[tuple[float, float]] = []
    for low_raw, high_raw in raw_pairs:
        low = require_finite(low_raw, f"{name}.low")
        high = require_finite(high_raw, f"{name}.high")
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
        Purpose:    The one rule for "which bin is correct?", so labels and scoring agree.
        Input:      stiffness StiffnessClass, SOFT or STIFF.
                    mass MassClass, LIGHT or HEAVY.
        Output:     BinId, special_bin for the special class, the opposite bin for the rest.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ContractViolationError when the property named by axis is UNKNOWN.
        """
        if self.axis is SortingAxis.STIFFNESS:
            # CONTRACT
            invariant(
                stiffness in (StiffnessClass.SOFT, StiffnessClass.STIFF),
                "Cannot route STIFFNESS prompt when stiffness is UNKNOWN",
            )
            matches = (
                (stiffness is StiffnessClass.SOFT)
                if self.special_class_name == "SOFT"
                else (stiffness is StiffnessClass.STIFF)
            )
        else:
            # CONTRACT
            invariant(
                mass in (MassClass.LIGHT, MassClass.HEAVY),
                "Cannot route MASS prompt when mass is UNKNOWN",
            )
            matches = (
                (mass is MassClass.LIGHT)
                if self.special_class_name == "LIGHT"
                else (mass is MassClass.HEAVY)
            )
        return self.special_bin if matches else self.special_bin.opposite()


# TYPED
@dataclass(frozen=True)
class IkSpec:
    """Tunable damped-least-squares inverse-kinematics settings from params.yaml."""

    damping_lambda: float
    max_step: float
    pos_tol: float
    rot_tol: float
    max_iters: int
    pos_weight: float
    rot_weight: float


# TYPED
@dataclass(frozen=True)
class ExpertSpec:
    """Tunable timings and fixed arena geometry for the scripted expert and policy executor."""

    motion_time_scale: float
    expert_joint_tol: float
    min_eps_samples: int
    home_duration: float
    pregrasp_duration: float
    grasp_duration: float
    regrasp_descend_duration: float
    micro_lift_duration: float
    carry_raise_duration: float
    swing_to_bin_duration: float
    lower_into_bin_duration: float
    rise_step_duration: float
    retreat_duration: float
    fail_home_duration: float
    settle_probe_wait: float
    open_wait: float
    lift_hold_wait: float
    carry_settle_wait: float
    release_wait: float
    latch_min_dwell: float
    stiffness_min_window: float
    arm_relax_extra_wait: float
    arm_timeout_scale: float
    arm_timeout_offset: float
    grip_step_timeout: float
    wait_timeout_offset: float
    probe_timeout_base: float
    max_policy_step: float
    max_policy_steps: int
    policy_action_timeout: float
    policy_home_time: float
    policy_done_tol: float
    joint_limit_margin: float
    home_jitter_max: float
    disturb_approach_max: float
    disturb_grasp_max: float
    disturb_carry_max: float
    disturb_settle_time: float
    max_regrasps: int
    max_fsm_transitions_per_tick: int
    retreat_rise_steps: int
    grasp_pitch: float
    pedestal_xy: tuple[float, ...]
    blue_bin_xy: tuple[float, ...]
    red_bin_xy: tuple[float, ...]
    pregrasp_z: float
    grasp_z: float
    lift_z: float
    carry_waypoint_z: float
    retreat_high_z: float
    place_high_z: float
    place_low_z: float
    retreat_rise_z: tuple[float, ...]


# TYPED
@dataclass(frozen=True)
class PerceptionSpec:
    """Tunable HSV/sync settings and fixed 224x224 canvas sizes for dual_cam_perception_node."""

    sync_slop: float
    sync_queue_size: int
    qos_depth: int
    error_throttle_ms: int
    marker_hsv_lower: tuple[float, ...]
    marker_hsv_upper: tuple[float, ...]
    block_hsv_lower: tuple[float, ...]
    block_hsv_upper: tuple[float, ...]
    tile_width: int
    tile_height: int
    min_border_margin: int
    hsv_channels: int


# TYPED
@dataclass(frozen=True)
class SupervisorSpec:
    """Tunable timeouts and fixed Gazebo world coordinates for arena_supervisor."""

    episode_timeout: float
    service_wait_timeout: float
    call_timeout: float
    spin_step: float
    post_remove_settle: float
    post_spawn_settle: float
    post_episode_settle: float
    min_rtf_threshold: float
    low_rtf_max_duration: float
    max_consecutive_faults: int
    min_tokenizer_bound: float
    action_limit_margin: float
    action_bound_percentile: float
    disturbed_step: float
    min_grasp_spread: float
    min_usable_steps: int
    gz_remove_timeout_ms: int
    gz_create_timeout_ms: int
    gz_create_cli_timeout: float
    spawn_jitter_xy: float
    spawn_xyz: tuple[float, ...]
    arm_axis_xy: tuple[float, ...]
    bin_half_extent: float
    entity_fall_z_min: float
    block_damping_ratio: float


# TYPED
@dataclass(frozen=True)
class MlSpec:
    """Tunable hyperparameters and fixed tensor/ONNX contracts for RT-1 Lite on 4 GB VRAM."""

    tokens_per_frame: int
    token_dim: int
    token_learner_hidden: int
    transformer_depth: int
    transformer_heads: int
    dropout: float
    batch_size: int
    epochs: int
    backbone_lr: float
    head_lr: float
    weight_decay: float
    grad_clip_norm: float
    warmup_ratio: float
    val_split_ratio: float
    lambda_route: float
    lambda_grip: float
    precise_bn_batches: int
    brightness_jitter: float
    contrast_jitter: float
    route_onset_dq1: float
    homing_boundary_dq: float
    state_noise_std: tuple[float, ...]
    num_frames: int
    num_bins: int
    min_num_bins: int
    action_dim: int
    state_dim: int
    state_groups: tuple[int, ...]
    embed_dim: int
    route_classes: int
    image_size: int
    image_channels: int
    backbone_channels: int
    mlp_ratio: int
    causal_mask_fill: float
    onnx_opset: int
    onnx_atol: float
    imagenet_mean_rgb: tuple[float, ...]
    imagenet_std_rgb: tuple[float, ...]
    state_center: tuple[float, ...]
    state_scale: tuple[float, ...]
    state_clip: float


def _parse_prompts(raw_prompts: Any) -> dict[PromptId, PromptRuleSpec]:
    """
    Purpose:    Validates all four prompt entries in params.yaml and converts them to enums.
    Input:      raw_prompts Any, the `prompts` mapping under shared_contracts.fixed.
    Output:     dict mapping every PromptId to its PromptRuleSpec.
    Complexity: O(p) time, O(p) memory, p = number of PromptId members.
    Hazards:    ContractViolationError on a missing prompt, unknown enum name or empty text.
    """
    # CONTRACT
    invariant(isinstance(raw_prompts, Mapping), "shared_contracts.fixed.prompts must be a mapping")
    parsed: dict[PromptId, PromptRuleSpec] = {}
    for pid in PromptId:
        section = f"prompts.{pid.name}"
        p_sec = _req(raw_prompts, pid.name, "prompts")
        axis_name = str(_req(p_sec, "axis", section))
        bin_name = str(_req(p_sec, "special_bin", section))
        invariant(axis_name in SortingAxis.__members__, f"{section}.axis invalid: {axis_name}")
        invariant(bin_name in BinId.__members__, f"{section}.special_bin invalid: {bin_name}")
        axis = SortingAxis[axis_name]
        special_bin = BinId[bin_name]
        invariant(special_bin is not BinId.UNKNOWN, f"{section}.special_bin cannot be UNKNOWN")
        special_class = str(_req(p_sec, "special_class", section))
        invariant(
            (axis is SortingAxis.STIFFNESS and special_class in ("SOFT", "STIFF"))
            or (axis is SortingAxis.MASS and special_class in ("LIGHT", "HEAVY")),
            f"Invalid special_class {special_class!r} for axis {axis.name}",
        )
        text = str(_req(p_sec, "text", section)).strip()
        invariant(len(text) > 0, f"Prompt {pid.name} text cannot be empty")
        parsed[pid] = PromptRuleSpec(
            prompt_id=pid,
            axis=axis,
            special_class_name=special_class,
            special_bin=special_bin,
            text=text,
        )
    return parsed


def _build_ik_spec(exec_tun: Mapping[str, Any]) -> IkSpec:
    """
    Purpose:    Builds the typed IK solver settings from simplex_executor_node.tunable.
    Input:      exec_tun Mapping, tunable block of simplex_executor_node.
    Output:     IkSpec, frozen.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError on a missing key or wrong scalar type.
    """
    sec = "simplex_executor_node.tunable"
    return IkSpec(
        damping_lambda=_float(exec_tun, "ik_damping_lambda", sec),
        max_step=_float(exec_tun, "ik_max_step", sec),
        pos_tol=_float(exec_tun, "ik_pos_tol", sec),
        rot_tol=_float(exec_tun, "ik_rot_tol", sec),
        max_iters=_int(exec_tun, "ik_max_iters", sec),
        pos_weight=_float(exec_tun, "ik_pos_weight", sec),
        rot_weight=_float(exec_tun, "ik_rot_weight", sec),
    )


def _build_expert_spec(
    exec_tun: Mapping[str, Any], exec_fix: Mapping[str, Any], xy_dim: int
) -> ExpertSpec:
    """
    Purpose:    Builds the typed expert FSM and policy-mode settings from simplex_executor_node.
    Input:      exec_tun Mapping, tunable block of simplex_executor_node.
                exec_fix Mapping, fixed block of simplex_executor_node.
                xy_dim int, planar coordinate dimension from shared_contracts.fixed.
    Output:     ExpertSpec, frozen.
    Complexity: O(r) time, O(r) memory, r = retreat_rise_steps.
    Hazards:    ContractViolationError on a missing key, wrong type or mismatched array length.
    """
    t_sec = "simplex_executor_node.tunable"
    f_sec = "simplex_executor_node.fixed"
    rise_steps = _int(exec_fix, "retreat_rise_steps", f_sec)
    return ExpertSpec(
        motion_time_scale=_float(exec_tun, "motion_time_scale", t_sec),
        expert_joint_tol=_float(exec_tun, "expert_joint_tol", t_sec),
        min_eps_samples=_int(exec_tun, "min_eps_samples", t_sec),
        home_duration=_float(exec_tun, "home_duration", t_sec),
        pregrasp_duration=_float(exec_tun, "pregrasp_duration", t_sec),
        grasp_duration=_float(exec_tun, "grasp_duration", t_sec),
        regrasp_descend_duration=_float(exec_tun, "regrasp_descend_duration", t_sec),
        micro_lift_duration=_float(exec_tun, "micro_lift_duration", t_sec),
        carry_raise_duration=_float(exec_tun, "carry_raise_duration", t_sec),
        swing_to_bin_duration=_float(exec_tun, "swing_to_bin_duration", t_sec),
        lower_into_bin_duration=_float(exec_tun, "lower_into_bin_duration", t_sec),
        rise_step_duration=_float(exec_tun, "rise_step_duration", t_sec),
        retreat_duration=_float(exec_tun, "retreat_duration", t_sec),
        fail_home_duration=_float(exec_tun, "fail_home_duration", t_sec),
        settle_probe_wait=_float(exec_tun, "settle_probe_wait", t_sec),
        open_wait=_float(exec_tun, "open_wait", t_sec),
        lift_hold_wait=_float(exec_tun, "lift_hold_wait", t_sec),
        carry_settle_wait=_float(exec_tun, "carry_settle_wait", t_sec),
        release_wait=_float(exec_tun, "release_wait", t_sec),
        latch_min_dwell=_float(exec_tun, "latch_min_dwell", t_sec),
        stiffness_min_window=_float(exec_tun, "stiffness_min_window", t_sec),
        arm_relax_extra_wait=_float(exec_tun, "arm_relax_extra_wait", t_sec),
        arm_timeout_scale=_float(exec_tun, "arm_timeout_scale", t_sec),
        arm_timeout_offset=_float(exec_tun, "arm_timeout_offset", t_sec),
        grip_step_timeout=_float(exec_tun, "grip_step_timeout", t_sec),
        wait_timeout_offset=_float(exec_tun, "wait_timeout_offset", t_sec),
        probe_timeout_base=_float(exec_tun, "probe_timeout_base", t_sec),
        max_policy_step=_float(exec_tun, "max_policy_step", t_sec),
        max_policy_steps=_int(exec_tun, "max_policy_steps", t_sec),
        policy_action_timeout=_float(exec_tun, "policy_action_timeout", t_sec),
        policy_home_time=_float(exec_tun, "policy_home_time", t_sec),
        policy_done_tol=_float(exec_tun, "policy_done_tol", t_sec),
        joint_limit_margin=_float(exec_tun, "joint_limit_margin", t_sec),
        home_jitter_max=_float(exec_tun, "home_jitter_max", t_sec),
        disturb_approach_max=_float(exec_tun, "disturb_approach_max", t_sec),
        disturb_grasp_max=_float(exec_tun, "disturb_grasp_max", t_sec),
        disturb_carry_max=_float(exec_tun, "disturb_carry_max", t_sec),
        disturb_settle_time=_float(exec_tun, "disturb_settle_time", t_sec),
        max_regrasps=_int(exec_fix, "max_regrasps", f_sec),
        max_fsm_transitions_per_tick=_int(exec_fix, "max_fsm_transitions_per_tick", f_sec),
        retreat_rise_steps=rise_steps,
        grasp_pitch=_float(exec_fix, "grasp_pitch", f_sec),
        pedestal_xy=_float_list(exec_fix, "pedestal_xy", f_sec, xy_dim),
        blue_bin_xy=_float_list(exec_fix, "blue_bin_xy", f_sec, xy_dim),
        red_bin_xy=_float_list(exec_fix, "red_bin_xy", f_sec, xy_dim),
        pregrasp_z=_float(exec_fix, "pregrasp_z", f_sec),
        grasp_z=_float(exec_fix, "grasp_z", f_sec),
        lift_z=_float(exec_fix, "lift_z", f_sec),
        carry_waypoint_z=_float(exec_fix, "carry_waypoint_z", f_sec),
        retreat_high_z=_float(exec_fix, "retreat_high_z", f_sec),
        place_high_z=_float(exec_fix, "place_high_z", f_sec),
        place_low_z=_float(exec_fix, "place_low_z", f_sec),
        retreat_rise_z=_float_list(exec_fix, "retreat_rise_z", f_sec, rise_steps),
    )


def _build_perception_spec(
    perc_tun: Mapping[str, Any], perc_fix: Mapping[str, Any]
) -> PerceptionSpec:
    """
    Purpose:    Builds the typed perception settings from dual_cam_perception_node.
    Input:      perc_tun Mapping, tunable block of dual_cam_perception_node.
                perc_fix Mapping, fixed block of dual_cam_perception_node.
    Output:     PerceptionSpec, frozen.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError on a missing key or wrong HSV vector length.
    """
    t_sec = "dual_cam_perception_node.tunable"
    f_sec = "dual_cam_perception_node.fixed"
    hsv_ch = _int(perc_fix, "hsv_channels", f_sec)
    return PerceptionSpec(
        sync_slop=_float(perc_tun, "sync_slop", t_sec),
        sync_queue_size=_int(perc_tun, "sync_queue_size", t_sec),
        qos_depth=_int(perc_tun, "qos_depth", t_sec),
        error_throttle_ms=_int(perc_tun, "error_throttle_ms", t_sec),
        marker_hsv_lower=_float_list(perc_tun, "marker_hsv_lower", t_sec, hsv_ch),
        marker_hsv_upper=_float_list(perc_tun, "marker_hsv_upper", t_sec, hsv_ch),
        block_hsv_lower=_float_list(perc_tun, "block_hsv_lower", t_sec, hsv_ch),
        block_hsv_upper=_float_list(perc_tun, "block_hsv_upper", t_sec, hsv_ch),
        tile_width=_int(perc_fix, "tile_width", f_sec),
        tile_height=_int(perc_fix, "tile_height", f_sec),
        min_border_margin=_int(perc_fix, "min_border_margin", f_sec),
        hsv_channels=hsv_ch,
    )


def _build_supervisor_spec(
    sup_tun: Mapping[str, Any], sup_fix: Mapping[str, Any], xy_dim: int, xyz_dim: int
) -> SupervisorSpec:
    """
    Purpose:    Builds the typed Gazebo supervisor and dataset-audit settings.
    Input:      sup_tun Mapping, tunable block of arena_supervisor.
                sup_fix Mapping, fixed block of arena_supervisor.
                xy_dim int, planar coordinate dimension from shared_contracts.fixed.
                xyz_dim int, 3D coordinate dimension from shared_contracts.fixed.
    Output:     SupervisorSpec, frozen.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError on a missing key or wrong spawn_xyz or arm_axis_xy
                length.
    """
    t_sec = "arena_supervisor.tunable"
    f_sec = "arena_supervisor.fixed"
    return SupervisorSpec(
        episode_timeout=_float(sup_tun, "episode_timeout", t_sec),
        service_wait_timeout=_float(sup_tun, "service_wait_timeout", t_sec),
        call_timeout=_float(sup_tun, "call_timeout", t_sec),
        spin_step=_float(sup_tun, "spin_step", t_sec),
        post_remove_settle=_float(sup_tun, "post_remove_settle", t_sec),
        post_spawn_settle=_float(sup_tun, "post_spawn_settle", t_sec),
        post_episode_settle=_float(sup_tun, "post_episode_settle", t_sec),
        min_rtf_threshold=_float(sup_tun, "min_rtf_threshold", t_sec),
        low_rtf_max_duration=_float(sup_tun, "low_rtf_max_duration", t_sec),
        max_consecutive_faults=_int(sup_tun, "max_consecutive_faults", t_sec),
        min_tokenizer_bound=_float(sup_tun, "min_tokenizer_bound", t_sec),
        action_limit_margin=_float(sup_tun, "action_limit_margin", t_sec),
        action_bound_percentile=_float(sup_tun, "action_bound_percentile", t_sec),
        disturbed_step=_float(sup_tun, "disturbed_step", t_sec),
        min_grasp_spread=_float(sup_tun, "min_grasp_spread", t_sec),
        min_usable_steps=_int(sup_tun, "min_usable_steps", t_sec),
        gz_remove_timeout_ms=_int(sup_tun, "gz_remove_timeout_ms", t_sec),
        gz_create_timeout_ms=_int(sup_tun, "gz_create_timeout_ms", t_sec),
        gz_create_cli_timeout=_float(sup_tun, "gz_create_cli_timeout", t_sec),
        spawn_jitter_xy=_float(sup_tun, "spawn_jitter_xy", t_sec),
        spawn_xyz=_float_list(sup_fix, "spawn_xyz", f_sec, xyz_dim),
        arm_axis_xy=_float_list(sup_fix, "arm_axis_xy", f_sec, xy_dim),
        bin_half_extent=_float(sup_fix, "bin_half_extent", f_sec),
        entity_fall_z_min=_float(sup_fix, "entity_fall_z_min", f_sec),
        block_damping_ratio=_float(sup_fix, "block_damping_ratio", f_sec),
    )


def _build_ml_spec(ml_tun: Mapping[str, Any], ml_fix: Mapping[str, Any]) -> MlSpec:
    """
    Purpose:    Builds the typed RT-1 Lite and training settings from vla_ml.
    Input:      ml_tun Mapping, tunable block of vla_ml.
                ml_fix Mapping, fixed block of vla_ml.
    Output:     MlSpec, frozen.
    Complexity: O(1) time, O(1) memory.
    Hazards:    ContractViolationError on a missing key or mismatched normalization vector size.
    """
    t_sec = "vla_ml.tunable"
    f_sec = "vla_ml.fixed"
    state_dim = _int(ml_fix, "state_dim", f_sec)
    img_ch = _int(ml_fix, "image_channels", f_sec)
    return MlSpec(
        tokens_per_frame=_int(ml_tun, "tokens_per_frame", t_sec),
        token_dim=_int(ml_tun, "token_dim", t_sec),
        token_learner_hidden=_int(ml_tun, "token_learner_hidden", t_sec),
        transformer_depth=_int(ml_tun, "transformer_depth", t_sec),
        transformer_heads=_int(ml_tun, "transformer_heads", t_sec),
        dropout=_float(ml_tun, "dropout", t_sec),
        batch_size=_int(ml_tun, "batch_size", t_sec),
        epochs=_int(ml_tun, "epochs", t_sec),
        backbone_lr=_float(ml_tun, "backbone_lr", t_sec),
        head_lr=_float(ml_tun, "head_lr", t_sec),
        weight_decay=_float(ml_tun, "weight_decay", t_sec),
        grad_clip_norm=_float(ml_tun, "grad_clip_norm", t_sec),
        warmup_ratio=_float(ml_tun, "warmup_ratio", t_sec),
        val_split_ratio=_float(ml_tun, "val_split_ratio", t_sec),
        lambda_route=_float(ml_tun, "lambda_route", t_sec),
        lambda_grip=_float(ml_tun, "lambda_grip", t_sec),
        precise_bn_batches=_int(ml_tun, "precise_bn_batches", t_sec),
        brightness_jitter=_float(ml_tun, "brightness_jitter", t_sec),
        contrast_jitter=_float(ml_tun, "contrast_jitter", t_sec),
        route_onset_dq1=_float(ml_tun, "route_onset_dq1", t_sec),
        homing_boundary_dq=_float(ml_tun, "homing_boundary_dq", t_sec),
        state_noise_std=_float_list(ml_tun, "state_noise_std", t_sec, state_dim),
        num_frames=_int(ml_fix, "num_frames", f_sec),
        num_bins=_int(ml_fix, "num_bins", f_sec),
        min_num_bins=_int(ml_fix, "min_num_bins", f_sec),
        action_dim=_int(ml_fix, "action_dim", f_sec),
        state_dim=state_dim,
        state_groups=_group_sizes(ml_fix, "state_groups", f_sec, state_dim),
        embed_dim=_int(ml_fix, "embed_dim", f_sec),
        route_classes=_int(ml_fix, "route_classes", f_sec),
        image_size=_int(ml_fix, "image_size", f_sec),
        image_channels=img_ch,
        backbone_channels=_int(ml_fix, "backbone_channels", f_sec),
        mlp_ratio=_int(ml_fix, "mlp_ratio", f_sec),
        causal_mask_fill=_float(ml_fix, "causal_mask_fill", f_sec),
        onnx_opset=_int(ml_fix, "onnx_opset", f_sec),
        onnx_atol=_float(ml_fix, "onnx_atol", f_sec),
        imagenet_mean_rgb=_float_list(ml_fix, "imagenet_mean_rgb", f_sec, img_ch),
        imagenet_std_rgb=_float_list(ml_fix, "imagenet_std_rgb", f_sec, img_ch),
        state_center=_float_list(ml_fix, "state_center", f_sec, state_dim),
        state_scale=_float_list(ml_fix, "state_scale", f_sec, state_dim),
        state_clip=_float(ml_fix, "state_clip", f_sec),
    )


# TYPED
@dataclass(frozen=True)
class SystemConfig:
    """
    Every value of params.yaml: typed, checked and frozen.

    Units: forces N, masses kg, stiffness N/m, damping N*s/m, lengths m, angles rad, rates Hz,
    ages and timeouts s, slip_threshold and border_margin px, areas px^2, contact_slip m/s per N.
    """

    gravity: float
    plate_mass: float
    friction_mu: float
    contact_faces: int
    arm_dof: int
    finger_dof: int
    spatial_xy_dim: int
    spatial_xyz_dim: int
    light_hold_margin: float
    heavy_slip_margin: float
    regrasp_hold_margin: float
    stiffness_separation: float

    open_force: float
    contact_force: float
    probe_force: float
    soft_probe_max_force: float
    soft_carry_force: float
    regrasp_force: float
    heavy_carry_force: float
    max_squeeze_force: float
    contact_slip: float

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
    floor_near_table_margin: float
    carry_z: float
    carry_yaw: float
    pose_home: tuple[float, ...]
    finger_limits: tuple[float, ...]
    finger_stop_margin: float
    closed_stop_grip_lost_margin: float
    min_reference_width: float
    finger_still: float
    arm_still: float
    finger_still_ticks: int
    pre_latch_timeout: float

    train_soft: tuple[tuple[float, float], ...]
    train_stiff: tuple[tuple[float, float], ...]
    eval_soft: tuple[tuple[float, float], ...]
    eval_stiff: tuple[tuple[float, float], ...]
    train_light_mass: tuple[tuple[float, float], ...]
    train_heavy_mass: tuple[tuple[float, float], ...]
    eval_light_mass: tuple[tuple[float, float], ...]
    eval_heavy_mass: tuple[tuple[float, float], ...]
    prompts: Mapping[PromptId, PromptRuleSpec]

    ik: IkSpec
    expert: ExpertSpec
    perception: PerceptionSpec
    supervisor: SupervisorSpec
    ml: MlSpec

    def __post_init__(self) -> None:
        """
        Purpose:    Rejects any tunable or fixed combination the robot could not work with: wrong
                    force order, blocks that slip or hold when they should not, soft and stiff too
                    close, bad timing, bad geometry, disturbances the shield would cut or
                    inconsistent ML dimensions.
        Input:      None, uses the typed fields.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = number of dataset intervals.
        Hazards:    ContractViolationError on the first broken rule. Runs on every construction,
                    dataclasses.replace included.
        """
        # CONTRACT
        invariant(self.contact_faces > 0, "contact_faces must be positive")
        invariant(self.open_force < 0.0, "open_force must be negative (outward effort)")
        invariant(self.contact_slip >= 0.0, "contact_slip must be >= 0")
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
        faces = float(self.contact_faces)
        probe_hold = faces * self.friction_mu * self.probe_force
        regrasp_hold = faces * self.friction_mu * self.regrasp_force
        invariant(
            max_light * self.gravity < self.light_hold_margin * probe_hold,
            f"Light block ({max_light} kg) is too close to slipping at "
            f"probe_force={self.probe_force} N!",
        )
        invariant(
            min_heavy * self.gravity > self.heavy_slip_margin * probe_hold,
            f"Heavy block ({min_heavy} kg) will fail to slip at "
            f"probe_force={self.probe_force} N!",
        )
        invariant(
            regrasp_hold > self.regrasp_hold_margin * (max_heavy * self.gravity),
            f"regrasp_force={self.regrasp_force} N cannot reliably hold "
            f"the heaviest block ({max_heavy} kg)!",
        )

        max_soft_k = max(hi for _, hi in self.train_soft + self.eval_soft)
        min_stiff_k = min(lo for lo, _ in self.train_stiff + self.eval_stiff)
        invariant(
            max_soft_k * self.stiffness_separation <= min_stiff_k,
            f"Soft k_max ({max_soft_k}) and stiff k_min ({min_stiff_k}) lack required separation!",
        )

        invariant(
            self.control_rate >= self.policy_rate > 0.0, "control_rate must be >= policy_rate > 0"
        )
        invariant(
            0.0 < self.workspace_floor_z < self.carry_z,
            "workspace_floor_z must stay strictly above z = 0 and below carry_z",
        )
        invariant(len(self.pose_home) == self.arm_dof, "pose_home length must equal arm_dof")
        invariant(
            len(self.finger_limits) == self.finger_dof
            and self.finger_limits[0] < self.finger_limits[1]
            and (self.finger_limits[1] - self.finger_limits[0]) > faces * self.finger_stop_margin,
            "Invalid finger_limits or finger_stop_margin",
        )
        invariant(self.expert.max_policy_step > 0.0, "max_policy_step must be positive")
        invariant(self.expert.joint_limit_margin >= 0.0, "joint_limit_margin must be >= 0")
        for name in ("home_jitter_max", *_DISTURB_SCALES):
            invariant(
                0.0 <= getattr(self.expert, name) < self.windup_guard,
                f"{name} must be >= 0 and stay below windup_guard",
            )
        invariant(self.expert.disturb_settle_time > 0.0, "disturb_settle_time must be positive")
        invariant(
            0.0 <= self.supervisor.spawn_jitter_xy < self.supervisor.bin_half_extent,
            "spawn_jitter_xy must be >= 0 and below bin_half_extent",
        )
        invariant(
            self.border_margin >= self.perception.min_border_margin,
            "border_margin must be >= min_border_margin to catch FOV clipping",
        )
        invariant(
            self.perception.tile_width == self.ml.image_size
            and self.contact_faces * self.perception.tile_height == self.ml.image_size,
            "Stacked camera tiles must match ml.image_size x ml.image_size",
        )
        invariant(
            self.ml.num_bins >= self.ml.min_num_bins
            and self.ml.token_dim % self.ml.transformer_heads == 0,
            "Invalid ML bin count or transformer head divisibility",
        )

    @classmethod
    def from_yaml_text(cls, yaml_text: str) -> SystemConfig:
        """
        Purpose:    Builds and checks SystemConfig from raw YAML text, used by file loading and
                    negative-space unit tests.
        Input:      yaml_text str, content of params.yaml.
        Output:     SystemConfig, frozen.
        Complexity: O(n) time, O(n) memory, n = text length.
        Hazards:    ContractViolationError on any missing key, duplicate key, wrong type or broken
                    physical invariant.
        """
        raw = parse_strict_yaml(yaml_text)
        sh_tun, sh_fix = _module_split(raw, "shared_contracts")
        gr_tun, gr_fix = _module_split(raw, "gripper_centering_controller")
        ex_tun, ex_fix = _module_split(raw, "simplex_executor_node")
        pe_tun, pe_fix = _module_split(raw, "dual_cam_perception_node")
        su_tun, su_fix = _module_split(raw, "arena_supervisor")
        ml_tun, ml_fix = _module_split(raw, "vla_ml")

        sh_t = "shared_contracts.tunable"
        sh_f = "shared_contracts.fixed"
        gr_t = "gripper_centering_controller.tunable"
        gr_f = "gripper_centering_controller.fixed"
        ex_t = "simplex_executor_node.tunable"
        ex_f = "simplex_executor_node.fixed"
        pe_t = "dual_cam_perception_node.tunable"

        arm_dof = _int(sh_fix, "arm_dof", sh_f)
        finger_dof = _int(sh_fix, "finger_dof", sh_f)
        xy_dim = _int(sh_fix, "spatial_xy_dim", sh_f)
        xyz_dim = _int(sh_fix, "spatial_xyz_dim", sh_f)

        return cls(
            gravity=_float(sh_fix, "gravity", sh_f),
            plate_mass=_float(sh_fix, "plate_mass", sh_f),
            friction_mu=_float(sh_fix, "friction_mu", sh_f),
            contact_faces=_int(sh_fix, "contact_faces", sh_f),
            arm_dof=arm_dof,
            finger_dof=finger_dof,
            spatial_xy_dim=xy_dim,
            spatial_xyz_dim=xyz_dim,
            light_hold_margin=_float(sh_fix, "light_hold_margin", sh_f),
            heavy_slip_margin=_float(sh_fix, "heavy_slip_margin", sh_f),
            regrasp_hold_margin=_float(sh_fix, "regrasp_hold_margin", sh_f),
            stiffness_separation=_float(sh_fix, "stiffness_separation", sh_f),
            open_force=_float(sh_tun, "open_force", sh_t),
            contact_force=_float(sh_tun, "contact_force", sh_t),
            probe_force=_float(sh_tun, "probe_force", sh_t),
            soft_probe_max_force=_float(sh_tun, "soft_probe_max_force", sh_t),
            soft_carry_force=_float(sh_tun, "soft_carry_force", sh_t),
            regrasp_force=_float(sh_tun, "regrasp_force", sh_t),
            heavy_carry_force=_float(sh_tun, "heavy_carry_force", sh_t),
            max_squeeze_force=_float(sh_tun, "max_squeeze_force", sh_t),
            contact_slip=_float(sh_tun, "contact_slip", sh_t),
            centering_stiffness=_float(gr_tun, "centering_stiffness", gr_t),
            centering_damping=_float(gr_tun, "centering_damping", gr_t),
            max_finger_effort=_float(gr_fix, "max_finger_effort", gr_f),
            cmd_timeout=_float(gr_tun, "cmd_timeout", gr_t),
            soft_eps_threshold=_float(ex_tun, "soft_eps_threshold", ex_t),
            slip_threshold=_float(ex_tun, "slip_threshold", ex_t),
            min_grip_eps=_float(ex_tun, "min_grip_eps", ex_t),
            soft_cooldown_ticks=_int(ex_tun, "soft_cooldown_ticks", ex_t),
            metrics_max_age=_float(ex_tun, "metrics_max_age", ex_t),
            max_frame_age=_float(ex_tun, "max_frame_age", ex_t),
            border_margin=_int(pe_tun, "border_margin", pe_t),
            min_marker_area=_float(pe_tun, "min_marker_area", pe_t),
            min_block_area=_float(pe_tun, "min_block_area", pe_t),
            min_marker_area_ratio=_float(pe_tun, "min_marker_area_ratio", pe_t),
            control_rate=_float(ex_tun, "control_rate", ex_t),
            policy_rate=_float(ex_tun, "policy_rate", ex_t),
            windup_guard=_float(ex_tun, "windup_guard", ex_t),
            workspace_floor_z=_float(ex_fix, "workspace_floor_z", ex_f),
            floor_near_table_margin=_float(ex_fix, "floor_near_table_margin", ex_f),
            carry_z=_float(ex_fix, "carry_z", ex_f),
            carry_yaw=_float(ex_fix, "carry_yaw", ex_f),
            pose_home=_float_list(ex_fix, "pose_home", ex_f, arm_dof),
            finger_limits=_float_list(sh_fix, "finger_limits", sh_f, finger_dof),
            finger_stop_margin=_float(ex_fix, "finger_stop_margin", ex_f),
            closed_stop_grip_lost_margin=_float(ex_fix, "closed_stop_grip_lost_margin", ex_f),
            min_reference_width=_float(ex_fix, "min_reference_width", ex_f),
            finger_still=_float(ex_tun, "finger_still", ex_t),
            arm_still=_float(ex_tun, "arm_still", ex_t),
            finger_still_ticks=_int(ex_tun, "finger_still_ticks", ex_t),
            pre_latch_timeout=_float(ex_tun, "pre_latch_timeout", ex_t),
            train_soft=_intervals(sh_fix, "train_soft", sh_f),
            train_stiff=_intervals(sh_fix, "train_stiff", sh_f),
            eval_soft=_intervals(sh_fix, "eval_soft", sh_f),
            eval_stiff=_intervals(sh_fix, "eval_stiff", sh_f),
            train_light_mass=_intervals(sh_fix, "train_light_mass", sh_f),
            train_heavy_mass=_intervals(sh_fix, "train_heavy_mass", sh_f),
            eval_light_mass=_intervals(sh_fix, "eval_light_mass", sh_f),
            eval_heavy_mass=_intervals(sh_fix, "eval_heavy_mass", sh_f),
            prompts=_parse_prompts(_req(sh_fix, "prompts", sh_f)),
            ik=_build_ik_spec(ex_tun),
            expert=_build_expert_spec(ex_tun, ex_fix, xy_dim),
            perception=_build_perception_spec(pe_tun, pe_fix),
            supervisor=_build_supervisor_spec(su_tun, su_fix, xy_dim, xyz_dim),
            ml=_build_ml_spec(ml_tun, ml_fix),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> SystemConfig:
        """
        Purpose:    The only place in Python that reads params.yaml from disk.
        Input:      path str or Path, location of params.yaml.
        Output:     SystemConfig, frozen.
        Complexity: O(n) time, O(n) memory, n = file size.
        Hazards:    ContractViolationError on a missing file, missing key, duplicate key, wrong
                    type or broken rule.
        """
        yaml_path = Path(path)
        # CONTRACT
        invariant(yaml_path.is_file(), f"Config file does not exist: {yaml_path}")
        return cls.from_yaml_text(yaml_path.read_text(encoding="utf-8"))
