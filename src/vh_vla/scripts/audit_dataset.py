#!/usr/bin/env python3
"""
audit_dataset.py
What:  Post-collection dataset quality gate verifying atomic completion, PNG/step count parity,
       finite action targets, Rule-A soft-overgrip compliance, data variety and computing
       256-bin action bounds.
Core:  audit_split, _report_variety
Shell: main (CLI argument parsing, params.yaml loading, JSON report write)
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
from pathlib import Path

import numpy as np
from vh_vla.core.contracts import EpisodePhase, SystemConfig, invariant
from vh_vla.ml.tokenizer_and_data import is_usable_episode

LOGGER = logging.getLogger(__name__)
JOINT_NAMES = ("dq1_rad", "dq2_rad", "dq3_rad", "dq4_rad")
RULE_A_TOLERANCE_N = 1.0e-6
ACTION_BOUND_PERCENTILE = 99.9
LIMIT_ROUND_DIGITS = 5
PERCENT = 100.0
DISTURBED_STEP_RAD = 0.02
MIN_GRASP_SPREAD_RAD = 1.0e-4
JSON_INDENT = 2


def _default_params_yaml() -> Path:
    """
    Purpose:    Resolves the default params.yaml path from repository root or installed vh_vla.
    Input:      None.
    Output:     Path to params.yaml.
    Complexity: O(d) time, O(1) memory, d = directory depth.
    Hazards:    Returns a clear fallback path if params.yaml is not found before CLI validation.
    """
    for parent in Path(__file__).resolve().parents:
        for candidate in (parent / "params.yaml", parent / "config" / "params.yaml"):
            if candidate.is_file():
                return candidate
    return Path("params.yaml")


def _report_variety(grasp_poses: list[np.ndarray], offsets: list[np.ndarray]) -> None:
    """
    Purpose:    Reports how much the recordings differ from each other. A model trained on
                identical paths never sees how to correct an error.
    Input:      grasp_poses list of (dof,) executed poses in rad when the gripper starts to close,
                offsets list of (T, dof) executed minus clean pose in rad.
    Output:     None (logs the spread and warns when there is none).
    Complexity: O(E * T) in episodes E and per-episode steps T.
    Hazards:    None.
    """
    spread = np.std(np.array(grasp_poses), axis=0) if grasp_poses else np.zeros(1)
    disturbed = np.max(np.abs(np.concatenate(offsets, axis=0)), axis=1) > DISTURBED_STEP_RAD
    LOGGER.info(
        "  Spread of the grasp pose: %s rad | Disturbed steps: %.1f%%",
        np.array2string(spread, precision=4),
        PERCENT * float(np.mean(disturbed)),
    )
    if float(np.max(spread)) < MIN_GRASP_SPREAD_RAD:
        LOGGER.warning(
            "  WARNING: every episode grasps at the same pose, so the data show no corrections. "
            "Record again without --no-variation."
        )


def audit_split(split_dir: Path, cfg: SystemConfig, write_limits: bool) -> None:
    """
    Purpose:    Audits all recorded episodes inside split_dir for crash remnants, finite targets
                and Rule-A compliance, optionally writing symmetric tokenizer bounds.
    Input:      split_dir Path, cfg SystemConfig from params.yaml, write_limits bool.
    Output:     None (logs summary and optionally writes split_dir/action_limits.json).
    Complexity: O(E * T) in episodes E and per-episode steps T.
    Hazards:    ContractViolationError on crash folders, missing episodes, NaN or Rule-A violation.
                Recordings without q_ref count as undisturbed.
    """
    # NEGATIVE SPACE
    tmp_dirs = list(split_dir.glob(".tmp_episode_*"))
    invariant(not tmp_dirs, f"Found uncleaned crash folders in {split_dir}: {tmp_dirs}")

    ep_dirs = sorted(split_dir.glob("episode_*"))
    invariant(len(ep_dirs) > 0, f"No episode_* folders found in {split_dir}")

    arm_dof = cfg.arm_dof
    usable_dq: list[np.ndarray] = []
    cell_counts: dict[tuple[str, str, str], int] = collections.Counter()
    usable_count = 0
    grasp_poses: list[np.ndarray] = []
    offsets: list[np.ndarray] = []

    for ep_dir in ep_dirs:
        meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
        res = json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))
        steps = np.load(ep_dir / "steps.npz")
        frames = list((ep_dir / "frames").glob("*.png"))
        invariant(
            len(frames) == int(meta["num_steps"]),
            f"{ep_dir.name}: PNG count {len(frames)} != num_steps {meta['num_steps']}",
        )
        if not is_usable_episode(meta, res):
            continue

        info = meta["episode"]
        valid = steps["action_valid"].astype(bool)
        act = steps["action"][valid]
        invariant(bool(np.all(np.isfinite(act))), f"{ep_dir.name}: non-finite action target")

        # CONTRACT
        if info["stiffness_class"] == "soft" and info["mass_class"] == "light":
            max_f = float(np.max(act[:, arm_dof])) if len(act) else 0.0
            invariant(
                max_f <= cfg.soft_carry_force + RULE_A_TOLERANCE_N,
                f"{ep_dir.name}: soft+light expert violated Rule A ({max_f:.2f} N)",
            )

        usable_dq.append(act[:, :arm_dof])
        q_cmd = steps["q_cmd"]
        q_ref = steps["q_ref"] if "q_ref" in steps.files else q_cmd
        offsets.append(q_cmd - q_ref)
        probing = np.flatnonzero(steps["phase"] == int(EpisodePhase.PINCH_PROBE))
        if probing.size > 0:
            grasp_poses.append(q_cmd[probing[0]])
        cell_counts[(info["prompt_name"], info["stiffness_class"], info["mass_class"])] += 1
        usable_count += 1

    invariant(usable_count > 0, f"Zero usable episodes passed audit in {split_dir}")
    all_dq = np.concatenate(usable_dq, axis=0)

    LOGGER.info("Audit PASSED on %s: %d/%d usable episodes", split_dir, usable_count, len(ep_dirs))
    LOGGER.info(
        "  Balanced cells covered: %d | Total 5 Hz transitions: %d", len(cell_counts), len(all_dq)
    )

    _report_variety(grasp_poses, offsets)

    if write_limits:
        limits: dict[str, dict[str, float]] = {}
        for idx, name in enumerate(JOINT_NAMES):
            pct_bound = float(np.percentile(np.abs(all_dq[:, idx]), ACTION_BOUND_PERCENTILE))
            bound = max(
                pct_bound * cfg.supervisor.action_limit_margin, cfg.supervisor.min_tokenizer_bound
            )
            limits[name] = {
                "min": round(-bound, LIMIT_ROUND_DIGITS),
                "max": round(bound, LIMIT_ROUND_DIGITS),
            }
        limits["grip_force_n"] = {
            "min": float(cfg.open_force),
            "max": float(cfg.max_squeeze_force),
        }
        out_path = split_dir / "action_limits.json"
        out_path.write_text(json.dumps(limits, indent=JSON_INDENT), encoding="utf-8")
        LOGGER.info("  Wrote 256-bin tokenizer bounds -> %s", out_path)


def main() -> None:
    """
    Purpose:    CLI entry point loading params.yaml and running audit_split on --split-dir.
    Input:      None (reads sys.argv).
    Output:     None.
    Complexity: O(E * T) in episodes and steps.
    Hazards:    ContractViolationError on failed audit or invalid params.yaml.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--params", default=str(_default_params_yaml()))
    parser.add_argument("--write-limits", action="store_true")
    args = parser.parse_args()
    cfg = SystemConfig.from_yaml(Path(args.params))
    audit_split(Path(args.split_dir), cfg, args.write_limits)


if __name__ == "__main__":
    main()
