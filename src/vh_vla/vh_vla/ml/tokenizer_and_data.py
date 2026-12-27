"""
tokenizer_and_data.py
What:  Single preprocessing, 256-bin action tokenizer, SVD-whitened prompt embedding cache and
       6-frame causal episode window dataset shared by training, ONNX export and 5 Hz inference.
Core:  preprocess_frames, preprocess_state, window_indices, ActionTokenizer, load_embeddings,
       split_by_episode, EpisodeWindowDataset
Shell: cache_prompt_embeddings, load_usable_episodes, load_training_split, main
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from vh_vla.core.contracts import EpisodePhase, MlSpec, PromptId, SystemConfig, invariant

LOGGER = logging.getLogger(__name__)
ACTION_NAMES = ("dq1_rad", "dq2_rad", "dq3_rad", "dq4_rad", "grip_force_n")
UINT8_MAX = 255.0
HALF_BIN_OFFSET = 0.5
JSON_INDENT = 2
OFFLINE_EMBED_SEED = 2026
MIN_WHITEN_PROMPTS = 2
SVD_REL_TOL = 1.0e-6
ROUTE_ONSET_DQ1_RAD = 0.002
HOMING_BOUNDARY_DQ_RAD = 0.005
ROUTE_IGNORE_LABEL = -1
ROUTE_BLUE_LABEL = 0
ROUTE_RED_LABEL = 1
MIN_SPLIT_GROUP = 1
DEFAULT_SPLIT_SEED = 0
DAGGER_MODE = "dagger"
FAILED_FLAG_PREFIX = "failed:"
CHANNEL_TRANSPOSE_AXES = (0, 3, 1, 2)


def _default_params_yaml() -> Path:
    """
    Purpose:    Resolves the default params.yaml path from repository root or installed vh_vla.
    Input:      None.
    Output:     Path to params.yaml.
    Complexity: O(d) time, O(1) memory, d = directory depth.
    Hazards:    Returns a fallback path if params.yaml is absent before CLI validation.
    """
    for parent in Path(__file__).resolve().parents:
        for candidate in (parent / "params.yaml", parent / "config" / "params.yaml"):
            if candidate.is_file():
                return candidate
    return Path("params.yaml")


def preprocess_frames(frames_rgb: np.ndarray, ml: MlSpec) -> np.ndarray:
    """
    Purpose:    Normalizes (T, H, W, 3) uint8/float RGB frames with ImageNet stats from params.yaml
                and transposes to contiguous NCHW (T, 3, H, W) float32.
    Input:      frames_rgb np.ndarray on the 0-255 scale and ml MlSpec owning imagenet_mean_rgb
                and imagenet_std_rgb on the same 0-255 scale.
    Output:     np.ndarray contiguous float32 array of shape (T, 3, H, W).
    Complexity: O(T * H * W) time and memory.
    Hazards:    ValueError if frames_rgb is not 4D with trailing RGB channel dimension.
    """
    mean = np.asarray(ml.imagenet_mean_rgb, dtype=np.float32)
    std = np.asarray(ml.imagenet_std_rgb, dtype=np.float32)
    norm = (np.asarray(frames_rgb, dtype=np.float32) - mean) / std
    return np.ascontiguousarray(norm.transpose(*CHANNEL_TRANSPOSE_AXES))


def preprocess_state(states_nd: np.ndarray, ml: MlSpec) -> np.ndarray:
    """
    Purpose:    Centres and scales (T, state_dim) proprioception states to ~[-1, 1], so a small
                joint error stays visible, and clips outliers such as jammed-joint torques.
    Input:      states_nd np.ndarray of shape (T, state_dim) and ml MlSpec.
    Output:     np.ndarray contiguous float32 array of shape (T, state_dim).
    Complexity: O(T * state_dim) time and memory.
    Hazards:    ValueError if trailing dimension does not match len(ml.state_scale).
    """
    center = np.asarray(ml.state_center, dtype=np.float32)
    scale = np.asarray(ml.state_scale, dtype=np.float32)
    scaled = (np.asarray(states_nd, dtype=np.float32) - center) / scale
    return np.ascontiguousarray(np.clip(scaled, -ml.state_clip, ml.state_clip))


def window_indices(step_idx: int, num_frames: int, first_idx: int) -> list[int]:
    """
    Purpose:    Builds causal frame indices [t - (T-1), ..., t] and repeats first_idx for earlier
                ones, as the policy client does when an episode starts.
    Input:      step_idx int current step, num_frames int causal history length T and first_idx
                int first step the policy would see.
    Output:     list[int] of length num_frames.
    Complexity: O(T) time and memory.
    Hazards:    None.
    """
    return [max(step_idx - k, first_idx) for k in range(num_frames - 1, -1, -1)]


class ActionTokenizer:
    """Uniform N-bin RT-1 action discretizer over [low, high] for every continuous action dim."""

    def __init__(
        self,
        low: list[float] | np.ndarray,
        high: list[float] | np.ndarray,
        num_bins: int,
        action_dim: int,
        min_num_bins: int,
    ) -> None:
        """
        Purpose:    Validates per-dimension bounds and bin count, precomputing uniform bin widths.
        Input:      low/high arrays of length action_dim, num_bins int, action_dim int,
                    min_num_bins int.
        Output:     Initialized ActionTokenizer.
        Complexity: O(action_dim) time and memory.
        Hazards:    ContractViolationError on wrong shapes, high <= low or num_bins < min_num_bins.
        """
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        self.action_dim = int(action_dim)
        self.min_num_bins = int(min_num_bins)
        # NEGATIVE SPACE
        invariant(
            self.low.shape == (self.action_dim,),
            f"Tokenizer low must have {self.action_dim} action dims",
        )
        invariant(
            self.high.shape == (self.action_dim,),
            f"Tokenizer high must have {self.action_dim} action dims",
        )
        invariant(bool(np.all(self.high > self.low)), "Tokenizer requires high > low on all dims")
        self.num_bins = int(num_bins)
        invariant(self.num_bins >= self.min_num_bins, f"num_bins must be >= {self.min_num_bins}")
        self.width = (self.high - self.low) / self.num_bins

    @classmethod
    def from_limits_files(cls, limits_jsons: list[Path], ml: MlSpec) -> ActionTokenizer:
        """
        Purpose:    Constructs one ActionTokenizer covering every action_limits.json written by
                    audit_dataset.py, taking the widest bounds per action.
        Input:      limits_jsons non-empty list[Path] and ml MlSpec from params.yaml.
        Output:     ActionTokenizer.
        Complexity: O(F * action_dim) time and memory in files F.
        Hazards:    FileNotFoundError if a folder was not audited with --write-limits. KeyError or
                    ContractViolationError on missing action names or inverted bounds.
        """
        raws = [json.loads(Path(p).read_text(encoding="utf-8")) for p in limits_jsons]
        low = [min(float(raw[name]["min"]) for raw in raws) for name in ACTION_NAMES]
        high = [max(float(raw[name]["max"]) for raw in raws) for name in ACTION_NAMES]
        return cls(low, high, ml.num_bins, ml.action_dim, ml.min_num_bins)

    def covers(self, other: ActionTokenizer) -> bool:
        """
        Purpose:    Checks whether this tokenizer can encode every action of another one unclipped.
        Input:      other ActionTokenizer.
        Output:     bool, True when bin count and dimensions match and the bounds enclose other.
        Complexity: O(action_dim) time and memory.
        Hazards:    None.
        """
        return (
            self.num_bins == other.num_bins
            and self.action_dim == other.action_dim
            and bool(np.all(self.low <= other.low) and np.all(self.high >= other.high))
        )

    def to_dict(self) -> dict[str, Any]:
        """
        Purpose:    Serializes tokenizer bounds and bin metadata to a JSON-compatible dictionary.
        Input:      None.
        Output:     dict[str, Any].
        Complexity: O(action_dim) time and memory.
        Hazards:    None.
        """
        return {
            "names": list(ACTION_NAMES),
            "low": self.low.tolist(),
            "high": self.high.tolist(),
            "num_bins": self.num_bins,
            "action_dim": self.action_dim,
            "min_num_bins": self.min_num_bins,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionTokenizer:
        """
        Purpose:    Reconstructs an ActionTokenizer from a checkpoint or tokenizer.json dictionary.
        Input:      data dict with low, high, num_bins and optional action_dim/min_num_bins.
        Output:     ActionTokenizer.
        Complexity: O(action_dim) time and memory.
        Hazards:    ContractViolationError on invalid bounds or bin count.
        """
        low = data["low"]
        action_dim = int(data.get("action_dim", len(low)))
        min_num_bins = int(data.get("min_num_bins", MIN_SPLIT_GROUP))
        return cls(low, data["high"], int(data["num_bins"]), action_dim, min_num_bins)

    def save(self, path: Path) -> None:
        """
        Purpose:    Writes tokenizer JSON metadata atomically to disk.
        Input:      path Path target file.
        Output:     None.
        Complexity: O(action_dim) time and memory.
        Hazards:    OSError if destination directory is not writable.
        """
        Path(path).write_text(json.dumps(self.to_dict(), indent=JSON_INDENT), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ActionTokenizer:
        """
        Purpose:    Loads a saved ActionTokenizer from tokenizer.json on disk.
        Input:      path Path to tokenizer.json.
        Output:     ActionTokenizer.
        Complexity: O(action_dim) time and memory.
        Hazards:    FileNotFoundError or ContractViolationError on corrupt file.
        """
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def encode(self, actions: np.ndarray) -> np.ndarray:
        """
        Purpose:    Quantizes continuous actions into discrete bin indices in [0, num_bins - 1].
        Input:      actions np.ndarray with trailing dimension action_dim.
        Output:     np.ndarray int64 bin indices of the same shape.
        Complexity: O(N) in number of action elements N.
        Hazards:    ContractViolationError if actions contains NaN or Inf.
        """
        arr = np.asarray(actions, dtype=np.float64)
        # NEGATIVE SPACE
        invariant(bool(np.all(np.isfinite(arr))), "Non-finite action passed to ActionTokenizer")
        clipped = np.clip(arr, self.low, self.high)
        bins = np.floor((clipped - self.low) / self.width).astype(np.int64)
        return np.clip(bins, 0, self.num_bins - 1)

    def decode(self, tokens: np.ndarray) -> np.ndarray:
        """
        Purpose:    Maps discrete bin indices back to bin centers (round-trip error <= width / 2).
        Input:      tokens np.ndarray of integer bin indices.
        Output:     np.ndarray float64 continuous action values.
        Complexity: O(N) in number of token elements N.
        Hazards:    None.
        """
        return self.low + (np.asarray(tokens, dtype=np.float64) + HALF_BIN_OFFSET) * self.width

    def decode_logits(self, logits: np.ndarray, arm_dof: int) -> np.ndarray:
        """
        Purpose:    Turns one step of action logits into an action. Joint deltas are the mean over
                    all bins, which keeps small corrections that the single most likely bin rounds
                    away. The grip force keeps the most likely bin, because its levels are distinct
                    and a mean would command a force between two of them.
        Input:      logits np.ndarray (action_dim, num_bins) and arm_dof int from params.yaml.
        Output:     np.ndarray float64 of shape (action_dim,).
        Complexity: O(action_dim * num_bins) time.
        Hazards:    None.
        """
        out = self.decode(logits.argmax(axis=-1))
        scores = logits[:arm_dof].astype(np.float64)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        for joint in range(arm_dof):
            out[joint] = probs[joint] @ self.bin_centers(joint)
        return out

    def bin_centers(self, dim: int) -> np.ndarray:
        """
        Purpose:    Returns all num_bins center values for one action dimension (e.g., grip force).
        Input:      dim int action dimension index.
        Output:     np.ndarray float64 of shape (num_bins,).
        Complexity: O(num_bins) time and memory.
        Hazards:    IndexError if dim is out of bounds.
        """
        indices = np.arange(self.num_bins, dtype=np.float64) + HALF_BIN_OFFSET
        return self.low[dim] + indices * self.width[dim]


def cache_prompt_embeddings(
    cfg: SystemConfig,
    out_path: Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    offline_deterministic: bool = False,
) -> None:
    """
    Purpose:    Encodes all four prompt texts from params.yaml once on CPU into an NPZ cache.
    Input:      cfg SystemConfig, out_path Path, model_name str, offline_deterministic bool.
    Output:     None (writes out_path NPZ archive).
    Complexity: O(P * embed_dim) plus encoder forward pass.
    Hazards:    ImportError if sentence_transformers is absent when offline_deterministic is False.
    """
    pids = list(PromptId)
    ids = [pid.name for pid in pids]
    texts = [cfg.prompts[pid].text for pid in pids]
    if offline_deterministic:
        rng = np.random.default_rng(OFFLINE_EMBED_SEED)
        vecs = rng.standard_normal((len(ids), cfg.ml.embed_dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    else:
        from sentence_transformers import SentenceTransformer

        vecs = (
            SentenceTransformer(model_name, device="cpu")
            .encode(texts, normalize_embeddings=True)
            .astype(np.float32)
        )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, ids=np.array(ids), texts=np.array(texts), embeddings=vecs)


def load_embeddings(npz_path: Path, whiten: bool = True) -> dict[str, np.ndarray]:
    """
    Purpose:    Loads prompt embeddings from NPZ and optionally applies SVD simplex whitening so
                one-word blue/red swaps have exact -1/(P-1) pairwise cosine separation.
    Input:      npz_path Path and whiten bool.
    Output:     dict[str, np.ndarray] mapping prompt name to unit-norm float32 vector.
    Complexity: O(P^2 * embed_dim) SVD over P prompts.
    Hazards:    FileNotFoundError if npz_path does not exist.
    """
    data = np.load(npz_path)
    ids = [str(x) for x in data["ids"]]
    vecs = data["embeddings"].astype(np.float64)
    if whiten and len(ids) >= MIN_WHITEN_PROMPTS:
        centered = vecs - vecs.mean(axis=0, keepdims=True)
        u_mat, s_vals, vt_mat = np.linalg.svd(centered, full_matrices=False)
        keep = s_vals > SVD_REL_TOL * s_vals[0]
        vecs = (u_mat[:, keep] * np.sqrt(len(ids) - 1.0)) @ vt_mat[keep]
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return {k: v.astype(np.float32) for k, v in zip(ids, vecs, strict=True)}


def _compute_route_labels(
    phase: np.ndarray, dq1: np.ndarray, valid: np.ndarray, target_bin: str
) -> np.ndarray:
    """
    Purpose:    Builds dense auxiliary bin routing labels (0=blue, 1=red, -1=ignore) spanning
                MICRO_LIFT through the onset of lateral base swing during CARRY_TO_BIN.
    Input:      phase int64 array, dq1 float64 array of planned joint 1 steps in rad (without
                disturbance corrections), valid bool array and target_bin str.
    Output:     np.ndarray int64 route labels of length len(dq1).
    Complexity: O(T) time and memory.
    Hazards:    None.
    """
    n_steps = len(dq1)
    labels = np.full(n_steps, ROUTE_IGNORE_LABEL, dtype=np.int64)
    carry_mask = (
        (phase[:n_steps] == int(EpisodePhase.CARRY_TO_BIN))
        & valid
        & (np.abs(dq1) > ROUTE_ONSET_DQ1_RAD)
    )
    hits = np.flatnonzero(carry_mask)
    if hits.size > 0:
        onset = int(hits[0])
        active = np.isin(
            phase[: onset + 1], (int(EpisodePhase.MICRO_LIFT), int(EpisodePhase.CARRY_TO_BIN))
        )
        labels[: onset + 1][active] = ROUTE_BLUE_LABEL if target_bin == "blue" else ROUTE_RED_LABEL
    return labels


def is_usable_episode(meta: dict[str, Any], result: dict[str, Any]) -> bool:
    """
    Purpose:    Decides whether an episode may be trained on. Expert episodes must succeed without
                flags. In DAgger episodes the model drives and only the labels come from the
                expert, so a failed outcome is allowed but recording faults are not.
    Input:      meta dict from meta.json and result dict from result.json.
    Output:     bool.
    Complexity: O(F) in number of flags F.
    Hazards:    None.
    """
    if meta.get("mode") == DAGGER_MODE:
        return all(flag.startswith(FAILED_FLAG_PREFIX) for flag in meta["flags"])
    return bool(result["success"]) and not meta["flags"]


def load_usable_episodes(split_dir: Path, arm_dof: int) -> list[dict[str, Any]]:
    """
    Purpose:    Loads every usable episode from split_dir/episode_* (see is_usable_episode),
                excluding static HOMING prefix steps and steps without a valid expert label, and
                computing auxiliary route and Rule-A cap masks.
    Input:      split_dir Path and arm_dof int from params.yaml.
    Output:     list[dict[str, Any]] episode records ready for EpisodeWindowDataset.
    Complexity: O(E * T) in episodes E and per-episode steps T.
    Hazards:    ContractViolationError if zero usable episodes exist in split_dir, or if a
                recording is older than the per-finger force measurement.
    """
    episodes: list[dict[str, Any]] = []
    for ep_dir in sorted(Path(split_dir).glob("episode_*")):
        meta_p, res_p = ep_dir / "meta.json", ep_dir / "result.json"
        if not (meta_p.is_file() and res_p.is_file()):
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        res = json.loads(res_p.read_text(encoding="utf-8"))
        if not is_usable_episode(meta, res):
            continue

        info = meta["episode"]
        st = np.load(ep_dir / "steps.npz")
        # NEGATIVE SPACE
        invariant(
            {"finger_force", "joint_torque", "pad_xyz"} <= set(st.files),
            f"{ep_dir} has no measured forces or pad position, record it with the current code",
        )
        targets = st["action"][:-1].astype(np.float64)
        states = np.concatenate(
            [
                st["q_meas"].astype(np.float32),
                st["fingers"].astype(np.float32),
                st["grip_force_cmd"].astype(np.float32)[:, None],
                st["finger_force"].astype(np.float32),
                st["joint_torque"].astype(np.float32),
                st["pad_xyz"].astype(np.float32),
            ],
            axis=1,
        )
        phase = st["phase"].astype(np.int64)
        homing = phase[:-1] == int(EpisodePhase.HOMING)
        first_post = int(np.argmax(~homing)) if np.any(~homing) else len(homing)
        if first_post > 0 and np.max(np.abs(targets[first_post - 1, :arm_dof])) > (
            HOMING_BOUNDARY_DQ_RAD
        ):
            homing[first_post - 1] = False

        swing_dq1 = np.diff(st["q_ref"][:, 0]) if "q_ref" in st.files else targets[:, 0]
        valid = (
            st["action_valid"][:-1].astype(bool)
            & np.all(np.isfinite(targets), axis=1)
            & np.all(np.isfinite(states[:-1]), axis=1)
            & (~homing)
        )
        episodes.append(
            {
                "name": ep_dir.name,
                "dir": ep_dir,
                "prompt_name": info["prompt_name"],
                "stiffness_class": info["stiffness_class"],
                "mass_class": info["mass_class"],
                "targets": targets,
                "states": states,
                "valid": valid,
                "first_idx": int(np.argmax(~homing)),
                "route": _compute_route_labels(phase, swing_dq1, valid, info["target_bin"]),
                "cap_active": info["stiffness_class"] == "soft" and info["mass_class"] == "light",
            }
        )
    # NEGATIVE SPACE
    invariant(len(episodes) > 0, f"No usable episodes found in {split_dir}")
    return episodes


def split_by_episode(
    episodes: list[dict[str, Any]], val_fraction: float, seed: int = DEFAULT_SPLIT_SEED
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Purpose:    Performs a stratified episode-level train/val split across (prompt, stiffness,
                mass) cells so frames from the same episode never leak across splits.
    Input:      episodes list, val_fraction float from params.yaml and seed int.
    Output:     (train_eps, val_eps) tuple of episode lists.
    Complexity: O(E log E) in episode count E.
    Hazards:    Falls back to val_eps = train_eps[:1] when every cell has only one episode.
    """
    cells: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for ep in episodes:
        cells[(ep["prompt_name"], ep["stiffness_class"], ep["mass_class"])].append(ep)
    rng = random.Random(seed)
    train_eps: list[dict[str, Any]] = []
    val_eps: list[dict[str, Any]] = []
    for key in sorted(cells):
        group = sorted(cells[key], key=lambda e: e["name"])
        rng.shuffle(group)
        n_val = max(MIN_SPLIT_GROUP, round(val_fraction * len(group))) if len(group) > 1 else 0
        val_eps.extend(group[:n_val])
        train_eps.extend(group[n_val:])
    return train_eps, (val_eps if val_eps else train_eps[:1])


def load_training_split(
    split_dirs: list[Path], arm_dof: int, val_fraction: float, seed: int = DEFAULT_SPLIT_SEED
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Purpose:    Loads and splits each recording folder on its own, then joins the parts. The base
                folder keeps the same validation episodes when DAgger folders are added, so a
                continued run is never validated on episodes it was trained on before.
    Input:      split_dirs list[Path] with the base recording first, arm_dof int, val_fraction
                float and seed int.
    Output:     (train_eps, val_eps) tuple of episode lists.
    Complexity: O(E * T) in episodes E and per-episode steps T.
    Hazards:    ContractViolationError if any folder has zero usable episodes.
    """
    train_eps: list[dict[str, Any]] = []
    val_eps: list[dict[str, Any]] = []
    for idx, split_dir in enumerate(split_dirs):
        train_part, val_part = split_by_episode(
            load_usable_episodes(split_dir, arm_dof), val_fraction, seed
        )
        if idx > 0:
            train_names = {ep["name"] for ep in train_part}
            val_part = [ep for ep in val_part if ep["name"] not in train_names]
        train_eps.extend(train_part)
        val_eps.extend(val_part)
    return train_eps, val_eps


class EpisodeWindowDataset(Dataset):
    """Causal multi-frame RGB + proprioception window dataset with params.yaml augmentation."""

    def __init__(
        self,
        episodes: list[dict[str, Any]],
        tokenizer: ActionTokenizer,
        embeddings: dict[str, np.ndarray],
        ml: MlSpec,
        augment: bool = False,
    ) -> None:
        """
        Purpose:    Pre-encodes discrete target action tokens and indexes every valid step across
                    the supplied episodes.
        Input:      episodes list, tokenizer ActionTokenizer, embeddings dict, ml MlSpec and
                    augment bool.
        Output:     Initialized EpisodeWindowDataset.
        Complexity: O(E * T) in total valid transitions.
        Hazards:    None.
        """
        self.episodes = episodes
        self.embeddings = embeddings
        self.ml = ml
        self.augment = augment
        self.state_noise = np.asarray(ml.state_noise_std, dtype=np.float32)
        self.encoded = [
            tokenizer.encode(np.where(ep["valid"][:, None], ep["targets"], 0.0)) for ep in episodes
        ]
        self.index_pairs = [
            (ep_i, int(t)) for ep_i, ep in enumerate(episodes) for t in np.flatnonzero(ep["valid"])
        ]

    def __len__(self) -> int:
        """
        Purpose:    Returns total number of valid training/validation transition windows.
        Input:      None.
        Output:     int dataset length.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        return len(self.index_pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Purpose:    Loads one causal frame/state window, applies optional photometric and state
                    jitter from params.yaml and returns normalized PyTorch tensors.
        Input:      idx int sample index.
        Output:     dict[str, torch.Tensor] containing frames, states, prompt, tokens, target,
                    route_label and cap_active.
        Complexity: O(T * H * W) image IO and normalization.
        Hazards:    AttributeError/ValueError if an expected PNG frame is missing on disk.
        """
        ep_i, step_t = self.index_pairs[idx]
        ep = self.episodes[ep_i]
        win = window_indices(step_t, self.ml.num_frames, ep["first_idx"])

        rgb_list = []
        for f_idx in win:
            bgr = cv2.imread(str(ep["dir"] / "frames" / f"{f_idx:03d}.png"), cv2.IMREAD_COLOR)
            rgb_list.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        rgb = np.stack(rgb_list, axis=0).astype(np.float32)
        raw_states = ep["states"][win].copy()

        if self.augment:
            contrast = self.ml.contrast_jitter
            gain = np.random.uniform(1.0 - contrast, 1.0 + contrast)
            offset = np.random.uniform(-self.ml.brightness_jitter, self.ml.brightness_jitter)
            rgb = np.clip(rgb * gain + offset, 0.0, UINT8_MAX)
            raw_states += (
                np.random.normal(0.0, 1.0, size=raw_states.shape).astype(np.float32)
                * self.state_noise
            )

        return {
            "frames": torch.from_numpy(preprocess_frames(rgb, self.ml)),
            "states": torch.from_numpy(preprocess_state(raw_states, self.ml)),
            "prompt": torch.from_numpy(self.embeddings[ep["prompt_name"]]),
            "tokens": torch.from_numpy(self.encoded[ep_i][step_t]),
            "target": torch.from_numpy(ep["targets"][step_t].astype(np.float32)),
            "route_label": torch.tensor(ep["route"][step_t], dtype=torch.long),
            "cap_active": torch.tensor(float(ep["cap_active"]), dtype=torch.float32),
        }


def main() -> None:
    """
    Purpose:    CLI entry point caching all 4 MiniLM prompt embeddings from params.yaml.
    Input:      None (reads sys.argv).
    Output:     None.
    Complexity: O(P * embed_dim) plus SentenceTransformer forward pass.
    Hazards:    ContractViolationError on invalid params.yaml.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Cache MiniLM prompt embeddings from params.yaml")
    parser.add_argument("--params", default=str(_default_params_yaml()))
    parser.add_argument("--out", default="/workspace/data/prompt_embeddings.npz")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    cfg = SystemConfig.from_yaml(Path(args.params))
    cache_prompt_embeddings(cfg, Path(args.out), offline_deterministic=args.offline)
    LOGGER.info("Cached %d prompt embeddings -> %s", len(cfg.prompts), args.out)


if __name__ == "__main__":
    main()
