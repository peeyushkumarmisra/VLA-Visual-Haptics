"""
test_ml_pipeline.py
What:  Offline unit tests verifying ActionTokenizer round-trip error and NaN rejection, SVD
       simplex prompt whitening, RT1Lite frame-causal attention invariance, Rule-A gradients and
       loading of expert plus DAgger recordings for continued training.
Core:  TestStep11And12MlPipeline
Shell: Loads repository-root params.yaml on disk.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from vh_vla.core.contracts import ContractViolationError, EpisodePhase, PromptId, SystemConfig
from vh_vla.ml.rt1_lite import RT1Lite, TokenLearner, overgrip_penalty
from vh_vla.ml.tokenizer_and_data import (
    ACTION_NAMES,
    ROUTE_BLUE_LABEL,
    ROUTE_IGNORE_LABEL,
    ActionTokenizer,
    cache_prompt_embeddings,
    load_embeddings,
    load_training_split,
    load_usable_episodes,
    preprocess_frames,
    preprocess_state,
    window_indices,
)
from vh_vla.ml.train import load_initial_run

TEST_JOINT_BOUND_RAD = 0.2
TEST_SAMPLE_A = (0.05, -0.12, 0.0, 0.19)
TEST_SAMPLE_B = (-0.2, 0.2, 0.01, -0.01)
HALF_WIDTH_SCALE = 0.5
ROUND_TRIP_TOL = 1.0e-12
SIMPLEX_ATOL = 1.0e-5
CAUSAL_ATOL = 1.0e-6
TEST_BATCH_SIZE = 2
HALF_FRAME_DIVISOR = 2
FUTURE_PERTURBATION = 10.0
HIGH_FORCE_LOGIT = 15.0
MIN_RULE_A_LOSS = 1.0
GRAD_ZERO_PLACES = 7
BLACK_PIXEL = 0
WHITE_PIXEL = 255
IMAGENET_BLACK = (-2.1179, -2.0357, -1.8044)
IMAGENET_WHITE = (2.2489, 2.4286, 2.6400)
NORM_ATOL = 1.0e-3
TEST_STEPS = 6
TEST_INVALID_STEP = 2
TEST_EPISODES = 10
WIDER_SCALE = 2.0
VAL_FRACTION = 0.2
JAMMED_TORQUE_NM = 1000.0
SMALL_JOINT_ERROR_RAD = 0.03
MIN_VISIBLE_CHANGE = 0.05
BIN_A = 120
BIN_B = 140
TIED_LOGIT = 20.0
CARRY_PLAN_DQ1 = (0.0, 0.0, 0.0, 0.1, 0.1)
CARRY_LABEL_DQ1 = (0.03, -0.02, 0.0, 0.1, 0.1)


def _find_params_yaml() -> Path:
    """
    Purpose:    Locates root params.yaml from the source tree or installed vh_vla share directory.
    Input:      None.
    Output:     Path to params.yaml.
    Complexity: O(d) time, O(1) memory, d = directory depth.
    Hazards:    FileNotFoundError if params.yaml cannot be located.
    """
    for parent in Path(__file__).resolve().parents:
        for candidate in (parent / "params.yaml", parent / "config" / "params.yaml"):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError("params.yaml not found in any parent directory")


class TestStep11And12MlPipeline(unittest.TestCase):
    """Offline CPU tests for Step 11 & Step 12 ML contracts, causality and physics loss."""

    cfg: SystemConfig

    @classmethod
    def setUpClass(cls) -> None:
        """
        Purpose:    Loads validated SystemConfig from root params.yaml once for all ML tests.
        Input:      None.
        Output:     None.
        Complexity: O(n) in params.yaml size.
        Hazards:    FileNotFoundError or ContractViolationError on invalid params.yaml.
        """
        cls.cfg = SystemConfig.from_yaml(_find_params_yaml())

    def _make_test_tokenizer(self) -> ActionTokenizer:
        """
        Purpose:    Builds a symmetric test ActionTokenizer configured from params.yaml MlSpec.
        Input:      None.
        Output:     ActionTokenizer.
        Complexity: O(action_dim) time and memory.
        Hazards:    None.
        """
        ml = self.cfg.ml
        low = [-TEST_JOINT_BOUND_RAD] * self.cfg.arm_dof + [self.cfg.open_force]
        high = [TEST_JOINT_BOUND_RAD] * self.cfg.arm_dof + [self.cfg.max_squeeze_force]
        return ActionTokenizer(low, high, ml.num_bins, ml.action_dim, ml.min_num_bins)

    def _write_episode(
        self, split_dir: Path, ep_id: int, mode: str, success: bool, flags: list[str]
    ) -> None:
        """
        Purpose:    Writes one synthetic recording without frames, as arena_supervisor.py does. The
                    label at TEST_INVALID_STEP is marked invalid.
        Input:      split_dir Path, ep_id int, mode str, success bool and flags list[str].
        Output:     None.
        Complexity: O(TEST_STEPS) time and memory.
        Hazards:    None.
        """
        ep_dir = split_dir / f"episode_{ep_id:05d}"
        ep_dir.mkdir(parents=True)
        info = {
            "prompt_name": PromptId.P_MASS_0.name,
            "stiffness_class": "soft",
            "mass_class": "light",
            "target_bin": "blue",
        }
        (ep_dir / "meta.json").write_text(
            json.dumps({"episode": info, "mode": mode, "flags": flags}), encoding="utf-8"
        )
        (ep_dir / "result.json").write_text(json.dumps({"success": success}), encoding="utf-8")
        valid = np.ones(TEST_STEPS, dtype=bool)
        valid[[TEST_INVALID_STEP, -1]] = False
        np.savez(
            ep_dir / "steps.npz",
            q_meas=np.zeros((TEST_STEPS, self.cfg.arm_dof)),
            fingers=np.zeros((TEST_STEPS, self.cfg.finger_dof)),
            grip_force_cmd=np.zeros(TEST_STEPS),
            finger_force=np.zeros((TEST_STEPS, self.cfg.finger_dof)),
            joint_torque=np.zeros((TEST_STEPS, self.cfg.arm_dof)),
            pad_xyz=np.zeros((TEST_STEPS, self.cfg.spatial_xyz_dim)),
            phase=np.full(TEST_STEPS, int(EpisodePhase.APPROACH), dtype=np.uint8),
            action=np.zeros((TEST_STEPS, self.cfg.ml.action_dim)),
            action_valid=valid,
        )

    def test_failed_dagger_episode_is_used_but_failed_expert_is_not(self) -> None:
        """
        Purpose:    Proves a failed DAgger episode is kept with only its valid labels, while failed
                    expert episodes and DAgger episodes with recording faults are left out.
        Input:      None.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        with tempfile.TemporaryDirectory() as tmp:
            split = Path(tmp)
            self._write_episode(split, 0, "dagger", False, ["failed:POLICY_MAX_STEPS"])
            self._write_episode(split, 1, "expert", False, ["failed:GRIP_LOST"])
            self._write_episode(split, 2, "dagger", False, ["dropped_frames:1"])
            self._write_episode(split, 3, "expert", True, [])
            episodes = load_usable_episodes(split, self.cfg.arm_dof)
        self.assertEqual([ep["name"] for ep in episodes], ["episode_00000", "episode_00003"])
        self.assertEqual(np.flatnonzero(~episodes[0]["valid"]).tolist(), [TEST_INVALID_STEP])

    def test_route_labels_ignore_disturbance_corrections_before_the_swing(self) -> None:
        """
        Purpose:    Proves the swing onset comes from the planned pose q_ref when it is there, so
                    a corrective joint 1 label before the swing does not end the route labels
                    early. Old recordings without q_ref still use the action label.
        Input:      None.
        Output:     None.
        Complexity: O(TEST_STEPS) time and memory.
        Hazards:    None.
        """
        with tempfile.TemporaryDirectory() as tmp:
            split = Path(tmp)
            for ep_id in range(2):
                self._write_episode(split, ep_id, "expert", True, [])
                npz = split / f"episode_{ep_id:05d}" / "steps.npz"
                steps = dict(np.load(npz))
                steps["phase"][:] = int(EpisodePhase.CARRY_TO_BIN)
                steps["action"][:-1, 0] = CARRY_LABEL_DQ1
                if ep_id == 0:
                    steps["q_ref"] = np.zeros((TEST_STEPS, self.cfg.arm_dof))
                    steps["q_ref"][1:, 0] = np.cumsum(CARRY_PLAN_DQ1)
                np.savez(npz, **steps)
            episodes = load_usable_episodes(split, self.cfg.arm_dof)
        blue, ignore = ROUTE_BLUE_LABEL, ROUTE_IGNORE_LABEL
        self.assertEqual(episodes[0]["route"].tolist(), [blue] * 4 + [ignore])
        self.assertEqual(episodes[1]["route"].tolist(), [blue] + [ignore] * 4)

    def test_added_dagger_folder_keeps_the_base_validation_episodes(self) -> None:
        """
        Purpose:    Proves adding a DAgger folder leaves the base train/val split unchanged and no
                    episode appears in both parts, even for a folder with a single episode.
        Input:      None.
        Output:     None.
        Complexity: O(TEST_EPISODES) time and memory.
        Hazards:    None.
        """
        with tempfile.TemporaryDirectory() as tmp:
            base, extra = Path(tmp) / "train", Path(tmp) / "dagger_1"
            for ep_id in range(TEST_EPISODES):
                self._write_episode(base, ep_id, "expert", True, [])
            self._write_episode(extra, 0, "dagger", False, [])
            _, val_base = load_training_split([base], self.cfg.arm_dof, VAL_FRACTION)
            train, val = load_training_split([base, extra], self.cfg.arm_dof, VAL_FRACTION)
        self.assertEqual([ep["dir"] for ep in val], [ep["dir"] for ep in val_base])
        self.assertEqual(len({ep["dir"] for ep in train + val}), TEST_EPISODES + 1)
        self.assertEqual(len(train) + len(val), TEST_EPISODES + 1)

    def test_tokenizer_takes_the_widest_bounds_of_all_folders(self) -> None:
        """
        Purpose:    Proves one tokenizer built from two action_limits.json files covers both, and
                    that covers() rejects the narrower one.
        Input:      None.
        Output:     None.
        Complexity: O(action_dim) time and memory.
        Hazards:    None.
        """
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / "a.json", Path(tmp) / "b.json"]
            for path, wide_name in zip(paths, ACTION_NAMES, strict=False):
                limits = {
                    name: {
                        "min": -TEST_JOINT_BOUND_RAD * (WIDER_SCALE if name == wide_name else 1.0),
                        "max": TEST_JOINT_BOUND_RAD,
                    }
                    for name in ACTION_NAMES
                }
                path.write_text(json.dumps(limits), encoding="utf-8")
            both = ActionTokenizer.from_limits_files(paths, self.cfg.ml)
            first = ActionTokenizer.from_limits_files(paths[:1], self.cfg.ml)
        wide = -TEST_JOINT_BOUND_RAD * WIDER_SCALE
        self.assertEqual(both.low.tolist()[:2], [wide, wide])
        self.assertTrue(both.covers(first))
        self.assertFalse(first.covers(both))

    def test_continued_run_keeps_its_tokenizer_and_rejects_wider_actions(self) -> None:
        """
        Purpose:    Proves load_initial_run restores the weights with the checkpoint's own bins and
                    stops when the new data needs wider bounds.
        Input:      None.
        Output:     None.
        Complexity: O(model parameters).
        Hazards:    None.
        """
        tok = self._make_test_tokenizer()
        model = RT1Lite.from_ml_spec(self.cfg.ml, pretrained=False)
        narrow = ActionTokenizer.from_dict({**tok.to_dict(), "low": (tok.low / WIDER_SCALE)})
        wide = ActionTokenizer.from_dict({**tok.to_dict(), "low": (tok.low * WIDER_SCALE)})
        with tempfile.TemporaryDirectory() as tmp:
            payload = {
                "model": model.state_dict(),
                "model_config": model.model_config(),
                "tokenizer": tok.to_dict(),
            }
            torch.save(payload, Path(tmp) / "best.pt")
            loaded, kept = load_initial_run(Path(tmp), narrow, self.cfg.ml)
            with self.assertRaises(ContractViolationError):
                load_initial_run(Path(tmp), wide, self.cfg.ml)
        self.assertEqual(kept.to_dict(), tok.to_dict())
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, loaded.state_dict()[name]), name)

    def test_preprocess_frames_spans_the_standard_imagenet_range(self) -> None:
        """
        Purpose:    Proves black and white pixels map to the standard ImageNet limits, so the image
                    scale is applied exactly once.
        Input:      None.
        Output:     None.
        Complexity: O(H * W) time and memory.
        Hazards:    None.
        """
        ml = self.cfg.ml
        shape = (1, ml.image_size, ml.image_size, ml.image_channels)
        for pixel, expected in ((BLACK_PIXEL, IMAGENET_BLACK), (WHITE_PIXEL, IMAGENET_WHITE)):
            out = preprocess_frames(np.full(shape, pixel, dtype=np.uint8), ml)
            for channel, value in enumerate(expected):
                np.testing.assert_allclose(out[0, channel], value, atol=NORM_ATOL)

    def test_action_tokenizer_round_trip_and_nan_rejection(self) -> None:
        """
        Purpose:    Proves ActionTokenizer round-trip error stays within width / 2 and NaN fails.
        Input:      None.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        tok = self._make_test_tokenizer()
        sample = np.array(
            [[*TEST_SAMPLE_A, self.cfg.probe_force], [*TEST_SAMPLE_B, self.cfg.soft_carry_force]]
        )
        decoded = tok.decode(tok.encode(sample))
        self.assertTrue(
            np.all(np.abs(decoded - sample) <= HALF_WIDTH_SCALE * tok.width + ROUND_TRIP_TOL)
        )

        bad_action = np.zeros(self.cfg.ml.action_dim, dtype=np.float64)
        bad_action[0] = np.nan
        with self.assertRaises(ContractViolationError):
            tok.encode(bad_action)

    def test_joint_deltas_use_the_mean_and_force_the_most_likely_bin(self) -> None:
        """
        Purpose:    Proves two equally likely bins give the joint value between them, while the
                    grip force takes one of the two and never a level in between.
        Input:      None.
        Output:     None.
        Complexity: O(action_dim * num_bins).
        Hazards:    None.
        """
        tok = self._make_test_tokenizer()
        dof = self.cfg.arm_dof
        logits = np.zeros((self.cfg.ml.action_dim, self.cfg.ml.num_bins), dtype=np.float32)
        logits[:, [BIN_A, BIN_B]] = TIED_LOGIT
        action = tok.decode_logits(logits, dof)
        for joint in range(dof):
            centers = tok.bin_centers(joint)
            middle = HALF_WIDTH_SCALE * (centers[BIN_A] + centers[BIN_B])
            self.assertAlmostEqual(action[joint], middle, delta=tok.width[joint])
        self.assertAlmostEqual(action[dof], tok.bin_centers(dof)[BIN_A])

    def test_state_scaling_keeps_small_joint_errors_visible_and_clips_jams(self) -> None:
        """
        Purpose:    Proves a 30 mrad change of joint 1 stays visible and a jammed joint is clipped.
        Input:      None.
        Output:     None.
        Complexity: O(state_dim).
        Hazards:    None.
        """
        ml = self.cfg.ml
        rest = np.array([ml.state_center], dtype=np.float32)
        moved = rest.copy()
        moved[0, 0] += SMALL_JOINT_ERROR_RAD
        change = preprocess_state(moved, ml) - preprocess_state(rest, ml)
        self.assertGreater(change[0, 0], MIN_VISIBLE_CHANGE)
        jammed = np.full_like(rest, JAMMED_TORQUE_NM)
        self.assertLessEqual(float(preprocess_state(jammed, ml).max()), ml.state_clip)

    def test_window_repeats_the_first_step_the_policy_would_see(self) -> None:
        """
        Purpose:    Proves training windows never reach back into homing, as in the policy client.
        Input:      None.
        Output:     None.
        Complexity: O(T).
        Hazards:    None.
        """
        win = window_indices(TEST_STEPS + 1, TEST_STEPS, TEST_STEPS)
        self.assertEqual(win, [TEST_STEPS] * (TEST_STEPS - 1) + [TEST_STEPS + 1])

    def test_every_group_of_readings_reaches_the_action(self) -> None:
        """
        Purpose:    Proves joints, grip, torques and position have a token each, and that a change
                    in any one of them changes the action scores.
        Input:      None.
        Output:     None.
        Complexity: O(groups * forward).
        Hazards:    None.
        """
        torch.manual_seed(0)
        ml = self.cfg.ml
        model = RT1Lite.from_ml_spec(ml, pretrained=False).eval()
        self.assertEqual(model.total_tokens_per_frame, ml.tokens_per_frame + len(ml.state_groups))
        frames = torch.zeros(1, ml.num_frames, ml.image_channels, ml.image_size, ml.image_size)
        prompt = torch.zeros(1, ml.embed_dim)
        states = torch.zeros(1, ml.num_frames, ml.state_dim)
        with torch.no_grad():
            base = model(frames, states, prompt)
            for first in np.cumsum((0, *ml.state_groups[:-1])):
                changed = states.clone()
                changed[..., first] = 1.0
                self.assertFalse(torch.allclose(model(frames, changed, prompt), base))

    def test_tokens_tell_where_in_the_picture_a_feature_is(self) -> None:
        """
        Purpose:    Proves the same feature gives a different token after moving in the picture.
        Input:      None.
        Output:     None.
        Complexity: O(rows * cols * channels).
        Hazards:    None.
        """
        torch.manual_seed(0)
        ml = self.cfg.ml
        pool = TokenLearner(
            ml.backbone_channels, ml.tokens_per_frame, ml.token_dim, ml.token_learner_hidden
        )
        left = torch.zeros(1, ml.backbone_channels, TEST_STEPS, TEST_STEPS)
        left[0, :, 0, 0] = torch.randn(ml.backbone_channels)
        right = left.flip(-1)
        self.assertFalse(torch.allclose(pool(left), pool(right), atol=CAUSAL_ATOL))

    def test_svd_whitened_prompt_embeddings_form_regular_simplex(self) -> None:
        """
        Purpose:    Proves SVD whitening produces unit-norm vectors with -1/(P-1) cosine spacing.
        Input:      None.
        Output:     None.
        Complexity: O(P^2 * embed_dim).
        Hazards:    None.
        """
        num_prompts = len(PromptId)
        expected_off_diag = -1.0 / float(num_prompts - 1)
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "prompts.npz"
            cache_prompt_embeddings(self.cfg, npz_path, offline_deterministic=True)
            emb = load_embeddings(npz_path, whiten=True)
            self.assertEqual(len(emb), num_prompts)
            mat = np.stack([emb[k] for k in sorted(emb)], axis=0)
            gram = mat @ mat.T
            off_diag = gram[~np.eye(num_prompts, dtype=bool)]
            self.assertTrue(np.allclose(np.diag(gram), 1.0, atol=SIMPLEX_ATOL))
            self.assertTrue(np.allclose(off_diag, expected_off_diag, atol=SIMPLEX_ATOL))

    def test_rt1_lite_forward_causality_and_rule_a_overgrip_gradient(self) -> None:
        """
        Purpose:    Proves RT1Lite output shapes, strict frame-causal attention masking and
                    masked positive gradients from Rule-A overgrip_penalty.
        Input:      None.
        Output:     None.
        Complexity: O(forward_backward) on synthetic batch.
        Hazards:    None.
        """
        ml = self.cfg.ml
        model = RT1Lite.from_ml_spec(ml, pretrained=False).eval()
        frames = torch.randn(
            TEST_BATCH_SIZE, ml.num_frames, ml.image_channels, ml.image_size, ml.image_size
        )
        states = torch.randn(TEST_BATCH_SIZE, ml.num_frames, ml.state_dim)
        prompts = torch.randn(TEST_BATCH_SIZE, ml.embed_dim)

        seq_len = ml.num_frames * model.total_tokens_per_frame
        half_seq = (ml.num_frames // HALF_FRAME_DIVISOR) * model.total_tokens_per_frame
        with torch.no_grad():
            act_logits, route_logits = model.forward_with_route(frames, states, prompts)
            seq_a = torch.randn(1, seq_len, ml.token_dim)
            seq_b = seq_a.clone()
            seq_b[:, half_seq:, :] += FUTURE_PERTURBATION
            out_a = model.blocks[0](seq_a, model.blocked_mask)
            out_b = model.blocks[0](seq_b, model.blocked_mask)

        self.assertEqual(tuple(act_logits.shape), (TEST_BATCH_SIZE, ml.action_dim, ml.num_bins))
        self.assertEqual(tuple(route_logits.shape), (TEST_BATCH_SIZE, ml.route_classes))
        self.assertTrue(
            torch.allclose(out_a[:, :half_seq, :], out_b[:, :half_seq, :], atol=CAUSAL_ATOL)
        )

        tok = self._make_test_tokenizer()
        grip_idx = self.cfg.arm_dof
        centers = torch.tensor(tok.bin_centers(grip_idx), dtype=torch.float32)
        probe_action = np.zeros(ml.action_dim, dtype=np.float64)
        probe_action[grip_idx] = self.cfg.heavy_carry_force
        high_force_bin = int(tok.encode(probe_action)[grip_idx])

        seeded = torch.zeros(TEST_BATCH_SIZE, ml.num_bins)
        seeded[:, high_force_bin] = HIGH_FORCE_LOGIT
        seeded.requires_grad_(True)

        loss_on = overgrip_penalty(
            seeded, centers, torch.tensor([1.0, 0.0]), self.cfg.soft_carry_force
        )
        self.assertGreater(float(loss_on.item()), MIN_RULE_A_LOSS)
        loss_on.backward()
        self.assertIsNotNone(seeded.grad)
        if seeded.grad is not None:
            self.assertGreater(float(seeded.grad[0, high_force_bin].item()), 0.0)
            self.assertAlmostEqual(
                float(seeded.grad[1].abs().max().item()), 0.0, places=GRAD_ZERO_PLACES
            )


if __name__ == "__main__":
    unittest.main()
