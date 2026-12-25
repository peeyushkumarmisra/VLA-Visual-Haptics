"""
test_ml_pipeline.py
What:  Offline unit tests verifying ActionTokenizer round-trip error and NaN rejection, SVD
       simplex prompt whitening, RT1Lite frame-causal attention invariance and Rule-A gradients.
Core:  TestStep11And12MlPipeline
Shell: Loads repository-root params.yaml on disk.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from vh_vla.core.contracts import ContractViolationError, PromptId, SystemConfig
from vh_vla.ml.rt1_lite import RT1Lite, overgrip_penalty
from vh_vla.ml.tokenizer_and_data import (
    ActionTokenizer,
    cache_prompt_embeddings,
    load_embeddings,
    preprocess_frames,
)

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
