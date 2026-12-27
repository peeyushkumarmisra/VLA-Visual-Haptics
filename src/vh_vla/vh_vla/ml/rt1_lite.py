"""
rt1_lite.py
What:  Compact 4 GB-VRAM physics-informed Vision-Language-Action Transformer (RT1Lite) using
       FiLM-conditioned MobileNetV3-Small, TokenLearner, ONNX-safe causal attention and Rule-A
       differentiable soft-block overgrip regularization.
Core:  frame_causal_mask, FilmBackbone, TokenLearner, CausalSelfAttention,
       PreNormTransformerBlock, RT1Lite, expected_grip_force, overgrip_penalty
Shell: None (pure PyTorch modules and differentiable loss functions).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from vh_vla.core.contracts import MlSpec

FILM_CHUNK_COUNT = 2
QKV_CHUNK_COUNT = 3
QKV_PERMUTE_AXES = (2, 0, 3, 1, 4)
ATTN_INV_SQRT_EXP = -0.5
POS_EMBED_INIT_STD = 0.02
SPATIAL_FLATTEN_DIM = 2
IMAGE_AXES = 2
GRID_EDGE = 1.0
LAST_DIM = -1
SECOND_LAST_DIM = -2


def frame_causal_mask(num_frames: int, tokens_per_frame: int) -> torch.Tensor:
    """
    Purpose:    Builds a boolean (T*S, T*S) causal mask where True blocks attending to future
                frames while allowing full intra-frame attention across tokens of the same frame.
    Input:      num_frames int T and tokens_per_frame int S.
    Output:     torch.Tensor boolean mask of shape (T*S, T*S).
    Complexity: O((T*S)^2) time and memory.
    Hazards:    None.
    """
    frame_idx = torch.arange(num_frames).repeat_interleave(tokens_per_frame)
    return frame_idx[None, :] > frame_idx[:, None]


class FilmBackbone(nn.Module):
    """Language-conditioned MobileNetV3-Small visual encoder with identity-initialized FiLM."""

    def __init__(self, embed_dim: int, out_channels: int, pretrained: bool = True) -> None:
        """
        Purpose:    Initializes MobileNetV3-Small features and zero-initialized FiLM linear layer.
        Input:      embed_dim int prompt vector size, out_channels int backbone channels,
                    pretrained bool.
        Output:     Initialized FilmBackbone.
        Complexity: O(backbone parameters) startup memory.
        Hazards:    Downloads ImageNet weights on first run if pretrained is True and uncached.
        """
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = mobilenet_v3_small(weights=weights).features
        self.out_channels = out_channels
        self.film = nn.Linear(embed_dim, FILM_CHUNK_COUNT * self.out_channels)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, images: torch.Tensor, prompt_embed: torch.Tensor) -> torch.Tensor:
        """
        Purpose:    Extracts spatial visual features and applies FiLM (1 + gamma) * x + beta.
        Input:      images (N, C, H, W) and prompt_embed (N, embed_dim).
        Output:     torch.Tensor modulated spatial feature map (N, out_channels, h, w).
        Complexity: O(N * H * W) MobileNetV3 forward pass.
        Hazards:    None.
        """
        feat = self.features(images)
        gamma, beta = self.film(prompt_embed).chunk(FILM_CHUNK_COUNT, dim=1)
        return (1.0 + gamma[..., None, None]) * feat + beta[..., None, None]


def cell_grid(rows: int, cols: int) -> torch.Tensor:
    """
    Purpose:    Lists the (x, y) centre of every feature-map cell in [-1, 1], row by row.
    Input:      rows int and cols int of the feature map.
    Output:     torch.Tensor of shape (rows * cols, 2).
    Complexity: O(rows * cols) time and memory.
    Hazards:    None.
    """
    y, x = torch.meshgrid(
        torch.linspace(-GRID_EDGE, GRID_EDGE, rows),
        torch.linspace(-GRID_EDGE, GRID_EDGE, cols),
        indexing="ij",
    )
    return torch.stack([x.flatten(), y.flatten()], dim=LAST_DIM)


class TokenLearner(nn.Module):
    """
    Spatial softmax attention pooling compressing (N, C, h, w) feature maps into (N, S, D). Every
    token also carries the picture position it was pooled from, so the model can tell how far the
    gripper is from the block.
    """

    def __init__(self, in_channels: int, num_tokens: int, token_dim: int, hidden_dim: int) -> None:
        """
        Purpose:    Builds LayerNorm, spatial attention MLP and token projection layers.
        Input:      in_channels, num_tokens, token_dim and hidden_dim ints from params.yaml.
        Output:     Initialized TokenLearner.
        Complexity: O(in_channels * token_dim) parameters.
        Hazards:    None.
        """
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.attn = nn.Sequential(
            nn.Linear(in_channels, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, num_tokens)
        )
        self.proj = nn.Linear(in_channels, token_dim)
        self.position_proj = nn.Linear(IMAGE_AXES, token_dim)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        """
        Purpose:    Pools spatial cells into num_tokens semantic visual tokens per frame.
        Input:      feature_map (N, C, h, w).
        Output:     torch.Tensor of shape (N, num_tokens, token_dim).
        Complexity: O(N * h * w * C) time.
        Hazards:    None.
        """
        cells = self.norm(
            feature_map.flatten(SPATIAL_FLATTEN_DIM).transpose(1, SPATIAL_FLATTEN_DIM)
        )
        weights = self.attn(cells).softmax(dim=1).transpose(1, SPATIAL_FLATTEN_DIM)
        grid = cell_grid(*feature_map.shape[-IMAGE_AXES:]).to(cells)
        return self.proj(weights @ cells) + self.position_proj(weights @ grid)


class CausalSelfAttention(nn.Module):
    """Explicit multi-head self-attention compatible with FP16 and ONNX opset 17 export."""

    def __init__(self, dim: int, heads: int, mask_fill: float) -> None:
        """
        Purpose:    Initializes fused QKV and output projections plus finite FP16-safe mask fill.
        Input:      dim int model width, heads int head count, mask_fill float (e.g. -1e4).
        Output:     Initialized CausalSelfAttention.
        Complexity: O(dim^2) parameters.
        Hazards:    None.
        """
        super().__init__()
        self.heads = heads
        self.mask_fill = mask_fill
        self.scale = (dim // heads) ** ATTN_INV_SQRT_EXP
        self.qkv = nn.Linear(dim, QKV_CHUNK_COUNT * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, blocked_mask: torch.Tensor) -> torch.Tensor:
        """
        Purpose:    Computes multi-head attention with explicit causal frame masking.
        Input:      x (B, seq, dim) and boolean blocked_mask (seq, seq).
        Output:     torch.Tensor of shape (B, seq, dim).
        Complexity: O(B * seq^2 * dim) time.
        Hazards:    None.
        """
        bsz, seq, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq, QKV_CHUNK_COUNT, self.heads, dim // self.heads)
        q, k, v = qkv.permute(*QKV_PERMUTE_AXES).unbind(0)
        scores = (q @ k.transpose(SECOND_LAST_DIM, LAST_DIM)) * self.scale
        scores = scores.masked_fill(blocked_mask, self.mask_fill)
        ctx = scores.softmax(dim=LAST_DIM) @ v
        return self.proj(ctx.transpose(1, SPATIAL_FLATTEN_DIM).reshape(bsz, seq, dim))


class PreNormTransformerBlock(nn.Module):
    """Pre-LayerNorm causal Transformer block with GELU feed-forward network."""

    def __init__(
        self, dim: int, heads: int, dropout: float, mlp_ratio: int, mask_fill: float
    ) -> None:
        """
        Purpose:    Builds attention and MLP sublayers with pre-norm residual connections.
        Input:      dim, heads, dropout, mlp_ratio and mask_fill from params.yaml.
        Output:     Initialized PreNormTransformerBlock.
        Complexity: O(mlp_ratio * dim^2) parameters.
        Hazards:    None.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, heads, mask_fill)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, blocked_mask: torch.Tensor) -> torch.Tensor:
        """
        Purpose:    Applies pre-norm causal self-attention and pre-norm MLP residual updates.
        Input:      x (B, seq, dim) and blocked_mask (seq, seq).
        Output:     torch.Tensor of shape (B, seq, dim).
        Complexity: O(B * seq^2 * dim + B * seq * mlp_ratio * dim^2).
        Hazards:    None.
        """
        x = x + self.drop(self.attn(self.norm1(x), blocked_mask))
        return x + self.drop(self.mlp(self.norm2(x)))


class RT1Lite(nn.Module):
    """Compact multi-frame FiLM + TokenLearner + Proprioception causal VLA Transformer."""

    def __init__(
        self,
        num_frames: int,
        tokens_per_frame: int,
        dim: int,
        token_learner_hidden: int,
        depth: int,
        heads: int,
        num_bins: int,
        action_dim: int,
        embed_dim: int,
        state_groups: tuple[int, ...],
        dropout: float,
        backbone_channels: int,
        mlp_ratio: int,
        route_classes: int,
        causal_mask_fill: float,
        pretrained: bool = True,
    ) -> None:
        """
        Purpose:    Constructs RT1Lite with all architectural dimensions supplied explicitly from
                    params.yaml (or saved checkpoint model_config).
        Input:      All architectural dimensions and regularization settings from MlSpec.
        Output:     Initialized RT1Lite nn.Module.
        Complexity: O(depth * mlp_ratio * dim^2 + backbone parameters).
        Hazards:    None.
        """
        super().__init__()
        self.num_frames = num_frames
        self.tokens_per_frame = tokens_per_frame
        self.total_tokens_per_frame = tokens_per_frame + len(state_groups)
        self.dim = dim
        self.token_learner_hidden = token_learner_hidden
        self.depth = depth
        self.heads = heads
        self.num_bins = num_bins
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.state_groups = tuple(state_groups)
        self.dropout = dropout
        self.backbone_channels = backbone_channels
        self.mlp_ratio = mlp_ratio
        self.route_classes = route_classes
        self.causal_mask_fill = causal_mask_fill

        self.backbone = FilmBackbone(
            embed_dim=embed_dim, out_channels=backbone_channels, pretrained=pretrained
        )
        self.token_learner = TokenLearner(
            backbone_channels, tokens_per_frame, dim, token_learner_hidden
        )
        self.state_encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(size, dim), nn.GELU(), nn.Linear(dim, dim))
            for size in self.state_groups
        )
        self.frame_pos = nn.Parameter(torch.zeros(1, num_frames, 1, dim))
        self.token_pos = nn.Parameter(torch.zeros(1, 1, self.total_tokens_per_frame, dim))
        nn.init.trunc_normal_(self.frame_pos, std=POS_EMBED_INIT_STD)
        nn.init.trunc_normal_(self.token_pos, std=POS_EMBED_INIT_STD)

        self.blocks = nn.ModuleList(
            PreNormTransformerBlock(dim, heads, dropout, mlp_ratio, causal_mask_fill)
            for _ in range(depth)
        )
        self.final_norm = nn.LayerNorm(dim)
        self.action_head = nn.Linear(dim, action_dim * num_bins)
        self.route_head = nn.Linear(dim, route_classes)
        self.register_buffer(
            "blocked_mask",
            frame_causal_mask(num_frames, self.total_tokens_per_frame),
            persistent=False,
        )

    @classmethod
    def from_ml_spec(cls, ml: MlSpec, pretrained: bool = True) -> RT1Lite:
        """
        Purpose:    Factory constructing RT1Lite directly from SystemConfig.ml (params.yaml).
        Input:      ml MlSpec and pretrained bool.
        Output:     RT1Lite instance.
        Complexity: O(model parameters).
        Hazards:    None.
        """
        return cls(
            num_frames=ml.num_frames,
            tokens_per_frame=ml.tokens_per_frame,
            dim=ml.token_dim,
            token_learner_hidden=ml.token_learner_hidden,
            depth=ml.transformer_depth,
            heads=ml.transformer_heads,
            num_bins=ml.num_bins,
            action_dim=ml.action_dim,
            embed_dim=ml.embed_dim,
            state_groups=ml.state_groups,
            dropout=ml.dropout,
            backbone_channels=ml.backbone_channels,
            mlp_ratio=ml.mlp_ratio,
            route_classes=ml.route_classes,
            causal_mask_fill=ml.causal_mask_fill,
            pretrained=pretrained,
        )

    def model_config(self) -> dict[str, Any]:
        """
        Purpose:    Returns the exact constructor kwargs dictionary for checkpoint persistence.
        Input:      None.
        Output:     dict[str, Any] accepted by RT1Lite(**cfg, pretrained=False).
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        return {
            "num_frames": self.num_frames,
            "tokens_per_frame": self.tokens_per_frame,
            "dim": self.dim,
            "token_learner_hidden": self.token_learner_hidden,
            "depth": self.depth,
            "heads": self.heads,
            "num_bins": self.num_bins,
            "action_dim": self.action_dim,
            "embed_dim": self.embed_dim,
            "state_groups": self.state_groups,
            "dropout": self.dropout,
            "backbone_channels": self.backbone_channels,
            "mlp_ratio": self.mlp_ratio,
            "route_classes": self.route_classes,
            "causal_mask_fill": self.causal_mask_fill,
        }

    def _pooled_last_frame(
        self, frames: torch.Tensor, states: torch.Tensor, prompt_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Purpose:    Encodes the picture tokens and one token per group of readings across the
                    causal window, runs all Transformer blocks and mean-pools the final frame's
                    output tokens. The latest readings also reach the heads directly.
        Input:      frames (B, T, C, H, W), states (B, T, state_dim), prompt_embedding (B, E).
        Output:     torch.Tensor pooled representation of shape (B, dim).
        Complexity: O(B * T * backbone + B * (T*S)^2 * dim).
        Hazards:    None.
        """
        bsz, t_len = frames.shape[:SPATIAL_FLATTEN_DIM]
        flat_imgs = frames.reshape(bsz * t_len, *frames.shape[SPATIAL_FLATTEN_DIM:])
        flat_prompts = (
            prompt_embedding[:, None, :]
            .expand(bsz, t_len, LAST_DIM)
            .reshape(bsz * t_len, LAST_DIM)
        )
        vis_tok = self.token_learner(self.backbone(flat_imgs, flat_prompts)).reshape(
            bsz, t_len, self.tokens_per_frame, LAST_DIM
        )
        groups = states.split(self.state_groups, dim=LAST_DIM)
        prop_tok = torch.stack(
            [encode(group) for encode, group in zip(self.state_encoders, groups, strict=True)],
            dim=SPATIAL_FLATTEN_DIM,
        )
        seq = (
            torch.cat([vis_tok, prop_tok], dim=SPATIAL_FLATTEN_DIM)
            + self.frame_pos
            + self.token_pos
        )
        x = seq.reshape(bsz, t_len * self.total_tokens_per_frame, LAST_DIM)
        for blk in self.blocks:
            x = blk(x, self.blocked_mask)
        pooled = self.final_norm(x[:, -self.total_tokens_per_frame :]).mean(dim=1)
        return pooled + prop_tok[:, -1].sum(dim=1)

    def forward(
        self, frames: torch.Tensor, states: torch.Tensor, prompt_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Purpose:    ONNX-exported forward path returning (B, action_dim, num_bins) action logits.
        Input:      frames, states and prompt_embedding tensors.
        Output:     torch.Tensor action logits of shape (B, action_dim, num_bins).
        Complexity: O(_pooled_last_frame).
        Hazards:    None.
        """
        pooled = self._pooled_last_frame(frames, states, prompt_embedding)
        return self.action_head(pooled).reshape(LAST_DIM, self.action_dim, self.num_bins)

    def forward_with_route(
        self, frames: torch.Tensor, states: torch.Tensor, prompt_embedding: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Purpose:    Training forward path returning both action logits and auxiliary route logits.
        Input:      frames, states and prompt_embedding tensors.
        Output:     ((B, action_dim, num_bins) action_logits, (B, route_classes) route_logits).
        Complexity: O(_pooled_last_frame).
        Hazards:    None.
        """
        pooled = self._pooled_last_frame(frames, states, prompt_embedding)
        act = self.action_head(pooled).reshape(LAST_DIM, self.action_dim, self.num_bins)
        return act, self.route_head(pooled)

    def parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """
        Purpose:    Splits model weights into pretrained MobileNetV3 backbone and new head params
                    for two-tier AdamW learning rates.
        Input:      None.
        Output:     (backbone_params, head_params) tuple of parameter lists.
        Complexity: O(P) in number of parameter tensors P.
        Hazards:    None.
        """
        backbone_params = list(self.backbone.features.parameters())
        bb_ids = {id(p) for p in backbone_params}
        head_params = [p for p in self.parameters() if id(p) not in bb_ids]
        return backbone_params, head_params


def expected_grip_force(grip_logits: torch.Tensor, grip_bin_centers: torch.Tensor) -> torch.Tensor:
    """
    Purpose:    Computes differentiable FP32 expected squeeze force E[F] = sum_k softmax(z_k)*c_k.
    Input:      grip_logits (B, num_bins) and grip_bin_centers (num_bins,).
    Output:     torch.Tensor expected squeeze force in N of shape (B,).
    Complexity: O(B * num_bins) time.
    Hazards:    None.
    """
    return grip_logits.float().softmax(dim=LAST_DIM) @ grip_bin_centers.float()


def overgrip_penalty(
    grip_logits: torch.Tensor,
    grip_bin_centers: torch.Tensor,
    cap_active: torch.Tensor,
    soft_carry_force_n: float,
) -> torch.Tensor:
    """
    Purpose:    Rule-A physics regularizer penalizing E[F] > soft_carry_force_n on soft+light
                episodes while leaving heavy or stiff episodes unpenalized.
    Input:      grip_logits (B, num_bins), grip_bin_centers (num_bins,), cap_active (B,) mask and
                soft_carry_force_n float ceiling from params.yaml.
    Output:     Scalar torch.Tensor mean excess squeeze force penalty in N.
    Complexity: O(B * num_bins) time.
    Hazards:    None.
    """
    excess_n = torch.relu(expected_grip_force(grip_logits, grip_bin_centers) - soft_carry_force_n)
    return (cap_active.float() * excess_n).mean()
