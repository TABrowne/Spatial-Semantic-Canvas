# sr/ssc_compiler.py — Dynamic Spatial Semantic Canvas compiler.
# Compiles an arbitrary set of active conditions (LR, DINO, depth, masks, ...)
# plus optional text context into a shared spatial canvas used by the renderer.

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


def _attention_head_count(channels: int) -> int:
    for heads in (8, 4, 2, 1):
        if channels % heads == 0:
            return heads
    return 1


class ResidualConvBlock(nn.Module):
    """Small residual conv block used inside the SSC encoder/fuser."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.act(x + residual)


class SpatialConditionProjector(nn.Module):
    """Project one modality into a shared multi-scale hidden feature pyramid."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        n_scales: int = 3,
    ) -> None:
        super().__init__()
        groups = _group_count(hidden_channels)
        self.n_scales = max(1, n_scales)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            ResidualConvBlock(hidden_channels) for _ in range(self.n_scales)
        ])
        self.downsamples = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_channels, hidden_channels, 3, stride=2, padding=1),
                nn.GroupNorm(groups, hidden_channels),
                nn.SiLU(),
            )
            for _ in range(self.n_scales - 1)
        ])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats: List[torch.Tensor] = []
        x = self.stem(x)
        for idx, block in enumerate(self.blocks):
            x = block(x)
            feats.append(x)
            if idx < len(self.downsamples):
                x = self.downsamples[idx](x)
        return feats


class SSCCompiler(nn.Module):
    """Compile dynamic multimodal conditions into a Spatial Semantic Canvas.

    This version is multi-scale and attention-based:
      - each condition is encoded into a small feature pyramid,
      - each scale uses both spatial routing and token attention over modalities,
      - coarse-to-fine merging builds the final shared canvas features,
      - an LR-anchored residual canvas path preserves useful signal from the start.
    """

    def __init__(
        self,
        condition_channels: Dict[str, int],
        canvas_channels: int = 64,
        hidden_channels: int = 128,
        text_embed_dim: int = 768,
        use_text: bool = True,
        n_scales: int = 3,
    ) -> None:
        super().__init__()
        if not condition_channels:
            raise ValueError("SSCCompiler requires at least one input condition.")

        self.condition_names = list(condition_channels.keys())
        self.hidden_channels = hidden_channels
        self.canvas_channels = canvas_channels
        self.use_text = use_text
        self.num_scales = max(1, n_scales)

        self.projectors = nn.ModuleDict({
            name: SpatialConditionProjector(
                in_ch,
                hidden_channels,
                n_scales=self.num_scales,
            )
            for name, in_ch in condition_channels.items()
        })

        if use_text:
            self.text_proj = nn.Sequential(
                nn.Linear(text_embed_dim, hidden_channels),
                nn.SiLU(),
                nn.Linear(hidden_channels, hidden_channels),
            )
            gate_in_channels = hidden_channels * 2
        else:
            self.text_proj = None
            gate_in_channels = hidden_channels

        self.routers = nn.ModuleList([
            nn.ModuleDict({
                name: nn.Sequential(
                    nn.Conv2d(gate_in_channels, hidden_channels, 1),
                    nn.SiLU(),
                    nn.Conv2d(hidden_channels, 1, 1),
                )
                for name in condition_channels
            })
            for _ in range(self.num_scales)
        ])

        attn_heads = _attention_head_count(hidden_channels)
        self.scale_attentions = nn.ModuleList([
            nn.MultiheadAttention(hidden_channels, attn_heads, batch_first=True)
            for _ in range(self.num_scales)
        ])
        self.token_gates = nn.ModuleList([
            nn.Linear(hidden_channels, 1) for _ in range(self.num_scales)
        ])

        groups = _group_count(hidden_channels)
        self.scale_refiners = nn.ModuleList([
            nn.Sequential(
                ResidualConvBlock(hidden_channels),
                ResidualConvBlock(hidden_channels),
            )
            for _ in range(self.num_scales)
        ])
        self.scale_mergers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_channels * 2, hidden_channels, 3, padding=1),
                nn.GroupNorm(groups, hidden_channels),
                nn.SiLU(),
                ResidualConvBlock(hidden_channels),
            )
            for _ in range(self.num_scales - 1)
        ])

        self.fuse = nn.Sequential(
            ResidualConvBlock(hidden_channels),
            ResidualConvBlock(hidden_channels),
        )
        self.base_canvas_heads = nn.ModuleDict({
            name: nn.Conv2d(hidden_channels, canvas_channels, 1)
            for name in condition_channels
        })
        self.canvas_head = nn.Conv2d(hidden_channels, canvas_channels, 1)
        self.aux_rgb_head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels // 2, 3, 1),
            nn.Tanh(),
        )
        self.confidence_head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels // 2, 1, 1),
            nn.Sigmoid(),
        )
        self.anchor_head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels // 2, 1, 1),
            nn.Sigmoid(),
        )

    def _resolve_target_size(
        self,
        condition_images: Dict[str, torch.Tensor],
        target_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[int, int]:
        if target_size is not None:
            return target_size
        largest = max(condition_images.values(), key=lambda x: x.shape[-2] * x.shape[-1])
        return tuple(largest.shape[-2:])

    def _scale_sizes(self, target_hw: Tuple[int, int]) -> List[Tuple[int, int]]:
        h, w = target_hw
        return [
            (max(1, h // (2 ** idx)), max(1, w // (2 ** idx)))
            for idx in range(self.num_scales)
        ]

    def forward(
        self,
        condition_images: Dict[str, torch.Tensor],
        encoder_hidden_states: Optional[torch.Tensor] = None,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        active_names = [name for name in self.condition_names if name in condition_images]
        if not active_names:
            raise ValueError("SSCCompiler received no active condition tensors.")

        target_hw = self._resolve_target_size(condition_images, target_size)
        scale_sizes = self._scale_sizes(target_hw)
        first_tensor = next(iter(condition_images.values()))
        batch_size = first_tensor.shape[0]
        dtype = first_tensor.dtype
        device = first_tensor.device

        text_token = None
        if self.use_text and self.text_proj is not None and encoder_hidden_states is not None:
            pooled_text = encoder_hidden_states.float().mean(dim=1)  # [B, D]
            text_token = self.text_proj(pooled_text).to(device=device, dtype=dtype)

        multiscale_feats = {
            name: self.projectors[name](condition_images[name].float())
            for name in active_names
        }

        fused_per_scale: List[torch.Tensor] = []
        scale_routing_weights: List[torch.Tensor] = []

        for scale_idx, scale_hw in enumerate(scale_sizes):
            feats_at_scale: List[torch.Tensor] = []
            routing_logits: List[torch.Tensor] = []
            text_spatial = None
            if text_token is not None:
                text_spatial = text_token[:, :, None, None].expand(-1, -1, *scale_hw)

            for name in active_names:
                feat = multiscale_feats[name][scale_idx]
                if feat.shape[-2:] != scale_hw:
                    feat = F.interpolate(feat, size=scale_hw, mode="bilinear", align_corners=False)
                feat = feat.to(device=device, dtype=dtype)

                if text_spatial is not None:
                    feat = feat + text_spatial
                    gate_input = torch.cat([feat, text_spatial], dim=1)
                else:
                    gate_input = feat

                feats_at_scale.append(feat)
                routing_logits.append(self.routers[scale_idx][name](gate_input))

            spatial_logits = torch.cat(routing_logits, dim=1)              # [B, N, H, W]
            spatial_weights = torch.softmax(spatial_logits, dim=1)         # [B, N, H, W]

            modality_tokens = torch.stack(
                [feat.mean(dim=(-2, -1)) for feat in feats_at_scale],
                dim=1,
            )                                                              # [B, N, C]
            if text_token is not None:
                modality_tokens = modality_tokens + text_token[:, None, :]

            attn_tokens, _ = self.scale_attentions[scale_idx](
                modality_tokens,
                modality_tokens,
                modality_tokens,
                need_weights=False,
            )
            token_weights = torch.softmax(
                self.token_gates[scale_idx](attn_tokens).squeeze(-1),
                dim=1,
            )                                                              # [B, N]

            combined_weights = spatial_weights * token_weights[:, :, None, None]
            combined_weights = combined_weights / combined_weights.sum(
                dim=1,
                keepdim=True,
            ).clamp_min(1e-6)

            fused = torch.zeros(
                batch_size,
                self.hidden_channels,
                *scale_hw,
                device=device,
                dtype=dtype,
            )
            for idx, feat in enumerate(feats_at_scale):
                fused = fused + combined_weights[:, idx: idx + 1] * feat

            attn_context = attn_tokens.mean(dim=1)[:, :, None, None]
            fused = self.scale_refiners[scale_idx](fused + attn_context)
            fused_per_scale.append(fused)
            scale_routing_weights.append(combined_weights)

        fused = fused_per_scale[-1]
        for scale_idx in range(self.num_scales - 2, -1, -1):
            fused = F.interpolate(
                fused,
                size=fused_per_scale[scale_idx].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            fused = self.scale_mergers[scale_idx](
                torch.cat([fused_per_scale[scale_idx], fused], dim=1)
            )

        fused = self.fuse(fused)

        anchor_name = "lr" if "lr" in active_names else active_names[0]
        anchor_feat = multiscale_feats[anchor_name][0].to(device=device, dtype=dtype)
        if anchor_feat.shape[-2:] != target_hw:
            anchor_feat = F.interpolate(anchor_feat, size=target_hw, mode="bilinear", align_corners=False)
        base_canvas = self.base_canvas_heads[anchor_name](anchor_feat)

        confidence = self.confidence_head(fused)
        observation_anchor = self.anchor_head(fused)

        # Keep the LR-anchored base path intact and let the learned multimodal
        # branch add a gated residual on top. This makes the SSC more stable in
        # early training while still benefiting from attention-based fusion.
        canvas_gate = 0.5 + 0.5 * (confidence * observation_anchor)
        canvas = base_canvas + self.canvas_head(fused) * canvas_gate
        aux_rgb = self.aux_rgb_head(fused)

        return {
            "canvas": canvas,
            "aux_rgb": aux_rgb,
            "routing_weights": scale_routing_weights[0],
            "scale_routing_weights": scale_routing_weights,
            "confidence": confidence,
            "observation_anchor": observation_anchor,
            "active_conditions": active_names,
        }
