# sr/dyncontrolnet.py — Lightweight DynControlNet-style conditioning encoder.
#
# Architecture (inspired by gihyuness/DynControlNet):
#   • One UncertaintyAwareEncoder per condition type (here: "lr" image).
#   • A shared convolutional backbone mirrors the UNet's down-blocks and
#     mid-block, producing down_block residuals and a mid_block residual.
#   • Zero-convolutions gate the residuals so they start at 0 and grow
#     only as training proceeds (as in the original ControlNet paper).
#   • The "Dyn" aspect: per-condition reliability scalars are computed from
#     each encoder's uncertainty and used to weight each condition's
#     contribution before injection.
#
# The forward() output is a dict compatible with the UNet2DConditionModel's
# down_block_additional_residuals / mid_block_additional_residual kwargs.

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel
from diffusers.models.embeddings import TimestepEmbedding, Timesteps


# ---------------------------------------------------------------------------
# Sub-modules
# ---------------------------------------------------------------------------

class UncertaintyAwareEncoder(nn.Module):
    """Per-condition image encoder.

    Produces:
      feat_map   : [B, feat_ch, H/8, W/8]  — spatial features
      reliability: [B]                      — scalar ∈ (0,1), higher = more certain
    """

    def __init__(self, in_channels: int = 3, feat_channels: int = 320) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),   # /2
            nn.SiLU(),
            nn.Conv2d(32, 96, 3, stride=2, padding=1),   # /4
            nn.SiLU(),
            nn.Conv2d(96, feat_channels, 3, stride=2, padding=1),  # /8
            nn.SiLU(),
        )
        # Uncertainty head — predicts log-variance; reliability = sigmoid(-logvar)
        self.logvar_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feat_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.body(x)
        logvar = self.logvar_head(feat).squeeze(1)          # [B]
        reliability = torch.sigmoid(-logvar)                # high = certain
        return feat, reliability


class ZeroConv2d(nn.Module):
    """1×1 conv initialised to zero — gates residuals at the start of training."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ConditionProjection(nn.Module):
    """Down-project condition features to match a specific UNet block width."""

    def __init__(
        self,
        feat_channels: int,
        out_channels: int,
        n_strides: int,          # how many ×2 downsamples to apply (0, 1, or 2)
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        ch = feat_channels
        for _ in range(n_strides):
            layers += [
                nn.Conv2d(ch, out_channels, 3, stride=2, padding=1),
                nn.GroupNorm(min(32, out_channels), out_channels),
                nn.SiLU(),
            ]
            ch = out_channels
        if ch != out_channels:
            layers.append(nn.Conv2d(ch, out_channels, 1))
        self.proj = nn.Sequential(*layers) if layers else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class DynControlNet(nn.Module):
    """DynControlNet-style control encoder for SR.

    Mirrors the UNet2DConditionModel's down-blocks and mid-block, injects
    reliability-weighted condition features at each scale, and returns
    zero-convolved residuals compatible with UNet2DConditionModel.

    Parameters
    ----------
    unet          : The frozen-or-trainable UNet whose architecture is mirrored.
    condition_types: Names of visual conditions (default: ["lr"]).
    cond_in_channels: Input channels per condition image (3 for RGB).
    feat_channels : Internal feature width of each condition encoder.
    """

    def __init__(
        self,
        unet: UNet2DConditionModel,
        condition_types: Optional[List[str]] = None,
        cond_in_channels: Union[int, Dict[str, int]] = 3,
        feat_channels: int = 320,
        use_internal_ssc: bool = False,
        use_text_condition: bool = True,
    ) -> None:
        super().__init__()
        cfg = unet.config
        self.condition_types = condition_types or ["lr"]

        if isinstance(cond_in_channels, int):
            cond_in_channels = {
                ctype: cond_in_channels for ctype in self.condition_types
            }
        missing = [ctype for ctype in self.condition_types if ctype not in cond_in_channels]
        if missing:
            raise ValueError(f"Missing input-channel definitions for conditions: {missing}")

        # -------- per-condition encoders --------
        self.encoders = nn.ModuleDict({
            ctype: UncertaintyAwareEncoder(cond_in_channels[ctype], feat_channels)
            for ctype in self.condition_types
        })
        # Bias the reliability fusion toward the raw LR observation early in
        # training, while still allowing semantic conditions to gain influence
        # if they become useful.
        self.condition_prior_logits = nn.ParameterDict({
            ctype: nn.Parameter(torch.tensor(
                1.0 if ctype == "lr" else 0.0,
                dtype=torch.float32,
            ))
            for ctype in self.condition_types
        })

        # -------- timestep embedding (mirrors UNet's) --------
        time_embed_dim = cfg.block_out_channels[0] * 4
        self.time_proj = Timesteps(
            cfg.block_out_channels[0],
            flip_sin_to_cos=cfg.flip_sin_to_cos,
            downscale_freq_shift=cfg.freq_shift,
        )
        self.time_embedding = TimestepEmbedding(
            in_channels=cfg.block_out_channels[0],
            time_embed_dim=time_embed_dim,
        )

        # -------- input projection (condition latent → first block width) --------
        self.input_conv = nn.Conv2d(
            cfg.in_channels, cfg.block_out_channels[0], 3, padding=1
        )

        # -------- copy UNet's down-blocks and mid-block --------
        import copy
        self.down_blocks = copy.deepcopy(unet.down_blocks)
        self.mid_block   = copy.deepcopy(unet.mid_block)

        # Get the actual input channel count for each down block.
        # block_out_channels gives the OUTPUT width of each stage; the INPUT
        # to block i is the OUTPUT of block i-1 (i.e. resnets[0].in_channels).
        # e.g. SD v1.5: out=[320,640,1280,1280] ⟹ input=[320,320,640,1280]
        block_input_chs = [block.resnets[0].in_channels for block in unet.down_blocks]
        self.cond_projs = nn.ModuleList([
            ConditionProjection(feat_channels, ch, n_strides=i)
            for i, ch in enumerate(block_input_chs)
        ])

        # -------- zero-convolutions on down outputs + mid output --------
        # UNet2DConditionModel.forward() builds down_block_res_samples starting
        # with ONE entry for the conv_in output (the initial hidden state before
        # any down block runs), followed by every per-layer output from each
        # down block.  Our residuals tuple must have the same length and shapes.
        # We therefore prepend cfg.block_out_channels[0] for that initial slot.
        down_out_chs = [cfg.block_out_channels[0]] + self._collect_down_out_channels(unet)
        self.zero_convs_down = nn.ModuleList([
            ZeroConv2d(ch) for ch in down_out_chs
        ])
        self.zero_conv_mid = ZeroConv2d(cfg.block_out_channels[-1])

    # -----------------------------------------------------------------------

    @staticmethod
    def _collect_down_out_channels(unet: UNet2DConditionModel) -> List[int]:
        """Return the channel count of every tensor in the down-block output tuple."""
        chs = []
        for block in unet.down_blocks:
            for resnet in block.resnets:
                chs.append(resnet.out_channels)
            if hasattr(block, "downsamplers") and block.downsamplers:
                # Downsamplers keep the same channel count as last resnet
                chs.append(block.resnets[-1].out_channels)
        return chs

    # -----------------------------------------------------------------------

    def forward(
        self,
        noisy_latents: torch.Tensor,              # [B, 4, lH, lW]
        timesteps: torch.Tensor,                  # [B]
        encoder_hidden_states: torch.Tensor,      # [B, seq, cross_dim]
        condition_images: Dict[str, torch.Tensor],# e.g. {"lr": [B,3,H,W], "dino": [B,768,16,16]}
        control_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Returns
        -------
        dict with:
          "down_block_additional_residuals" : tuple of tensors
          "mid_block_additional_residual"   : tensor
        """
        B = noisy_latents.shape[0]
        dtype = noisy_latents.dtype

        # 1. Timestep embedding
        t_emb = self.time_proj(timesteps).to(dtype)
        t_emb = self.time_embedding(t_emb)                 # [B, time_embed_dim]

        # 2. Encode each available condition; fuse with reliability weighting.
        # Different conditions may arrive at different spatial resolutions
        # (e.g. LR image -> 32x32 after encoding, DINO grid -> 2x2), so we
        # resize every encoded condition map to the latent resolution before
        # combining them.
        active_condition_types = [
            ctype for ctype in self.condition_types if ctype in condition_images
        ]
        if not active_condition_types:
            raise ValueError("DynControlNet received no active condition tensors.")

        target_hw = noisy_latents.shape[-2:]
        feat_maps: List[torch.Tensor] = []
        reliabilities: List[torch.Tensor] = []
        for ctype in active_condition_types:
            img = condition_images[ctype].to(dtype)
            feat, rel = self.encoders[ctype](img)
            if feat.shape[-2:] != target_hw:
                feat = nn.functional.interpolate(
                    feat, size=target_hw, mode="bilinear", align_corners=False
                )
            rel = rel + self.condition_prior_logits[ctype].to(device=rel.device, dtype=rel.dtype)
            feat_maps.append(feat)
            reliabilities.append(rel)

        # reliability-weighted sum of aligned feature maps
        rel_stack  = torch.stack(reliabilities, dim=1)              # [B, N]
        rel_weights = torch.softmax(rel_stack, dim=1)               # [B, N]
        fused_feat  = sum(
            rel_weights[:, i, None, None, None] * feat_maps[i]
            for i in range(len(feat_maps))
        )                                                            # [B, feat_ch, lH, lW]

        # 3. Run control backbone (mirrors UNet down + mid)
        hidden = self.input_conv(noisy_latents)                      # [B, ch0, lH, lW]

        # Capture the initial hidden state first — matches the first element of
        # UNet's down_block_res_samples = (conv_in_output, *per_layer_outputs)
        down_residuals: List[torch.Tensor] = [hidden]
        for i, block in enumerate(self.down_blocks):
            # Inject condition features for this level
            cond_at_level = self.cond_projs[i](fused_feat)
            # Resize to match hidden spatial dims if needed
            if cond_at_level.shape[-2:] != hidden.shape[-2:]:
                cond_at_level = nn.functional.interpolate(
                    cond_at_level, size=hidden.shape[-2:], mode="bilinear",
                    align_corners=False
                )
            hidden = hidden + cond_at_level

            hidden, res_samples = block(
                hidden,
                temb=t_emb,
                encoder_hidden_states=encoder_hidden_states,
            )
            down_residuals.extend(res_samples)

        mid_hidden = self.mid_block(
            hidden, temb=t_emb, encoder_hidden_states=encoder_hidden_states
        )

        # 4. Apply zero-convolutions and scale
        zc_down = tuple(
            zc(r) * control_scale
            for zc, r in zip(self.zero_convs_down, down_residuals)
        )
        zc_mid = self.zero_conv_mid(mid_hidden) * control_scale

        return {
            "down_block_additional_residuals": zc_down,
            "mid_block_additional_residual":   zc_mid,
        }

    # -----------------------------------------------------------------------

    @classmethod
    def from_unet(
        cls,
        unet: UNet2DConditionModel,
        condition_types: Optional[List[str]] = None,
        cond_in_channels: Union[int, Dict[str, int]] = 3,
        feat_channels: int = 320,
        use_internal_ssc: bool = False,
        use_text_condition: bool = True,
    ) -> "DynControlNet":
        """Factory: build a DynControlNet whose backbone is copied from `unet`."""
        return cls(
            unet=unet,
            condition_types=condition_types,
            cond_in_channels=cond_in_channels,
            feat_channels=feat_channels,
            use_internal_ssc=use_internal_ssc,
            use_text_condition=use_text_condition,
        )
