# sr/model.py — VAE, UNet2DConditionModel, and text encoder construction.
# Swap this file to change the backbone architecture.

import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from .config import VAE_ID, UNET_ID, TEXT_ENCODER_ID


def build_vae(device: torch.device) -> AutoencoderKL:
    """Load the frozen SD VAE used only for encoding/decoding."""
    vae = AutoencoderKL.from_pretrained(VAE_ID).to(device)
    vae.eval()
    vae.requires_grad_(False)
    return vae


def build_text_encoder(device: torch.device):
    """Load the frozen CLIP text encoder and tokenizer."""
    tokenizer = CLIPTokenizer.from_pretrained(TEXT_ENCODER_ID, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        TEXT_ENCODER_ID, subfolder="text_encoder"
    ).to(device)
    text_encoder.eval()
    text_encoder.requires_grad_(False)
    return tokenizer, text_encoder


def build_unet(device: torch.device) -> UNet2DConditionModel:
    """Load a pretrained UNet2DConditionModel (SD v1.5).

    The UNet is NOT frozen — it is fine-tuned together with the DynControlNet.
    In_channels stays at 4 (standard latent); the LR condition is injected via
    the DynControlNet residuals, not channel-concatenation.
    """
    unet = UNet2DConditionModel.from_pretrained(
        UNET_ID, subfolder="unet"
    ).to(device)
    return unet


def encode_text(
    captions: list[str],
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    device: torch.device,
) -> torch.Tensor:
    """Tokenise and encode a batch of captions → [B, seq_len, cross_attn_dim]."""
    tokens = tokenizer(
        captions,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        embeds = text_encoder(tokens.input_ids.to(device)).last_hidden_state
    return embeds  # float32
