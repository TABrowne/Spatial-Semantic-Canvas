"""
train_sr.py — Entry-point for text+LR-conditioned latent diffusion SR.

Components
----------
  VAE            : stabilityai/sd-vae-ft-mse         (frozen)
  UNet           : runwayml/stable-diffusion-v1-5     (frozen fp16)
  DynControlNet  : sr/dyncontrolnet.py                (trained from scratch)
  Text encoder   : runwayml/stable-diffusion-v1-5     (frozen CLIP)
  Dataset        : COCO 2017 images + captions

All hyper-parameters live in  sr/config.py
Dataset logic lives in        sr/dataset.py
Model construction lives in   sr/model.py
DynControlNet lives in        sr/dyncontrolnet.py
Validation logic lives in     sr/validate.py
DDP helpers live in           sr/ddp.py

Usage — single GPU
------------------
    python train_sr.py
    python train_sr.py --use-conditions lr dino depth
    python train_sr.py --condition-mode depth=predict --condition-mode mask=load

Usage — multi-GPU
-----------------
    torchrun --nproc_per_node=2 train_sr.py --use-conditions lr dino
"""

import argparse
import copy
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from diffusers import DDPMScheduler
from tqdm import tqdm

from sr.config import (
    BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, MAX_GRAD_NORM, NUM_WORKERS,
    TRAIN_IMAGE_DIR, TRAIN_ANNOT_FILE,
    VAL_IMAGE_DIR, VAL_ANNOT_FILE,
    OUTPUT_DIR, VAL_MAX_IMAGES, CONDITION_TYPES, CONDITION_SPECS,
    SSC_CANVAS_CHANNELS, SSC_HIDDEN_CHANNELS, SSC_AUX_LOSS_WEIGHT,
    USE_RAW_CONDITIONS_ALONGSIDE_SSC, USE_SSC, USE_TEXT_CONDITION,
)
from sr.condition_providers import (
    active_condition_names,
    any_predict_mode,
    batch_to_condition_images,
    condition_channel_map,
)
from sr.dataset import COCOSRDataset
from sr.model import build_vae, build_unet, build_text_encoder, encode_text
from sr.ssc_compiler import SSCCompiler
from sr.dyncontrolnet import DynControlNet
from sr.validate import validate
from sr.ddp import setup_ddp, cleanup_ddp, is_distributed, local_rank, is_main
from run_testset_inference import run_testset_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the SR model with a selectable set of control conditions."
    )
    parser.add_argument(
        "--use-conditions",
        nargs="+",
        choices=sorted(CONDITION_SPECS.keys()),
        default=None,
        help="Override the active condition set, e.g. --use-conditions lr dino depth",
    )
    parser.add_argument(
        "--condition-mode",
        action="append",
        default=[],
        metavar="NAME=MODE",
        help="Override a condition mode, e.g. depth=predict or mask=load",
    )
    parser.add_argument(
        "--no-text-condition",
        action="store_true",
        help="Disable caption guidance and use empty prompts instead.",
    )
    return parser.parse_args()


def _default_mode_for(condition_name: str) -> str:
    if condition_name == "lr":
        return "derived"
    if condition_name == "dino":
        return "load"
    if condition_name in {"depth", "mask"}:
        return "predict"
    return "load"


def resolve_runtime_condition_setup(args: argparse.Namespace):
    condition_specs = copy.deepcopy(CONDITION_SPECS)

    if args.use_conditions is not None:
        selected = set(args.use_conditions)
        for name, spec in condition_specs.items():
            if name in selected:
                if spec.get("mode", "off") == "off":
                    spec["mode"] = _default_mode_for(name)
            else:
                spec["mode"] = "off"

    valid_modes = {"off", "derived", "load", "predict"}
    for override in args.condition_mode:
        if "=" not in override:
            raise ValueError(
                f"Invalid --condition-mode '{override}'. Expected NAME=MODE."
            )
        name, mode = override.split("=", 1)
        if name not in condition_specs:
            raise ValueError(f"Unknown condition '{name}' in --condition-mode.")
        if mode not in valid_modes:
            raise ValueError(
                f"Invalid mode '{mode}' for condition '{name}'. Valid modes: {sorted(valid_modes)}"
            )
        condition_specs[name]["mode"] = mode

    active_conditions = active_condition_names(condition_specs)
    if "lr" not in active_conditions:
        raise ValueError("The `lr` condition must remain active for super-resolution training.")
    if condition_specs.get("dino", {}).get("mode") == "predict":
        raise ValueError(
            "`dino` only supports mode='load'. Precompute it with scripts/precompute_dinov2_features.py."
        )

    use_text_condition = USE_TEXT_CONDITION and not args.no_text_condition
    return condition_specs, active_conditions, use_text_condition


def compute_ssc_aux_loss(ssc_out: dict, hr_pix: torch.Tensor) -> torch.Tensor:
    aux_rgb = ssc_out.get("aux_rgb") if ssc_out is not None else None
    if aux_rgb is None:
        return hr_pix.new_zeros(())

    aux_rgb = aux_rgb.float()
    hr_pix = hr_pix.float()
    if aux_rgb.shape[-2:] != hr_pix.shape[-2:]:
        aux_rgb = F.interpolate(aux_rgb, size=hr_pix.shape[-2:], mode="bilinear", align_corners=False)

    recon_loss = F.l1_loss(aux_rgb, hr_pix)
    aux_dx = aux_rgb[..., :, 1:] - aux_rgb[..., :, :-1]
    aux_dy = aux_rgb[..., 1:, :] - aux_rgb[..., :-1, :]
    hr_dx = hr_pix[..., :, 1:] - hr_pix[..., :, :-1]
    hr_dy = hr_pix[..., 1:, :] - hr_pix[..., :-1, :]
    edge_loss = 0.5 * (F.l1_loss(aux_dx, hr_dx) + F.l1_loss(aux_dy, hr_dy))
    return recon_loss + 0.25 * edge_loss


def main() -> None:
    args = parse_args()
    condition_specs, condition_types, use_text_condition = resolve_runtime_condition_setup(args)
    control_condition_types = (["ssc"] if USE_SSC else []) + (
        condition_types if USE_RAW_CONDITIONS_ALONGSIDE_SSC else []
    )
    distributed = is_distributed()
    if distributed:
        setup_ddp()
    rank = local_rank()
    device = torch.device(f"cuda:{rank}")

    # ------------------------------------------------------------------ models
    vae = build_vae(device)
    scaling = vae.config.scaling_factor

    tokenizer, text_encoder = build_text_encoder(device)

    unet = build_unet(device)

    raw_condition_channels = condition_channel_map(condition_specs)

    ssc_compiler = None
    if USE_SSC:
        ssc_compiler = SSCCompiler(
            condition_channels=raw_condition_channels,
            canvas_channels=SSC_CANVAS_CHANNELS,
            hidden_channels=SSC_HIDDEN_CHANNELS,
            use_text=use_text_condition,
        ).to(device)

    control_condition_channels = {}
    if USE_SSC:
        control_condition_channels["ssc"] = SSC_CANVAS_CHANNELS
    if USE_RAW_CONDITIONS_ALONGSIDE_SSC:
        control_condition_channels.update(raw_condition_channels)
    if not control_condition_channels:
        control_condition_channels = raw_condition_channels

    dyncontrolnet = DynControlNet.from_unet(
        unet,
        condition_types=control_condition_types or condition_types,
        cond_in_channels=control_condition_channels,
        feat_channels=320,
    ).to(device)

    # Freeze the UNet — only DynControlNet is fine-tuned (ControlNet approach).
    # Convert to fp16 to halve its VRAM footprint during inference.
    unet.eval()
    unet.requires_grad_(False)
    unet = unet.half()

    if distributed:
        if ssc_compiler is not None:
            for p in ssc_compiler.parameters():
                p.data = p.data.contiguous()
            ssc_compiler = DDP(
                ssc_compiler,
                device_ids=[rank],
                gradient_as_bucket_view=True,
                find_unused_parameters=True,
            )
        for p in dyncontrolnet.parameters():
            p.data = p.data.contiguous()
        dyncontrolnet = DDP(dyncontrolnet, device_ids=[rank],
                            gradient_as_bucket_view=True)

    # ------------------------------------------------------------ optimisation
    # DynControlNet + SSC compiler are trained; UNet, VAE and text encoder are frozen.
    trainable_params = list(dyncontrolnet.parameters())
    if ssc_compiler is not None:
        trainable_params += list(ssc_compiler.parameters())
    noise_scheduler = DDPMScheduler.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="scheduler"
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE)
    scaler = torch.cuda.amp.GradScaler()

    # -------------------------------------------------------------------- data
    train_ds = COCOSRDataset(
        TRAIN_IMAGE_DIR,
        TRAIN_ANNOT_FILE,
        condition_specs=condition_specs,
        split="train",
    )
    val_ds   = COCOSRDataset(
        VAL_IMAGE_DIR,
        VAL_ANNOT_FILE,
        condition_specs=condition_specs,
        split="val",
        max_images=VAL_MAX_IMAGES,
    )

    # Predict-mode conditions lazily load large Hugging Face models, so keep
    # DataLoader workers at 0 to avoid duplicating them across processes.
    loader_num_workers = 0 if any_predict_mode(condition_specs) else NUM_WORKERS

    sampler = DistributedSampler(train_ds, shuffle=True) if distributed else None
    loader  = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=loader_num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(loader_num_workers > 0),
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if is_main():
        dcn_unwrapped  = dyncontrolnet.module if distributed else dyncontrolnet
        ssc_unwrapped  = ssc_compiler.module if (distributed and ssc_compiler is not None) else ssc_compiler
        n_unet = sum(p.numel() for p in unet.parameters()) / 1e6
        n_dcn  = sum(p.numel() for p in dcn_unwrapped.parameters()) / 1e6
        n_ssc  = (sum(p.numel() for p in ssc_unwrapped.parameters()) / 1e6) if ssc_unwrapped is not None else 0.0
        mode_summary = ", ".join(
            f"{name}={spec.get('mode', 'off')}"
            for name, spec in condition_specs.items()
            if spec.get("mode", "off") != "off"
        )
        print(f"UNet params (frozen): {n_unet:.1f}M")
        if ssc_unwrapped is not None:
            print(f"SSC compiler params : {n_ssc:.1f}M")
        print(f"DynControlNet params: {n_dcn:.1f}M")
        print(f"Raw conditions      : {', '.join(condition_types)}")
        print(f"Control conditions  : {', '.join(control_condition_types or condition_types)}")
        print(f"Condition modes     : {mode_summary}")
        print(f"Text condition      : {'on' if use_text_condition else 'off (empty prompt)'}")
        print(f"Train images        : {len(train_ds):,}")

    # --------------------------------------------------------------- training
    for epoch in range(NUM_EPOCHS):
        if ssc_compiler is not None:
            ssc_compiler.train()
        dyncontrolnet.train()
        if sampler is not None:
            sampler.set_epoch(epoch)

        running_loss, valid_steps = 0.0, 0
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}",
                    disable=not is_main())

        for batch in pbar:
            hr_pix   = batch["hr"].to(device)
            captions = batch["caption"]            # list[str]
            B = hr_pix.size(0)

            # Encode text (no grad — text encoder is frozen). If text guidance
            # is disabled, use empty prompts so the cross-attention path stays valid.
            text_inputs = captions if use_text_condition else [""] * B
            text_embeds = encode_text(text_inputs, tokenizer, text_encoder, device)
            raw_condition_images = batch_to_condition_images(batch, condition_types, device)
            lr_pix = raw_condition_images["lr"]

            with torch.no_grad():
                hr_latents = vae.encode(hr_pix).latent_dist.sample() * scaling

            if not torch.isfinite(hr_latents).all():
                continue

            noise     = torch.randn_like(hr_latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (B,), device=device
            ).long()
            noisy = noise_scheduler.add_noise(hr_latents, noise, timesteps)

            # Compile the active raw conditions into an explicit Spatial
            # Semantic Canvas (SSC), then condition the control network on that
            # canvas (and optionally the raw conditions too).
            control_condition_images = raw_condition_images
            ssc_out = None
            ssc_aux_loss = noisy.new_zeros((), dtype=torch.float32)
            if ssc_compiler is not None:
                ssc_out = ssc_compiler(
                    raw_condition_images,
                    encoder_hidden_states=text_embeds if use_text_condition else None,
                    target_size=hr_pix.shape[-2:],
                )
                control_condition_images = {"ssc": ssc_out["canvas"]}
                if USE_RAW_CONDITIONS_ALONGSIDE_SSC:
                    control_condition_images.update(raw_condition_images)

            # DynControlNet + frozen UNet forward under autocast.
            # The SSC acts as a supervised semantic helper, not a bottleneck.
            with torch.autocast("cuda", dtype=torch.float16):
                ctrl_out = dyncontrolnet(
                    noisy_latents=noisy,
                    timesteps=timesteps,
                    encoder_hidden_states=text_embeds,
                    condition_images=control_condition_images,
                )
                noise_pred = unet(
                    noisy.half(),
                    timesteps,
                    encoder_hidden_states=text_embeds.half(),
                    down_block_additional_residuals=ctrl_out["down_block_additional_residuals"],
                    mid_block_additional_residual=ctrl_out["mid_block_additional_residual"],
                ).sample
                diffusion_loss = F.mse_loss(noise_pred.float(), noise)

            loss = diffusion_loss
            if ssc_out is not None and SSC_AUX_LOSS_WEIGHT > 0:
                ssc_aux_loss = compute_ssc_aux_loss(ssc_out, hr_pix)
                loss = loss + SSC_AUX_LOSS_WEIGHT * ssc_aux_loss

            if not torch.isfinite(loss):
                continue

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            valid_steps  += 1
            if is_main():
                if USE_SSC:
                    pbar.set_postfix(
                        loss=f"{loss.item():.4f}",
                        diff=f"{diffusion_loss.item():.4f}",
                        ssc=f"{ssc_aux_loss.item():.4f}",
                    )
                else:
                    pbar.set_postfix(loss=f"{loss.item():.4f}")

        # Rank 0 does val + checkpointing; all other ranks wait at barriers.
        if distributed:
            dist.barrier()

        if is_main():
            avg = running_loss / max(valid_steps, 1)
            print(f"[Epoch {epoch + 1}] avg loss: {avg:.4f}")

            dcn_u = dyncontrolnet.module if distributed else dyncontrolnet
            ssc_u = ssc_compiler.module if (distributed and ssc_compiler is not None) else ssc_compiler
            validate(unet, dcn_u, vae, tokenizer, text_encoder,
                     val_ds, device, scaling, epoch,
                     condition_types=condition_types,
                     use_text_condition=use_text_condition,
                     ssc_compiler=ssc_u,
                     use_raw_conditions_alongside_ssc=USE_RAW_CONDITIONS_ALONGSIDE_SSC)

            ckpt_dir = Path(OUTPUT_DIR) / f"epoch_{epoch + 1:03d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            print("  Saving checkpoint…", flush=True)
            if ssc_u is not None:
                torch.save(ssc_u.state_dict(), ckpt_dir / "ssc_compiler.pt")
            torch.save(dcn_u.state_dict(), ckpt_dir / "dyncontrolnet.pt")
            print(f"  Saved → {ckpt_dir}", flush=True)

            print("  Running test-set inference…", flush=True)
            try:
                run_testset_inference(
                    unet=unet,
                    dyncontrolnet=dcn_u,
                    vae=vae,
                    tokenizer=tokenizer,
                    text_encoder=text_encoder,
                    device=device,
                    scaling=scaling,
                    epoch=epoch,
                    condition_types=condition_types,
                    use_text_condition=use_text_condition,
                    ssc_compiler=ssc_u,
                    use_raw_conditions_alongside_ssc=USE_RAW_CONDITIONS_ALONGSIDE_SSC,
                    output_dir=ckpt_dir / "testset_eval",
                )
            except Exception as exc:
                print(f"  Test-set inference failed: {exc}", flush=True)

        if distributed:
            dist.barrier()

    if distributed:
        cleanup_ddp()


if __name__ == "__main__":
    main()
