# sr/validate.py — End-of-epoch validation loop.
# Called only on rank 0 while other ranks wait at a dist.barrier().

import csv
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from diffusers import DDIMScheduler
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from .condition_providers import batch_to_condition_images
from .config import GENERATED_DIR, VAL_DDIM_STEPS, VAL_SAVE_IMAGES
from .model import encode_text

# Metrics live on CPU; sync_on_compute=False prevents torchmetrics from
# attempting an all_gather across the NCCL group when compute() is called
# on rank 0 only (which would crash because CPU tensors can't be gathered).
_psnr = PeakSignalNoiseRatio(data_range=1.0, sync_on_compute=False)
_ssim = StructuralSimilarityIndexMeasure(data_range=1.0, sync_on_compute=False)


@torch.no_grad()
def validate(
    unet,
    dyncontrolnet,
    vae,
    tokenizer,
    text_encoder,
    val_ds: Dataset,
    device: torch.device,
    scaling: float,
    epoch: int,
    condition_types: list[str],
    use_text_condition: bool,
    ssc_compiler=None,
    use_raw_conditions_alongside_ssc: bool = False,
) -> None:
    """Run DDIM inference with text + LR conditioning; report PSNR / SSIM.

    Saves a single grid image (LR | generated | GT) for up to VAL_SAVE_IMAGES
    samples to GENERATED_DIR/epoch_NNN/grid.png.  All previous epoch folders
    are deleted so only the latest one is kept on disk.  Per-epoch metrics
    (PSNR, SSIM) are appended to GENERATED_DIR/metrics.csv.
    """
    unet_unwrapped = unet.module if hasattr(unet, "module") else unet
    dcn_unwrapped  = dyncontrolnet.module if hasattr(dyncontrolnet, "module") else dyncontrolnet
    ssc_unwrapped  = ssc_compiler.module if hasattr(ssc_compiler, "module") else ssc_compiler
    unet_unwrapped.eval()
    dcn_unwrapped.eval()
    if ssc_unwrapped is not None:
        ssc_unwrapped.eval()

    # num_workers=0: avoid forking new workers while training workers are
    # still alive in DDP processes (known deadlock source).
    val_loader = DataLoader(
        val_ds, batch_size=4, shuffle=False, num_workers=0, pin_memory=True
    )

    scheduler = DDIMScheduler.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="scheduler"
    )
    scheduler.set_timesteps(VAL_DDIM_STEPS)

    _psnr.reset()
    _ssim.reset()

    save_dir = Path(GENERATED_DIR) / f"epoch_{epoch + 1:03d}"
    save_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    grid_lr_tiles:  list[torch.Tensor] = []
    grid_gen_tiles: list[torch.Tensor] = []
    grid_gt_tiles:  list[torch.Tensor] = []

    for batch in tqdm(val_loader, desc="Validation"):
        hr_pix = batch["hr"].to(device)
        captions = batch["caption"]
        B = hr_pix.size(0)

        text_inputs = captions if use_text_condition else [""] * B
        text_embeds = encode_text(text_inputs, tokenizer, text_encoder, device)
        raw_condition_images = batch_to_condition_images(batch, condition_types, device)
        lr_pix = raw_condition_images["lr"]

        control_condition_images = raw_condition_images
        if ssc_unwrapped is not None:
            ssc_out = ssc_unwrapped(
                raw_condition_images,
                encoder_hidden_states=text_embeds if use_text_condition else None,
                target_size=hr_pix.shape[-2:],
            )
            control_condition_images = {"ssc": ssc_out["canvas"]}
            if use_raw_conditions_alongside_ssc:
                control_condition_images.update(raw_condition_images)

        lr_latents = vae.encode(lr_pix).latent_dist.sample() * scaling
        latents    = torch.randn_like(lr_latents)

        for t in scheduler.timesteps:
            t_b = t.unsqueeze(0).expand(B).to(device)

            with torch.autocast("cuda", dtype=torch.float16):
                ctrl_out = dcn_unwrapped(
                    noisy_latents=latents,
                    timesteps=t_b,
                    encoder_hidden_states=text_embeds,
                    condition_images=control_condition_images,
                )
                noise_pred = unet_unwrapped(
                    latents.half(),
                    t_b,
                    encoder_hidden_states=text_embeds.half(),
                    down_block_additional_residuals=ctrl_out["down_block_additional_residuals"],
                    mid_block_additional_residual=ctrl_out["mid_block_additional_residual"],
                ).sample

            latents = scheduler.step(noise_pred.float(), t, latents).prev_sample

        gen_pix = vae.decode(latents / scaling).sample
        # Move to CPU before metric update — avoids GPU accumulation and the
        # blocking GPU sync that torchmetrics.compute() would otherwise trigger.
        gen_01 = torch.clamp((gen_pix + 1.0) / 2.0, 0, 1).cpu()
        hr_01  = torch.clamp((hr_pix  + 1.0) / 2.0, 0, 1).cpu()

        _psnr.update(gen_01, hr_01)
        _ssim.update(gen_01, hr_01)

        if saved < VAL_SAVE_IMAGES:
            n = min(B, VAL_SAVE_IMAGES - saved)
            # Upsample LR to HR resolution so all tiles are the same size in the grid.
            lr_cpu = torch.clamp((lr_pix + 1.0) / 2.0, 0, 1).cpu()
            lr_up  = F.interpolate(lr_cpu[:n], size=hr_01.shape[-2:], mode="bicubic", antialias=True)
            grid_lr_tiles.append(lr_up)
            grid_gen_tiles.append(gen_01[:n])
            grid_gt_tiles.append(hr_01[:n])
            saved += n

    psnr_val = _psnr.compute().item()
    ssim_val = _ssim.compute().item()

    # ---------------------------------------------------------------- grid
    # Layout: each row is one sample; columns are LR (bicubic up) | Gen | GT.
    lr_all  = torch.cat(grid_lr_tiles,  dim=0)   # [N, 3, H, W]
    gen_all = torch.cat(grid_gen_tiles, dim=0)
    gt_all  = torch.cat(grid_gt_tiles,  dim=0)
    # Interleave so the grid reads left→right as LR | Gen | GT per row.
    interleaved = torch.stack([lr_all, gen_all, gt_all], dim=1).flatten(0, 1)  # [3N, 3, H, W]
    grid = make_grid(interleaved, nrow=3, padding=2, pad_value=1.0)
    save_image(grid, save_dir / "grid.png")

    # Delete all previous epoch folders to keep only the latest.
    gen_root = Path(GENERATED_DIR)
    for child in sorted(gen_root.iterdir()):
        if child.is_dir() and child != save_dir:
            shutil.rmtree(child)

    # ----------------------------------------------------------- metrics CSV
    metrics_file = gen_root / "metrics.csv"
    write_header = not metrics_file.exists()
    with metrics_file.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["epoch", "psnr_db", "ssim"])
        writer.writerow([epoch + 1, f"{psnr_val:.4f}", f"{ssim_val:.6f}"])

    print(
        f"  Val  PSNR: {psnr_val:.2f} dB  |  SSIM: {ssim_val:.4f}"
        f"  ({len(val_ds)} images)  →  {save_dir / 'grid.png'}"
    )

    unet_unwrapped.train()
    dcn_unwrapped.train()
    if ssc_unwrapped is not None:
        ssc_unwrapped.train()

