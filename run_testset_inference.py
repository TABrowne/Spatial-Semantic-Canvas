"""
run_testset_inference.py — Run SR inference on `test-images/*/*` after validation.

For each test image, this script:
  1. Resizes the GT image to 256×256.
  2. Bicubic-downscales it to 64×64 to form the LR observation.
  3. Uses a pretrained BLIP captioner on the LR image to obtain text context
     (cached on disk after the first run).
  4. Extracts DINOv2, depth, and mask conditions from the LR image
     (also cached on disk after the first run).
  5. Reconstructs a 256×256 SR image with the trained SR model.
  6. Computes PSNR / SSIM per subfolder and overall.

It can be imported from `train_sr.py` or run standalone:

    python run_testset_inference.py
    python run_testset_inference.py --checkpoint-dir checkpoints/sr/epoch_004
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from diffusers import DDIMScheduler
from torch.utils.data import DataLoader, Dataset
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchvision.utils import save_image
from tqdm import tqdm
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForDepthEstimation,
    BlipForConditionalGeneration,
    BlipProcessor,
    Mask2FormerForUniversalSegmentation,
)

from sr.condition_providers import ConditionManager, batch_to_condition_images, condition_channel_map
from sr.config import (
    CONDITION_SPECS,
    DEPTH_MODEL_ID,
    HR_SIZE,
    LR_SIZE,
    MASK_MODEL_ID,
    MASK_NUM_CLASSES,
    OUTPUT_DIR,
    SSC_CANVAS_CHANNELS,
    SSC_HIDDEN_CHANNELS,
    USE_RAW_CONDITIONS_ALONGSIDE_SSC,
    USE_SSC,
    USE_TEXT_CONDITION,
    VAL_DDIM_STEPS,
)
from sr.dyncontrolnet import DynControlNet
from sr.model import build_text_encoder, build_unet, build_vae, encode_text
from sr.ssc_compiler import SSCCompiler

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
DINO_MODEL_ID = "facebook/dinov2-base"
BLIP_MODEL_ID = "Salesforce/blip-image-captioning-base"
DEFAULT_TEST_ROOT = "test-images"
DEFAULT_CACHE_ROOT = "test-images-cache"


class FolderTestImageDataset(Dataset):
    """Load GT test images and synthesize the LR input on the fly."""

    def __init__(
        self,
        root: str | Path,
        hr_size: int = HR_SIZE,
        lr_size: int = LR_SIZE,
        folders: Optional[list[str]] = None,
    ) -> None:
        self.root = Path(root)
        allowed = set(folders) if folders else None
        self.paths = sorted(
            p for p in self.root.glob("*/*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTS
            and (allowed is None or p.parent.name in allowed)
        )

        self.hr_size = hr_size
        self.lr_size = lr_size
        self.hr_transform = T.Compose([
            T.Resize((hr_size, hr_size)),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        self.lr_up_transform = T.Compose([
            T.Resize((hr_size, hr_size), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        path = self.paths[idx]
        gt_img = Image.open(path).convert("RGB")
        gt_resized = gt_img.resize((self.hr_size, self.hr_size), resample=Image.Resampling.BICUBIC)
        lr_img = gt_resized.resize((self.lr_size, self.lr_size), resample=Image.Resampling.BICUBIC)

        return {
            "path": str(path),
            "folder": path.parent.name,
            "stem": path.stem,
            "cache_id": f"{path.parent.name}__{path.stem}",
            "hr": self.hr_transform(gt_resized),
            "lr": self.lr_up_transform(lr_img),
            "lr_pil": lr_img,
        }


def collate_test_samples(batch: list[dict]) -> dict:
    keys = batch[0].keys()
    return {key: [item[key] for item in batch] for key in keys}


class TestConditionCacheBuilder:
    """Precompute/load LR-derived conditions for the fixed test sets."""

    def __init__(
        self,
        cache_root: str | Path,
        device: torch.device,
        target_size: tuple[int, int] = (HR_SIZE, HR_SIZE),
        batch_size: int = 8,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.device = device
        self.target_size = target_size
        self.batch_size = batch_size

    def _cache_path(self, kind: str, cache_id: str) -> Path:
        return self.cache_root / kind / f"{cache_id}.npz"

    def _caption_path(self, cache_id: str) -> Path:
        return self.cache_root / "captions" / f"{cache_id}.txt"

    def load_caption(self, cache_id: str, default: str = "") -> str:
        path = self._caption_path(cache_id)
        if not path.exists():
            return default
        text = path.read_text(encoding="utf-8").strip()
        return text or default

    @staticmethod
    def _ensure_parent(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _batched(items: list[dict], batch_size: int):
        for start in range(0, len(items), batch_size):
            yield items[start:start + batch_size]

    def prepare(
        self,
        samples: list[dict],
        active_conditions: list[str],
        generate_captions: bool = False,
    ) -> None:
        if generate_captions:
            self._prepare_captions(samples)

        wanted = set(active_conditions)
        if "dino" in wanted:
            self._prepare_dino(samples)
        if "depth" in wanted:
            self._prepare_depth(samples)
        if "mask" in wanted:
            self._prepare_mask(samples)

    def _prepare_captions(self, samples: list[dict]) -> None:
        pending = [s for s in samples if not self._caption_path(s["cache_id"]).exists()]
        if not pending:
            return

        print(f"  Preparing BLIP captions for {len(pending)} test images…", flush=True)
        processor = BlipProcessor.from_pretrained(BLIP_MODEL_ID)
        model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL_ID).to(self.device).eval()
        if self.device.type == "cuda":
            model = model.half()
        model_dtype = next(model.parameters()).dtype

        with torch.inference_mode():
            for batch in tqdm(self._batched(pending, self.batch_size), desc="Test captions", leave=False):
                images = [item["lr_pil"] for item in batch]
                inputs = processor(images=images, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(device=self.device, dtype=model_dtype)
                generated_ids = model.generate(pixel_values=pixel_values, max_new_tokens=30)
                captions = processor.batch_decode(generated_ids, skip_special_tokens=True)

                for item, caption in zip(batch, captions):
                    out_path = self._caption_path(item["cache_id"])
                    self._ensure_parent(out_path)
                    out_path.write_text(caption.strip() + "\n", encoding="utf-8")

        del model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _prepare_dino(self, samples: list[dict]) -> None:
        pending = [s for s in samples if not self._cache_path("dinov2", s["cache_id"]).exists()]
        if not pending:
            return

        print(f"  Preparing DINO cache for {len(pending)} test images…", flush=True)
        processor = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
        model = AutoModel.from_pretrained(DINO_MODEL_ID).to(self.device).eval()
        if self.device.type == "cuda":
            model = model.half()
        model_dtype = next(model.parameters()).dtype

        with torch.inference_mode():
            for batch in tqdm(self._batched(pending, self.batch_size), desc="Test DINO", leave=False):
                images = [item["lr_pil"] for item in batch]
                inputs = processor(images=images, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(device=self.device, dtype=model_dtype)
                outputs = model(pixel_values=pixel_values)
                hidden = outputs.last_hidden_state.float().cpu()
                patch_tokens = hidden[:, 1:, :]
                side = int(math.isqrt(patch_tokens.shape[1]))
                patch_tokens = patch_tokens.reshape(patch_tokens.shape[0], side, side, patch_tokens.shape[-1])
                patch_tokens = patch_tokens.permute(0, 3, 1, 2).contiguous()

                for item, feat in zip(batch, patch_tokens):
                    out_path = self._cache_path("dinov2", item["cache_id"])
                    self._ensure_parent(out_path)
                    np.savez_compressed(out_path, patch_tokens=feat.numpy().astype(np.float16))

        del model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _prepare_depth(self, samples: list[dict]) -> None:
        pending = [s for s in samples if not self._cache_path("depth", s["cache_id"]).exists()]
        if not pending:
            return

        print(f"  Preparing depth cache for {len(pending)} test images…", flush=True)
        processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
        model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID).to(self.device).eval()
        if self.device.type == "cuda":
            model = model.half()
        model_dtype = next(model.parameters()).dtype

        with torch.inference_mode():
            for batch in tqdm(self._batched(pending, self.batch_size), desc="Test depth", leave=False):
                images = [item["lr_pil"] for item in batch]
                inputs = processor(images=images, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(device=self.device, dtype=model_dtype)
                outputs = model(pixel_values=pixel_values)
                depth = outputs.predicted_depth
                if depth.ndim == 3:
                    depth = depth.unsqueeze(1)
                depth = F.interpolate(depth.float(), size=self.target_size, mode="bicubic", align_corners=False)
                d_min = depth.amin(dim=(2, 3), keepdim=True)
                d_max = depth.amax(dim=(2, 3), keepdim=True)
                depth = (depth - d_min) / (d_max - d_min).clamp_min(1e-6)

                for item, dep in zip(batch, depth.cpu()):
                    out_path = self._cache_path("depth", item["cache_id"])
                    self._ensure_parent(out_path)
                    np.savez_compressed(out_path, depth=dep[0].numpy().astype(np.float16))

        del model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _prepare_mask(self, samples: list[dict]) -> None:
        pending = [s for s in samples if not self._cache_path("mask", s["cache_id"]).exists()]
        if not pending:
            return

        print(f"  Preparing mask cache for {len(pending)} test images…", flush=True)
        processor = AutoImageProcessor.from_pretrained(MASK_MODEL_ID)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(MASK_MODEL_ID).to(self.device).eval()
        if self.device.type == "cuda":
            model = model.half()
        model_dtype = next(model.parameters()).dtype

        with torch.inference_mode():
            for batch in tqdm(self._batched(pending, self.batch_size), desc="Test mask", leave=False):
                images = [item["lr_pil"] for item in batch]
                inputs = processor(images=images, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(device=self.device, dtype=model_dtype)
                outputs = model(pixel_values=pixel_values)
                target_sizes = [self.target_size for _ in batch]
                seg_maps = processor.post_process_semantic_segmentation(outputs, target_sizes=target_sizes)

                for item, seg in zip(batch, seg_maps):
                    out_path = self._cache_path("mask", item["cache_id"])
                    self._ensure_parent(out_path)
                    np.savez_compressed(out_path, mask=seg.cpu().numpy().astype(np.uint16))

        del model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def _build_test_condition_specs(cache_root: str | Path, active_conditions: list[str]) -> dict:
    cache_root = Path(cache_root)
    specs = {
        "lr": {"mode": "derived", "in_channels": 3},
        "dino": {
            "mode": "load" if "dino" in active_conditions else "off",
            "in_channels": CONDITION_SPECS["dino"]["in_channels"],
            "val_dir": str(cache_root / "dinov2"),
            "resize_to_target": False,
        },
        "depth": {
            "mode": "load" if "depth" in active_conditions else "off",
            "in_channels": 1,
            "val_dir": str(cache_root / "depth"),
            "resize_to_target": True,
            "cache_ext": ".npz",
        },
        "mask": {
            "mode": "load" if "mask" in active_conditions else "off",
            "in_channels": MASK_NUM_CLASSES,
            "val_dir": str(cache_root / "mask"),
            "resize_to_target": True,
            "cache_ext": ".npz",
        },
    }
    return specs


def _build_raw_condition_images(batch: dict, condition_manager: ConditionManager, active_conditions: list[str], device: torch.device) -> dict[str, torch.Tensor]:
    sample_batch = {
        "lr": torch.stack(batch["lr"], dim=0),
    }

    for idx, cache_id in enumerate(batch["cache_id"]):
        loaded = condition_manager.get_conditions(Path(f"{cache_id}.png"), batch["lr_pil"][idx])
        for name, tensor in loaded.items():
            sample_batch.setdefault(name, []).append(tensor)

    for name, values in list(sample_batch.items()):
        if isinstance(values, list):
            sample_batch[name] = torch.stack(values, dim=0)

    return batch_to_condition_images(sample_batch, active_conditions, device)


def _metric_bundle() -> dict:
    return {
        "psnr": PeakSignalNoiseRatio(data_range=1.0, sync_on_compute=False),
        "ssim": StructuralSimilarityIndexMeasure(data_range=1.0, sync_on_compute=False),
        "count": 0,
    }


@torch.no_grad()
def run_testset_inference(
    unet,
    dyncontrolnet,
    vae,
    tokenizer,
    text_encoder,
    device: torch.device,
    scaling: float,
    epoch: Optional[int],
    condition_types: list[str],
    use_text_condition: bool,
    ssc_compiler=None,
    use_raw_conditions_alongside_ssc: bool = False,
    test_root: str | Path = DEFAULT_TEST_ROOT,
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
    output_dir: str | Path | None = None,
    ddim_steps: int = VAL_DDIM_STEPS,
    batch_size: int = 4,
    prompt: str = "",
    folders: Optional[list[str]] = None,
) -> Optional[dict]:
    """Run SR inference on the benchmark folders under `test-images/`."""
    test_root = Path(test_root)
    if not test_root.exists():
        print(f"  Test-set inference skipped: {test_root} does not exist.", flush=True)
        return None

    dataset = FolderTestImageDataset(test_root, hr_size=HR_SIZE, lr_size=LR_SIZE, folders=folders)
    if len(dataset) == 0:
        print(f"  Test-set inference skipped: no images found under {test_root}.", flush=True)
        return None

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_test_samples,
    )

    out_root = Path(output_dir) if output_dir is not None else (
        Path(OUTPUT_DIR) / (f"epoch_{epoch + 1:03d}" if epoch is not None else "manual") / "testset_eval"
    )
    out_root.mkdir(parents=True, exist_ok=True)

    cache_builder = TestConditionCacheBuilder(cache_root=cache_root, device=device, target_size=(HR_SIZE, HR_SIZE))
    sample_list = [dataset[i] for i in range(len(dataset))]
    cache_builder.prepare(
        sample_list,
        condition_types,
        generate_captions=use_text_condition,
    )

    test_condition_specs = _build_test_condition_specs(cache_root, condition_types)
    condition_manager = ConditionManager(
        condition_specs=test_condition_specs,
        split="val",
        target_size=(HR_SIZE, HR_SIZE),
    )

    unet_unwrapped = unet.module if hasattr(unet, "module") else unet
    dcn_unwrapped = dyncontrolnet.module if hasattr(dyncontrolnet, "module") else dyncontrolnet
    ssc_unwrapped = ssc_compiler.module if hasattr(ssc_compiler, "module") else ssc_compiler
    unet_unwrapped.eval()
    dcn_unwrapped.eval()
    if ssc_unwrapped is not None:
        ssc_unwrapped.eval()

    scheduler = DDIMScheduler.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="scheduler")
    scheduler.set_timesteps(ddim_steps)

    overall = _metric_bundle()
    by_folder: dict[str, dict] = defaultdict(_metric_bundle)

    for batch in tqdm(loader, desc="Test-set inference", leave=False):
        hr_pix = torch.stack(batch["hr"], dim=0).to(device)
        B = hr_pix.size(0)
        if use_text_condition:
            generated_captions = [
                cache_builder.load_caption(cache_id, default="")
                for cache_id in batch["cache_id"]
            ]
            if prompt.strip():
                text_inputs = [
                    f"{prompt}. {caption}".strip(". ") if caption else prompt
                    for caption in generated_captions
                ]
            else:
                text_inputs = generated_captions
        else:
            text_inputs = [""] * B
        text_embeds = encode_text(text_inputs, tokenizer, text_encoder, device)
        raw_condition_images = _build_raw_condition_images(batch, condition_manager, condition_types, device)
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
        latents = torch.randn_like(lr_latents)

        for t in scheduler.timesteps:
            t_b = t.unsqueeze(0).expand(B).to(device)
            autocast_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if device.type == "cuda" else nullcontext()
            )
            with autocast_ctx:
                ctrl_out = dcn_unwrapped(
                    noisy_latents=latents,
                    timesteps=t_b,
                    encoder_hidden_states=text_embeds,
                    condition_images=control_condition_images,
                )
                noise_pred = unet_unwrapped(
                    latents.half() if device.type == "cuda" else latents,
                    t_b,
                    encoder_hidden_states=text_embeds.half() if device.type == "cuda" else text_embeds,
                    down_block_additional_residuals=ctrl_out["down_block_additional_residuals"],
                    mid_block_additional_residual=ctrl_out["mid_block_additional_residual"],
                ).sample
            latents = scheduler.step(noise_pred.float(), t, latents).prev_sample

        gen_pix = vae.decode(latents / scaling).sample
        gen_01 = torch.clamp((gen_pix + 1.0) / 2.0, 0, 1).cpu()
        hr_01 = torch.clamp((hr_pix + 1.0) / 2.0, 0, 1).cpu()
        lr_01 = torch.clamp((lr_pix + 1.0) / 2.0, 0, 1).cpu()
        lr_up = F.interpolate(lr_01, size=hr_01.shape[-2:], mode="bicubic", antialias=True)

        overall["psnr"].update(gen_01, hr_01)
        overall["ssim"].update(gen_01, hr_01)
        overall["count"] += B

        for i, folder in enumerate(batch["folder"]):
            by_folder[folder]["psnr"].update(gen_01[i:i + 1], hr_01[i:i + 1])
            by_folder[folder]["ssim"].update(gen_01[i:i + 1], hr_01[i:i + 1])
            by_folder[folder]["count"] += 1

            folder_dir = out_root / folder
            folder_dir.mkdir(parents=True, exist_ok=True)
            save_image(gen_01[i], folder_dir / f"{batch['stem'][i]}_sr.png")
            preview = torch.cat([lr_up[i], gen_01[i], hr_01[i]], dim=-1)
            save_image(preview, folder_dir / f"{batch['stem'][i]}_compare.png")

    epoch_label = "manual" if epoch is None else str(epoch + 1)
    summary_rows = []
    for folder in sorted(by_folder):
        psnr_val = by_folder[folder]["psnr"].compute().item()
        ssim_val = by_folder[folder]["ssim"].compute().item()
        summary_rows.append([epoch_label, folder, by_folder[folder]["count"], f"{psnr_val:.4f}", f"{ssim_val:.6f}"])

    overall_psnr = overall["psnr"].compute().item()
    overall_ssim = overall["ssim"].compute().item()
    summary_rows.append([epoch_label, "__overall__", overall["count"], f"{overall_psnr:.4f}", f"{overall_ssim:.6f}"])

    summary_file = out_root / "summary.csv"
    with summary_file.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "folder", "num_images", "psnr_db", "ssim"])
        writer.writerows(summary_rows)

    history_file = Path(OUTPUT_DIR) / "testset_metrics.csv"
    write_header = not history_file.exists()
    with history_file.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["epoch", "folder", "num_images", "psnr_db", "ssim"])
        writer.writerows(summary_rows)

    print(f"  Test-set results saved to {summary_file}", flush=True)
    for _, folder, n_images, psnr_db, ssim in summary_rows:
        print(f"    {folder:>12} | n={n_images:>3} | PSNR={psnr_db} dB | SSIM={ssim}", flush=True)

    unet_unwrapped.train()
    dcn_unwrapped.train()
    if ssc_unwrapped is not None:
        ssc_unwrapped.train()

    return {
        "summary_file": str(summary_file),
        "overall_psnr": overall_psnr,
        "overall_ssim": overall_ssim,
    }


def _find_latest_checkpoint_dir(output_dir: str | Path) -> Path:
    root = Path(output_dir)
    candidates = sorted(
        [p for p in root.glob("epoch_*") if p.is_dir()],
        key=lambda p: p.name,
    )
    if not candidates:
        raise FileNotFoundError(f"No checkpoint folders found under {root}")
    return candidates[-1]


def _build_runtime_models(device: torch.device, condition_types: list[str], use_text_condition: bool):
    vae = build_vae(device)
    scaling = vae.config.scaling_factor
    tokenizer, text_encoder = build_text_encoder(device)
    unet = build_unet(device)
    raw_condition_channels = condition_channel_map(CONDITION_SPECS)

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
        condition_types=( ["ssc"] if USE_SSC else [] ) + (condition_types if USE_RAW_CONDITIONS_ALONGSIDE_SSC else []),
        cond_in_channels=control_condition_channels,
        feat_channels=320,
        use_internal_ssc=False,
        use_text_condition=use_text_condition,
    ).to(device)

    unet.eval().requires_grad_(False)
    if device.type == "cuda":
        unet = unet.half()

    return unet, dyncontrolnet, vae, tokenizer, text_encoder, scaling, ssc_compiler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SR inference on test-images subfolders.")
    parser.add_argument("--checkpoint-dir", default=None, help="Checkpoint directory containing dyncontrolnet.pt and optional ssc_compiler.pt")
    parser.add_argument("--test-root", default=DEFAULT_TEST_ROOT, help="Root folder containing subset subfolders (default: %(default)s)")
    parser.add_argument("--cache-root", default=DEFAULT_CACHE_ROOT, help="Cache folder for LR-derived DINO/depth/mask features")
    parser.add_argument("--output-dir", default=None, help="Where to save SR images and summary.csv")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run inference on")
    parser.add_argument("--ddim-steps", type=int, default=VAL_DDIM_STEPS, help="DDIM steps per image (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=4, help="Inference batch size (default: %(default)s)")
    parser.add_argument("--prompt", default="", help="Optional shared prompt prefix; if omitted, BLIP captions from the LR images are used")
    parser.add_argument("--folders", nargs="+", default=None, help="Optional subset folders to evaluate, e.g. Set5 Set14")
    parser.add_argument("--no-text-condition", action="store_true", help="Disable caption/text conditioning during test inference")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else _find_latest_checkpoint_dir(OUTPUT_DIR)
    condition_types = [name for name, spec in CONDITION_SPECS.items() if spec.get("mode", "off") != "off"]
    use_text_condition = USE_TEXT_CONDITION and not args.no_text_condition

    unet, dyncontrolnet, vae, tokenizer, text_encoder, scaling, ssc_compiler = _build_runtime_models(
        device=device,
        condition_types=condition_types,
        use_text_condition=use_text_condition,
    )

    dcn_state = torch.load(checkpoint_dir / "dyncontrolnet.pt", map_location=device)
    dcn_load = dyncontrolnet.load_state_dict(dcn_state, strict=False)
    if dcn_load.missing_keys or dcn_load.unexpected_keys:
        print(
            "Checkpoint/model mismatch resolved with strict=False "
            f"(missing={len(dcn_load.missing_keys)}, unexpected={len(dcn_load.unexpected_keys)}).",
            flush=True,
        )

    if ssc_compiler is not None and (checkpoint_dir / "ssc_compiler.pt").exists():
        ssc_state = torch.load(checkpoint_dir / "ssc_compiler.pt", map_location=device)
        ssc_load = ssc_compiler.load_state_dict(ssc_state, strict=False)
        if ssc_load.missing_keys or ssc_load.unexpected_keys:
            print(
                "SSC checkpoint/model mismatch resolved with strict=False "
                f"(missing={len(ssc_load.missing_keys)}, unexpected={len(ssc_load.unexpected_keys)}).",
                flush=True,
            )

    print(f"Running test-set inference from checkpoint: {checkpoint_dir}", flush=True)
    run_testset_inference(
        unet=unet,
        dyncontrolnet=dyncontrolnet,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        device=device,
        scaling=scaling,
        epoch=None,
        condition_types=condition_types,
        use_text_condition=use_text_condition,
        ssc_compiler=ssc_compiler,
        use_raw_conditions_alongside_ssc=USE_RAW_CONDITIONS_ALONGSIDE_SSC,
        test_root=args.test_root,
        cache_root=args.cache_root,
        output_dir=args.output_dir,
        ddim_steps=args.ddim_steps,
        batch_size=args.batch_size,
        prompt=args.prompt,
        folders=args.folders,
    )


if __name__ == "__main__":
    main()
