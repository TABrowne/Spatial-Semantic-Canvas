"""
scripts/precompute_dinov2_features.py — Extract DINOv2 features for all
COCO 2017 train and val images and save them as .pt files.

Each `.npz` file contains two compressed arrays:
    - `cls_token`:    [768] float16
    - `patch_tokens`: [N_patches, 768] float16   (16×16 grid = 256)

Output directories mirror the image directories:
    datasets/train2017_dinov2/000000000009.npz
    datasets/val2017_dinov2/000000000009.npz

Usage
-----
    # single GPU (default)
    python scripts/precompute_dinov2_features.py

    # explicit GPU
    python scripts/precompute_dinov2_features.py --device cuda:1

    # use dinov2-large instead of dinov2-base
    python scripts/precompute_dinov2_features.py --model facebook/dinov2-large
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

# ---------------------------------------------------------------------------
# Paths (relative to workspace root; script is run from workspace root)
# ---------------------------------------------------------------------------
SPLITS = {
    "train": {
        "image_dir": Path("datasets/train2017"),
        "out_dir":   Path("datasets/train2017_dinov2"),
    },
    "val": {
        "image_dir": Path("datasets/val2017"),
        "out_dir":   Path("datasets/val2017_dinov2"),
    },
}

DEFAULT_MODEL = "facebook/dinov2-base"
BATCH_SIZE = 64
NUM_WORKERS = 8


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class ImageFolderFlat(Dataset):
    """Flat directory of JPEG images; returns (tensor, stem) pairs."""

    def __init__(self, image_dir: Path, processor: AutoImageProcessor):
        self.paths = sorted(image_dir.glob("*.jpg"))
        self.processor = processor

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        img  = Image.open(path).convert("RGB")
        pixel_values = self.processor(images=img, return_tensors="pt").pixel_values[0]
        return pixel_values, path.stem


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model",  default=DEFAULT_MODEL,
                   help="HuggingFace model ID for DINOv2 (default: %(default)s)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="Device to run inference on (default: cuda if available)")
    p.add_argument("--batch",  type=int, default=BATCH_SIZE,
                   help="Inference batch size (default: %(default)s)")
    p.add_argument("--workers", type=int, default=NUM_WORKERS,
                   help="DataLoader num_workers (default: %(default)s)")
    p.add_argument("--splits", nargs="+", choices=["train", "val"],
                   default=["train", "val"],
                   help="Which splits to process (default: train val)")
    return p.parse_args()


def extract_split(
    split_name: str,
    image_dir: Path,
    out_dir: Path,
    processor: AutoImageProcessor,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = ImageFolderFlat(image_dir, processor)

    # Skip images whose compressed output already exists (allows resuming interrupted runs)
    already_done = {p.stem for p in out_dir.glob("*.npz")}
    pending_indices = [
        i for i, p in enumerate(dataset.paths) if p.stem not in already_done
    ]
    if not pending_indices:
        print(f"[{split_name}] All {len(dataset):,} images already processed. Skipping.")
        return

    print(f"[{split_name}] {len(pending_indices):,} / {len(dataset):,} images to process.")

    subset = torch.utils.data.Subset(dataset, pending_indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=(num_workers > 0),
    )

    model.eval()
    with torch.no_grad():
        for pixel_values, stems in tqdm(loader, desc=split_name):
            pixel_values = pixel_values.to(device)
            outputs = model(pixel_values=pixel_values)

            # last_hidden_state: [B, 1 + N_patches, hidden_dim]
            # Position 0 is the [CLS] token; the rest are patch tokens.
            # .clone() is critical: slices of a batch tensor share the full
            # batch storage, so without it torch.save would write ~batch_size×
            # the actual data into each file.
            # Cast to fp16 explicitly — halves file size with negligible loss.
            hidden = outputs.last_hidden_state.half().cpu()
            cls_tokens   = hidden[:, 0, :].clone()    # [B, D]     fp16
            patch_tokens = hidden[:, 1:, :].clone()   # [B, N, D]  fp16

            for i, stem in enumerate(stems):
                np.savez_compressed(
                    out_dir / f"{stem}.npz",
                    cls_token=cls_tokens[i].numpy(),
                    patch_tokens=patch_tokens[i].numpy(),
                )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    print(f"Loading processor and model: {args.model}")
    processor = AutoImageProcessor.from_pretrained(args.model)
    model     = AutoModel.from_pretrained(args.model).to(device)

    # Run inference in fp16 on GPU for speed.
    if device.type == "cuda":
        model = model.half()

    for split_name in args.splits:
        cfg = SPLITS[split_name]
        extract_split(
            split_name=split_name,
            image_dir=cfg["image_dir"],
            out_dir=cfg["out_dir"],
            processor=processor,
            model=model,
            device=device,
            batch_size=args.batch,
            num_workers=args.workers,
        )

    print("Done.")


if __name__ == "__main__":
    main()
