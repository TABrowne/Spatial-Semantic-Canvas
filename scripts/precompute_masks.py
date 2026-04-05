"""
scripts/precompute_masks.py — Precompute semantic segmentation masks for all
COCO 2017 train and val images using Mask2Former from Hugging Face.

Each output is a compressed `.npz` file containing:
    - `mask`: [H, W] uint16 semantic label map

Output directories:
    datasets/train2017_masks/000000000009.npz
    datasets/val2017_masks/000000000009.npz

Usage
-----
    python scripts/precompute_masks.py
    python scripts/precompute_masks.py --device cuda:1
    python scripts/precompute_masks.py --model facebook/mask2former-swin-base-coco-panoptic
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation


SPLITS = {
    "train": {
        "image_dir": Path("datasets/train2017"),
        "out_dir":   Path("datasets/train2017_masks"),
    },
    "val": {
        "image_dir": Path("datasets/val2017"),
        "out_dir":   Path("datasets/val2017_masks"),
    },
}

DEFAULT_MODEL = "facebook/mask2former-swin-base-coco-panoptic"
BATCH_SIZE = 8
NUM_WORKERS = 8


class ImageFolderFlat(Dataset):
    """Flat directory of JPEG images; returns (PIL image, stem, size)."""

    def __init__(self, image_dir: Path):
        self.paths = sorted(image_dir.glob("*.jpg"))

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        img  = Image.open(path).convert("RGB")
        return img, path.stem, img.size[::-1]  # target_sizes expect (H, W)


def collate_pil(batch):
    images, stems, sizes = zip(*batch)
    return list(images), list(stems), list(sizes)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="HuggingFace model ID for segmentation (default: %(default)s)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="Device to run inference on (default: cuda if available)")
    p.add_argument("--batch", type=int, default=BATCH_SIZE,
                   help="Inference batch size (default: %(default)s)")
    p.add_argument("--workers", type=int, default=NUM_WORKERS,
                   help="DataLoader num_workers (default: %(default)s)")
    p.add_argument("--splits", nargs="+", choices=["train", "val"],
                   default=["train", "val"],
                   help="Which splits to process (default: train val)")
    return p.parse_args()


@torch.inference_mode()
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

    dataset = ImageFolderFlat(image_dir)
    already_done = {p.stem for p in out_dir.glob("*.npz")}
    pending = [i for i, p in enumerate(dataset.paths) if p.stem not in already_done]

    if not pending:
        print(f"[{split_name}] All {len(dataset):,} images already processed. Skipping.")
        return

    print(f"[{split_name}] {len(pending):,} / {len(dataset):,} images to process.")

    subset = torch.utils.data.Subset(dataset, pending)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_pil,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=(num_workers > 0),
    )

    model.eval()
    model_dtype = next(model.parameters()).dtype
    for images, stems, sizes in tqdm(loader, desc=split_name):
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=model_dtype)

        outputs = model(pixel_values=pixel_values)
        seg_maps = processor.post_process_semantic_segmentation(outputs, target_sizes=sizes)

        for stem, seg in zip(stems, seg_maps):
            np.savez_compressed(
                out_dir / f"{stem}.npz",
                mask=seg.cpu().numpy().astype(np.uint16),
            )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    print(f"Loading processor and model: {args.model}")
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(args.model).to(device)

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
