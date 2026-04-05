# sr/dataset.py — COCO image super-resolution dataset with caption conditioning.
# Swap this file out to use a different dataset or degradation model.

import json
import random
from pathlib import Path
from typing import Optional

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms as T

from .condition_providers import ConditionManager
from .config import HR_SIZE, LR_SIZE


class COCOSRDataset(Dataset):
    """COCO images with captions plus a dynamic set of optional conditions.

    Always returns:
      "hr"      : [3, H, H]  float32 ∈ [-1, 1]
      "lr"      : [3, H, H]  float32 ∈ [-1, 1]  (bicubic-upsampled LR)
      "caption" : str

    Depending on `condition_specs`, it may also return keys such as:
      "dino"    : [768, 16, 16]
      "depth"   : [1, H, W]
      "mask"    : [C, H, W]
    """

    def __init__(
        self,
        image_dir: str,
        annot_file: str,
        condition_specs: Optional[dict] = None,
        split: str = "train",
        hr_size: int = HR_SIZE,
        lr_size: int = LR_SIZE,
        max_images: Optional[int] = None,
    ) -> None:
        self.condition_manager = ConditionManager(
            condition_specs=condition_specs,
            split=split,
            target_size=(hr_size, hr_size),
        )

        # Load caption annotations
        with open(annot_file) as f:
            data = json.load(f)

        # Build image_id → filename map
        id_to_file = {img["id"]: img["file_name"] for img in data["images"]}

        # Build image_id → [captions] map
        id_to_caps: dict[int, list[str]] = {}
        for ann in data["annotations"]:
            id_to_caps.setdefault(ann["image_id"], []).append(ann["caption"])

        # Build the final list of usable samples.
        # For conditions in mode='load', keep only images that already have the
        # corresponding cached files on disk. Conditions in mode='predict' will
        # be generated and cached on first access.
        image_dir_path = Path(image_dir)
        entries = []
        for img_id, caps in id_to_caps.items():
            fname = id_to_file.get(img_id)
            if fname is None:
                continue
            fpath = image_dir_path / fname
            if not fpath.exists():
                continue
            if not self.condition_manager.required_files_present(fpath):
                continue
            entries.append((fpath, caps))

        entries.sort(key=lambda x: x[0])  # deterministic order
        if max_images is not None:
            entries = entries[:max_images]
        self.entries = entries

        self.hr_transform = transforms.Compose([
            transforms.Resize((hr_size, hr_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        self.lr_transform = transforms.Compose([
            transforms.Resize((lr_size, lr_size)),
            transforms.Resize(
                (hr_size, hr_size),
                interpolation=T.InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict:
        fpath, caps = self.entries[index]
        img = Image.open(fpath).convert("RGB")
        caption = random.choice(caps)  # random caption for training augmentation

        sample = {
            "hr":      self.hr_transform(img),
            "lr":      self.lr_transform(img),
            "caption": caption,
        }
        sample.update(self.condition_manager.get_conditions(fpath, img))
        return sample
