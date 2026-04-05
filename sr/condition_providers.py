# sr/condition_providers.py — dynamic load/predict acquisition for optional conditions.
# Supports config-driven condition selection with three main modes:
#   - derived : produced directly in the dataset (e.g. LR image)
#   - load    : loaded from a directory of precomputed files
#   - predict : inferred on demand with a Hugging Face model and cached

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    Mask2FormerForUniversalSegmentation,
)


def active_condition_specs(condition_specs: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Return only the enabled condition specs."""
    return {
        name: spec
        for name, spec in condition_specs.items()
        if spec.get("mode", "off") != "off"
    }


def active_condition_names(condition_specs: Dict[str, Dict[str, Any]]) -> list[str]:
    return list(active_condition_specs(condition_specs).keys())


def condition_channel_map(condition_specs: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    return {
        name: int(spec.get("in_channels", 1))
        for name, spec in active_condition_specs(condition_specs).items()
    }


def any_predict_mode(condition_specs: Dict[str, Dict[str, Any]]) -> bool:
    return any(
        spec.get("mode", "off") == "predict"
        for spec in active_condition_specs(condition_specs).values()
    )


def batch_to_condition_images(
    batch: dict,
    active_conditions: list[str],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Collect the active visual conditions for the current batch."""
    condition_images: Dict[str, torch.Tensor] = {}
    for name in active_conditions:
        if name in batch:
            condition_images[name] = batch[name].to(device)
    return condition_images


class BaseConditionProvider:
    """Base helper for loading or predicting one condition modality."""

    def __init__(self, name: str, spec: Dict[str, Any], split: str) -> None:
        self.name = name
        self.mode = spec.get("mode", "off")
        self.in_channels = int(spec.get("in_channels", 1))
        self.root_dir = Path(spec[f"{split}_dir"]).expanduser() if spec.get(f"{split}_dir") else None
        self.resize_to_target = bool(spec.get("resize_to_target", True))
        self.target_size = spec.get("target_size")
        self.cache_ext = spec.get("cache_ext", ".npz")
        self.extensions = tuple(spec.get("extensions", [self.cache_ext, ".npz", ".npy", ".png", ".pt"]))
        self.model_id = spec.get("model_id")

    @property
    def is_discrete(self) -> bool:
        return False

    def requires_file(self) -> bool:
        return self.mode == "load"

    def _find_existing_path(self, stem: str) -> Optional[Path]:
        if self.root_dir is None:
            return None
        for ext in self.extensions:
            path = self.root_dir / f"{stem}{ext}"
            if path.exists():
                return path
        return None

    def _cache_path(self, stem: str) -> Optional[Path]:
        if self.root_dir is None:
            return None
        return self.root_dir / f"{stem}{self.cache_ext}"

    def has_cached(self, stem: str) -> bool:
        return self._find_existing_path(stem) is not None

    def _finalize_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        tensor = tensor.float()
        if self.resize_to_target and self.target_size is not None:
            target_hw = tuple(self.target_size)
            if tuple(tensor.shape[-2:]) != target_hw:
                tensor = tensor.unsqueeze(0)
                if self.is_discrete:
                    tensor = F.interpolate(tensor, size=target_hw, mode="nearest")
                else:
                    tensor = F.interpolate(
                        tensor, size=target_hw, mode="bilinear", align_corners=False
                    )
                tensor = tensor.squeeze(0)
        return tensor.contiguous()

    def get(self, image_path: Path, image: Image.Image) -> Optional[torch.Tensor]:
        if self.mode in {"off", "derived"}:
            return None

        path = self._find_existing_path(image_path.stem)
        if path is not None:
            tensor = self.load(path)
            return self._finalize_tensor(tensor)

        if self.mode != "predict":
            raise FileNotFoundError(
                f"Missing required condition '{self.name}' for {image_path.name}; "
                f"expected a cached file under {self.root_dir}."
            )

        tensor = self.predict(image)
        cache_path = self._cache_path(image_path.stem)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.save(cache_path, tensor)
        return self._finalize_tensor(tensor)

    def load(self, path: Path) -> torch.Tensor:
        raise NotImplementedError

    def predict(self, image: Image.Image) -> torch.Tensor:
        raise NotImplementedError

    def save(self, path: Path, tensor: torch.Tensor) -> None:
        np.savez_compressed(path, value=tensor.detach().cpu().numpy().astype(np.float16))


class GenericArrayProvider(BaseConditionProvider):
    """Load generic numeric conditions from .npz/.npy/.png/.pt files."""

    def load(self, path: Path) -> torch.Tensor:
        if path.suffix == ".npz":
            with np.load(path) as data:
                key = next(iter(data.files))
                arr = data[key]
        elif path.suffix == ".npy":
            arr = np.load(path)
        elif path.suffix == ".png":
            arr = np.asarray(Image.open(path), dtype=np.float32)
        elif path.suffix == ".pt":
            arr = torch.load(path, map_location="cpu")
            if isinstance(arr, dict):
                arr = next(iter(arr.values()))
            return arr.float()
        else:
            raise ValueError(f"Unsupported file type for condition '{self.name}': {path}")

        tensor = torch.from_numpy(np.asarray(arr))
        if tensor.ndim == 3 and tensor.shape[-1] == self.in_channels:
            tensor = tensor.permute(2, 0, 1)
        return tensor.float()

    def predict(self, image: Image.Image) -> torch.Tensor:
        raise NotImplementedError(
            f"Condition '{self.name}' is configured with mode='predict' but has no predictor."
        )


class DINOProvider(GenericArrayProvider):
    """Load precomputed DINOv2 patch tokens saved by the preprocessing script."""

    def __init__(self, name: str, spec: Dict[str, Any], split: str) -> None:
        spec = dict(spec)
        spec.setdefault("resize_to_target", False)  # keep compact spatial grid
        super().__init__(name, spec, split)

    def load(self, path: Path) -> torch.Tensor:
        if path.suffix == ".npz":
            with np.load(path) as data:
                if "patch_tokens" in data:
                    patch_tokens = data["patch_tokens"]
                elif "dino" in data:
                    patch_tokens = data["dino"]
                else:
                    key = next(iter(data.files))
                    patch_tokens = data[key]
        elif path.suffix == ".pt":
            obj = torch.load(path, map_location="cpu")
            if isinstance(obj, dict):
                patch_tokens = obj.get("patch_tokens", obj.get("dino"))
                if patch_tokens is None:
                    patch_tokens = next(iter(obj.values()))
                if isinstance(patch_tokens, torch.Tensor):
                    patch_tokens = patch_tokens.cpu().numpy()
            else:
                patch_tokens = obj.cpu().numpy()
        elif path.suffix == ".npy":
            patch_tokens = np.load(path)
        else:
            raise ValueError(f"Unsupported DINO feature file: {path}")

        patch_tokens = np.asarray(patch_tokens)
        if patch_tokens.ndim == 2:
            n_patches, channels = patch_tokens.shape
            side = int(math.isqrt(n_patches))
            if side * side != n_patches:
                raise ValueError(f"Expected square DINO grid, got {patch_tokens.shape} from {path}")
            tensor = torch.from_numpy(
                patch_tokens.reshape(side, side, channels)
            ).permute(2, 0, 1)
        elif patch_tokens.ndim == 3:
            tensor = torch.from_numpy(patch_tokens)
            if tensor.shape[0] != self.in_channels and tensor.shape[-1] == self.in_channels:
                tensor = tensor.permute(2, 0, 1)
        else:
            raise ValueError(f"Unexpected DINO tensor shape {patch_tokens.shape} in {path}")

        return tensor.float()

    def predict(self, image: Image.Image) -> torch.Tensor:
        raise NotImplementedError(
            "DINO features should be precomputed with scripts/precompute_dinov2_features.py and loaded from disk."
        )


class DepthAnythingV2Provider(BaseConditionProvider):
    """Load or predict depth maps with Depth Anything V2."""

    def __init__(self, name: str, spec: Dict[str, Any], split: str) -> None:
        super().__init__(name, spec, split)
        self.processor = None
        self.model = None

    def _ensure_model(self) -> None:
        if self.processor is not None and self.model is not None:
            return
        if not self.model_id:
            raise ValueError("Depth provider requires a Hugging Face model_id in the condition spec.")
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        self.model.eval()

    def load(self, path: Path) -> torch.Tensor:
        if path.suffix == ".npz":
            with np.load(path) as data:
                arr = data.get("depth")
                if arr is None:
                    key = next(iter(data.files))
                    arr = data[key]
        elif path.suffix == ".npy":
            arr = np.load(path)
        elif path.suffix == ".png":
            arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        elif path.suffix == ".pt":
            obj = torch.load(path, map_location="cpu")
            if isinstance(obj, dict):
                obj = obj.get("depth", next(iter(obj.values())))
            return obj.float()
        else:
            raise ValueError(f"Unsupported depth file: {path}")

        return torch.from_numpy(np.asarray(arr)).float().unsqueeze(0)

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> torch.Tensor:
        self._ensure_model()
        inputs = self.processor(images=image, return_tensors="pt")
        outputs = self.model(**inputs)
        depth = outputs.predicted_depth
        if depth.ndim == 4:
            depth = depth[:, 0]
        depth = depth[0].float().cpu()
        depth = depth - depth.min()
        depth = depth / depth.max().clamp_min(1e-6)
        return depth.unsqueeze(0)

    def save(self, path: Path, tensor: torch.Tensor) -> None:
        np.savez_compressed(path, depth=tensor.squeeze(0).cpu().numpy().astype(np.float16))


class Mask2FormerProvider(BaseConditionProvider):
    """Load or predict semantic segmentation masks with Mask2Former."""

    def __init__(self, name: str, spec: Dict[str, Any], split: str) -> None:
        super().__init__(name, spec, split)
        self.processor = None
        self.model = None

    @property
    def is_discrete(self) -> bool:
        return True

    def _ensure_model(self) -> None:
        if self.processor is not None and self.model is not None:
            return
        if not self.model_id:
            raise ValueError("Mask provider requires a Hugging Face model_id in the condition spec.")
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(self.model_id)
        self.model.eval()

    def _label_map_to_one_hot(self, label_map: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        if not isinstance(label_map, torch.Tensor):
            # Cached semantic maps are often saved as uint16; convert to a
            # PyTorch-supported integer dtype before creating the tensor.
            label_map = torch.from_numpy(np.asarray(label_map, dtype=np.int64))
        else:
            label_map = label_map.to(dtype=torch.long)
        ignore = label_map < 0
        label_map = label_map.clamp(min=0, max=self.in_channels - 1)
        one_hot = F.one_hot(label_map, num_classes=self.in_channels).permute(2, 0, 1).float()
        if ignore.any():
            one_hot[:, ignore] = 0
        return one_hot

    def load(self, path: Path) -> torch.Tensor:
        if path.suffix == ".npz":
            with np.load(path) as data:
                if "mask" in data:
                    arr = data["mask"]
                elif "segmentation" in data:
                    arr = data["segmentation"]
                else:
                    key = next(iter(data.files))
                    arr = data[key]
        elif path.suffix == ".png":
            arr = np.asarray(Image.open(path), dtype=np.int64)
        elif path.suffix == ".npy":
            arr = np.load(path)
        elif path.suffix == ".pt":
            obj = torch.load(path, map_location="cpu")
            if isinstance(obj, dict):
                obj = obj.get("mask", obj.get("segmentation", next(iter(obj.values()))))
            if isinstance(obj, torch.Tensor) and obj.ndim == 3:
                return obj.float()
            arr = obj.cpu().numpy() if isinstance(obj, torch.Tensor) else np.asarray(obj)
        else:
            raise ValueError(f"Unsupported mask file: {path}")

        arr = np.asarray(arr)
        if arr.ndim == 3 and arr.shape[0] == self.in_channels:
            return torch.from_numpy(arr).float()
        if arr.ndim == 3 and arr.shape[-1] == self.in_channels:
            return torch.from_numpy(arr).permute(2, 0, 1).float()
        return self._label_map_to_one_hot(arr)

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> torch.Tensor:
        self._ensure_model()
        inputs = self.processor(images=image, return_tensors="pt")
        outputs = self.model(**inputs)
        label_map = self.processor.post_process_semantic_segmentation(
            outputs, target_sizes=[image.size[::-1]]
        )[0].cpu()
        return self._label_map_to_one_hot(label_map)

    def save(self, path: Path, tensor: torch.Tensor) -> None:
        label_map = tensor.argmax(dim=0).cpu().numpy().astype(np.uint16)
        np.savez_compressed(path, mask=label_map)


class ConditionManager:
    """Owns the configured providers for a given split and sample size."""

    def __init__(
        self,
        condition_specs: Optional[Dict[str, Dict[str, Any]]],
        split: str,
        target_size: tuple[int, int],
    ) -> None:
        self.condition_specs = active_condition_specs(condition_specs or {})
        self.providers: Dict[str, BaseConditionProvider] = {}

        for name, spec in self.condition_specs.items():
            if spec.get("mode", "off") == "derived":
                continue

            spec = dict(spec)
            if "target_size" not in spec:
                spec["target_size"] = target_size

            if name == "dino":
                provider: BaseConditionProvider = DINOProvider(name, spec, split)
            elif name == "depth":
                provider = DepthAnythingV2Provider(name, spec, split)
            elif name == "mask":
                provider = Mask2FormerProvider(name, spec, split)
            else:
                provider = GenericArrayProvider(name, spec, split)
            self.providers[name] = provider

    def required_files_present(self, image_path: Path) -> bool:
        for provider in self.providers.values():
            if provider.requires_file() and not provider.has_cached(image_path.stem):
                return False
        return True

    def get_conditions(self, image_path: Path, image: Image.Image) -> Dict[str, torch.Tensor]:
        conditions: Dict[str, torch.Tensor] = {}
        for name, provider in self.providers.items():
            tensor = provider.get(image_path, image)
            if tensor is not None:
                conditions[name] = tensor
        return conditions
