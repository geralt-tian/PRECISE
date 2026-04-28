#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


REPO_ROOT = Path(__file__).resolve().parents[3]

def _resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else REPO_ROOT / path


def load_image_entries(manifest: Dict[str, object]) -> List[Dict[str, object]]:
    entries: List[Dict[str, object]] = []
    images = manifest["images"]
    for index, item in enumerate(images):
        if isinstance(item, dict):
            image_path = str(_resolve_repo_path(str(item["image_path"])))
            label = int(item["label"])
        else:
            image_path = str(_resolve_repo_path(str(item)))
            label = int(manifest["labels"][index])
        entries.append(
            {
                "sample_id": f"sample_{index:05d}",
                "source_index": index,
                "image_path": image_path,
                "label": label,
            }
        )
    return entries


def load_vit_model_and_processor(manifest: Dict[str, object], device: torch.device):
    model_name_or_path = str(manifest["model_name_or_path"])
    processor = AutoImageProcessor.from_pretrained(model_name_or_path)
    model = AutoModelForImageClassification.from_pretrained(model_name_or_path).to(device)
    model.eval()
    return model, processor


def prepare_image_inputs(
    processor,
    image_path: str,
    *,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    image = Image.open(Path(image_path)).convert("RGB")
    encoded = processor(images=image, return_tensors="pt")
    return {key: value.to(device) for key, value in encoded.items()}
