#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
FASTAVATAR_SCRIPTS = REPO_ROOT / "FastAvatar" / "scripts"
if str(FASTAVATAR_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(FASTAVATAR_SCRIPTS))

from compare_all_views import (
    compute_metrics,
    load_gt_image,
    load_ply_to_splats,
    render_splats,
)

from inference_feedforward_no_guidance import FeedforwardInferenceEngine  # noqa: E402


DEFAULT_ENCODER_CHECKPOINT = str(REPO_ROOT / "FastAvatar" / "pretrained_weights" / "encoder_neutral_flame.pth")
DEFAULT_DECODER_CHECKPOINT = str(REPO_ROOT / "FastAvatar" / "pretrained_weights" / "decoder_neutral_flame.pth")
DEFAULT_DINO_CHECKPOINT = str(REPO_ROOT / "FastAvatar" / "pretrained_weights" / "dino_encoder.pth")


@contextmanager
def pushd(path: Path):
    previous = Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(previous)


class DinoPlaintextCollector:
    def __init__(self, callback):
        self.callback = callback
        self.handles = []

    def attach(self, dino_backbone: nn.Module) -> None:
        for _, module in dino_backbone.named_modules():
            class_name = module.__class__.__name__.lower()
            if "gelu" in class_name:
                self.handles.append(module.register_forward_hook(self._gelu_hook))
            if hasattr(module, "qkv") and hasattr(module, "num_heads"):
                self.handles.append(module.register_forward_hook(self._attention_hook))

    def _gelu_hook(self, _module: nn.Module, _inputs, output) -> None:
        if isinstance(output, torch.Tensor):
            self.callback("gelu", output)

    def _attention_hook(self, module: nn.Module, inputs, _output) -> None:
        if not inputs:
            return
        with torch.no_grad():
            x = inputs[0]
            batch_size, num_tokens, channels = x.shape
            num_heads = module.num_heads
            head_dim = channels // num_heads
            scale = head_dim ** -0.5
            qkv = module.qkv(x).reshape(batch_size, num_tokens, 3, num_heads, head_dim)
            q, k, _v = qkv.unbind(2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            logits = (q @ k.transpose(-2, -1)) * scale
            probs = F.softmax(logits, dim=-1)
            self.callback("softmax", probs)

    def clear(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


def load_subject_entries(manifest: Dict[str, object]) -> List[Dict[str, object]]:
    data_root = Path(manifest["data_root"])
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    entries = []
    for item in manifest["subjects"]:
        item = dict(item)
        subject_root = data_root / item["subject_id"]
        entries.append(
            {
                "subject_id": item["subject_id"],
                "subject_root": subject_root,
                "input_image": subject_root / item["input_image"],
                "transforms": subject_root / item["transforms"],
            }
        )
    return entries


def save_tensor_image(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = torch.clamp(tensor, 0, 1).detach().cpu().numpy()
    if image.ndim == 3:
        image = (image * 255).astype(np.uint8)
    Image.fromarray(image).save(path)


def evaluate_render_metrics(
    current_ply: Path,
    subject_root: Path,
    *,
    reference_ply: Path | None = None,
    qualitative_dir: Path | None = None,
) -> Dict[str, object]:
    with open(subject_root / "transforms.json", "r", encoding="utf-8") as handle:
        transforms = json.load(handle)

    current_splats = load_ply_to_splats(str(current_ply))
    reference_splats = load_ply_to_splats(str(reference_ply)) if reference_ply is not None else None

    per_view: List[Dict[str, object]] = []
    front_saved = False

    for frame in transforms["frames"]:
        image_name = Path(frame["file_path"]).name
        gt_image = load_gt_image(str(subject_root / "images" / image_name))
        transform_matrix = np.asarray(frame["transform_matrix"], dtype=np.float32)
        width = int(frame["w"])
        height = int(frame["h"])
        fx = float(frame["fl_x"])
        fy = float(frame["fl_y"])
        cx = float(frame["cx"])
        cy = float(frame["cy"])

        rendered_current = render_splats(current_splats, transform_matrix, width, height, fx, fy, cx, cy)
        current_vs_gt = compute_metrics(rendered_current, gt_image)

        reference_vs_gt = None
        current_vs_reference = None
        rendered_reference = None
        if reference_splats is not None:
            rendered_reference = render_splats(reference_splats, transform_matrix, width, height, fx, fy, cx, cy)
            reference_vs_gt = compute_metrics(rendered_reference, gt_image)
            current_vs_reference = compute_metrics(rendered_current, rendered_reference)

        if qualitative_dir is not None and not front_saved and image_name == "00000_00.png":
            qualitative_dir.mkdir(parents=True, exist_ok=True)
            save_tensor_image(gt_image, qualitative_dir / "front_gt.png")
            save_tensor_image(rendered_current, qualitative_dir / "front_current.png")
            if rendered_reference is not None:
                save_tensor_image(rendered_reference, qualitative_dir / "front_reference.png")
            front_saved = True

        per_view.append(
            {
                "image_name": image_name,
                "psnr_vs_gt": float(current_vs_gt["psnr"]),
                "ssim_vs_gt": float(current_vs_gt["ssim"]),
                "psnr_vs_P0": None if current_vs_reference is None else float(current_vs_reference["psnr"]),
                "ssim_vs_P0": None if current_vs_reference is None else float(current_vs_reference["ssim"]),
                "reference_psnr_vs_gt": None if reference_vs_gt is None else float(reference_vs_gt["psnr"]),
                "reference_ssim_vs_gt": None if reference_vs_gt is None else float(reference_vs_gt["ssim"]),
            }
        )

    def _mean(values: Iterable[float | None]) -> float:
        filtered = [float(value) for value in values if value is not None]
        return float(sum(filtered) / len(filtered)) if filtered else 0.0

    return {
        "num_views": len(per_view),
        "views": per_view,
        "avg_psnr_vs_gt": _mean(item["psnr_vs_gt"] for item in per_view),
        "avg_ssim_vs_gt": _mean(item["ssim_vs_gt"] for item in per_view),
        "avg_psnr_vs_P0": _mean(item["psnr_vs_P0"] for item in per_view),
        "avg_ssim_vs_P0": _mean(item["ssim_vs_P0"] for item in per_view),
        "avg_reference_psnr_vs_gt": _mean(item["reference_psnr_vs_gt"] for item in per_view),
        "avg_reference_ssim_vs_gt": _mean(item["reference_ssim_vs_gt"] for item in per_view),
    }


def build_engine(device: str) -> FeedforwardInferenceEngine:
    with pushd(REPO_ROOT / "FastAvatar"):
        return FeedforwardInferenceEngine(
            encoder_path=DEFAULT_ENCODER_CHECKPOINT,
            decoder_path=DEFAULT_DECODER_CHECKPOINT,
            dino_path=DEFAULT_DINO_CHECKPOINT,
            device=device,
        )
