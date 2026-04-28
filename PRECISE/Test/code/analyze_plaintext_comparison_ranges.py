#!/usr/bin/env python3

"""
Analyze plaintext proxy inputs for MPC comparison operators.

This script runs the FastAvatar plaintext inference path and records the
activation ranges that proxy the encrypted comparison protocol inputs:
  - ReLU inputs
  - GELU inputs
  - DINO attention logits before softmax

The analysis uses the repo's bundled 64 images under FastAvatar/data and
reports both float ranges and SHAFT-compatible fixed-point encodings using:

    encoded = (x * 2^precision_bits).long()

Outputs:
  - JSON report for machine consumption
  - Markdown summary for quick review
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from insightface.app import FaceAnalysis
from PIL import Image
from torchvision import transforms


REPO_ROOT = Path(__file__).resolve().parents[3]
FASTAVATAR_SCRIPTS = REPO_ROOT / "FastAvatar" / "scripts"
if str(FASTAVATAR_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(FASTAVATAR_SCRIPTS))

from model import CondGaussianSplatting, ViewInvariantEncoder, create_model  # noqa: E402


INT32_LIMIT = 2**31
FAMILY_LABELS = {
    "relu": "ReLU",
    "gelu": "GELU",
    "softmax_logits": "Softmax-logits",
}


def encode_fixed_point(tensor: torch.Tensor, precision_bits: int) -> torch.Tensor:
    scale = 2**precision_bits
    return (tensor * scale).long()


def classify_component(module_name: str) -> str:
    if module_name.startswith("encoder."):
        return "view_invariant_encoder"
    if module_name.startswith("decoder."):
        return "decoder"
    if module_name.startswith("dino.dino."):
        return "dino_backbone"
    if module_name.startswith("dino.points_projector."):
        return "points_projector"
    if module_name.startswith("dino.pose_projector."):
        return "pose_projector"
    if module_name.startswith("dino."):
        return "dino_encoder"
    return "unknown"


def module_sort_key(item: Dict[str, object]) -> Tuple[int, str]:
    encoded_absmax = int(item["encoded_absmax"])
    return (-encoded_absmax, str(item["module_name"]))


@dataclass
class WorstLocation:
    image_path: Optional[str] = None
    module_name: Optional[str] = None
    component: Optional[str] = None
    float_value: Optional[float] = None
    encoded_value: Optional[int] = None

    def to_dict(self) -> Optional[Dict[str, object]]:
        if self.image_path is None:
            return None
        return {
            "image_path": self.image_path,
            "module_name": self.module_name,
            "component": self.component,
            "float_value": self.float_value,
            "encoded_value": self.encoded_value,
        }


class RangeAccumulator:
    def __init__(self, module_name: str, component: str, precision_bits: int):
        self.module_name = module_name
        self.component = component
        self.precision_bits = precision_bits
        self.count = 0
        self.tensor_count = 0
        self.float_min = math.inf
        self.float_max = -math.inf
        self.float_absmax = 0.0
        self.encoded_min = math.inf
        self.encoded_max = -math.inf
        self.encoded_absmax = 0
        self.int32_safe = True
        self.overflow_count = 0
        self.nan_count = 0
        self.inf_count = 0
        self.worst_location = WorstLocation()

    def update(
        self,
        tensor: torch.Tensor,
        image_path: str,
        module_name_override: Optional[str] = None,
        component_override: Optional[str] = None,
    ) -> None:
        flat = tensor.detach().reshape(-1)
        if flat.numel() == 0:
            return

        finite_mask = torch.isfinite(flat)
        non_finite = flat[~finite_mask]
        if non_finite.numel():
            self.nan_count += int(torch.isnan(non_finite).sum().item())
            self.inf_count += int(torch.isinf(non_finite).sum().item())

        finite = flat[finite_mask]
        if finite.numel() == 0:
            self.tensor_count += 1
            return

        encoded = encode_fixed_point(finite, self.precision_bits)

        self.tensor_count += 1
        self.count += int(finite.numel())

        current_float_min = float(finite.min().item())
        current_float_max = float(finite.max().item())
        current_float_absmax = float(finite.abs().max().item())

        current_encoded_min = int(encoded.min().item())
        current_encoded_max = int(encoded.max().item())
        encoded_abs = encoded.abs()
        current_encoded_absmax = int(encoded_abs.max().item())

        previous_encoded_absmax = self.encoded_absmax

        self.float_min = min(self.float_min, current_float_min)
        self.float_max = max(self.float_max, current_float_max)
        self.float_absmax = max(self.float_absmax, current_float_absmax)
        self.encoded_min = min(self.encoded_min, current_encoded_min)
        self.encoded_max = max(self.encoded_max, current_encoded_max)
        self.encoded_absmax = max(self.encoded_absmax, current_encoded_absmax)

        overflow_mask = encoded_abs >= INT32_LIMIT
        overflow_count = int(overflow_mask.sum().item())
        self.overflow_count += overflow_count
        if overflow_count:
            self.int32_safe = False

        if current_encoded_absmax >= previous_encoded_absmax:
            worst_index = int(encoded_abs.argmax().item())
            self.worst_location = WorstLocation(
                image_path=image_path,
                module_name=module_name_override or self.module_name,
                component=component_override or self.component,
                float_value=float(finite[worst_index].item()),
                encoded_value=int(encoded[worst_index].item()),
            )

    def to_dict(self) -> Dict[str, object]:
        if self.count == 0:
            float_min = None
            float_max = None
            encoded_min = None
            encoded_max = None
        else:
            float_min = self.float_min
            float_max = self.float_max
            encoded_min = int(self.encoded_min)
            encoded_max = int(self.encoded_max)

        return {
            "module_name": self.module_name,
            "component": self.component,
            "precision_bits": self.precision_bits,
            "count": self.count,
            "tensor_count": self.tensor_count,
            "float_min": float_min,
            "float_max": float_max,
            "float_absmax": self.float_absmax,
            "encoded_min": encoded_min,
            "encoded_max": encoded_max,
            "encoded_absmax": int(self.encoded_absmax),
            "int32_safe": self.int32_safe,
            "overflow_count": self.overflow_count,
            "nan_count": self.nan_count,
            "inf_count": self.inf_count,
            "worst_location": self.worst_location.to_dict(),
        }


class ComparisonRangeCollector:
    def __init__(self, precision_bits: int):
        self.precision_bits = precision_bits
        self.current_image_path: Optional[str] = None
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.hook_counts = defaultdict(int)
        self.global_stats = {
            family: RangeAccumulator(
                module_name=f"{family}::global",
                component="global",
                precision_bits=precision_bits,
            )
            for family in FAMILY_LABELS
        }
        self.module_stats: Dict[str, Dict[str, RangeAccumulator]] = {
            family: {} for family in FAMILY_LABELS
        }

    def set_current_image(self, image_path: str) -> None:
        self.current_image_path = image_path

    def _get_module_accumulator(self, family: str, module_name: str) -> RangeAccumulator:
        if module_name not in self.module_stats[family]:
            self.module_stats[family][module_name] = RangeAccumulator(
                module_name=module_name,
                component=classify_component(module_name),
                precision_bits=self.precision_bits,
            )
        return self.module_stats[family][module_name]

    def _record(self, family: str, module_name: str, tensor: torch.Tensor) -> None:
        if self.current_image_path is None:
            raise RuntimeError("current_image_path must be set before running inference")
        component = classify_component(module_name)
        self.global_stats[family].update(
            tensor,
            self.current_image_path,
            module_name_override=module_name,
            component_override=component,
        )
        self._get_module_accumulator(family, module_name).update(tensor, self.current_image_path)

    def _activation_prehook(self, family: str, module_name: str):
        def hook_fn(_module: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
            if not inputs:
                return
            self._record(family, module_name, inputs[0])

        return hook_fn

    def _attention_hook(self, module_name: str):
        def hook_fn(module: nn.Module, inputs: Tuple[torch.Tensor, ...], _output: object) -> None:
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
                self._record("softmax_logits", module_name, logits)

        return hook_fn

    def register_model_hooks(self, model: nn.Module, root_name: str) -> None:
        for name, module in model.named_modules():
            full_name = root_name if not name else f"{root_name}.{name}"
            if isinstance(module, nn.ReLU):
                self.handles.append(
                    module.register_forward_pre_hook(self._activation_prehook("relu", full_name))
                )
                self.hook_counts["relu"] += 1
            if isinstance(module, nn.GELU):
                self.handles.append(
                    module.register_forward_pre_hook(self._activation_prehook("gelu", full_name))
                )
                self.hook_counts["gelu"] += 1
            if hasattr(module, "qkv") and hasattr(module, "num_heads"):
                self.handles.append(module.register_forward_hook(self._attention_hook(full_name)))
                self.hook_counts["softmax_logits"] += 1

    def remove_hooks(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def build_report(self, top_k: int) -> Dict[str, object]:
        module_summary = {}
        for family, stats_by_module in self.module_stats.items():
            sorted_modules = sorted(
                (acc.to_dict() for acc in stats_by_module.values()),
                key=module_sort_key,
            )
            module_summary[family] = sorted_modules

        global_summary = {
            family: accumulator.to_dict() for family, accumulator in self.global_stats.items()
        }

        top_modules = {}
        for family, items in module_summary.items():
            top_modules[family] = items[:top_k]

        all_modules = []
        for family, items in module_summary.items():
            for item in items:
                combined = dict(item)
                combined["family"] = family
                combined["family_label"] = FAMILY_LABELS[family]
                all_modules.append(combined)

        worst_overall = sorted(all_modules, key=module_sort_key)[:top_k]

        return {
            "precision_bits": self.precision_bits,
            "int32_signed_limit": {
                "min": -INT32_LIMIT,
                "max": INT32_LIMIT - 1,
            },
            "hook_counts": dict(self.hook_counts),
            "global_summary": global_summary,
            "module_summary": module_summary,
            "top_modules": top_modules,
            "worst_overall_modules": worst_overall,
        }


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def infer_dino_config_from_checkpoint(model_state: Dict[str, torch.Tensor]) -> Dict[str, object]:
    feat_dim = int(model_state["encoder.dino.cls_token"].shape[-1])
    dino_model = {
        384: "dinov2_vits14",
        768: "dinov2_vitb14",
        1024: "dinov2_vitl14",
        1536: "dinov2_vitg14",
    }[feat_dim]

    point_weight_keys = [
        key
        for key in model_state
        if key.startswith("encoder.points_projector.") and key.endswith(".weight")
    ]
    num_layers = (len(point_weight_keys) - 1) // 2
    hidden_dim = int(model_state["encoder.points_projector.0.weight"].shape[0])

    pose_weight_pattern = re.compile(r"encoder\.pose_projector\.(\d+)\.weight$")
    pose_weight_indices = []
    for key in model_state:
        match = pose_weight_pattern.match(key)
        if match:
            pose_weight_indices.append(int(match.group(1)))
    last_pose_weight_index = max(pose_weight_indices)
    pose_out_dim = int(model_state[f"encoder.pose_projector.{last_pose_weight_index}.weight"].shape[0])
    use_rotation_6d = pose_out_dim == 9

    if "encoder.learn_mean_shape" in model_state:
        max_points = int(model_state["encoder.learn_mean_shape"].shape[0])
        predict_point_residuals = True
    elif "encoder.mean_shape" in model_state:
        max_points = int(model_state["encoder.mean_shape"].shape[0])
        predict_point_residuals = True
    else:
        last_point_weight_index = max(int(key.split(".")[2]) for key in point_weight_keys)
        max_points = int(
            model_state[f"encoder.points_projector.{last_point_weight_index}.weight"].shape[0] // 3
        )
        predict_point_residuals = False

    return {
        "dino_model": dino_model,
        "max_points": max_points,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": 0.0,
        "freeze_dino": False,
        "use_rotation_6d": use_rotation_6d,
        "predict_point_residuals": predict_point_residuals,
        "points_weight": 1.0,
        "rotation_weight": 1.0,
        "translation_weight": 1.0,
    }


def load_encoder(checkpoint_path: Path, device: torch.device) -> ViewInvariantEncoder:
    model = ViewInvariantEncoder(device=str(device)).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_dict"])
    model.eval()
    return model


def load_decoder(checkpoint_path: Path, ply_path: Path, device: torch.device) -> CondGaussianSplatting:
    model = CondGaussianSplatting(ply_path=str(ply_path)).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_dict"])
    model.eval()
    return model


def load_dino_checkpoint(checkpoint_path: Path, device: torch.device) -> Tuple[nn.Module, Dict[str, object]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = infer_dino_config_from_checkpoint(checkpoint["model_state_dict"])
    model = create_model(**config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    if config["predict_point_residuals"] and "encoder.mean_shape" in checkpoint["model_state_dict"]:
        mean_shape = checkpoint["model_state_dict"]["encoder.mean_shape"].detach().clone()
        model.encoder.mean_shape = mean_shape.to(device)

    return model.encoder, config


def build_image_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def build_face_app(device: torch.device) -> FaceAnalysis:
    face_app = FaceAnalysis(name="buffalo_l")
    ctx_id = 0 if device.type == "cuda" else -1
    face_app.prepare(ctx_id=ctx_id)
    return face_app


def collect_image_paths(data_root: Path, max_images: Optional[int]) -> List[Path]:
    subject_ids = ["128", "306", "369", "422"]
    image_paths: List[Path] = []
    for subject_id in subject_ids:
        image_dir = data_root / subject_id / "images"
        image_paths.extend(sorted(image_dir.glob("*.png")))
    if max_images is not None:
        image_paths = image_paths[:max_images]
    return image_paths


def prepare_inputs(
    image_path: Path,
    face_app: FaceAnalysis,
    image_transform: transforms.Compose,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bgr_image = cv2.imread(str(image_path))
    if bgr_image is None:
        raise ValueError(f"failed to read image: {image_path}")

    faces = face_app.get(bgr_image)
    if len(faces) == 0:
        raise ValueError(f"no face detected: {image_path}")

    embedding = torch.from_numpy(faces[0].embedding).float().unsqueeze(0).to(device)
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_image).convert("RGB")
    dino_image = image_transform(pil_image).unsqueeze(0).to(device)
    return embedding, dino_image


def render_markdown_table(rows: Iterable[List[object]]) -> List[str]:
    rendered = []
    for row in rows:
        rendered.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return rendered


def format_signed_range(item: Dict[str, object], prefix: str) -> str:
    lower = item[f"{prefix}_min"]
    upper = item[f"{prefix}_max"]
    absmax = item[f"{prefix}_absmax"]
    if lower is None or upper is None:
        return "n/a"
    return f"[{lower}, {upper}] (absmax={absmax})"


def build_markdown_report(report: Dict[str, object], args: argparse.Namespace) -> str:
    lines: List[str] = []
    timestamp = report["runtime"]["finished_at"]
    lines.append("# Plaintext Comparison Range Report")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append(
        "This report uses the PyTorch baseline proxy to estimate MPC comparison inputs in the FastAvatar plaintext inference path."
    )
    lines.append("")
    lines.append(f"- Generated at: `{timestamp}`")
    lines.append(f"- Device: `{report['runtime']['device']}`")
    lines.append(f"- Precision bits: `{report['precision_bits']}`")
    lines.append(f"- Images requested: `{report['dataset']['requested_images']}`")
    lines.append(f"- Images processed: `{report['dataset']['processed_images']}`")
    lines.append(f"- Images skipped: `{report['dataset']['skipped_images']}`")
    lines.append("")
    lines.append("## Global Summary")
    lines.append("")
    header = [
        "Operator",
        "Count",
        "Float range",
        "Encoded range",
        "Int32 safe",
        "Overflow count",
        "Worst module",
        "Worst image",
    ]
    rows = [header, ["---"] * len(header)]
    for family in ("relu", "gelu", "softmax_logits"):
        item = report["global_summary"][family]
        worst = item["worst_location"] or {}
        rows.append(
            [
                FAMILY_LABELS[family],
                item["count"],
                format_signed_range(item, "float"),
                format_signed_range(item, "encoded"),
                item["int32_safe"],
                item["overflow_count"],
                worst.get("module_name", "n/a"),
                Path(worst["image_path"]).name if worst.get("image_path") else "n/a",
            ]
        )
    lines.extend(render_markdown_table(rows))
    lines.append("")

    widest_family = max(
        ("relu", "gelu", "softmax_logits"),
        key=lambda family: report["global_summary"][family]["encoded_absmax"],
    )
    widest_item = report["global_summary"][widest_family]
    widest_worst = widest_item["worst_location"] or {}
    lines.append("## Key Conclusions")
    lines.append("")
    lines.append(
        f"- Largest encoded proxy input: `{FAMILY_LABELS[widest_family]}` with absmax `{widest_item['encoded_absmax']}`."
    )
    lines.append(
        f"- Worst module: `{widest_worst.get('module_name', 'n/a')}` on `{Path(widest_worst['image_path']).name if widest_worst.get('image_path') else 'n/a'}`."
    )
    lines.append(
        f"- Overall 32-bit safety: `{all(report['global_summary'][family]['int32_safe'] for family in FAMILY_LABELS)}` under the selected proxy definition."
    )
    lines.append("")

    lines.append("## Top Modules")
    lines.append("")
    for family in ("relu", "gelu", "softmax_logits"):
        lines.append(f"### {FAMILY_LABELS[family]}")
        lines.append("")
        header = [
            "Rank",
            "Module",
            "Component",
            "Encoded absmax",
            "Float absmax",
            "Int32 safe",
            "Overflow count",
            "Worst image",
        ]
        rows = [header, ["---"] * len(header)]
        for rank, item in enumerate(report["top_modules"][family], start=1):
            worst = item["worst_location"] or {}
            rows.append(
                [
                    rank,
                    item["module_name"],
                    item["component"],
                    item["encoded_absmax"],
                    item["float_absmax"],
                    item["int32_safe"],
                    item["overflow_count"],
                    Path(worst["image_path"]).name if worst.get("image_path") else "n/a",
                ]
            )
        lines.extend(render_markdown_table(rows))
        lines.append("")

    if report["dataset"]["skipped"]:
        lines.append("## Skipped Images")
        lines.append("")
        for skipped in report["dataset"]["skipped"]:
            lines.append(f"- `{skipped['image_path']}`: {skipped['reason']}")
        lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- GELU values are plaintext GELU inputs from the PyTorch baseline, not the RK8 threshold-comparison internal scalar."
    )
    lines.append(
        "- Softmax values are DINO attention logits before softmax, not the SHAFT RK2 clipping intermediate."
    )
    lines.append(
        f"- Fixed-point encoding follows `(x * 2^{report['precision_bits']}).long()` truncation, matching the current SHAFT encoder semantics."
    )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "FastAvatar" / "data",
        help="Root directory containing FastAvatar subject folders.",
    )
    parser.add_argument(
        "--encoder-path",
        type=Path,
        default=REPO_ROOT / "FastAvatar" / "pretrained_weights" / "encoder_neutral_flame.pth",
        help="Path to encoder checkpoint.",
    )
    parser.add_argument(
        "--decoder-path",
        type=Path,
        default=REPO_ROOT / "FastAvatar" / "pretrained_weights" / "decoder_neutral_flame.pth",
        help="Path to decoder checkpoint.",
    )
    parser.add_argument(
        "--dino-path",
        type=Path,
        default=REPO_ROOT / "FastAvatar" / "pretrained_weights" / "dino_encoder.pth",
        help="Path to DINO checkpoint.",
    )
    parser.add_argument(
        "--ply-path",
        type=Path,
        default=REPO_ROOT / "FastAvatar" / "pretrained_weights" / "averaged_model.ply",
        help="Path to the base Gaussian PLY file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "PRECISE" / "Test" / "results" / "plaintext_comparison_ranges",
        help="Directory for JSON and Markdown outputs.",
    )
    parser.add_argument(
        "--precision-bits",
        type=int,
        default=16,
        help="Fixed-point precision bits.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on the number of images processed.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of worst modules to include in summaries.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Execution device.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = collect_image_paths(args.data_root, args.max_images)
    if not image_paths:
        raise ValueError(f"no images found under {args.data_root}")

    started_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"

    face_app = build_face_app(device)
    image_transform = build_image_transform()
    encoder_model = load_encoder(args.encoder_path, device)
    decoder_model = load_decoder(args.decoder_path, args.ply_path, device)
    dino_model, dino_config = load_dino_checkpoint(args.dino_path, device)

    collector = ComparisonRangeCollector(precision_bits=args.precision_bits)
    collector.register_model_hooks(encoder_model, "encoder")
    collector.register_model_hooks(decoder_model, "decoder")
    collector.register_model_hooks(dino_model, "dino")

    skipped = []
    processed_images = 0

    try:
        with torch.no_grad():
            for index, image_path in enumerate(image_paths, start=1):
                collector.set_current_image(str(image_path))
                try:
                    embedding, dino_image = prepare_inputs(
                        image_path=image_path,
                        face_app=face_app,
                        image_transform=image_transform,
                        device=device,
                    )
                except Exception as exc:
                    skipped.append({"image_path": str(image_path), "reason": str(exc)})
                    continue

                _w_vector = encoder_model(embedding)
                _dino_output = dino_model(dino_image)
                _decoder_output = decoder_model(_w_vector, step=0)
                processed_images += 1

                print(f"[{index}/{len(image_paths)}] processed {image_path}")
    finally:
        collector.remove_hooks()

    finished_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"

    report = collector.build_report(top_k=args.top_k)
    report["config"] = {
        "data_root": str(args.data_root),
        "encoder_path": str(args.encoder_path),
        "decoder_path": str(args.decoder_path),
        "dino_path": str(args.dino_path),
        "ply_path": str(args.ply_path),
        "output_dir": str(args.output_dir),
        "top_k": args.top_k,
        "precision_bits": args.precision_bits,
        "max_images": args.max_images,
        "device_arg": args.device,
    }
    report["dataset"] = {
        "requested_images": len(image_paths),
        "processed_images": processed_images,
        "skipped_images": len(skipped),
        "image_paths": [str(path) for path in image_paths],
        "skipped": skipped,
    }
    report["runtime"] = {
        "device": str(device),
        "started_at": started_at,
        "finished_at": finished_at,
    }
    report["dino_checkpoint_config"] = dino_config

    json_path = args.output_dir / "plaintext_comparison_range_report.json"
    markdown_path = args.output_dir / "plaintext_comparison_range_report.md"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    markdown = build_markdown_report(report, args)
    markdown_path.write_text(markdown, encoding="utf-8")

    print(f"JSON report written to {json_path}")
    print(f"Markdown summary written to {markdown_path}")


if __name__ == "__main__":
    main()
