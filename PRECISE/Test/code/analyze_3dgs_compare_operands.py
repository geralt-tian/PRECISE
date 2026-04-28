#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from analyze_plaintext_comparison_ranges import (
    REPO_ROOT,
    RangeAccumulator,
    build_face_app,
    build_image_transform,
    classify_component,
    collect_image_paths,
    load_decoder,
    load_dino_checkpoint,
    load_encoder,
    module_sort_key,
    prepare_inputs,
    render_markdown_table,
    resolve_device,
)


COMPARE_LABELS = {
    "gelu_x_minus_tau": "GELU x - tau",
    "gelu_x_plus_tau": "GELU x + tau",
    "softmax_logits_minus_upper": "Softmax logits - upper",
    "softmax_lower_minus_logits": "Softmax lower - logits",
}

COMPARE_SITE_MANIFEST = [
    {
        "label": "gelu_x_minus_tau",
        "origin": "RK8 GELU threshold compare",
        "detail": "Records the exact operand `x - tau` for every GELU module under the plaintext FastAvatar path.",
    },
    {
        "label": "gelu_x_plus_tau",
        "origin": "RK8 GELU threshold compare",
        "detail": "Records the exact operand `x + tau` for every GELU module under the plaintext FastAvatar path.",
    },
    {
        "label": "softmax_logits_minus_upper",
        "origin": "RK2 Softmax upper clipping compare",
        "detail": "Records the exact operand `logits - upper` at attention softmax call sites.",
    },
    {
        "label": "softmax_lower_minus_logits",
        "origin": "RK2 Softmax lower clipping compare",
        "detail": "Records the exact operand `lower - logits` at attention softmax call sites.",
    },
]


class ExactCompareCollector:
    def __init__(self, precision_bits: int):
        self.precision_bits = precision_bits
        self.current_image_path: Optional[str] = None
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.hook_counts = {label: 0 for label in COMPARE_LABELS}
        self.global_stats = {
            site: RangeAccumulator(module_name=f"{site}::global", component="global", precision_bits=precision_bits)
            for site in COMPARE_LABELS
        }
        self.module_stats: Dict[str, Dict[str, RangeAccumulator]] = {
            site: {} for site in COMPARE_LABELS
        }

    def set_current_image(self, image_path: str) -> None:
        self.current_image_path = image_path

    def _get_module_accumulator(self, site: str, module_name: str) -> RangeAccumulator:
        if module_name not in self.module_stats[site]:
            self.module_stats[site][module_name] = RangeAccumulator(
                module_name=module_name,
                component=classify_component(module_name),
                precision_bits=self.precision_bits,
            )
        return self.module_stats[site][module_name]

    def record(self, site: str, module_name: str, tensor: torch.Tensor) -> None:
        if self.current_image_path is None:
            raise RuntimeError("current_image_path must be set before running inference")
        component = classify_component(module_name)
        self.global_stats[site].update(
            tensor,
            self.current_image_path,
            module_name_override=module_name,
            component_override=component,
        )
        self._get_module_accumulator(site, module_name).update(tensor, self.current_image_path)

    def _gelu_prehook(self, module_name: str, tau: float):
        def hook_fn(_module: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
            if not inputs:
                return
            x = inputs[0]
            self.record("gelu_x_minus_tau", module_name, x - tau)
            self.record("gelu_x_plus_tau", module_name, x + tau)

        return hook_fn

    def _attention_hook(self, module_name: str, upper: float, lower: float):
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
                self.record("softmax_logits_minus_upper", module_name, logits - upper)
                self.record("softmax_lower_minus_logits", module_name, lower - logits)
        return hook_fn

    def register_model_hooks(self, model: nn.Module, root_name: str, tau: float, upper: float, lower: float) -> None:
        for name, module in model.named_modules():
            full_name = root_name if not name else f"{root_name}.{name}"
            if isinstance(module, nn.GELU):
                self.handles.append(module.register_forward_pre_hook(self._gelu_prehook(full_name, tau)))
                self.hook_counts["gelu_x_minus_tau"] += 1
                self.hook_counts["gelu_x_plus_tau"] += 1
            if hasattr(module, "qkv") and hasattr(module, "num_heads"):
                self.handles.append(module.register_forward_hook(self._attention_hook(full_name, upper, lower)))
                self.hook_counts["softmax_logits_minus_upper"] += 1
                self.hook_counts["softmax_lower_minus_logits"] += 1

    def remove_hooks(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def build_report(self, top_k: int) -> Dict[str, object]:
        module_summary = {}
        top_modules = {}
        all_modules = []

        for site, stats_by_module in self.module_stats.items():
            items = sorted((acc.to_dict() for acc in stats_by_module.values()), key=module_sort_key)
            module_summary[site] = items
            top_modules[site] = items[:top_k]
            for item in items:
                combined = dict(item)
                combined["site"] = site
                combined["site_label"] = COMPARE_LABELS[site]
                all_modules.append(combined)

        worst_overall_modules = sorted(all_modules, key=module_sort_key)[:top_k]

        return {
            "precision_bits": self.precision_bits,
            "compare_labels": COMPARE_LABELS,
            "hook_counts": dict(self.hook_counts),
            "global_summary": {site: acc.to_dict() for site, acc in self.global_stats.items()},
            "module_summary": module_summary,
            "top_modules": top_modules,
            "worst_overall_modules": worst_overall_modules,
        }


def _format_signed_range(item: Dict[str, object], prefix: str) -> str:
    lower = item[f"{prefix}_min"]
    upper = item[f"{prefix}_max"]
    absmax = item[f"{prefix}_absmax"]
    if lower is None or upper is None:
        return "n/a"
    return f"[{lower}, {upper}] (absmax={absmax})"


def _build_markdown_report(report: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("# 3DGS Compare Operand Report")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append("- This report records the exact compare operands aligned with the proof target configuration.")
    lines.append(f"- Softmax method: `{report['compare_config']['softmax_method']}`")
    lines.append(f"- GELU method: `{report['compare_config']['gelu_method']}`")
    lines.append(f"- Precision bits: `{report['precision_bits']}`")
    lines.append(f"- RK8 tau: `{report['compare_config']['gelu_rk8_tau']}`")
    lines.append(
        f"- RK2 clip bounds: lower=`{report['compare_config']['softmax_rk2_lower']}`, upper=`{report['compare_config']['softmax_rk2_upper']}`"
    )
    lines.append("")

    lines.append("## Compare Site Manifest")
    lines.append("")
    for item in report["compare_site_manifest"]:
        lines.append(f"- `{item['label']}` from `{item['origin']}`")
        lines.append(f"  {item['detail']}")
    lines.append("")

    lines.append("## Global Summary")
    lines.append("")
    header = [
        "Compare site",
        "Count",
        "Float range",
        "Encoded range",
        "Encoded absmax",
        "Int32 safe",
        "Overflow count",
        "Worst module",
        "Worst image",
    ]
    rows = [header, ["---"] * len(header)]
    for site in COMPARE_LABELS:
        item = report["global_summary"][site]
        worst = item["worst_location"] or {}
        rows.append(
            [
                COMPARE_LABELS[site],
                item["count"],
                _format_signed_range(item, "float"),
                _format_signed_range(item, "encoded"),
                item["encoded_absmax"],
                item["int32_safe"],
                item["overflow_count"],
                worst.get("module_name", "n/a"),
                Path(worst["image_path"]).name if worst.get("image_path") else "n/a",
            ]
        )
    lines.extend(render_markdown_table(rows))
    lines.append("")

    lines.append("## Top Modules by Compare Site")
    lines.append("")
    for site in COMPARE_LABELS:
        lines.append(f"### {COMPARE_LABELS[site]}")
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
            "Worst encoded value",
        ]
        rows = [header, ["---"] * len(header)]
        for rank, item in enumerate(report["top_modules"][site], start=1):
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
                    worst.get("encoded_value", "n/a"),
                ]
            )
        lines.extend(render_markdown_table(rows))
        lines.append("")

    lines.append("## Conclusion")
    lines.append("")
    overall_safe = all(report["global_summary"][site]["int32_safe"] for site in COMPARE_LABELS)
    worst_site = max(COMPARE_LABELS, key=lambda site: report["global_summary"][site]["encoded_absmax"])
    worst_item = report["global_summary"][worst_site]
    lines.append(
        f"- Largest encoded compare operand is `{COMPARE_LABELS[worst_site]}` with absmax `{worst_item['encoded_absmax']}`."
    )
    if overall_safe:
        lines.append("- All recorded compare operands remain within signed int32 range for the analyzed dataset.")
    else:
        lines.append("- Not all recorded compare operands are int32-safe; the proof precondition is not experimentally validated.")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze exact RK2/RK8 compare operands for FastAvatar 3DGS.")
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
    )
    parser.add_argument(
        "--decoder-path",
        type=Path,
        default=REPO_ROOT / "FastAvatar" / "pretrained_weights" / "decoder_neutral_flame.pth",
    )
    parser.add_argument(
        "--dino-path",
        type=Path,
        default=REPO_ROOT / "FastAvatar" / "pretrained_weights" / "dino_encoder.pth",
    )
    parser.add_argument(
        "--ply-path",
        type=Path,
        default=REPO_ROOT / "FastAvatar" / "pretrained_weights" / "averaged_model.ply",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "PRECISE" / "Test" / "results" / "compare32_compare_operands",
    )
    parser.add_argument("--precision-bits", type=int, default=16)
    parser.add_argument("--tau", type=float, default=2.8)
    parser.add_argument("--upper", type=float, default=12.0)
    parser.add_argument("--lower", type=float, default=-4.0)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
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

    collector = ExactCompareCollector(precision_bits=args.precision_bits)
    collector.register_model_hooks(encoder_model, "encoder", tau=args.tau, upper=args.upper, lower=args.lower)
    collector.register_model_hooks(decoder_model, "decoder", tau=args.tau, upper=args.upper, lower=args.lower)
    collector.register_model_hooks(dino_model, "dino", tau=args.tau, upper=args.upper, lower=args.lower)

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

                w_vector = encoder_model(embedding)
                _dino_output = dino_model(dino_image)
                _decoder_output = decoder_model(w_vector, step=0)
                processed_images += 1
                print(f"[{index}/{len(image_paths)}] processed {image_path}", flush=True)
    finally:
        collector.remove_hooks()

    finished_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"

    report = collector.build_report(top_k=args.top_k)
    report["compare_config"] = {
        "precision_bits": args.precision_bits,
        "gelu_method": "rk8",
        "gelu_rk8_tau": args.tau,
        "softmax_method": "rk2",
        "softmax_rk2_upper": args.upper,
        "softmax_rk2_lower": args.lower,
    }
    report["compare_site_manifest"] = COMPARE_SITE_MANIFEST
    report["config"] = {
        "data_root": str(args.data_root),
        "encoder_path": str(args.encoder_path),
        "decoder_path": str(args.decoder_path),
        "dino_path": str(args.dino_path),
        "ply_path": str(args.ply_path),
        "output_dir": str(args.output_dir),
        "top_k": args.top_k,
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
    report["overall"] = {
        site: {
            "encoded_absmax": report["global_summary"][site]["encoded_absmax"],
            "int32_safe": report["global_summary"][site]["int32_safe"],
            "overflow_count": report["global_summary"][site]["overflow_count"],
        }
        for site in COMPARE_LABELS
    }

    json_path = args.output_dir / "compare_operand_report.json"
    markdown_path = args.output_dir / "compare_operand_report.md"

    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    markdown_path.write_text(_build_markdown_report(report), encoding="utf-8")

    print(f"JSON report written to {json_path}")
    print(f"Markdown summary written to {markdown_path}")


if __name__ == "__main__":
    main()
