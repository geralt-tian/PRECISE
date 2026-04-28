#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from approx_sensitivity_common import ensure_dir, load_json, set_global_seed, write_json
from gs_task_common import build_engine, load_subject_entries
from plaintext_approx_runtime import (
    _MASK_SENTINEL_THRESHOLD,
    _approx_softmax_ode,
    _approx_softmax_reciprocal,
    _approx_softmax_rk2,
)


Q16_SCALE = 65536.0


@dataclass
class ULPStats:
    name: str
    calls: int = 0
    numel: int = 0
    ulp_sum: int = 0
    ulp_max: int = 0
    row_count: int = 0
    row_argmax_mismatch: int = 0
    row_max_ulp_values: List[float] = field(default_factory=list)

    def update(self, reference: torch.Tensor, current: torch.Tensor, dim: int) -> None:
        ref_q16 = torch.round(reference * Q16_SCALE).to(torch.int64)
        cur_q16 = torch.round(current * Q16_SCALE).to(torch.int64)
        ulp = (cur_q16 - ref_q16).abs()
        self.calls += 1
        self.numel += int(ulp.numel())
        self.ulp_sum += int(ulp.sum().item())
        self.ulp_max = max(self.ulp_max, int(ulp.max().item()))
        axis = dim if dim >= 0 else ulp.dim() + dim
        row_view = ulp.movedim(axis, -1).reshape(-1, ulp.shape[axis]).to(torch.float32)
        self.row_count += int(row_view.shape[0])
        self.row_max_ulp_values.extend(row_view.max(dim=-1).values.cpu().tolist())
        ref_argmax = ref_q16.argmax(dim=dim)
        cur_argmax = cur_q16.argmax(dim=dim)
        self.row_argmax_mismatch += int((ref_argmax != cur_argmax).sum().item())

    def to_dict(self) -> Dict[str, object]:
        row_max = np.asarray(self.row_max_ulp_values, dtype=np.float64) if self.row_max_ulp_values else np.asarray([], dtype=np.float64)
        return {
            "calls": int(self.calls),
            "numel": int(self.numel),
            "mean_ulp": 0.0 if self.numel == 0 else float(self.ulp_sum / self.numel),
            "max_ulp": int(self.ulp_max),
            "row_count": int(self.row_count),
            "row_argmax_mismatch_rate": 0.0 if self.row_count == 0 else float(self.row_argmax_mismatch / self.row_count),
            "row_max_ulp_p90": 0.0 if row_max.size == 0 else float(np.percentile(row_max, 90)),
            "row_max_ulp_p99": 0.0 if row_max.size == 0 else float(np.percentile(row_max, 99)),
        }


class SoftmaxVariantAnalyzer:
    def __init__(self, rk2_iter: int, clip_upper: float, clip_lower: float, variants: List[str]):
        self.rk2_iter = int(rk2_iter)
        self.clip_upper = float(clip_upper)
        self.clip_lower = float(clip_lower)
        self.variants = list(variants)
        self.method_stats: Dict[str, ULPStats] = {
            "reciprocal": ULPStats("reciprocal"),
            "ode_16": ULPStats("ode_16"),
            "ode_32": ULPStats("ode_32"),
        }
        for variant in self.variants:
            self.method_stats[f"rk2_{variant}"] = ULPStats(f"rk2_{variant}")

    def consume(self, logits: torch.Tensor, dim: int) -> None:
        current = logits.detach().float()
        if dim < 0:
            dim = current.dim() + dim
        valid_mask = (current > _MASK_SENTINEL_THRESHOLD).to(dtype=current.dtype)
        if torch.all(valid_mask > 0):
            masked_logits = current
        else:
            masked_logits = torch.where(valid_mask > 0, current, torch.full_like(current, _MASK_SENTINEL_THRESHOLD))

        ideal = torch.softmax(masked_logits, dim=dim)
        self.method_stats["reciprocal"].update(ideal, _approx_softmax_reciprocal(masked_logits, dim=dim), dim=dim)
        self.method_stats["ode_16"].update(ideal, _approx_softmax_ode(masked_logits, dim=dim, iter_num=16), dim=dim)
        self.method_stats["ode_32"].update(ideal, _approx_softmax_ode(masked_logits, dim=dim, iter_num=32), dim=dim)
        for variant in self.variants:
            approx = _approx_softmax_rk2(
                masked_logits,
                dim=dim,
                iter_num=self.rk2_iter,
                clip_upper=self.clip_upper,
                clip_lower=self.clip_lower,
                public_shift=0.0,
                apply_max_shift=False,
                variant=variant,
            )
            self.method_stats[f"rk2_{variant}"].update(ideal, approx, dim=dim)

    def build_summary(self) -> Dict[str, object]:
        return {"methods": {k: v.to_dict() for k, v in self.method_stats.items()}}


@contextmanager
def capture_softmax_inputs(analyzer: SoftmaxVariantAnalyzer) -> Iterator[None]:
    originals: Dict[str, object] = {
        "F.softmax": F.softmax,
        "Tensor.softmax": torch.Tensor.softmax,
        "F.scaled_dot_product_attention": F.scaled_dot_product_attention,
    }

    def _tensor_softmax(self: torch.Tensor, dim=None, dtype=None):
        if dim is None:
            raise ValueError("softmax requires an explicit dim for analysis")
        current = self.to(dtype) if dtype is not None else self
        analyzer.consume(current, dim)
        return originals["Tensor.softmax"](self, dim, dtype=dtype)

    def _manual_sdpa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: Optional[float] = None,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        del enable_gqa
        scale_factor = (1.0 / (query.size(-1) ** 0.5)) if scale is None else scale
        attn_scores = torch.matmul(query, key.transpose(-2, -1)) * scale_factor
        if is_causal:
            l, s = query.size(-2), key.size(-2)
            causal_mask = torch.ones((l, s), device=query.device, dtype=torch.bool).tril()
            attn_scores = attn_scores.masked_fill(~causal_mask, float("-inf"))
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_scores = attn_scores.masked_fill(~attn_mask, float("-inf"))
            else:
                attn_scores = attn_scores + attn_mask.to(dtype=attn_scores.dtype)
        analyzer.consume(attn_scores, dim=-1)
        attn_probs = originals["Tensor.softmax"](attn_scores, -1, None)
        if dropout_p and dropout_p > 0:
            attn_probs = torch.dropout(attn_probs, dropout_p, train=True)
        return torch.matmul(attn_probs, value)

    torch.Tensor.softmax = _tensor_softmax
    F.scaled_dot_product_attention = _manual_sdpa
    try:
        yield
    finally:
        F.softmax = originals["F.softmax"]
        torch.Tensor.softmax = originals["Tensor.softmax"]
        F.scaled_dot_product_attention = originals["F.scaled_dot_product_attention"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--rk2_iter", type=int, default=32)
    parser.add_argument("--clip_upper", type=float, default=12.0)
    parser.add_argument("--clip_lower", type=float, default=-8.0)
    parser.add_argument("--variants", type=str, nargs="+", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    manifest = load_json(args.manifest)
    set_global_seed(args.seed)
    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    analyzer = SoftmaxVariantAnalyzer(
        rk2_iter=args.rk2_iter,
        clip_upper=args.clip_upper,
        clip_lower=args.clip_lower,
        variants=args.variants,
    )
    subject_entries = load_subject_entries(manifest)
    with capture_softmax_inputs(analyzer):
        engine = build_engine(device)
        for entry in subject_entries:
            engine.predict_from_image(str(entry["input_image"]))
    summary = {
        "task_id": str(manifest["task_id"]),
        "seed": int(args.seed),
        "device": str(device),
        "subject_count": len(subject_entries),
        "subjects": [str(item["subject_id"]) for item in subject_entries],
        "rk2_iter": int(args.rk2_iter),
        "clip_upper": float(args.clip_upper),
        "clip_lower": float(args.clip_lower),
        "variants": list(args.variants),
        **analyzer.build_summary(),
    }
    write_json(output_dir / "summary.json", summary)
    rows = []
    for method, stats in sorted(summary["methods"].items()):
        rows.append(
            {
                "method": method,
                "mean_ulp": stats["mean_ulp"],
                "max_ulp": stats["max_ulp"],
                "row_argmax_mismatch_rate": stats["row_argmax_mismatch_rate"],
                "row_max_ulp_p90": stats["row_max_ulp_p90"],
                "row_max_ulp_p99": stats["row_max_ulp_p99"],
            }
        )
    with open(output_dir / "rk2_sweep_q16.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output_dir / "rk2_sweep_q16.json", {"rows": rows})


if __name__ == "__main__":
    main()
