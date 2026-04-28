#!/usr/bin/env python3

from __future__ import annotations

import argparse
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
    nonzero_ref_count: int = 0
    nonzero_ref_to_zero_count: int = 0
    row_max_ulp_values: List[float] = field(default_factory=list)
    row_mean_ulp_values: List[float] = field(default_factory=list)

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
        self.row_mean_ulp_values.extend(row_view.mean(dim=-1).cpu().tolist())

        ref_argmax = ref_q16.argmax(dim=dim)
        cur_argmax = cur_q16.argmax(dim=dim)
        self.row_argmax_mismatch += int((ref_argmax != cur_argmax).sum().item())

        nonzero_ref = ref_q16 > 0
        self.nonzero_ref_count += int(nonzero_ref.sum().item())
        self.nonzero_ref_to_zero_count += int(((cur_q16 == 0) & nonzero_ref).sum().item())

    def to_dict(self) -> Dict[str, object]:
        row_max = np.asarray(self.row_max_ulp_values, dtype=np.float64) if self.row_max_ulp_values else np.asarray([], dtype=np.float64)
        row_mean = np.asarray(self.row_mean_ulp_values, dtype=np.float64) if self.row_mean_ulp_values else np.asarray([], dtype=np.float64)
        return {
            "calls": int(self.calls),
            "numel": int(self.numel),
            "mean_ulp": 0.0 if self.numel == 0 else float(self.ulp_sum / self.numel),
            "max_ulp": int(self.ulp_max),
            "row_count": int(self.row_count),
            "row_argmax_mismatch_rate": 0.0 if self.row_count == 0 else float(self.row_argmax_mismatch / self.row_count),
            "nonzero_ref_to_zero_rate": 0.0 if self.nonzero_ref_count == 0 else float(self.nonzero_ref_to_zero_count / self.nonzero_ref_count),
            "row_max_ulp_p50": 0.0 if row_max.size == 0 else float(np.percentile(row_max, 50)),
            "row_max_ulp_p90": 0.0 if row_max.size == 0 else float(np.percentile(row_max, 90)),
            "row_max_ulp_p99": 0.0 if row_max.size == 0 else float(np.percentile(row_max, 99)),
            "row_mean_ulp_p50": 0.0 if row_mean.size == 0 else float(np.percentile(row_mean, 50)),
            "row_mean_ulp_p90": 0.0 if row_mean.size == 0 else float(np.percentile(row_mean, 90)),
            "row_mean_ulp_p99": 0.0 if row_mean.size == 0 else float(np.percentile(row_mean, 99)),
        }


@dataclass
class LogitStats:
    calls: int = 0
    numel: int = 0
    row_count: int = 0
    raw_gt12_count: int = 0
    raw_ltneg4_count: int = 0
    shifted_gt12_count: int = 0
    shifted_ltneg4_count: int = 0
    row_max_sum: float = 0.0
    row_min_sum: float = 0.0
    row_mean_sum: float = 0.0
    row_range_sum: float = 0.0

    def update(self, logits: torch.Tensor, dim: int) -> None:
        axis = dim if dim >= 0 else logits.dim() + dim
        row_max = logits.max(dim=dim, keepdim=True).values
        row_min = logits.min(dim=dim, keepdim=True).values
        row_mean = logits.mean(dim=dim, keepdim=True)
        shifted = logits - row_max

        self.calls += 1
        self.numel += int(logits.numel())
        self.row_count += int(row_max.numel())
        self.raw_gt12_count += int((logits > 12.0).sum().item())
        self.raw_ltneg4_count += int((logits < -4.0).sum().item())
        self.shifted_gt12_count += int((shifted > 12.0).sum().item())
        self.shifted_ltneg4_count += int((shifted < -4.0).sum().item())
        self.row_max_sum += float(row_max.sum().item())
        self.row_min_sum += float(row_min.sum().item())
        self.row_mean_sum += float(row_mean.sum().item())
        self.row_range_sum += float((row_max - row_min).sum().item())

    def to_dict(self) -> Dict[str, object]:
        return {
            "calls": int(self.calls),
            "numel": int(self.numel),
            "row_count": int(self.row_count),
            "raw_gt12_frac": 0.0 if self.numel == 0 else float(self.raw_gt12_count / self.numel),
            "raw_ltneg4_frac": 0.0 if self.numel == 0 else float(self.raw_ltneg4_count / self.numel),
            "shifted_gt12_frac": 0.0 if self.numel == 0 else float(self.shifted_gt12_count / self.numel),
            "shifted_ltneg4_frac": 0.0 if self.numel == 0 else float(self.shifted_ltneg4_count / self.numel),
            "mean_row_max": 0.0 if self.row_count == 0 else float(self.row_max_sum / self.row_count),
            "mean_row_min": 0.0 if self.row_count == 0 else float(self.row_min_sum / self.row_count),
            "mean_row_mean": 0.0 if self.row_count == 0 else float(self.row_mean_sum / self.row_count),
            "mean_row_range": 0.0 if self.row_count == 0 else float(self.row_range_sum / self.row_count),
        }


class SoftmaxQ16Analyzer:
    def __init__(self, rk2_iters: List[int], ode_iters: List[int], rk2_clip_lowers: List[float], rk2_apply_max_shift: bool):
        self.logit_stats = LogitStats()
        self.rk2_apply_max_shift = bool(rk2_apply_max_shift)
        self.method_stats: Dict[str, ULPStats] = {"reciprocal": ULPStats("reciprocal")}
        for n in rk2_iters:
            for clip_lower in rk2_clip_lowers:
                tag = str(int(clip_lower)) if float(clip_lower).is_integer() else str(clip_lower).replace(".", "p")
                shift_tag = "_shift" if self.rk2_apply_max_shift else ""
                self.method_stats[f"rk2_{n}_clip{tag}{shift_tag}"] = ULPStats(f"rk2_{n}_clip{tag}{shift_tag}")
        for n in ode_iters:
            self.method_stats[f"ode_{n}"] = ULPStats(f"ode_{n}")

    def consume(self, logits: torch.Tensor, dim: int) -> None:
        if dim is None:
            return
        current = logits.detach()
        if current.numel() == 0:
            return
        if current.dtype != torch.float32:
            current = current.float()
        if dim < 0:
            dim = current.dim() + dim

        valid_mask = (current > _MASK_SENTINEL_THRESHOLD).to(dtype=current.dtype)
        if torch.all(valid_mask > 0):
            masked_logits = current
        else:
            masked_logits = torch.where(valid_mask > 0, current, torch.full_like(current, _MASK_SENTINEL_THRESHOLD))

        self.logit_stats.update(masked_logits, dim=dim)
        ideal = torch.softmax(masked_logits, dim=dim)

        reciprocal = _approx_softmax_reciprocal(masked_logits, dim=dim)
        self.method_stats["reciprocal"].update(ideal, reciprocal, dim=dim)

        for name, stats in self.method_stats.items():
            if name.startswith("rk2_"):
                _, iter_num_s, clip_tag = name.split("_", 2)
                iter_num = int(iter_num_s)
                apply_max_shift = clip_tag.endswith("_shift")
                clip_tag_clean = clip_tag[:-6] if apply_max_shift else clip_tag
                clip_lower = float(clip_tag_clean.replace("clip", "").replace("p", "."))
                approx = _approx_softmax_rk2(
                    masked_logits,
                    dim=dim,
                    iter_num=iter_num,
                    clip_upper=12.0,
                    clip_lower=clip_lower,
                    apply_max_shift=apply_max_shift,
                )
                stats.update(ideal, approx, dim=dim)
            elif name.startswith("ode_"):
                iter_num = int(name.split("_", 1)[1])
                approx = _approx_softmax_ode(masked_logits, dim=dim, iter_num=iter_num)
                stats.update(ideal, approx, dim=dim)

    def build_summary(self) -> Dict[str, object]:
        return {
            "q_format": "Q16",
            "q_scale": int(Q16_SCALE),
            "logit_stats": self.logit_stats.to_dict(),
            "methods": {name: stats.to_dict() for name, stats in self.method_stats.items()},
        }


@contextmanager
def capture_softmax_inputs(analyzer: SoftmaxQ16Analyzer) -> Iterator[None]:
    originals: Dict[str, object] = {
        "F.softmax": F.softmax,
        "Tensor.softmax": torch.Tensor.softmax,
        "nn.Softmax.forward": nn.Softmax.forward,
        "F.scaled_dot_product_attention": F.scaled_dot_product_attention,
    }

    def _tensor_softmax(self: torch.Tensor, dim=None, dtype=None):
        if dim is None:
            raise ValueError("softmax requires an explicit dim for analysis")
        current = self.to(dtype) if dtype is not None else self
        analyzer.consume(current, dim)
        return originals["Tensor.softmax"](self, dim, dtype=dtype)

    def _nn_softmax_forward(self: nn.Softmax, input_tensor: torch.Tensor):
        return originals["nn.Softmax.forward"](self, input_tensor)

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
        nn.Softmax.forward = originals["nn.Softmax.forward"]
        F.scaled_dot_product_attention = originals["F.scaled_dot_product_attention"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--rk2_iters", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--ode_iters", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--rk2_clip_lowers", type=float, nargs="+", default=[-4.0])
    parser.add_argument("--rk2_apply_max_shift", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    manifest = load_json(args.manifest)
    set_global_seed(args.seed)

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    analyzer = SoftmaxQ16Analyzer(
        rk2_iters=args.rk2_iters,
        ode_iters=args.ode_iters,
        rk2_clip_lowers=args.rk2_clip_lowers,
        rk2_apply_max_shift=bool(args.rk2_apply_max_shift),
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
        **analyzer.build_summary(),
    }
    write_json(output_dir / "summary.json", summary)

    lines = [
        "# 3DGS Softmax Q16 Analysis",
        "",
        f"- Task: `{manifest['task_id']}`",
        f"- Device: `{device}`",
        f"- Subjects: `{', '.join(summary['subjects'])}`",
        "",
        "## Logit Stats",
        "",
        json.dumps(summary["logit_stats"], indent=2),
        "",
        "## Method Stats",
        "",
        json.dumps(summary["methods"], indent=2),
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
