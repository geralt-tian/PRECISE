#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from approx_sensitivity_common import load_json, write_json
from vit_task_common import load_image_entries, load_vit_model_and_processor, prepare_image_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--value_sample_per_call", type=int, default=256)
    parser.add_argument("--row_sample_per_call", type=int, default=64)
    return parser.parse_args()


class RangeAggregator:
    def __init__(self, value_sample_per_call: int, row_sample_per_call: int, seed: int) -> None:
        self.value_sample_per_call = int(value_sample_per_call)
        self.row_sample_per_call = int(row_sample_per_call)
        self.rng = np.random.default_rng(seed)

        self.total_calls = 0
        self.total_elements = 0
        self.total_rows = 0
        self.global_min = math.inf
        self.global_max = -math.inf
        self.value_sum = 0.0
        self.value_sq_sum = 0.0

        self.count_lt_m4 = 0
        self.count_lt_m10 = 0
        self.count_gt_12 = 0
        self.count_in_m10_12 = 0
        self.count_in_m4_12 = 0

        self.rows_any_lt_m4 = 0
        self.rows_any_lt_m10 = 0
        self.rows_any_gt_12 = 0

        self.sampled_values: List[np.ndarray] = []
        self.sampled_row_min: List[np.ndarray] = []
        self.sampled_row_max: List[np.ndarray] = []
        self.sampled_row_range: List[np.ndarray] = []

    def update(self, tensor: torch.Tensor) -> None:
        arr = tensor.detach().float().cpu().numpy()
        flat = arr.reshape(-1)
        rows = arr.reshape(-1, arr.shape[-1])

        self.total_calls += 1
        self.total_elements += int(flat.size)
        self.total_rows += int(rows.shape[0])

        self.global_min = min(self.global_min, float(flat.min()))
        self.global_max = max(self.global_max, float(flat.max()))
        self.value_sum += float(flat.sum(dtype=np.float64))
        self.value_sq_sum += float(np.square(flat, dtype=np.float64).sum(dtype=np.float64))

        self.count_lt_m4 += int(np.count_nonzero(flat < -4.0))
        self.count_lt_m10 += int(np.count_nonzero(flat < -10.0))
        self.count_gt_12 += int(np.count_nonzero(flat > 12.0))
        self.count_in_m10_12 += int(np.count_nonzero((flat >= -10.0) & (flat <= 12.0)))
        self.count_in_m4_12 += int(np.count_nonzero((flat >= -4.0) & (flat <= 12.0)))

        row_min = rows.min(axis=1)
        row_max = rows.max(axis=1)
        row_range = row_max - row_min

        self.rows_any_lt_m4 += int(np.count_nonzero(row_min < -4.0))
        self.rows_any_lt_m10 += int(np.count_nonzero(row_min < -10.0))
        self.rows_any_gt_12 += int(np.count_nonzero(row_max > 12.0))

        if flat.size:
            sample_count = min(self.value_sample_per_call, flat.size)
            sample_idx = self.rng.choice(flat.size, size=sample_count, replace=False)
            self.sampled_values.append(flat[sample_idx].astype(np.float32))

        if row_range.size:
            sample_rows = min(self.row_sample_per_call, row_range.size)
            row_idx = self.rng.choice(row_range.size, size=sample_rows, replace=False)
            self.sampled_row_min.append(row_min[row_idx].astype(np.float32))
            self.sampled_row_max.append(row_max[row_idx].astype(np.float32))
            self.sampled_row_range.append(row_range[row_idx].astype(np.float32))

    def _percentiles(self, arrays: List[np.ndarray], quantiles: List[float]) -> Dict[str, float]:
        if not arrays:
            return {}
        merged = np.concatenate(arrays, axis=0)
        return {f"p{q:g}": float(np.percentile(merged, q)) for q in quantiles}

    def finalize(self) -> Dict[str, object]:
        mean = self.value_sum / max(self.total_elements, 1)
        variance = self.value_sq_sum / max(self.total_elements, 1) - mean * mean
        std = math.sqrt(max(variance, 0.0))

        return {
            "total_softmax_calls": int(self.total_calls),
            "total_elements": int(self.total_elements),
            "total_rows": int(self.total_rows),
            "global_min": float(self.global_min),
            "global_max": float(self.global_max),
            "value_mean": float(mean),
            "value_std": float(std),
            "element_fraction_lt_-4": float(self.count_lt_m4 / max(self.total_elements, 1)),
            "element_fraction_lt_-10": float(self.count_lt_m10 / max(self.total_elements, 1)),
            "element_fraction_gt_12": float(self.count_gt_12 / max(self.total_elements, 1)),
            "element_fraction_in_[-10,12]": float(self.count_in_m10_12 / max(self.total_elements, 1)),
            "element_fraction_in_[-4,12]": float(self.count_in_m4_12 / max(self.total_elements, 1)),
            "row_fraction_any_lt_-4": float(self.rows_any_lt_m4 / max(self.total_rows, 1)),
            "row_fraction_any_lt_-10": float(self.rows_any_lt_m10 / max(self.total_rows, 1)),
            "row_fraction_any_gt_12": float(self.rows_any_gt_12 / max(self.total_rows, 1)),
            "sampled_value_percentiles": self._percentiles(
                self.sampled_values,
                [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9],
            ),
            "sampled_row_min_percentiles": self._percentiles(
                self.sampled_row_min,
                [1, 5, 25, 50, 75, 95, 99],
            ),
            "sampled_row_max_percentiles": self._percentiles(
                self.sampled_row_max,
                [1, 5, 25, 50, 75, 95, 99],
            ),
            "sampled_row_range_percentiles": self._percentiles(
                self.sampled_row_range,
                [1, 5, 25, 50, 75, 95, 99],
            ),
        }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    manifest = load_json(args.manifest)
    image_entries = load_image_entries(manifest)
    if args.max_samples is not None:
        image_entries = image_entries[: int(args.max_samples)]

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model, processor = load_vit_model_and_processor(manifest, device)

    aggregator = RangeAggregator(
        value_sample_per_call=args.value_sample_per_call,
        row_sample_per_call=args.row_sample_per_call,
        seed=args.seed,
    )

    original_sdpa = F.scaled_dot_product_attention
    original_f_softmax = F.softmax
    original_torch_softmax = torch.softmax
    original_tensor_softmax = torch.Tensor.softmax

    def traced_scaled_dot_product_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask=None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale=None,
    ):
        scale_factor = (1.0 / math.sqrt(query.size(-1))) if scale is None else scale
        attn_scores = torch.matmul(query, key.transpose(-2, -1)) * scale_factor

        if is_causal:
            l, s = query.size(-2), key.size(-2)
            causal_mask = torch.ones((l, s), dtype=torch.bool, device=query.device).tril(diagonal=0)
            attn_scores = attn_scores.masked_fill(~causal_mask, float("-inf"))

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_scores = attn_scores.masked_fill(~attn_mask, float("-inf"))
            else:
                attn_scores = attn_scores + attn_mask.to(dtype=attn_scores.dtype)

        aggregator.update(attn_scores)
        return original_sdpa(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
        )

    def _maybe_record_softmax_input(input_tensor: torch.Tensor, dim) -> None:
        if dim is None:
            return
        if not isinstance(input_tensor, torch.Tensor):
            return
        if input_tensor.dim() < 3:
            return
        if input_tensor.size(-1) <= 1:
            return
        aggregator.update(input_tensor)

    def traced_f_softmax(input_tensor: torch.Tensor, dim=None, _stacklevel=3, dtype=None):
        del _stacklevel
        _maybe_record_softmax_input(input_tensor, dim)
        return original_f_softmax(input_tensor, dim=dim, dtype=dtype)

    def traced_torch_softmax(input_tensor: torch.Tensor, dim, dtype=None):
        _maybe_record_softmax_input(input_tensor, dim)
        return original_torch_softmax(input_tensor, dim, dtype=dtype)

    def traced_tensor_softmax(self: torch.Tensor, dim=None, dtype=None):
        _maybe_record_softmax_input(self, dim)
        return original_tensor_softmax(self, dim, dtype=dtype)

    F.scaled_dot_product_attention = traced_scaled_dot_product_attention
    F.softmax = traced_f_softmax
    torch.softmax = traced_torch_softmax
    torch.Tensor.softmax = traced_tensor_softmax
    start = time.time()
    try:
        with torch.no_grad():
            for entry in image_entries:
                inputs = prepare_image_inputs(processor, str(entry["image_path"]), device=device)
                _ = model(**inputs, return_dict=True)
    finally:
        F.scaled_dot_product_attention = original_sdpa
        F.softmax = original_f_softmax
        torch.softmax = original_torch_softmax
        torch.Tensor.softmax = original_tensor_softmax

    payload = {
        "task_id": manifest["task_id"],
        "model_name_or_path": manifest["model_name_or_path"],
        "sample_count": len(image_entries),
        "runtime_seconds": float(time.time() - start),
        "stats": aggregator.finalize(),
    }
    write_json(args.output, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
