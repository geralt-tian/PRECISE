#!/usr/bin/env python3

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Mapping

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[3]
TEST_ROOT = REPO_ROOT / "PRECISE" / "Test"
RESULT_ROOT = TEST_ROOT / "results" / "approx_sensitivity"

SOFTMAX_DEFAULTS = {
    "softmax_ode_iter_num": 32,
    "softmax_rk2_iter_num": 32,
    "softmax_rk2_use_32bit_compare": True,
    "softmax_rk2_compare_bitwidth": 32,
    "reciprocal_nr_iters": 10,
}

GELU_DEFAULTS = {
    "gelu_fs_terms": 8,
    "gelu_rk8_compare_bitwidth": 32,
}

CONFIG_MATRIX = {
    "A1": {"softmax_method": "reciprocal", "gelu_method": "fourier"},
    "A2": {"softmax_method": "rk2", "gelu_method": "fourier"},
    "A3": {"softmax_method": "reciprocal", "gelu_method": "rk8"},
    "A4": {"softmax_method": "rk2", "gelu_method": "rk8"},
    "A5": {"softmax_method": "ode", "gelu_method": "fourier"},
}


def ensure_dir(path: os.PathLike[str] | str) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_json(path: os.PathLike[str] | str):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: os.PathLike[str] | str, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def accuracy_from_predictions(predictions: Iterable[int], labels: Iterable[int]) -> float:
    predictions = list(predictions)
    labels = list(labels)
    if not labels:
        return 0.0
    correct = sum(int(pred == label) for pred, label in zip(predictions, labels))
    return correct / len(labels)


def flip_rate(predictions: Iterable[int], reference_predictions: Iterable[int]) -> float:
    predictions = list(predictions)
    reference_predictions = list(reference_predictions)
    if not reference_predictions:
        return 0.0
    flips = sum(int(pred != ref) for pred, ref in zip(predictions, reference_predictions))
    return flips / len(reference_predictions)


def clamp_non_negative(value: float) -> float:
    return max(float(value), 0.0)


def safe_divide(numerator: float, denominator: float, eps: float = 1e-12) -> float:
    return float(numerator) / max(float(denominator), eps)


def classification_task_degradation(accuracy: float, reference_accuracy: float, eps: float = 1e-12) -> float:
    return clamp_non_negative(1.0 - safe_divide(accuracy, reference_accuracy, eps))


def render_task_degradation(
    psnr_vs_gt: float,
    ssim_vs_gt: float,
    reference_psnr_vs_gt: float,
    reference_ssim_vs_gt: float,
    eps: float = 1e-12,
) -> float:
    psnr_drop = clamp_non_negative(reference_psnr_vs_gt - psnr_vs_gt)
    ssim_drop = clamp_non_negative(reference_ssim_vs_gt - ssim_vs_gt)
    normalized_psnr = safe_divide(psnr_drop, reference_psnr_vs_gt, eps)
    normalized_ssim = safe_divide(ssim_drop, reference_ssim_vs_gt, eps)
    return 0.5 * (normalized_psnr + normalized_ssim)


def sensitivity(task_deg: float, operator_error: float, eps: float = 1e-12) -> float:
    return safe_divide(task_deg, operator_error, eps)


def aggregate_mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def flatten_numeric(values: Mapping[str, object]) -> Dict[str, object]:
    output: Dict[str, object] = {}
    for key, value in values.items():
        if isinstance(value, np.generic):
            output[key] = value.item()
        elif isinstance(value, torch.Tensor):
            output[key] = value.item() if value.numel() == 1 else value.detach().cpu().tolist()
        else:
            output[key] = value
    return output


def apply_approximation_config(crypten_cfg, softmax_method: str, gelu_method: str, precision_bits: int = 16, use_cuda: bool = False) -> None:
    crypten_cfg.encoder.precision_bits = int(precision_bits)
    crypten_cfg.functions.use_cuda = bool(use_cuda)
    crypten_cfg.functions.softmax_method = softmax_method
    crypten_cfg.functions.softmax_ode_iter_num = SOFTMAX_DEFAULTS["softmax_ode_iter_num"]
    crypten_cfg.functions.softmax_rk2_iter_num = SOFTMAX_DEFAULTS["softmax_rk2_iter_num"]
    crypten_cfg.functions.softmax_rk2_use_32bit_compare = SOFTMAX_DEFAULTS["softmax_rk2_use_32bit_compare"]
    crypten_cfg.functions.softmax_rk2_compare_bitwidth = SOFTMAX_DEFAULTS["softmax_rk2_compare_bitwidth"]
    crypten_cfg.functions.reciprocal_nr_iters = SOFTMAX_DEFAULTS["reciprocal_nr_iters"]
    crypten_cfg.functions.gelu_method = gelu_method
    crypten_cfg.functions.gelu_fs_terms = GELU_DEFAULTS["gelu_fs_terms"]
    crypten_cfg.functions.gelu_rk8_compare_bitwidth = GELU_DEFAULTS["gelu_rk8_compare_bitwidth"]


def build_result_payload(
    *,
    task_id: str,
    config_id: str,
    seed: int,
    sample_count: int,
    task_metrics: Mapping[str, object],
    operator_metrics: Mapping[str, object],
    runtime_seconds: float,
    comm_bytes: int | None = None,
    comm_rounds: int | None = None,
) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "task_id": task_id,
        "config_id": config_id,
        "seed": int(seed),
        "sample_count": int(sample_count),
        "runtime_seconds": float(runtime_seconds),
        "comm_bytes": None if comm_bytes is None else int(comm_bytes),
        "comm_rounds": None if comm_rounds is None else int(comm_rounds),
    }
    payload.update(flatten_numeric(task_metrics))
    payload.update(flatten_numeric(operator_metrics))
    return payload


def markdown_table(headers: List[str], rows: Iterable[Iterable[object]]) -> str:
    row_list = [list(row) for row in rows]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in row_list:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def maybe_import_pandas():
    try:
        import pandas as pd  # type: ignore

        return pd
    except Exception:
        return None


def sanitize_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)


def compute_weighted_operator_error(metrics: Mapping[str, object]) -> float:
    softmax_rel_l2 = float(metrics.get("softmax_rel_l2", 0.0) or 0.0)
    gelu_rel_l2 = float(metrics.get("gelu_rel_l2", 0.0) or 0.0)
    softmax_elements = int(metrics.get("softmax_numel", 0) or 0)
    gelu_elements = int(metrics.get("gelu_numel", 0) or 0)
    total = softmax_elements + gelu_elements
    if total == 0:
        return 0.0
    return (softmax_rel_l2 * softmax_elements + gelu_rel_l2 * gelu_elements) / total


def format_float(value: object, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.{digits}f}"
    return str(value)
