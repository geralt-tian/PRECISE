#!/usr/bin/env python3

from __future__ import annotations

import atexit
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch


FAMILIES = ("softmax", "gelu")
OBSERVED_CALL_FAMILIES = ("relu",)
_GLOBAL_RUNTIME = None
_PATCHED = False
_ORIGINALS: Dict[str, object] = {}


def _sanitize(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)


def _tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().float().numpy()


@dataclass
class FamilyStats:
    calls: int = 0
    missing_calls: int = 0
    shape_mismatches: int = 0
    numel: int = 0
    abs_error_sum: float = 0.0
    squared_error_sum: float = 0.0
    reference_squared_sum: float = 0.0

    def update(self, current: np.ndarray, reference: np.ndarray) -> None:
        self.calls += 1
        current_flat = current.reshape(-1).astype(np.float64)
        reference_flat = reference.reshape(-1).astype(np.float64)
        diff = current_flat - reference_flat
        self.numel += int(diff.size)
        self.abs_error_sum += float(np.abs(diff).sum())
        self.squared_error_sum += float(np.square(diff).sum())
        self.reference_squared_sum += float(np.square(reference_flat).sum())

    def to_dict(self) -> Dict[str, float | int]:
        rel_l2 = 0.0
        if self.reference_squared_sum > 0:
            rel_l2 = float(np.sqrt(self.squared_error_sum / self.reference_squared_sum))
        mae = 0.0
        if self.numel > 0:
            mae = self.abs_error_sum / self.numel
        return {
            "calls": int(self.calls),
            "missing_calls": int(self.missing_calls),
            "shape_mismatches": int(self.shape_mismatches),
            "numel": int(self.numel),
            "mae": float(mae),
            "rel_l2": float(rel_l2),
        }


class ReferenceWriter:
    def __init__(self, base_dir: os.PathLike[str] | str):
        self.base_dir = Path(base_dir)
        self.current_sample_key: Optional[str] = None
        self.buffers: Dict[str, List[np.ndarray]] = {family: [] for family in FAMILIES}
        self.index: Dict[str, Dict[str, int]] = {family: {} for family in FAMILIES}

    def start_sample(self, sample_key: str) -> None:
        self.finish_sample()
        self.current_sample_key = _sanitize(sample_key)
        self.buffers = {family: [] for family in FAMILIES}

    def record(self, family: str, tensor: torch.Tensor) -> None:
        if family not in FAMILIES or self.current_sample_key is None:
            return
        self.buffers[family].append(_tensor_to_numpy(tensor))

    def finish_sample(self) -> None:
        if self.current_sample_key is None:
            return
        for family, arrays in self.buffers.items():
            if not arrays:
                continue
            family_dir = self.base_dir / family
            family_dir.mkdir(parents=True, exist_ok=True)
            output_path = family_dir / f"{self.current_sample_key}.npz"
            np.savez_compressed(output_path, *arrays)
            self.index[family][self.current_sample_key] = len(arrays)
        self.current_sample_key = None
        self.buffers = {family: [] for family in FAMILIES}

    def close(self) -> None:
        self.finish_sample()
        index_path = self.base_dir / "index.json"
        with open(index_path, "w", encoding="utf-8") as handle:
            json.dump(self.index, handle, indent=2)


class ComparisonRuntime:
    def __init__(self, reference_dir: os.PathLike[str] | str, strict: bool = True):
        self.reference_dir = Path(reference_dir)
        self.strict = strict
        self.current_sample_key: Optional[str] = None
        self.current_call_index: Dict[str, int] = {family: 0 for family in FAMILIES}
        self.cache: Dict[tuple[str, str], List[np.ndarray]] = {}
        self.family_stats: Dict[str, FamilyStats] = {family: FamilyStats() for family in FAMILIES}
        self.observed_call_counts: Dict[str, int] = {family: 0 for family in OBSERVED_CALL_FAMILIES}
        self.observed_call_numels: Dict[str, int] = {family: 0 for family in OBSERVED_CALL_FAMILIES}
        self.observed_call_shapes: Dict[str, List[List[int]]] = {family: [] for family in OBSERVED_CALL_FAMILIES}
        self.observed_call_numel_list: Dict[str, List[int]] = {family: [] for family in OBSERVED_CALL_FAMILIES}

    def set_sample_key(self, sample_key: Optional[str]) -> None:
        self.current_sample_key = None if sample_key is None else _sanitize(sample_key)
        self.current_call_index = {family: 0 for family in FAMILIES}

    def _load_family_arrays(self, family: str, sample_key: str) -> List[np.ndarray]:
        cache_key = (family, sample_key)
        if cache_key in self.cache:
            return self.cache[cache_key]
        path = self.reference_dir / family / f"{sample_key}.npz"
        if not path.exists():
            if self.strict:
                raise FileNotFoundError(f"missing reference tensors: {path}")
            self.cache[cache_key] = []
            return self.cache[cache_key]
        with np.load(path) as payload:
            arrays = [payload[key] for key in payload.files]
        self.cache[cache_key] = arrays
        return arrays

    def record_tensor(self, family: str, tensor: torch.Tensor) -> None:
        if family not in FAMILIES or self.current_sample_key is None:
            return
        arrays = self._load_family_arrays(family, self.current_sample_key)
        call_index = self.current_call_index[family]
        self.current_call_index[family] += 1
        if call_index >= len(arrays):
            self.family_stats[family].missing_calls += 1
            if self.strict:
                raise IndexError(
                    f"reference tensor missing for family={family}, sample={self.current_sample_key}, call_index={call_index}"
                )
            return
        current = _tensor_to_numpy(tensor)
        reference = arrays[call_index]
        if current.shape != reference.shape:
            if current.size != reference.size:
                self.family_stats[family].shape_mismatches += 1
                if self.strict:
                    raise ValueError(
                        f"shape mismatch for family={family}, sample={self.current_sample_key}, "
                        f"call_index={call_index}: current={current.shape}, reference={reference.shape}"
                    )
                return
            current = current.reshape(reference.shape)
        self.family_stats[family].update(current, reference)

    def record_plaintext(self, family: str, tensor: torch.Tensor) -> None:
        self.record_tensor(family, tensor)

    def record_crypten(self, family: str, tensor) -> None:
        if self.current_sample_key is None:
            return
        plain = tensor.get_plain_text()
        self.record_tensor(family, plain)

    def record_call(self, family: str, tensor=None) -> None:
        if family not in self.observed_call_counts:
            return
        self.observed_call_counts[family] += 1
        if tensor is None or not hasattr(tensor, "size"):
            return
        shape = [int(x) for x in tensor.size()]
        numel = int(np.prod(shape, dtype=np.int64)) if shape else 1
        self.observed_call_numels[family] += numel
        self.observed_call_shapes[family].append(shape)
        self.observed_call_numel_list[family].append(numel)

    def build_report(self) -> Dict[str, object]:
        softmax_stats = self.family_stats["softmax"].to_dict()
        gelu_stats = self.family_stats["gelu"].to_dict()
        softmax_numel = int(softmax_stats["numel"])
        gelu_numel = int(gelu_stats["numel"])
        total_numel = softmax_numel + gelu_numel
        operator_error = 0.0
        if total_numel > 0:
            operator_error = (
                float(softmax_stats["rel_l2"]) * softmax_numel
                + float(gelu_stats["rel_l2"]) * gelu_numel
            ) / total_numel
        return {
            "softmax_rel_l2": float(softmax_stats["rel_l2"]),
            "softmax_mae": float(softmax_stats["mae"]),
            "softmax_calls": int(softmax_stats["calls"]),
            "softmax_missing_calls": int(softmax_stats["missing_calls"]),
            "softmax_shape_mismatches": int(softmax_stats["shape_mismatches"]),
            "softmax_numel": softmax_numel,
            "gelu_rel_l2": float(gelu_stats["rel_l2"]),
            "gelu_mae": float(gelu_stats["mae"]),
            "gelu_calls": int(gelu_stats["calls"]),
            "gelu_missing_calls": int(gelu_stats["missing_calls"]),
            "gelu_shape_mismatches": int(gelu_stats["shape_mismatches"]),
            "gelu_numel": gelu_numel,
            "relu_calls": int(self.observed_call_counts["relu"]),
            "relu_numel": int(self.observed_call_numels["relu"]),
            "relu_call_shapes": list(self.observed_call_shapes["relu"]),
            "relu_call_numels": list(self.observed_call_numel_list["relu"]),
            "operator_error": float(operator_error),
        }

    def save_report(self, report_path: os.PathLike[str] | str, extra: Optional[Dict[str, object]] = None) -> None:
        report = self.build_report()
        if extra:
            report.update(extra)
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if _truthy(os.environ.get("MPCA_OPERATOR_TAP_ACCUMULATE")) and report_path.exists():
            with open(report_path, "r", encoding="utf-8") as handle:
                existing = json.load(handle)
            report = _merge_reports(existing, report)
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)


def install_crypten_operator_tap(runtime: ComparisonRuntime) -> ComparisonRuntime:
    global _PATCHED
    global _GLOBAL_RUNTIME
    if runtime is None:
        raise ValueError("runtime must not be None")
    _GLOBAL_RUNTIME = runtime
    if _PATCHED:
        return runtime

    import crypten.common.functions.approximations as approximations
    from crypten.cryptensor import CrypTensor

    _ORIGINALS["softmax"] = CrypTensor.softmax
    _ORIGINALS["gelu"] = CrypTensor.gelu
    _ORIGINALS["relu"] = CrypTensor.relu

    def softmax_wrapper(self, dim, **kwargs):
        result = _ORIGINALS["softmax"](self, dim, **kwargs)
        if _GLOBAL_RUNTIME is not None:
            _GLOBAL_RUNTIME.record_crypten("softmax", result)
        return result

    def gelu_wrapper(self, approximate="none"):
        result = _ORIGINALS["gelu"](self, approximate=approximate)
        if _GLOBAL_RUNTIME is not None:
            _GLOBAL_RUNTIME.record_crypten("gelu", result)
        return result

    def relu_wrapper(self, *args, **kwargs):
        result = _ORIGINALS["relu"](self, *args, **kwargs)
        if _GLOBAL_RUNTIME is not None:
            _GLOBAL_RUNTIME.record_call("relu", result)
        return result

    approximations.softmax = softmax_wrapper
    approximations.gelu = gelu_wrapper
    CrypTensor.softmax = softmax_wrapper
    CrypTensor.gelu = gelu_wrapper
    CrypTensor.relu = relu_wrapper
    _PATCHED = True
    return runtime


def get_global_runtime() -> Optional[ComparisonRuntime]:
    return _GLOBAL_RUNTIME


def _truthy(value: Optional[str]) -> bool:
    return value not in (None, "", "0", "false", "False", "FALSE")


def _merge_reports(existing: Dict[str, object], current: Dict[str, object]) -> Dict[str, object]:
    merged = dict(existing)
    additive_keys = {"relu_calls", "relu_numel"}
    additive_suffixes = ("_calls", "_missing_calls", "_shape_mismatches", "_numel")
    concat_keys = {"relu_call_shapes", "relu_call_numels"}
    for key, value in current.items():
        if key in concat_keys:
            merged[key] = list(existing.get(key, []) or []) + list(value or [])
        elif key in additive_keys or key.endswith(additive_suffixes):
            merged[key] = int(existing.get(key, 0) or 0) + int(value or 0)
        else:
            merged[key] = value
    return merged


def maybe_install_from_env() -> Optional[ComparisonRuntime]:
    if not _truthy(os.environ.get("MPCA_OPERATOR_TAP_ENABLE")):
        return None
    if os.environ.get("MPCA_OPERATOR_TAP_MODE", "compare") != "compare":
        return None
    reference_dir = os.environ.get("MPCA_OPERATOR_TAP_REFERENCE_DIR")
    if not reference_dir:
        raise ValueError("MPCA_OPERATOR_TAP_REFERENCE_DIR is required when operator tap is enabled")
    strict = _truthy(os.environ.get("MPCA_OPERATOR_TAP_STRICT", "1"))
    runtime = ComparisonRuntime(reference_dir=reference_dir, strict=strict)
    sample_key = os.environ.get("MPCA_OPERATOR_SAMPLE_KEY")
    runtime.set_sample_key(sample_key)
    install_crypten_operator_tap(runtime)

    report_path = os.environ.get("MPCA_OPERATOR_TAP_REPORT_PATH")
    rank = os.environ.get("RANK")

    def _write_report() -> None:
        if report_path is None:
            return
        if rank not in (None, "", "0"):
            return
        runtime.save_report(
            report_path,
            extra={
                "sample_key": sample_key,
                "rank": None if rank is None else int(rank),
            },
        )

    atexit.register(_write_report)
    return runtime
