#!/usr/bin/env python3

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import torch

from operator_tap_runtime import get_global_runtime


def _truthy(value: Optional[str]) -> bool:
    return value not in (None, "", "0", "false", "False", "FALSE")


def _rank_is_writer() -> bool:
    return os.environ.get("RANK") in (None, "", "0")


def maybe_apply_approximation_config_from_env() -> None:
    if not _truthy(os.environ.get("MPCA_APPROX_ENABLE")):
        return

    softmax_method = os.environ.get("MPCA_SOFTMAX_METHOD")
    gelu_method = os.environ.get("MPCA_GELU_METHOD")
    if not softmax_method or not gelu_method:
        raise ValueError("MPCA_SOFTMAX_METHOD and MPCA_GELU_METHOD are required when MPCA_APPROX_ENABLE=1")

    precision_bits = int(os.environ.get("MPCA_PRECISION_BITS", "16"))
    use_cuda = _truthy(os.environ.get("MPCA_USE_CUDA", "0"))

    from approx_sensitivity_common import apply_approximation_config
    from crypten.config import cfg

    apply_approximation_config(
        cfg,
        softmax_method=softmax_method,
        gelu_method=gelu_method,
        precision_bits=precision_bits,
        use_cuda=use_cuda,
    )


class _SequentialSampleKeyIterator:
    def __init__(self, iterator, sample_keys: List[str]):
        self.iterator = iterator
        self.sample_keys = sample_keys
        self.index = 0

    def __iter__(self):
        return self

    def __next__(self):
        batch = next(self.iterator)
        runtime = get_global_runtime()
        if runtime is not None:
            sample_key = self.sample_keys[self.index] if self.index < len(self.sample_keys) else None
            runtime.set_sample_key(sample_key)
        self.index += 1
        return batch


def maybe_install_sequential_sample_keys_from_env() -> None:
    if not _truthy(os.environ.get("MPCA_OPERATOR_TAP_ENABLE")):
        return
    if os.environ.get("MPCA_OPERATOR_SAMPLE_KEY"):
        return
    sample_keys_json = os.environ.get("MPCA_OPERATOR_SAMPLE_KEYS_JSON")
    if not sample_keys_json:
        return

    sample_keys = [None if item is None else str(item) for item in json.loads(sample_keys_json)]
    from torch.utils.data import DataLoader

    if getattr(DataLoader.__iter__, "_mpca_wrapped", False):
        return

    original_iter = DataLoader.__iter__

    def wrapped_iter(self):
        iterator = original_iter(self)
        if get_global_runtime() is None:
            return iterator
        return _SequentialSampleKeyIterator(iterator, sample_keys)

    wrapped_iter._mpca_wrapped = True  # type: ignore[attr-defined]
    DataLoader.__iter__ = wrapped_iter


def _flatten_to_int_list(values) -> List[int]:
    if values is None:
        return []
    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().numpy()
    elif isinstance(values, np.ndarray):
        array = values
    else:
        array = np.asarray(values)
    return array.reshape(-1).astype(np.int64).tolist()


class _PredictionCapture:
    def __init__(self, predictions_path: Path, labels_path: Path):
        self.predictions_path = predictions_path
        self.labels_path = labels_path
        self.predictions: List[int] = []
        self.labels: List[int] = []

    def add_batch(self, predictions, references) -> None:
        self.predictions.extend(_flatten_to_int_list(predictions))
        self.labels.extend(_flatten_to_int_list(references))

    def save(self) -> None:
        if not _rank_is_writer():
            return
        self.predictions_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.predictions_path, np.asarray(self.predictions, dtype=np.int64))
        np.save(self.labels_path, np.asarray(self.labels, dtype=np.int64))


class _SimpleAccuracyMetric:
    def __init__(self):
        self.predictions: List[int] = []
        self.references: List[int] = []

    def add_batch(self, *, predictions=None, references=None, **kwargs):
        self.predictions.extend(_flatten_to_int_list(predictions))
        self.references.extend(_flatten_to_int_list(references))

    def compute(self):
        if not self.references:
            return {"accuracy": 0.0}
        predictions = np.asarray(self.predictions, dtype=np.int64)
        references = np.asarray(self.references, dtype=np.int64)
        return {"accuracy": float((predictions == references).mean())}


def maybe_install_prediction_capture_from_env() -> None:
    if not _truthy(os.environ.get("MPCA_PREDICTION_CAPTURE_ENABLE")):
        return

    predictions_path = os.environ.get("MPCA_PREDICTIONS_PATH")
    labels_path = os.environ.get("MPCA_LABELS_PATH")
    if not predictions_path or not labels_path:
        raise ValueError("MPCA_PREDICTIONS_PATH and MPCA_LABELS_PATH are required when prediction capture is enabled")

    import evaluate

    if getattr(evaluate.load, "_mpca_wrapped", False):
        return

    collector = _PredictionCapture(Path(predictions_path), Path(labels_path))
    original_load = evaluate.load

    def wrapped_load(*args, **kwargs):
        try:
            module = original_load(*args, **kwargs)
        except FileNotFoundError:
            if args and args[0] == "accuracy":
                module = _SimpleAccuracyMetric()
            else:
                raise
        if getattr(module.add_batch, "_mpca_wrapped", False):
            return module

        original_add_batch = module.add_batch

        def wrapped_add_batch(*, predictions=None, references=None, **inner_kwargs):
            collector.add_batch(predictions, references)
            return original_add_batch(predictions=predictions, references=references, **inner_kwargs)

        wrapped_add_batch._mpca_wrapped = True  # type: ignore[attr-defined]
        wrapped_add_batch.__doc__ = original_add_batch.__doc__
        module.add_batch = wrapped_add_batch
        return module

    wrapped_load._mpca_wrapped = True  # type: ignore[attr-defined]
    evaluate.load = wrapped_load
    atexit.register(collector.save)


def maybe_register_runtime_report_from_env() -> None:
    report_path = os.environ.get("MPCA_RUNTIME_REPORT_PATH")
    if not report_path:
        return

    output_path = Path(report_path)

    def _write_report() -> None:
        if not _rank_is_writer():
            return
        payload = {"comm_bytes": 0, "comm_rounds": 0}
        try:
            import crypten as ct

            stats = ct.comm.get().get_communication_stats()
            payload["comm_bytes"] = int(stats.get("bytes", 0))
            payload["comm_rounds"] = int(stats.get("rounds", 0))
        except Exception as exc:  # pragma: no cover - best effort reporting
            payload["error"] = str(exc)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    atexit.register(_write_report)


def maybe_install_validation_subset_patch_from_env() -> None:
    if not _truthy(os.environ.get("MPCA_VALIDATION_FILE_PATCH_ENABLE")):
        return

    import datasets
    from datasets import DatasetDict

    if getattr(datasets.load_dataset, "_mpca_wrapped", False):
        return

    original_load_dataset = datasets.load_dataset

    def wrapped_load_dataset(*args, **kwargs):
        dataset = original_load_dataset(*args, **kwargs)
        if isinstance(dataset, DatasetDict) and "validation" in dataset and "train" not in dataset:
            dataset["train"] = dataset["validation"]
        return dataset

    wrapped_load_dataset._mpca_wrapped = True  # type: ignore[attr-defined]
    datasets.load_dataset = wrapped_load_dataset
