#!/usr/bin/env python3

from __future__ import annotations

import atexit
import importlib.util
import json
import os
from pathlib import Path


PATCH_ROOT = Path(__file__).resolve().parent
BASE_TEST_CODE_ROOT = PATCH_ROOT.parent / "code"
BASE_MODULE_PATH = BASE_TEST_CODE_ROOT / "subprocess_runtime_hooks.py"

_SPEC = importlib.util.spec_from_file_location("_base_subprocess_runtime_hooks", BASE_MODULE_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load base subprocess_runtime_hooks from {BASE_MODULE_PATH}")
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)

_truthy = _BASE._truthy

maybe_install_prediction_capture_from_env = _BASE.maybe_install_prediction_capture_from_env
maybe_install_sequential_sample_keys_from_env = _BASE.maybe_install_sequential_sample_keys_from_env
maybe_install_validation_subset_patch_from_env = _BASE.maybe_install_validation_subset_patch_from_env


def _rank_is_writer() -> bool:
    return os.environ.get("RANK") in (None, "", "0")


def _load_existing_runtime_report(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def maybe_register_runtime_report_from_env() -> None:
    report_path = os.environ.get("MPCA_RUNTIME_REPORT_PATH")
    if not report_path:
        return

    output_path = Path(report_path)

    def _write_report() -> None:
        if not _rank_is_writer():
            return

        existing_payload = _load_existing_runtime_report(output_path)
        existing_bytes = int(existing_payload.get("comm_bytes", 0) or 0)
        existing_rounds = int(existing_payload.get("comm_rounds", 0) or 0)

        payload = {"comm_bytes": 0, "comm_rounds": 0}
        should_write = False

        try:
            import crypten as ct

            is_initialized = getattr(ct, "is_initialized", None)
            if callable(is_initialized) and not is_initialized():
                if existing_bytes > 0 and existing_rounds > 0:
                    return
                return

            stats = ct.comm.get().get_communication_stats()
            payload["comm_bytes"] = int(stats.get("bytes", 0))
            payload["comm_rounds"] = int(stats.get("rounds", 0))
            should_write = True
        except Exception as exc:  # pragma: no cover - best effort reporting
            if existing_bytes > 0 and existing_rounds > 0:
                return
            payload["error"] = str(exc)
            should_write = True

        if not should_write:
            return
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    atexit.register(_write_report)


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

    if "MPCA_SOFTMAX_RK2_ITER" in os.environ:
        cfg.functions.softmax_rk2_iter_num = int(os.environ["MPCA_SOFTMAX_RK2_ITER"])
    if "MPCA_SOFTMAX_RK2_USE_32BIT_COMPARE" in os.environ:
        cfg.functions.softmax_rk2_use_32bit_compare = _truthy(os.environ["MPCA_SOFTMAX_RK2_USE_32BIT_COMPARE"])
    if "MPCA_SOFTMAX_RK2_COMPARE_BITWIDTH" in os.environ:
        cfg.functions.softmax_rk2_compare_bitwidth = int(os.environ["MPCA_SOFTMAX_RK2_COMPARE_BITWIDTH"])
    if "MPCA_GELU_RK8_COMPARE_BITWIDTH" in os.environ:
        cfg.functions.gelu_rk8_compare_bitwidth = int(os.environ["MPCA_GELU_RK8_COMPARE_BITWIDTH"])
    if "MPCA_GELU_DEGREE16_COMPARE_BITWIDTH" in os.environ:
        cfg.functions.gelu_degree16_compare_bitwidth = int(os.environ["MPCA_GELU_DEGREE16_COMPARE_BITWIDTH"])
    if "MPCA_GELU_FS_TERMS" in os.environ:
        cfg.functions.gelu_fs_terms = int(os.environ["MPCA_GELU_FS_TERMS"])
    if "MPCA_SOFTMAX_ODE_ITER" in os.environ:
        cfg.functions.softmax_ode_iter_num = int(os.environ["MPCA_SOFTMAX_ODE_ITER"])

    relu_method = os.environ.get("MPCA_RELU_METHOD")
    if relu_method:
        cfg.functions.relu_method = relu_method
        if relu_method == "millionaire":
            cfg.functions.relu_millionaire_bitwidth = int(os.environ.get("MPCA_RELU_MILLIONAIRE_BITWIDTH", "32"))
