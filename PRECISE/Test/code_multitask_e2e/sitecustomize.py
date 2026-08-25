#!/usr/bin/env python3

from __future__ import annotations

import os
from pathlib import Path
import sys

PATCH_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PATCH_ROOT.parent.parent.parent
BASE_TEST_CODE_ROOT = PATCH_ROOT.parent / "code"
SHAFT_ROOT = REPO_ROOT / "SHAFT"

for candidate in (BASE_TEST_CODE_ROOT, SHAFT_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(1, str(candidate))

from crypten_compat_runtime_patch import maybe_install_crypten_compat_patch
from degree14_fix16_runtime_patch import maybe_install_degree14_fix16_patch
KERNEL16_ROOT = PATCH_ROOT.parent / "code_degree16_kernel"
if str(KERNEL16_ROOT) not in sys.path:
    sys.path.insert(1, str(KERNEL16_ROOT))
from degree16_masked_runtime_patch import maybe_install_degree16_patch
from sigmoid17_masked_runtime_patch import maybe_install_sigmoid17_patch
from tanh17_masked_runtime_patch import maybe_install_tanh17_patch
from operator_tap_runtime import maybe_install_from_env
from subprocess_runtime_hooks import (
    maybe_apply_approximation_config_from_env,
    maybe_install_prediction_capture_from_env,
    maybe_install_sequential_sample_keys_from_env,
    maybe_install_validation_subset_patch_from_env,
    maybe_register_runtime_report_from_env,
)


def _truthy(value: str | None) -> bool:
    return value not in (None, "", "0", "false", "False", "FALSE")


def _maybe_install_millionaire_init_patch() -> None:
    if not approx_enabled or approx_profile != "ours":
        return

    relu_method = os.environ.get("MPCA_RELU_METHOD", "")
    softmax_method = os.environ.get("MPCA_SOFTMAX_METHOD", "")
    if relu_method != "millionaire" and softmax_method != "rk2" and gelu_method not in ("rk8", "degree14"):
        return

    import crypten

    original_init = getattr(crypten, "init", None)
    if original_init is None or getattr(original_init, "_mpca_millionaire_init_patch", False):
        return

    def _post_init_setup() -> None:
        from crypten.mpc.primitives.millionaire import ensure_dealer_relu_dynamic

        use_cuda = _truthy(os.environ.get("MPCA_USE_CUDA", "0"))
        init_configs: list[tuple[int, int, bool]] = []

        if softmax_method == "rk2":
            compare_bitwidth = 32 if _truthy(os.environ.get("MPCA_SOFTMAX_RK2_USE_32BIT_COMPARE", "1")) else int(
                os.environ.get("MPCA_SOFTMAX_RK2_COMPARE_BITWIDTH", "64")
            )
            init_configs.append((compare_bitwidth, 4, use_cuda))

        if relu_method == "millionaire":
            init_configs.append((int(os.environ.get("MPCA_RELU_MILLIONAIRE_BITWIDTH", "32")), 4, use_cuda))

        if gelu_method in ("rk8", "degree14"):
            init_configs.append((int(os.environ.get("MPCA_GELU_RK8_COMPARE_BITWIDTH", "32")), 4, use_cuda))

        seen: set[tuple[int, int, bool]] = set()
        for config in init_configs:
            if config in seen:
                continue
            seen.add(config)
            bitwidth, radix_base, cfg_use_cuda = config
            ensure_dealer_relu_dynamic(bitwidth=bitwidth, radix_base=radix_base, use_cuda=cfg_use_cuda)

    def patched_init(*args, **kwargs):
        result = original_init(*args, **kwargs)
        _post_init_setup()
        return result

    setattr(patched_init, "_mpca_millionaire_init_patch", True)
    crypten.init = patched_init


approx_enabled = _truthy(os.environ.get("MPCA_APPROX_ENABLE"))
approx_profile = os.environ.get("MPCA_APPROX_PROFILE", "")
gelu_method = os.environ.get("MPCA_GELU_METHOD", "")
compat_enabled = _truthy(os.environ.get("MPCA_CRYPTEN_COMPAT_ENABLE"))

if compat_enabled or (approx_enabled and approx_profile == "ours"):
    maybe_install_crypten_compat_patch()
if approx_enabled and gelu_method == "degree14":
    maybe_install_degree14_fix16_patch()
maybe_install_degree16_patch()
maybe_install_sigmoid17_patch()
maybe_install_tanh17_patch()
_maybe_install_millionaire_init_patch()

maybe_apply_approximation_config_from_env()
maybe_install_from_env()
maybe_install_sequential_sample_keys_from_env()
maybe_install_prediction_capture_from_env()
maybe_install_validation_subset_patch_from_env()
maybe_register_runtime_report_from_env()
