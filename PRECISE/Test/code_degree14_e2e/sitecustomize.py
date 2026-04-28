#!/usr/bin/env python3

from pathlib import Path
import sys

PATCH_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PATCH_ROOT.parent.parent.parent
BASE_TEST_CODE_ROOT = PATCH_ROOT.parent / "code"
SHAFT_ROOT = REPO_ROOT / "SHAFT"

for candidate in (BASE_TEST_CODE_ROOT, SHAFT_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(1, str(candidate))

from degree14_fix16_runtime_patch import maybe_install_degree14_fix16_patch
from subprocess_runtime_hooks import (
    maybe_apply_approximation_config_from_env,
    maybe_install_prediction_capture_from_env,
    maybe_install_sequential_sample_keys_from_env,
    maybe_install_validation_subset_patch_from_env,
    maybe_register_runtime_report_from_env,
)
from operator_tap_runtime import maybe_install_from_env

maybe_install_degree14_fix16_patch()
maybe_apply_approximation_config_from_env()
maybe_install_from_env()
maybe_install_sequential_sample_keys_from_env()
maybe_install_prediction_capture_from_env()
maybe_install_validation_subset_patch_from_env()
maybe_register_runtime_report_from_env()
