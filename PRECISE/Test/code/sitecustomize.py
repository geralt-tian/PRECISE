#!/usr/bin/env python3

from subprocess_runtime_hooks import (
    maybe_apply_approximation_config_from_env,
    maybe_install_prediction_capture_from_env,
    maybe_install_sequential_sample_keys_from_env,
    maybe_install_validation_subset_patch_from_env,
    maybe_register_runtime_report_from_env,
)
from operator_tap_runtime import maybe_install_from_env

maybe_apply_approximation_config_from_env()
maybe_install_from_env()
maybe_install_sequential_sample_keys_from_env()
maybe_install_prediction_capture_from_env()
maybe_install_validation_subset_patch_from_env()
maybe_register_runtime_report_from_env()
