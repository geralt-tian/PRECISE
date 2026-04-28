#!/usr/bin/env python3

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REPLACEAVATAR_ROOT = REPO_ROOT / 'ReplaceAvatar'
if str(REPLACEAVATAR_ROOT) not in sys.path:
    sys.path.insert(0, str(REPLACEAVATAR_ROOT))

_ORIGINAL_ADD_ARGUMENT = argparse.ArgumentParser.add_argument


def _patched_add_argument(self, *name_or_flags, **kwargs):
    if any(flag == '--gelu_method' for flag in name_or_flags):
        choices = kwargs.get('choices')
        if choices is not None and 'rk14_s3' not in choices:
            kwargs['choices'] = list(choices) + ['rk14_s3']
        help_text = kwargs.get('help')
        if help_text and 'rk14_s3' not in help_text:
            kwargs['help'] = help_text + ', rk14_s3(scale x/3 degree-14)'
    return _ORIGINAL_ADD_ARGUMENT(self, *name_or_flags, **kwargs)


def _patch_base_module(base):
    original_builder = base._build_dino_offline_init_configs

    def patched_builder(softmax_method, softmax_rk2_use_32bit_compare, gelu_method, gelu_rk8_compare_bitwidth, use_cuda):
        init_configs = original_builder(
            softmax_method,
            softmax_rk2_use_32bit_compare,
            gelu_method,
            gelu_rk8_compare_bitwidth,
            use_cuda,
        )
        if gelu_method == 'rk14_s3':
            init_configs.append({
                'bitwidth': gelu_rk8_compare_bitwidth,
                'radix_base': 4,
                'use_cuda': use_cuda,
            })
        return init_configs

    base._build_dino_offline_init_configs = patched_builder


def main() -> None:
    base = importlib.import_module('test_full_encrypted_with_decoder')
    _patch_base_module(base)

    argparse.ArgumentParser.add_argument = _patched_add_argument
    try:
        base.main()
    finally:
        argparse.ArgumentParser.add_argument = _ORIGINAL_ADD_ARGUMENT


if __name__ == '__main__':
    main()
