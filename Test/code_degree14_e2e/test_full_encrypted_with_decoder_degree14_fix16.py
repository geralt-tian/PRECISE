#!/usr/bin/env python3

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

PATCH_ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
REPLACEAVATAR_ROOT = REPO_ROOT / "ReplaceAvatar"
if str(REPLACEAVATAR_ROOT) not in sys.path:
    sys.path.insert(0, str(REPLACEAVATAR_ROOT))

from degree14_fix16_runtime_patch import maybe_install_degree14_fix16_patch

_ORIGINAL_ADD_ARGUMENT = argparse.ArgumentParser.add_argument
_ORIGINAL_RUN_2PC_DINO = None
_SOFTMAX_CLIP_UPPER = None
_SOFTMAX_CLIP_LOWER = None


def _patched_add_argument(self, *name_or_flags, **kwargs):
    if any(flag == "--gelu_method" for flag in name_or_flags):
        choices = kwargs.get("choices")
        if choices is not None and "degree14" not in choices:
            kwargs["choices"] = list(choices) + ["degree14"]
        help_text = kwargs.get("help")
        if help_text and "degree14" not in help_text:
            kwargs["help"] = help_text + ", degree14(scale x/3 degree-14 fixed16)"
    return _ORIGINAL_ADD_ARGUMENT(self, *name_or_flags, **kwargs)


def _patched_run_2pc_dino_full_backbone(args):
    global _ORIGINAL_RUN_2PC_DINO
    base = importlib.import_module("test_full_encrypted_with_decoder")
    if _ORIGINAL_RUN_2PC_DINO is None:
        _ORIGINAL_RUN_2PC_DINO = getattr(base, "_original_run_2pc_dino_full_backbone", None)
    if _ORIGINAL_RUN_2PC_DINO is None:
        candidate = getattr(base, "_run_2pc_dino_full_backbone", None)
        if candidate is not _patched_run_2pc_dino_full_backbone:
            _ORIGINAL_RUN_2PC_DINO = candidate
    if _ORIGINAL_RUN_2PC_DINO is None:
        raise RuntimeError("original DINO entrypoint is not patched")

    softmax_method = args[5]
    if softmax_method in {"ode", "rk2"} and _SOFTMAX_CLIP_UPPER is not None and _SOFTMAX_CLIP_LOWER is not None:
        base.cfg.functions.softmax_ode_clip = True
        base.cfg.functions.softmax_ode_ub = float(_SOFTMAX_CLIP_UPPER)
        base.cfg.functions.softmax_ode_lb = float(_SOFTMAX_CLIP_LOWER)
    return _ORIGINAL_RUN_2PC_DINO(args)


def _patch_base_module(base):
    global _ORIGINAL_RUN_2PC_DINO
    original_builder = base._build_dino_offline_init_configs

    def patched_builder(
        softmax_method,
        softmax_rk2_use_32bit_compare,
        gelu_method,
        gelu_rk8_compare_bitwidth,
        use_cuda,
    ):
        init_configs = original_builder(
            softmax_method,
            softmax_rk2_use_32bit_compare,
            gelu_method,
            gelu_rk8_compare_bitwidth,
            use_cuda,
        )
        if gelu_method == "degree14":
            init_configs.append(
                {
                    "bitwidth": gelu_rk8_compare_bitwidth,
                    "radix_base": 4,
                    "use_cuda": use_cuda,
                }
            )
        return init_configs

    base._build_dino_offline_init_configs = patched_builder
    _ORIGINAL_RUN_2PC_DINO = base._run_2pc_dino_full_backbone
    base._original_run_2pc_dino_full_backbone = _ORIGINAL_RUN_2PC_DINO
    base._run_2pc_dino_full_backbone = _patched_run_2pc_dino_full_backbone


def _extract_custom_args(argv: list[str]) -> list[str]:
    global _SOFTMAX_CLIP_UPPER, _SOFTMAX_CLIP_LOWER
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--softmax_clip_upper", type=float, default=None)
    parser.add_argument("--softmax_clip_lower", type=float, default=None)
    known, remaining = parser.parse_known_args(argv[1:])
    _SOFTMAX_CLIP_UPPER = known.softmax_clip_upper
    _SOFTMAX_CLIP_LOWER = known.softmax_clip_lower
    return [argv[0], *remaining]


def main() -> None:
    pythonpath_entries = [str(PATCH_ROOT)]
    existing_pythonpath = os.environ.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    os.environ["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

    maybe_install_degree14_fix16_patch()
    base = importlib.import_module("test_full_encrypted_with_decoder")
    _patch_base_module(base)
    sys.argv = _extract_custom_args(sys.argv)

    argparse.ArgumentParser.add_argument = _patched_add_argument
    try:
        base.main()
    finally:
        argparse.ArgumentParser.add_argument = _ORIGINAL_ADD_ARGUMENT


if __name__ == "__main__":
    main()
