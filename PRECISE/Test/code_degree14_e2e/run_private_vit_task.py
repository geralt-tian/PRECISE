#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from approx_sensitivity_common import build_result_payload, load_json, write_json


REPO_ROOT = Path(__file__).resolve().parents[3]
PATCH_CODE_ROOT = Path(__file__).resolve().parent
BASE_TEST_CODE_ROOT = REPO_ROOT / "PRECISE" / "Test" / "code"
SHAFT_ROOT = REPO_ROOT / "SHAFT"
SHAFT_IMAGE_ROOT = SHAFT_ROOT / "examples" / "image-classification"
SHAFT_PRIVATE_ENTRYPOINT = SHAFT_IMAGE_ROOT / "run_image_classification_private.py"
RUNNER_BACKEND = "shaft_run_image_classification_wrapper_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--config_id", type=str, required=True)
    parser.add_argument("--softmax_method", type=str, required=True)
    parser.add_argument("--gelu_method", type=str, required=True)
    parser.add_argument("--precision_bits", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_cuda", action="store_true")
    return parser.parse_args()


def _build_env(
    *,
    softmax_method: str,
    gelu_method: str,
    precision_bits: int,
    use_cuda: bool,
    output_dir: Path,
) -> dict:
    env = os.environ.copy()
    pythonpath_entries = [str(PATCH_CODE_ROOT), str(BASE_TEST_CODE_ROOT), str(SHAFT_ROOT)]
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

    env["MPCA_APPROX_ENABLE"] = "1"
    env["MPCA_SOFTMAX_METHOD"] = softmax_method
    env["MPCA_GELU_METHOD"] = gelu_method
    env["MPCA_PRECISION_BITS"] = str(int(precision_bits))
    env["MPCA_USE_CUDA"] = "1" if use_cuda else "0"
    env["MPCA_RUNTIME_REPORT_PATH"] = str(output_dir / "runtime_report.json")
    return env


def _build_command(manifest: dict, args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(SHAFT_PRIVATE_ENTRYPOINT),
        "--model_name_or_path",
        str(manifest["model_name_or_path"]),
        "--max_eval_samples",
        str(int(manifest.get("max_eval_samples", 1))),
        "--seed",
        str(int(args.seed)),
    ]
    return command


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_log_path = output_dir / "run.log"
    env = _build_env(
        softmax_method=args.softmax_method,
        gelu_method=args.gelu_method,
        precision_bits=args.precision_bits,
        use_cuda=bool(args.use_cuda and torch.cuda.is_available()),
        output_dir=output_dir,
    )
    command = _build_command(manifest, args)

    start_time = time.time()
    with open(run_log_path, "w", encoding="utf-8") as log_handle:
        subprocess.run(
            command,
            cwd=str(SHAFT_IMAGE_ROOT),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=True,
        )
    runtime_seconds = time.time() - start_time

    runtime_report_path = output_dir / "runtime_report.json"
    runtime_report = load_json(runtime_report_path) if runtime_report_path.exists() else {}
    result_payload = build_result_payload(
        task_id=str(manifest["task_id"]),
        config_id=args.config_id,
        seed=args.seed,
        sample_count=int(manifest.get("max_eval_samples", 1)),
        task_metrics={
            "runner_backend": RUNNER_BACKEND,
            "task_kind": "performance_only",
            "model_name_or_path": str(manifest["model_name_or_path"]),
        },
        operator_metrics={},
        runtime_seconds=runtime_seconds,
        comm_bytes=int(runtime_report.get("comm_bytes", 0) or 0),
        comm_rounds=int(runtime_report.get("comm_rounds", 0) or 0),
    )
    write_json(output_dir / "result.json", result_payload)


if __name__ == "__main__":
    main()
