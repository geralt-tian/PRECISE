#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
PATCH_CODE_ROOT = Path(__file__).resolve().parent
BASE_TEST_CODE_ROOT = REPO_ROOT / "PRECISE" / "Test" / "code"
SHAFT_ROOT = REPO_ROOT / "SHAFT"
for entry in (PATCH_CODE_ROOT, BASE_TEST_CODE_ROOT, SHAFT_ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from approx_sensitivity_common import load_json, write_json


SHAFT_TEXTGEN_ROOT = SHAFT_ROOT / "examples" / "text-generation"
SHAFT_PRIVATE_ENTRYPOINT = PATCH_CODE_ROOT / "run_generation_private_operator_only.py"
RUNNER_BACKEND = "shaft_run_generation_private_wrapper_v1"

COMM_RE = re.compile(
    r"comm byte:\s*([0-9]+(?:\.[0-9]+)?)\s*([KMG]?B)\s*,\s*round:\s*([0-9]+)",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--config_id", type=str, required=True)
    parser.add_argument("--approx_profile", type=str, choices=["shaft", "ours"], required=True)
    parser.add_argument("--softmax_method", type=str, required=True)
    parser.add_argument("--gelu_method", type=str, required=True)
    parser.add_argument("--relu_method", type=str, default="original")
    parser.add_argument("--precision_bits", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--softmax_ode_iter", type=int, default=32)
    parser.add_argument("--softmax_rk2_iter", type=int, default=8)
    parser.add_argument("--gelu_rk8_compare_bitwidth", type=int, default=32)
    parser.add_argument("--use_cuda", action="store_true")
    return parser.parse_args()


def _build_env(
    *,
    approx_profile: str,
    softmax_method: str,
    gelu_method: str,
    relu_method: str,
    precision_bits: int,
    softmax_ode_iter: int,
    softmax_rk2_iter: int,
    gelu_rk8_compare_bitwidth: int,
    use_cuda: bool,
    output_dir: Path,
) -> dict:
    env = os.environ.copy()
    pythonpath_entries = [str(PATCH_CODE_ROOT), str(BASE_TEST_CODE_ROOT), str(SHAFT_ROOT)]
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    env["MPCA_CRYPTEN_COMPAT_ENABLE"] = "1"

    enable_operator_config = not (
        softmax_method == "reciprocal" and gelu_method == "fourier" and relu_method == "original"
    )
    if enable_operator_config:
        env["MPCA_APPROX_ENABLE"] = "1"
        env["MPCA_APPROX_PROFILE"] = approx_profile
        env["MPCA_SOFTMAX_METHOD"] = softmax_method
        env["MPCA_GELU_METHOD"] = gelu_method
        env["MPCA_RELU_METHOD"] = relu_method
        env["MPCA_PRECISION_BITS"] = str(int(precision_bits))
        env["MPCA_USE_CUDA"] = "1" if use_cuda else "0"
        if softmax_method == "ode":
            env["MPCA_SOFTMAX_ODE_ITER"] = str(int(softmax_ode_iter))
        if softmax_method == "rk2":
            env["MPCA_SOFTMAX_RK2_ITER"] = str(int(softmax_rk2_iter))
            env["MPCA_SOFTMAX_RK2_USE_32BIT_COMPARE"] = "1"
        if gelu_method in ("rk8", "degree14"):
            env["MPCA_GELU_RK8_COMPARE_BITWIDTH"] = str(int(gelu_rk8_compare_bitwidth))
        if gelu_method == "degree16":
            env["MPCA_GELU_DEGREE16_COMPARE_BITWIDTH"] = "13"

    env["MPCA_RUNTIME_REPORT_PATH"] = str(output_dir / "runtime_report.json")
    env["MPCA_OPERATOR_ONLY_REPORT_PATH"] = str(output_dir / "operator_only_runtime_report.json")
    return env


def _build_command(manifest: dict, args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(SHAFT_PRIVATE_ENTRYPOINT),
        "--model_type",
        str(manifest["model_type"]),
        "--model_name_or_path",
        str(manifest["model_name_or_path"]),
        "--len_data",
        str(int(manifest.get("context_len", 128))),
        "--length",
        str(int(manifest.get("generate_len", 1))),
        "--seed",
        str(int(args.seed)),
    ]
    return command


def _extract_comm_from_log(run_log_path: Path) -> tuple[int, int]:
    if not run_log_path.exists():
        return 0, 0
    text = run_log_path.read_text(encoding="utf-8", errors="ignore")
    matches = COMM_RE.findall(text)
    if not matches:
        return 0, 0
    value_s, unit, rounds_s = matches[-1]
    scale = {"KB": 1024, "MB": 1024**2, "GB": 1024**3}
    comm_bytes = int(float(value_s) * scale[unit.upper()])
    return comm_bytes, int(rounds_s)


def _load_runtime_report(runtime_report_path: Path) -> dict:
    if not runtime_report_path.exists():
        return {}
    try:
        return load_json(runtime_report_path)
    except (json.JSONDecodeError, OSError, ValueError):
        return {}


def _load_operator_only_report(report_path: Path) -> dict:
    if not report_path.exists():
        return {}
    try:
        return load_json(report_path)
    except (json.JSONDecodeError, OSError, ValueError):
        return {}


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot = {
        "task_id": str(manifest["task_id"]),
        "config_id": args.config_id,
        "approx_profile": args.approx_profile,
        "measurement_mode": "operator_only_encrypted_forward",
        "softmax_method": args.softmax_method,
        "gelu_method": args.gelu_method,
        "relu_method": args.relu_method,
        "precision_bits": int(args.precision_bits),
        "seed": int(args.seed),
        "use_cuda": bool(args.use_cuda and torch.cuda.is_available()),
        "model_type": str(manifest["model_type"]),
        "context_len": int(manifest.get("context_len", 128)),
        "generate_len": int(manifest.get("generate_len", 1)),
    }
    if args.softmax_method == "ode":
        config_snapshot["softmax_ode_iter"] = int(args.softmax_ode_iter)
    if args.softmax_method == "rk2":
        config_snapshot["softmax_rk2_iter"] = int(args.softmax_rk2_iter)
    if args.gelu_method in ("rk8", "degree14"):
        config_snapshot["gelu_rk8_compare_bitwidth"] = int(args.gelu_rk8_compare_bitwidth)
    write_json(output_dir / "config_snapshot.json", config_snapshot)

    run_log_path = output_dir / "run.log"
    env = _build_env(
        approx_profile=args.approx_profile,
        softmax_method=args.softmax_method,
        gelu_method=args.gelu_method,
        relu_method=args.relu_method,
        precision_bits=args.precision_bits,
        softmax_ode_iter=args.softmax_ode_iter,
        softmax_rk2_iter=args.softmax_rk2_iter,
        gelu_rk8_compare_bitwidth=args.gelu_rk8_compare_bitwidth,
        use_cuda=bool(args.use_cuda and torch.cuda.is_available()),
        output_dir=output_dir,
    )
    command = _build_command(manifest, args)

    start_time = time.time()
    with open(run_log_path, "w", encoding="utf-8") as log_handle:
        subprocess.run(
            command,
            cwd=str(SHAFT_TEXTGEN_ROOT),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=True,
        )
    wrapper_runtime_seconds = time.time() - start_time

    runtime_report_path = output_dir / "runtime_report.json"
    runtime_report = _load_runtime_report(runtime_report_path)
    operator_only_report_path = output_dir / "operator_only_runtime_report.json"
    operator_only_report = _load_operator_only_report(operator_only_report_path)
    runtime_seconds = float(operator_only_report.get("runtime_seconds", 0.0) or 0.0)
    comm_bytes = int(operator_only_report.get("comm_bytes", 0) or 0)
    comm_rounds = int(operator_only_report.get("comm_rounds", 0) or 0)
    if comm_bytes <= 0 or comm_rounds <= 0:
        comm_bytes, comm_rounds = _extract_comm_from_log(run_log_path)
    if comm_bytes <= 0 or comm_rounds <= 0:
        raise RuntimeError(
            f"Failed to collect GPT-2 communication stats for {args.config_id}: "
            f"runtime_report={runtime_report_path}"
        )
    if runtime_seconds <= 0:
        runtime_seconds = float(wrapper_runtime_seconds)

    result_payload = {
        "task_id": str(manifest["task_id"]),
        "config_id": args.config_id,
        "seed": int(args.seed),
        "sample_count": 1,
        "runtime_seconds": float(runtime_seconds),
        "comm_bytes": int(comm_bytes),
        "comm_rounds": int(comm_rounds),
        "runner_backend": RUNNER_BACKEND,
        "task_kind": "performance_only",
        "measurement_mode": "operator_only_encrypted_forward",
        "model_name_or_path": str(manifest["model_name_or_path"]),
        "context_len": int(manifest.get("context_len", 128)),
        "generate_len": int(manifest.get("generate_len", 1)),
    }
    stats_payload = {
        "task_id": str(manifest["task_id"]),
        "config_id": args.config_id,
        "performance_summary": {
            "runtime_seconds": float(runtime_seconds),
            "total_comm_bytes": int(comm_bytes),
            "total_comm_rounds": int(comm_rounds),
        },
        "measurement_mode": "operator_only_encrypted_forward",
        "runtime_report": runtime_report,
        "operator_only_runtime_report": operator_only_report,
    }
    write_json(output_dir / "stats.json", stats_payload)
    write_json(output_dir / "result.json", result_payload)


if __name__ == "__main__":
    main()
