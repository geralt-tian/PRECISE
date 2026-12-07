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
from typing import List

import torch
from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parents[3]
PATCH_CODE_ROOT = Path(__file__).resolve().parent
BASE_TEST_CODE_ROOT = REPO_ROOT / "PRECISE" / "Test" / "code"
SHAFT_ROOT = REPO_ROOT / "SHAFT"
for entry in (PATCH_CODE_ROOT, BASE_TEST_CODE_ROOT, SHAFT_ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from approx_sensitivity_common import (
    load_json,
    write_json,
)
from bert_task_common import TASK_TO_KEYS


SHAFT_TEXT_ROOT = SHAFT_ROOT / "examples" / "text-classification"
SHAFT_PRIVATE_ENTRYPOINT = SHAFT_TEXT_ROOT / "run_glue_private.py"
RUNNER_BACKEND = "shaft_run_glue_private_wrapper_multitask_perf_v1"

COMM_RE = re.compile(
    r"comm byte:\s*([0-9]+(?:\.[0-9]+)?)\s*([KMG]?B)\s*,\s*round:\s*([0-9]+)",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--reference_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--config_id", type=str, required=True)
    parser.add_argument("--approx_profile", type=str, choices=["shaft", "ours"], required=True)
    parser.add_argument("--softmax_method", type=str, required=True)
    parser.add_argument("--gelu_method", type=str, required=True)
    parser.add_argument("--relu_method", type=str, default="original")
    parser.add_argument("--precision_bits", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--softmax_rk2_iter", type=int, default=8)
    parser.add_argument("--gelu_rk8_compare_bitwidth", type=int, default=32)
    parser.add_argument("--use_cuda", action="store_true")
    return parser.parse_args()


def _write_validation_subset(manifest: dict, output_dir: Path) -> Path:
    task_name = str(manifest["task_name"])
    indices = [int(index) for index in manifest["indices"]]
    sentence1_key, sentence2_key = TASK_TO_KEYS[task_name]

    raw_datasets = load_dataset("nyu-mll/glue", task_name)
    validation_key = "validation_matched" if task_name == "mnli" else "validation"
    selected_dataset = raw_datasets[validation_key].select(indices)

    records = []
    for record in selected_dataset:
        subset_record = {
            sentence1_key: record[sentence1_key],
            "label": int(record["label"]),
        }
        if sentence2_key is not None:
            subset_record[sentence2_key] = record[sentence2_key]
        records.append(subset_record)

    output_path = output_dir / "validation_subset.json"
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False)
    return output_path

def _build_env(
    *,
    output_dir: Path,
    approx_profile: str,
    softmax_method: str,
    gelu_method: str,
    relu_method: str,
    precision_bits: int,
    softmax_rk2_iter: int,
    gelu_rk8_compare_bitwidth: int,
    use_cuda: bool,
) -> dict:
    env = os.environ.copy()
    pythonpath_entries = [str(PATCH_CODE_ROOT), str(BASE_TEST_CODE_ROOT), str(SHAFT_ROOT)]
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    env["MPCA_CRYPTEN_COMPAT_ENABLE"] = "1"

    enable_operator_config = approx_profile == "ours" or not (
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
        if softmax_method == "rk2":
            env["MPCA_SOFTMAX_RK2_ITER"] = str(int(softmax_rk2_iter))
            env["MPCA_SOFTMAX_RK2_USE_32BIT_COMPARE"] = "1"
        if gelu_method in ("rk8", "degree14"):
            env["MPCA_GELU_RK8_COMPARE_BITWIDTH"] = str(int(gelu_rk8_compare_bitwidth))
        if gelu_method == "degree16":
            env["MPCA_GELU_DEGREE16_COMPARE_BITWIDTH"] = "13"

    env["MPCA_RUNTIME_REPORT_PATH"] = str(output_dir / "runtime_report.json")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["MPCA_VALIDATION_FILE_PATCH_ENABLE"] = "1"
    return env


def _build_command(
    manifest: dict,
    args: argparse.Namespace,
    stock_output_dir: Path,
    validation_file: Path,
) -> List[str]:
    command = [
        sys.executable,
        str(SHAFT_PRIVATE_ENTRYPOINT),
        "--validation_file",
        str(validation_file),
        "--model_name_or_path",
        str(manifest["model_name_or_path"]),
        "--output_dir",
        str(stock_output_dir),
        "--num_data",
        "1",
        "--per_device_eval_batch_size",
        str(int(args.batch_size)),
        "--max_length",
        str(int(manifest.get("max_length", 128))),
        "--seed",
        str(int(args.seed)),
    ]
    if bool(manifest.get("pad_to_max_length", True)):
        command.append("--pad_to_max_length")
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


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        output_dir / "config_snapshot.json",
        {
            "task_id": str(manifest["task_id"]),
            "config_id": args.config_id,
            "approx_profile": args.approx_profile,
            "crypten_compat_patch": True,
            "measurement_mode": "single_sample_subset_num_data1",
            "subset_indices": [int(index) for index in manifest.get("indices", [])],
            "softmax_method": args.softmax_method,
            "gelu_method": args.gelu_method,
            "relu_method": args.relu_method,
            "precision_bits": int(args.precision_bits),
            "seed": int(args.seed),
            "batch_size": int(args.batch_size),
            "softmax_rk2_iter": int(args.softmax_rk2_iter),
            "gelu_rk8_compare_bitwidth": int(args.gelu_rk8_compare_bitwidth),
            "use_cuda": bool(args.use_cuda and torch.cuda.is_available()),
        },
    )

    stock_output_dir = output_dir / "shaft_private"
    stock_output_dir.mkdir(parents=True, exist_ok=True)
    validation_file = _write_validation_subset(manifest, stock_output_dir)
    run_log_path = output_dir / "run.log"

    env = _build_env(
        output_dir=output_dir,
        approx_profile=args.approx_profile,
        softmax_method=args.softmax_method,
        gelu_method=args.gelu_method,
        relu_method=args.relu_method,
        precision_bits=args.precision_bits,
        softmax_rk2_iter=args.softmax_rk2_iter,
        gelu_rk8_compare_bitwidth=args.gelu_rk8_compare_bitwidth,
        use_cuda=bool(args.use_cuda and torch.cuda.is_available()),
    )
    command = _build_command(manifest, args, stock_output_dir, validation_file)

    start_time = time.time()
    with open(run_log_path, "w", encoding="utf-8") as log_handle:
        subprocess.run(
            command,
            cwd=str(SHAFT_TEXT_ROOT),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=True,
        )
    runtime_seconds = time.time() - start_time

    runtime_report_path = output_dir / "runtime_report.json"
    runtime_report = _load_runtime_report(runtime_report_path)

    comm_bytes, comm_rounds = _extract_comm_from_log(run_log_path)
    if comm_bytes <= 0 or comm_rounds <= 0:
        comm_bytes = int(runtime_report.get("comm_bytes", 0) or 0)
        comm_rounds = int(runtime_report.get("comm_rounds", 0) or 0)
    if comm_bytes <= 0 or comm_rounds <= 0:
        raise RuntimeError(
            f"Failed to collect BERT communication stats for {args.config_id}: "
            f"runtime_report={runtime_report_path}"
        )

    result_payload = {
        "task_id": "bert_qnli",
        "config_id": args.config_id,
        "seed": int(args.seed),
        "sample_count": 1,
        "runtime_seconds": float(runtime_seconds),
        "comm_bytes": int(comm_bytes),
        "comm_rounds": int(comm_rounds),
        "runner_backend": RUNNER_BACKEND,
        "task_kind": "performance_only",
        "task_name": str(manifest["task_name"]),
        "seq_len": int(manifest.get("max_length", 128)),
    }
    stats_payload = {
        "task_id": "bert_qnli",
        "config_id": args.config_id,
        "performance_summary": {
            "runtime_seconds": float(runtime_seconds),
            "total_comm_bytes": int(comm_bytes),
            "total_comm_rounds": int(comm_rounds),
        },
        "runtime_report": runtime_report,
    }
    write_json(output_dir / "stats.json", stats_payload)
    write_json(output_dir / "result.json", result_payload)


if __name__ == "__main__":
    main()
