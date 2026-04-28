#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
BASE_TEST_CODE_ROOT = REPO_ROOT / "PRECISE" / "Test" / "code"
if str(BASE_TEST_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(BASE_TEST_CODE_ROOT))

from approx_sensitivity_common import (
    aggregate_mean,
    build_result_payload,
    ensure_dir,
    load_json,
    render_task_degradation,
    sensitivity,
    write_json,
)
from gs_task_common import evaluate_render_metrics, load_subject_entries


PATCH_CODE_ROOT = REPO_ROOT / "PRECISE" / "Test" / "code_degree14_e2e"
SHAFT_ROOT = REPO_ROOT / "SHAFT"
ENCRYPTED_ENTRYPOINT = PATCH_CODE_ROOT / "test_full_encrypted_with_decoder_degree14_fix16.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--reference_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--config_id", type=str, required=True)
    parser.add_argument("--softmax_method", type=str, required=True)
    parser.add_argument("--gelu_method", type=str, required=True)
    parser.add_argument("--relu_method", type=str, required=True)
    parser.add_argument("--precision_bits", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--softmax_ode_iter", type=int, default=16)
    parser.add_argument("--softmax_rk2_iter", type=int, default=8)
    parser.add_argument(
        "--softmax_rk2_use_32bit_compare",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--reciprocal_nr_iters", type=int, default=10)
    parser.add_argument("--gelu_rk8_compare_bitwidth", type=int, default=32)
    parser.add_argument("--gelu_fs_terms", type=int, default=8)
    parser.add_argument("--softmax_clip_upper", type=float, default=None)
    parser.add_argument("--softmax_clip_lower", type=float, default=None)
    parser.add_argument("--use_cuda", action="store_true")
    return parser.parse_args()


def _run_single_subject(
    *,
    subject_entry: Dict[str, object],
    reference_dir: Path,
    output_dir: Path,
    softmax_method: str,
    gelu_method: str,
    relu_method: str,
    precision_bits: int,
    seed: int,
    softmax_ode_iter: int,
    softmax_rk2_iter: int,
    softmax_rk2_use_32bit_compare: bool,
    reciprocal_nr_iters: int,
    gelu_rk8_compare_bitwidth: int,
    gelu_fs_terms: int,
    softmax_clip_upper: float | None,
    softmax_clip_lower: float | None,
    use_cuda: bool,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    pythonpath_entries = [str(PATCH_CODE_ROOT), str(BASE_TEST_CODE_ROOT), str(SHAFT_ROOT)]
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

    env["MPCA_OPERATOR_TAP_ENABLE"] = "1"
    env["MPCA_OPERATOR_TAP_MODE"] = "compare"
    env["MPCA_OPERATOR_TAP_REFERENCE_DIR"] = str(reference_dir / "operator_reference")
    env["MPCA_OPERATOR_TAP_STRICT"] = "1"
    env["MPCA_OPERATOR_SAMPLE_KEY"] = str(subject_entry["subject_id"])
    env["MPCA_OPERATOR_TAP_REPORT_PATH"] = str(output_dir / "operator_metrics.json")

    command = [
        sys.executable,
        str(ENCRYPTED_ENTRYPOINT),
        "--image",
        str(subject_entry["input_image"]),
        "--output_dir",
        str(output_dir),
        "--precision_bits",
        str(int(precision_bits)),
        "--softmax_method",
        softmax_method,
        "--gelu_method",
        gelu_method,
        "--relu_method",
        relu_method,
        "--seed",
        str(int(seed)),
        "--softmax_ode_iter",
        str(int(softmax_ode_iter)),
        "--gelu_rk8_compare_bitwidth",
        str(int(gelu_rk8_compare_bitwidth)),
        "--reciprocal_nr_iters",
        str(int(reciprocal_nr_iters)),
    ]
    if softmax_method == "rk2":
        command.extend(["--softmax_rk2_iter", str(int(softmax_rk2_iter))])
        if softmax_rk2_use_32bit_compare:
            command.append("--softmax_rk2_use_32bit_compare")
        else:
            command.append("--no-softmax_rk2_use_32bit_compare")
    if softmax_method in {"ode", "rk2"}:
        if softmax_clip_upper is not None:
            command.extend(["--softmax_clip_upper", str(float(softmax_clip_upper))])
        if softmax_clip_lower is not None:
            command.extend(["--softmax_clip_lower", str(float(softmax_clip_lower))])
    if gelu_method == "fourier":
        command.extend(["--gelu_fs_terms", str(int(gelu_fs_terms))])
    if use_cuda and torch.cuda.is_available():
        command.append("--use_cuda")

    log_path = output_dir / "run.log"
    with open(log_path, "w", encoding="utf-8") as log_handle:
        subprocess.run(
            command,
            env=env,
            cwd=str(REPO_ROOT),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=True,
        )

    stats_path = output_dir / "stats.json"
    ply_path = output_dir / "splats.ply"
    operator_metrics_path = output_dir / "operator_metrics.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"missing stats.json after encrypted 3DGS run: {stats_path}")
    if not ply_path.exists():
        raise FileNotFoundError(f"missing splats.ply after encrypted 3DGS run: {ply_path}")
    if not operator_metrics_path.exists():
        raise FileNotFoundError(f"missing operator_metrics.json after encrypted 3DGS run: {operator_metrics_path}")

    stats = load_json(stats_path)
    operator_metrics = load_json(operator_metrics_path)
    render_metrics = evaluate_render_metrics(
        current_ply=ply_path,
        reference_ply=reference_dir / subject_entry["subject_id"] / "splats.ply",
        subject_root=subject_entry["subject_root"],
        qualitative_dir=(output_dir / "qualitative") if str(subject_entry["subject_id"]) == "128" else None,
    )
    payload = {
        "subject_id": str(subject_entry["subject_id"]),
        "input_image": str(subject_entry["input_image"]),
        "stats": stats,
        "operator_metrics": operator_metrics,
        "render_metrics": render_metrics,
    }
    write_json(output_dir / "subject_result.json", payload)
    return payload


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    reference_dir = Path(args.reference_dir)
    output_dir = ensure_dir(args.output_dir)
    reference_summary = load_json(reference_dir / "reference_summary.json")

    subject_entries = load_subject_entries(manifest)
    per_subject_results: List[Dict[str, object]] = []
    start_time = time.time()

    for entry in subject_entries:
        subject_output_dir = output_dir / "subjects" / str(entry["subject_id"])
        per_subject_results.append(
            _run_single_subject(
                subject_entry=entry,
                reference_dir=reference_dir,
                output_dir=subject_output_dir,
                softmax_method=args.softmax_method,
                gelu_method=args.gelu_method,
                relu_method=args.relu_method,
                precision_bits=args.precision_bits,
                seed=args.seed,
                softmax_ode_iter=args.softmax_ode_iter,
                softmax_rk2_iter=args.softmax_rk2_iter,
                softmax_rk2_use_32bit_compare=bool(args.softmax_rk2_use_32bit_compare),
                reciprocal_nr_iters=args.reciprocal_nr_iters,
                gelu_rk8_compare_bitwidth=args.gelu_rk8_compare_bitwidth,
                gelu_fs_terms=args.gelu_fs_terms,
                softmax_clip_upper=args.softmax_clip_upper,
                softmax_clip_lower=args.softmax_clip_lower,
                use_cuda=bool(args.use_cuda),
            )
        )

    def _weighted_metric(metric_name: str, weight_name: str) -> float:
        weights = [int(item["operator_metrics"].get(weight_name, 0) or 0) for item in per_subject_results]
        total = sum(weights)
        if total == 0:
            return 0.0
        return sum(
            float(item["operator_metrics"].get(metric_name, 0.0) or 0.0) * weight
            for item, weight in zip(per_subject_results, weights)
        ) / total

    total_comm_bytes = sum(int(item["stats"]["performance_summary"]["total_comm_bytes"]) for item in per_subject_results)
    total_comm_rounds = sum(int(item["stats"]["performance_summary"]["total_comm_rounds"]) for item in per_subject_results)
    total_softmax_numel = sum(int(item["operator_metrics"].get("softmax_numel", 0) or 0) for item in per_subject_results)
    total_gelu_numel = sum(int(item["operator_metrics"].get("gelu_numel", 0) or 0) for item in per_subject_results)

    operator_metrics = {
        "softmax_rel_l2": _weighted_metric("softmax_rel_l2", "softmax_numel"),
        "softmax_mae": _weighted_metric("softmax_mae", "softmax_numel"),
        "softmax_numel": total_softmax_numel,
        "gelu_rel_l2": _weighted_metric("gelu_rel_l2", "gelu_numel"),
        "gelu_mae": _weighted_metric("gelu_mae", "gelu_numel"),
        "gelu_numel": total_gelu_numel,
    }
    total_operator_numel = total_softmax_numel + total_gelu_numel
    operator_metrics["operator_error"] = 0.0
    if total_operator_numel > 0:
        operator_metrics["operator_error"] = (
            operator_metrics["softmax_rel_l2"] * total_softmax_numel
            + operator_metrics["gelu_rel_l2"] * total_gelu_numel
        ) / total_operator_numel

    avg_psnr_vs_gt = aggregate_mean(item["render_metrics"]["avg_psnr_vs_gt"] for item in per_subject_results)
    avg_ssim_vs_gt = aggregate_mean(item["render_metrics"]["avg_ssim_vs_gt"] for item in per_subject_results)
    avg_psnr_vs_P0 = aggregate_mean(item["render_metrics"]["avg_psnr_vs_P0"] for item in per_subject_results)
    avg_ssim_vs_P0 = aggregate_mean(item["render_metrics"]["avg_ssim_vs_P0"] for item in per_subject_results)
    avg_reference_psnr_vs_gt = aggregate_mean(
        item["render_metrics"]["avg_reference_psnr_vs_gt"] for item in per_subject_results
    )
    avg_reference_ssim_vs_gt = aggregate_mean(
        item["render_metrics"]["avg_reference_ssim_vs_gt"] for item in per_subject_results
    )
    if avg_reference_psnr_vs_gt <= 0.0:
        avg_reference_psnr_vs_gt = float(reference_summary["avg_psnr_vs_gt"])
    if avg_reference_ssim_vs_gt <= 0.0:
        avg_reference_ssim_vs_gt = float(reference_summary["avg_ssim_vs_gt"])

    task_deg = render_task_degradation(
        psnr_vs_gt=avg_psnr_vs_gt,
        ssim_vs_gt=avg_ssim_vs_gt,
        reference_psnr_vs_gt=avg_reference_psnr_vs_gt,
        reference_ssim_vs_gt=avg_reference_ssim_vs_gt,
    )
    sensitivity_value = sensitivity(task_deg, float(operator_metrics["operator_error"]))

    result_payload = build_result_payload(
        task_id=str(manifest["task_id"]),
        config_id=args.config_id,
        seed=args.seed,
        sample_count=len(per_subject_results),
        task_metrics={
            "psnr_vs_gt": float(avg_psnr_vs_gt),
            "ssim_vs_gt": float(avg_ssim_vs_gt),
            "psnr_vs_P0": float(avg_psnr_vs_P0),
            "ssim_vs_P0": float(avg_ssim_vs_P0),
            "task_deg": float(task_deg),
            "sensitivity": float(sensitivity_value),
        },
        operator_metrics=operator_metrics,
        runtime_seconds=time.time() - start_time,
        comm_bytes=total_comm_bytes,
        comm_rounds=total_comm_rounds,
    )
    result_payload["experiment_config"] = {
        "softmax_method": args.softmax_method,
        "softmax_ode_iter": int(args.softmax_ode_iter),
        "softmax_rk2_iter": int(args.softmax_rk2_iter),
        "softmax_rk2_use_32bit_compare": bool(args.softmax_rk2_use_32bit_compare),
        "reciprocal_nr_iters": int(args.reciprocal_nr_iters),
        "gelu_method": args.gelu_method,
        "gelu_rk8_compare_bitwidth": int(args.gelu_rk8_compare_bitwidth),
        "gelu_fs_terms": int(args.gelu_fs_terms),
        "softmax_clip_upper": None if args.softmax_clip_upper is None else float(args.softmax_clip_upper),
        "softmax_clip_lower": None if args.softmax_clip_lower is None else float(args.softmax_clip_lower),
        "relu_method": args.relu_method,
        "precision_bits": int(args.precision_bits),
        "use_cuda": bool(args.use_cuda),
    }
    result_payload["reference_subset"] = {
        "reference_dir": str(reference_dir),
        "avg_reference_psnr_vs_gt": float(avg_reference_psnr_vs_gt),
        "avg_reference_ssim_vs_gt": float(avg_reference_ssim_vs_gt),
    }
    result_payload["subjects"] = per_subject_results
    write_json(output_dir / "result.json", result_payload)


if __name__ == "__main__":
    main()
