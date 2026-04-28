#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import torch

from approx_sensitivity_common import (
    aggregate_mean,
    build_result_payload,
    ensure_dir,
    load_json,
    render_task_degradation,
    sensitivity,
    write_json,
)
from gs_task_common import build_engine, evaluate_render_metrics, load_subject_entries
from plaintext_approx_runtime import PlaintextOperatorTap, patched_plaintext_approximations


RUNNER_BACKEND = "plaintext_approx_runner_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--reference_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--config_id", type=str, required=True)
    parser.add_argument("--softmax_method", type=str, required=True)
    parser.add_argument("--gelu_method", type=str, required=True)
    parser.add_argument("--softmax_ode_iter", type=int, default=32)
    parser.add_argument("--softmax_rk2_iter", type=int, default=32)
    parser.add_argument("--softmax_clip_upper", type=float, default=12.0)
    parser.add_argument("--softmax_clip_lower", type=float, default=-4.0)
    parser.add_argument("--softmax_public_shift", type=float, default=0.0)
    parser.add_argument("--softmax_rk2_variant", type=str, default="baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    reference_dir = Path(args.reference_dir)
    output_dir = ensure_dir(args.output_dir)
    reference_summary = load_json(reference_dir / "reference_summary.json")
    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"

    tap = PlaintextOperatorTap.compare(
        reference_dir=reference_dir / "operator_reference",
        report_path=output_dir / "operator_metrics.json",
        strict=True,
    )
    subject_entries = load_subject_entries(manifest)
    subject_results: List[Dict[str, object]] = []

    start_time = time.time()
    with patched_plaintext_approximations(
        softmax_method=args.softmax_method,
        gelu_method=args.gelu_method,
        softmax_ode_iter=args.softmax_ode_iter,
        softmax_rk2_iter=args.softmax_rk2_iter,
        softmax_clip_upper=args.softmax_clip_upper,
        softmax_clip_lower=args.softmax_clip_lower,
        softmax_public_shift=args.softmax_public_shift,
        softmax_rk2_variant=args.softmax_rk2_variant,
        tap=tap,
    ):
        engine = build_engine(device)

        for entry in subject_entries:
            subject_id = str(entry["subject_id"])
            subject_output_dir = ensure_dir(output_dir / "subjects" / subject_id)
            tap.set_sample_key(subject_id)
            results = engine.predict_from_image(str(entry["input_image"]))
            tap.set_sample_key(None)
            engine.save_results(results, str(subject_output_dir), save=True)

            render_metrics = evaluate_render_metrics(
                current_ply=subject_output_dir / "splats.ply",
                reference_ply=reference_dir / subject_id / "splats.ply",
                subject_root=entry["subject_root"],
                qualitative_dir=(subject_output_dir / "qualitative") if subject_id == "128" else None,
            )
            subject_payload = {
                "subject_id": subject_id,
                "input_image": str(entry["input_image"]),
                **render_metrics,
            }
            write_json(subject_output_dir / "subject_result.json", subject_payload)
            subject_results.append(subject_payload)

    operator_metrics = tap.finalize(
        extra={
            "task_id": manifest["task_id"],
            "config_id": args.config_id,
            "softmax_method": args.softmax_method,
            "gelu_method": args.gelu_method,
            "softmax_ode_iter_num": int(args.softmax_ode_iter),
            "softmax_rk2_iter_num": int(args.softmax_rk2_iter),
            "softmax_clip_upper": float(args.softmax_clip_upper),
            "softmax_clip_lower": float(args.softmax_clip_lower),
            "softmax_public_shift": float(args.softmax_public_shift),
            "softmax_rk2_variant": str(args.softmax_rk2_variant),
            "runner_backend": RUNNER_BACKEND,
        }
    )

    avg_psnr_vs_gt = aggregate_mean(item["avg_psnr_vs_gt"] for item in subject_results)
    avg_ssim_vs_gt = aggregate_mean(item["avg_ssim_vs_gt"] for item in subject_results)
    avg_psnr_vs_p0 = aggregate_mean(item["avg_psnr_vs_P0"] for item in subject_results)
    avg_ssim_vs_p0 = aggregate_mean(item["avg_ssim_vs_P0"] for item in subject_results)
    task_deg = render_task_degradation(
        psnr_vs_gt=avg_psnr_vs_gt,
        ssim_vs_gt=avg_ssim_vs_gt,
        reference_psnr_vs_gt=float(reference_summary["avg_psnr_vs_gt"]),
        reference_ssim_vs_gt=float(reference_summary["avg_ssim_vs_gt"]),
    )
    sensitivity_value = sensitivity(task_deg, float(operator_metrics["operator_error"]))

    result_payload = build_result_payload(
        task_id=str(manifest["task_id"]),
        config_id=args.config_id,
        seed=args.seed,
        sample_count=len(subject_results),
        task_metrics={
            "softmax_method": args.softmax_method,
            "gelu_method": args.gelu_method,
            "psnr_vs_gt": float(avg_psnr_vs_gt),
            "ssim_vs_gt": float(avg_ssim_vs_gt),
            "psnr_vs_P0": float(avg_psnr_vs_p0),
            "ssim_vs_P0": float(avg_ssim_vs_p0),
            "task_deg": float(task_deg),
            "sensitivity": float(sensitivity_value),
            "softmax_ode_iter_num": int(args.softmax_ode_iter),
            "softmax_rk2_iter_num": int(args.softmax_rk2_iter),
            "softmax_clip_upper": float(args.softmax_clip_upper),
            "softmax_clip_lower": float(args.softmax_clip_lower),
            "softmax_public_shift": float(args.softmax_public_shift),
            "softmax_rk2_variant": str(args.softmax_rk2_variant),
            "runner_backend": RUNNER_BACKEND,
        },
        operator_metrics=operator_metrics,
        runtime_seconds=time.time() - start_time,
    )
    result_payload["subjects"] = subject_results
    write_json(output_dir / "result.json", result_payload)


if __name__ == "__main__":
    main()
