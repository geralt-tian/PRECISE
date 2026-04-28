#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import torch

import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
TEST_CODE = REPO_ROOT / "PRECISE" / "Test" / "code"
if str(TEST_CODE) not in sys.path:
    sys.path.insert(0, str(TEST_CODE))

from approx_sensitivity_common import aggregate_mean, ensure_dir, load_json, set_global_seed, write_json  # noqa: E402
from gs_task_common import build_engine, evaluate_render_metrics, load_subject_entries  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    output_dir = ensure_dir(args.output_dir)
    qualitative_dir = ensure_dir(output_dir / "qualitative")
    set_global_seed(args.seed)
    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"

    subject_entries = load_subject_entries(manifest)
    subject_results: List[Dict[str, object]] = []
    start_time = time.time()
    engine = build_engine(device)

    for entry in subject_entries:
        subject_id = str(entry["subject_id"])
        subject_output_dir = ensure_dir(output_dir / subject_id)
        results = engine.predict_from_image(str(entry["input_image"]))
        engine.save_results(results, str(subject_output_dir), save=True)

        metrics = evaluate_render_metrics(
            current_ply=subject_output_dir / "splats.ply",
            subject_root=entry["subject_root"],
            qualitative_dir=qualitative_dir if subject_id == subject_entries[0]["subject_id"] else None,
        )
        subject_payload = {
            "subject_id": subject_id,
            "input_image": str(entry["input_image"]),
            **metrics,
        }
        write_json(subject_output_dir / "metrics.json", subject_payload)
        subject_results.append(subject_payload)

    summary = {
        "task_id": manifest["task_id"],
        "config_id": "plaintext_fastavatar_direct",
        "seed": int(args.seed),
        "sample_count": len(subject_results),
        "runtime_seconds": float(time.time() - start_time),
        "avg_psnr_vs_gt": aggregate_mean(item["avg_psnr_vs_gt"] for item in subject_results),
        "avg_ssim_vs_gt": aggregate_mean(item["avg_ssim_vs_gt"] for item in subject_results),
        "subjects": subject_results,
        "qualitative_dir": str(qualitative_dir.resolve()),
        "runner_backend": "fastavatar_plaintext_direct_no_operator_patch",
    }
    write_json(output_dir / "reference_summary.json", summary)


if __name__ == "__main__":
    main()
