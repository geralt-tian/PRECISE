#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from approx_sensitivity_common import load_json, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--ode-root", type=Path, required=True)
    parser.add_argument("--recip-root", type=Path, required=True)
    parser.add_argument("--q16-json", type=Path, required=True)
    parser.add_argument("--summary-dir", type=Path, required=True)
    return parser.parse_args()


def _load_frozen_rows(reference_psnr: float, reference_ssim: float, ode_root: Path, recip_root: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    ode = load_json(ode_root / "runs" / "3dgs" / "shaft" / "result.json")
    rows.append(
        {
            "display": "ode + fourier",
            "config_id": str(ode["config_id"]),
            "psnr": float(ode["psnr_vs_gt"]),
            "ssim": float(ode["ssim_vs_gt"]),
            "psnr_drop_vs_p0": reference_psnr - float(ode["psnr_vs_gt"]),
            "ssim_drop_vs_p0": reference_ssim - float(ode["ssim_vs_gt"]),
        }
    )
    for rel, display in [
        ("runs/3dgs/recip_rk8/result.json", "reciprocal + rk8"),
        ("runs/3dgs/recip_degree14/result.json", "reciprocal + degree14"),
    ]:
        payload = load_json(recip_root / rel)
        rows.append(
            {
                "display": display,
                "config_id": str(payload["config_id"]),
                "psnr": float(payload["psnr_vs_gt"]),
                "ssim": float(payload["ssim_vs_gt"]),
                "psnr_drop_vs_p0": reference_psnr - float(payload["psnr_vs_gt"]),
                "ssim_drop_vs_p0": reference_ssim - float(payload["ssim_vs_gt"]),
            }
        )
    return rows


def _pick_best(rows: List[Dict[str, object]]) -> Dict[str, object]:
    return sorted(
        rows,
        key=lambda row: (
            -float(row["psnr"]),
            -float(row["ssim"]),
            float(row["row_argmax_mismatch_rate"]),
            float(row["mean_ulp"]),
        ),
    )[0]


def main() -> None:
    args = parse_args()
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    reference = load_json(args.reference_dir / "reference_summary.json")
    reference_psnr = float(reference["avg_psnr_vs_gt"])
    reference_ssim = float(reference["avg_ssim_vs_gt"])
    q16_summary = load_json(args.q16_json)
    q16_methods = q16_summary["methods"]

    quality_rows: List[Dict[str, object]] = []
    for result_path in sorted((args.result_root / "runs" / "3dgs").glob("*/result.json")):
        data = load_json(result_path)
        variant = str(data["softmax_rk2_variant"])
        q16 = q16_methods[f"rk2_{variant}"]
        row = {
            "config_id": str(data["config_id"]),
            "variant": variant,
            "gelu_method": str(data["gelu_method"]),
            "psnr": float(data["psnr_vs_gt"]),
            "ssim": float(data["ssim_vs_gt"]),
            "psnr_drop_vs_p0": reference_psnr - float(data["psnr_vs_gt"]),
            "ssim_drop_vs_p0": reference_ssim - float(data["ssim_vs_gt"]),
            "mean_ulp": float(q16["mean_ulp"]),
            "max_ulp": int(q16["max_ulp"]),
            "row_argmax_mismatch_rate": float(q16["row_argmax_mismatch_rate"]),
            "row_max_ulp_p90": float(q16["row_max_ulp_p90"]),
            "row_max_ulp_p99": float(q16["row_max_ulp_p99"]),
        }
        quality_rows.append(row)

    with open(args.summary_dir / "rk2_sweep_quality.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(quality_rows[0].keys()))
        writer.writeheader()
        writer.writerows(quality_rows)
    write_json(args.summary_dir / "rk2_sweep_quality.json", {"rows": quality_rows})

    q16_rows = []
    for method, stats in sorted(q16_methods.items()):
        q16_rows.append(
            {
                "method": method,
                "mean_ulp": float(stats["mean_ulp"]),
                "max_ulp": int(stats["max_ulp"]),
                "row_argmax_mismatch_rate": float(stats["row_argmax_mismatch_rate"]),
                "row_max_ulp_p90": float(stats["row_max_ulp_p90"]),
                "row_max_ulp_p99": float(stats["row_max_ulp_p99"]),
            }
        )
    with open(args.summary_dir / "rk2_sweep_q16.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(q16_rows[0].keys()))
        writer.writeheader()
        writer.writerows(q16_rows)
    write_json(args.summary_dir / "rk2_sweep_q16.json", {"rows": q16_rows})

    baseline_rk8 = next(row for row in quality_rows if row["gelu_method"] == "rk8" and row["variant"] == "baseline")
    baseline_degree14 = next(row for row in quality_rows if row["gelu_method"] == "degree14" and row["variant"] == "baseline")
    best_rk8 = _pick_best([row for row in quality_rows if row["gelu_method"] == "rk8"])
    best_degree14 = _pick_best([row for row in quality_rows if row["gelu_method"] == "degree14"])

    paper_rows = [
        {"display": "P0", "config_id": "P0", "psnr": reference_psnr, "ssim": reference_ssim, "psnr_drop_vs_p0": 0.0, "ssim_drop_vs_p0": 0.0, "variant": None, "mean_ulp": None, "row_argmax_mismatch_rate": None},
        *_load_frozen_rows(reference_psnr, reference_ssim, args.ode_root, args.recip_root),
        {"display": "current rk2 baseline + rk8", **baseline_rk8},
        {"display": "current rk2 baseline + degree14", **baseline_degree14},
        {"display": "best shared rk2 + rk8", **best_rk8},
        {"display": "best shared rk2 + degree14", **best_degree14},
    ]
    with open(args.summary_dir / "paper_table.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["display", "config_id", "variant", "psnr", "ssim", "psnr_drop_vs_p0", "ssim_drop_vs_p0", "mean_ulp", "row_argmax_mismatch_rate"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(paper_rows)

    shared_scores = {}
    for variant in sorted({row["variant"] for row in quality_rows}):
        rk8_row = next(row for row in quality_rows if row["gelu_method"] == "rk8" and row["variant"] == variant)
        d14_row = next(row for row in quality_rows if row["gelu_method"] == "degree14" and row["variant"] == variant)
        shared_scores[variant] = {
            "avg_psnr": 0.5 * (float(rk8_row["psnr"]) + float(d14_row["psnr"])),
            "avg_ssim": 0.5 * (float(rk8_row["ssim"]) + float(d14_row["ssim"])),
            "avg_row_argmax_mismatch_rate": 0.5 * (float(rk8_row["row_argmax_mismatch_rate"]) + float(d14_row["row_argmax_mismatch_rate"])),
            "avg_mean_ulp": 0.5 * (float(rk8_row["mean_ulp"]) + float(d14_row["mean_ulp"])),
        }
    best_shared_variant = sorted(
        shared_scores.items(),
        key=lambda item: (-item[1]["avg_psnr"], -item[1]["avg_ssim"], item[1]["avg_row_argmax_mismatch_rate"], item[1]["avg_mean_ulp"]),
    )[0]

    write_json(
        args.summary_dir / "summary.json",
        {
            "reference": {"psnr": reference_psnr, "ssim": reference_ssim},
            "best_shared_variant": {"variant": best_shared_variant[0], **best_shared_variant[1]},
            "shared_scores": shared_scores,
            "best_rk8": best_rk8,
            "best_degree14": best_degree14,
        },
    )


if __name__ == "__main__":
    main()
