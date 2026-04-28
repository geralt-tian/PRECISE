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


def _rk2_method_name(row: Dict[str, object]) -> str:
    clip_lower = float(row["clip_lower"])
    public_shift = float(row["public_shift"])
    lower_tag = str(int(clip_lower)) if clip_lower.is_integer() else str(clip_lower).replace(".", "p")
    shift_tag = str(int(public_shift)) if public_shift.is_integer() else str(public_shift).replace(".", "p")
    return f"rk2_32_clip{lower_tag}_shift{shift_tag}"


def _load_frozen_rows(reference_psnr: float, reference_ssim: float, ode_root: Path, recip_root: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []

    ode = load_json(ode_root / "runs" / "3dgs" / "shaft" / "result.json")
    rows.append(
        {
            "row_type": "frozen",
            "display": "ode + fourier",
            "config_id": str(ode["config_id"]),
            "gelu_method": str(ode.get("gelu_method", "fourier")),
            "softmax_method": str(ode.get("softmax_method", "ode")),
            "clip_lower": None,
            "public_shift": None,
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
                "row_type": "frozen",
                "display": display,
                "config_id": str(payload["config_id"]),
                "gelu_method": str(payload.get("gelu_method", "rk8" if "rk8" in rel else "degree14")),
                "softmax_method": str(payload.get("softmax_method", "reciprocal")),
                "clip_lower": None,
                "public_shift": None,
                "psnr": float(payload["psnr_vs_gt"]),
                "ssim": float(payload["ssim_vs_gt"]),
                "psnr_drop_vs_p0": reference_psnr - float(payload["psnr_vs_gt"]),
                "ssim_drop_vs_p0": reference_ssim - float(payload["ssim_vs_gt"]),
            }
        )

    return rows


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
        row = {
            "config_id": str(data["config_id"]),
            "gelu_method": str(data["gelu_method"]),
            "softmax_method": str(data["softmax_method"]),
            "clip_lower": float(data["softmax_clip_lower"]),
            "clip_upper": float(data["softmax_clip_upper"]),
            "public_shift": float(data["softmax_public_shift"]),
            "rk2_iter": int(data["softmax_rk2_iter_num"]),
            "psnr": float(data["psnr_vs_gt"]),
            "ssim": float(data["ssim_vs_gt"]),
            "psnr_drop_vs_p0": reference_psnr - float(data["psnr_vs_gt"]),
            "ssim_drop_vs_p0": reference_ssim - float(data["ssim_vs_gt"]),
            "operator_error": float(data["operator_error"]),
            "softmax_rel_l2": float(data["softmax_rel_l2"]),
            "gelu_rel_l2": float(data["gelu_rel_l2"]),
        }
        method_name = _rk2_method_name(row)
        q16 = q16_methods[method_name]
        row.update(
            {
                "mean_ulp": float(q16["mean_ulp"]),
                "max_ulp": int(q16["max_ulp"]),
                "row_argmax_mismatch_rate": float(q16["row_argmax_mismatch_rate"]),
                "row_max_ulp_p90": float(q16["row_max_ulp_p90"]),
                "row_max_ulp_p99": float(q16["row_max_ulp_p99"]),
            }
        )
        quality_rows.append(row)

    with open(args.summary_dir / "rk2_sweep_quality.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(quality_rows[0].keys()))
        writer.writeheader()
        writer.writerows(quality_rows)
    write_json(args.summary_dir / "rk2_sweep_quality.json", {"rows": quality_rows})

    q16_rows = []
    for row in quality_rows:
        q16_rows.append(
            {
                "config_id": row["config_id"],
                "gelu_method": row["gelu_method"],
                "clip_lower": row["clip_lower"],
                "public_shift": row["public_shift"],
                "mean_ulp": row["mean_ulp"],
                "max_ulp": row["max_ulp"],
                "row_argmax_mismatch_rate": row["row_argmax_mismatch_rate"],
                "row_max_ulp_p90": row["row_max_ulp_p90"],
                "row_max_ulp_p99": row["row_max_ulp_p99"],
            }
        )
    with open(args.summary_dir / "rk2_sweep_q16.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(q16_rows[0].keys()))
        writer.writeheader()
        writer.writerows(q16_rows)
    write_json(args.summary_dir / "rk2_sweep_q16.json", {"rows": q16_rows, "logit_stats": q16_summary["logit_stats"]})

    best_rk8 = _pick_best([row for row in quality_rows if row["gelu_method"] == "rk8"])
    best_degree14 = _pick_best([row for row in quality_rows if row["gelu_method"] == "degree14"])
    frozen_rows = _load_frozen_rows(reference_psnr, reference_ssim, args.ode_root, args.recip_root)

    paper_rows = [
        {
            "display": "P0",
            "psnr": reference_psnr,
            "ssim": reference_ssim,
            "psnr_drop_vs_p0": 0.0,
            "ssim_drop_vs_p0": 0.0,
            "clip_lower": None,
            "public_shift": None,
            "mean_ulp": None,
            "row_argmax_mismatch_rate": None,
        },
        *frozen_rows,
        {
            "display": "best rk2 + rk8",
            **{k: best_rk8[k] for k in ["config_id", "clip_lower", "public_shift", "psnr", "ssim", "psnr_drop_vs_p0", "ssim_drop_vs_p0", "mean_ulp", "row_argmax_mismatch_rate"]},
        },
        {
            "display": "best rk2 + degree14",
            **{k: best_degree14[k] for k in ["config_id", "clip_lower", "public_shift", "psnr", "ssim", "psnr_drop_vs_p0", "ssim_drop_vs_p0", "mean_ulp", "row_argmax_mismatch_rate"]},
        },
    ]

    with open(args.summary_dir / "paper_table.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "display",
                "config_id",
                "clip_lower",
                "public_shift",
                "psnr",
                "ssim",
                "psnr_drop_vs_p0",
                "ssim_drop_vs_p0",
                "mean_ulp",
                "row_argmax_mismatch_rate",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(paper_rows)

    summary = {
        "reference": {"psnr": reference_psnr, "ssim": reference_ssim},
        "best_rk8": best_rk8,
        "best_degree14": best_degree14,
        "paper_rows": paper_rows,
    }
    write_json(args.summary_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
