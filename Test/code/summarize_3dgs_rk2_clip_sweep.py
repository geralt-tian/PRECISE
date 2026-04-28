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
    parser.add_argument("--summary-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    reference = load_json(args.reference_dir / "reference_summary.json")
    ref_psnr = float(reference["avg_psnr_vs_gt"])
    ref_ssim = float(reference["avg_ssim_vs_gt"])

    rows: List[Dict[str, object]] = []
    for result_path in sorted((args.result_root / "runs" / "3dgs").glob("*/result.json")):
        data = load_json(result_path)
        row = {
            "config_id": str(data["config_id"]),
            "gelu_method": str(data["config_id"]).split("_")[1],
            "clip_lower": float(data["softmax_clip_lower"]),
            "clip_upper": float(data["softmax_clip_upper"]),
            "rk2_iter": int(data["softmax_rk2_iter_num"]),
            "psnr": float(data["psnr_vs_gt"]),
            "ssim": float(data["ssim_vs_gt"]),
            "psnr_drop_vs_p0": ref_psnr - float(data["psnr_vs_gt"]),
            "ssim_drop_vs_p0": ref_ssim - float(data["ssim_vs_gt"]),
            "operator_error": float(data["operator_error"]),
            "softmax_rel_l2": float(data["softmax_rel_l2"]),
            "gelu_rel_l2": float(data["gelu_rel_l2"]),
        }
        rows.append(row)

    with open(args.summary_dir / "paper_table.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    write_json(
        args.summary_dir / "summary.json",
        {
            "reference_psnr": ref_psnr,
            "reference_ssim": ref_ssim,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
