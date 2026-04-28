#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from approx_sensitivity_common import load_json, markdown_table, write_json


CONFIGS = ["P0", "shaft", "degree8", "degree14"]
CONFIG_DISPLAY = {
    "P0": "P0",
    "shaft": "ode + fourier",
    "degree8": "rk2 + rk8",
    "degree14": "rk2 + degree14",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--summary-dir", type=Path, required=True)
    return parser.parse_args()


def _reference_row(reference: Dict[str, object]) -> Dict[str, object]:
    return {
        "Config": "P0",
        "Display": CONFIG_DISPLAY["P0"],
        "PSNR": float(reference["avg_psnr_vs_gt"]),
        "SSIM": float(reference["avg_ssim_vs_gt"]),
        "PSNRDrop": 0.0,
        "SSIMDrop": 0.0,
        "OperatorError": None,
        "SoftmaxRelL2": None,
        "GeluRelL2": None,
        "SoftmaxODEIter": None,
        "SoftmaxRK2Iter": None,
    }


def _run_row(config_id: str, payload: Dict[str, object], reference: Dict[str, object]) -> Dict[str, object]:
    reference_psnr = float(reference["avg_psnr_vs_gt"])
    reference_ssim = float(reference["avg_ssim_vs_gt"])
    psnr = float(payload["psnr_vs_gt"])
    ssim = float(payload["ssim_vs_gt"])
    return {
        "Config": config_id,
        "Display": CONFIG_DISPLAY[config_id],
        "PSNR": psnr,
        "SSIM": ssim,
        "PSNRDrop": reference_psnr - psnr,
        "SSIMDrop": reference_ssim - ssim,
        "OperatorError": float(payload["operator_error"]),
        "SoftmaxRelL2": float(payload["softmax_rel_l2"]),
        "GeluRelL2": float(payload["gelu_rel_l2"]),
        "SoftmaxODEIter": int(payload["softmax_ode_iter_num"]),
        "SoftmaxRK2Iter": int(payload["softmax_rk2_iter_num"]),
    }


def _fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    args = parse_args()
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    reference = load_json(args.result_root / "reference" / "3dgs" / "reference_summary.json")
    rows: List[Dict[str, object]] = [_reference_row(reference)]
    for config_id in ("shaft", "degree8", "degree14"):
        payload = load_json(args.result_root / "runs" / "3dgs" / config_id / "result.json")
        rows.append(_run_row(config_id, payload, reference))

    summary = {
        "task": "3dgs",
        "result_root": str(args.result_root),
        "reference_psnr": float(reference["avg_psnr_vs_gt"]),
        "reference_ssim": float(reference["avg_ssim_vs_gt"]),
        "rows": rows,
    }
    write_json(args.summary_dir / "summary.json", summary)

    with open(args.summary_dir / "paper_table.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "Config",
                "Display",
                "PSNR",
                "SSIM",
                "PSNRDrop",
                "SSIMDrop",
                "OperatorError",
                "SoftmaxRelL2",
                "GeluRelL2",
                "SoftmaxODEIter",
                "SoftmaxRK2Iter",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    markdown = "\n".join(
        [
            "# 3DGS Plaintext Iter32 Summary",
            "",
            markdown_table(
                [
                    "Config",
                    "Display",
                    "PSNR",
                    "SSIM",
                    "PSNR drop vs P0",
                    "SSIM drop vs P0",
                    "Operator error",
                    "Softmax rel L2",
                    "GELU rel L2",
                    "ODE iter",
                    "RK2 iter",
                ],
                [
                    [
                        row["Config"],
                        row["Display"],
                        _fmt(row["PSNR"], 3),
                        _fmt(row["SSIM"], 4),
                        _fmt(row["PSNRDrop"], 3),
                        _fmt(row["SSIMDrop"], 4),
                        _fmt(row["OperatorError"], 4),
                        _fmt(row["SoftmaxRelL2"], 4),
                        _fmt(row["GeluRelL2"], 4),
                        _fmt(row["SoftmaxODEIter"], 0),
                        _fmt(row["SoftmaxRK2Iter"], 0),
                    ]
                    for row in rows
                ],
            ),
            "",
        ]
    )
    (args.summary_dir / "summary.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
