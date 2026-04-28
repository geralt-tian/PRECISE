#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from approx_sensitivity_common import load_json, markdown_table, write_json


TASKS = ["gpt2_len128", "vit_base224", "3dgs"]
CONFIGS = ["P0", "shaft", "degree14"]
TASK_DISPLAY = {
    "gpt2_len128": "GPT-2",
    "vit_base224": "ViT",
    "3dgs": "3DGS",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--summary-dir", type=Path, required=True)
    return parser.parse_args()


def _load_reference_metrics(result_root: Path, task: str) -> Dict[str, object]:
    return load_json(result_root / "reference" / task / "reference_summary.json")


def _load_run_metrics(result_root: Path, task: str, config: str) -> Dict[str, object]:
    return load_json(result_root / "runs" / task / config / "result.json")


def _task_row(task: str, config: str, payload: Dict[str, object], reference: Dict[str, object]) -> Dict[str, object]:
    if task == "3dgs":
        psnr = float(payload["avg_psnr_vs_gt"] if config == "P0" else payload["psnr_vs_gt"])
        ssim = float(payload["avg_ssim_vs_gt"] if config == "P0" else payload["ssim_vs_gt"])
        ref_psnr = float(reference["avg_psnr_vs_gt"])
        ref_ssim = float(reference["avg_ssim_vs_gt"])
        return {
            "Task": TASK_DISPLAY[task],
            "Config": config,
            "Accuracy": None,
            "AccuracyDrop": None,
            "PSNR": psnr,
            "PSNRDrop": 0.0 if config == "P0" else ref_psnr - psnr,
            "SSIM": ssim,
            "SSIMDrop": 0.0 if config == "P0" else ref_ssim - ssim,
        }

    acc = float(payload["accuracy"])
    ref_acc = float(reference["accuracy"])
    return {
        "Task": TASK_DISPLAY[task],
        "Config": config,
        "Accuracy": acc,
        "AccuracyDrop": 0.0 if config == "P0" else ref_acc - acc,
        "PSNR": None,
        "PSNRDrop": None,
        "SSIM": None,
        "SSIMDrop": None,
    }


def main() -> None:
    args = parse_args()
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    references = {task: _load_reference_metrics(args.result_root, task) for task in TASKS}
    rows: List[Dict[str, object]] = []

    for task in TASKS:
        rows.append(_task_row(task, "P0", references[task], references[task]))
        for config in ("shaft", "degree14"):
            payload = _load_run_metrics(args.result_root, task, config)
            rows.append(_task_row(task, config, payload, references[task]))

    gpt2_max_drop = max(float(row["AccuracyDrop"] or 0.0) for row in rows if row["Task"] == "GPT-2")
    vit_max_drop = max(float(row["AccuracyDrop"] or 0.0) for row in rows if row["Task"] == "ViT")
    d3_psnr_max_drop = max(float(row["PSNRDrop"] or 0.0) for row in rows if row["Task"] == "3DGS")
    d3_ssim_max_drop = max(float(row["SSIMDrop"] or 0.0) for row in rows if row["Task"] == "3DGS")

    conclusion_supported = (
        gpt2_max_drop <= 0.05
        and vit_max_drop <= 0.05
        and (d3_psnr_max_drop >= 0.5 or d3_ssim_max_drop >= 0.01)
    )

    summary_payload = {
        "rows": rows,
        "max_accuracy_drop": {
            "gpt2": gpt2_max_drop,
            "vit": vit_max_drop,
        },
        "max_quality_drop": {
            "3dgs_psnr": d3_psnr_max_drop,
            "3dgs_ssim": d3_ssim_max_drop,
        },
        "conclusion_supported": conclusion_supported,
        "conclusion_text": (
            "Current runs support the intended task-level robustness claim."
            if conclusion_supported
            else "Current runs do not support the intended task-level robustness claim."
        ),
    }
    write_json(args.summary_dir / "summary.json", summary_payload)

    with open(args.summary_dir / "paper_table.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    markdown_text = "\n".join(
        [
            "# Plaintext Task Metrics Summary",
            "",
            f"- Conclusion supported: `{conclusion_supported}`",
            f"- Conclusion: {summary_payload['conclusion_text']}",
            "",
            markdown_table(
                ["Task", "Config", "Accuracy", "AccuracyDrop", "PSNR", "PSNRDrop", "SSIM", "SSIMDrop"],
                [
                    [
                        row["Task"],
                        row["Config"],
                        "n/a" if row["Accuracy"] is None else f"{float(row['Accuracy']):.4f}",
                        "n/a" if row["AccuracyDrop"] is None else f"{float(row['AccuracyDrop']):.4f}",
                        "n/a" if row["PSNR"] is None else f"{float(row['PSNR']):.3f}",
                        "n/a" if row["PSNRDrop"] is None else f"{float(row['PSNRDrop']):.3f}",
                        "n/a" if row["SSIM"] is None else f"{float(row['SSIM']):.4f}",
                        "n/a" if row["SSIMDrop"] is None else f"{float(row['SSIMDrop']):.4f}",
                    ]
                    for row in rows
                ],
            ),
            "",
        ]
    )
    (args.summary_dir / "summary.md").write_text(markdown_text, encoding="utf-8")


if __name__ == "__main__":
    main()
