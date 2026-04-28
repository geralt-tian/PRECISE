#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from approx_sensitivity_common import TEST_ROOT, markdown_table, format_float, load_json, write_json


TASKS = ["bert_sst2", "bert_qnli", "3dgs"]
CONFIGS = ["A1", "A2", "A3", "A4", "A5"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_root", type=str, required=True)
    parser.add_argument("--summary_dir", type=str, required=True)
    return parser.parse_args()


def _load_results(result_root: Path) -> Dict[str, Dict[str, object]]:
    loaded: Dict[str, Dict[str, object]] = {}
    for task in TASKS:
        for config in CONFIGS:
            result_path = result_root / "runs" / task / config / "result.json"
            if result_path.exists():
                loaded[f"{task}:{config}"] = load_json(result_path)
    return loaded


def _build_reference_row(task: str, payload: Dict[str, object]) -> List[object]:
    if task.startswith("bert"):
        return [
            task,
            "P0",
            format_float(payload.get("accuracy")),
            format_float(0.0),
            "n/a",
            "n/a",
        ]
    return [
        task,
        "P0",
        "n/a",
        "n/a",
        format_float(payload.get("avg_psnr_vs_gt"), 3),
        format_float(payload.get("avg_ssim_vs_gt"), 4),
    ]


def _build_reference_csv_row(task: str, payload: Dict[str, object]) -> Dict[str, object]:
    row: Dict[str, object] = {
        "task_id": task,
        "config_id": "P0",
        "sample_count": payload.get("sample_count"),
        "seed": payload.get("seed"),
        "runtime_seconds": payload.get("runtime_seconds"),
        "runner_backend": payload.get("runner_backend"),
        "task_deg": 0.0,
        "sensitivity": 0.0,
    }
    if task.startswith("bert"):
        row["accuracy"] = payload.get("accuracy")
        row["flip_rate_vs_P0"] = 0.0
    else:
        row["psnr_vs_gt"] = payload.get("avg_psnr_vs_gt")
        row["ssim_vs_gt"] = payload.get("avg_ssim_vs_gt")
        row["psnr_vs_P0"] = None
        row["ssim_vs_P0"] = None
    return row


def main() -> None:
    args = parse_args()
    result_root = Path(args.result_root)
    summary_dir = Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    doc_dir = TEST_ROOT / "doc" / "approx_sensitivity"
    doc_dir.mkdir(parents=True, exist_ok=True)

    references = {task: load_json(result_root / "reference" / task / "reference_summary.json") for task in TASKS}
    results = _load_results(result_root)

    task_table_rows: List[List[object]] = []
    operator_table_rows: List[List[object]] = []
    csv_rows: List[Dict[str, object]] = []

    for task in TASKS:
        reference_payload = references[task]
        task_table_rows.append(_build_reference_row(task, reference_payload))
        csv_rows.append(_build_reference_csv_row(task, reference_payload))
        for config in CONFIGS:
            payload = results.get(f"{task}:{config}")
            if payload is None:
                continue
            if task.startswith("bert"):
                task_table_rows.append(
                    [
                        task,
                        config,
                        format_float(payload.get("accuracy")),
                        format_float(payload.get("flip_rate_vs_P0")),
                        "n/a",
                        "n/a",
                    ]
                )
            else:
                task_table_rows.append(
                    [
                        task,
                        config,
                        "n/a",
                        "n/a",
                        format_float(payload.get("psnr_vs_gt"), 3),
                        format_float(payload.get("ssim_vs_gt"), 4),
                    ]
                )
            operator_table_rows.append(
                [
                    task,
                    config,
                    format_float(payload.get("softmax_rel_l2")),
                    format_float(payload.get("gelu_rel_l2")),
                    format_float(payload.get("operator_error")),
                    format_float(payload.get("task_deg")),
                    format_float(payload.get("sensitivity")),
                ]
            )
            csv_rows.append(
                {
                    key: value
                    for key, value in payload.items()
                    if isinstance(value, (str, int, float, bool)) or value is None
                }
            )

    sensitivity_by_task = {}
    for task in TASKS:
        task_payloads = [results[f"{task}:{config}"] for config in CONFIGS if f"{task}:{config}" in results]
        if not task_payloads:
            continue
        sensitivity_by_task[task] = sum(float(item["sensitivity"]) for item in task_payloads) / len(task_payloads)

    simple_sensitivities = [value for key, value in sensitivity_by_task.items() if key.startswith("bert")]
    conclusion_supported = False
    if "3dgs" in sensitivity_by_task and simple_sensitivities:
        conclusion_supported = sensitivity_by_task["3dgs"] > min(simple_sensitivities)

    summary_payload = {
        "references": references,
        "results": results,
        "sensitivity_by_task": sensitivity_by_task,
        "conclusion_supported": conclusion_supported,
        "conclusion_text": (
            "3DGS sensitivity is higher than at least one SHAFT simple task."
            if conclusion_supported
            else "Current runs do not support the intended sensitivity ranking."
        ),
    }
    write_json(summary_dir / "summary.json", summary_payload)

    with open(summary_dir / "all_results.csv", "w", encoding="utf-8", newline="") as handle:
        if csv_rows:
            fieldnames = sorted({key for row in csv_rows for key in row.keys()})
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    markdown_lines = [
        "# Approximation Sensitivity Summary",
        "",
        "- `P0` denotes the exact plaintext reference for each task.",
        f"- Conclusion supported: `{conclusion_supported}`",
        f"- Conclusion: {summary_payload['conclusion_text']}",
        "",
        "## Task Metrics",
        "",
        markdown_table(
            ["task", "config", "accuracy", "flip_rate_vs_P0", "psnr_vs_gt", "ssim_vs_gt"],
            task_table_rows,
        ),
        "",
        "## Operator Metrics",
        "",
        markdown_table(
            ["task", "config", "softmax_rel_l2", "gelu_rel_l2", "operator_error", "task_deg", "sensitivity"],
            operator_table_rows,
        ),
        "",
        "## Mean Sensitivity By Task",
        "",
        markdown_table(
            ["task", "mean_sensitivity"],
            [[task, format_float(value)] for task, value in sensitivity_by_task.items()],
        ),
        "",
    ]
    markdown_text = "\n".join(markdown_lines)
    (summary_dir / "summary.md").write_text(markdown_text, encoding="utf-8")
    (doc_dir / "summary.md").write_text(markdown_text, encoding="utf-8")


if __name__ == "__main__":
    main()
