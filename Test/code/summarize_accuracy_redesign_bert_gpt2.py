#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from approx_sensitivity_common import format_float, load_json, markdown_table, write_json


BERT_TASKS = ["bert_sst2", "bert_qnli", "bert_rte", "bert_cola"]
GPT2_TASKS = ["gpt2_lambada", "gpt2_wikitext103"]
TASKS = BERT_TASKS + GPT2_TASKS
CONFIGS = ["shaft", "ours_rk8", "ours_degree14"]

TASK_DISPLAY = {
    "bert_sst2": "BERT / SST-2",
    "bert_qnli": "BERT / QNLI",
    "bert_rte": "BERT / RTE",
    "bert_cola": "BERT / CoLA",
    "gpt2_lambada": "GPT-2 / LAMBADA",
    "gpt2_wikitext103": "GPT-2 / WikiText-103",
}

METRIC_DISPLAY = {
    "bert_sst2": "Accuracy",
    "bert_qnli": "Accuracy",
    "bert_rte": "Accuracy",
    "bert_cola": "Accuracy",
    "gpt2_lambada": "Accuracy",
    "gpt2_wikitext103": "Perplexity",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_root", type=str, required=True)
    parser.add_argument("--summary_dir", type=str, required=True)
    return parser.parse_args()


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return load_json(path)


def _metric_key(task_id: str) -> str:
    return "perplexity" if task_id == "gpt2_wikitext103" else "accuracy"


def _format_metric(value: object) -> str:
    return format_float(value, 4)


def _task_spread(task_id: str, values: List[float]) -> str:
    if not values:
        return "n/a"
    if task_id in BERT_TASKS or task_id == "gpt2_lambada":
        return f"{(max(values) - min(values)) * 100:.2f} pp"
    if task_id == "gpt2_wikitext103":
        return format_float(max(values) - min(values), 4)
    return "n/a"


def _collect_missing_outputs(reference: dict | None, results: Dict[str, dict | None]) -> List[str]:
    missing: List[str] = []
    if reference is None:
        missing.append("reference_summary.json")
    for config_id in CONFIGS:
        if results.get(config_id) is None:
            missing.append(f"{config_id}/result.json")
    return missing


def _infer_blocker(task_id: str, reference: dict | None, results: Dict[str, dict | None]) -> str | None:
    missing = _collect_missing_outputs(reference, results)
    if not missing:
        return None
    if task_id == "gpt2_wikitext103" and reference is None:
        return "WikiText-103 outputs are missing; the run was likely skipped because wiki.test.tokens was unavailable."
    if task_id == "gpt2_lambada":
        return "GPT-2 / LAMBADA shard aggregation is incomplete."
    return "Missing outputs: " + ", ".join(missing)


def _load_task_payload(result_root: Path, task_id: str) -> dict:
    reference = _read_json(result_root / "reference" / task_id / "reference_summary.json")
    results = {config_id: _read_json(result_root / "runs" / task_id / config_id / "result.json") for config_id in CONFIGS}

    if reference is not None and all(results.get(config_id) is not None for config_id in CONFIGS):
        status = "complete"
    elif reference is None and not any(results.values()):
        status = "missing"
    else:
        status = "partial"

    return {
        "reference": reference,
        "results": results,
        "status": status,
        "blocker": _infer_blocker(task_id, reference, results),
        "sample_count": None if reference is None else int(reference.get("sample_count", 0)),
        "full_validation": bool(task_id in {"bert_rte", "bert_cola"} and reference and int(reference.get("sample_count", 0)) > 128),
    }


def _build_table_row(task_id: str, payload: dict) -> dict:
    reference = payload["reference"]
    results = payload["results"]
    metric_key = _metric_key(task_id)

    plaintext_value = None if reference is None else reference.get(metric_key)
    shaft_value = None if results["shaft"] is None else results["shaft"].get(metric_key)
    ours_rk8_value = None if results["ours_rk8"] is None else results["ours_rk8"].get(metric_key)
    ours_degree14_value = None if results["ours_degree14"] is None else results["ours_degree14"].get(metric_key)

    spread_values: List[float] = []
    for value in (plaintext_value, shaft_value, ours_rk8_value, ours_degree14_value):
        if value is not None:
            spread_values.append(float(value))

    return {
        "Task": TASK_DISPLAY[task_id],
        "Metric": METRIC_DISPLAY[task_id],
        "Plaintext": _format_metric(plaintext_value),
        "SHAFT": _format_metric(shaft_value),
        "Ours (rk8)": _format_metric(ours_rk8_value),
        "Ours (degree14)": _format_metric(ours_degree14_value),
        "Spread / Drop": _task_spread(task_id, spread_values),
        "Status": payload["status"],
    }


def main() -> None:
    args = parse_args()
    result_root = Path(args.result_root)
    summary_dir = Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)

    payloads = {task_id: _load_task_payload(result_root, task_id) for task_id in TASKS}
    table_rows = [_build_table_row(task_id, payloads[task_id]) for task_id in TASKS]
    complete_tasks = [task_id for task_id in TASKS if payloads[task_id]["status"] == "complete"]
    blocked_tasks = {task_id: payloads[task_id]["blocker"] for task_id in TASKS if payloads[task_id]["blocker"] is not None}
    table_ready = len(complete_tasks) == len(TASKS)

    summary_payload = {
        "result_root": str(result_root.resolve()),
        "overall_status": "complete" if table_ready else "incomplete",
        "table_ready": table_ready,
        "complete_tasks": complete_tasks,
        "missing_tasks": [task_id for task_id in TASKS if payloads[task_id]["status"] != "complete"],
        "blocked_tasks": blocked_tasks,
        "tasks": payloads,
        "table_rows": table_rows,
    }
    write_json(summary_dir / "summary.json", summary_payload)

    if not table_ready:
        return

    with open(summary_dir / "bert_gpt2_table.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["Task", "Metric", "Plaintext", "SHAFT", "Ours (rk8)", "Ours (degree14)", "Spread / Drop", "Status"],
        )
        writer.writeheader()
        writer.writerows(table_rows)

    markdown = markdown_table(
        ["Task", "Metric", "Plaintext", "SHAFT", "Ours (rk8)", "Ours (degree14)", "Spread / Drop", "Status"],
        [
            [
                row["Task"],
                row["Metric"],
                row["Plaintext"],
                row["SHAFT"],
                row["Ours (rk8)"],
                row["Ours (degree14)"],
                row["Spread / Drop"],
                row["Status"],
            ]
            for row in table_rows
        ],
    )
    (summary_dir / "bert_gpt2_table.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
