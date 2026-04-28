#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Tuple


NETWORK_ORDER = ["LAN", "WAN"]
GELU_METHOD_ORDER = ["bolt", "fourier", "rk8_64", "rk8_32"]
SOFTMAX_METHOD_ORDER = ["reciprocal", "ode", "rk2_64", "rk2_32"]


def _safe_stdev(values: List[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def _stats(values: Iterable[float]) -> Dict[str, float]:
    data = list(values)
    return {
        "mean": float(mean(data)),
        "std": float(_safe_stdev(data)),
        "min": float(min(data)),
        "max": float(max(data)),
    }


def _load_json(path: Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _collect_records(raw_root: Path) -> List[Dict[str, object]]:
    if not raw_root.exists():
        return []
    return sorted(
        (_load_json(path) for path in raw_root.rglob("*.json")),
        key=lambda item: (
            str(item.get("network", "")),
            str(item.get("method", "")),
            str(item.get("shape", item.get("batch_size", ""))),
            int(item.get("repeat_id", 0)),
        ),
    )


def _aggregate(records: List[Dict[str, object]], key_fields: Tuple[str, ...], metric_fields: Tuple[str, ...]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[object, ...], List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[tuple(record[field] for field in key_fields)].append(record)

    rows: List[Dict[str, object]] = []
    for key in sorted(grouped.keys()):
        items = grouped[key]
        row = {field: key[index] for index, field in enumerate(key_fields)}
        row["run_count"] = len(items)
        sample = items[0]
        if "compare_bitwidth" in sample:
            row["compare_bitwidth"] = sample["compare_bitwidth"]
        if "device" in sample:
            row["device"] = sample["device"]
        for metric in metric_fields:
            values = [float(item[metric]) for item in items if item.get(metric) is not None]
            if values:
                metric_stats = _stats(values)
                for stat_name, stat_value in metric_stats.items():
                    row[f"{metric}_{stat_name}"] = stat_value
            else:
                for stat_name in ("mean", "std", "min", "max"):
                    row[f"{metric}_{stat_name}"] = None
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _format_float(value: object, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    value = float(value)
    if value != 0.0 and abs(value) < 0.0001:
        return f"{value:.6e}"
    return f"{value:.{digits}f}"


def _build_markdown(
    gelu_rows: List[Dict[str, object]],
    softmax_rows: List[Dict[str, object]],
) -> str:
    lines: List[str] = []
    lines.append("# Operator Compare32 Summary")
    lines.append("")
    lines.append(f"Generated at: {datetime.utcnow().isoformat()}Z")
    lines.append("")

    for network in NETWORK_ORDER:
        network_rows = [row for row in gelu_rows if row["network"] == network]
        lines.append(f"## GELU {network}")
        lines.append("")
        lines.append("| Batch Size | Method | Compare | Runtime (ms) | Comm (MB) | Rounds | Mean Err | Max Err | Mean Diff vs rk8_64 | Max Diff vs rk8_64 |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for batch_size in sorted({int(row["batch_size"]) for row in network_rows}):
            batch_rows = [row for row in network_rows if int(row["batch_size"]) == batch_size]
            batch_rows = sorted(batch_rows, key=lambda row: GELU_METHOD_ORDER.index(str(row["method"])))
            for row in batch_rows:
                lines.append(
                    "| {batch} | {method} | {compare} | {runtime} ± {runtime_std} | {comm} ± {comm_std} | {rounds} ± {rounds_std} | {mean_err} | {max_err} | {mean_diff} | {max_diff} |".format(
                        batch=f"{int(row['batch_size']):,}",
                        method=row["method"],
                        compare=row.get("compare_bitwidth", "n/a"),
                        runtime=_format_float(row["runtime_ms_mean"], 2),
                        runtime_std=_format_float(row["runtime_ms_std"], 2),
                        comm=_format_float(row["comm_mb_mean"], 4),
                        comm_std=_format_float(row["comm_mb_std"], 4),
                        rounds=_format_float(row["rounds_mean"], 0),
                        rounds_std=_format_float(row["rounds_std"], 0),
                        mean_err=_format_float(row["mean_err_vs_plaintext_mean"], 6),
                        max_err=_format_float(row["max_err_vs_plaintext_mean"], 6),
                        mean_diff=_format_float(row["mean_abs_diff_vs_rk8_64_mean"], 6),
                        max_diff=_format_float(row["max_abs_diff_vs_rk8_64_mean"], 6),
                    )
                )
        lines.append("")

    for network in NETWORK_ORDER:
        network_rows = [row for row in softmax_rows if row["network"] == network]
        lines.append(f"## Softmax {network}")
        lines.append("")
        lines.append("| Shape | Method | Compare | Runtime (ms) | Comm (MB) | Rounds | Mean Err | Max Err | KL Div | Mean Diff vs rk2_64 | Max Diff vs rk2_64 |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        def shape_key(raw: str) -> Tuple[int, int]:
            left, right = str(raw).split("x", 1)
            return int(left), int(right)
        for shape in sorted({str(row["shape"]) for row in network_rows}, key=shape_key):
            shape_rows = [row for row in network_rows if str(row["shape"]) == shape]
            shape_rows = sorted(shape_rows, key=lambda row: SOFTMAX_METHOD_ORDER.index(str(row["method"])))
            for row in shape_rows:
                lines.append(
                    "| {shape} | {method} | {compare} | {runtime} ± {runtime_std} | {comm} ± {comm_std} | {rounds} ± {rounds_std} | {mean_err} | {max_err} | {kl} | {mean_diff} | {max_diff} |".format(
                        shape=row["shape"],
                        method=row["method"],
                        compare=row.get("compare_bitwidth", "n/a"),
                        runtime=_format_float(row["runtime_ms_mean"], 2),
                        runtime_std=_format_float(row["runtime_ms_std"], 2),
                        comm=_format_float(row["comm_mb_mean"], 4),
                        comm_std=_format_float(row["comm_mb_std"], 4),
                        rounds=_format_float(row["rounds_mean"], 0),
                        rounds_std=_format_float(row["rounds_std"], 0),
                        mean_err=_format_float(row["mean_err_vs_plaintext_mean"], 6),
                        max_err=_format_float(row["max_err_vs_plaintext_mean"], 6),
                        kl=_format_float(row["kl_div_vs_plaintext_mean"], 6),
                        mean_diff=_format_float(row["mean_abs_diff_vs_rk2_64_mean"], 6),
                        max_diff=_format_float(row["max_abs_diff_vs_rk2_64_mean"], 6),
                    )
                )
        lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize compare32 operator benchmark outputs.")
    parser.add_argument("--operator-root", type=Path, required=True)
    parser.add_argument("--summary-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    gelu_records = _collect_records(args.operator_root / "gelu")
    softmax_records = _collect_records(args.operator_root / "softmax")
    if not gelu_records:
        raise FileNotFoundError(f"no GELU records found under {args.operator_root / 'gelu'}")
    if not softmax_records:
        raise FileNotFoundError(f"no Softmax records found under {args.operator_root / 'softmax'}")

    gelu_rows = _aggregate(
        gelu_records,
        key_fields=("network", "batch_size", "method"),
        metric_fields=(
            "runtime_ms",
            "comm_mb",
            "rounds",
            "mean_err_vs_plaintext",
            "max_err_vs_plaintext",
            "mean_abs_diff_vs_rk8_64",
            "max_abs_diff_vs_rk8_64",
        ),
    )
    softmax_rows = _aggregate(
        softmax_records,
        key_fields=("network", "shape", "method"),
        metric_fields=(
            "runtime_ms",
            "comm_mb",
            "rounds",
            "mean_err_vs_plaintext",
            "max_err_vs_plaintext",
            "kl_div_vs_plaintext",
            "mean_abs_diff_vs_rk2_64",
            "max_abs_diff_vs_rk2_64",
        ),
    )

    gelu_csv = args.summary_dir / "gelu_table.csv"
    softmax_csv = args.summary_dir / "softmax_table.csv"
    summary_md = args.summary_dir / "operator_compare32.md"
    summary_json = args.summary_dir / "summary.json"

    _write_csv(gelu_csv, gelu_rows)
    _write_csv(softmax_csv, softmax_rows)
    summary_md.write_text(_build_markdown(gelu_rows, softmax_rows), encoding="utf-8")

    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "operator_root": str(args.operator_root),
        "gelu_per_run": gelu_records,
        "softmax_per_run": softmax_records,
        "gelu_summary": gelu_rows,
        "softmax_summary": softmax_rows,
    }
    with open(summary_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(f"Wrote {gelu_csv}")
    print(f"Wrote {softmax_csv}")
    print(f"Wrote {summary_md}")
    print(f"Wrote {summary_json}")


if __name__ == "__main__":
    main()
