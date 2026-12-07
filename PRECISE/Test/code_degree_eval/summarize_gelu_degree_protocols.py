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
METHOD_ORDER = ["bolt", "fourier", "degree8", "degree14", "degree16"]
METHOD_DISPLAY = {
    "bolt": "BOLT+",
    "fourier": "SHAFT (Fourier)",
    "degree8": "degree-8 (legacy)",
    "degree14": "degree-14 (legacy)",
    "degree16": "PRECISE GELU (degree-16)",
}
BATCH_ORDER = [2**14, 2**16, 2**18, 2**20]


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
            METHOD_ORDER.index(str(item.get("method", "bolt"))),
            int(item.get("batch_size", 0)),
            int(item.get("repeat_id", 0)),
        ),
    )


def _aggregate(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[object, ...], List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[(record["network"], record["batch_size"], record["method"])].append(record)

    rows: List[Dict[str, object]] = []
    for network in NETWORK_ORDER:
        for batch_size in BATCH_ORDER:
            for method in METHOD_ORDER:
                key = (network, batch_size, method)
                if key not in grouped:
                    continue
                items = grouped[key]
                row = {
                    "network": network,
                    "batch_size": int(batch_size),
                    "method": method,
                    "paper_name": METHOD_DISPLAY[method],
                    "run_count": len(items),
                    "compare_bitwidth": items[0].get("compare_bitwidth"),
                    "device": items[0].get("device", "cpu"),
                }
                for metric in ("runtime_ms", "comm_mb", "rounds", "mean_abs_err", "max_abs_err"):
                    metric_stats = _stats(float(item[metric]) for item in items)
                    for stat_name, stat_value in metric_stats.items():
                        row[f"{metric}_{stat_name}"] = stat_value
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


def _paper_table(rows: List[Dict[str, object]]) -> Dict[str, object]:
    table_rows = []
    for method in METHOD_ORDER:
        method_row = {"method": METHOD_DISPLAY[method], "rd": None, "entries": {}}
        for batch_size in BATCH_ORDER:
            for network in NETWORK_ORDER:
                row = next(
                    (
                        r
                        for r in rows
                        if r["method"] == method and r["batch_size"] == batch_size and r["network"] == network
                    ),
                    None,
                )
                if row is None:
                    continue
                method_row["entries"].setdefault(str(batch_size), {})[network] = {
                    "runtime_s_mean": row["runtime_ms_mean"] / 1000.0,
                    "comm_mb_mean": row["comm_mb_mean"],
                }
                if method_row["rd"] is None:
                    method_row["rd"] = round(row["rounds_mean"])
        table_rows.append(method_row)
    return {"batch_sizes": BATCH_ORDER, "networks": NETWORK_ORDER, "rows": table_rows}


def _build_markdown(rows: List[Dict[str, object]], paper_table: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("# GELU degree-8 / degree-14 Summary")
    lines.append("")
    lines.append(f"Generated at: {datetime.utcnow().isoformat()}Z")
    lines.append("")
    lines.append("## Aggregated Results")
    lines.append("")
    lines.append("| Network | Batch | Method | Runtime (ms) | Comm (MB) | Rounds | Mean Abs Err | Max Abs Err |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            f"| {row['network']} | {row['batch_size']:,} | {row['paper_name']} | {row['runtime_ms_mean']:.2f} ± {row['runtime_ms_std']:.2f} | {row['comm_mb_mean']:.4f} | {row['rounds_mean']:.0f} | {row['mean_abs_err_mean']:.6f} | {row['max_abs_err_mean']:.6f} |"
        )
    lines.append("")
    lines.append("## Paper Table Values")
    lines.append("")
    for row in paper_table["rows"]:
        parts = [row["method"]]
        for batch_size in paper_table["batch_sizes"]:
            if str(batch_size) not in row["entries"]:
                continue
            if "LAN" not in row["entries"][str(batch_size)] or "WAN" not in row["entries"][str(batch_size)]:
                continue
            lan = row["entries"][str(batch_size)]["LAN"]
            wan = row["entries"][str(batch_size)]["WAN"]
            parts.append(f"2^{int(batch_size).bit_length()-1}: LAN={lan['runtime_s_mean']:.3f}, WAN={wan['runtime_s_mean']:.3f}, Comm={lan['comm_mb_mean']:.2f}")
        parts.append(f"Rd={row['rd']}")
        lines.append("- " + " | ".join(parts))
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize degree-8/degree-14 GELU benchmark outputs.")
    parser.add_argument("--result-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_root = args.result_root / "raw"
    summary_dir = args.result_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    records = _collect_records(raw_root)
    if not records:
        raise FileNotFoundError(f"no GELU records found under {raw_root}")

    rows = _aggregate(records)
    paper_table = _paper_table(rows)

    csv_path = summary_dir / "gelu_table.csv"
    md_path = summary_dir / "gelu_summary.md"
    json_path = summary_dir / "summary.json"

    _write_csv(csv_path, rows)
    md_path.write_text(_build_markdown(rows, paper_table), encoding="utf-8")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "result_root": str(args.result_root),
                "records": records,
                "summary_rows": rows,
                "paper_table": paper_table,
            },
            handle,
            indent=2,
        )

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
