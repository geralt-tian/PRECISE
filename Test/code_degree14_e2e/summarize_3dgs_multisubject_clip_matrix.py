#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


CONFIGS = [
    ("plaintext_direct", "Plaintext", "ideal", "ideal", None, None),
    ("shaft_ode32_fourier_clip_m4_12", "SHAFT", "ode", "fourier", -4.0, 12.0),
    ("ours_rk2_degree14_clip_m4_12", "Ours", "rk2", "degree14", -4.0, 12.0),
    ("ours_rk2_degree14_clip_m16_16", "Ours", "rk2", "degree14", -16.0, 16.0),
    ("ours_rk2_degree14_clip_m32_32", "Ours", "rk2", "degree14", -32.0, 32.0),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def mse_x1e3_from_views(render_metrics: dict[str, Any]) -> float:
    views = render_metrics["views"]
    return sum(math.pow(10.0, -float(view["psnr_vs_P0"]) / 10.0) for view in views) / len(views) * 1000.0


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    args = parse_args()
    root = args.result_root
    summary_dir = root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    per_subject_rows: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []
    shaft_mse_by_subject: dict[str, float] = {}
    shaft_result = load_json(root / "shaft_ode32_fourier_clip_m4_12" / "result.json")
    for item in shaft_result["subjects"]:
        sid = str(item["subject_id"])
        shaft_mse_by_subject[sid] = mse_x1e3_from_views(item["render_metrics"])
    shaft_mse_avg = sum(shaft_mse_by_subject.values()) / len(shaft_mse_by_subject)

    for config_id, method, softmax, gelu, clip_lower, clip_upper in CONFIGS:
        if config_id == "plaintext_direct":
            summary = load_json(root / config_id / "reference_summary.json")
            subject_items = []
            for item in summary["subjects"]:
                sid = str(item["subject_id"])
                subject_items.append(
                    {
                        "subject_id": sid,
                        "psnr_vs_gt": float(item["avg_psnr_vs_gt"]),
                        "ssim_vs_gt": float(item["avg_ssim_vs_gt"]),
                        "mse_x1e3_vs_plaintext": 0.0,
                        "mse_red_vs_shaft_pct": 100.0,
                    }
                )
            avg_psnr = float(summary["avg_psnr_vs_gt"])
            avg_ssim = float(summary["avg_ssim_vs_gt"])
            avg_mse = 0.0
            avg_red = 100.0
            source = str(root / config_id / "reference_summary.json")
            runtime = float(summary.get("runtime_seconds", 0.0))
            cfg = {"runner_backend": summary.get("runner_backend")}
        else:
            result = load_json(root / config_id / "result.json")
            subject_items = []
            for item in result["subjects"]:
                sid = str(item["subject_id"])
                render_metrics = item["render_metrics"]
                mse = mse_x1e3_from_views(render_metrics)
                subject_items.append(
                    {
                        "subject_id": sid,
                        "psnr_vs_gt": float(render_metrics["avg_psnr_vs_gt"]),
                        "ssim_vs_gt": float(render_metrics["avg_ssim_vs_gt"]),
                        "mse_x1e3_vs_plaintext": mse,
                        "mse_red_vs_shaft_pct": (shaft_mse_by_subject[sid] - mse) / shaft_mse_by_subject[sid] * 100.0,
                    }
                )
            avg_psnr = float(result["psnr_vs_gt"])
            avg_ssim = float(result["ssim_vs_gt"])
            avg_mse = sum(item["mse_x1e3_vs_plaintext"] for item in subject_items) / len(subject_items)
            avg_red = (shaft_mse_avg - avg_mse) / shaft_mse_avg * 100.0
            source = str(root / config_id / "result.json")
            runtime = float(result.get("runtime_seconds", 0.0))
            cfg = result.get("experiment_config", {})

        row = {
            "config_id": config_id,
            "method": method,
            "softmax": softmax,
            "gelu": gelu,
            "clip_lower": clip_lower,
            "clip_upper": clip_upper,
            "avg_psnr_vs_gt": avg_psnr,
            "avg_ssim_vs_gt": avg_ssim,
            "avg_mse_x1e3_vs_plaintext": avg_mse,
            "avg_mse_red_vs_shaft_pct": avg_red,
            "runtime_seconds": runtime,
            "source": source,
            "config": cfg,
        }
        aggregate_rows.append(row)
        for item in subject_items:
            per_subject_rows.append({**{k: row[k] for k in ["config_id", "method", "softmax", "gelu", "clip_lower", "clip_upper"]}, **item})

    payload = {
        "result_root": str(root),
        "subject_ids": sorted(shaft_mse_by_subject),
        "shaft_mse_x1e3_by_subject": shaft_mse_by_subject,
        "shaft_mse_x1e3_avg": shaft_mse_avg,
        "aggregate_rows": aggregate_rows,
        "per_subject_rows": per_subject_rows,
    }
    (summary_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with open(summary_dir / "aggregate_table.csv", "w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "config_id", "method", "softmax", "gelu", "clip_lower", "clip_upper",
            "avg_psnr_vs_gt", "avg_ssim_vs_gt", "avg_mse_x1e3_vs_plaintext", "avg_mse_red_vs_shaft_pct",
            "runtime_seconds", "source",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in aggregate_rows:
            writer.writerow({k: row.get(k) for k in fieldnames})

    with open(summary_dir / "per_subject_table.csv", "w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "subject_id", "config_id", "method", "softmax", "gelu", "clip_lower", "clip_upper",
            "psnr_vs_gt", "ssim_vs_gt", "mse_x1e3_vs_plaintext", "mse_red_vs_shaft_pct",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_subject_rows:
            writer.writerow({k: row.get(k) for k in fieldnames})

    lines = [
        "| Method | Softmax | GELU | Clip | Avg. PSNR | Avg. SSIM | Avg. MSE x10^-3 vs plaintext | MSE red. vs SHAFT |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregate_rows:
        clip = "n/a" if row["clip_lower"] is None else f"[{row['clip_lower']:.0f},{row['clip_upper']:.0f}]"
        lines.append(
            "| "
            + " | ".join(
                [
                    row["method"],
                    row["softmax"],
                    row["gelu"],
                    clip,
                    fmt(row["avg_psnr_vs_gt"], 4),
                    fmt(row["avg_ssim_vs_gt"], 4),
                    fmt(row["avg_mse_x1e3_vs_plaintext"], 3),
                    f"{row['avg_mse_red_vs_shaft_pct']:+.1f}%",
                ]
            )
            + " |"
        )
    (summary_dir / "aggregate_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"summary_dir": str(summary_dir)}, indent=2))


if __name__ == "__main__":
    main()
