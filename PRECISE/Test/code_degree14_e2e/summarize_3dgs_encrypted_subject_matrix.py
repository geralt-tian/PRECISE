#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ORDER = [
    ("ode", "rk8"),
    ("ode", "degree14"),
    ("ode", "fourier"),
    ("ode", "bolt"),
    ("reciprocal", "rk8"),
    ("reciprocal", "degree14"),
    ("reciprocal", "fourier"),
    ("reciprocal", "bolt"),
    ("rk2", "rk8"),
    ("rk2", "degree14"),
    ("rk2", "fourier"),
    ("rk2", "bolt"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize encrypted 3DGS single-subject matrix results.")
    parser.add_argument("--result-root", type=Path, required=True)
    return parser.parse_args()


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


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
    rows = []
    for softmax_method, gelu_method in ORDER:
        run_dir = args.result_root / f"{softmax_method}__{gelu_method}"
        result_path = run_dir / "result.json"
        if not result_path.exists():
            raise FileNotFoundError(f"missing result: {result_path}")
        payload = _load_json(result_path)
        subject_payload = payload["subjects"][0]
        row = {
            "softmax_method": softmax_method,
            "gelu_method": gelu_method,
            "relu_method": payload["experiment_config"]["relu_method"],
            "runtime_seconds": float(payload["runtime_seconds"]),
            "comm_bytes": int(payload["comm_bytes"]),
            "comm_gb": float(payload["comm_bytes"]) / 1073741824.0,
            "comm_rounds": int(payload["comm_rounds"]),
            "psnr_vs_gt": float(payload["psnr_vs_gt"]),
            "ssim_vs_gt": float(payload["ssim_vs_gt"]),
            "psnr_vs_P0": float(payload["psnr_vs_P0"]),
            "ssim_vs_P0": float(payload["ssim_vs_P0"]),
            "softmax_rel_l2": float(payload["softmax_rel_l2"]),
            "gelu_rel_l2": float(payload["gelu_rel_l2"]),
            "operator_error": float(payload["operator_error"]),
            "subject_id": str(subject_payload["subject_id"]),
            "result_dir": str(run_dir),
        }
        rows.append(row)

    summary = {
        "result_root": str(args.result_root),
        "sample_count": len(rows),
        "subject_id": rows[0]["subject_id"] if rows else None,
        "rows": rows,
    }

    summary_path = args.result_root / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    csv_path = args.result_root / "paper_table.csv"
    fieldnames = [
        "softmax_method",
        "gelu_method",
        "relu_method",
        "runtime_seconds",
        "comm_bytes",
        "comm_gb",
        "comm_rounds",
        "psnr_vs_gt",
        "ssim_vs_gt",
        "psnr_vs_P0",
        "ssim_vs_P0",
        "softmax_rel_l2",
        "gelu_rel_l2",
        "operator_error",
        "subject_id",
        "result_dir",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_path = args.result_root / "paper_table.md"
    headers = [
        "Softmax",
        "GELU",
        "ReLU",
        "Runtime (s)",
        "Comm. (GB)",
        "Rd.",
        "PSNR vs GT",
        "SSIM vs GT",
        "PSNR vs P0",
        "SSIM vs P0",
        "Softmax relL2",
        "GELU relL2",
        "Operator err",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["softmax_method"],
                    row["gelu_method"],
                    row["relu_method"],
                    _fmt(row["runtime_seconds"], 2),
                    _fmt(row["comm_gb"], 4),
                    _fmt(row["comm_rounds"], 0),
                    _fmt(row["psnr_vs_gt"], 4),
                    _fmt(row["ssim_vs_gt"], 4),
                    _fmt(row["psnr_vs_P0"], 4),
                    _fmt(row["ssim_vs_P0"], 4),
                    _fmt(row["softmax_rel_l2"], 4),
                    _fmt(row["gelu_rel_l2"], 4),
                    _fmt(row["operator_error"], 4),
                ]
            )
            + " |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"summary_path": str(summary_path), "csv_path": str(csv_path), "md_path": str(md_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
