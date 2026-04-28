#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize rk8 / degree14 3DGS quality results.")
    parser.add_argument("--result-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for method in ("rk8", "degree14"):
        path = args.result_root / method / "result.json"
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        rows.append(
            {
                "method": method,
                "runtime_seconds": payload["runtime_seconds"],
                "comm_bytes": payload["comm_bytes"],
                "comm_rounds": payload["comm_rounds"],
                "psnr_vs_gt": payload["psnr_vs_gt"],
                "ssim_vs_gt": payload["ssim_vs_gt"],
                "task_deg": payload["task_deg"],
            }
        )

    summary_path = args.result_root / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump({"rows": rows}, handle, indent=2)
    print(json.dumps({"summary_path": str(summary_path), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
