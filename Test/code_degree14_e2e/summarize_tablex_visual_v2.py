#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


OLD_TABLE_ROWS = [
    {
        "softmax": "ODE",
        "gelu": "degree-8",
        "psnr": 18.9571,
        "ssim": 0.8744,
        "mse_x1e3": 10.414,
        "source": "retained from current Table X in bare_conf_NDSS2026.tex",
        "status": "retained",
    },
    {
        "softmax": "ODE",
        "gelu": "degree-14",
        "psnr": 19.3432,
        "ssim": 0.8773,
        "mse_x1e3": 9.022,
        "source": "retained from current Table X in bare_conf_NDSS2026.tex",
        "status": "retained",
    },
    {
        "softmax": "RK2 (ours)",
        "gelu": "degree-8",
        "psnr": 19.5983,
        "ssim": 0.8805,
        "mse_x1e3": 7.974,
        "source": "retained from current Table X in bare_conf_NDSS2026.tex",
        "status": "retained",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--reference-ply", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def mse_x1e3_from_views(result: dict[str, Any]) -> float:
    views = result["subjects"][0]["render_metrics"]["views"]
    return sum(math.pow(10.0, -float(view["psnr_vs_P0"]) / 10.0) for view in views) / len(views) * 1000.0


def new_row(result_path: Path, softmax: str, gelu: str, status: str) -> dict[str, Any]:
    result = load_json(result_path)
    cfg = result["experiment_config"]
    return {
        "softmax": softmax,
        "gelu": gelu,
        "psnr": float(result["psnr_vs_gt"]),
        "ssim": float(result["ssim_vs_gt"]),
        "mse_x1e3": float(mse_x1e3_from_views(result)),
        "source": str(result_path),
        "status": status,
        "config": cfg,
    }


def fmt_num(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def fmt_pct(value: float) -> str:
    return f"{value:+.1f}%"


def main() -> None:
    args = parse_args()
    root = args.result_root
    summary_dir = root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    shaft_path = root / "shaft_ode32_fourier_clip_m4_12" / "result.json"
    ours_path = root / "ours_rk2_degree14_clip_m32_32" / "result.json"
    shaft = new_row(shaft_path, "ODE", "Fourier [10]", "new")
    ours = new_row(ours_path, "RK2 (ours)", "degree-14", "new")
    baseline_mse = float(shaft["mse_x1e3"])

    table_rows = [shaft, OLD_TABLE_ROWS[0], OLD_TABLE_ROWS[1], OLD_TABLE_ROWS[2], ours]
    for row in table_rows:
        row["mse_red_pct"] = (baseline_mse - float(row["mse_x1e3"])) / baseline_mse * 100.0

    view_map = {
        "front": {"frame_index": 6, "image_name": "00000_06.png"},
        "left": {"frame_index": 0, "image_name": "00000_00.png"},
        "right": {"frame_index": 15, "image_name": "00000_15.png"},
        "bottom": {"frame_index": 7, "image_name": "00000_07.png"},
    }
    visual_assets = {
        "result_root": str(root),
        "subject_id": "369",
        "renderer": "compare_all_views.render_splats",
        "subject_transforms": str(Path(__file__).resolve().parents[2] / "FastAvatar" / "data" / "369" / "transforms.json"),
        "view_map": view_map,
        "methods": {},
    }
    for method_id, config_id, ply in [
        ("plaintext", "reference", args.reference_ply),
        ("ours", "ours_rk2_degree14_clip_m32_32", root / "ours_rk2_degree14_clip_m32_32" / "subjects" / "369" / "splats.ply"),
        ("shaft", "shaft_ode32_fourier_clip_m4_12", root / "shaft_ode32_fourier_clip_m4_12" / "subjects" / "369" / "splats.ply"),
    ]:
        visual_assets["methods"][method_id] = {
            "config_id": config_id,
            "ply_path": str(ply),
            "images": {
                view: str(root / "visual_assets" / f"{method_id}_{view}.png")
                for view in ["front", "left", "right", "bottom"]
            },
        }

    payload = {
        "result_root": str(root),
        "subject_id": "369",
        "baseline_for_mse_red": "new ODE + Fourier, clip [-4, 12]",
        "baseline_mse_x1e3": baseline_mse,
        "table_rows": table_rows,
        "visual_assets": visual_assets,
    }
    (summary_dir / "tablex_updated_values.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (root / "visual_asset_manifest.json").write_text(json.dumps(visual_assets, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_path = summary_dir / "tablex_updated_values.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["softmax", "gelu", "psnr", "ssim", "mse_x1e3", "mse_red_pct", "status", "source"],
        )
        writer.writeheader()
        for row in table_rows:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})

    md_lines = [
        "| Softmax | GELU | PSNR ↑ | SSIM ↑ | MSE ↓ (×10^-3) | MSE red. ↑ | Status |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in table_rows:
        md_lines.append(
            "| "
            + " | ".join(
                [
                    str(row["softmax"]),
                    str(row["gelu"]),
                    fmt_num(float(row["psnr"]), 4),
                    fmt_num(float(row["ssim"]), 4),
                    fmt_num(float(row["mse_x1e3"]), 3),
                    fmt_pct(float(row["mse_red_pct"])),
                    str(row["status"]),
                ]
            )
            + " |"
        )
    md_lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Result root: `{root}`",
            f"- Plaintext PLY: `{args.reference_ply}`",
            "- New rows were rerun in this result root; retained rows are copied from the current Table X values.",
            "- Visual assets use the subject-369 `transforms.json` cameras: front=`00000_06`, left=`00000_00`, right=`00000_15`, bottom=`00000_07`.",
        ]
    )
    (summary_dir / "tablex_updated_values.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps({"summary_dir": str(summary_dir), "visual_manifest": str(root / "visual_asset_manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
