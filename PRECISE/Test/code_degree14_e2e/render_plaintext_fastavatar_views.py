#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compare_all_views import load_ply_to_splats, render_splats, save_image  # noqa: E402


VIEW_MAP = {
    "front": 6,
    "left": 0,
    "right": 15,
    "bottom": 7,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--ply-path", type=Path, required=True)
    parser.add_argument("--subject-root", type=Path, default=REPO_ROOT / "FastAvatar" / "data" / "369")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.result_root / "visual_assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.subject_root / "transforms.json", "r", encoding="utf-8") as handle:
        frames = json.load(handle)["frames"]
    splats = load_ply_to_splats(str(args.ply_path))
    manifest = {
        "result_root": str(args.result_root),
        "subject_id": "369",
        "config_id": "plaintext_fastavatar",
        "ply_path": str(args.ply_path),
        "renderer": "compare_all_views.render_splats",
        "subject_transforms": str(args.subject_root / "transforms.json"),
        "view_map": {},
        "images": {},
    }
    for view_name, frame_index in VIEW_MAP.items():
        frame = frames[frame_index]
        rendered = render_splats(
            splats,
            np.asarray(frame["transform_matrix"], dtype=np.float32),
            int(frame["w"]),
            int(frame["h"]),
            float(frame["fl_x"]),
            float(frame["fl_y"]),
            float(frame["cx"]),
            float(frame["cy"]),
        )
        output_path = out_dir / f"plaintext_fastavatar_{view_name}.png"
        save_image(rendered, str(output_path))
        manifest["view_map"][view_name] = {
            "frame_index": frame_index,
            "image_name": Path(frame["file_path"]).name,
        }
        manifest["images"][view_name] = str(output_path)
    (args.result_root / "visual_asset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"visual_asset_manifest": str(args.result_root / "visual_asset_manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
