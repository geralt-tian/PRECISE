#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path


IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
IMAGENETTE_TAR = "imagenette2-160.tgz"
IMAGENETTE_DIR = "imagenette2-160"
CLASS_TO_IMAGENET_ID = {
    "n01440764": 0,
    "n02102040": 217,
    "n02979186": 482,
    "n03000684": 491,
    "n03028079": 497,
    "n03394916": 566,
    "n03417042": 569,
    "n03425413": 571,
    "n03445777": 574,
    "n03888257": 701,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--model-name-or-path", type=str, required=True)
    parser.add_argument("--per-class", type=int, default=10)
    return parser.parse_args()


def ensure_imagenette(cache_root: Path) -> Path:
    cache_root.mkdir(parents=True, exist_ok=True)
    dataset_dir = cache_root / IMAGENETTE_DIR
    if dataset_dir.exists():
        return dataset_dir

    tar_path = cache_root / IMAGENETTE_TAR
    if not tar_path.exists():
        if shutil.which("wget"):
            subprocess.run(
                ["wget", "-O", str(tar_path), IMAGENETTE_URL],
                check=True,
            )
        elif shutil.which("curl"):
            subprocess.run(
                ["curl", "-L", "-o", str(tar_path), IMAGENETTE_URL],
                check=True,
            )
        else:
            urllib.request.urlretrieve(IMAGENETTE_URL, tar_path)
    with tarfile.open(tar_path, "r:gz") as handle:
        handle.extractall(cache_root)
    return dataset_dir


def build_manifest(dataset_dir: Path, manifest_path: Path, model_name_or_path: str, per_class: int) -> None:
    val_dir = dataset_dir / "val"
    if not val_dir.exists():
        raise FileNotFoundError(f"Missing imagenette validation directory: {val_dir}")

    images = []
    operator_indices = []
    index = 0
    for class_name in sorted(CLASS_TO_IMAGENET_ID.keys()):
        class_dir = val_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing imagenette class directory: {class_dir}")
        class_images = sorted([path for path in class_dir.iterdir() if path.suffix.lower() in {'.jpeg', '.jpg', '.png'}])
        if len(class_images) < per_class:
            raise ValueError(f"Not enough images in {class_dir}: need {per_class}, got {len(class_images)}")
        for image_path in class_images[:per_class]:
            images.append(
                {
                    "image_path": str(image_path),
                    "label": int(CLASS_TO_IMAGENET_ID[class_name]),
                    "class_name": class_name,
                }
            )
            operator_indices.append(index)
            index += 1

    payload = {
        "task_id": "vit_base224",
        "model_name_or_path": model_name_or_path,
        "images": images,
        "operator_indices": operator_indices,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    dataset_dir = ensure_imagenette(args.cache_root)
    build_manifest(dataset_dir, args.manifest_path, args.model_name_or_path, args.per_class)


if __name__ == "__main__":
    main()
