#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from approx_sensitivity_common import ensure_dir, load_json, set_global_seed, write_json
from plaintext_approx_runtime import PlaintextOperatorTap, patched_plaintext_approximations
from vit_task_common import load_image_entries, load_vit_model_and_processor, prepare_image_inputs


RUNNER_BACKEND = "plaintext_reference_exact_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    output_dir = ensure_dir(args.output_dir)
    operator_ref_dir = ensure_dir(output_dir / "operator_reference")

    set_global_seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    image_entries = load_image_entries(manifest)
    operator_sample_ids = set(
        f"sample_{int(index):05d}" for index in manifest.get("operator_indices", range(len(image_entries)))
    )

    predictions: List[int] = []
    top3_predictions: List[List[int]] = []
    labels: List[int] = []
    logits_list: List[np.ndarray] = []
    sample_records: List[Dict[str, object]] = []
    tap = PlaintextOperatorTap.record(operator_ref_dir)
    start_time = time.time()

    with patched_plaintext_approximations(softmax_method="ideal", gelu_method="ideal", tap=tap):
        model, processor = load_vit_model_and_processor(manifest, device)

        with torch.no_grad():
            for entry in image_entries:
                sample_id = str(entry["sample_id"])
                image_path = str(entry["image_path"])
                tap.set_sample_key(sample_id if sample_id in operator_sample_ids else None)
                inputs = prepare_image_inputs(processor, image_path, device=device)
                outputs = model(**inputs, return_dict=True)
                tap.set_sample_key(None)

                logits = outputs.logits.detach().cpu()
                topk = torch.topk(logits, k=3, dim=-1).indices.squeeze(0).tolist()
                prediction = int(topk[0])
                label = int(entry["label"])
                predictions.append(prediction)
                top3_predictions.append([int(item) for item in topk])
                labels.append(label)
                logits_list.append(logits.numpy())
                sample_records.append(
                    {
                        "sample_id": sample_id,
                        "source_index": int(entry["source_index"]),
                        "image_path": image_path,
                        "label": label,
                        "prediction": prediction,
                        "top3_predictions": [int(item) for item in topk],
                    }
                )

    tap.finalize(extra={"task_id": manifest["task_id"], "config_id": "P0", "runner_backend": RUNNER_BACKEND})

    np.save(output_dir / "predictions.npy", np.asarray(predictions, dtype=np.int64))
    np.save(output_dir / "top3_predictions.npy", np.asarray(top3_predictions, dtype=np.int64))
    np.save(output_dir / "labels.npy", np.asarray(labels, dtype=np.int64))
    np.save(output_dir / "logits.npy", np.concatenate(logits_list, axis=0))
    accuracy = float(sum(int(pred == label) for pred, label in zip(predictions, labels)) / max(len(labels), 1))
    top3_accuracy = float(
        sum(int(label in top3) for label, top3 in zip(labels, top3_predictions)) / max(len(labels), 1)
    )

    summary = {
        "task_id": manifest["task_id"],
        "config_id": "P0",
        "seed": int(args.seed),
        "sample_count": len(predictions),
        "runtime_seconds": float(time.time() - start_time),
        "model_name_or_path": manifest["model_name_or_path"],
        "manifest": str(Path(args.manifest).resolve()),
        "operator_reference_dir": str(operator_ref_dir.resolve()),
        "predictions_path": str((output_dir / "predictions.npy").resolve()),
        "top3_predictions_path": str((output_dir / "top3_predictions.npy").resolve()),
        "labels_path": str((output_dir / "labels.npy").resolve()),
        "logits_path": str((output_dir / "logits.npy").resolve()),
        "accuracy": float(accuracy),
        "top1_accuracy": float(accuracy),
        "top3_accuracy": float(top3_accuracy),
        "runner_backend": RUNNER_BACKEND,
        "samples": sample_records,
    }
    write_json(output_dir / "reference_summary.json", summary)


if __name__ == "__main__":
    main()
