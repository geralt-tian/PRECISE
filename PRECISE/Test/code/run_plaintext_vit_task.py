#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List

import numpy as np
import torch

from approx_sensitivity_common import build_result_payload, load_json, write_json
from plaintext_approx_runtime import PlaintextOperatorTap, patched_plaintext_approximations
from vit_task_common import load_image_entries, load_vit_model_and_processor, prepare_image_inputs


RUNNER_BACKEND = "plaintext_approx_runner_v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--reference_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--config_id", type=str, required=True)
    parser.add_argument("--softmax_method", type=str, required=True)
    parser.add_argument("--gelu_method", type=str, required=True)
    parser.add_argument("--softmax_ode_iter", type=int, default=32)
    parser.add_argument("--softmax_rk2_iter", type=int, default=32)
    parser.add_argument("--softmax_clip_upper", type=float, default=12.0)
    parser.add_argument("--softmax_clip_lower", type=float, default=-4.0)
    parser.add_argument("--softmax_rk2_variant", type=str, default="baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    reference_dir = Path(args.reference_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_summary = load_json(reference_dir / "reference_summary.json")
    reference_predictions = np.load(reference_dir / "predictions.npy")
    labels = np.load(reference_dir / "labels.npy")
    image_entries = load_image_entries(manifest)
    operator_sample_ids = set(
        f"sample_{int(index):05d}" for index in manifest.get("operator_indices", range(len(image_entries)))
    )
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    predictions: List[int] = []
    top3_predictions: List[List[int]] = []
    logits_list: List[np.ndarray] = []
    tap = PlaintextOperatorTap.compare(
        reference_dir=reference_dir / "operator_reference",
        report_path=output_dir / "operator_metrics.json",
        strict=True,
    )

    start_time = time.time()
    with patched_plaintext_approximations(
        softmax_method=args.softmax_method,
        gelu_method=args.gelu_method,
        softmax_ode_iter=args.softmax_ode_iter,
        softmax_rk2_iter=args.softmax_rk2_iter,
        softmax_clip_upper=args.softmax_clip_upper,
        softmax_clip_lower=args.softmax_clip_lower,
        softmax_rk2_variant=args.softmax_rk2_variant,
        tap=tap,
    ):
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
                predictions.append(prediction)
                top3_predictions.append([int(item) for item in topk])
                logits_list.append(logits.numpy())

    operator_metrics = tap.finalize(
        extra={
            "task_id": manifest["task_id"],
            "config_id": args.config_id,
            "softmax_ode_iter_num": int(args.softmax_ode_iter),
            "softmax_rk2_iter_num": int(args.softmax_rk2_iter),
            "softmax_clip_upper": float(args.softmax_clip_upper),
            "softmax_clip_lower": float(args.softmax_clip_lower),
            "softmax_rk2_variant": str(args.softmax_rk2_variant),
            "runner_backend": RUNNER_BACKEND,
        }
    )

    accuracy = float(sum(int(pred == label) for pred, label in zip(predictions, labels.tolist())) / max(len(labels), 1))
    top3_accuracy = float(
        sum(int(label in top3) for label, top3 in zip(labels.tolist(), top3_predictions)) / max(len(labels), 1)
    )
    reference_accuracy = float(reference_summary["accuracy"])
    accuracy_drop_vs_p0 = float(reference_accuracy - accuracy)
    reference_top3_accuracy = float(reference_summary.get("top3_accuracy", reference_summary.get("accuracy", 0.0)))
    top3_accuracy_drop_vs_p0 = float(reference_top3_accuracy - top3_accuracy)

    np.save(output_dir / "predictions.npy", np.asarray(predictions, dtype=np.int64))
    np.save(output_dir / "top3_predictions.npy", np.asarray(top3_predictions, dtype=np.int64))
    np.save(output_dir / "labels.npy", labels.astype(np.int64))
    np.save(output_dir / "logits.npy", np.concatenate(logits_list, axis=0))

    result_payload = build_result_payload(
        task_id=str(manifest["task_id"]),
        config_id=args.config_id,
        seed=args.seed,
        sample_count=len(predictions),
        task_metrics={
            "accuracy": float(accuracy),
            "top1_accuracy": float(accuracy),
            "top3_accuracy": float(top3_accuracy),
            "accuracy_drop_vs_P0": float(accuracy_drop_vs_p0),
            "top3_accuracy_drop_vs_P0": float(top3_accuracy_drop_vs_p0),
            "softmax_ode_iter_num": int(args.softmax_ode_iter),
            "softmax_rk2_iter_num": int(args.softmax_rk2_iter),
            "softmax_clip_upper": float(args.softmax_clip_upper),
            "softmax_clip_lower": float(args.softmax_clip_lower),
            "softmax_rk2_variant": str(args.softmax_rk2_variant),
            "runner_backend": RUNNER_BACKEND,
            "reference_backend": reference_summary.get("runner_backend"),
        },
        operator_metrics=operator_metrics,
        runtime_seconds=time.time() - start_time,
    )
    write_json(output_dir / "result.json", result_payload)


if __name__ == "__main__":
    main()
