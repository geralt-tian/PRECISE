#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from datasets import load_dataset

from approx_sensitivity_common import (
    build_result_payload,
    classification_task_degradation,
    compute_weighted_operator_error,
    flip_rate,
    load_json,
    sensitivity,
    write_json,
)
from bert_task_common import TASK_TO_KEYS


REPO_ROOT = Path(__file__).resolve().parents[3]
PATCH_CODE_ROOT = REPO_ROOT / 'PRECISE' / 'Test' / 'code_rk14_s3'
BASE_TEST_CODE_ROOT = REPO_ROOT / 'PRECISE' / 'Test' / 'code'
SHAFT_ROOT = REPO_ROOT / 'SHAFT'
SHAFT_TEXT_ROOT = SHAFT_ROOT / 'examples' / 'text-classification'
SHAFT_PRIVATE_ENTRYPOINT = SHAFT_TEXT_ROOT / 'run_glue_private.py'
RUNNER_BACKEND = 'shaft_run_glue_private_wrapper_rk14_s3_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=str, required=True)
    parser.add_argument('--reference_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--config_id', type=str, required=True)
    parser.add_argument('--softmax_method', type=str, required=True)
    parser.add_argument('--gelu_method', type=str, required=True)
    parser.add_argument('--precision_bits', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--use_cuda', action='store_true')
    return parser.parse_args()


def _write_validation_subset(manifest: dict, output_dir: Path) -> Path:
    task_name = str(manifest['task_name'])
    indices = [int(index) for index in manifest['indices']]
    sentence1_key, sentence2_key = TASK_TO_KEYS[task_name]

    raw_datasets = load_dataset('nyu-mll/glue', task_name)
    validation_key = 'validation_matched' if task_name == 'mnli' else 'validation'
    selected_dataset = raw_datasets[validation_key].select(indices)

    records = []
    for record in selected_dataset:
        subset_record = {
            sentence1_key: record[sentence1_key],
            'label': int(record['label']),
        }
        if sentence2_key is not None:
            subset_record[sentence2_key] = record[sentence2_key]
        records.append(subset_record)

    output_path = output_dir / 'validation_subset.json'
    with open(output_path, 'w', encoding='utf-8') as handle:
        json.dump(records, handle, ensure_ascii=False)
    return output_path


def _build_env(*, manifest: dict, reference_dir: Path, output_dir: Path, softmax_method: str, gelu_method: str, precision_bits: int, use_cuda: bool) -> dict:
    env = os.environ.copy()
    pythonpath_entries = [str(PATCH_CODE_ROOT), str(BASE_TEST_CODE_ROOT), str(SHAFT_ROOT)]
    existing_pythonpath = env.get('PYTHONPATH')
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    env['PYTHONPATH'] = os.pathsep.join(pythonpath_entries)

    env['MPCA_APPROX_ENABLE'] = '1'
    env['MPCA_SOFTMAX_METHOD'] = softmax_method
    env['MPCA_GELU_METHOD'] = gelu_method
    env['MPCA_PRECISION_BITS'] = str(int(precision_bits))
    env['MPCA_USE_CUDA'] = '1' if use_cuda else '0'

    env['MPCA_OPERATOR_TAP_ENABLE'] = '1'
    env['MPCA_OPERATOR_TAP_MODE'] = 'compare'
    env['MPCA_OPERATOR_TAP_REFERENCE_DIR'] = str(reference_dir / 'operator_reference')
    env['MPCA_OPERATOR_TAP_STRICT'] = '1'
    env['MPCA_OPERATOR_TAP_REPORT_PATH'] = str(output_dir / 'operator_metrics.json')
    operator_index_set = {int(index) for index in manifest.get('operator_indices', [])}
    sample_keys = [
        f"sample_{int(index):05d}" if int(index) in operator_index_set else None
        for index in manifest['indices']
    ]
    env['MPCA_OPERATOR_SAMPLE_KEYS_JSON'] = json.dumps(sample_keys)

    env['MPCA_PREDICTION_CAPTURE_ENABLE'] = '1'
    env['MPCA_PREDICTIONS_PATH'] = str(output_dir / 'predictions.npy')
    env['MPCA_LABELS_PATH'] = str(output_dir / 'labels.npy')
    env['MPCA_RUNTIME_REPORT_PATH'] = str(output_dir / 'runtime_report.json')
    env['MPCA_VALIDATION_FILE_PATCH_ENABLE'] = '1'
    return env


def _build_command(manifest: dict, args: argparse.Namespace, stock_output_dir: Path, validation_file: Path) -> List[str]:
    command = [
        sys.executable,
        str(SHAFT_PRIVATE_ENTRYPOINT),
        '--validation_file',
        str(validation_file),
        '--model_name_or_path',
        str(manifest['model_name_or_path']),
        '--output_dir',
        str(stock_output_dir),
        '--acc',
        '--per_device_eval_batch_size',
        str(int(args.batch_size)),
        '--max_length',
        str(int(manifest.get('max_length', 128))),
        '--seed',
        str(int(args.seed)),
    ]
    if bool(manifest.get('pad_to_max_length', True)):
        command.append('--pad_to_max_length')
    return command


def _extract_accuracy(all_results: dict) -> float:
    if 'eval_accuracy' in all_results:
        return float(all_results['eval_accuracy'])
    numeric_items = [value for value in all_results.values() if isinstance(value, (int, float))]
    if len(numeric_items) == 1:
        return float(numeric_items[0])
    raise KeyError(f"Could not infer accuracy metric from all_results.json: keys={list(all_results.keys())}")


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    reference_dir = Path(args.reference_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_summary = load_json(reference_dir / 'reference_summary.json')
    reference_predictions = np.load(reference_dir / 'predictions.npy')

    stock_output_dir = output_dir / 'shaft_private'
    stock_output_dir.mkdir(parents=True, exist_ok=True)
    validation_file = _write_validation_subset(manifest, stock_output_dir)
    run_log_path = output_dir / 'run.log'

    env = _build_env(
        manifest=manifest,
        reference_dir=reference_dir,
        output_dir=output_dir,
        softmax_method=args.softmax_method,
        gelu_method=args.gelu_method,
        precision_bits=args.precision_bits,
        use_cuda=bool(args.use_cuda and torch.cuda.is_available()),
    )
    command = _build_command(manifest, args, stock_output_dir, validation_file)

    start_time = time.time()
    with open(run_log_path, 'w', encoding='utf-8') as log_handle:
        subprocess.run(
            command,
            cwd=str(SHAFT_TEXT_ROOT),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=True,
        )
    runtime_seconds = time.time() - start_time

    all_results_path = stock_output_dir / 'all_results.json'
    predictions_path = output_dir / 'predictions.npy'
    labels_path = output_dir / 'labels.npy'
    operator_metrics_path = output_dir / 'operator_metrics.json'
    runtime_report_path = output_dir / 'runtime_report.json'

    if not all_results_path.exists():
        raise FileNotFoundError(f'Missing all_results.json after SHAFT private run: {all_results_path}')
    if not predictions_path.exists():
        raise FileNotFoundError(f'Missing predictions.npy after SHAFT private run: {predictions_path}')
    if not labels_path.exists():
        raise FileNotFoundError(f'Missing labels.npy after SHAFT private run: {labels_path}')
    if not operator_metrics_path.exists():
        raise FileNotFoundError(f'Missing operator_metrics.json after SHAFT private run: {operator_metrics_path}')

    all_results = load_json(all_results_path)
    predictions = np.load(predictions_path)
    labels = np.load(labels_path)
    operator_metrics = load_json(operator_metrics_path)
    runtime_report = load_json(runtime_report_path) if runtime_report_path.exists() else {}

    if 'operator_error' not in operator_metrics:
        operator_metrics['operator_error'] = compute_weighted_operator_error(operator_metrics)

    accuracy = _extract_accuracy(all_results)
    prediction_flip_rate = flip_rate(predictions.tolist(), reference_predictions.tolist())
    task_deg = classification_task_degradation(accuracy, float(reference_summary['accuracy']))
    sensitivity_value = sensitivity(task_deg, float(operator_metrics['operator_error']))

    result_payload = build_result_payload(
        task_id=str(manifest['task_id']),
        config_id=args.config_id,
        seed=args.seed,
        sample_count=int(predictions.shape[0]),
        task_metrics={
            'accuracy': float(accuracy),
            'flip_rate_vs_P0': float(prediction_flip_rate),
            'task_deg': float(task_deg),
            'sensitivity': float(sensitivity_value),
            'runner_backend': RUNNER_BACKEND,
        },
        operator_metrics=operator_metrics,
        runtime_seconds=runtime_seconds,
        comm_bytes=int(runtime_report.get('comm_bytes', 0) or 0),
        comm_rounds=int(runtime_report.get('comm_rounds', 0) or 0),
    )

    write_json(output_dir / 'result.json', result_payload)
    write_json(output_dir / 'subprocess_all_results.json', all_results)

    if predictions.shape != labels.shape:
        raise ValueError(f'Prediction shape mismatch: predictions={predictions.shape}, labels={labels.shape}')


if __name__ == '__main__':
    main()
