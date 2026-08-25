#!/usr/bin/env python3

from __future__ import annotations

import argparse
import faulthandler
import json
import multiprocessing as mp
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[3]
SHAFT_ROOT = REPO_ROOT / "SHAFT"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "PRECISE" / "Test" / "results" / "compare32_operator_gelu"
DEFAULT_BATCH_SIZES = [2**14, 2**16, 2**18, 2**20]


@dataclass(frozen=True)
class MethodSpec:
    label: str
    gelu_method: str
    compare_bitwidth: Optional[int]
    use_cuda: bool = True


METHOD_SPECS: Dict[str, MethodSpec] = {
    "bolt": MethodSpec(label="bolt", gelu_method="bolt", compare_bitwidth=None, use_cuda=True),
    "fourier": MethodSpec(label="fourier", gelu_method="fourier", compare_bitwidth=None, use_cuda=True),
    "rk8_64": MethodSpec(label="rk8_64", gelu_method="rk8", compare_bitwidth=64, use_cuda=True),
    "rk8_32": MethodSpec(label="rk8_32", gelu_method="rk8", compare_bitwidth=32, use_cuda=True),
    "degree16": MethodSpec(label="degree16", gelu_method="degree16", compare_bitwidth=13, use_cuda=True),
}


def _write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _parse_csv_list(raw: Optional[str], caster=int) -> Optional[List]:
    if raw is None or raw.strip() == "":
        return None
    return [caster(item.strip()) for item in raw.split(",") if item.strip()]


def _sync_cuda_if_needed(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _configure_gelu_method(cfg, method: MethodSpec) -> None:
    if method.gelu_method == "rk8":
        cfg.functions.gelu_method = "rk8"
        cfg.functions.gelu_rk8_tau = 2.8
        cfg.functions.gelu_rk8_compare_bitwidth = int(method.compare_bitwidth or 64)
        cfg.functions.use_cuda = bool(method.use_cuda and torch.cuda.is_available())
    elif method.gelu_method == "fourier":
        cfg.functions.gelu_method = "fourier"
        cfg.functions.gelu_fs_terms = 8
        cfg.functions.gelu_fs_period = 8
    elif method.gelu_method == "bolt":
        cfg.functions.gelu_method = "bolt"
    elif method.gelu_method == "degree16":
        cfg.functions.gelu_method = "degree16"
        cfg.functions.gelu_degree16_compare_bitwidth = int(method.compare_bitwidth or 32)
        cfg.functions.use_cuda = bool(method.use_cuda and torch.cuda.is_available())
    else:
        raise ValueError(f"unsupported GELU method: {method.gelu_method}")


def _run_worker(
    rank: int,
    world_size: int,
    result_queue: mp.Queue,
    *,
    batch_size: int,
    method_label: str,
    seed: int,
    rendezvous_path: str,
    output_path: str,
) -> None:
    import warnings

    faulthandler.enable(all_threads=True)
    warnings.filterwarnings("ignore", message=".*__torch_function__.*")

    method = METHOD_SPECS[method_label]

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file://{rendezvous_path}"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(34000 + (batch_size % 1000))

    import sys

    sys.path.insert(0, str(SHAFT_ROOT))

    import crypten
    import crypten.communicator as comm
    from crypten.config import cfg

    crypten.init()
    if method.gelu_method == "degree16":
        sys.path.insert(0, str(REPO_ROOT / "PRECISE" / "Test" / "code_degree16_kernel"))
        from degree16_masked_runtime_patch import maybe_install_degree16_patch

        maybe_install_degree16_patch()
    _configure_gelu_method(cfg, method)

    device = "cuda" if method.use_cuda and torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    x_plain = torch.rand(batch_size, dtype=torch.float32, device=device) * 10.0 - 5.0
    y_true = torch.nn.functional.gelu(x_plain, approximate="none")

    warmup_batch = min(100, batch_size)
    x_small = crypten.cryptensor(x_plain[:warmup_batch], src=0)
    _ = x_small.gelu(approximate="none")
    _sync_cuda_if_needed(device)
    comm.get().barrier()

    comm.get().reset_communication_stats()
    x_enc = crypten.cryptensor(x_plain, src=0)
    _sync_cuda_if_needed(device)
    comm.get().barrier()
    comm.get().reset_communication_stats()

    _sync_cuda_if_needed(device)
    start_time = time.perf_counter()
    y_enc = x_enc.gelu(approximate="none")
    _sync_cuda_if_needed(device)
    runtime_ms = (time.perf_counter() - start_time) * 1000.0

    comm_stats = comm.get().get_communication_stats()
    y_pred = y_enc.get_plain_text()

    if rank == 0:
        err = (y_pred - y_true).abs()
        err_mask = (x_plain >= -2.7) & (x_plain <= 2.7)
        err_in_range = err[err_mask]
        torch.save(y_pred.detach().cpu(), output_path)
        result_queue.put(
            {
                "runtime_ms": float(runtime_ms),
                "comm_mb": float(comm_stats["bytes"] / (1024 * 1024)),
                "rounds": int(comm_stats["rounds"]),
                "mean_err_vs_plaintext": float(err_in_range.mean().item()) if err_in_range.numel() else 0.0,
                "max_err_vs_plaintext": float(err_in_range.max().item()) if err_in_range.numel() else 0.0,
                "output_path": output_path,
                "device": device,
            }
        )


def _run_single_test(*, batch_size: int, method_label: str, seed: int) -> Dict[str, object]:
    rendezvous_path = f"/tmp/compare32_gelu_{method_label}_{batch_size}_{uuid.uuid4().hex}"
    output_path = f"/tmp/compare32_gelu_output_{method_label}_{batch_size}_{uuid.uuid4().hex}.pt"
    queue: mp.Queue = mp.Queue()
    processes: List[mp.Process] = []
    try:
        for rank in range(2):
            process = mp.Process(
                target=_run_worker,
                args=(rank, 2, queue),
                kwargs={
                    "batch_size": batch_size,
                    "method_label": method_label,
                    "seed": seed,
                    "rendezvous_path": rendezvous_path,
                    "output_path": output_path,
                },
            )
            process.start()
            processes.append(process)

        deadline = time.time() + 1800
        while True:
            all_exited = True
            for process in processes:
                process.join(timeout=0.2)
                if process.exitcode is None:
                    all_exited = False
                    continue
                if process.exitcode != 0:
                    for other in processes:
                        if other.is_alive():
                            other.terminate()
                    raise RuntimeError(
                        f"GELU worker failed for {method_label}, batch_size={batch_size}, "
                        f"pid={process.pid}, exitcode={process.exitcode}"
                    )
            if all_exited:
                break
            if time.time() > deadline:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                raise TimeoutError(f"GELU worker timed out for {method_label}, batch_size={batch_size}")

        payload = queue.get(timeout=60)
        payload["output"] = torch.load(payload["output_path"], map_location="cpu").numpy()
        return payload
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        if os.path.exists(rendezvous_path):
            os.remove(rendezvous_path)
        if os.path.exists(output_path):
            os.remove(output_path)


def _seed_for(batch_size: int, repeat_id: int) -> int:
    return 20260402 + batch_size + repeat_id * 100003


def _diff_against_baseline(current: Optional[np.ndarray], baseline: Optional[np.ndarray]) -> tuple[Optional[float], Optional[float]]:
    if current is None or baseline is None:
        return None, None
    diff = np.abs(current.astype(np.float64) - baseline.astype(np.float64))
    return float(diff.mean()), float(diff.max())


def _build_record(
    *,
    network: str,
    repeat_id: int,
    batch_size: int,
    method_label: str,
    payload: Dict[str, object],
    baseline_output: Optional[np.ndarray],
) -> Dict[str, object]:
    compare_bitwidth = METHOD_SPECS[method_label].compare_bitwidth
    output = payload.pop("output")
    mean_abs_diff, max_abs_diff = _diff_against_baseline(output, baseline_output)
    if method_label in ("bolt", "fourier"):
        mean_abs_diff = None
        max_abs_diff = None
    elif method_label == "rk8_64":
        mean_abs_diff = 0.0
        max_abs_diff = 0.0

    return {
        "network": network,
        "repeat_id": int(repeat_id),
        "method": method_label,
        "compare_bitwidth": compare_bitwidth,
        "batch_size": int(batch_size),
        "runtime_ms": float(payload["runtime_ms"]),
        "comm_mb": float(payload["comm_mb"]),
        "rounds": int(payload["rounds"]),
        "mean_err_vs_plaintext": float(payload["mean_err_vs_plaintext"]),
        "max_err_vs_plaintext": float(payload["max_err_vs_plaintext"]),
        "mean_abs_diff_vs_rk8_64": mean_abs_diff,
        "max_abs_diff_vs_rk8_64": max_abs_diff,
        "device": payload.get("device", "cpu"),
    }


def _iter_methods(method_names: Iterable[str]) -> List[str]:
    resolved = []
    for name in method_names:
        if name not in METHOD_SPECS:
            raise KeyError(f"unknown GELU method label: {name}")
        resolved.append(name)
    return resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--network", type=str, required=True, help="Logical network label, e.g. LAN or WAN.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default=None,
        help="Comma-separated batch sizes. Defaults to 2^14,2^16,2^18,2^20.",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="bolt,fourier,rk8_64,rk8_32",
        help="Comma-separated method labels.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")

    mp.set_start_method("spawn", force=True)

    batch_sizes = _parse_csv_list(args.batch_sizes, int) or list(DEFAULT_BATCH_SIZES)
    method_names = _iter_methods(_parse_csv_list(args.methods, str) or [])

    raw_root = args.output_dir / "raw"
    for batch_size in batch_sizes:
        for repeat_id in range(1, args.repeats + 1):
            seed = _seed_for(batch_size, repeat_id)
            payloads: Dict[str, Dict[str, object]] = {}
            baseline_output: Optional[np.ndarray] = None

            for method_label in method_names:
                payload = _run_single_test(batch_size=batch_size, method_label=method_label, seed=seed)
                payloads[method_label] = payload
                if method_label == "rk8_64":
                    baseline_output = payload["output"]

            for method_label in method_names:
                record = _build_record(
                    network=args.network,
                    repeat_id=repeat_id,
                    batch_size=batch_size,
                    method_label=method_label,
                    payload=dict(payloads[method_label]),
                    baseline_output=baseline_output,
                )
                output_path = (
                    raw_root
                    / method_label
                    / f"batch_{batch_size}"
                    / f"repeat_{repeat_id:02d}.json"
                )
                _write_json(output_path, record)
                print(
                    f"[GELU][{args.network}] batch={batch_size} repeat={repeat_id:02d} "
                    f"method={method_label} runtime_ms={record['runtime_ms']:.2f} "
                    f"comm_mb={record['comm_mb']:.4f} rounds={record['rounds']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
