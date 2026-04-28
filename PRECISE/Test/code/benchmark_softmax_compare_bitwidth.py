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
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[3]
SHAFT_ROOT = REPO_ROOT / "SHAFT"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "PRECISE" / "Test" / "results" / "compare32_operator_softmax"
DEFAULT_SHAPES: Sequence[Tuple[int, int]] = (
    (1, 768),
    (12, 512),
    (12, 1024),
    (144, 512),
)


@dataclass(frozen=True)
class MethodSpec:
    label: str
    softmax_method: str
    compare_bitwidth: Optional[int]
    use_cuda: bool = True


METHOD_SPECS: Dict[str, MethodSpec] = {
    "reciprocal": MethodSpec(label="reciprocal", softmax_method="reciprocal", compare_bitwidth=None, use_cuda=True),
    "ode": MethodSpec(label="ode", softmax_method="ode", compare_bitwidth=None, use_cuda=True),
    "rk2_64": MethodSpec(label="rk2_64", softmax_method="rk2", compare_bitwidth=64, use_cuda=True),
    "rk2_32": MethodSpec(label="rk2_32", softmax_method="rk2", compare_bitwidth=32, use_cuda=True),
}


def _write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _parse_int_pairs(raw: Optional[str]) -> Optional[List[Tuple[int, int]]]:
    if raw is None or raw.strip() == "":
        return None
    items: List[Tuple[int, int]] = []
    for token in raw.split(","):
        token = token.strip().lower()
        if not token:
            continue
        left, right = token.split("x", 1)
        items.append((int(left), int(right)))
    return items


def _parse_csv_list(raw: Optional[str], caster=str) -> Optional[List]:
    if raw is None or raw.strip() == "":
        return None
    return [caster(item.strip()) for item in raw.split(",") if item.strip()]


def _sync_cuda_if_needed(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _configure_softmax_method(cfg, method: MethodSpec) -> None:
    cfg.functions.softmax_ode_clip = True
    cfg.functions.softmax_ode_ub = 12
    cfg.functions.softmax_ode_lb = -4

    if method.softmax_method == "reciprocal":
        cfg.functions.softmax_method = "reciprocal"
        cfg.functions.reciprocal_nr_iters = 10
    elif method.softmax_method == "ode":
        cfg.functions.softmax_method = "ode"
        cfg.functions.softmax_ode_iter_num = 32
    elif method.softmax_method == "rk2":
        cfg.functions.softmax_method = "rk2"
        cfg.functions.softmax_rk2_iter_num = 8
        cfg.functions.softmax_rk2_compare_bitwidth = 32
        cfg.functions.softmax_rk2_use_32bit_compare = bool(method.compare_bitwidth == 32)
        cfg.functions.use_cuda = bool(method.use_cuda and torch.cuda.is_available())
    else:
        raise ValueError(f"unsupported softmax method: {method.softmax_method}")


def _run_worker(
    rank: int,
    world_size: int,
    result_queue: mp.Queue,
    *,
    num_rows: int,
    softmax_dim: int,
    method_label: str,
    seed: int,
    rendezvous_path: str,
    output_path: str,
) -> None:
    import warnings

    faulthandler.enable(all_threads=True)
    warnings.filterwarnings("ignore", message=".*__torch_function__.*")

    method = METHOD_SPECS[method_label]
    config_id = f"{num_rows}x{softmax_dim}"

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file://{rendezvous_path}"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(35000 + ((num_rows * softmax_dim) % 1000))

    import sys

    sys.path.insert(0, str(SHAFT_ROOT))

    import crypten
    import crypten.communicator as comm
    from crypten.config import cfg

    crypten.init()
    _configure_softmax_method(cfg, method)

    device = "cuda" if method.use_cuda and torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    total_elements = num_rows * softmax_dim
    x_plain = torch.rand(num_rows, softmax_dim, dtype=torch.float32, device=device) * 16.0 - 4.0
    y_true = torch.nn.functional.softmax(x_plain, dim=-1)

    warmup_rows = min(2, num_rows)
    x_small = crypten.cryptensor(x_plain[:warmup_rows], src=0)
    _ = x_small.softmax(dim=-1)
    _sync_cuda_if_needed(device)
    comm.get().barrier()

    comm.get().reset_communication_stats()
    x_enc = crypten.cryptensor(x_plain, src=0)
    _sync_cuda_if_needed(device)
    comm.get().barrier()
    comm.get().reset_communication_stats()

    _sync_cuda_if_needed(device)
    start_time = time.perf_counter()
    y_enc = x_enc.softmax(dim=-1)
    _sync_cuda_if_needed(device)
    runtime_ms = (time.perf_counter() - start_time) * 1000.0

    comm_stats = comm.get().get_communication_stats()
    y_pred = y_enc.get_plain_text()

    if rank == 0:
        err = (y_pred - y_true).abs()
        eps = 1e-10
        kl_div = (y_true * torch.log((y_true + eps) / (y_pred + eps))).sum(dim=-1).mean().item()
        torch.save(y_pred.detach().cpu(), output_path)
        result_queue.put(
            {
                "shape": config_id,
                "total_elements": total_elements,
                "runtime_ms": float(runtime_ms),
                "comm_mb": float(comm_stats["bytes"] / (1024 * 1024)),
                "rounds": int(comm_stats["rounds"]),
                "mean_err_vs_plaintext": float(err.mean().item()),
                "max_err_vs_plaintext": float(err.max().item()),
                "kl_div_vs_plaintext": float(kl_div),
                "output_path": output_path,
                "device": device,
            }
        )


def _run_single_test(*, num_rows: int, softmax_dim: int, method_label: str, seed: int) -> Dict[str, object]:
    rendezvous_path = f"/tmp/compare32_softmax_{method_label}_{num_rows}x{softmax_dim}_{uuid.uuid4().hex}"
    output_path = f"/tmp/compare32_softmax_output_{method_label}_{num_rows}x{softmax_dim}_{uuid.uuid4().hex}.pt"
    queue: mp.Queue = mp.Queue()
    processes: List[mp.Process] = []
    try:
        for rank in range(2):
            process = mp.Process(
                target=_run_worker,
                args=(rank, 2, queue),
                kwargs={
                    "num_rows": num_rows,
                    "softmax_dim": softmax_dim,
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
                        f"Softmax worker failed for {method_label}, shape=({num_rows}, {softmax_dim}), "
                        f"pid={process.pid}, exitcode={process.exitcode}"
                    )
            if all_exited:
                break
            if time.time() > deadline:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                raise TimeoutError(
                    f"Softmax worker timed out for {method_label}, shape=({num_rows}, {softmax_dim})"
                )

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


def _seed_for(num_rows: int, softmax_dim: int, repeat_id: int) -> int:
    return 20260402 + num_rows * 1009 + softmax_dim + repeat_id * 100003


def _diff_against_baseline(current: Optional[np.ndarray], baseline: Optional[np.ndarray]) -> tuple[Optional[float], Optional[float]]:
    if current is None or baseline is None:
        return None, None
    diff = np.abs(current.astype(np.float64) - baseline.astype(np.float64))
    return float(diff.mean()), float(diff.max())


def _build_record(
    *,
    network: str,
    repeat_id: int,
    num_rows: int,
    softmax_dim: int,
    method_label: str,
    payload: Dict[str, object],
    baseline_output: Optional[np.ndarray],
) -> Dict[str, object]:
    compare_bitwidth = METHOD_SPECS[method_label].compare_bitwidth
    output = payload.pop("output")
    mean_abs_diff, max_abs_diff = _diff_against_baseline(output, baseline_output)
    if method_label in ("reciprocal", "ode"):
        mean_abs_diff = None
        max_abs_diff = None
    elif method_label == "rk2_64":
        mean_abs_diff = 0.0
        max_abs_diff = 0.0

    return {
        "network": network,
        "repeat_id": int(repeat_id),
        "method": method_label,
        "compare_bitwidth": compare_bitwidth,
        "shape": f"{num_rows}x{softmax_dim}",
        "num_rows": int(num_rows),
        "softmax_dim": int(softmax_dim),
        "runtime_ms": float(payload["runtime_ms"]),
        "comm_mb": float(payload["comm_mb"]),
        "rounds": int(payload["rounds"]),
        "mean_err_vs_plaintext": float(payload["mean_err_vs_plaintext"]),
        "max_err_vs_plaintext": float(payload["max_err_vs_plaintext"]),
        "kl_div_vs_plaintext": float(payload["kl_div_vs_plaintext"]),
        "mean_abs_diff_vs_rk2_64": mean_abs_diff,
        "max_abs_diff_vs_rk2_64": max_abs_diff,
        "device": payload.get("device", "cpu"),
    }


def _iter_methods(method_names: Iterable[str]) -> List[str]:
    resolved = []
    for name in method_names:
        if name not in METHOD_SPECS:
            raise KeyError(f"unknown Softmax method label: {name}")
        resolved.append(name)
    return resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--network", type=str, required=True, help="Logical network label, e.g. LAN or WAN.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--shapes",
        type=str,
        default=None,
        help="Comma-separated shapes like 1x768,12x512. Defaults to the paper shapes.",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="reciprocal,ode,rk2_64,rk2_32",
        help="Comma-separated method labels.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")

    mp.set_start_method("spawn", force=True)

    shapes = _parse_int_pairs(args.shapes) or list(DEFAULT_SHAPES)
    method_names = _iter_methods(_parse_csv_list(args.methods, str) or [])

    raw_root = args.output_dir / "raw"
    for num_rows, softmax_dim in shapes:
        for repeat_id in range(1, args.repeats + 1):
            seed = _seed_for(num_rows, softmax_dim, repeat_id)
            payloads: Dict[str, Dict[str, object]] = {}
            baseline_output: Optional[np.ndarray] = None

            for method_label in method_names:
                payload = _run_single_test(
                    num_rows=num_rows,
                    softmax_dim=softmax_dim,
                    method_label=method_label,
                    seed=seed,
                )
                payloads[method_label] = payload
                if method_label == "rk2_64":
                    baseline_output = payload["output"]

            for method_label in method_names:
                record = _build_record(
                    network=args.network,
                    repeat_id=repeat_id,
                    num_rows=num_rows,
                    softmax_dim=softmax_dim,
                    method_label=method_label,
                    payload=dict(payloads[method_label]),
                    baseline_output=baseline_output,
                )
                output_path = (
                    raw_root
                    / method_label
                    / f"shape_{num_rows}x{softmax_dim}"
                    / f"repeat_{repeat_id:02d}.json"
                )
                _write_json(output_path, record)
                print(
                    f"[Softmax][{args.network}] shape={num_rows}x{softmax_dim} repeat={repeat_id:02d} "
                    f"method={method_label} runtime_ms={record['runtime_ms']:.2f} "
                    f"comm_mb={record['comm_mb']:.4f} rounds={record['rounds']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
