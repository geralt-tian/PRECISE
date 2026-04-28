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
from typing import Dict, List, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
SHAFT_ROOT = REPO_ROOT / "SHAFT"
PATCH_ROOT = REPO_ROOT / "PRECISE" / "Test" / "code_degree_eval"
Q16_SCALE = 65536
METHOD_ORDER = ["bolt", "fourier", "degree8", "degree14"]
METHOD_DISPLAY = {
    "bolt": "BOLT",
    "fourier": "SHAFT (Fourier)",
    "degree8": "degree-8 (ours)",
    "degree14": "degree-14 (ours)",
}


@dataclass(frozen=True)
class MethodSpec:
    label: str
    gelu_method: str
    compare_bitwidth: Optional[int]
    tau: Optional[float]
    use_cuda: bool = True
    install_degree14_patch: bool = False


METHOD_SPECS: Dict[str, MethodSpec] = {
    "bolt": MethodSpec(label="bolt", gelu_method="bolt", compare_bitwidth=None, tau=None, use_cuda=True),
    "fourier": MethodSpec(label="fourier", gelu_method="fourier", compare_bitwidth=None, tau=None, use_cuda=True),
    "degree8": MethodSpec(label="degree8", gelu_method="rk8", compare_bitwidth=32, tau=2.8, use_cuda=True),
    "degree14": MethodSpec(
        label="degree14",
        gelu_method="degree14",
        compare_bitwidth=32,
        tau=4.0,
        use_cuda=True,
        install_degree14_patch=True,
    ),
}


def _sync_cuda_if_needed(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _configure_method(cfg, method: MethodSpec) -> None:
    if method.gelu_method == "rk8":
        cfg.functions.gelu_method = "rk8"
        cfg.functions.gelu_rk8_tau = float(method.tau or 2.8)
        cfg.functions.gelu_rk8_compare_bitwidth = int(method.compare_bitwidth or 32)
        cfg.functions.use_cuda = bool(method.use_cuda and torch.cuda.is_available())
    elif method.gelu_method == "fourier":
        cfg.functions.gelu_method = "fourier"
        cfg.functions.gelu_fs_terms = 8
        cfg.functions.gelu_fs_period = 8
    elif method.gelu_method == "bolt":
        cfg.functions.gelu_method = "bolt"
    elif method.gelu_method == "degree14":
        cfg.functions.gelu_method = "degree14"
        cfg.functions.gelu_degree14_compare_bitwidth = int(method.compare_bitwidth or 32)
        cfg.functions.use_cuda = bool(method.use_cuda and torch.cuda.is_available())
    else:
        raise ValueError(f"unsupported GELU method: {method.gelu_method}")


def _run_worker(rank, world_size, result_queue, *, method_label: str, x_values: List[float], output_path: str):
    import warnings

    faulthandler.enable(all_threads=True)
    warnings.filterwarnings("ignore", message=".*__torch_function__.*")

    method = METHOD_SPECS[method_label]
    rendezvous_path = f"/tmp/gelu_ulp_{method_label}_{uuid.uuid4().hex}"

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file://{rendezvous_path}"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(36000 + (len(x_values) % 1000))

    import sys

    sys.path.insert(0, str(SHAFT_ROOT))
    sys.path.insert(0, str(PATCH_ROOT))

    import crypten
    import crypten.communicator as comm
    from crypten.config import cfg

    if method.install_degree14_patch:
        from degree14_fixed16_runtime_patch import maybe_install_degree14_patch

        maybe_install_degree14_patch()

    crypten.init()
    _configure_method(cfg, method)

    device = "cuda" if method.use_cuda and torch.cuda.is_available() else "cpu"
    x_plain = torch.tensor(x_values, dtype=torch.float32, device=device)
    y_true = torch.nn.functional.gelu(x_plain, approximate="none")

    warmup_batch = min(128, x_plain.numel())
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
        torch.save({"x": x_plain.detach().cpu(), "y_true": y_true.detach().cpu(), "y_pred": y_pred.detach().cpu()}, output_path)
        result_queue.put(
            {
                "runtime_ms": float(runtime_ms),
                "comm_mb": float(comm_stats["bytes"] / (1024 * 1024)),
                "rounds": int(comm_stats["rounds"]),
                "output_path": output_path,
                "device": device,
            }
        )

    if os.path.exists(rendezvous_path):
        os.remove(rendezvous_path)


def _run_single(method_label: str, x_values: List[float]) -> Dict[str, object]:
    output_path = f"/tmp/gelu_ulp_output_{method_label}_{uuid.uuid4().hex}.pt"
    queue: mp.Queue = mp.Queue()
    processes: List[mp.Process] = []
    try:
        for rank in range(2):
            p = mp.Process(
                target=_run_worker,
                args=(rank, 2, queue),
                kwargs={"method_label": method_label, "x_values": x_values, "output_path": output_path},
            )
            p.start()
            processes.append(p)
        deadline = time.time() + 3600
        while True:
            all_exited = True
            for p in processes:
                p.join(timeout=0.2)
                if p.exitcode is None:
                    all_exited = False
                    continue
                if p.exitcode != 0:
                    for other in processes:
                        if other.is_alive():
                            other.terminate()
                    raise RuntimeError(f"ULP worker failed for {method_label}, pid={p.pid}, exitcode={p.exitcode}")
            if all_exited:
                break
            if time.time() > deadline:
                for p in processes:
                    if p.is_alive():
                        p.terminate()
                raise TimeoutError(f"ULP worker timed out for {method_label}")
        payload = queue.get(timeout=60)
        tensors = torch.load(payload["output_path"], map_location="cpu")
        payload.update(tensors)
        return payload
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
        if os.path.exists(output_path):
            os.remove(output_path)


def _ulp_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> Dict[str, object]:
    abs_err = (y_pred - y_true).abs()
    true_q = torch.round(y_true * Q16_SCALE).to(torch.int64)
    pred_q = torch.round(y_pred * Q16_SCALE).to(torch.int64)
    ulp = (pred_q - true_q).abs()
    return {
        "avg_ulp": float(ulp.float().mean().item()),
        "max_ulp": int(ulp.max().item()),
        "mean_abs_err": float(abs_err.mean().item()),
        "max_abs_err": float(abs_err.max().item()),
        "abs_err": abs_err.tolist(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure Q16 ULP and absolute error for GELU protocols over [-4, 4].")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--summary-points", type=int, default=65536)
    parser.add_argument("--curve-points", type=int, default=4001)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mp.set_start_method("spawn", force=True)

    summary_x = torch.linspace(-4.0, 4.0, steps=args.summary_points, dtype=torch.float32).tolist()
    curve_x = torch.linspace(-4.0, 4.0, steps=args.curve_points, dtype=torch.float32).tolist()

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "q16_scale": Q16_SCALE,
        "summary_points": args.summary_points,
        "curve_points": args.curve_points,
        "methods": {},
    }

    for method in METHOD_ORDER:
        summary_run = _run_single(method, summary_x)
        curve_run = _run_single(method, curve_x)
        summary_metrics = _ulp_metrics(summary_run["y_true"], summary_run["y_pred"])
        curve_metrics = _ulp_metrics(curve_run["y_true"], curve_run["y_pred"])
        payload["methods"][method] = {
            "paper_name": METHOD_DISPLAY[method],
            "runtime_ms_summary_grid": summary_run["runtime_ms"],
            "comm_mb_summary_grid": summary_run["comm_mb"],
            "rounds_summary_grid": summary_run["rounds"],
            "avg_ulp": summary_metrics["avg_ulp"],
            "max_ulp": summary_metrics["max_ulp"],
            "mean_abs_err": summary_metrics["mean_abs_err"],
            "max_abs_err": summary_metrics["max_abs_err"],
            "curve_x": curve_run["x"].tolist(),
            "curve_abs_err": curve_metrics["abs_err"],
        }
        print(
            f"[{method}] avg_ulp={summary_metrics['avg_ulp']:.2f} max_ulp={summary_metrics['max_ulp']} "
            f"mean_abs_err={summary_metrics['mean_abs_err']:.6f} max_abs_err={summary_metrics['max_abs_err']:.6f}",
            flush=True,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
