#!/usr/bin/env python3
"""Operator benchmark for the degree-17 Sigmoid masked kernel (complete protocol)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "SHAFT"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import crypten  # noqa: E402
import crypten.communicator as comm  # noqa: E402
from crypten.config import cfg  # noqa: E402
from crypten.mpc import run_multiprocess  # noqa: E402


def _run_case(batch_size: int, seed: int, use_cuda: bool):
    @run_multiprocess(world_size=2)
    def _inner():
        from sigmoid17_masked_runtime_patch import maybe_install_sigmoid17_patch

        maybe_install_sigmoid17_patch()
        cfg.functions.sigmoid_method = "degree17"
        device = "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu"
        cfg.functions.use_cuda = device == "cuda"
        rank = comm.get().get_rank()

        torch.manual_seed(seed)
        x_plain = torch.rand(batch_size, dtype=torch.float32, device=device) * 24.0 - 12.0
        y_true = torch.sigmoid(x_plain)

        warm = min(100, batch_size)
        _ = crypten.cryptensor(x_plain[:warm], src=0).sigmoid()
        if device == "cuda":
            torch.cuda.synchronize()
        comm.get().barrier()

        x_enc = crypten.cryptensor(x_plain, src=0)
        if device == "cuda":
            torch.cuda.synchronize()
        comm.get().barrier()
        comm.get().reset_communication_stats()

        start = time.perf_counter()
        y_enc = x_enc.sigmoid()
        if device == "cuda":
            torch.cuda.synchronize()
        runtime_ms = (time.perf_counter() - start) * 1000.0

        stats = comm.get().get_communication_stats()
        y_pred = y_enc.get_plain_text()

        if rank == 0:
            err = (y_pred.double() - y_true.double()).abs()
            return {
                "runtime_ms": float(runtime_ms),
                "comm_mb": float(stats["bytes"] / (1024 * 1024)),
                "rounds": int(stats["rounds"]),
                "mean_err": float(err.mean()),
                "max_err": float(err.max()),
                "device": device,
            }
        return None

    results = _inner()
    for r in results or []:
        if r:
            return r
    raise RuntimeError("no result from workers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batch-sizes", default="16384,65536,262144,1048576")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    batches = [int(b) for b in args.batch_sizes.split(",")]

    for batch in batches:
        for rep in range(1, args.repeats + 1):
            seed = 20260812 + batch + rep * 7919
            payload = _run_case(batch, seed, use_cuda=not args.cpu)
            payload.update({"network": args.network, "batch": batch, "repeat": rep,
                            "method": "sigmoid_degree17"})
            out = args.output_dir / f"batch_{batch}_repeat_{rep:02d}.json"
            with open(out, "w") as f:
                json.dump(payload, f, indent=2)
            print(f"[SIGMOID][{args.network}] batch={batch} repeat={rep:02d} "
                  f"runtime_ms={payload['runtime_ms']:.2f} comm_mb={payload['comm_mb']:.4f} "
                  f"rounds={payload['rounds']} max_err={payload['max_err']:.3e}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    main()
