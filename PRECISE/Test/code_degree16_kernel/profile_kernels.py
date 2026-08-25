#!/usr/bin/env python3
"""Section-level profiling of the three masked-kernel activations (CUDA, 2PC).

Sections per op:
  material          dealer material generation alone
  kernel (total)    kernel-only protocol call (includes material)
  guard+select      full - kernel_only
"""

import os, sys, time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "SHAFT"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import crypten
import crypten.communicator as comm
from crypten.config import cfg
from crypten.mpc import run_multiprocess

N = 262144  # 2^18


def _t(fn, sync):
    fn(); sync()               # warmup
    start = time.perf_counter()
    fn(); sync()
    return (time.perf_counter() - start) * 1000.0


@run_multiprocess(world_size=2)
def profile():
    import degree16_masked_runtime_patch as g16
    import sigmoid17_masked_runtime_patch as s17
    import tanh17_masked_runtime_patch as t17
    g16.maybe_install_degree16_patch()
    s17.maybe_install_sigmoid17_patch()
    t17.maybe_install_tanh17_patch()
    cfg.functions.gelu_method = "degree16"
    cfg.functions.sigmoid_method = "degree17"
    cfg.functions.tanh_method = "degree17"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.functions.use_cuda = device == "cuda"
    rank = comm.get().get_rank()
    sync = (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: None)

    x = torch.rand(N, device=device) * 8.0 - 4.0
    xe = crypten.cryptensor(x, src=0)

    rows = {}
    for name, mod, call in (
        ("gelu", g16, lambda e: e.gelu()),
        ("sigmoid", s17, lambda e: e.sigmoid()),
        ("tanh", t17, lambda e: e.tanh()),
    ):
        t_mat = _t(lambda: mod._dealer_material(N, torch.device(device)), sync)
        setattr(cfg.functions, f"{'gelu_degree16' if name=='gelu' else name+'_degree17'}_kernel_only", True)
        comm.get().barrier()
        t_kernel = _t(lambda: call(xe), sync)
        setattr(cfg.functions, f"{'gelu_degree16' if name=='gelu' else name+'_degree17'}_kernel_only", False)
        comm.get().barrier()
        t_full = _t(lambda: call(xe), sync)
        rows[name] = (t_mat, t_kernel, t_full)

    if rank == 0:
        print(f"\n=== section profile @ n=2^18, device={device} (ms) ===")
        print(f"{'op':8s} {'material':>9s} {'kernel(incl)':>13s} {'guard+sel':>10s} {'full':>8s}")
        for name, (m, k, f) in rows.items():
            print(f"{name:8s} {m:9.1f} {k:13.1f} {f-k:10.1f} {f:8.1f}")
    return rows


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    profile()
