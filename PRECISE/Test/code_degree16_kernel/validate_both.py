#!/usr/bin/env python3
"""2PC validation of degree-16 GELU and degree-17 Sigmoid masked kernels."""

import os, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "SHAFT"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import crypten
import crypten.communicator as comm
from crypten.config import cfg
from crypten.mpc import run_multiprocess

def encode_q16(x):
    return (torch.sign(x) * torch.floor(torch.abs(x) * 65536)).long()

def bitexact_gelu(xq):
    u = xq >> 2; s = (u*u) >> 17; t = s - 23552; w = (t*t) >> 18
    y1 = (-5651639633 - 102711*t - 687400*w - 36*t*w + 1615*w*w) >> 18
    r = (7741656742 + 172747*t - 302102*w + 20*t*w - 394*w*w - y1*y1) >> 16
    return (xq >> 1) + r

def bitexact_sigmoid(xq):
    u = xq >> 6; s = (u*u) >> 15; t = s - 1280; w = (t*t) >> 12
    tw = t*w; w2 = w*w; w3 = w2*w; tw2 = t*w2
    y1 = ((16183994267) >> 25) + ((-7297249*t) >> 24) + ((23161783*w) >> 23) \
         + ((32670*tw) >> 27) + ((-89491*w2) >> 23) + ((-56*tw2) >> 24) + ((231*w3) >> 23)
    return 32768 + ((1323023*u) >> 18) + ((-999*u*t) >> 19) + ((u*w*y1) >> 17)


def bitexact_tanh(xq):
    u = xq >> 5; s = (u*u) >> 15; t = s - 1296; w = (t*t) >> 12
    y1 = (1063 + ((-298345*t) >> 18) + ((402883*w) >> 17) + ((11476*t*w) >> 22)
          + ((-31314*w*w) >> 22) + ((-23*t*w*w) >> 21) + ((118*w*w*w) >> 22))
    return ((328513*u) >> 15) + ((-481*u*t) >> 17) + ((u*w*y1) >> 17)

@run_multiprocess(world_size=2)
def run_tests():
    from degree16_masked_runtime_patch import maybe_install_degree16_patch
    from sigmoid17_masked_runtime_patch import maybe_install_sigmoid17_patch
    from tanh17_masked_runtime_patch import maybe_install_tanh17_patch
    maybe_install_degree16_patch()
    maybe_install_sigmoid17_patch()
    maybe_install_tanh17_patch()
    rank = comm.get().get_rank()
    results = {}

    # ===== GELU kernel =====
    cfg.functions.gelu_method = "degree16"
    cfg.functions.gelu_degree16_kernel_only = True
    x_g = torch.linspace(-4.5, 4.5, 50001)
    xe_g = crypten.cryptensor(x_g)
    comm.get().reset_communication_stats()
    y_g = xe_g.gelu()
    st = comm.get().get_communication_stats()
    y_g_int = (y_g.get_plain_text() * 65536).round().long()
    ref_g = bitexact_gelu(encode_q16(x_g))
    diff_g = (y_g_int - ref_g).abs()
    ref_true_g = x_g * 0.5 * (1.0 + torch.erf(x_g / 2**0.5))
    err_g = ((y_g_int.double()/65536) - ref_true_g.double()).abs()
    results["gelu_kernel_max_ulp"] = int(diff_g.max())
    results["gelu_kernel_bytes"] = int(st["bytes"])
    results["gelu_kernel_rounds"] = int(st["rounds"])
    results["gelu_kernel_max_err"] = f'{float(err_g.max()):.4e}'

    # ===== GELU complete =====
    cfg.functions.gelu_degree16_kernel_only = False
    x_gf = torch.linspace(-6.0, 6.0, 50001)
    xe_gf = crypten.cryptensor(x_gf)
    comm.get().reset_communication_stats()
    y_gf = xe_gf.gelu()
    st_gf = comm.get().get_communication_stats()
    ref_true_gf = x_gf * 0.5 * (1.0 + torch.erf(x_gf / 2**0.5))
    err_gf = ((y_gf.get_plain_text().double()) - ref_true_gf.double()).abs()
    results["gelu_full_rounds"] = int(st_gf["rounds"])
    results["gelu_full_max_err"] = f'{float(err_gf.max()):.4e}'

    # ===== Sigmoid kernel =====
    cfg.functions.sigmoid_method = "degree17"
    cfg.functions.sigmoid_degree17_kernel_only = True
    x_s = torch.linspace(-8.5, 8.5, 50001)
    xe_s = crypten.cryptensor(x_s)
    comm.get().reset_communication_stats()
    y_s = xe_s.sigmoid()
    st_s = comm.get().get_communication_stats()
    y_s_int = (y_s.get_plain_text() * 65536).round().long()
    ref_s = bitexact_sigmoid(encode_q16(x_s))
    diff_s = (y_s_int - ref_s).abs()
    ref_true_s = 1.0 / (1.0 + torch.exp(-x_s))
    err_s = ((y_s_int.double()/65536) - ref_true_s.double()).abs()
    results["sigmoid_kernel_max_ulp"] = int(diff_s.max())
    results["sigmoid_kernel_bytes"] = int(st_s["bytes"])
    results["sigmoid_kernel_rounds"] = int(st_s["rounds"])
    results["sigmoid_kernel_max_err"] = f'{float(err_s.max()):.4e}'

    # ===== Sigmoid complete =====
    cfg.functions.sigmoid_degree17_kernel_only = False
    x_sf = torch.linspace(-12.0, 12.0, 50001)
    xe_sf = crypten.cryptensor(x_sf)
    comm.get().reset_communication_stats()
    y_sf = xe_sf.sigmoid()
    st_sf = comm.get().get_communication_stats()
    ref_true_sf = 1.0 / (1.0 + torch.exp(-x_sf))
    err_sf = ((y_sf.get_plain_text().double()) - ref_true_sf.double()).abs()
    results["sigmoid_full_rounds"] = int(st_sf["rounds"])
    results["sigmoid_full_max_err"] = f'{float(err_sf.max()):.4e}'

    # ===== Tanh kernel =====
    cfg.functions.tanh_method = "degree17"
    cfg.functions.tanh_degree17_kernel_only = True
    x_t = torch.linspace(-4.0, 4.0, 50001)
    xe_t = crypten.cryptensor(x_t)
    comm.get().reset_communication_stats()
    y_t = xe_t.tanh()
    st_t = comm.get().get_communication_stats()
    y_t_int = (y_t.get_plain_text() * 65536).round().long()
    ref_t = bitexact_tanh(encode_q16(x_t))
    diff_t = (y_t_int - ref_t).abs()
    ref_true_t = torch.tanh(x_t)
    err_t = ((y_t_int.double()/65536) - ref_true_t.double()).abs()
    results["tanh_kernel_max_ulp"] = int(diff_t.max())
    results["tanh_kernel_bytes"] = int(st_t["bytes"])
    results["tanh_kernel_rounds"] = int(st_t["rounds"])
    results["tanh_kernel_max_err"] = f'{float(err_t.max()):.4e}'

    # ===== Tanh complete =====
    cfg.functions.tanh_degree17_kernel_only = False
    x_tf = torch.linspace(-6.0, 6.0, 50001)
    xe_tf = crypten.cryptensor(x_tf)
    comm.get().reset_communication_stats()
    y_tf = xe_tf.tanh()
    st_tf = comm.get().get_communication_stats()
    ref_true_tf = torch.tanh(x_tf)
    err_tf = ((y_tf.get_plain_text().double()) - ref_true_tf.double()).abs()
    results["tanh_full_rounds"] = int(st_tf["rounds"])
    results["tanh_full_max_err"] = f'{float(err_tf.max()):.4e}'

    if rank == 0:
        print("=" * 50)
        print("D16 GELU / D17 SIGMOID / D17 TANH VALIDATION")
        print("=" * 50)
        for k, v in results.items():
            print(f"  {k:30s} {v}")
        gelu_ok = results["gelu_kernel_rounds"] == 4
        sig_ok = results["sigmoid_kernel_rounds"] == 4
        tanh_ok = results["tanh_kernel_rounds"] == 4
        print(f"\nGELU kernel 4 rounds: {'PASS' if gelu_ok else 'FAIL'}")
        print(f"Sigmoid kernel 4 rounds: {'PASS' if sig_ok else 'FAIL'}")
        print(f"Tanh kernel 4 rounds: {'PASS' if tanh_ok else 'FAIL'}")
    return results

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    run_tests()
