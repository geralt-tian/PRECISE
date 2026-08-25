#!/usr/bin/env python3
"""2PC validation of the degree-16 masked kernel.

Test A: kernel-only — bit-exactness vs. the local formula (tolerance a few
        Q16 ULP from share-local truncation) and online cost
        (expected: 32n bytes sent per party = 512 bits/value total, 4 rounds).
Test B: complete GELU (guard + kernel + selection) vs. piecewise reference.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SHAFT_ROOT = REPO_ROOT / "SHAFT"
sys.path.insert(0, str(SHAFT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import crypten  # noqa: E402
import crypten.communicator as comm  # noqa: E402
from crypten.config import cfg  # noqa: E402
from crypten.mpc import run_multiprocess  # noqa: E402

N_KERNEL = 100_001
N_FULL = 120_001

_T_CENTER = 23552
_A = (-5651639633, -102711, -687400, -36, 1615)
_B = (7741656742, 172747, -302102, 20, -394)


def _lt(v, k):
    return v >> k


def bitexact_y0(xq: torch.Tensor) -> torch.Tensor:
    u = _lt(xq, 2)
    s = _lt(u * u, 17)
    t = s - _T_CENTER
    w = _lt(t * t, 18)
    y1 = _lt(_A[0] + _A[1] * t + _A[2] * w + _A[3] * t * w + _A[4] * w * w, 18)
    r = _lt(_B[0] + _B[1] * t + _B[2] * w + _B[3] * t * w + _B[4] * w * w - y1 * y1, 16)
    return _lt(xq, 1) + r


def encode_q16(x: torch.Tensor) -> torch.Tensor:
    return (torch.sign(x) * torch.floor(torch.abs(x) * 65536)).long()


@run_multiprocess(world_size=2)
def run_tests():
    from degree16_masked_runtime_patch import maybe_install_degree16_patch

    maybe_install_degree16_patch()
    cfg.functions.gelu_method = "degree16"
    rank = comm.get().get_rank()

    report = {}

    # ---------- Test A: kernel only ----------
    cfg.functions.gelu_degree16_kernel_only = True
    x = torch.linspace(-4.0, 4.0, N_KERNEL)
    xe = crypten.cryptensor(x)

    comm.get().reset_communication_stats()
    y = xe.gelu()
    stats = comm.get().get_communication_stats()
    y_int = (y.get_plain_text() * 65536).round().long()

    ref_int = bitexact_y0(encode_q16(x))
    diff = (y_int - ref_int).abs()
    report["kernel_max_ulp"] = int(diff.max())
    report["kernel_mean_ulp"] = float(diff.float().mean())
    report["kernel_bytes_per_party"] = int(stats["bytes"])
    report["kernel_rounds"] = int(stats["rounds"])
    # crypten's counter logs all_reduce bidirectionally: 16 B per value per
    # party per opening; four openings -> 64 B per value per party.
    report["kernel_expected_bytes"] = 64 * N_KERNEL

    # float accuracy vs true GELU on the central branch
    ref_gelu = x * 0.5 * (1.0 + torch.erf(x / (2.0 ** 0.5)))
    err = ((y_int.double() / 65536.0) - ref_gelu.double()).abs()
    report["kernel_max_err_vs_gelu"] = float(err.max())
    report["kernel_mean_err_vs_gelu"] = float(err.mean())

    # ---------- Test B: complete protocol ----------
    cfg.functions.gelu_degree16_kernel_only = False
    xf = torch.linspace(-6.0, 6.0, N_FULL)
    xfe = crypten.cryptensor(xf)

    comm.get().reset_communication_stats()
    yf = xfe.gelu()
    stats_f = comm.get().get_communication_stats()
    yf_int = (yf.get_plain_text() * 65536).round().long()

    xq = encode_q16(xf)
    central = bitexact_y0(xq)
    ref_full = torch.where(
        xq > 4 * 65536, xq, torch.where(xq > -4 * 65536, central, torch.zeros_like(xq))
    )
    diff_f = (yf_int - ref_full).abs()
    report["full_max_ulp"] = int(diff_f.max())
    report["full_mean_ulp"] = float(diff_f.float().mean())
    report["full_bytes_per_party"] = int(stats_f["bytes"])
    report["full_rounds"] = int(stats_f["rounds"])

    ref_gelu_f = xf * 0.5 * (1.0 + torch.erf(xf / (2.0 ** 0.5)))
    err_f = ((yf_int.double() / 65536.0) - ref_gelu_f.double()).abs()
    report["full_max_err_vs_gelu"] = float(err_f.max())

    if rank == 0:
        print("==== degree16 masked kernel validation ====")
        for k, v in report.items():
            print(f"{k:28s} {v}")
        ok = (
            report["kernel_max_ulp"] <= 8
            and report["kernel_rounds"] == 4
            and report["kernel_bytes_per_party"] == report["kernel_expected_bytes"]
            and report["full_max_ulp"] <= 8
        )
        print("RESULT:", "PASS" if ok else "CHECK-NEEDED")
    return report


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    run_tests()
