#!/usr/bin/env python3
"""textMPCtextprecisiontext"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import math
import crypten
from crypten.config import cfg
from multiprocess_launcher import MultiProcessLauncher

def main():
    crypten.init()

    if crypten.comm.get().get_rank() == 0:
        print("=" * 70)
        print("MPC textprecisiontest")
        print("=" * 70)

    # testtextdatatextprecision
    torch.manual_seed(42)

    # text _fourier_series text
    # res = ((v * p + u * q) * beta_sin).sum(dim=0)

    # createtextdata
    size = (10000, 768)
    terms = 8
    period = 8

    # text sin(kt), cos(kt) - text [-1, 1]
    u = torch.rand(terms, *size) * 2 - 1  # sin(kt)
    v = torch.rand(terms, *size) * 2 - 1  # cos(kt)

    # text sin(k*delta), cos(k*delta) - text [-1, 1]
    p = torch.rand(terms, *size) * 2 - 1
    q = torch.rand(terms, *size) * 2 - 1

    beta_sin = torch.tensor([-0.0818, -0.0809, -0.0424, -0.0176, -0.0079, -0.0043, -0.0026, -0.0017])
    beta_sin = beta_sin.view(-1, 1, 1)

    # plaintextcompute
    res_plain = ((v * p + u * q) * beta_sin).sum(dim=0)

    # MPCcompute
    u_enc = crypten.cryptensor(u)
    v_enc = crypten.cryptensor(v)

    # v * p (MPC × plaintext)
    vp = v_enc * p
    # u * q (MPC × plaintext)
    uq = u_enc * q

    # v*p + u*q
    vp_uq = vp + uq

    # text beta_sin
    result = (vp_uq * beta_sin)

    # text
    result = result.sum(dim=0)

    result_plain = result.get_plain_text()

    # computetext
    errors = (result_plain - res_plain).abs()
    max_err = errors.max().item()
    mean_err = errors.mean().item()

    if crypten.comm.get().get_rank() == 0:
        print(f"\ntexttest ({size}):")
        print(f"  text: {mean_err:.6f}")
        print(f"  text: {max_err:.6f}")

        # textbittext
        max_idx = errors.argmax().item()
        row = max_idx // 768
        col = max_idx % 768

        print(f"\ntextbittext: [{row}, {col}]")
        print(f"  plaintextresult: {res_plain[row, col].item():.6f}")
        print(f"  MPCresult: {result_plain[row, col].item():.6f}")

        # textdistribution
        thresholds = [0.001, 0.01, 0.1, 0.3]
        for t in thresholds:
            count = (errors > t).sum().item()
            pct = count / errors.numel() * 100
            print(f"  text > {t}: {count} ({pct:.4f}%)")

    # testtext
    if crypten.comm.get().get_rank() == 0:
        print("\n" + "=" * 70)
        print("texttest")
        print("=" * 70)

    # test [-1, 1] × [-1, 1]
    test_vals = torch.tensor([0.999, 1.0, -1.0, -0.999, 0.5, -0.5])

    for v1 in test_vals:
        for v2 in test_vals:
            expected = (v1 * v2).item()

            v1_enc = crypten.cryptensor(torch.tensor([v1]))
            result_enc = v1_enc * v2.item()
            result_val = result_enc.get_plain_text()[0].item()

            err = result_val - expected

            if crypten.comm.get().get_rank() == 0:
                if abs(err) > 0.001:
                    print(f"  {v1.item():.3f} × {v2.item():.3f} = {expected:.6f}, MPC={result_val:.6f}, err={err:.6f} *** text!")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
