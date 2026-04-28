#!/usr/bin/env python3
"""texttrigonometric triple"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import math
import crypten
from crypten.config import cfg
from crypten.common.util import torch_stack
from multiprocess_launcher import MultiProcessLauncher

def main():
    crypten.init()

    period = 8
    terms = 8

    if crypten.comm.get().get_rank() == 0:
        print("=" * 70)
        print("text Trigonometric Triple analysis")
        print("=" * 70)

    # textrandomtext
    torch.manual_seed(42)
    size = (10000, 768)
    x_large = torch.rand(*size) * 10 - 5  # [-5, 5]
    abs_x = x_large.abs()

    # text
    abs_x_enc = crypten.cryptensor(abs_x)

    # texttrigonometric triple
    provider = crypten.mpc.get_default_provider()
    k = [i * 2 * math.pi / period for i in range(1, terms + 1)]
    t, u, v = provider.generate_trig_triple(abs_x_enc.size(), period, terms, device=abs_x_enc.device)

    # textplaintexttext
    t_plain = t.get_plain_text()
    u_plain = u.get_plain_text()  # shape: (terms, 10000, 768)
    v_plain = v.get_plain_text()

    # computedelta
    delta_enc = abs_x_enc - t
    delta_plain = delta_enc.get_plain_text()

    if crypten.comm.get().get_rank() == 0:
        print(f"\nt text:")
        print(f"  text: [{t_plain.min().item():.4f}, {t_plain.max().item():.4f}]")
        print(f"  mean: {t_plain.mean().item():.4f}")
        print(f"  standard deviation: {t_plain.std().item():.4f}")

        print(f"\ndelta = abs_x - t text:")
        print(f"  text: [{delta_plain.min().item():.4f}, {delta_plain.max().item():.4f}]")
        print(f"  mean: {delta_plain.mean().item():.4f}")

    # textsin(kt)textcos(kt)textprecision
    if crypten.comm.get().get_rank() == 0:
        print(f"\ntext sin(kt) text cos(kt) textprecision:")

    total_sin_err = 0
    total_cos_err = 0
    max_sin_err = 0
    max_cos_err = 0

    for i in range(terms):
        ki = k[i]
        kt = ki * t_plain

        # text
        sin_kt_true = torch.sin(kt)
        cos_kt_true = torch.cos(kt)

        # MPCtext
        sin_kt_mpc = u_plain[i]
        cos_kt_mpc = v_plain[i]

        sin_err = (sin_kt_mpc - sin_kt_true).abs()
        cos_err = (cos_kt_mpc - cos_kt_true).abs()

        total_sin_err += sin_err.mean().item()
        total_cos_err += cos_err.mean().item()
        max_sin_err = max(max_sin_err, sin_err.max().item())
        max_cos_err = max(max_cos_err, cos_err.max().item())

        if crypten.comm.get().get_rank() == 0:
            # text
            sin_large = sin_err > 0.01
            cos_large = cos_err > 0.01

            if sin_large.sum().item() > 0 or cos_large.sum().item() > 0:
                print(f"  k={i+1}: sintext={sin_large.sum().item()}, costext={cos_large.sum().item()}")

    if crypten.comm.get().get_rank() == 0:
        print(f"\ntextsin(kt)text: text={total_sin_err/terms:.6f}, text={max_sin_err:.6f}")
        print(f"textcos(kt)text: text={total_cos_err/terms:.6f}, text={max_cos_err:.6f}")

    # textcomputeFouriertext
    if crypten.comm.get().get_rank() == 0:
        print(f"\n" + "=" * 70)
        print("textcomputeFouriertextMPCcomparison")
        print("=" * 70)

    beta_sin = torch.tensor([-0.0818, -0.0809, -0.0424, -0.0176, -0.0079, -0.0043, -0.0026, -0.0017])

    # textcompute sin(k*abs_x) = v*p + u*q
    fs_result_manual = torch.zeros(size)

    for i in range(terms):
        ki = k[i]

        # p = sin(k*delta), q = cos(k*delta)
        p = torch.sin(ki * delta_plain)
        q = torch.cos(ki * delta_plain)

        # sin(k*abs_x) = cos(kt)*sin(k*delta) + sin(kt)*cos(k*delta)
        # textMPCtextu, vtext
        sin_kx = v_plain[i] * p + u_plain[i] * q

        fs_result_manual += beta_sin[i].item() * sin_kx

    # textFouriertext
    fs_true = torch.zeros(size)
    for i in range(terms):
        ki = k[i]
        fs_true += beta_sin[i].item() * torch.sin(ki * abs_x)

    # comparison
    fs_err = (fs_result_manual - fs_true).abs()

    if crypten.comm.get().get_rank() == 0:
        print(f"\nFouriertext (plaintexttextMPC):")
        print(f"  text: {fs_err.mean().item():.6f}")
        print(f"  text: {fs_err.max().item():.6f}")

        # textbittext
        max_idx = fs_err.argmax().item()
        row = max_idx // 768
        col = max_idx % 768

        print(f"\ntextbittext: [{row}, {col}]")
        print(f"  x = {x_large[row, col].item():.6f}")
        print(f"  abs_x = {abs_x[row, col].item():.6f}")
        print(f"  t = {t_plain[row, col].item():.6f}")
        print(f"  delta = {delta_plain[row, col].item():.6f}")
        print(f"  textFS = {fs_true[row, col].item():.6f}")
        print(f"  textcomputeFS = {fs_result_manual[row, col].item():.6f}")

        # text
        print(f"\ntext:")
        for i in range(terms):
            ki = k[i]
            kt = ki * t_plain[row, col].item()
            k_delta = ki * delta_plain[row, col].item()
            k_abs_x = ki * abs_x[row, col].item()

            sin_kt_mpc = u_plain[i, row, col].item()
            cos_kt_mpc = v_plain[i, row, col].item()
            sin_kt_true = math.sin(kt)
            cos_kt_true = math.cos(kt)

            sin_delta = math.sin(k_delta)
            cos_delta = math.cos(k_delta)

            result_sin_kx = cos_kt_mpc * sin_delta + sin_kt_mpc * cos_delta
            true_sin_kx = math.sin(k_abs_x)

            err = result_sin_kx - true_sin_kx

            print(f"  k={i+1}: sin(kt)text={sin_kt_mpc-sin_kt_true:.6f}, cos(kt)text={cos_kt_mpc-cos_kt_true:.6f}, sin(kx)text={err:.6f}")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
