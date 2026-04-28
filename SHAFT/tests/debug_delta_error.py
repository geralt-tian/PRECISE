#!/usr/bin/env python3
"""textdeltacomputetext"""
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

    period = 8
    terms = 8

    if crypten.comm.get().get_rank() == 0:
        print("=" * 70)
        print("Delta computetextanalysis")
        print("=" * 70)

    # textrandomtext
    torch.manual_seed(42)
    size = (10000, 768)
    x_large = torch.rand(*size) * 10 - 5  # [-5, 5]
    abs_x = x_large.abs()

    # textabs_x
    abs_x_enc = crypten.cryptensor(abs_x)

    # texttrigonometric triple
    provider = crypten.mpc.get_default_provider()
    t, u, v = provider.generate_trig_triple(abs_x_enc.size(), period, terms, device=abs_x_enc.device)

    # textttextplaintexttext(textttext)
    t_plain = t.get_plain_text()

    # computedelta = abs_x - t
    delta_enc = abs_x_enc - t
    delta_mpc = delta_enc.get_plain_text()

    # textdeltatext
    delta_true = abs_x - t_plain

    # comparison
    delta_err = (delta_mpc - delta_true).abs()

    if crypten.comm.get().get_rank() == 0:
        print(f"\nDelta computetext:")
        print(f"  text: {delta_err.mean().item():.6f}")
        print(f"  text: {delta_err.max().item():.6f}")
        print(f"  text > 0.1 text: {(delta_err > 0.1).sum().item()}")
        print(f"  text > 0.5 text: {(delta_err > 0.5).sum().item()}")
        print(f"  text > 1.0 text: {(delta_err > 1.0).sum().item()}")

        # textbittext
        max_idx = delta_err.argmax().item()
        row = max_idx // 768
        col = max_idx % 768

        print(f"\ntextbittext: [{row}, {col}]")
        print(f"  abs_x = {abs_x[row, col].item():.6f}")
        print(f"  t = {t_plain[row, col].item():.6f}")
        print(f"  textdelta = {delta_true[row, col].item():.6f}")
        print(f"  MPC delta = {delta_mpc[row, col].item():.6f}")
        print(f"  text = {delta_err[row, col].item():.6f}")

    # textabs_xtext/textprecision
    abs_x_reconstructed = abs_x_enc.get_plain_text()
    abs_x_err = (abs_x_reconstructed - abs_x).abs()

    if crypten.comm.get().get_rank() == 0:
        print(f"\nabs_x text/textprecision:")
        print(f"  text: {abs_x_err.mean().item():.6f}")
        print(f"  text: {abs_x_err.max().item():.6f}")

    # textttext/textprecision(passedget_plain_texttext)
    # text:ttextprovidergeneratetext,textsecret sharedtext
    if crypten.comm.get().get_rank() == 0:
        print(f"\ntextdeltatextbittext:")

    large_err_mask = delta_err > 0.5
    large_err_count = large_err_mask.sum().item()

    if large_err_count > 0 and crypten.comm.get().get_rank() == 0:
        indices = large_err_mask.nonzero()
        print(f"\ntext10textbittext:")
        print(f"{'idx':>4} | {'abs_x':>10} | {'t':>10} | {'textdelta':>12} | {'MPC delta':>12} | {'text':>10}")
        print("-" * 75)

        for i in range(min(10, len(indices))):
            row, col = indices[i].tolist()
            print(f"{i+1:>4} | {abs_x[row, col].item():>10.4f} | {t_plain[row, col].item():>10.4f} | "
                  f"{delta_true[row, col].item():>12.6f} | {delta_mpc[row, col].item():>12.6f} | "
                  f"{delta_err[row, col].item():>10.6f}")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
