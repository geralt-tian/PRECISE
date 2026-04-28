#!/usr/bin/env python3
"""analysisdeltatext"""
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
        print("Delta textanalysis")
        print("=" * 70)

    # testtextdeltatext
    # text:text abs_x ≈ X.yyy text t ≈ (X+2).yyy text,delta ≈ -2.0 text

    # testtextdeltatext
    test_cases = []
    for target_delta in [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4]:
        # createabs_xtextttextdelta = target_delta
        abs_x = 2.5  # textabs_x
        t = abs_x - target_delta  # text abs_x - t = target_delta

        if 0 <= t < 8:  # ttext
            test_cases.append((abs_x, t, target_delta))

    if crypten.comm.get().get_rank() == 0:
        print(f"\ntesttextdeltatext:")
        print(f"{'target_delta':>12} | {'abs_x':>8} | {'t':>8} | {'MPC delta':>12} | {'text':>10}")
        print("-" * 60)

    for abs_x, t, target_delta in test_cases:
        abs_x_t = torch.tensor([abs_x])
        t_t = torch.tensor([t])

        # MPCcompute
        abs_x_enc = crypten.cryptensor(abs_x_t)
        t_enc = crypten.cryptensor(t_t)

        delta_enc = abs_x_enc - t_enc
        delta_mpc = delta_enc.get_plain_text()[0].item()

        err = delta_mpc - target_delta

        if crypten.comm.get().get_rank() == 0:
            flag = " *** text!" if abs(err) > 0.1 else ""
            print(f"{target_delta:>12} | {abs_x:>8.4f} | {t:>8.4f} | {delta_mpc:>12.6f} | {err:>10.6f}{flag}")

    # testtextdeltatext
    if crypten.comm.get().get_rank() == 0:
        print(f"\ntesttextdeltatext:")
        print(f"{'target_delta':>14} | {'MPC delta':>12} | {'text':>10}")
        print("-" * 45)

    test_deltas = [-2.001, -2.0001, -2.00001, -2.0, -1.99999, -1.9999, -1.999, -1.99, -1.9]

    for target_delta in test_deltas:
        abs_x = 2.5
        t = abs_x - target_delta

        if 0 <= t < 8:
            abs_x_t = torch.tensor([abs_x])
            t_t = torch.tensor([t])

            abs_x_enc = crypten.cryptensor(abs_x_t)
            t_enc = crypten.cryptensor(t_t)

            delta_enc = abs_x_enc - t_enc
            delta_mpc = delta_enc.get_plain_text()[0].item()

            err = delta_mpc - target_delta

            if crypten.comm.get().get_rank() == 0:
                flag = " *** text!" if abs(err) > 0.1 else ""
                print(f"{target_delta:>14.6f} | {delta_mpc:>12.6f} | {err:>10.6f}{flag}")

    # textprecisiontext
    if crypten.comm.get().get_rank() == 0:
        print(f"\n" + "=" * 70)
        print("textprecisiontext")
        print("=" * 70)
        print(f"textprecisionbittext: {cfg.encoder.precision_bits}")

        # text2.0text
        val = 2.0
        precision = cfg.encoder.precision_bits
        scale = 2 ** precision

        fixed_point = int(val * scale)
        reconstructed = fixed_point / scale

        print(f"\ntext {val}:")
        print(f"  text: {fixed_point}")
        print(f"  text: {reconstructed}")
        print(f"  text: {val - reconstructed}")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
