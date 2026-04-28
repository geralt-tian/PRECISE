#!/usr/bin/env python3
"""textFouriertextbittext"""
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
    beta_sin = torch.tensor([-0.0818, -0.0809, -0.0424, -0.0176, -0.0079, -0.0043, -0.0026, -0.0017])

    if crypten.comm.get().get_rank() == 0:
        print("=" * 70)
        print("Fourier textanalysis")
        print("=" * 70)

    # testtext
    abs_x_val = 0.5
    t_val = 2.499985  # text delta ≈ -1.999985 (text)

    abs_x = torch.tensor([abs_x_val])
    t = torch.tensor([t_val])

    # textcompute
    delta_true = abs_x_val - t_val
    k = [i * 2 * math.pi / period for i in range(1, terms + 1)]

    if crypten.comm.get().get_rank() == 0:
        print(f"\ninput: abs_x={abs_x_val}, t={t_val}")
        print(f"text delta = {delta_true:.10f}")

    # MPCcompute
    abs_x_enc = crypten.cryptensor(abs_x)
    t_enc = crypten.cryptensor(t)

    delta_enc = abs_x_enc - t_enc
    delta_mpc = delta_enc.get_plain_text()[0].item()

    if crypten.comm.get().get_rank() == 0:
        print(f"MPC delta = {delta_mpc:.10f}")
        print(f"delta text = {delta_mpc - delta_true:.10f}")

        # analysistextcomputetext
        print(f"\n" + "=" * 70)
        print("textanalysis (k*delta texteffect)")
        print("=" * 70)

        print(f"\n{'k':>2} | {'k*delta_true':>15} | {'k*delta_mpc':>15} | {'k*deltatext':>15} | {'sintext':>12}")
        print("-" * 75)

        for i, ki in enumerate(k):
            kd_true = ki * delta_true
            kd_mpc = ki * delta_mpc

            sin_true = math.sin(kd_true)
            sin_mpc = math.sin(kd_mpc)

            sin_err = sin_mpc - sin_true

            print(f"{i+1:>2} | {kd_true:>15.6f} | {kd_mpc:>15.6f} | {kd_mpc - kd_true:>15.6f} | {sin_err:>12.6f}")

    # analysistextFouriertext
    if crypten.comm.get().get_rank() == 0:
        print(f"\n" + "=" * 70)
        print("Fourier textanalysis")
        print("=" * 70)

        fs_true = 0.0
        fs_with_delta_err = 0.0  # texterrortextdeltacompute

        for i, ki in enumerate(k):
            sin_true = math.sin(ki * abs_x_val)
            sin_with_err = math.sin(ki * delta_mpc)  # texterrortextdelta

            # text:text,sin(k*abs_x) textpassedtextcomputetext
            # sin(k*abs_x) = sin(k*delta)*cos(k*t) + cos(k*delta)*sin(k*t)

            cos_kt = math.cos(ki * t_val)
            sin_kt = math.sin(ki * t_val)
            sin_kd_true = math.sin(ki * delta_true)
            cos_kd_true = math.cos(ki * delta_true)
            sin_kd_mpc = math.sin(ki * delta_mpc)
            cos_kd_mpc = math.cos(ki * delta_mpc)

            # textcorrecttextdelta
            sin_kx_via_true = sin_kd_true * cos_kt + cos_kd_true * sin_kt
            # texterrortextdelta
            sin_kx_via_mpc = sin_kd_mpc * cos_kt + cos_kd_mpc * sin_kt

            contrib_true = beta_sin[i].item() * sin_true
            contrib_mpc = beta_sin[i].item() * sin_kx_via_mpc

            fs_true += contrib_true
            fs_with_delta_err += contrib_mpc

        print(f"\ntext Fourier(abs_x={abs_x_val}) = {fs_true:.6f}")
        print(f"texterrordeltatext Fourier = {fs_with_delta_err:.6f}")
        print(f"text = {fs_with_delta_err - fs_true:.6f}")

        # textGELU,textresulttext relu_x + do_fs * fourier_series(abs_x)
        relu_x = max(-abs_x_val, 0)  # textx
        x_val = -abs_x_val  # textx

        gelu_true_approx = relu_x + fs_true
        gelu_with_err = relu_x + fs_with_delta_err

        true_gelu = torch.nn.functional.gelu(torch.tensor([x_val]), approximate='none')[0].item()

        print(f"\nGELU({x_val}):")
        print(f"  textGELU = {true_gelu:.6f}")
        print(f"  correctFouriertext = {gelu_true_approx:.6f}")
        print(f"  texterrordelta = {gelu_with_err:.6f}")
        print(f"  text = {gelu_with_err - true_gelu:.6f}")

    # textanalysis:deltatext1.0texteffect
    if crypten.comm.get().get_rank() == 0:
        print(f"\n" + "=" * 70)
        print("textanalysis:deltatext=1.0 texteffect")
        print("=" * 70)

        delta_correct = -2.0
        delta_wrong = -3.0  # text-1.0

        for i, ki in enumerate(k):
            sin_correct = math.sin(ki * delta_correct)
            sin_wrong = math.sin(ki * delta_wrong)
            sin_diff = sin_wrong - sin_correct

            print(f"k={i+1}: sin({ki:.4f}*{delta_correct}) = {sin_correct:>8.4f}, "
                  f"sin({ki:.4f}*{delta_wrong}) = {sin_wrong:>8.4f}, "
                  f"text = {sin_diff:>8.4f}")

        # textk=4text,k*2π/8 = π,text sin(k*delta) text2
        print(f"\ntext:")
        print(f"  k=4text,k*2π/8 = π")
        print(f"  sin(π*(-2)) = sin(-2π) = 0")
        print(f"  sin(π*(-3)) = sin(-3π) = 0")
        print(f"  textdeltatext,textsintext!")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
