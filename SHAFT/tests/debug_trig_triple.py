#!/usr/bin/env python3
"""texttrigonometric tripletext"""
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

    # parameterstext
    period = 8
    terms = 8
    beta_sin = torch.tensor([-0.0818, -0.0809, -0.0424, -0.0176, -0.0079, -0.0043, -0.0026, -0.0017])

    # testtext
    test_x = torch.tensor([-0.5])

    if crypten.comm.get().get_rank() == 0:
        print("=" * 70)
        print("Trigonometric Triple text")
        print("=" * 70)
        print(f"testtext: x = {test_x[0].item():.4f}")
        print(f"period = {period}, terms = {terms}")

    # textx
    x_enc = crypten.cryptensor(test_x)
    abs_x_enc = 2 * x_enc.relu() - x_enc  # |x|

    # texttrigonometric triple
    provider = crypten.mpc.get_default_provider()
    k = [i * 2 * math.pi / period for i in range(1, terms + 1)]

    # textruntextrandomtexteffect
    for run in range(5):
        t, u, v = provider.generate_trig_triple(abs_x_enc.size(), period, terms, device=abs_x_enc.device)

        # textplaintexttextanalysis
        t_plain = t.get_plain_text()[0].item()
        u_plain = u.get_plain_text()[:, 0].tolist()  # sin(kt)
        v_plain = v.get_plain_text()[:, 0].tolist()  # cos(kt)

        # computedelta = abs_x - t
        delta = abs_x_enc - t
        delta_plain = delta.get_plain_text()[0].item()

        # computesin(k*delta), cos(k*delta)
        delta_k = torch.tensor([ki * delta_plain for ki in k])
        p = torch.sin(delta_k).tolist()  # sin(k*delta)
        q = torch.cos(delta_k).tolist()  # cos(k*delta)

        # computesin(kx) = cos(kt)*sin(k(x-t)) + sin(kt)*cos(k(x-t))
        # text sin(kx) = v*p + u*q
        abs_x_val = abs(test_x[0].item())

        if crypten.comm.get().get_rank() == 0:
            print(f"\nrun {run+1}:")
            print(f"  t = {t_plain:.6f}")
            print(f"  delta = abs_x - t = {abs_x_val:.4f} - {t_plain:.6f} = {delta_plain:.6f}")

            print(f"\n  {'k':>2} | {'sin(kt)':>10} | {'cos(kt)':>10} | {'sin(k*delta)':>12} | {'cos(k*delta)':>12} | {'v*p+u*q':>10} | {'textsin(kx)':>12} | text")
            print("  " + "-" * 100)

            total_result = 0.0
            total_true = 0.0
            for i in range(terms):
                ki = k[i]
                sin_kt = u_plain[i]
                cos_kt = v_plain[i]
                sin_delta = p[i]
                cos_delta = q[i]

                # MPCtext: sin(kx) = cos(kt)*sin(k*delta) + sin(kt)*cos(k*delta)
                result_sin_kx = cos_kt * sin_delta + sin_kt * cos_delta
                true_sin_kx = math.sin(ki * abs_x_val)

                err = result_sin_kx - true_sin_kx

                contribution = beta_sin[i].item() * result_sin_kx
                true_contribution = beta_sin[i].item() * true_sin_kx

                total_result += contribution
                total_true += true_contribution

                print(f"  {i+1:>2} | {sin_kt:>10.6f} | {cos_kt:>10.6f} | {sin_delta:>12.6f} | {cos_delta:>12.6f} | {result_sin_kx:>10.6f} | {true_sin_kx:>12.6f} | {err:>10.6f}")

            print(f"\n  text: MPC={total_result:.6f}, text={total_true:.6f}, text={total_result-total_true:.6f}")

            # textprecisiontext
            print(f"\n  textprecisiontext:")
            for i in range(terms):
                ki = k[i]
                kt = ki * t_plain
                sin_kt_true = math.sin(kt)
                cos_kt_true = math.cos(kt)
                sin_kt_mpc = u_plain[i]
                cos_kt_mpc = v_plain[i]

                sin_err = sin_kt_mpc - sin_kt_true
                cos_err = cos_kt_mpc - cos_kt_true

                if abs(sin_err) > 0.001 or abs(cos_err) > 0.001:
                    print(f"    k={i+1}: kt={kt:.4f}, sintext={sin_err:.6f}, costext={cos_err:.6f} *** text!")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
