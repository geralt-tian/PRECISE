#!/usr/bin/env python3
"""text"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import crypten
from crypten.config import cfg
from crypten.encoder import FixedPointEncoder
from multiprocess_launcher import MultiProcessLauncher

def main():
    crypten.init()

    encoder = FixedPointEncoder()
    scale = encoder._scale

    if crypten.comm.get().get_rank() == 0:
        print("=" * 70)
        print("text")
        print("=" * 70)
        print(f"precisionbittext: {cfg.encoder.precision_bits}")
        print(f"text: {scale}")

        # testtext
        print(f"\ntesttext:")
        print(f"{'text':>16} | {'x*scale':>20} | {'text(long)':>15} | {'text':>16} | {'text':>12}")
        print("-" * 90)

        test_vals = [
            2.0,
            1.999990,
            1.999985,  # 1.999985 * 65536 = 131071.02 → 131071
            1.999970,  # 1.999970 * 65536 = 131070.04 → 131070
            2.000015,  # 2.000015 * 65536 = 131072.98 → 131072
            2.000030,
            4.499990,
            4.5,
            4.500010,
        ]

        for val in test_vals:
            scaled = val * scale
            encoded = encoder.encode(torch.tensor([val]))[0].item()
            decoded = encoded / scale
            err = decoded - val
            print(f"{val:>16.6f} | {scaled:>20.2f} | {encoded:>15d} | {decoded:>16.6f} | {err:>12.6f}")

    # testMPCtext
    if crypten.comm.get().get_rank() == 0:
        print(f"\n" + "=" * 70)
        print("MPCtexttest")
        print("=" * 70)

    # text:abs_x = 2.5, t = 4.499990 → deltatext -1.999990
    test_cases = [
        (2.5, 4.499990),
        (2.5, 4.5),
        (2.5, 4.500010),
        (2.5, 4.499970),  # delta ≈ -1.999970
        (2.5, 4.499985),  # delta ≈ -1.999985
        (0.5, 2.499985),  # delta ≈ -1.999985
        (1.0, 2.999985),  # delta ≈ -1.999985
    ]

    for abs_x_val, t_val in test_cases:
        expected_delta = abs_x_val - t_val

        # testtext(textTFPtextrandomtext)
        abs_x_t = torch.tensor([abs_x_val])
        t_t = torch.tensor([t_val])

        # texttest
        abs_x_encoded = encoder.encode(abs_x_t)[0].item()
        t_encoded = encoder.encode(t_t)[0].item()
        delta_encoded_direct = abs_x_encoded - t_encoded
        delta_decoded_direct = delta_encoded_direct / scale

        # MPCtest
        abs_x_enc = crypten.cryptensor(abs_x_t)
        t_enc = crypten.cryptensor(t_t)
        delta_enc = abs_x_enc - t_enc
        delta_mpc = delta_enc.get_plain_text()[0].item()

        direct_err = delta_decoded_direct - expected_delta
        mpc_err = delta_mpc - expected_delta

        if crypten.comm.get().get_rank() == 0:
            flag = " *** text!" if abs(mpc_err) > 0.1 else ""
            print(f"\nabs_x={abs_x_val:.6f}, t={t_val:.6f}")
            print(f"  textdelta = {expected_delta:.6f}")
            print(f"  text: {delta_decoded_direct:.6f} (err={direct_err:.6f})")
            print(f"  MPCcompute:  {delta_mpc:.6f} (err={mpc_err:.6f}){flag}")

    # textTFPgeneratetextttext
    if crypten.comm.get().get_rank() == 0:
        print(f"\n" + "=" * 70)
        print("TFP Providergeneratettextprecision")
        print("=" * 70)

    period = 8
    terms = 8
    provider = crypten.mpc.get_default_provider()

    torch.manual_seed(42)
    t, u, v = provider.generate_trig_triple((1000,), period, terms)
    t_plain = t.get_plain_text()

    if crypten.comm.get().get_rank() == 0:
        # textttext
        t_frac = t_plain - t_plain.floor()  # text
        near_boundary = (t_frac < 0.00002) | (t_frac > 0.99998)
        near_count = near_boundary.sum().item()

        print(f"1000textttext: {near_count}")
        print(f"ttext: [{t_plain.min().item():.6f}, {t_plain.max().item():.6f}]")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
