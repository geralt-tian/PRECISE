#!/usr/bin/env python3
"""textbittext:textMPCtextdecode"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import crypten
from crypten.encoder import FixedPointEncoder
from multiprocess_launcher import MultiProcessLauncher

def main():
    crypten.init()

    encoder = FixedPointEncoder()
    scale = encoder._scale

    # text
    a_val, b_val = 2.5, 4.499985
    expected_delta = a_val - b_val  # -1.999985

    if crypten.comm.get().get_rank() == 0:
        print("=" * 70)
        print("textbittext")
        print("=" * 70)
        print(f"a = {a_val}, b = {b_val}")
        print(f"text delta = {expected_delta}")
        print(f"scale = {scale}")

    # text1:textcorrect
    a_encoded = encoder.encode(torch.tensor([a_val]))[0].item()
    b_encoded = encoder.encode(torch.tensor([b_val]))[0].item()
    delta_encoded_expected = a_encoded - b_encoded

    if crypten.comm.get().get_rank() == 0:
        print(f"\n[textstage]")
        print(f"  a text: {a_val} × {scale} = {a_val * scale} → {a_encoded}")
        print(f"  b text: {b_val} × {scale} = {b_val * scale} → {b_encoded}")
        print(f"  text delta text: {a_encoded} - {b_encoded} = {delta_encoded_expected}")

    # text2:MPCcompute
    a_enc = crypten.cryptensor(torch.tensor([a_val]))
    b_enc = crypten.cryptensor(torch.tensor([b_val]))
    delta_enc = a_enc - b_enc

    # text3:reveal(textdecode)- text
    delta_revealed = delta_enc.reveal()[0].item()

    if crypten.comm.get().get_rank() == 0:
        print(f"\n[MPCtext + Revealstage]")
        print(f"  revealtext: {delta_revealed}")
        print(f"  text: {delta_revealed - delta_encoded_expected}")
        print(f"  text: {(delta_revealed - delta_encoded_expected) / scale}")

    # text4:decode
    delta_decoded = encoder.decode(torch.tensor([delta_revealed], dtype=torch.long))[0].item()

    if crypten.comm.get().get_rank() == 0:
        print(f"\n[Decodestage]")
        print(f"  inputtext: {delta_revealed}")
        print(f"  decodeoutput: {delta_decoded}")
        print(f"  textoutput (text): {delta_revealed / scale}")
        print(f"  decodetext: {delta_decoded - delta_revealed / scale}")

    # text5:comparisonget_plain_text
    delta_plain = delta_enc.get_plain_text()[0].item()

    if crypten.comm.get().get_rank() == 0:
        print(f"\n[textresult]")
        print(f"  get_plain_text(): {delta_plain}")
        print(f"  text: {expected_delta}")
        print(f"  text: {delta_plain - expected_delta}")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
