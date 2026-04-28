#!/usr/bin/env python3
"""textFouriertext - texttrigonometric triple"""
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

    cfg.functions.gelu_method = "fourier"
    cfg.functions.gelu_fs_terms = 8
    cfg.functions.gelu_fs_period = 8

    # textrandomtext
    torch.manual_seed(42)
    x_large = torch.rand(10000, 768) * 10 - 5  # [-5, 5]

    # textbittext
    problem_x = x_large[3082, 617]

    if crypten.comm.get().get_rank() == 0:
        print(f"textbittext x = {problem_x.item():.6f}")
        print(f"textGELU({problem_x.item():.4f}) = {torch.nn.functional.gelu(problem_x.unsqueeze(0), approximate='none')[0].item():.6f}")

    # createtexttesttext
    test_x = problem_x.unsqueeze(0)

    # 2PCcompute - textruntextrandomtexteffect
    results = []
    for i in range(10):
        x_enc = crypten.cryptensor(test_x)
        y_enc = x_enc.gelu(approximate="none")
        y_result = y_enc.get_plain_text()[0].item()
        results.append(y_result)

    if crypten.comm.get().get_rank() == 0:
        print(f"\n10textrunresult:")
        true_val = torch.nn.functional.gelu(test_x, approximate='none')[0].item()
        for i, r in enumerate(results):
            err = r - true_val
            sign_flip = "text!" if (r > 0 and true_val < 0) or (r < 0 and true_val > 0) else ""
            print(f"  run{i+1}: result={r:>10.6f}, error={err:>10.6f} {sign_flip}")

    # textinputtexteffectresult
    if crypten.comm.get().get_rank() == 0:
        print(f"\ntextbatch sizetexteffect:")

    for batch_size in [1, 10, 100, 1000, 10000]:
        # createincludestext
        test_batch = torch.full((batch_size,), problem_x.item())
        x_enc = crypten.cryptensor(test_batch)
        y_enc = x_enc.gelu(approximate="none")
        y_result = y_enc.get_plain_text()

        if crypten.comm.get().get_rank() == 0:
            true_val = torch.nn.functional.gelu(test_batch, approximate='none')[0].item()
            result_val = y_result[0].item()
            err = result_val - true_val
            sign_flip = "text!" if (result_val > 0 and true_val < 0) or (result_val < 0 and true_val > 0) else ""
            print(f"  batch_size={batch_size:>5}: result={result_val:>10.6f}, error={err:>10.6f} {sign_flip}")

    # textruntexttest
    if crypten.comm.get().get_rank() == 0:
        print(f"\ntexttest:")

    x_enc = crypten.cryptensor(x_large)
    y_enc = x_enc.gelu(approximate="none")
    y_result = y_enc.get_plain_text()
    y_true = torch.nn.functional.gelu(x_large, approximate='none')

    if crypten.comm.get().get_rank() == 0:
        # textbittext
        result_val = y_result[3082, 617].item()
        true_val = y_true[3082, 617].item()
        err = result_val - true_val
        sign_flip = "text!" if (result_val > 0 and true_val < 0) or (result_val < 0 and true_val > 0) else ""
        print(f"  bittext[3082,617]: x={x_large[3082,617].item():.6f}, true={true_val:.6f}, result={result_val:.6f}, error={err:.6f} {sign_flip}")

        # textbittext
        sign_flips = ((y_result > 0) & (y_true < 0)) | ((y_result < 0) & (y_true > 0))
        flip_count = sign_flips.sum().item()
        print(f"\n  text: {flip_count} / {x_large.numel()} ({flip_count/x_large.numel()*100:.4f}%)")

        # analysistextxtextdistribution
        if flip_count > 0:
            flip_x = x_large[sign_flips]
            print(f"  textxtext: [{flip_x.min().item():.4f}, {flip_x.max().item():.4f}]")
            print(f"  textxmean: {flip_x.mean().item():.4f}")
            print(f"  text|x|mean: {flip_x.abs().mean().item():.4f}")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
