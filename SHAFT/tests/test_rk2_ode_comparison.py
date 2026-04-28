#!/usr/bin/env python3
"""textcomparisonRK2textODEtextprecisiontextcommunication overhead"""

import torch
import numpy as np

def softmax_true(x):
    """textsoftmax"""
    x_shifted = x - x.max(dim=-1, keepdim=True)[0]
    exp_x = torch.exp(x_shifted)
    return exp_x / exp_x.sum(dim=-1, keepdim=True)

def softmax_ode(x_input, iter_num=16):
    """ODEtext (RK1/Euler)"""
    x_clipped = torch.clamp(x_input, min=-4, max=12)
    dim = -1
    x = x_clipped / iter_num
    g = torch.ones_like(x) / x.shape[dim]

    for _ in range(iter_num):
        inner_prod = (g * x).sum(dim=dim, keepdim=True)
        g = g + (x - inner_prod) * g

    return g

def softmax_rk2(x_input, iter_num=8):
    """RK2text (Heun)"""
    x_clipped = torch.clamp(x_input, min=-4, max=12)
    dim = -1
    x = x_clipped / iter_num
    g = torch.ones_like(x) / x.shape[dim]

    for _ in range(iter_num):
        inner_prod1 = (g * x).sum(dim=dim, keepdim=True)
        k1 = (x - inner_prod1) * g
        g_temp = g + k1
        inner_prod2 = (g_temp * x).sum(dim=dim, keepdim=True)
        k2 = (x - inner_prod2) * g_temp
        g = g + (k1 + k2) * 0.5

    return g

def run_experiment():
    """runtext"""
    torch.manual_seed(42)
    np.random.seed(42)

    # generatetextdistributiontestdata
    num_samples = 1000
    seq_len = 128
    x = torch.rand(num_samples, seq_len) * 16 - 4
    y_true = softmax_true(x)

    # textresult
    results = []

    # testRK2: N=8text16
    print("=" * 80)
    print("text1: RK2text (N=8 text 16)")
    print("=" * 80)
    print(f"{'N':<6} | {'communicationtext':<10} | {'text':<16} | {'text':<16}")
    print("-" * 80)

    for n in range(8, 17):
        y_approx = softmax_rk2(x, iter_num=n)
        errors = torch.abs(y_approx - y_true)
        mean_err = errors.mean().item()
        max_err = errors.max().item()
        rounds = n * 2  # RK2text2textcommunication

        results.append({
            'method': 'RK2',
            'N': n,
            'rounds': rounds,
            'mean_err': mean_err,
            'max_err': max_err
        })
        print(f"{n:<6} | {rounds:<10} | {mean_err:<16.10f} | {max_err:<16.10f}")

    # testODE: N=16text32
    print("\n" + "=" * 80)
    print("text2: ODEtext (N=16 text 32)")
    print("=" * 80)
    print(f"{'N':<6} | {'communicationtext':<10} | {'text':<16} | {'text':<16}")
    print("-" * 80)

    for n in range(16, 33):
        y_approx = softmax_ode(x, iter_num=n)
        errors = torch.abs(y_approx - y_true)
        mean_err = errors.mean().item()
        max_err = errors.max().item()
        rounds = n  # ODEtext1textcommunication

        results.append({
            'method': 'ODE',
            'N': n,
            'rounds': rounds,
            'mean_err': mean_err,
            'max_err': max_err
        })
        print(f"{n:<6} | {rounds:<10} | {mean_err:<16.10f} | {max_err:<16.10f}")

    # textcommunicationtextcomparison
    print("\n" + "=" * 80)
    print("textcomparison (textcommunicationtext)")
    print("=" * 80)
    print(f"{'text':<12} | {'N':<4} | {'communicationtext':<8} | {'text':<16} | {'text':<16}")
    print("-" * 80)

    results_sorted = sorted(results, key=lambda x: (x['rounds'], x['method']))
    for r in results_sorted:
        print(f"{r['method']:<12} | {r['N']:<4} | {r['rounds']:<8} | {r['mean_err']:<16.10f} | {r['max_err']:<16.10f}")

    # textcommunicationtextcomparison
    print("\n" + "=" * 80)
    print("textcommunicationtextcomparison (RK2 vs ODE)")
    print("=" * 80)
    print(f"{'communicationtext':<8} | {'RK2(N)':<8} | {'ODE(N)':<8} | {'RK2text':<14} | {'ODEtext':<14} | {'RK2/ODE':<10}")
    print("-" * 80)

    # textcommunicationtextconfiguration
    rk2_results = {r['rounds']: r for r in results if r['method'] == 'RK2'}
    ode_results = {r['rounds']: r for r in results if r['method'] == 'ODE'}

    common_rounds = sorted(set(rk2_results.keys()) & set(ode_results.keys()))
    for rounds in common_rounds:
        rk2 = rk2_results[rounds]
        ode = ode_results[rounds]
        ratio = rk2['mean_err'] / ode['mean_err']
        print(f"{rounds:<8} | {rk2['N']:<8} | {ode['N']:<8} | {rk2['mean_err']:<14.8f} | {ode['mean_err']:<14.8f} | {ratio:<10.4f}")

    # textconfiguration
    print("\n" + "=" * 80)
    print("textconfigurationanalysis")
    print("=" * 80)

    # textconfiguration
    ode_16 = next(r for r in results if r['method'] == 'ODE' and r['N'] == 16)
    baseline_mean = ode_16['mean_err']
    baseline_max = ode_16['max_err']

    print(f"\ntext: ODE(N=16), communication={ode_16['rounds']}text, text={baseline_mean:.8f}, text={baseline_max:.8f}")
    print("\ntextconfigurationtext:")
    print(f"{'text':<12} | {'N':<4} | {'communicationtext':<8} | {'communicationtext':<10} | {'text':<12} | {'text':<12} | {'text':<6}")
    print("-" * 90)

    for r in results_sorted:
        rounds_change = r['rounds'] - 16
        mean_ratio = r['mean_err'] / baseline_mean
        max_ratio = r['max_err'] / baseline_max

        # text
        recommend = ""
        if r['rounds'] == 16 and mean_ratio < 0.6:
            recommend = "★★★"  # textcommunication,precisiontext
        elif r['rounds'] < 16 and mean_ratio < 1.5 and max_ratio < 1.0:
            recommend = "★★"   # communicationtext,precisiontext
        elif r['rounds'] <= 20 and mean_ratio < 0.3:
            recommend = "★"    # communicationtext,precisiontext

        change_str = f"+{rounds_change}" if rounds_change > 0 else str(rounds_change)
        print(f"{r['method']:<12} | {r['N']:<4} | {r['rounds']:<8} | {change_str:<10} | {mean_ratio:<12.4f} | {max_ratio:<12.4f} | {recommend:<6}")

if __name__ == "__main__":
    run_experiment()
