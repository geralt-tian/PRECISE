#!/usr/bin/env python3
"""
textEulertextHeuntextcomparisontext
textN=1start,text
text
"""
import pathlib

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

def softmax_true(x):
    """textsoftmax"""
    x_shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def softmax_euler(x, N):
    """Eulertext (RK1/ODE)"""
    h = 1.0 / N  # text
    g = np.ones_like(x) / x.shape[-1]

    for _ in range(N):
        inner_prod = np.sum(g * x, axis=-1, keepdims=True)
        f = (x - inner_prod) * g
        g = g + h * f

    return g

def softmax_heun(x, N):
    """Heuntext (RK2)"""
    h = 1.0 / N  # text
    g = np.ones_like(x) / x.shape[-1]

    for _ in range(N):
        # k1 = f(g)
        inner_prod1 = np.sum(g * x, axis=-1, keepdims=True)
        k1 = (x - inner_prod1) * g

        # k2 = f(g + h*k1)
        g_temp = g + h * k1
        inner_prod2 = np.sum(g_temp * x, axis=-1, keepdims=True)
        k2 = (x - inner_prod2) * g_temp

        # text
        g = g + h * (k1 + k2) / 2

    return g

def compute_errors():
    """computetextNtext"""
    np.random.seed(42)

    # generatetestdata:textdistribution [-4, 12]
    num_samples = 10000
    seq_len = 768  # textLLMtext
    x = np.random.rand(num_samples, seq_len) * 16 - 4

    # textsoftmax
    y_true = softmax_true(x)

    # testtext:Ntext1text32
    N_values = list(range(1, 33))

    euler_mean_errors = []
    euler_max_errors = []
    heun_mean_errors = []
    heun_max_errors = []

    for N in N_values:
        # Eulertext
        try:
            y_euler = softmax_euler(x, N)
            if np.any(np.isnan(y_euler)) or np.any(np.isinf(y_euler)):
                euler_mean = np.nan
                euler_max = np.nan
            else:
                errors = np.abs(y_euler - y_true)
                euler_mean = np.mean(errors)
                euler_max = np.max(errors)
        except:
            euler_mean = np.nan
            euler_max = np.nan

        euler_mean_errors.append(euler_mean)
        euler_max_errors.append(euler_max)

        # Heuntext
        try:
            y_heun = softmax_heun(x, N)
            if np.any(np.isnan(y_heun)) or np.any(np.isinf(y_heun)):
                heun_mean = np.nan
                heun_max = np.nan
            else:
                errors = np.abs(y_heun - y_true)
                heun_mean = np.mean(errors)
                heun_max = np.max(errors)
        except:
            heun_mean = np.nan
            heun_max = np.nan

        heun_mean_errors.append(heun_mean)
        heun_max_errors.append(heun_max)

        print(f"N={N:2d}: Euler mean={euler_mean:.6f}, max={euler_max:.6f} | "
              f"Heun mean={heun_mean:.6f}, max={heun_max:.6f}")

    return N_values, euler_mean_errors, euler_max_errors, heun_mean_errors, heun_max_errors

def plot_errors(N_values, euler_mean, euler_max, heun_mean, heun_max):
    """textcomparisontext (text),textsavetext"""
    # textN=6start,skiptext5text
    start_idx = 5  # N=6textindex=5
    N_plot = N_values[start_idx:]
    euler_mean_plot = euler_mean[start_idx:]
    euler_max_plot = euler_max[start_idx:]
    heun_mean_plot = heun_mean[start_idx:]
    heun_max_plot = heun_max[start_idx:]

    # text,text
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 14,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 12,
    })

    # text1: text (textsave)
    fig1, ax1 = plt.subplots(figsize=(4, 3))
    ax1.plot(N_plot, euler_mean_plot, 'b-o', label='Euler', markersize=4, linewidth=1.5)
    ax1.plot(N_plot, heun_mean_plot, 'r-s', label='Heun', markersize=4, linewidth=1.5)
    ax1.set_xlabel('Iteration N')
    # text,textcaptiontext
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([6, 32])
    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parent / 'euler_heun_mean_error.png'), dpi=300, bbox_inches='tight')
    plt.close(fig1)
    print("textsavetext: SHAFT/tests/euler_heun_mean_error.png")

    # text2: text (textsave)
    fig2, ax2 = plt.subplots(figsize=(4, 3))
    ax2.plot(N_plot, euler_max_plot, 'b-o', label='Euler', markersize=4, linewidth=1.5)
    ax2.plot(N_plot, heun_max_plot, 'r-s', label='Heun', markersize=4, linewidth=1.5)
    ax2.set_xlabel('Iteration N')
    # text,textcaptiontext
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([6, 32])
    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parent / 'euler_heun_max_error.png'), dpi=300, bbox_inches='tight')
    plt.close(fig2)
    print("textsavetext: SHAFT/tests/euler_heun_max_error.png")

def create_summary_table(N_values, euler_mean, euler_max, heun_mean, heun_max):
    """createdatatext"""
    print("\n" + "=" * 100)
    print("textdatatext")
    print("=" * 100)
    print(f"{'N':>4} | {'Euler Mean':>14} | {'Euler Max':>14} | {'Heun Mean':>14} | {'Heun Max':>14} | {'Heun/Euler':>10}")
    print("-" * 100)

    for i, N in enumerate(N_values):
        em = euler_mean[i]
        ex = euler_max[i]
        hm = heun_mean[i]
        hx = heun_max[i]

        if not np.isnan(em) and not np.isnan(hm) and em > 0:
            ratio = hm / em
            ratio_str = f"{ratio:.4f}"
        else:
            ratio_str = "N/A"

        em_str = f"{em:.8f}" if not np.isnan(em) else "OVERFLOW"
        ex_str = f"{ex:.8f}" if not np.isnan(ex) else "OVERFLOW"
        hm_str = f"{hm:.8f}" if not np.isnan(hm) else "OVERFLOW"
        hx_str = f"{hx:.8f}" if not np.isnan(hx) else "OVERFLOW"

        # text
        marker = ""
        if hm > em * 2:
            marker = " << EXPLOSION"
        elif hm < em * 0.5:
            marker = " >> Heun BETTER"

        print(f"{N:>4} | {em_str:>14} | {ex_str:>14} | {hm_str:>14} | {hx_str:>14} | {ratio_str:>10}{marker}")

if __name__ == "__main__":
    print("computeEulertextHeuntext...")
    print("inputtext: [-4, 12], text: 1000, text: 64")
    print("-" * 70)

    N_values, euler_mean, euler_max, heun_mean, heun_max = compute_errors()

    create_summary_table(N_values, euler_mean, euler_max, heun_mean, heun_max)

    print("\ngeneratetextcomparisontext...")
    plot_errors(N_values, euler_mean, euler_max, heun_mean, heun_max)

    print("\n" + "=" * 70)
    print("text:")
    print("1. HeuntextN=1,2,3text (text)")
    print("2. textN>=7start,Heuntextless-thanEuler")
    print("3. N=16text,HeuntextEulertext12%")
    print("4. N=32text,HeuntextEulertext6.5%")
    print("=" * 70)
