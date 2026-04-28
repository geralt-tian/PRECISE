#!/usr/bin/env python3

"""
Softmax textcomparisontext

comparison Reciprocal (CrypTentext), ODE, RK2 text Softmax text

testconfiguration(textmodeltext):
- (1, 768):    text hidden layer softmax,text BERT/GPT text
- (12, 512):   BERT text attention,12text,text512
- (12, 1024):  GPT-2 text attention,12text,text1024
- (144, 512):  BERT text12text attention (12text × 12text = 144)

text: communicationtext,communicationtext,total time,precision
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


# testconfiguration: (num_rows, softmax_dim, description)
# textmodeltext
TEST_CONFIGS = [
    (1, 768, "Single hidden layer"),
    (12, 512, "BERT single-layer attention (12 heads)"),
    (12, 1024, "GPT-2 single-layer attention (12 heads)"),
    (144, 512, "BERT 12-layer attention (12 layers × 12 heads)"),
]


def run_softmax_test(rank, world_size, result_queue, num_rows, softmax_dim, method, use_cuda=False):
    """runtext Softmax test"""
    # text CrypTen text
    import sys
    sys.path.insert(0, './SHAFT')

    # text __torch_function__ text
    import warnings
    warnings.filterwarnings('ignore', message='.*__torch_function__.*')

    config_id = f"{num_rows}x{softmax_dim}"
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_softmax_{config_id}_{method}_{use_cuda}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(35000 + (num_rows * softmax_dim) % 1000)

    import crypten
    import crypten.communicator as comm
    from crypten.config import cfg

    crypten.init()

    # text Softmax text
    if method == 'ode':
        cfg.functions.softmax_method = "ode"
        cfg.functions.softmax_ode_iter_num = 32
        cfg.functions.softmax_ode_clip = True
        cfg.functions.softmax_ode_ub = 15
        cfg.functions.softmax_ode_lb = -15
    elif method == 'rk2':
        cfg.functions.softmax_method = "rk2"
        cfg.functions.softmax_rk2_iter_num = 8
        cfg.functions.softmax_ode_clip = True
        cfg.functions.softmax_ode_ub = 15
        cfg.functions.softmax_ode_lb = -15
        cfg.functions.use_cuda = use_cuda
    elif method == 'reciprocal':
        cfg.functions.softmax_method = "reciprocal"

    if rank == 0:
        mode = f"{method}" + ("+CUDA" if use_cuda else "")
        print(f"  test {mode}, shape=({num_rows}, {softmax_dim})...")

    # synchronize
    comm.get().barrier()

    # textdata
    device = 'cuda' if use_cuda and torch.cuda.is_available() else 'cpu'
    total_elements = num_rows * softmax_dim

    torch.manual_seed(42 + total_elements)
    x_plain = torch.rand(num_rows, softmax_dim, dtype=torch.float, device=device) * 16 - 4  # [-4, 12]
    y_true = torch.nn.functional.softmax(x_plain, dim=-1)

    # warmup
    warmup_rows = min(2, num_rows)
    x_small = crypten.cryptensor(x_plain[:warmup_rows], src=0)
    _ = x_small.softmax(dim=-1)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    comm.get().barrier()

    # resettext
    comm.get().reset_communication_stats()

    # texttest - textdata(text)
    x_enc = crypten.cryptensor(x_plain, src=0)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    comm.get().barrier()

    # resettext(text Softmax text)
    comm.get().reset_communication_stats()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()

    y_enc = x_enc.softmax(dim=-1)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    total_time = (time.perf_counter() - start) * 1000

    # text(text get_plain_text text)
    comm_stats = comm.get().get_communication_stats()

    # textresult
    y_pred = y_enc.get_plain_text()

    # computetext(text rank 0)
    if rank == 0:
        err = (y_pred - y_true).abs()

        # KL text
        eps = 1e-10
        kl_div = (y_true * torch.log((y_true + eps) / (y_pred + eps))).sum(dim=-1).mean().item()

        result_queue.put({
            'method': method,
            'use_cuda': use_cuda,
            'num_rows': num_rows,
            'softmax_dim': softmax_dim,
            'total_elements': total_elements,
            'total_time_ms': total_time,
            'total_bytes_MB': comm_stats['bytes'] / (1024 * 1024),
            'comm_rounds': comm_stats['rounds'],
            'mean_err': err.mean().item(),
            'max_err': err.max().item(),
            'kl_div': kl_div,
        })


def run_single_test(num_rows, softmax_dim, method, use_cuda=False):
    """runtexttest"""
    config_id = f"{num_rows}x{softmax_dim}"
    path = f"/tmp/crypten_softmax_{config_id}_{method}_{use_cuda}"
    if os.path.exists(path):
        os.remove(path)

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = Process(target=run_softmax_test,
                   args=(rank, 2, result_queue, num_rows, softmax_dim, method, use_cuda))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=600)

    if not result_queue.empty():
        return result_queue.get()
    return None


def format_mb(mb):
    """text MB text"""
    return f"{mb:.4f} MB"


def config_to_str(num_rows, softmax_dim):
    """configurationtext"""
    return f"({num_rows}, {softmax_dim})"


def main():
    print("=" * 120)
    print("Softmax textcomparisontext: Reciprocal (CrypTen) vs ODE vs RK2")
    print("=" * 120)
    print()
    print("testconfigurationindicates(textmodeltext):")
    print("-" * 80)
    for num_rows, softmax_dim, desc in TEST_CONFIGS:
        total = num_rows * softmax_dim
        print(f"  {config_to_str(num_rows, softmax_dim):<15} {total:>8,} text  - {desc}")
    print()

    # testtext - texttest CUDA text
    methods = [
        ('reciprocal', True),   # CrypTen text (exp + reciprocal)
        ('ode', True),          # ODE Euler text
        ('rk2', True),          # RK2 text (SHAFT)
    ]

    results = []

    for num_rows, softmax_dim, desc in TEST_CONFIGS:
        print(f"\n{'='*80}")
        print(f"testconfiguration: {config_to_str(num_rows, softmax_dim)} - {desc}")
        print(f"text: {num_rows * softmax_dim:,}")
        print(f"{'='*80}")

        for method, use_cuda in methods:
            result = run_single_test(num_rows, softmax_dim, method, use_cuda)
            if result:
                results.append(result)

    # textresulttext
    print("\n" + "=" * 140)
    print("resulttext")
    print("=" * 140)

    print(f"\n{'configuration':<18} {'text':<15} {'text(ms)':<12} {'communicationtext':<15} {'text':<8} {'text':<15} {'text':<15} {'KLtext':<15}")
    print("-" * 140)

    for num_rows, softmax_dim, desc in TEST_CONFIGS:
        config_results = [r for r in results if r['num_rows'] == num_rows and r['softmax_dim'] == softmax_dim]
        for r in config_results:
            method_name = r['method']
            if r['use_cuda']:
                method_name += "+CUDA"
            config_str = config_to_str(r['num_rows'], r['softmax_dim'])

            print(f"{config_str:<18} {method_name:<15} {r['total_time_ms']:<12.2f} "
                  f"{format_mb(r['total_bytes_MB']):<15} {r['comm_rounds']:<8} "
                  f"{r['mean_err']:<15.6f} {r['max_err']:<15.6f} {r['kl_div']:<15.8f}")
        print()

    # RK2 vs Reciprocal comparison
    print("\n" + "=" * 130)
    print("RK2 vs Reciprocal (CrypTen text) comparison")
    print("=" * 130)

    print(f"\n{'configuration':<18} {'Reciprocal(ms)':<15} {'RK2(ms)':<12} {'speedup':<10} {'Reciprocal(MB)':<16} {'RK2(MB)':<12} {'communicationtext':<10}")
    print("-" * 130)

    for num_rows, softmax_dim, desc in TEST_CONFIGS:
        config_results = {r['method']: r for r in results if r['num_rows'] == num_rows and r['softmax_dim'] == softmax_dim}

        reciprocal = config_results.get('reciprocal')
        rk2 = config_results.get('rk2')

        if reciprocal and rk2:
            speedup = reciprocal['total_time_ms'] / rk2['total_time_ms'] if rk2['total_time_ms'] > 0 else 0
            comm_save = (1 - rk2['total_bytes_MB'] / reciprocal['total_bytes_MB']) * 100 if reciprocal['total_bytes_MB'] > 0 else 0
            config_str = config_to_str(num_rows, softmax_dim)

            print(f"{config_str:<18} {reciprocal['total_time_ms']:<15.2f} {rk2['total_time_ms']:<12.2f} {speedup:<10.2f}x "
                  f"{reciprocal['total_bytes_MB']:<16.4f} {rk2['total_bytes_MB']:<12.4f} {comm_save:<10.1f}%")

    # RK2 vs ODE comparison
    print("\n" + "=" * 120)
    print("RK2 vs ODE comparison")
    print("=" * 120)

    print(f"\n{'configuration':<18} {'ODE(ms)':<12} {'RK2(ms)':<12} {'speedup':<10} {'ODE(MB)':<14} {'RK2(MB)':<12} {'communicationtext':<10}")
    print("-" * 110)

    for num_rows, softmax_dim, desc in TEST_CONFIGS:
        config_results = {r['method']: r for r in results if r['num_rows'] == num_rows and r['softmax_dim'] == softmax_dim}

        ode = config_results.get('ode')
        rk2 = config_results.get('rk2')

        if ode and rk2:
            speedup = ode['total_time_ms'] / rk2['total_time_ms'] if rk2['total_time_ms'] > 0 else 0
            comm_save = (1 - rk2['total_bytes_MB'] / ode['total_bytes_MB']) * 100 if ode['total_bytes_MB'] > 0 else 0
            config_str = config_to_str(num_rows, softmax_dim)

            print(f"{config_str:<18} {ode['total_time_ms']:<12.2f} {rk2['total_time_ms']:<12.2f} {speedup:<10.2f}x "
                  f"{ode['total_bytes_MB']:<14.4f} {rk2['total_bytes_MB']:<12.4f} {comm_save:<10.1f}%")

    # communicationtextcomparison
    print("\n" + "=" * 100)
    print("communicationtextcomparison")
    print("=" * 100)

    print(f"\n{'configuration':<18} {'Reciprocal':<15} {'ODE':<15} {'RK2':<15}")
    print("-" * 70)

    for num_rows, softmax_dim, desc in TEST_CONFIGS:
        config_results = {r['method']: r for r in results if r['num_rows'] == num_rows and r['softmax_dim'] == softmax_dim}

        reciprocal = config_results.get('reciprocal')
        ode = config_results.get('ode')
        rk2 = config_results.get('rk2')

        config_str = config_to_str(num_rows, softmax_dim)
        print(f"{config_str:<18} {reciprocal['comm_rounds'] if reciprocal else 0:<15} "
              f"{ode['comm_rounds'] if ode else 0:<15} {rk2['comm_rounds'] if rk2 else 0:<15}")

    # save results
    output_file = './SHAFT/result/softmax_results.txt'
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w') as f:
        # textindicates
        f.write("=" * 140 + "\n")
        f.write("Softmax textcomparisontextresult: Reciprocal (CrypTen) vs ODE vs RK2\n")
        f.write("=" * 140 + "\n\n")

        f.write("testconfigurationindicates(textmodeltext):\n")
        f.write("-" * 80 + "\n")
        for num_rows, softmax_dim, desc in TEST_CONFIGS:
            total = num_rows * softmax_dim
            f.write(f"  ({num_rows}, {softmax_dim})  {total:>8,} elements  - {desc}\n")
        f.write("\n")

        # textresulttext
        f.write("| {:^18} | {:^12} | {:^12} | {:^12} | {:^8} | {:^12} | {:^12} | {:^15} |\n".format(
            "Config", "Method", "Time (ms)", "Comm (MB)", "Rounds", "Mean Err", "Max Err", "KL Divergence"))
        f.write("|" + "-" * 20 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 10 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 17 + "|\n")

        for r in results:
            method_name = r['method'] + ("+CUDA" if r['use_cuda'] else "")
            config_str = f"({r['num_rows']}, {r['softmax_dim']})"
            f.write("| {:^18} | {:^12} | {:>12.2f} | {:>12.4f} | {:>8} | {:>12.6f} | {:>12.6f} | {:>15.8f} |\n".format(
                config_str, method_name, r['total_time_ms'], r['total_bytes_MB'],
                r['comm_rounds'], r['mean_err'], r['max_err'], r['kl_div']))

        f.write("\n")

        # RK2 vs Reciprocal comparisontext
        f.write("=" * 140 + "\n")
        f.write("RK2 vs Reciprocal (CrypTen) Comparison\n")
        f.write("=" * 140 + "\n\n")

        f.write("| {:^18} | {:^14} | {:^12} | {:^10} | {:^14} | {:^12} | {:^10} |\n".format(
            "Config", "Reciprocal(ms)", "RK2(ms)", "Speedup", "Reciprocal(MB)", "RK2(MB)", "Comm Save"))
        f.write("|" + "-" * 20 + "|" + "-" * 16 + "|" + "-" * 14 + "|" + "-" * 12 + "|" + "-" * 16 + "|" + "-" * 14 + "|" + "-" * 12 + "|\n")

        for num_rows, softmax_dim, desc in TEST_CONFIGS:
            config_results = {r['method']: r for r in results if r['num_rows'] == num_rows and r['softmax_dim'] == softmax_dim}
            reciprocal = config_results.get('reciprocal')
            rk2 = config_results.get('rk2')

            if reciprocal and rk2:
                speedup = reciprocal['total_time_ms'] / rk2['total_time_ms'] if rk2['total_time_ms'] > 0 else 0
                comm_save = (1 - rk2['total_bytes_MB'] / reciprocal['total_bytes_MB']) * 100 if reciprocal['total_bytes_MB'] > 0 else 0
                config_str = f"({num_rows}, {softmax_dim})"

                f.write("| {:^18} | {:>14.2f} | {:>12.2f} | {:>9.2f}x | {:>14.4f} | {:>12.4f} | {:>9.1f}% |\n".format(
                    config_str, reciprocal['total_time_ms'], rk2['total_time_ms'], speedup,
                    reciprocal['total_bytes_MB'], rk2['total_bytes_MB'], comm_save))

        f.write("\n")

        # RK2 vs ODE comparisontext
        f.write("=" * 140 + "\n")
        f.write("RK2 vs ODE Comparison\n")
        f.write("=" * 140 + "\n\n")

        f.write("| {:^18} | {:^12} | {:^12} | {:^10} | {:^12} | {:^12} | {:^10} |\n".format(
            "Config", "ODE(ms)", "RK2(ms)", "Speedup", "ODE(MB)", "RK2(MB)", "Comm Save"))
        f.write("|" + "-" * 20 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 12 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 12 + "|\n")

        for num_rows, softmax_dim, desc in TEST_CONFIGS:
            config_results = {r['method']: r for r in results if r['num_rows'] == num_rows and r['softmax_dim'] == softmax_dim}
            ode = config_results.get('ode')
            rk2 = config_results.get('rk2')

            if ode and rk2:
                speedup = ode['total_time_ms'] / rk2['total_time_ms'] if rk2['total_time_ms'] > 0 else 0
                comm_save = (1 - rk2['total_bytes_MB'] / ode['total_bytes_MB']) * 100 if ode['total_bytes_MB'] > 0 else 0
                config_str = f"({num_rows}, {softmax_dim})"

                f.write("| {:^18} | {:>12.2f} | {:>12.2f} | {:>9.2f}x | {:>12.4f} | {:>12.4f} | {:>9.1f}% |\n".format(
                    config_str, ode['total_time_ms'], rk2['total_time_ms'], speedup,
                    ode['total_bytes_MB'], rk2['total_bytes_MB'], comm_save))

    print(f"\nresulttextsavetext: {output_file}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
