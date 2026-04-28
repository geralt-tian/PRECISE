#!/usr/bin/env python3

"""
detailed analysistext Millionaire MSB functiontext
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def patch_millionaire_timing(rank):
    """Patch millionaire_compare moduletext"""
    import crypten.mpc.primitives.millionaire.millionaire_compare as mc

    # savetextfunction
    original_msb = mc.millionaire_msb

    timing_data = {
        'local_preprocess': 0,
        'radix_decompose': 0,
        'ot_message_gen': 0,
        'ot_execute': 0,
        'and_tree': 0,
        'final_compute': 0,
    }

    def timed_msb(x, bitwidth=8, radix_base=4):
        import crypten.communicator as comm
        from crypten.mpc.primitives import ArithmeticSharedTensor
        from crypten.mpc.primitives.millionaire.config import MillionaireConfig
        from crypten.mpc.primitives.millionaire.ot_interface import get_ot_protocol
        from crypten.mpc.primitives.millionaire.radix_decompose import extract_radix_digits, batch_set_leaf_ot_messages
        from crypten.mpc.primitives.millionaire.and_tree import and_tree_reduction

        config = MillionaireConfig(bitwidth=bitwidth, radix_base=radix_base)
        ot = get_ot_protocol()
        party = comm.get().get_rank()
        world_size = comm.get().get_world_size()
        is_alice = (party == 0)

        share = x.share
        original_device = share.device

        if share.is_cuda or hasattr(share, '_tensor'):
            if hasattr(share, 'tensor'):
                share = share.tensor()

        l = config.bitwidth

        if world_size < 2:
            if l < 64:
                mask = (1 << l) - 1
                masked_share = share & mask
            else:
                masked_share = share
            msb_result = (masked_share >> (l - 1)) & 1
            return ArithmeticSharedTensor.from_shares(msb_result.long(), precision=0)

        # Step 1: text
        start = time.perf_counter()
        msb_local = (share >> (l - 1)) & 1
        cut_mask = (1 << (l - 1)) - 1
        low_bits = share & cut_mask

        comparison_rhs = (1 << (l - 1)) - 1
        if is_alice:
            input_value = low_bits
        else:
            input_value = comparison_rhs - low_bits
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timing_data['local_preprocess'] += (time.perf_counter() - start) * 1000

        # Step 2: Radix text
        config_cmp = MillionaireConfig(bitwidth=l-1, radix_base=radix_base)
        start = time.perf_counter()
        digits = extract_radix_digits(input_value, config_cmp)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timing_data['radix_decompose'] += (time.perf_counter() - start) * 1000

        num_digits = config_cmp.num_digits
        original_shape = share.shape

        if digits.dim() == 1:
            num_cmps = 1
            digits = digits.unsqueeze(1)
        else:
            num_cmps = digits[0].numel()
            digits = digits.reshape(num_digits, -1)

        # GPU optimizationtext
        use_cuda_ot = hasattr(ot, 'use_cuda') and ot.use_cuda and digits.is_cuda
        compute_device = digits.device

        # Step 3: OT textgenerate + OT text
        if is_alice:
            start = time.perf_counter()
            cmp_masks = torch.randint(0, 2, (num_digits, num_cmps), dtype=torch.uint8, device=compute_device)
            eq_masks = torch.randint(0, 2, (num_digits, num_cmps), dtype=torch.uint8, device=compute_device)

            all_messages = batch_set_leaf_ot_messages(
                digits=digits.flatten().to(torch.long),
                N=config_cmp.beta_pow,
                cmp_masks=cmp_masks.flatten(),
                eq_masks=eq_masks.flatten(),
                greater_than=True
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            timing_data['ot_message_gen'] += (time.perf_counter() - start) * 1000

            start = time.perf_counter()
            ot.batch_one_out_of_n_ot(
                sender_messages=all_messages,
                receiver_choices=None,
                N=config_cmp.beta_pow,
                msg_bits=2,
                is_sender=True
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            timing_data['ot_execute'] += (time.perf_counter() - start) * 1000

            leaf_res_cmp = cmp_masks.cpu() if cmp_masks.is_cuda else cmp_masks
            leaf_res_eq = eq_masks.cpu() if eq_masks.is_cuda else eq_masks
        else:
            start = time.perf_counter()
            choices = digits.flatten()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            timing_data['ot_message_gen'] += (time.perf_counter() - start) * 1000

            start = time.perf_counter()
            ot_results = ot.batch_one_out_of_n_ot(
                sender_messages=None,
                receiver_choices=choices,
                N=config_cmp.beta_pow,
                msg_bits=2,
                is_sender=False
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            timing_data['ot_execute'] += (time.perf_counter() - start) * 1000

            leaf_res_cmp = ((ot_results >> 1) & 1).to(torch.uint8)
            leaf_res_eq = (ot_results & 1).to(torch.uint8)
            leaf_res_cmp = leaf_res_cmp.reshape(num_digits, num_cmps)
            leaf_res_eq = leaf_res_eq.reshape(num_digits, num_cmps)

        # Step 4: AND text
        start = time.perf_counter()
        wrap = and_tree_reduction(leaf_res_cmp, leaf_res_eq, config_cmp)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timing_data['and_tree'] += (time.perf_counter() - start) * 1000

        # Step 5: textcompute
        start = time.perf_counter()
        msb_local_flat = msb_local.flatten() if msb_local.dim() > 0 else msb_local
        wrap_flat = wrap.flatten() if wrap.dim() > 0 else wrap

        if msb_local_flat.is_cuda and not wrap_flat.is_cuda:
            wrap_flat = wrap_flat.to(msb_local_flat.device)
        elif wrap_flat.is_cuda and not msb_local_flat.is_cuda:
            msb_local_flat = msb_local_flat.to(wrap_flat.device)

        msb_result = (msb_local_flat.to(torch.long) ^ wrap_flat.to(torch.long))

        if original_shape:
            msb_result = msb_result.reshape(original_shape)

        if original_device.type == 'cuda':
            msb_result = msb_result.to(original_device)

        result = ArithmeticSharedTensor.from_shares(msb_result, precision=0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timing_data['final_compute'] += (time.perf_counter() - start) * 1000

        return result

    mc.millionaire_msb = timed_msb
    return timing_data


def analyze_detailed(rank, world_size, result_queue, height, width, use_cuda):
    """detailed analysis"""
    batch_size = height * width

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_detailed_{batch_size}_{use_cuda}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(32000 + (1 if use_cuda else 0))

    import crypten
    import crypten.communicator as comm

    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
    from crypten.mpc.primitives.millionaire.ot_interface import get_ot_protocol
    from crypten.mpc.primitives import ArithmeticSharedTensor

    # Patch timing
    timing_data = patch_millionaire_timing(rank)

    # text OT protocol
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4, use_cuda=use_cuda)
    ot = get_ot_protocol()

    # text patched function
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_msb

    if rank == 0:
        mode = "CUDA" if use_cuda else "CPU"
        print(f"\n{'='*70}")
        print(f"text Millionaire MSB analysis ({mode}) - {batch_size:,}")
        print(f"{'='*70}")

    comm.get().barrier()

    # textdata
    device = 'cuda' if use_cuda and torch.cuda.is_available() else 'cpu'
    x_share = torch.randint(-2**30, 2**30, (batch_size,), dtype=torch.long, device=device)
    x = ArithmeticSharedTensor.from_shares(x_share, precision=0)

    # warmup
    if hasattr(ot, 'reset_indices'):
        ot.reset_indices()
    warmup_share = torch.randint(-2**30, 2**30, (1000,), dtype=torch.long, device=device)
    warmup_x = ArithmeticSharedTensor.from_shares(warmup_share, precision=0)
    _ = millionaire_msb(warmup_x, bitwidth=64, radix_base=4)

    # reset
    for k in timing_data:
        timing_data[k] = 0
    if hasattr(ot, 'reset_indices'):
        ot.reset_indices()
    if hasattr(ot, 'offline_time'):
        ot.offline_time = 0
        ot.compute_time = 0
        ot.transfer_time = 0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    comm.get().barrier()

    # run
    start = time.perf_counter()
    result = millionaire_msb(x, bitwidth=64, radix_base=4)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_time = (time.perf_counter() - start) * 1000

    if rank == 0:
        print(f"\ntext:")
        print(f"{'-'*60}")
        for name, t in timing_data.items():
            print(f"  {name:<20}: {t:>10.2f} ms ({t/total_time*100:>5.1f}%)")
        print(f"{'-'*60}")
        print(f"  {'total':<20}: {total_time:>10.2f} ms")

        if hasattr(ot, 'offline_time'):
            print(f"\nOT protocoltext:")
            print(f"  random generation: {ot.offline_time * 1000:.2f} ms")
            print(f"  GPU compute:   {ot.compute_time * 1000:.2f} ms")
            print(f"  transfer time:   {ot.transfer_time * 1000:.2f} ms")

    result_queue.put((rank, {
        'timing_data': dict(timing_data),
        'total_time': total_time,
        'use_cuda': use_cuda
    }))


def run_analysis(height, width):
    """runanalysis"""
    batch_size = height * width

    print("=" * 70)
    print(f"text Millionaire MSB analysis ({height}×{width} = {batch_size:,})")
    print("=" * 70)

    results = {}

    for use_cuda in [False, True]:
        mode = "CUDA" if use_cuda else "CPU"

        path = f"/tmp/crypten_detailed_{batch_size}_{use_cuda}"
        if os.path.exists(path):
            os.remove(path)

        result_queue = mp.Queue()
        processes = []

        for rank in range(2):
            p = Process(target=analyze_detailed,
                       args=(rank, 2, result_queue, height, width, use_cuda))
            processes.append(p)
            p.start()

        for p in processes:
            p.join(timeout=600)

        while not result_queue.empty():
            rank, data = result_queue.get()
            if rank == 0:
                results[mode] = data

    # comparison
    if 'CPU' in results and 'CUDA' in results:
        print(f"\n{'='*70}")
        print("CPU vs CUDA comparison")
        print(f"{'='*70}")

        print(f"\n{'text':<20} {'CPU (ms)':<15} {'CUDA (ms)':<15} {'speedup'}")
        print("-" * 60)

        cpu_data = results['CPU']['timing_data']
        cuda_data = results['CUDA']['timing_data']

        for key in cpu_data:
            cpu_t = cpu_data[key]
            cuda_t = cuda_data[key]
            speedup = cpu_t / cuda_t if cuda_t > 0 else 0
            print(f"{key:<20} {cpu_t:<15.2f} {cuda_t:<15.2f} {speedup:.2f}x")

        print("-" * 60)
        cpu_total = results['CPU']['total_time']
        cuda_total = results['CUDA']['total_time']
        print(f"{'total':<20} {cpu_total:<15.2f} {cuda_total:<15.2f} {cpu_total/cuda_total:.2f}x")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    run_analysis(10044, 200)
