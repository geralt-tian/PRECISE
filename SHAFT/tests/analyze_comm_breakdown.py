#!/usr/bin/env python3
"""
Analyze communication breakdown for rsqrt_invertsqrt.
"""
import pathlib

import logging
import multiprocessing
import os
import uuid
import torch
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import crypten
import crypten.communicator as comm


class MultiProcessLauncher:
    def __init__(self, world_size, run_process_fn, fn_args=None):
        env = os.environ.copy()
        env["WORLD_SIZE"] = str(world_size)
        multiprocessing.set_start_method("spawn", force=True)

        INIT_METHOD = "file:///tmp/crypten-rendezvous-{}".format(uuid.uuid1())
        env["RENDEZVOUS"] = INIT_METHOD

        self.processes = []
        for rank in range(world_size):
            process = multiprocessing.Process(
                target=self.__class__._run_process,
                name=f"process {rank}",
                args=(rank, world_size, env, run_process_fn, fn_args),
            )
            self.processes.append(process)

        if crypten.mpc.ttp_required():
            ttp_process = multiprocessing.Process(
                target=self.__class__._run_process,
                name="TTP",
                args=(world_size, world_size, env, crypten.mpc.provider.TTPServer, None),
            )
            self.processes.append(ttp_process)

    @classmethod
    def _run_process(cls, rank, world_size, env, run_process_fn, fn_args):
        for env_key, env_value in env.items():
            os.environ[env_key] = env_value
        os.environ["RANK"] = str(rank)
        logging.getLogger().setLevel(logging.WARNING)
        crypten.init()
        if fn_args is None:
            run_process_fn()
        else:
            run_process_fn(fn_args)

    def start(self):
        for process in self.processes:
            process.start()

    def join(self):
        for process in self.processes:
            process.join()


def run_analysis():
    """Analyze communication breakdown."""
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives.converters import _A2B
    from crypten.mpc.primitives.msnzb_prefix import msnzb_one_hot
    from crypten.mpc.primitives import beaver

    rank = comm.get().get_rank()

    x_real = 50.0
    x_int_val = round(x_real * 65536)

    if rank == 0:
        print("=" * 70)
        print("Communication Breakdown Analysis")
        print("=" * 70)

    torch.manual_seed(42)
    x_int = torch.tensor([x_int_val], dtype=torch.long)
    x_enc = crypten.cryptensor(x_int, precision=0)
    x = x_enc._tensor

    # Step 1: A2B
    comm.get().reset_communication_stats()
    x_binary = _A2B(x)
    bytes_a2b = comm.get().comm_bytes
    rounds_a2b = comm.get().comm_rounds
    if rank == 0:
        print(f"\nStep 1 - A2B: {bytes_a2b} bytes, {rounds_a2b} rounds")

    # Step 2: MSNZB one-hot
    comm.get().reset_communication_stats()
    z_onehot_binary = msnzb_one_hot(x_binary)
    bytes_msnzb = comm.get().comm_bytes
    rounds_msnzb = comm.get().comm_rounds
    if rank == 0:
        print(f"Step 2 - MSNZB (prefix-OR): {bytes_msnzb} bytes, {rounds_msnzb} rounds")

    # Step 3: Extract bits and B2A
    comm.get().reset_communication_stats()
    num_buckets = 24
    z_bits_list = []
    for k in range(num_buckets):
        bit_k = (z_onehot_binary >> k) & 1
        z_bits_list.append(bit_k)
    z_bits_stacked = BinarySharedTensor.stack(z_bits_list)
    z_arith = beaver.B2A_single_bit(z_bits_stacked)
    bytes_b2a = comm.get().comm_bytes
    rounds_b2a = comm.get().comm_rounds
    if rank == 0:
        print(f"Step 3 - B2A ({num_buckets} bits): {bytes_b2a} bytes, {rounds_b2a} rounds")

    # Step 4: Table lookup (local)
    __F = 16
    C_table = torch.zeros(64, dtype=torch.long)
    D_table = torch.zeros(64, dtype=torch.long)
    for k in range(64):
        c_exp = 2 * __F - k - 1
        if c_exp >= 0:
            C_table[k] = 1 << c_exp
        d_exp = (3 * __F - k - 1) / 2.0
        D_table[k] = round(2 ** d_exp)

    comm.get().reset_communication_stats()
    C_expanded = C_table[:num_buckets].view(num_buckets, 1)
    D_expanded = D_table[:num_buckets].view(num_buckets, 1)
    s_tensor = (z_arith * C_expanded).sum(dim=0)
    t_tensor = (z_arith * D_expanded).sum(dim=0)
    s = ArithmeticSharedTensor.from_shares(s_tensor.share, precision=0)
    t = ArithmeticSharedTensor.from_shares(t_tensor.share, precision=0)
    bytes_lookup = comm.get().comm_bytes
    rounds_lookup = comm.get().comm_rounds
    if rank == 0:
        print(f"Step 4 - Table lookup: {bytes_lookup} bytes, {rounds_lookup} rounds")

    # Step 5: Normalize
    comm.get().reset_communication_stats()
    xs = x * s
    u = xs.div(2 ** __F)
    bytes_norm = comm.get().comm_bytes
    rounds_norm = comm.get().comm_rounds
    if rank == 0:
        print(f"Step 5 - Normalize (mul + trunc): {bytes_norm} bytes, {rounds_norm} rounds")

    # Step 6: Polynomial
    _POLY_A = round(0.82795591 * 65536)
    _POLY_B = round(-2.04603541 * 65536)
    _POLY_C = round(2.22312720 * 65536)

    comm.get().reset_communication_stats()
    u2 = u * u
    au2 = _POLY_A * u2
    au2_trunc = au2.div(2 ** (2 * __F))
    bu = _POLY_B * u
    bu_trunc = bu.div(2 ** __F)
    g = au2_trunc + bu_trunc + _POLY_C
    bytes_poly = comm.get().comm_bytes
    rounds_poly = comm.get().comm_rounds
    if rank == 0:
        print(f"Step 6 - Polynomial (mul + 2 trunc): {bytes_poly} bytes, {rounds_poly} rounds")

    # Step 7: Compensate
    comm.get().reset_communication_stats()
    gt = g * t
    y = gt.div(2 ** __F)
    bytes_comp = comm.get().comm_bytes
    rounds_comp = comm.get().comm_rounds
    if rank == 0:
        print(f"Step 7 - Compensate (mul + trunc): {bytes_comp} bytes, {rounds_comp} rounds")

    # Summary
    total_bytes = bytes_a2b + bytes_msnzb + bytes_b2a + bytes_lookup + bytes_norm + bytes_poly + bytes_comp
    total_rounds = rounds_a2b + rounds_msnzb + rounds_b2a + rounds_lookup + rounds_norm + rounds_poly + rounds_comp

    if rank == 0:
        print(f"\n{'='*50}")
        print(f"Total: {total_bytes} bytes, {total_rounds} rounds")
        print(f"{'='*50}")

        print(f"\ncommunicationtext:")
        print(f"  A2B:        {bytes_a2b:5d} bytes ({bytes_a2b/total_bytes*100:.1f}%)")
        print(f"  MSNZB:      {bytes_msnzb:5d} bytes ({bytes_msnzb/total_bytes*100:.1f}%)")
        print(f"  B2A:        {bytes_b2a:5d} bytes ({bytes_b2a/total_bytes*100:.1f}%)")
        print(f"  Normalize:  {bytes_norm:5d} bytes ({bytes_norm/total_bytes*100:.1f}%)")
        print(f"  Polynomial: {bytes_poly:5d} bytes ({bytes_poly/total_bytes*100:.1f}%)")
        print(f"  Compensate: {bytes_comp:5d} bytes ({bytes_comp/total_bytes*100:.1f}%)")

    if rank == 0:
        print("\n" + "=" * 70)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_analysis)
    launcher.start()
    launcher.join()
