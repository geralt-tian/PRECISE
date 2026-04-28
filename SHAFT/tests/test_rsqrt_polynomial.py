#!/usr/bin/env python3
"""
Test rsqrt polynomial approximation.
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
from crypten.config import cfg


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


def run_test():
    """Test rsqrt polynomial approximation."""
    rank = comm.get().get_rank()

    from crypten.mpc.primitives.rsqrt_polynomial import rsqrt_polynomial
    from crypten.mpc.primitives.rsqrt_invertsqrt import rsqrt_invertsqrt
    from crypten.mpc.primitives.rsqrt_msnzb import rsqrt_msnzb_comparison
    from crypten.mpc.primitives.arithmetic import ArithmeticSharedTensor

    if rank == 0:
        print("=" * 70)
        print("rsqrt Polynomial Approximation Test")
        print("=" * 70)

    SCALE = 65536  # 2^16

    # Test values
    test_values = [1.0, 2.0, 4.0, 10.0, 50.0, 100.0]

    if rank == 0:
        print("\n--- Accuracy Test (Polynomial Degree 4) ---")
        print(f"{'x':>8} | {'Expected':>12} | {'Poly Result':>12} | {'Rel Err':>10}")
        print("-" * 50)

    for x_real in test_values:
        torch.manual_seed(42)
        x_int = int(x_real * SCALE)
        x_tensor = torch.tensor([x_int], dtype=torch.long)

        x_enc = crypten.cryptensor(x_tensor, precision=0)
        y_enc = rsqrt_polynomial(x_enc._tensor, degree=4)

        y_val = y_enc.reveal().item() / SCALE
        expected = 1.0 / (x_real ** 0.5)
        rel_err = abs(y_val - expected) / expected * 100

        if rank == 0:
            print(f"{x_real:>8.1f} | {expected:>12.6f} | {y_val:>12.6f} | {rel_err:>9.2f}%")

    # Communication comparison
    if rank == 0:
        print("\n--- Communication Comparison (x = 50.0) ---")
        print(f"{'Method':<30} | {'Bytes':>8} | {'Rounds':>8} | {'Rel Err':>10}")
        print("-" * 65)

    x_real = 50.0
    x_int = int(x_real * SCALE)
    expected = 1.0 / (x_real ** 0.5)

    # 1. Polynomial (degree 4)
    torch.manual_seed(42)
    x_enc = crypten.cryptensor(torch.tensor([x_int], dtype=torch.long), precision=0)
    comm.get().reset_communication_stats()
    y_enc = rsqrt_polynomial(x_enc._tensor, degree=4)
    bytes_poly4 = comm.get().comm_bytes
    rounds_poly4 = comm.get().comm_rounds
    y_poly4 = y_enc.reveal().item() / SCALE
    err_poly4 = abs(y_poly4 - expected) / expected * 100

    if rank == 0:
        print(f"{'Polynomial (degree 4)':<30} | {bytes_poly4:>8} | {rounds_poly4:>8} | {err_poly4:>9.2f}%")

    # 2. Polynomial (degree 3)
    torch.manual_seed(42)
    x_enc = crypten.cryptensor(torch.tensor([x_int], dtype=torch.long), precision=0)
    comm.get().reset_communication_stats()
    y_enc = rsqrt_polynomial(x_enc._tensor, degree=3)
    bytes_poly3 = comm.get().comm_bytes
    rounds_poly3 = comm.get().comm_rounds
    y_poly3 = y_enc.reveal().item() / SCALE
    err_poly3 = abs(y_poly3 - expected) / expected * 100

    if rank == 0:
        print(f"{'Polynomial (degree 3)':<30} | {bytes_poly3:>8} | {rounds_poly3:>8} | {err_poly3:>9.2f}%")

    # 3. InvertSqrt (prefix-OR based)
    torch.manual_seed(42)
    x_enc = crypten.cryptensor(torch.tensor([x_int], dtype=torch.long), precision=0)
    comm.get().reset_communication_stats()
    y_enc = rsqrt_invertsqrt(x_enc._tensor)
    bytes_inv = comm.get().comm_bytes
    rounds_inv = comm.get().comm_rounds
    y_inv = y_enc.reveal().item() / SCALE
    err_inv = abs(y_inv - expected) / expected * 100

    if rank == 0:
        print(f"{'rsqrt_invertsqrt':<30} | {bytes_inv:>8} | {rounds_inv:>8} | {err_inv:>9.2f}%")

    # 4. MSNZB comparison based
    torch.manual_seed(42)
    x_enc = crypten.cryptensor(torch.tensor([x_int], dtype=torch.long), precision=0)
    comm.get().reset_communication_stats()
    y_enc = rsqrt_msnzb_comparison(x_enc._tensor)
    bytes_comp = comm.get().comm_bytes
    rounds_comp = comm.get().comm_rounds
    y_comp = y_enc.reveal().item() / SCALE
    err_comp = abs(y_comp - expected) / expected * 100

    if rank == 0:
        print(f"{'rsqrt_msnzb_comparison':<30} | {bytes_comp:>8} | {rounds_comp:>8} | {err_comp:>9.2f}%")

    # 5. CrypTen native (NR with 2 iterations)
    with cfg.temp_override({"functions.sqrt_nr_iters": 2}):
        torch.manual_seed(42)
        x_enc = crypten.cryptensor(torch.tensor([x_real]))
        comm.get().reset_communication_stats()
        y_enc = x_enc.inv_sqrt()
        bytes_nr2 = comm.get().comm_bytes
        rounds_nr2 = comm.get().comm_rounds
        y_nr2 = y_enc.get_plain_text().item()
        err_nr2 = abs(y_nr2 - expected) / expected * 100

    if rank == 0:
        print(f"{'CrypTen NR (iters=2)':<30} | {bytes_nr2:>8} | {rounds_nr2:>8} | {err_nr2:>9.2f}%")

    # 6. CrypTen native (NR with 5 iterations, default)
    with cfg.temp_override({"functions.sqrt_nr_iters": 5}):
        torch.manual_seed(42)
        x_enc = crypten.cryptensor(torch.tensor([x_real]))
        comm.get().reset_communication_stats()
        y_enc = x_enc.inv_sqrt()
        bytes_nr5 = comm.get().comm_bytes
        rounds_nr5 = comm.get().comm_rounds
        y_nr5 = y_enc.get_plain_text().item()
        err_nr5 = abs(y_nr5 - expected) / expected * 100

    if rank == 0:
        print(f"{'CrypTen NR (iters=5)':<30} | {bytes_nr5:>8} | {rounds_nr5:>8} | {err_nr5:>9.2f}%")

    if rank == 0:
        print("\n" + "=" * 70)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
