#!/usr/bin/env python3
"""
Test CrypTen native sqrt communication.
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
    """Test CrypTen sqrt communication."""
    rank = comm.get().get_rank()

    if rank == 0:
        print("=" * 70)
        print("CrypTen Native sqrt Communication Test")
        print("=" * 70)

    # Test values
    test_values = [1.0, 4.0, 16.0, 50.0, 100.0]

    # Test sqrt with default settings
    if rank == 0:
        print(f"\n--- sqrt() Default Settings ---")
        print(f"sqrt_nr_iters = {cfg.functions.sqrt_nr_iters}")

    for x_real in test_values:
        torch.manual_seed(42)
        x_tensor = torch.tensor([x_real])
        x_enc = crypten.cryptensor(x_tensor)

        comm.get().reset_communication_stats()
        y_enc = x_enc.sqrt()
        bytes_sent = comm.get().comm_bytes
        rounds = comm.get().comm_rounds

        y_val = y_enc.get_plain_text().item()
        expected = x_real ** 0.5
        rel_err = abs(y_val - expected) / expected * 100

        if rank == 0:
            print(f"x={x_real:6.1f}: {bytes_sent:6d} bytes, {rounds:3d} rounds, sqrt={y_val:.4f}, expected={expected:.4f}, err={rel_err:.2f}%")

    # Test inv_sqrt with default settings
    if rank == 0:
        print(f"\n--- inv_sqrt() Default Settings ---")

    for x_real in test_values:
        torch.manual_seed(42)
        x_tensor = torch.tensor([x_real])
        x_enc = crypten.cryptensor(x_tensor)

        comm.get().reset_communication_stats()
        y_enc = x_enc.inv_sqrt()
        bytes_sent = comm.get().comm_bytes
        rounds = comm.get().comm_rounds

        y_val = y_enc.get_plain_text().item()
        expected = 1.0 / (x_real ** 0.5)
        rel_err = abs(y_val - expected) / expected * 100

        if rank == 0:
            print(f"x={x_real:6.1f}: {bytes_sent:6d} bytes, {rounds:3d} rounds, 1/sqrt={y_val:.4f}, expected={expected:.4f}, err={rel_err:.2f}%")

    # Test with different iteration counts for inv_sqrt
    if rank == 0:
        print(f"\n--- inv_sqrt() Varying NR Iterations ---")

    x_real = 50.0
    for nr_iters in [1, 2, 3, 5]:
        with cfg.temp_override({"functions.sqrt_nr_iters": nr_iters}):
            torch.manual_seed(42)
            x_tensor = torch.tensor([x_real])
            x_enc = crypten.cryptensor(x_tensor)

            comm.get().reset_communication_stats()
            y_enc = x_enc.inv_sqrt()
            bytes_sent = comm.get().comm_bytes
            rounds = comm.get().comm_rounds

            y_val = y_enc.get_plain_text().item()
            expected = 1.0 / (x_real ** 0.5)
            rel_err = abs(y_val - expected) / expected * 100

            if rank == 0:
                print(f"iters={nr_iters}: {bytes_sent:6d} bytes, {rounds:3d} rounds, err={rel_err:.2f}%")

    # Compare all methods
    if rank == 0:
        print(f"\n--- All Methods Comparison (x=50.0) ---")

    from crypten.mpc.primitives.rsqrt_invertsqrt import rsqrt_invertsqrt
    from crypten.mpc.primitives.rsqrt_msnzb import rsqrt_msnzb_comparison

    x_real = 50.0
    x_int = round(x_real * 65536)
    expected = 1.0 / (x_real ** 0.5)

    # CrypTen inv_sqrt (NR, iters=2)
    with cfg.temp_override({"functions.sqrt_nr_iters": 2}):
        torch.manual_seed(42)
        x_enc = crypten.cryptensor(torch.tensor([x_real]))
        comm.get().reset_communication_stats()
        y_enc = x_enc.inv_sqrt()
        bytes_nr2 = comm.get().comm_bytes
        rounds_nr2 = comm.get().comm_rounds
        y_nr2 = y_enc.get_plain_text().item()
        err_nr2 = abs(y_nr2 - expected) / expected * 100

    # CrypTen inv_sqrt (NR, iters=5)
    with cfg.temp_override({"functions.sqrt_nr_iters": 5}):
        torch.manual_seed(42)
        x_enc = crypten.cryptensor(torch.tensor([x_real]))
        comm.get().reset_communication_stats()
        y_enc = x_enc.inv_sqrt()
        bytes_nr5 = comm.get().comm_bytes
        rounds_nr5 = comm.get().comm_rounds
        y_nr5 = y_enc.get_plain_text().item()
        err_nr5 = abs(y_nr5 - expected) / expected * 100

    # Our rsqrt_invertsqrt (prefix-OR)
    torch.manual_seed(42)
    x_enc2 = crypten.cryptensor(torch.tensor([x_int], dtype=torch.long), precision=0)
    comm.get().reset_communication_stats()
    y_enc2 = rsqrt_invertsqrt(x_enc2._tensor)
    bytes_prefix = comm.get().comm_bytes
    rounds_prefix = comm.get().comm_rounds
    y_prefix = y_enc2.reveal().item() / 65536.0
    err_prefix = abs(y_prefix - expected) / expected * 100

    # Our rsqrt_msnzb_comparison
    torch.manual_seed(42)
    x_enc3 = crypten.cryptensor(torch.tensor([x_int], dtype=torch.long), precision=0)
    comm.get().reset_communication_stats()
    y_enc3 = rsqrt_msnzb_comparison(x_enc3._tensor)
    bytes_comp = comm.get().comm_bytes
    rounds_comp = comm.get().comm_rounds
    y_comp = y_enc3.reveal().item() / 65536.0
    err_comp = abs(y_comp - expected) / expected * 100

    if rank == 0:
        print(f"\nExpected: {expected:.6f}")
        print(f"\n| Method                  | Bytes | Rounds | Result   | Error  |")
        print(f"|-------------------------|-------|--------|----------|--------|")
        print(f"| CrypTen NR (iters=2)    | {bytes_nr2:5d} | {rounds_nr2:6d} | {y_nr2:.6f} | {err_nr2:.2f}%  |")
        print(f"| CrypTen NR (iters=5)    | {bytes_nr5:5d} | {rounds_nr5:6d} | {y_nr5:.6f} | {err_nr5:.2f}%  |")
        print(f"| rsqrt_invertsqrt        | {bytes_prefix:5d} | {rounds_prefix:6d} | {y_prefix:.6f} | {err_prefix:.2f}%  |")
        print(f"| rsqrt_msnzb_comparison  | {bytes_comp:5d} | {rounds_comp:6d} | {y_comp:.6f} | {err_comp:.2f}%  |")

    if rank == 0:
        print("\n" + "=" * 70)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
