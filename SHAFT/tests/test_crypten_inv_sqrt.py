#!/usr/bin/env python3
"""
Test CrypTen native inv_sqrt communication.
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
    """Test CrypTen inv_sqrt communication."""
    rank = comm.get().get_rank()

    if rank == 0:
        print("=" * 70)
        print("CrypTen Native inv_sqrt Communication Test")
        print("=" * 70)

    # Test values
    test_values = [1.0, 4.0, 16.0, 50.0, 100.0]

    # Test with default settings
    if rank == 0:
        print(f"\n--- Default Settings (NR method) ---")
        print(f"sqrt_nr_iters = {cfg.functions.sqrt_nr_iters}")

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
            print(f"x={x_real:6.1f}: {bytes_sent:6d} bytes, {rounds:3d} rounds, y={y_val:.4f}, err={rel_err:.2f}%")

    # Test with different iteration counts
    if rank == 0:
        print(f"\n--- Varying NR Iterations ---")

    x_real = 50.0
    for nr_iters in [1, 2, 3, 5, 10]:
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

    # Compare with our implementations
    if rank == 0:
        print(f"\n--- Comparison with Our Implementations ---")

    from crypten.mpc.primitives.rsqrt_invertsqrt import rsqrt_invertsqrt

    x_real = 50.0
    x_int = round(x_real * 65536)

    # CrypTen native (with default encoder)
    torch.manual_seed(42)
    x_enc = crypten.cryptensor(torch.tensor([x_real]))
    comm.get().reset_communication_stats()
    y_enc = x_enc.inv_sqrt()
    bytes_crypten = comm.get().comm_bytes
    rounds_crypten = comm.get().comm_rounds
    y_crypten = y_enc.get_plain_text().item()

    # Our rsqrt_invertsqrt (Q48.16 format)
    torch.manual_seed(42)
    x_enc2 = crypten.cryptensor(torch.tensor([x_int], dtype=torch.long), precision=0)
    comm.get().reset_communication_stats()
    y_enc2 = rsqrt_invertsqrt(x_enc2._tensor)
    bytes_ours = comm.get().comm_bytes
    rounds_ours = comm.get().comm_rounds
    y_ours = y_enc2.reveal().item() / 65536.0

    expected = 1.0 / (x_real ** 0.5)

    if rank == 0:
        print(f"\nFor x = {x_real}:")
        print(f"  Expected:     {expected:.6f}")
        print(f"  CrypTen NR:   {y_crypten:.6f} ({bytes_crypten} bytes, {rounds_crypten} rounds)")
        print(f"  Our method:   {y_ours:.6f} ({bytes_ours} bytes, {rounds_ours} rounds)")
        print(f"\n  communicationtextcomparison: CrypTen={bytes_crypten} bytes vs Ours={bytes_ours} bytes")
        print(f"  textcomparison:   CrypTen={rounds_crypten} rounds vs Ours={rounds_ours} rounds")

    if rank == 0:
        print("\n" + "=" * 70)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
