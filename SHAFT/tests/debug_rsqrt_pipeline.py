#!/usr/bin/env python3
"""
Debug complete rsqrt polynomial pipeline.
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


def run_test():
    """Debug rsqrt pipeline."""
    rank = comm.get().get_rank()

    from crypten.mpc.primitives.arithmetic import ArithmeticSharedTensor
    from crypten.mpc.primitives.msnzb_comparison import msnzb_comparison

    if rank == 0:
        print("=" * 60)
        print("rsqrt Pipeline Debug")
        print("=" * 60)

    SCALE = 65536
    F = 16

    # Test case: x = 50
    x_real = 50.0
    x_int = int(x_real * SCALE)  # 3276800

    if rank == 0:
        print(f"\nInput: x_real = {x_real}, x_int = {x_int}")
        print(f"Expected rsqrt: {1/x_real**0.5:.6f}")

    # Step 1: MSNZB
    if rank == 0:
        print("\n--- Step 1: MSNZB ---")

    x_enc = crypten.cryptensor(torch.tensor([x_int], dtype=torch.long), precision=0)
    z_onehot = msnzb_comparison(x_enc._tensor, num_buckets=24)

    z_plain = z_onehot.reveal()
    if rank == 0:
        print(f"  z_onehot shape: {z_plain.shape}")
        nonzero_idx = torch.nonzero(z_plain.squeeze()).item()
        print(f"  Non-zero index: {nonzero_idx}")
        print(f"  Expected: bit 21 (since 2^21 <= {x_int} < 2^22)")

    # Step 2: Normalize to [1, 2)
    if rank == 0:
        print("\n--- Step 2: Normalize ---")

    # Compute shifted versions
    shifts = []
    for k in range(24):
        shift_amount = k - F
        if shift_amount >= 0:
            shifted = x_enc._tensor.share >> shift_amount
        else:
            shifted = x_enc._tensor.share << (-shift_amount)
        shifts.append(shifted)

    shifts_tensor = torch.stack(shifts, dim=0)

    # Weight by z_onehot and sum
    u_share = (shifts_tensor * z_onehot.share).sum(dim=0)
    u = ArithmeticSharedTensor.from_shares(u_share, precision=0)
    u_val = u.reveal().item()

    if rank == 0:
        # Expected: x_int >> (21 - 16) = 3276800 >> 5 = 102400
        expected_u = x_int >> (21 - F)
        print(f"  u (normalized): {u_val}")
        print(f"  Expected: {expected_u}")
        print(f"  u_real: {u_val / SCALE:.6f} (should be in [1, 2))")

    # Step 3: Evaluate polynomial
    if rank == 0:
        print("\n--- Step 3: Polynomial ---")

    coeffs_fp = [3294, -25250, 78038, -125954, 135398]  # Degree 4

    p = u * coeffs_fp[0]
    p = p.div(SCALE)
    p = p + coeffs_fp[1]

    for c in coeffs_fp[2:]:
        p = p * u
        p = p.div(SCALE)
        p = p + c

    p_val = p.reveal().item()

    if rank == 0:
        print(f"  p(u) = {p_val}")
        print(f"  p_real = {p_val / SCALE:.6f}")
        print(f"  Expected rsqrt(u): {1/(u_val/SCALE)**0.5:.6f}")

    # Step 4: Scale factor
    if rank == 0:
        print("\n--- Step 4: Scale factor ---")

    scale_factors = []
    for k in range(24):
        real_exp = k - F
        factor = int(2 ** (-real_exp / 2.0) * SCALE)
        scale_factors.append(factor)

    scale_factors_tensor = torch.tensor(scale_factors, dtype=torch.long).view(-1, 1)

    # Select appropriate scale factor
    scale_share = (z_onehot.share * scale_factors_tensor).sum(dim=0)
    scale_val = scale_share.item()  # This is deterministic (plaintext computation)

    if rank == 0:
        expected_scale = int(2 ** (-(21 - F) / 2.0) * SCALE)
        print(f"  Scale factor: {scale_val}")
        print(f"  Expected: {expected_scale}")
        print(f"  Scale_real: {scale_val / SCALE:.6f}")

    # Step 5: Final result
    if rank == 0:
        print("\n--- Step 5: Final result ---")

    result_share = p.share * scale_share
    result_share = result_share // SCALE
    result = ArithmeticSharedTensor.from_shares(result_share, precision=0)
    result_val = result.reveal().item()

    if rank == 0:
        print(f"  Result (int): {result_val}")
        print(f"  Result (real): {result_val / SCALE:.6f}")
        print(f"  Expected: {1/x_real**0.5:.6f}")

    if rank == 0:
        print("\n" + "=" * 60)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
