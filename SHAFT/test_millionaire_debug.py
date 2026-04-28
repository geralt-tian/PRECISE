#!/usr/bin/env python3
"""
text Millionaire ReLU test - textoutput
"""

import torch
import time
import sys
import crypten
import crypten.communicator as comm
from crypten.mpc import run_multiprocess


def millionaire_debug_test():
    """textoutputtext Millionaire test"""
    rank = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    print(f"[Rank {rank}] starttest", flush=True)

    from crypten.mpc.primitives.millionaire.dealer_relu import (
        relu_millionaire_dealer,
        setup_dealer_relu_dynamic,
    )
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked

    print(f"[Rank {rank}] textcomplete", flush=True)

    # textgeneratetext
    print(f"[Rank {rank}] starttextgeneratetext...", flush=True)
    DealerOTProtocolPacked._init_shared_generator()
    print(f"[Rank {rank}] textgeneratetextcomplete, seed={DealerOTProtocolPacked._generator_seed}", flush=True)

    # text Millionaire ReLU
    print(f"[Rank {rank}] text Millionaire ReLU...", flush=True)
    ot_protocol = setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)
    print(f"[Rank {rank}] Millionaire ReLU textcomplete", flush=True)

    # synchronize
    print(f"[Rank {rank}] text barrier...", flush=True)
    comm.get().barrier()
    print(f"[Rank {rank}] barrier complete", flush=True)

    batch_size = 100

    # createtestdata
    print(f"[Rank {rank}] createtestdata...", flush=True)
    if rank == 0:
        x = torch.randn(batch_size) * 10
        expected = torch.relu(x)
    else:
        x = torch.zeros(batch_size)
        expected = None

    print(f"[Rank {rank}] create cryptensor...", flush=True)
    x_enc = crypten.cryptensor(x, src=0)
    print(f"[Rank {rank}] cryptensor createcomplete", flush=True)

    # synchronize
    print(f"[Rank {rank}] text barrier 2...", flush=True)
    comm.get().barrier()
    print(f"[Rank {rank}] barrier 2 complete", flush=True)

    # test Millionaire ReLU
    print(f"[Rank {rank}] start Millionaire ReLU...", flush=True)
    ot_protocol.reset_indices()
    DealerOTProtocolPacked.reset_shared_generator()

    t0 = time.time()
    result = relu_millionaire_dealer(x_enc, bitwidth=64, radix_base=4)
    t1 = time.time()

    print(f"[Rank {rank}] Millionaire ReLU complete, text {(t1-t0)*1000:.2f} ms", flush=True)

    # synchronizetextplaintext
    comm.get().barrier()

    if rank == 0:
        result_plain = result.get_plain_text()
        max_error = (result_plain - expected).abs().max().item()
        print(f"[Rank {rank}] text: {max_error:.6f}", flush=True)
    else:
        # Party 1 text get_plain_text textcommunication
        _ = result.get_plain_text()

    comm.get().barrier()
    print(f"[Rank {rank}] testcomplete", flush=True)


if __name__ == "__main__":
    @run_multiprocess(world_size=2)
    def run_test():
        millionaire_debug_test()

    run_test()
