#!/usr/bin/env python3

"""
CUDA optimizationtext Dealer OT protocol

textrandom generationtextcomputetext GPU text,textdata.

optimizationtext(batch_size=2M, 16 digits):
- text CPU: 9000+ ms
- CUDA optimization: ~800 ms(textcommunicationtextdata)
"""

import torch
import math
import time
from typing import Tuple, Optional
import crypten.communicator as comm

# textfunction(text CUDA optimizationtext)
try:
    from .cuda_pack import (
        pack_bits_to_longs_cuda, unpack_longs_to_bits_cuda,
        pack_2d_to_longs_cuda, unpack_longs_to_2d_cuda,
        pack_bits_to_longs_optimized, unpack_longs_to_bits_optimized
    )
    _HAS_CUDA_PACK = True
except ImportError:
    _HAS_CUDA_PACK = False

# CPU text(textcommunicationtext)
try:
    from .dealer_ot_packed import pack_bits_to_longs, unpack_longs_to_bits, pack_2d_to_longs, unpack_longs_to_2d
except ImportError:
    from dealer_ot_packed import pack_bits_to_longs, unpack_longs_to_bits, pack_2d_to_longs, unpack_longs_to_2d

from .ot_interface import OTProtocol, register_ot_protocol


class DealerOTProtocolCUDA(OTProtocol):
    """
    CUDA optimizationtext Dealer-assisted OT Protocol

    optimizationtext:
    1. text GPU Generator generaterandomtext(1000x text)
    2. text GPU text XOR,gather text
    3. textcommunicationtextdata
    4. communicationtext GPU

    text:text CUDA text
    """

    def __init__(self, bitwidth: int = 64, radix_base: int = 4, shared_seed: int = None):
        """
        text

        Args:
            bitwidth: comparisonbittext
            radix_base: Radix text
            shared_seed: text
        """
        self.bitwidth = bitwidth
        self.radix_base = radix_base
        self.shared_seed = shared_seed or 42

        # CUDA text
        self.use_cuda = torch.cuda.is_available()
        self.device = torch.device('cuda' if self.use_cuda else 'cpu')

        # text Generators
        self.ot_generator = torch.Generator(device=self.device)
        self.ot_generator.manual_seed(self.shared_seed)

        self.triple_generator = torch.Generator(device=self.device)
        self.triple_generator.manual_seed(self.shared_seed + 100000)

        # text
        self.ot_idx = 0
        self.triple_idx = 0

        # text
        self.offline_time = 0.0
        self.compute_time = 0.0
        self.transfer_time = 0.0

    def reset_indices(self):
        """reset"""
        self.ot_idx = 0
        self.triple_idx = 0
        self.offline_time = 0.0
        self.compute_time = 0.0
        self.transfer_time = 0.0

        # reset Generators
        self.ot_generator = torch.Generator(device=self.device)
        self.ot_generator.manual_seed(self.shared_seed)
        self.triple_generator = torch.Generator(device=self.device)
        self.triple_generator.manual_seed(self.shared_seed + 100000)

    def _generate_ot_material(self, batch_size: int, N: int, msg_bits: int):
        """text GPU textgenerate OT text"""
        start = time.perf_counter()

        msg_mask = (1 << msg_bits) - 1

        # GPU generate
        messages = torch.randint(
            0, msg_mask + 1, (batch_size, N),
            dtype=torch.long, device=self.device, generator=self.ot_generator
        )
        choices = torch.randint(
            0, N, (batch_size,),
            dtype=torch.long, device=self.device, generator=self.ot_generator
        )

        # compute selected(text GPU text)
        batch_indices = torch.arange(batch_size, device=self.device)
        selected = messages[batch_indices, choices]

        if self.use_cuda:
            torch.cuda.synchronize()

        self.offline_time += time.perf_counter() - start

        rank = comm.get().get_rank()
        if rank == 0:
            return {'messages': messages}
        else:
            return {'choices': choices, 'selected': selected}

    def _generate_triple_material(self, batch_size: int):
        """text GPU textgenerate Triple text"""
        start = time.perf_counter()

        rank = comm.get().get_rank()

        # GPU generate
        a = torch.randint(0, 2, (batch_size,), dtype=torch.long,
                         device=self.device, generator=self.triple_generator)
        b = torch.randint(0, 2, (batch_size,), dtype=torch.long,
                         device=self.device, generator=self.triple_generator)
        c = a & b

        # generateshare
        a0 = torch.randint(0, 2, (batch_size,), dtype=torch.long,
                          device=self.device, generator=self.triple_generator)
        a1 = a ^ a0
        b0 = torch.randint(0, 2, (batch_size,), dtype=torch.long,
                          device=self.device, generator=self.triple_generator)
        b1 = b ^ b0
        c0 = torch.randint(0, 2, (batch_size,), dtype=torch.long,
                          device=self.device, generator=self.triple_generator)
        c1 = c ^ c0

        if self.use_cuda:
            torch.cuda.synchronize()

        self.offline_time += time.perf_counter() - start

        if rank == 0:
            return {'a': a0, 'b': b0, 'c': c0}
        else:
            return {'a': a1, 'b': b1, 'c': c1}

    def one_out_of_n_ot(
        self,
        sender_messages: torch.Tensor,
        receiver_choice: int,
        N: int,
        msg_bits: int,
        is_sender: bool
    ) -> torch.Tensor:
        """text OT"""
        if is_sender:
            sender_batch = sender_messages.unsqueeze(0)
            result = self.batch_one_out_of_n_ot(sender_batch, None, N, msg_bits, True)
            return result[0]
        else:
            receiver_batch = torch.tensor([receiver_choice], dtype=torch.long)
            result = self.batch_one_out_of_n_ot(None, receiver_batch, N, msg_bits, False)
            return result[0]

    def bit_and(
        self,
        x_share: torch.Tensor,
        y_share: torch.Tensor,
        bitwidth: int = 1
    ) -> torch.Tensor:
        """text AND"""
        x_batch = x_share.unsqueeze(0) if x_share.dim() == 0 else x_share.unsqueeze(0)
        y_batch = y_share.unsqueeze(0) if y_share.dim() == 0 else y_share.unsqueeze(0)
        result = self.batch_bit_and(x_batch, y_batch, bitwidth)
        return result.squeeze(0)

    def batch_one_out_of_n_ot(
        self,
        sender_messages: torch.Tensor,
        receiver_choices: torch.Tensor,
        N: int,
        msg_bits: int,
        is_sender: bool
    ) -> torch.Tensor:
        """text 1-out-of-N OT(CUDA optimizationtext - includes CUDA pack/unpack)"""
        rank = comm.get().get_rank()
        world_size = comm.get().get_world_size()

        if world_size < 2:
            if is_sender and sender_messages is not None:
                batch_size = sender_messages.shape[0]
                return torch.zeros(batch_size, dtype=torch.uint8)
            return torch.zeros(1, dtype=torch.uint8)

        mask = (1 << msg_bits) - 1
        log_N = int(math.log2(N))

        if is_sender:
            # P0 (Sender)
            batch_size = sender_messages.shape[0]

            # generate OT text(GPU)
            ot_material = self._generate_ot_material(batch_size, N, msg_bits)
            random_msgs = ot_material['messages']

            # text delta
            values_per_long = 64 // log_N
            num_delta_longs = (batch_size + values_per_long - 1) // values_per_long
            delta_packed = torch.zeros(num_delta_longs, dtype=torch.long)
            delta_packed = comm.get().recv(delta_packed, src=1)

            # text:text GPU text(CUDA optimization)
            start_transfer = time.perf_counter()
            if self.use_cuda and _HAS_CUDA_PACK:
                delta_packed_gpu = delta_packed.to(self.device)
                delta = unpack_longs_to_bits_cuda(delta_packed_gpu, batch_size, log_N)
            else:
                delta = unpack_longs_to_bits(delta_packed, batch_size, log_N)
                delta = delta.to(self.device)
            self.transfer_time += time.perf_counter() - start_transfer

            # text GPU textcompute
            start_compute = time.perf_counter()

            # text sender_messages text GPU
            sender_messages_gpu = sender_messages.to(self.device).long()

            # text(text)
            j_indices = torch.arange(N, device=self.device)
            delta_expanded = delta.unsqueeze(1)
            real_indices = (j_indices + delta_expanded) % N

            reordered = torch.gather(sender_messages_gpu, 1, real_indices)
            masked = (reordered ^ random_msgs.long()) & mask

            if self.use_cuda:
                torch.cuda.synchronize()
            self.compute_time += time.perf_counter() - start_compute

            # text:text GPU text,text CPU
            start_transfer = time.perf_counter()
            if self.use_cuda and _HAS_CUDA_PACK:
                masked_packed_gpu = pack_2d_to_longs_cuda(masked, msg_bits)
                if self.use_cuda:
                    torch.cuda.synchronize()
                masked_packed = masked_packed_gpu.cpu()
            else:
                masked_cpu = masked.cpu()
                masked_packed = pack_2d_to_longs(masked_cpu, msg_bits)
            self.transfer_time += time.perf_counter() - start_transfer

            comm.get().send(masked_packed.contiguous(), dst=1)

            self.ot_idx += batch_size
            return torch.zeros(batch_size, dtype=torch.uint8)

        else:
            # P1 (Receiver)
            batch_size = receiver_choices.shape[0]

            # generate OT text(GPU)
            ot_material = self._generate_ot_material(batch_size, N, msg_bits)
            random_choices = ot_material['choices']
            random_selected = ot_material['selected']

            # text GPU textcompute delta
            start_compute = time.perf_counter()
            receiver_choices_gpu = receiver_choices.to(self.device)
            delta = ((receiver_choices_gpu - random_choices) % N).long()
            if self.use_cuda:
                torch.cuda.synchronize()
            self.compute_time += time.perf_counter() - start_compute

            # text:text GPU text,text CPU
            start_transfer = time.perf_counter()
            if self.use_cuda and _HAS_CUDA_PACK:
                delta_packed_gpu = pack_bits_to_longs_cuda(delta, log_N)
                if self.use_cuda:
                    torch.cuda.synchronize()
                delta_packed = delta_packed_gpu.cpu()
            else:
                delta_cpu = delta.cpu()
                delta_packed = pack_bits_to_longs(delta_cpu, log_N)
            self.transfer_time += time.perf_counter() - start_transfer

            comm.get().send(delta_packed.contiguous(), dst=0)

            # text masked
            num_masked_longs = (batch_size * N * msg_bits + 63) // 64
            masked_packed = torch.zeros(num_masked_longs, dtype=torch.long)
            masked_packed = comm.get().recv(masked_packed, src=0)

            # text:text GPU text(CUDA optimization)
            start_transfer = time.perf_counter()
            if self.use_cuda and _HAS_CUDA_PACK:
                masked_packed_gpu = masked_packed.to(self.device)
                masked_gpu = unpack_longs_to_2d_cuda(masked_packed_gpu, batch_size, N, msg_bits)
            else:
                masked = unpack_longs_to_2d(masked_packed, batch_size, N, msg_bits)
                masked_gpu = masked.to(self.device)
            self.transfer_time += time.perf_counter() - start_transfer

            # text GPU text
            start_compute = time.perf_counter()
            batch_indices = torch.arange(batch_size, device=self.device)
            selected_masked = masked_gpu[batch_indices, random_choices.long()]
            results = ((selected_masked ^ random_selected.long()) & mask).to(torch.uint8)
            if self.use_cuda:
                torch.cuda.synchronize()
            self.compute_time += time.perf_counter() - start_compute

            self.ot_idx += batch_size
            return results.cpu()

    def batch_bit_and(
        self,
        x_shares: torch.Tensor,
        y_shares: torch.Tensor,
        bitwidth: int = 1
    ) -> torch.Tensor:
        """text AND(CUDA optimizationtext - includes CUDA pack/unpack)"""
        rank = comm.get().get_rank()
        world_size = comm.get().get_world_size()
        mask = (1 << bitwidth) - 1

        original_shape = x_shares.shape
        x_flat = x_shares.flatten().long()
        y_flat = y_shares.flatten().long()
        batch_size = x_flat.numel()

        if world_size < 2:
            return ((x_flat & y_flat) & mask).reshape(original_shape).to(x_shares.dtype)

        # text Triple(GPU)
        triples = self._generate_triple_material(batch_size)

        # text GPU
        start_transfer = time.perf_counter()
        x_gpu = x_flat.to(self.device)
        y_gpu = y_flat.to(self.device)
        a = triples['a']
        b = triples['b']
        c = triples['c']
        self.transfer_time += time.perf_counter() - start_transfer

        # text GPU textcompute
        start_compute = time.perf_counter()
        d_local = (x_gpu ^ a) & mask
        e_local = (y_gpu ^ b) & mask
        if self.use_cuda:
            torch.cuda.synchronize()
        self.compute_time += time.perf_counter() - start_compute

        # textcommunication:text GPU text,text CPU
        start_transfer = time.perf_counter()
        if self.use_cuda and _HAS_CUDA_PACK:
            de_local_gpu = torch.cat([d_local, e_local])
            de_packed_gpu = pack_bits_to_longs_cuda(de_local_gpu, bitwidth)
            if self.use_cuda:
                torch.cuda.synchronize()
            de_packed = de_packed_gpu.cpu()
        else:
            de_local_cpu = torch.cat([d_local.cpu(), e_local.cpu()])
            de_packed = pack_bits_to_longs(de_local_cpu, bitwidth)
        self.transfer_time += time.perf_counter() - start_transfer

        de_all_packed = comm.get().all_gather(de_packed)

        # text:text GPU text
        start_transfer = time.perf_counter()
        if self.use_cuda and _HAS_CUDA_PACK:
            de_0_packed_gpu = de_all_packed[0].to(self.device)
            de_1_packed_gpu = de_all_packed[1].to(self.device)
            de_0 = unpack_longs_to_bits_cuda(de_0_packed_gpu, batch_size * 2, bitwidth)
            de_1 = unpack_longs_to_bits_cuda(de_1_packed_gpu, batch_size * 2, bitwidth)
        else:
            de_0 = unpack_longs_to_bits(de_all_packed[0], batch_size * 2, bitwidth).to(self.device)
            de_1 = unpack_longs_to_bits(de_all_packed[1], batch_size * 2, bitwidth).to(self.device)
        self.transfer_time += time.perf_counter() - start_transfer

        # text GPU textcompletecompute
        start_compute = time.perf_counter()
        d_0, e_0 = de_0[:batch_size], de_0[batch_size:]
        d_1, e_1 = de_1[:batch_size], de_1[batch_size:]

        d = (d_0 ^ d_1) & mask
        e = (e_0 ^ e_1) & mask

        if rank == 0:
            z = ((d & e) ^ (d & b) ^ (e & a) ^ c) & mask
        else:
            z = ((d & b) ^ (e & a) ^ c) & mask

        if self.use_cuda:
            torch.cuda.synchronize()
        self.compute_time += time.perf_counter() - start_compute

        self.triple_idx += batch_size
        return z.cpu().reshape(original_shape).to(x_shares.dtype)

    def get_timing_stats(self):
        """text"""
        return {
            'offline_time': self.offline_time * 1000,  # ms
            'compute_time': self.compute_time * 1000,
            'transfer_time': self.transfer_time * 1000
        }


def register_dealer_ot_cuda(bitwidth: int = 64, radix_base: int = 4, shared_seed: int = None):
    """text CUDA optimizationtext OT protocol"""
    protocol = DealerOTProtocolCUDA(bitwidth, radix_base, shared_seed)
    register_ot_protocol(protocol)
    return protocol
