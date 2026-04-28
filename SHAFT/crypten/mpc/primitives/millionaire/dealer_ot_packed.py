#!/usr/bin/env python3

"""
Dealer-assisted COT Protocol with Bit Packing Optimization

bittextoptimizationtext:text bit text long text,
text crypten textcommunicationtext(text long).
"""

import torch
import math
import time
from typing import Tuple
import crypten.communicator as comm
from .ot_interface import OTProtocol, register_ot_protocol


def pack_bits_to_longs(bits: torch.Tensor, bits_per_value: int) -> torch.Tensor:
    """
    textbittext long text(text)

    Args:
        bits: text (n,) text,text bits_per_value bit
        bits_per_value: textbittext (1-32)

    Returns:
        text long text,text
    """
    n = bits.numel()
    values_per_long = 64 // bits_per_value
    num_longs = (n + values_per_long - 1) // values_per_long
    mask = (1 << bits_per_value) - 1

    # textinputtext long text
    bits_long = bits.long() & mask

    # text num_longs * values_per_long
    padded_size = num_longs * values_per_long
    if n < padded_size:
        bits_padded = torch.zeros(padded_size, dtype=torch.long, device=bits.device)
        bits_padded[:n] = bits_long
    else:
        bits_padded = bits_long

    # reshape text (num_longs, values_per_long)
    bits_reshaped = bits_padded.reshape(num_longs, values_per_long)

    # createbittext: [0, bits_per_value, 2*bits_per_value, ...]
    shifts = torch.arange(values_per_long, dtype=torch.long, device=bits.device) * bits_per_value

    # text: text
    packed = (bits_reshaped << shifts).sum(dim=1)

    return packed


def unpack_longs_to_bits(packed: torch.Tensor, n: int, bits_per_value: int) -> torch.Tensor:
    """
    text long textbittext(text)

    Args:
        packed: text long text
        n: text
        bits_per_value: textbittext (1-32)

    Returns:
        text (n,) text
    """
    values_per_long = 64 // bits_per_value
    mask = (1 << bits_per_value) - 1
    num_longs = packed.numel()

    # createbittext: [0, bits_per_value, 2*bits_per_value, ...]
    shifts = torch.arange(values_per_long, dtype=torch.long, device=packed.device) * bits_per_value

    # text packed text (num_longs, 1) text
    packed_expanded = packed.unsqueeze(1)

    # text: text
    unpacked_2d = (packed_expanded >> shifts) & mask

    # text n text
    unpacked = unpacked_2d.flatten()[:n]

    return unpacked


def pack_2d_to_longs(data: torch.Tensor, bits_per_value: int) -> torch.Tensor:
    """text 2D datatext long"""
    flat = data.flatten()
    return pack_bits_to_longs(flat, bits_per_value)


def unpack_longs_to_2d(packed: torch.Tensor, batch: int, N: int, bits_per_value: int) -> torch.Tensor:
    """text long text 2D data"""
    total_values = batch * N
    flat = unpack_longs_to_bits(packed, total_values, bits_per_value)
    return flat.reshape(batch, N)


class DealerOTProtocolPacked(OTProtocol):
    """
    bittextoptimizationtext Dealer-assisted OT Protocol

    text long text,text crypten communicationtext.

    communicationtextoptimization:
    - 1-bit text: 64 text 1 text long (64x text)
    - 2-bit text: 32 text 1 text long (32x text)
    - 4-bit text: 16 text 1 text long (16x text)

    text:
    - textgeneratetext: text material text
    - text: textgeneratetext(text batch_size)

    optimization:text Generator,textgeneraterandomtextcreate
    """

    def __init__(self, material: dict = None, dynamic: bool = False, bitwidth: int = 64, radix_base: int = 4,
                 shared_seed: int = None):
        """
        text Dealer OT Protocol

        Args:
            material: textgeneratetext(textgeneratetext)
            dynamic: textgeneratetext
            bitwidth: comparisonbittext(text)
            radix_base: Radix text(text)
            shared_seed: text(text),text Dealer texttwo-party
        """
        self.dynamic = dynamic
        self.bitwidth = bitwidth
        self.radix_base = radix_base
        self.shared_seed = shared_seed

        # offlinetext(textgeneratetext)
        self.offline_time = 0.0

        if dynamic:
            # text:textgeneratetext
            self.material = None
            self.ot_cache = {}  # textgeneratetext OT text
            self.triple_cache = {}  # textgeneratetext triple text

            # optimization:text Generator
            if shared_seed is not None:
                self.shared_generator = torch.Generator()
                self.shared_generator.manual_seed(shared_seed)
                # text triple generatetext Generator(text)
                self.triple_generator = torch.Generator()
                self.triple_generator.manual_seed(shared_seed + 100000)
            else:
                self.shared_generator = None
                self.triple_generator = None
        else:
            self.material = material
            self.is_packed = material.get('packed', False) if material else False
            if self.is_packed:
                self._unpack_material()
            self.shared_generator = None
            self.triple_generator = None

        self.triple_idx = 0
        self.ot_idx = 0

    def _unpack_material(self):
        """text"""
        rank = comm.get().get_rank()

        # text OT text
        ot = self.material['ot']
        if rank == 0:
            # Sender: text messages
            num_ot = ot['num_ot']
            N = ot['N']
            msg_bits = ot['msg_bits']
            messages = unpack_longs_to_2d(
                ot['messages_packed'], num_ot, N, msg_bits
            )
            self.material['ot']['messages'] = messages
        else:
            # Receiver: text choices text selected
            num_ot = ot['num_ot']
            log_N = ot['log_N']
            msg_bits = ot['msg_bits']
            choices = unpack_longs_to_bits(ot['choices_packed'], num_ot, log_N)
            selected = unpack_longs_to_bits(ot['selected_packed'], num_ot, msg_bits)
            self.material['ot']['choices'] = choices
            self.material['ot']['selected'] = selected

        # text AND triples
        triples = self.material['triples']
        num_triples = triples['num_triples']
        a = unpack_longs_to_bits(triples['a_packed'], num_triples, 1)
        b = unpack_longs_to_bits(triples['b_packed'], num_triples, 1)
        c = unpack_longs_to_bits(triples['c_packed'], num_triples, 1)
        self.material['triples']['a'] = a
        self.material['triples']['b'] = b
        self.material['triples']['c'] = c

        # text B2A text (text)
        if 'b2a' in self.material:
            b2a = self.material['b2a']
            batch_size = b2a['batch_size']
            rB = unpack_longs_to_bits(b2a['rB_packed'], batch_size, 1)
            self.material['b2a']['rB'] = rB

    def reset_indices(self):
        """resettext Generator text"""
        self.triple_idx = 0
        self.ot_idx = 0
        self.offline_time = 0.0
        if self.dynamic:
            self.ot_cache.clear()
            self.triple_cache.clear()
            # reset Generator text
            if self.shared_seed is not None:
                self.shared_generator = torch.Generator()
                self.shared_generator.manual_seed(self.shared_seed)
                self.triple_generator = torch.Generator()
                self.triple_generator.manual_seed(self.shared_seed + 100000)

    def _generate_ot_material_dynamic(self, batch_size: int, N: int, msg_bits: int):
        """
        textgenerate OT text(textsynchronizegeneratetextrandomtext)

        optimization:text Generator,textcreate
        """
        start_time = time.time()

        rank = comm.get().get_rank()
        msg_mask = (1 << msg_bits) - 1

        # optimization:text Generator
        if self.shared_generator is not None:
            gen = self.shared_generator
        else:
            # text(text)
            seed = 42 + batch_size + N * 1000 + self.ot_idx
            gen = torch.Generator()
            gen.manual_seed(seed)

        # generatetextrandom messages text choices
        messages = torch.randint(0, msg_mask + 1, (batch_size, N), dtype=torch.long, generator=gen)
        choices = torch.randint(0, N, (batch_size,), dtype=torch.long, generator=gen)

        # compute selected
        selected = torch.zeros(batch_size, dtype=torch.long)
        batch_indices = torch.arange(batch_size)
        selected = messages[batch_indices, choices]

        self.offline_time += time.time() - start_time

        if rank == 0:
            return {'messages': messages}
        else:
            return {'choices': choices, 'selected': selected}

    def _generate_triple_material_dynamic(self, batch_size: int):
        """
        textgenerate AND triple text

        optimization:text Generator,textcreate
        """
        start_time = time.time()

        rank = comm.get().get_rank()

        # optimization:text triple Generator
        if self.triple_generator is not None:
            gen = self.triple_generator
        else:
            # text(text)
            seed = 12345 + batch_size + self.triple_idx
            gen = torch.Generator()
            gen.manual_seed(seed)

        # generatetext a, b, c
        a = torch.randint(0, 2, (batch_size,), dtype=torch.long, generator=gen)
        b = torch.randint(0, 2, (batch_size,), dtype=torch.long, generator=gen)
        c = a & b

        # generateshare
        a0 = torch.randint(0, 2, (batch_size,), dtype=torch.long, generator=gen)
        a1 = a ^ a0
        b0 = torch.randint(0, 2, (batch_size,), dtype=torch.long, generator=gen)
        b1 = b ^ b0
        c0 = torch.randint(0, 2, (batch_size,), dtype=torch.long, generator=gen)
        c1 = c ^ c0

        self.offline_time += time.time() - start_time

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
        if is_sender:
            sender_batch = sender_messages.unsqueeze(0)
            result = self.batch_one_out_of_n_ot(sender_batch, None, N, msg_bits, True)
            return result[0]
        else:
            receiver_batch = torch.tensor([receiver_choice], dtype=torch.long)
            result = self.batch_one_out_of_n_ot(None, receiver_batch, N, msg_bits, False)
            return result[0]

    def batch_one_out_of_n_ot(
        self,
        sender_messages: torch.Tensor,
        receiver_choices: torch.Tensor,
        N: int,
        msg_bits: int,
        is_sender: bool
    ) -> torch.Tensor:
        """text 1-out-of-N OT (bittextoptimization,textgenerate)"""
        rank = comm.get().get_rank()
        world_size = comm.get().get_world_size()

        if world_size < 2:
            if is_sender and sender_messages is not None:
                batch_size = sender_messages.shape[0]
                return torch.zeros(batch_size, dtype=torch.uint8)
            return torch.zeros(1, dtype=torch.uint8)

        mask = (1 << msg_bits) - 1
        log_N = int(math.log2(N))  # bits needed for choice

        if is_sender:
            # P0 (Sender)
            batch_size = sender_messages.shape[0]

            # text:textgenerate OT text
            if self.dynamic:
                ot_material = self._generate_ot_material_dynamic(batch_size, N, msg_bits)
                random_msgs = ot_material['messages']
            else:
                random_msgs = self.material['ot']['messages'][self.ot_idx:self.ot_idx + batch_size]

            # text delta (log_N bits per value)
            values_per_long = 64 // log_N
            num_delta_longs = (batch_size + values_per_long - 1) // values_per_long
            delta_packed = torch.zeros(num_delta_longs, dtype=torch.long)
            delta_packed = comm.get().recv(delta_packed, src=1)
            delta = unpack_longs_to_bits(delta_packed, batch_size, log_N)

            # text(text)
            # createtext: indices[i, j] = (j + delta[i]) % N
            j_indices = torch.arange(N, dtype=torch.long, device=sender_messages.device)
            # delta: (batch_size,) -> (batch_size, 1)
            delta_expanded = delta.unsqueeze(1)
            # real_indices: (batch_size, N)
            real_indices = (j_indices + delta_expanded) % N

            # text gather text sender_messages
            # sender_messages: (batch_size, N), real_indices: (batch_size, N)
            reordered = torch.gather(sender_messages.long(), 1, real_indices)

            # XOR text
            masked = (reordered ^ random_msgs.long()) & mask

            # text (msg_bits per value)
            masked_packed = pack_2d_to_longs(masked, msg_bits)
            comm.get().send(masked_packed.contiguous(), dst=1)

            self.ot_idx += batch_size
            return torch.zeros(batch_size, dtype=torch.uint8)

        else:
            # P1 (Receiver)
            batch_size = receiver_choices.shape[0]

            # text:textgenerate OT text
            if self.dynamic:
                ot_material = self._generate_ot_material_dynamic(batch_size, N, msg_bits)
                random_choices = ot_material['choices']
                random_selected = ot_material['selected']
            else:
                random_choices = self.material['ot']['choices'][self.ot_idx:self.ot_idx + batch_size]
                random_selected = self.material['ot']['selected'][self.ot_idx:self.ot_idx + batch_size]

            # text delta
            delta = ((receiver_choices - random_choices) % N).long()
            delta_packed = pack_bits_to_longs(delta, log_N)
            comm.get().send(delta_packed.contiguous(), dst=0)

            # text masked
            num_masked_longs = (batch_size * N * msg_bits + 63) // 64
            masked_packed = torch.zeros(num_masked_longs, dtype=torch.long)
            masked_packed = comm.get().recv(masked_packed, src=0)
            masked = unpack_longs_to_2d(masked_packed, batch_size, N, msg_bits)

            # text(text)
            # random_choices: (batch_size,) text
            # text gather text masked textbittext
            batch_indices = torch.arange(batch_size, dtype=torch.long, device=masked.device)
            selected_masked = masked[batch_indices, random_choices.long()]

            # XOR text
            results = ((selected_masked ^ random_selected.long()) & mask).to(torch.uint8)

            self.ot_idx += batch_size
            return results

    def bit_and(
        self,
        x_share: torch.Tensor,
        y_share: torch.Tensor,
        bitwidth: int = 1
    ) -> torch.Tensor:
        x_batch = x_share.unsqueeze(0) if x_share.dim() == 0 else x_share.unsqueeze(0)
        y_batch = y_share.unsqueeze(0) if y_share.dim() == 0 else y_share.unsqueeze(0)
        result = self.batch_bit_and(x_batch, y_batch, bitwidth)
        return result.squeeze(0)

    def batch_bit_and(
        self,
        x_shares: torch.Tensor,
        y_shares: torch.Tensor,
        bitwidth: int = 1
    ) -> torch.Tensor:
        """text AND (bittextoptimization,textgenerate)"""
        rank = comm.get().get_rank()
        world_size = comm.get().get_world_size()
        mask = (1 << bitwidth) - 1

        original_shape = x_shares.shape
        x_flat = x_shares.flatten().long()
        y_flat = y_shares.flatten().long()
        batch_size = x_flat.numel()

        if world_size < 2:
            return ((x_flat & y_flat) & mask).reshape(original_shape).to(x_shares.dtype)

        # text Beaver Triple(text)
        if self.dynamic:
            triples = self._generate_triple_material_dynamic(batch_size)
            a = triples['a']
            b = triples['b']
            c = triples['c']
        else:
            triples = self.material['triples']
            start_idx = self.triple_idx
            end_idx = min(start_idx + batch_size, triples['a'].numel())
            available = end_idx - start_idx

            a = triples['a'][start_idx:end_idx].clone()
            b = triples['b'][start_idx:end_idx].clone()
            c = triples['c'][start_idx:end_idx].clone()

            if available < batch_size:
                if available > 0:
                    repeats = (batch_size + available - 1) // available + 1
                    a = a.repeat(repeats)[:batch_size]
                    b = b.repeat(repeats)[:batch_size]
                    c = c.repeat(repeats)[:batch_size]
                else:
                    return torch.zeros(original_shape, dtype=x_shares.dtype)

        # compute d, e
        d_local = (x_flat ^ a) & mask
        e_local = (y_flat ^ b) & mask

        # text d, e text long
        de_local = torch.cat([d_local, e_local])
        de_packed = pack_bits_to_longs(de_local, bitwidth)

        # all_gather textdata (long text,text crypten)
        de_all_packed = comm.get().all_gather(de_packed)

        # text
        de_0 = unpack_longs_to_bits(de_all_packed[0], batch_size * 2, bitwidth)
        de_1 = unpack_longs_to_bits(de_all_packed[1], batch_size * 2, bitwidth)

        d_0, e_0 = de_0[:batch_size], de_0[batch_size:]
        d_1, e_1 = de_1[:batch_size], de_1[batch_size:]

        # XOR gottext d, e
        d = (d_0 ^ d_1) & mask
        e = (e_0 ^ e_1) & mask

        # computeresult
        if rank == 0:
            z = ((d & e) ^ (d & b) ^ (e & a) ^ c) & mask
        else:
            z = ((d & b) ^ (e & a) ^ c) & mask

        self.triple_idx += batch_size
        return z.reshape(original_shape).to(x_shares.dtype)


# Dealer text dealer.py text
from .dealer import Dealer


def register_dealer_ot_packed(bitwidth: int = 64, radix_base: int = 4, batch_size: int = 1):
    """textbittextoptimizationtext Dealer OT protocol"""
    rank = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    p0_material, p1_material = Dealer.generate_for_millionaire(bitwidth, radix_base, batch_size)

    if world_size < 2:
        material = p0_material
    else:
        material = p0_material if rank == 0 else p1_material

    protocol = DealerOTProtocolPacked(material)
    register_ot_protocol(protocol)

    return protocol
