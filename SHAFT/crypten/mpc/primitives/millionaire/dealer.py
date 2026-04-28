#!/usr/bin/env python3

"""
Dealer - textcomputetextgeneratetext

text Dealer generatetextcomputetext:
1. Millionaire comparisonprotocol (OT + AND triples)
2. B2A text (rA, rB text)
3. text Beaver Triples

text,text:
1. text
2. offlinestagetext MPC generate
3. text HSM/TEE generate
"""

import torch
import math
from typing import Tuple


class Dealer:
    """
    text Dealer:generatetextcomputetext
    """

    @staticmethod
    def generate_beaver_triples(num_triples: int, bitwidth: int = 1) -> Tuple[dict, dict]:
        """
        generate Beaver Triples

        Args:
            num_triples: text triple text
            bitwidth: textbittext (text 1 for AND)

        Returns:
            (p0_material, p1_material): text
        """
        mask = (1 << bitwidth) - 1

        a = torch.randint(0, mask + 1, (num_triples,), dtype=torch.long)
        b = torch.randint(0, mask + 1, (num_triples,), dtype=torch.long)
        c = (a & b) & mask

        a0 = torch.randint(0, mask + 1, (num_triples,), dtype=torch.long)
        a1 = (a ^ a0) & mask

        b0 = torch.randint(0, mask + 1, (num_triples,), dtype=torch.long)
        b1 = (b ^ b0) & mask

        c0 = torch.randint(0, mask + 1, (num_triples,), dtype=torch.long)
        c1 = (c ^ c0) & mask

        p0_material = {'a': a0, 'b': b0, 'c': c0}
        p1_material = {'a': a1, 'b': b1, 'c': c1}

        return p0_material, p1_material

    @staticmethod
    def generate_random_ot(num_ot: int, N: int, msg_bits: int) -> Tuple[dict, dict]:
        """
        generate Random 1-out-of-N OT text

        Args:
            num_ot: OT text
            N: text OT text (2^radix_base)
            msg_bits: textbittext

        Returns:
            (sender_material, receiver_material)
        """
        mask = (1 << msg_bits) - 1

        messages = torch.randint(0, mask + 1, (num_ot, N), dtype=torch.long)
        choices = torch.randint(0, N, (num_ot,), dtype=torch.long)

        # text:text Python text
        batch_indices = torch.arange(num_ot, dtype=torch.long)
        selected = messages[batch_indices, choices]

        sender_material = {'messages': messages}
        receiver_material = {'choices': choices, 'selected': selected}

        return sender_material, receiver_material

    @staticmethod
    def generate_b2a_material(batch_size: int) -> Tuple[dict, dict]:
        """
        generate B2A (Binary to Arithmetic) text

        Args:
            batch_size: text B2A text

        Returns:
            (p0_material, p1_material)
        """
        r = torch.randint(0, 2, (batch_size,), dtype=torch.long)

        rA0 = torch.randint(-(1 << 62), (1 << 62), (batch_size,), dtype=torch.long)
        rA1 = r - rA0

        rB0 = torch.randint(0, 2, (batch_size,), dtype=torch.long)
        rB1 = r ^ rB0

        p0_material = {'rA': rA0, 'rB': rB0}
        p1_material = {'rA': rA1, 'rB': rB1}

        return p0_material, p1_material

    @staticmethod
    def generate_mul_triples(num_triples: int) -> Tuple[dict, dict]:
        """
        generatetext Beaver Triples (text)

        Args:
            num_triples: text triple text

        Returns:
            (p0_material, p1_material)
        """
        a = torch.randint(-(1 << 62), (1 << 62), (num_triples,), dtype=torch.long)
        b = torch.randint(-(1 << 62), (1 << 62), (num_triples,), dtype=torch.long)
        c = a * b

        a0 = torch.randint(-(1 << 62), (1 << 62), (num_triples,), dtype=torch.long)
        a1 = a - a0

        b0 = torch.randint(-(1 << 62), (1 << 62), (num_triples,), dtype=torch.long)
        b1 = b - b0

        c0 = torch.randint(-(1 << 62), (1 << 62), (num_triples,), dtype=torch.long)
        c1 = c - c0

        p0_material = {'a': a0, 'b': b0, 'c': c0}
        p1_material = {'a': a1, 'b': b1, 'c': c1}

        return p0_material, p1_material

    @staticmethod
    def generate_for_millionaire(bitwidth: int, radix_base: int, batch_size: int = 1):
        """
        text Millionaire comparisongeneratetextcomputetext

        Args:
            bitwidth: comparisonbittext
            radix_base: Radix text
            batch_size: textcomparisontext

        Returns:
            (p0_material, p1_material)
        """
        num_digits = math.ceil((bitwidth - 1) / radix_base)
        N = 1 << radix_base

        num_and_per_compare = 2 * num_digits - 2
        num_triples = num_and_per_compare * batch_size
        num_ot = num_digits * batch_size

        p0_triples, p1_triples = Dealer.generate_beaver_triples(num_triples, bitwidth=1)
        sender_ot, receiver_ot = Dealer.generate_random_ot(num_ot, N, msg_bits=2)

        p0_material = {
            'triples': p0_triples,
            'ot': sender_ot,
            'num_digits': num_digits,
            'N': N,
            'batch_size': batch_size
        }

        p1_material = {
            'triples': p1_triples,
            'ot': receiver_ot,
            'num_digits': num_digits,
            'N': N,
            'batch_size': batch_size
        }

        return p0_material, p1_material

    @staticmethod
    def generate_for_relu(bitwidth: int, radix_base: int, batch_size: int = 1):
        """
        text ReLU textgeneratetextcomputetext(text B2A text)

        Args:
            bitwidth: comparisonbittext
            radix_base: Radix text
            batch_size: text ReLU text

        Returns:
            (p0_material, p1_material)
        """
        p0_msb, p1_msb = Dealer.generate_for_millionaire(bitwidth, radix_base, batch_size)
        p0_b2a, p1_b2a = Dealer.generate_b2a_material(batch_size)
        p0_mul, p1_mul = Dealer.generate_mul_triples(batch_size)

        p0_material = {**p0_msb, 'b2a': p0_b2a, 'mul': p0_mul}
        p1_material = {**p1_msb, 'b2a': p1_b2a, 'mul': p1_mul}

        return p0_material, p1_material

    @staticmethod
    def _pack_bits(bits: torch.Tensor, bits_per_value: int) -> torch.Tensor:
        """textbittext long text"""
        n = bits.numel()
        values_per_long = 64 // bits_per_value
        num_longs = (n + values_per_long - 1) // values_per_long
        mask = (1 << bits_per_value) - 1

        bits_long = bits.long() & mask

        padded_size = num_longs * values_per_long
        if n < padded_size:
            bits_padded = torch.zeros(padded_size, dtype=torch.long)
            bits_padded[:n] = bits_long
        else:
            bits_padded = bits_long

        bits_reshaped = bits_padded.reshape(num_longs, values_per_long)
        shifts = torch.arange(values_per_long, dtype=torch.long) * bits_per_value
        packed = (bits_reshaped << shifts).sum(dim=1)

        return packed

    @staticmethod
    def _unpack_bits(packed: torch.Tensor, n: int, bits_per_value: int) -> torch.Tensor:
        """text long textbittext"""
        values_per_long = 64 // bits_per_value
        mask = (1 << bits_per_value) - 1

        shifts = torch.arange(values_per_long, dtype=torch.long) * bits_per_value
        packed_expanded = packed.unsqueeze(1)
        unpacked_2d = (packed_expanded >> shifts) & mask
        unpacked = unpacked_2d.flatten()[:n]

        return unpacked

    @staticmethod
    def generate_for_relu_packed(bitwidth: int, radix_base: int, batch_size: int = 1):
        """
        text ReLU generatebittextcomputetext

        text:
        - OT messages: 2-bit values, 32 per long (32x text)
        - OT choices: log2(N)-bit values
        - OT selected: 2-bit values
        - AND triples (a, b, c): 1-bit values, 64 per long (64x text)
        - B2A rB: 1-bit values, 64 per long (64x text)
        - B2A rA: 64-bit values (text)
        - Mul triples: 64-bit values (text)

        Args:
            bitwidth: comparisonbittext
            radix_base: Radix text
            batch_size: text ReLU text

        Returns:
            (p0_material, p1_material) text
        """
        num_digits = math.ceil((bitwidth - 1) / radix_base)
        N = 1 << radix_base
        log_N = radix_base

        num_and_per_compare = 2 * num_digits - 2
        num_triples = num_and_per_compare * batch_size
        num_ot = num_digits * batch_size

        # OT text
        msg_bits = 2
        msg_mask = (1 << msg_bits) - 1

        messages = torch.randint(0, msg_mask + 1, (num_ot, N), dtype=torch.long)
        choices = torch.randint(0, N, (num_ot,), dtype=torch.long)

        # text:text Python text
        batch_indices = torch.arange(num_ot, dtype=torch.long)
        selected = messages[batch_indices, choices]

        messages_packed = Dealer._pack_bits(messages.flatten(), msg_bits)
        choices_packed = Dealer._pack_bits(choices, log_N)
        selected_packed = Dealer._pack_bits(selected, msg_bits)

        # AND Triples
        a = torch.randint(0, 2, (num_triples,), dtype=torch.long)
        b = torch.randint(0, 2, (num_triples,), dtype=torch.long)
        c = a & b

        a0 = torch.randint(0, 2, (num_triples,), dtype=torch.long)
        a1 = a ^ a0
        b0 = torch.randint(0, 2, (num_triples,), dtype=torch.long)
        b1 = b ^ b0
        c0 = torch.randint(0, 2, (num_triples,), dtype=torch.long)
        c1 = c ^ c0

        triples_a0_packed = Dealer._pack_bits(a0, 1)
        triples_a1_packed = Dealer._pack_bits(a1, 1)
        triples_b0_packed = Dealer._pack_bits(b0, 1)
        triples_b1_packed = Dealer._pack_bits(b1, 1)
        triples_c0_packed = Dealer._pack_bits(c0, 1)
        triples_c1_packed = Dealer._pack_bits(c1, 1)

        # B2A text
        r = torch.randint(0, 2, (batch_size,), dtype=torch.long)
        rA0 = torch.randint(-(1 << 62), (1 << 62), (batch_size,), dtype=torch.long)
        rA1 = r - rA0
        rB0 = torch.randint(0, 2, (batch_size,), dtype=torch.long)
        rB1 = r ^ rB0

        rB0_packed = Dealer._pack_bits(rB0, 1)
        rB1_packed = Dealer._pack_bits(rB1, 1)

        # text Triples
        mul_a = torch.randint(-(1 << 62), (1 << 62), (batch_size,), dtype=torch.long)
        mul_b = torch.randint(-(1 << 62), (1 << 62), (batch_size,), dtype=torch.long)
        mul_c = mul_a * mul_b

        mul_a0 = torch.randint(-(1 << 62), (1 << 62), (batch_size,), dtype=torch.long)
        mul_a1 = mul_a - mul_a0
        mul_b0 = torch.randint(-(1 << 62), (1 << 62), (batch_size,), dtype=torch.long)
        mul_b1 = mul_b - mul_b0
        mul_c0 = torch.randint(-(1 << 62), (1 << 62), (batch_size,), dtype=torch.long)
        mul_c1 = mul_c - mul_c0

        # text
        p0_material = {
            'ot': {
                'messages_packed': messages_packed,
                'num_ot': num_ot,
                'N': N,
                'msg_bits': msg_bits,
            },
            'triples': {
                'a_packed': triples_a0_packed,
                'b_packed': triples_b0_packed,
                'c_packed': triples_c0_packed,
                'num_triples': num_triples,
            },
            'b2a': {
                'rA': rA0,
                'rB_packed': rB0_packed,
                'batch_size': batch_size,
            },
            'mul': {
                'a': mul_a0,
                'b': mul_b0,
                'c': mul_c0,
            },
            'num_digits': num_digits,
            'N': N,
            'batch_size': batch_size,
            'packed': True,
        }

        p1_material = {
            'ot': {
                'choices_packed': choices_packed,
                'selected_packed': selected_packed,
                'num_ot': num_ot,
                'N': N,
                'msg_bits': msg_bits,
                'log_N': log_N,
            },
            'triples': {
                'a_packed': triples_a1_packed,
                'b_packed': triples_b1_packed,
                'c_packed': triples_c1_packed,
                'num_triples': num_triples,
            },
            'b2a': {
                'rA': rA1,
                'rB_packed': rB1_packed,
                'batch_size': batch_size,
            },
            'mul': {
                'a': mul_a1,
                'b': mul_b1,
                'c': mul_c1,
            },
            'num_digits': num_digits,
            'N': N,
            'batch_size': batch_size,
            'packed': True,
        }

        return p0_material, p1_material
