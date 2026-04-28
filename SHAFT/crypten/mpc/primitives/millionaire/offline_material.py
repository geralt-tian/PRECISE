#!/usr/bin/env python3

"""
offlinetextgeneratemodule

text OT text Beaver Triple textgeneratetext,onlinestagetextload,
textrandom generationtext(3.3seconds -> 0).
"""

import os
import torch
import time
from typing import Tuple, Optional
from pathlib import Path


class OfflineMaterialGenerator:
    """offlinetextgeneratetext"""

    def __init__(self, bitwidth: int = 64, radix_base: int = 4, seed: int = 42):
        self.bitwidth = bitwidth
        self.radix_base = radix_base
        self.seed = seed

        # computeparameters
        self.num_digits = (bitwidth + radix_base - 1) // radix_base
        self.N = 1 << radix_base  # 2^radix_base
        self.msg_bits = 2  # cmp_bit + eq_bit

    def generate_ot_material(self, batch_size: int, generator: torch.Generator) -> dict:
        """
        generate OT text

        Args:
            batch_size: text
            generator: random generationtext

        Returns:
            dict: includestext
        """
        total_ots = self.num_digits * batch_size
        msg_mask = (1 << self.msg_bits) - 1

        # generaterandomtext
        messages = torch.randint(0, msg_mask + 1, (total_ots, self.N),
                                dtype=torch.long, generator=generator)
        choices = torch.randint(0, self.N, (total_ots,),
                               dtype=torch.long, generator=generator)

        # compute selected
        batch_indices = torch.arange(total_ots)
        selected = messages[batch_indices, choices]

        return {
            'messages': messages,  # P0 text
            'choices': choices,    # P1 text
            'selected': selected,  # P1 text
            'total_ots': total_ots,
            'N': self.N,
            'msg_bits': self.msg_bits
        }

    def generate_triple_material(self, batch_size: int, generator: torch.Generator) -> dict:
        """
        generate Beaver Triple text

        AND text batch_size × num_rounds text triple
        num_rounds = log2(num_digits)
        text 2 text AND(MUX text EQ)
        """
        import math
        num_rounds = int(math.ceil(math.log2(self.num_digits)))

        # estimatetext triple text(text)
        # text: batch_size × 2 (MUX AND + EQ AND)
        total_triples = batch_size * num_rounds * 2 + batch_size  # text

        # generatetext a, b, c
        a = torch.randint(0, 2, (total_triples,), dtype=torch.long, generator=generator)
        b = torch.randint(0, 2, (total_triples,), dtype=torch.long, generator=generator)
        c = a & b

        # generateshare
        a0 = torch.randint(0, 2, (total_triples,), dtype=torch.long, generator=generator)
        a1 = a ^ a0
        b0 = torch.randint(0, 2, (total_triples,), dtype=torch.long, generator=generator)
        b1 = b ^ b0
        c0 = torch.randint(0, 2, (total_triples,), dtype=torch.long, generator=generator)
        c1 = c ^ c0

        return {
            'a0': a0, 'b0': b0, 'c0': c0,  # P0 text
            'a1': a1, 'b1': b1, 'c1': c1,  # P1 text
            'total_triples': total_triples
        }

    def generate_and_save(self, batch_size: int, output_dir: str = "/tmp/mpc_material"):
        """
        generatetextsavetext

        Args:
            batch_size: text(text 2008800)
            output_dir: outputtext
        """
        os.makedirs(output_dir, exist_ok=True)

        generator = torch.Generator()
        generator.manual_seed(self.seed)

        print(f"generateofflinetext...")
        print(f"  text: {batch_size:,}")
        print(f"  num_digits: {self.num_digits}")
        print(f"  OT text N: {self.N}")

        start = time.time()

        # generate OT text
        ot_material = self.generate_ot_material(batch_size, generator)
        ot_time = time.time() - start
        print(f"  OT textgenerate: {ot_time:.2f}s")

        # generate Triple text
        start = time.time()
        triple_material = self.generate_triple_material(batch_size, generator)
        triple_time = time.time() - start
        print(f"  Triple textgenerate: {triple_time:.2f}s")

        # save P0 text
        p0_material = {
            'ot_messages': ot_material['messages'],
            'triple_a': triple_material['a0'],
            'triple_b': triple_material['b0'],
            'triple_c': triple_material['c0'],
            'batch_size': batch_size,
            'total_ots': ot_material['total_ots'],
            'total_triples': triple_material['total_triples'],
            'N': self.N,
            'msg_bits': self.msg_bits,
            'num_digits': self.num_digits
        }

        # save P1 text
        p1_material = {
            'ot_choices': ot_material['choices'],
            'ot_selected': ot_material['selected'],
            'triple_a': triple_material['a1'],
            'triple_b': triple_material['b1'],
            'triple_c': triple_material['c1'],
            'batch_size': batch_size,
            'total_ots': ot_material['total_ots'],
            'total_triples': triple_material['total_triples'],
            'N': self.N,
            'msg_bits': self.msg_bits,
            'num_digits': self.num_digits
        }

        # savetext
        p0_path = os.path.join(output_dir, f"material_p0_{batch_size}.pt")
        p1_path = os.path.join(output_dir, f"material_p1_{batch_size}.pt")

        start = time.time()
        torch.save(p0_material, p0_path)
        torch.save(p1_material, p1_path)
        save_time = time.time() - start

        # computetext
        p0_size = os.path.getsize(p0_path) / 1024 / 1024
        p1_size = os.path.getsize(p1_path) / 1024 / 1024

        print(f"  savetext: {save_time:.2f}s")
        print(f"  P0 text: {p0_path} ({p0_size:.1f} MB)")
        print(f"  P1 text: {p1_path} ({p1_size:.1f} MB)")

        return p0_path, p1_path


class OfflineMaterialLoader:
    """offlinetextloadtext"""

    def __init__(self, material_path: str):
        """
        loadtextgeneratetext

        Args:
            material_path: text
        """
        start = time.time()
        self.material = torch.load(material_path)
        self.load_time = time.time() - start

        self.ot_idx = 0
        self.triple_idx = 0

    def get_ot_material(self, batch_size: int, is_sender: bool):
        """text OT text"""
        start_idx = self.ot_idx
        end_idx = start_idx + batch_size

        if is_sender:
            messages = self.material['ot_messages'][start_idx:end_idx]
            self.ot_idx = end_idx
            return {'messages': messages}
        else:
            choices = self.material['ot_choices'][start_idx:end_idx]
            selected = self.material['ot_selected'][start_idx:end_idx]
            self.ot_idx = end_idx
            return {'choices': choices, 'selected': selected}

    def get_triple_material(self, batch_size: int):
        """text Triple text"""
        start_idx = self.triple_idx
        end_idx = start_idx + batch_size

        a = self.material['triple_a'][start_idx:end_idx]
        b = self.material['triple_b'][start_idx:end_idx]
        c = self.material['triple_c'][start_idx:end_idx]

        self.triple_idx = end_idx
        return {'a': a, 'b': b, 'c': c}

    def reset(self):
        """resettext"""
        self.ot_idx = 0
        self.triple_idx = 0


# textloadtext
_material_loader: Optional[OfflineMaterialLoader] = None


def load_offline_material(rank: int, batch_size: int, material_dir: str = "/tmp/mpc_material"):
    """
    loadofflinetext

    Args:
        rank: text rank (0 text 1)
        batch_size: text
        material_dir: text
    """
    global _material_loader

    suffix = "p0" if rank == 0 else "p1"
    path = os.path.join(material_dir, f"material_{suffix}_{batch_size}.pt")

    if not os.path.exists(path):
        raise FileNotFoundError(f"offlinetext: {path}\ntextrun generate_offline_material()")

    _material_loader = OfflineMaterialLoader(path)
    return _material_loader


def get_material_loader() -> Optional[OfflineMaterialLoader]:
    """textloadtext"""
    return _material_loader


def generate_offline_material(batch_size: int, output_dir: str = "/tmp/mpc_material",
                              bitwidth: int = 64, radix_base: int = 4):
    """
    generateofflinetextfunction

    Args:
        batch_size: text
        output_dir: outputtext
        bitwidth: bittext
        radix_base: text
    """
    generator = OfflineMaterialGenerator(bitwidth, radix_base)
    return generator.generate_and_save(batch_size, output_dir)


if __name__ == "__main__":
    # text 10044×200 textgenerateofflinetext
    batch_size = 10044 * 200
    generate_offline_material(batch_size)
