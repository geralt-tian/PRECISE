#!/usr/bin/env python3

"""
Dealer Provider for CrypTen

text TupleProvider,text Dealer textgeneratetext B2A text.
textonlinegeneratetext,textcomputetext.

text:
    from .dealer_provider import DealerProvider, set_dealer_provider

    # text setup_dealer_relu text
    set_dealer_provider(material)

    # text CrypTen text B2A textgeneratetext
"""

import torch
import crypten
import crypten.communicator as comm
from crypten.mpc.provider.provider import TupleProvider
from crypten.mpc.primitives import ArithmeticSharedTensor, BinarySharedTensor
from crypten.common.rng import generate_random_ring_element


class DealerProvider(TupleProvider):
    """
    text Dealer textgeneratetext Provider

    text CrypTen text TFP provider,text B2A textgeneratetext.
    """

    NAME = "Dealer"

    def __init__(self, material: dict):
        """
        Args:
            material: Dealer textcomputetext,includes:
                - 'b2a': {'rA': tensor, 'rB_packed': tensor, 'batch_size': int}
                - 'mul': {'a': tensor, 'b': tensor, 'c': tensor}
        """
        super().__init__()
        self.material = material
        self.b2a_idx = 0
        self.mul_idx = 0

        # text B2A text
        if 'b2a' in material:
            b2a = material['b2a']
            self.rA = b2a['rA']
            batch_size = b2a['batch_size']
            if 'rB_packed' in b2a:
                # text rB
                self.rB = self._unpack_bits(b2a['rB_packed'], batch_size, 1)
            else:
                self.rB = b2a.get('rB', None)
        else:
            self.rA = None
            self.rB = None

        # text
        if 'mul' in material:
            self.mul_a = material['mul']['a']
            self.mul_b = material['mul']['b']
            self.mul_c = material['mul']['c']
        else:
            self.mul_a = None
            self.mul_b = None
            self.mul_c = None

    def _unpack_bits(self, packed: torch.Tensor, n: int, bits_per_value: int) -> torch.Tensor:
        """text long textbittext"""
        values_per_long = 64 // bits_per_value
        mask = (1 << bits_per_value) - 1

        shifts = torch.arange(values_per_long, dtype=torch.long, device=packed.device)
        shifts = shifts * bits_per_value

        packed_expanded = packed.unsqueeze(1)
        unpacked_2d = (packed_expanded >> shifts) & mask
        unpacked = unpacked_2d.flatten()[:n]

        return unpacked

    def reset_indices(self):
        """resettext(textcompute)"""
        self.b2a_idx = 0
        self.mul_idx = 0

    def B2A_rng(self, size, device=None):
        """
        returntextgeneratetext B2A text

        Returns:
            rA: ArithmeticSharedTensor (precision=0)
            rB: BinarySharedTensor
        """
        if self.rA is None or self.rB is None:
            # textonlinegenerate
            return self._fallback_B2A_rng(size, device)

        numel = torch.Size(size).numel()
        start_idx = self.b2a_idx
        end_idx = start_idx + numel

        if end_idx > self.rA.numel():
            # text,text
            return self._fallback_B2A_rng(size, device)

        # textgeneratetext
        rA_slice = self.rA[start_idx:end_idx].reshape(size)
        rB_slice = self.rB[start_idx:end_idx].reshape(size)

        if device is not None:
            rA_slice = rA_slice.to(device)
            rB_slice = rB_slice.to(device)

        self.b2a_idx = end_idx

        # text CrypTen text
        rA = ArithmeticSharedTensor.from_shares(rA_slice, precision=0)
        rB = BinarySharedTensor.from_shares(rB_slice)

        return rA, rB

    def _fallback_B2A_rng(self, size, device=None):
        """text:onlinegenerate B2A text(text TFP text)"""
        from crypten.common.rng import generate_kbit_random_tensor

        r = generate_kbit_random_tensor(size, bitlength=1, device=device)
        rA = ArithmeticSharedTensor(r, precision=0, src=0)
        rB = BinarySharedTensor(r, src=0)

        return rA, rB

    def generate_additive_triple(self, size0, size1, op, device=None, *args, **kwargs):
        """
        generatetext

        text 'mul' textgeneratetext,text Dealer text.
        textonlinegenerate.
        """
        if op == 'mul' and self.mul_a is not None:
            numel = torch.Size(size0).numel()
            start_idx = self.mul_idx
            end_idx = start_idx + numel

            if end_idx <= self.mul_a.numel():
                # textgeneratetext
                a_slice = self.mul_a[start_idx:end_idx].reshape(size0)
                b_slice = self.mul_b[start_idx:end_idx].reshape(size1)
                c_slice = self.mul_c[start_idx:end_idx].reshape(size0)

                if device is not None:
                    a_slice = a_slice.to(device)
                    b_slice = b_slice.to(device)
                    c_slice = c_slice.to(device)

                self.mul_idx = end_idx

                a = ArithmeticSharedTensor.from_shares(a_slice, precision=0)
                b = ArithmeticSharedTensor.from_shares(b_slice, precision=0)
                c = ArithmeticSharedTensor.from_shares(c_slice, precision=0)

                return a, b, c

        # textonlinegenerate
        return self._fallback_generate_additive_triple(size0, size1, op, device, *args, **kwargs)

    def _fallback_generate_additive_triple(self, size0, size1, op, device=None, *args, **kwargs):
        """text:onlinegeneratetext(text TFP text)"""
        a = generate_random_ring_element(size0, device=device)
        b = generate_random_ring_element(size1, device=device)
        c = getattr(torch, op)(a, b, *args, **kwargs)

        a = ArithmeticSharedTensor(a, precision=0, src=0)
        b = ArithmeticSharedTensor(b, precision=0, src=0)
        c = ArithmeticSharedTensor(c, precision=0, src=0)

        return a, b, c

    # text - textonlinegenerate

    def square(self, size, device=None):
        """generate square double"""
        from crypten.common.util import torch_stack

        r = generate_random_ring_element(size, device=device)
        r2 = r.mul(r)

        stacked = torch_stack([r, r2])
        stacked = ArithmeticSharedTensor(stacked, precision=0, src=0)
        return stacked[0], stacked[1]

    def generate_binary_triple(self, size0, size1, device=None):
        """generate XOR text"""
        from crypten.common.rng import generate_kbit_random_tensor

        a = generate_kbit_random_tensor(size0, device=device)
        b = generate_kbit_random_tensor(size1, device=device)
        c = a & b

        a = BinarySharedTensor(a, src=0)
        b = BinarySharedTensor(b, src=0)
        c = BinarySharedTensor(c, src=0)

        return a, b, c

    def wrap_rng(self, size, device=None):
        """generate wrap text"""
        from crypten.common.util import count_wraps

        num_parties = comm.get().get_world_size()
        r = [generate_random_ring_element(size, device=device) for _ in range(num_parties)]
        theta_r = count_wraps(r)

        shares = comm.get().scatter(r, 0)
        r = ArithmeticSharedTensor.from_shares(shares, precision=0)
        theta_r = ArithmeticSharedTensor(theta_r, precision=0, src=0)

        return r, theta_r


# text provider text
_dealer_provider = None


def set_dealer_provider(material: dict):
    """
    text DealerProvider text CrypTen text provider

    Args:
        material: Dealer textcomputetext
    """
    global _dealer_provider

    _dealer_provider = DealerProvider(material)

    # text CrypTen
    import crypten.mpc as mpc
    mpc.__SUPPORTED_PROVIDERS['Dealer'] = _dealer_provider

    # textconfigurationtext Dealer provider
    from crypten.config import cfg
    cfg.mpc.provider = 'Dealer'

    return _dealer_provider


def reset_dealer_provider():
    """reset provider text"""
    global _dealer_provider
    if _dealer_provider is not None:
        _dealer_provider.reset_indices()


def restore_default_provider():
    """text TFP provider"""
    from crypten.config import cfg
    cfg.mpc.provider = 'TFP'
