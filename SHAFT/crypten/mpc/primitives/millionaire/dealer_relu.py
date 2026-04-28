#!/usr/bin/env python3

"""
Dealer-assisted ReLU Implementation

textgeneratetext ReLU:
1. Millionaire MSB (text dealer OT + AND triples)
2. B2A text (text Dealer textgeneratetext)
3. text (text Dealer textgenerate Beaver triple)

text online/offline text.

text:
1. textgeneratetext: text setup_dealer_relu() textgeneratetext
2. text: text setup_dealer_relu_dynamic() textgeneratetext(text)
"""

import torch
import crypten.communicator as comm
from crypten.mpc import MPCTensor
from crypten.mpc.primitives import ArithmeticSharedTensor

from .millionaire_compare import millionaire_msb
from .ot_interface import register_ot_protocol, get_ot_protocol, is_ot_registered
from .dealer_ot_packed import DealerOTProtocolPacked
from .dealer_provider import set_dealer_provider, reset_dealer_provider


_DYNAMIC_PROTOCOL_CACHE = {}


def _protocol_cache_key(bitwidth: int, radix_base: int, use_cuda: bool):
    desired_cuda = bool(use_cuda and torch.cuda.is_available())
    return int(bitwidth), int(radix_base), desired_cuda


def _iter_known_protocols():
    seen = set()
    if is_ot_registered():
        protocol = get_ot_protocol()
        seen.add(id(protocol))
        yield protocol
    for protocol in _DYNAMIC_PROTOCOL_CACHE.values():
        if id(protocol) in seen:
            continue
        seen.add(id(protocol))
        yield protocol


def relu_millionaire_dealer(
    x: MPCTensor,
    bitwidth: int = 64,
    radix_base: int = 4
) -> MPCTensor:
    """
    text Millionaire protocoltext ReLU text

    ReLU(x) = x * (1 - MSB(x))

    text Dealer textgeneratetext B2A text.

    Args:
        x: textinput
        bitwidth: comparisonbittext
        radix_base: Radix text

    Returns:
        ReLU(x) textresult
    """
    rank = comm.get().get_rank()

    # textsharetext
    if hasattr(x, '_tensor'):
        arith_tensor = x._tensor
    else:
        arith_tensor = x

    # Step 1: text Millionaire protocolcompute MSB (return XOR share)
    msb_xor = millionaire_msb(arith_tensor, bitwidth=bitwidth, radix_base=radix_base)

    # Step 2: B2A text
    # text CrypTen text,text B2A text
    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives.converters import convert
    from crypten.mpc.ptype import ptype as Ptype

    msb_binary = BinarySharedTensor.from_shares(msb_xor.share, precision=0)  # precision=0 text shares text 0/1
    msb_arith = convert(msb_binary, Ptype.arithmetic, bits=1, precision=0)  # precision=0 text
    msb_arith_share = msb_arith.share  # text 0 text 1,text 0 text scale

    # Step 3: compute sign = 1 - msb (text)
    if rank == 0:
        one_share = torch.ones_like(msb_arith_share)
    else:
        one_share = torch.zeros_like(msb_arith_share)

    sign_share = one_share - msb_arith_share

    # Step 4: text x * sign
    # text CrypTen text,text Beaver triple text
    scale = x.encoder.scale
    sign_scaled = sign_share * scale

    sign_mpc = MPCTensor.from_shares(sign_scaled, precision=0)
    sign_mpc.encoder = x.encoder

    return x * sign_mpc


def setup_dealer_relu(
    material: dict,
    bitwidth: int = 64,
    radix_base: int = 4
):
    """
    text Dealer ReLU protocol(textgeneratetext)

    Args:
        material: Dealer.generate_for_relu() returntext
        bitwidth: comparisonbittext
        radix_base: Radix text

    Returns:
        ot_protocol text
    """
    # text OT protocol (text Millionaire MSB)
    ot_protocol = DealerOTProtocolPacked(material, bitwidth=bitwidth, radix_base=radix_base)
    register_ot_protocol(ot_protocol)

    # text:text DealerProvider
    # B2A text CrypTen text
    # text DealerProvider text Provider text

    return ot_protocol


def setup_dealer_relu_dynamic(bitwidth: int = 64, radix_base: int = 4, use_cuda: bool = False):
    """
    text Dealer ReLU protocol(text)

    text,OT textgenerate,text batch_size.
    text.

    optimization:text,rank 0 generatetexttwo-party,
    two-partytext Generator,textgeneraterandomtextcreate.

    Args:
        bitwidth: comparisonbittext
        radix_base: Radix text
        use_cuda: text CUDA text(text GPU text)

    Returns:
        ot_protocol text
    """
    import torch
    rank = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    # text:rank 0 generatetext
    if world_size >= 2:
        if rank == 0:
            shared_seed = torch.randint(-(2**63), 2**63 - 1, size=()).item()
            seed_tensor = torch.tensor([shared_seed], dtype=torch.long)
        else:
            seed_tensor = torch.zeros(1, dtype=torch.long)

        # text(textbittextparameters)
        seed_tensor = comm.get().broadcast(seed_tensor, 0)
        shared_seed = seed_tensor.item()
    else:
        # single-partytext:text
        shared_seed = 42

    # text OT protocol
    if use_cuda and torch.cuda.is_available():
        from .dealer_ot_cuda import DealerOTProtocolCUDA
        ot_protocol = DealerOTProtocolCUDA(
            bitwidth=bitwidth,
            radix_base=radix_base,
            shared_seed=shared_seed
        )
        if rank == 0:
            print(f"[Millionaire] text CUDA optimization OT protocol (GPU: {torch.cuda.get_device_name(0)})")
    else:
        # createtext OT protocol
        ot_protocol = DealerOTProtocolPacked(
            material=None,
            dynamic=True,
            bitwidth=bitwidth,
            radix_base=radix_base,
            shared_seed=shared_seed
        )
        if use_cuda and rank == 0:
            print("[Millionaire] CUDA text,text CPU OT protocol")

    register_ot_protocol(ot_protocol)
    _DYNAMIC_PROTOCOL_CACHE[_protocol_cache_key(bitwidth, radix_base, use_cuda)] = ot_protocol

    return ot_protocol


def _ot_protocol_matches(ot_protocol, bitwidth: int, radix_base: int, use_cuda: bool) -> bool:
    """Check whether the registered OT protocol matches the requested runtime config."""
    protocol_bitwidth = getattr(ot_protocol, "bitwidth", None)
    protocol_radix_base = getattr(ot_protocol, "radix_base", None)
    protocol_dynamic = getattr(ot_protocol, "dynamic", True)
    protocol_is_cuda = ot_protocol.__class__.__name__ == "DealerOTProtocolCUDA"
    desired_cuda = bool(use_cuda and torch.cuda.is_available())

    if protocol_bitwidth != bitwidth or protocol_radix_base != radix_base:
        return False
    if protocol_is_cuda != desired_cuda:
        return False
    # Runtime operator paths require the dynamic protocol so it can serve arbitrary tensor sizes.
    if not protocol_is_cuda and protocol_dynamic is False:
        return False
    return True


def ensure_dealer_relu_dynamic(bitwidth: int = 64, radix_base: int = 4, use_cuda: bool = False):
    """
    Ensure a dynamic OT protocol exists for the requested runtime config.

    Reuses the currently registered OT protocol when its bitwidth, radix_base, and
    CPU/CUDA mode match. Otherwise, re-registers a fresh dynamic protocol.
    """
    if is_ot_registered():
        ot_protocol = get_ot_protocol()
        if _ot_protocol_matches(ot_protocol, bitwidth=bitwidth, radix_base=radix_base, use_cuda=use_cuda):
            return ot_protocol
    cache_key = _protocol_cache_key(bitwidth, radix_base, use_cuda)
    if cache_key in _DYNAMIC_PROTOCOL_CACHE:
        ot_protocol = _DYNAMIC_PROTOCOL_CACHE[cache_key]
        register_ot_protocol(ot_protocol)
        return ot_protocol
    return setup_dealer_relu_dynamic(bitwidth=bitwidth, radix_base=radix_base, use_cuda=use_cuda)


def get_millionaire_offline_time():
    """
    text Millionaire protocoltextofflinetext(textgeneratetext)

    Returns:
        float: textofflinetext(seconds)
    """
    offline_time = 0.0
    for ot_protocol in _iter_known_protocols():
        if hasattr(ot_protocol, 'offline_time'):
            offline_time += ot_protocol.offline_time
    return offline_time


def reset_millionaire_stats():
    """
    reset Millionaire protocoltext(textofflinetext)
    """
    for ot_protocol in _iter_known_protocols():
        if hasattr(ot_protocol, 'reset_indices'):
            ot_protocol.reset_indices()
