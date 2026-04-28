#!/usr/bin/env python3

# Radix Decomposition for Millionaire Protocol
# Based on EzPC's implementation

import torch
from .config import MillionaireConfig


def extract_radix_digits(
    shares: torch.Tensor,
    config: MillionaireConfig
) -> torch.Tensor:
    """
    textradix digits(text)

    textradixtext.
    text,text.

    Args:
        shares: text (...,) texttensor
        config: Millionaireconfiguration

    Returns:
        digits: text (num_digits, ...) textdigits tensor
                textdigittext uint8,text [0, 2^beta - 1]
    """
    # textbittext
    if config.bitwidth < 64:
        mask = (1 << config.bitwidth) - 1
        shares = shares & mask

    # text:text Python text
    num_digits = config.num_digits
    radix_base = config.radix_base

    # createtext shift text: [0, radix_base, 2*radix_base, ...]
    shifts = torch.arange(num_digits, device=shares.device, dtype=torch.long) * radix_base

    # textinput
    original_shape = shares.shape
    if shares.dim() == 0:
        shares = shares.unsqueeze(0)

    # textcomputetext digits
    # shifts: (num_digits,) -> (num_digits, 1, 1, ...)
    # shares: (...) -> (1, ...)
    shifts_view = shifts.view(-1, *([1] * shares.dim()))
    shares_expanded = shares.unsqueeze(0)

    # textcomputetext digits
    digits = ((shares_expanded >> shifts_view) & config.mask_beta).to(torch.uint8)

    # textbit digit text(text remainder != radix_base)
    if config.remainder != config.radix_base:
        last_shift = (num_digits - 1) * radix_base
        last_digit = ((shares >> last_shift) & config.mask_remainder).to(torch.uint8)
        digits[-1] = last_digit

    return digits  # (num_digits, ...)


def set_leaf_ot_messages(
    digit: int,
    N: int,
    mask_cmp: int,
    mask_eq: int,
    greater_than: bool = True
) -> torch.Tensor:
    """
    generatetextdigittextOTtext

    textEzPCtext set_leaf_ot_messages function.
    ALICEtextdigittextgenerateNtext,BOBtextdigittext.

    Args:
        digit: ALICEtextdigittext
        N: text (2^beta)
        mask_cmp: comparisonresulttextrandomtext (0text1)
        mask_eq: textresulttextrandomtext (0text1)
        greater_than: Truecompute>,Falsecompute<

    Returns:
        messages: text (N,) texttensor
                  text2bit: (cmp_bit << 1) | eq_bit
    """
    messages = torch.zeros(N, dtype=torch.uint8)

    for i in range(N):
        # comparisonbit: (digit > i) text (digit < i),textrandomtext
        if greater_than:
            cmp_bit = int(digit > i) ^ mask_cmp
        else:
            cmp_bit = int(digit < i) ^ mask_cmp

        # textbit: (digit == i),textrandomtext
        eq_bit = int(digit == i) ^ mask_eq
        messages[i] = (cmp_bit << 1) | eq_bit

    return messages


def batch_set_leaf_ot_messages(
    digits: torch.Tensor,
    N: int,
    cmp_masks: torch.Tensor,
    eq_masks: torch.Tensor,
    greater_than: bool = True
) -> torch.Tensor:
    """
    textgenerateOTtext(text)

    Args:
        digits: ALICEtextdigittext,shape=(num_cmps,)
        N: text
        cmp_masks: comparisontext,shape=(num_cmps,)
        eq_masks: text,shape=(num_cmps,)
        greater_than: Truecompute>,Falsecompute<

    Returns:
        messages: shape=(num_cmps, N)
    """
    num_cmps = digits.shape[0]

    # createtext [0, N)
    indices = torch.arange(N, device=digits.device).unsqueeze(0)  # (1, N)
    digits_expanded = digits.unsqueeze(1)  # (num_cmps, 1)

    # textcomputecomparisonbit
    if greater_than:
        cmp_bits = (digits_expanded > indices).to(torch.uint8)
    else:
        cmp_bits = (digits_expanded < indices).to(torch.uint8)

    # text
    cmp_masks_expanded = cmp_masks.unsqueeze(1)  # (num_cmps, 1)
    cmp_bits = cmp_bits ^ cmp_masks_expanded

    # textcomputetextbit
    eq_bits = (digits_expanded == indices).to(torch.uint8)
    eq_masks_expanded = eq_masks.unsqueeze(1)
    eq_bits = eq_bits ^ eq_masks_expanded

    # text: (cmp_bit << 1) | eq_bit
    messages = (cmp_bits << 1) | eq_bits

    return messages.to(torch.uint8)
