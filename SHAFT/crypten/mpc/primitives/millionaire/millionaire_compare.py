#!/usr/bin/env python3

# Millionaire Comparison Protocol
# Based on EzPC's implementation with adaptations for crypten's secret sharing

import torch
import crypten.communicator as comm
from crypten.mpc.primitives import ArithmeticSharedTensor

from .config import MillionaireConfig
from .ot_interface import get_ot_protocol
from .radix_decompose import extract_radix_digits, set_leaf_ot_messages, batch_set_leaf_ot_messages
from .and_tree import and_tree_reduction


def millionaire_msb(
    x: ArithmeticSharedTensor,
    bitwidth: int = 8,
    radix_base: int = 4
) -> ArithmeticSharedTensor:
    """
    textMillionaireprotocolcomputesecret sharingtextMSB(textbit)

    text,text x < 0.

    text(text EzPC relu-ring.h):
    text x = share_A + share_B (mod 2^l)
    x text MSB = msb_A XOR msb_B XOR wrap
    text wrap = 1 text low_A + low_B >= 2^(l-1)(text)

    text:
    - text,text
    - OTprotocoltexttwo-partyinputtext
    - textresulttextMSBtextsecret sharing

    Args:
        x: ArithmeticSharedTensor (textsecret sharing)
        bitwidth: textbittext (text8bit)
        radix_base: Radixtext (text4)

    Returns:
        result: MSBtextsecret sharing (1text,0text)
    """
    config = MillionaireConfig(bitwidth=bitwidth, radix_base=radix_base)
    ot = get_ot_protocol()

    party = comm.get().get_rank()
    world_size = comm.get().get_world_size()
    is_alice = (party == 0)

    share = x.share  # text

    # ============ text ============
    # text,text
    # text:CrypTen communicationtext(gloo text)text CPU tensor
    # text CPU text,textcomputetext GPU textcomplete
    original_device = share.device
    if share.is_cuda or hasattr(share, '_tensor'):
        # text CUDALongTensor text CUDA tensor
        if hasattr(share, 'tensor'):
            share = share.tensor()
        # text CPU,text radix text GPU textcomplete

    l = config.bitwidth

    # ============ single-partytesttext ============
    # textsingle-partytext,share text,text MSB
    if world_size < 2:
        # textbittext
        if l < 64:
            mask = (1 << l) - 1
            masked_share = share & mask
        else:
            masked_share = share
        msb_result = (masked_share >> (l - 1)) & 1
        return ArithmeticSharedTensor.from_shares(msb_result.long(), precision=0)

    # ============ Step 1: text(text)============
    # textMSB (textbit) text (l-1) bit
    #
    # text EzPC relu-ring.h text148-149text:
    #   msb_local_share[i] = (uint8_t)(share[i] >> (l - 1));
    #   array_type[i] = share[i] & cut_mask_type;
    #
    # text:l text <= 64,text PyTorch text torch.long text 64 bittext
    # textlargertext,textbittext

    if l > 64:
        raise ValueError(f"bitwidth {l} > 64 is not supported. Use a smaller bitwidth.")

    # text MSB(text l-1 bit)
    msb_local = (share >> (l - 1)) & 1

    # text (l-1) bit
    cut_mask = (1 << (l - 1)) - 1
    low_bits = share & cut_mask  # shape: (...)

    # ============ Step 2: inputtext ============
    # ALICE: text low_A
    # BOB: text (2^(l-1) - 1) - low_B
    # text wrap = (low_A > BOBtext) = (low_A + low_B >= 2^(l-1))
    comparison_rhs = (1 << (l - 1)) - 1

    if is_alice:
        input_value = low_bits
    else:
        input_value = comparison_rhs - low_bits

    # ============ Step 3: Millionaire comparison (ALICE > BOB) ============
    # text (l-1) bittextcomparison
    config_cmp = MillionaireConfig(bitwidth=l-1, radix_base=radix_base)

    # text radix digits
    digits = extract_radix_digits(input_value, config_cmp)
    num_digits = config_cmp.num_digits

    # textinput
    original_shape = share.shape
    if digits.dim() == 1:
        num_cmps = 1
        digits = digits.unsqueeze(1)  # (num_digits, 1)
    else:
        num_cmps = digits[0].numel()
        digits = digits.reshape(num_digits, -1)  # (num_digits, num_cmps)

    # ============ GPU optimization:text GPU textcompute ============
    # text CUDA OT protocol
    use_cuda_ot = hasattr(ot, 'use_cuda') and ot.use_cuda

    # text CUDA OT,text digits text CPU(CPU OT protocoltext GPU tensor)
    if not use_cuda_ot and digits.is_cuda:
        digits = digits.cpu()

    compute_device = digits.device  # textcompute

    # Leaf OT comparison
    if is_alice:
        # ALICE generate OT text
        # text GPU textgeneraterandom mask(text CUDA)
        cmp_masks = torch.randint(
            0, 2, (num_digits, num_cmps),
            dtype=torch.uint8,
            device=compute_device
        )
        eq_masks = torch.randint(
            0, 2, (num_digits, num_cmps),
            dtype=torch.uint8,
            device=compute_device
        )

        # textgeneratetextdigittextOTtext(text GPU text)
        # digits: (num_digits, num_cmps) -> (num_digits * num_cmps,)
        all_messages = batch_set_leaf_ot_messages(
            digits=digits.flatten().to(torch.long),
            N=config_cmp.beta_pow,
            cmp_masks=cmp_masks.flatten(),
            eq_masks=eq_masks.flatten(),
            greater_than=True  # textcomparison ALICE > BOB
        )  # return (num_digits * num_cmps, N)

        # textOT(OT protocoltext GPU-CPU text)
        ot.batch_one_out_of_n_ot(
            sender_messages=all_messages,
            receiver_choices=None,
            N=config_cmp.beta_pow,
            msg_bits=2,
            is_sender=True
        )

        # text mask text CPU(text AND text)
        leaf_res_cmp = cmp_masks.cpu() if cmp_masks.is_cuda else cmp_masks
        leaf_res_eq = eq_masks.cpu() if eq_masks.is_cuda else eq_masks

    else:
        # BOB text digits text
        choices = digits.flatten()

        ot_results = ot.batch_one_out_of_n_ot(
            sender_messages=None,
            receiver_choices=choices,
            N=config_cmp.beta_pow,
            msg_bits=2,
            is_sender=False
        )

        # textOTresult
        leaf_res_cmp = ((ot_results >> 1) & 1).to(torch.uint8)
        leaf_res_eq = (ot_results & 1).to(torch.uint8)
        leaf_res_cmp = leaf_res_cmp.reshape(num_digits, num_cmps)
        leaf_res_eq = leaf_res_eq.reshape(num_digits, num_cmps)

    # ============ Step 4: AND textgot wrap ============
    wrap = and_tree_reduction(leaf_res_cmp, leaf_res_eq, config_cmp)

    # ============ Step 5: computetext MSB ============
    # MSB = msb_A XOR msb_B XOR wrap
    # texttwo-partytext msb_local text wrap text
    # text XOR textgot MSB text
    msb_local_flat = msb_local.flatten() if msb_local.dim() > 0 else msb_local
    wrap_flat = wrap.flatten() if wrap.dim() > 0 else wrap

    # text tensor text(wrap text CPU communication,msb_local text GPU)
    if msb_local_flat.is_cuda and not wrap_flat.is_cuda:
        wrap_flat = wrap_flat.to(msb_local_flat.device)
    elif wrap_flat.is_cuda and not msb_local_flat.is_cuda:
        msb_local_flat = msb_local_flat.to(wrap_flat.device)

    msb_result = (msb_local_flat.to(torch.long) ^ wrap_flat.to(torch.long))

    # text
    if original_shape:
        msb_result = msb_result.reshape(original_shape)

    # ============ text:textresulttext ============
    if original_device.type == 'cuda':
        msb_result = msb_result.to(original_device)

    # textresulttext ArithmeticSharedTensor
    result = ArithmeticSharedTensor.from_shares(msb_result, precision=0)

    return result


def millionaire_lt(
    x: ArithmeticSharedTensor,
    y: ArithmeticSharedTensor,
    bitwidth: int = 8,
    radix_base: int = 4,
    unsigned: bool = True
) -> ArithmeticSharedTensor:
    """
    x < y comparison

    text (text EzPC relu-ring.h):
        x < y text (x - y) textbit

    textcomparison (unsigned=False):
        textcompute MSB(x - y),text bitwidth bit
        x < y (text) ⟺ (x - y) < 0 (text) ⟺ MSB(x - y) = 1

    textcomparison (unsigned=True):
        text(passedtextbit),
        textcomparison:
        x < y (text) ⟺ (x + 2^(l-1)) < (y + 2^(l-1)) (text)

        text (x+offset)-(y+offset) = x-y,
        textcompute MSB(x - y),text bitwidth bit

    Args:
        x, y: ArithmeticSharedTensor
        bitwidth: comparisonbittext (textbittext, text64)
        radix_base: Radixtext
        unsigned: textcomparison (textTrue)

    Returns:
        result: 1 if x < y, 0 otherwise (secret sharing)
    """
    if bitwidth > 64:
        raise ValueError(f"bitwidth {bitwidth} > 64 is not supported")

    if unsigned:
        # textcomparison:
        # x < y (unsigned) ⟺ (x + 2^(l-1)) < (y + 2^(l-1)) (signed)
        #
        # text bitwidth < 64:
        #   text bitwidth+1 bittextbit
        #   MSB(x - y, l+1) = 1 iff x < y (unsigned in l bits)
        #
        # text bitwidth = 64:
        #   text 65 bit,text
        #   text [0, 2^64-1] text [-2^63, 2^63-1]
        #   x_signed = x XOR 2^63, y_signed = y XOR 2^63
        #   x < y (unsigned) ⟺ x_signed < y_signed (signed)

        if bitwidth < 64:
            # text bitwidth + 1 bittextbit
            diff = x - y
            return millionaire_msb(diff, bitwidth + 1, radix_base)
        else:
            # 64 bittext:text XOR textbit(text)
            # XOR 2^63 textbit
            party = comm.get().get_rank()
            offset = torch.iinfo(torch.long).min  # = -2^63,text 10000...0

            # text party 0 text XOR
            if party == 0:
                x_adjusted = x.share ^ offset
                y_adjusted = y.share ^ offset
            else:
                x_adjusted = x.share.clone()
                y_adjusted = y.share.clone()

            x_tensor = ArithmeticSharedTensor.from_shares(x_adjusted, precision=0)
            y_tensor = ArithmeticSharedTensor.from_shares(y_adjusted, precision=0)

            # textcomparison
            diff = x_tensor - y_tensor
            return millionaire_msb(diff, 64, radix_base)
    else:
        # textcomparison:
        # x < y (signed) ⟺ (x - y) < 0 (signed) ⟺ MSB(x - y) = 1
        # text bitwidth bitcompute MSB
        diff = x - y
        return millionaire_msb(diff, bitwidth, radix_base)


def millionaire_gt(
    x: ArithmeticSharedTensor,
    y: ArithmeticSharedTensor,
    bitwidth: int = 8,
    radix_base: int = 4,
    unsigned: bool = True
) -> ArithmeticSharedTensor:
    """
    x > y comparison

    textcomparison (unsigned=True, text):
        x > y text y < x (text)

    textcomparison (unsigned=False):
        x > y text y < x (text)

    Args:
        x, y: ArithmeticSharedTensor
        bitwidth: comparisonbittext
        radix_base: Radixtext
        unsigned: textcomparison (textTrue)

    Returns:
        result: 1 if x > y, 0 otherwise (secret sharing)
    """
    # x > y text y < x
    return millionaire_lt(y, x, bitwidth, radix_base, unsigned)


def millionaire_le(
    x: ArithmeticSharedTensor,
    y: ArithmeticSharedTensor,
    bitwidth: int = 8,
    radix_base: int = 4,
    unsigned: bool = True
) -> ArithmeticSharedTensor:
    """
    x <= y text NOT (x > y)

    Args:
        x, y: ArithmeticSharedTensor
        bitwidth: comparisonbittext
        radix_base: Radixtext
        unsigned: textcomparison (textTrue)

    Returns:
        result: 1 if x <= y, 0 otherwise (secret sharing)
    """
    gt_result = millionaire_gt(x, y, bitwidth, radix_base, unsigned)
    # 1 - gt_result: textparty 0text1,party 1text0
    party = comm.get().get_rank()
    if party == 0:
        one_share = torch.ones_like(gt_result.share)
    else:
        one_share = torch.zeros_like(gt_result.share)
    one = ArithmeticSharedTensor.from_shares(one_share, precision=0)
    return one - gt_result


def millionaire_ge(
    x: ArithmeticSharedTensor,
    y: ArithmeticSharedTensor,
    bitwidth: int = 8,
    radix_base: int = 4,
    unsigned: bool = True
) -> ArithmeticSharedTensor:
    """
    x >= y text NOT (x < y)

    Args:
        x, y: ArithmeticSharedTensor
        bitwidth: comparisonbittext
        radix_base: Radixtext
        unsigned: textcomparison (textTrue)

    Returns:
        result: 1 if x >= y, 0 otherwise (secret sharing)
    """
    lt_result = millionaire_lt(x, y, bitwidth, radix_base, unsigned)
    # 1 - lt_result: textparty 0text1,party 1text0
    party = comm.get().get_rank()
    if party == 0:
        one_share = torch.ones_like(lt_result.share)
    else:
        one_share = torch.zeros_like(lt_result.share)
    one = ArithmeticSharedTensor.from_shares(one_share, precision=0)
    return one - lt_result


def millionaire_eq(
    x: ArithmeticSharedTensor,
    y: ArithmeticSharedTensor,
    bitwidth: int = 8,
    radix_base: int = 4,
    unsigned: bool = True
) -> ArithmeticSharedTensor:
    """
    x == y text NOT (x < y) AND NOT (x > y)

    Args:
        x, y: ArithmeticSharedTensor
        bitwidth: comparisonbittext
        radix_base: Radixtext
        unsigned: textcomparison (textTrue)

    Returns:
        result: 1 if x == y, 0 otherwise (secret sharing)
    """
    lt_result = millionaire_lt(x, y, bitwidth, radix_base, unsigned)
    gt_result = millionaire_gt(x, y, bitwidth, radix_base, unsigned)

    # eq = (1 - lt) * (1 - gt) = 1 - lt - gt + lt*gt
    # text,text:eq = 1 - (lt OR gt) = 1 - lt - gt + lt*gt
    # text crypten text

    party = comm.get().get_rank()
    if party == 0:
        one_share = torch.ones_like(lt_result.share)
    else:
        one_share = torch.zeros_like(lt_result.share)
    one = ArithmeticSharedTensor.from_shares(one_share, precision=0)

    # text:assuming lt text gt text 1
    # eq = 1 - lt - gt (text lt text gt text)
    return one - lt_result - gt_result


def millionaire_lt_public(
    x: ArithmeticSharedTensor,
    public_y: torch.Tensor,
    bitwidth: int = 64,
    radix_base: int = 4,
    signed: bool = True
) -> ArithmeticSharedTensor:
    """
    comparisonsecret sharingtext x textplaintexttext y: x < y

    textcomparison,textcomparison:
    signed_x < signed_y ⟺ (x + 2^(l-1)) < (y + 2^(l-1)) (text)

    Args:
        x: secret sharingtext (ArithmeticSharedTensor)
        public_y: plaintexttext (torch.Tensor),textpartytext
        bitwidth: comparisonbittext (text64bit)
        radix_base: Radixtext (text4)
        signed: textcomparison (textTrue)

    Returns:
        result: 1 if x < y, 0 otherwise (secret sharing)
    """
    party = comm.get().get_rank()

    if signed:
        # textcomparison: text
        # passed XOR 2^(l-1) textbit(text)
        if bitwidth == 64:
            offset = torch.iinfo(torch.long).min  # = -2^63
        else:
            offset = 1 << (bitwidth - 1)

        # x text(secret sharingtext)
        # text(text party 0)
        if party == 0:
            x_adjusted_share = x.share ^ offset if bitwidth == 64 else x.share + offset
        else:
            x_adjusted_share = x.share

        x_adjusted = ArithmeticSharedTensor.from_shares(x_adjusted_share, precision=0)

        # y text(plaintext,textpartytextcompute)
        if bitwidth == 64:
            y_adjusted = public_y ^ offset
        else:
            y_adjusted = public_y + offset
    else:
        x_adjusted = x
        y_adjusted = public_y

    # create y textsecret sharing:party 0 text y,party 1 text 0
    if party == 0:
        y_share = y_adjusted.clone() if isinstance(y_adjusted, torch.Tensor) else torch.tensor([y_adjusted], dtype=torch.long)
    else:
        if isinstance(y_adjusted, torch.Tensor):
            y_share = torch.zeros_like(y_adjusted)
        else:
            y_share = torch.zeros(1, dtype=torch.long)

    y_shared = ArithmeticSharedTensor.from_shares(y_share, precision=0)

    # text millionaire_lt
    return millionaire_lt(x_adjusted, y_shared, bitwidth, radix_base)


def millionaire_gt_public(
    x: ArithmeticSharedTensor,
    public_y: torch.Tensor,
    bitwidth: int = 64,
    radix_base: int = 4,
    signed: bool = True
) -> ArithmeticSharedTensor:
    """
    comparisonsecret sharingtext x textplaintexttext y: x > y

    Args:
        x: secret sharingtext (ArithmeticSharedTensor)
        public_y: plaintexttext (torch.Tensor),textpartytext
        bitwidth: comparisonbittext (text64bit)
        radix_base: Radixtext (text4)
        signed: textcomparison (textTrue)

    Returns:
        result: 1 if x > y, 0 otherwise (secret sharing)
    """
    party = comm.get().get_rank()

    if signed:
        # textcomparison:text
        # passed XOR 2^(l-1) textbit(text)
        # text:text bitwidth=64,1 << 63 text int64
        # text torch.iinfo(torch.long).min text -2^63,text 2^63
        if bitwidth == 64:
            # -2^63 text 10000...0,text XOR 2^63
            offset = torch.iinfo(torch.long).min  # = -9223372036854775808 = -2^63
        else:
            offset = 1 << (bitwidth - 1)

        if party == 0:
            # text XOR textbit(text64bit,textXORtexteffecttextbit)
            x_adjusted_share = x.share ^ offset if bitwidth == 64 else x.share + offset
        else:
            x_adjusted_share = x.share
        x_adjusted = ArithmeticSharedTensor.from_shares(x_adjusted_share, precision=0)

        # public_y textbit
        if bitwidth == 64:
            y_adjusted = public_y ^ offset
        else:
            y_adjusted = public_y + offset
    else:
        x_adjusted = x
        y_adjusted = public_y

    if party == 0:
        y_share = y_adjusted.clone() if isinstance(y_adjusted, torch.Tensor) else torch.tensor([y_adjusted], dtype=torch.long)
    else:
        if isinstance(y_adjusted, torch.Tensor):
            y_share = torch.zeros_like(y_adjusted)
        else:
            y_share = torch.zeros(1, dtype=torch.long)

    y_shared = ArithmeticSharedTensor.from_shares(y_share, precision=0)

    return millionaire_gt(x_adjusted, y_shared, bitwidth, radix_base)


def millionaire_le_public(
    x: ArithmeticSharedTensor,
    public_y: torch.Tensor,
    bitwidth: int = 64,
    radix_base: int = 4,
    signed: bool = True
) -> ArithmeticSharedTensor:
    """x <= public_y"""
    gt_result = millionaire_gt_public(x, public_y, bitwidth, radix_base, signed)
    party = comm.get().get_rank()
    if party == 0:
        one_share = torch.ones_like(gt_result.share)
    else:
        one_share = torch.zeros_like(gt_result.share)
    one = ArithmeticSharedTensor.from_shares(one_share, precision=0)
    return one - gt_result


def millionaire_ge_public(
    x: ArithmeticSharedTensor,
    public_y: torch.Tensor,
    bitwidth: int = 64,
    radix_base: int = 4,
    signed: bool = True
) -> ArithmeticSharedTensor:
    """x >= public_y"""
    lt_result = millionaire_lt_public(x, public_y, bitwidth, radix_base, signed)
    party = comm.get().get_rank()
    if party == 0:
        one_share = torch.ones_like(lt_result.share)
    else:
        one_share = torch.zeros_like(lt_result.share)
    one = ArithmeticSharedTensor.from_shares(one_share, precision=0)
    return one - lt_result
