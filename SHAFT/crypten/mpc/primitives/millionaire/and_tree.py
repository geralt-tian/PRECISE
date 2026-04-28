#!/usr/bin/env python3

# AND Tree Reduction for Millionaire Protocol
# Based on EzPC's traverse_and_compute_ANDs

import torch
from .config import MillionaireConfig
from .ot_interface import get_ot_protocol


# ============================================================================
# text(text)
# ============================================================================

def and_tree_reduction_original(
    cmp_shares: torch.Tensor,
    eq_shares: torch.Tensor,
    config: MillionaireConfig
) -> torch.Tensor:
    """
    textANDtextdigitcomparisonresult

    textEzPCtext traverse_and_compute_ANDs function.

    text (textLSBtextMSBtext):
    - result[j] = cmp[j+stride] XOR (eq[j+stride] AND (cmp[j] XOR cmp[j+stride]))
    - eq[j] = eq[j] AND eq[j+stride]

    text (MUXtext):
    - textdigitbittext j text j+stride
    - textbittext(eq[j+stride]=1),textresulttextbitcomparison(cmp[j])
    - textbittext,textresulttextbitcomparison(cmp[j+stride])
    - MUX(sel, a, b) = b XOR (sel AND (a XOR b))
    - text: new_cmp = cmp[j+stride] XOR (eq[j+stride] AND (cmp[j] XOR cmp[j+stride]))

    optimization:text AND text AND,textcommunicationtext.

    Args:
        cmp_shares: comparisonresulttext,shape=(num_digits, num_cmps),1bittext
        eq_shares: textresulttext,shape=(num_digits, num_cmps),1bittext
        config: Millionaireconfiguration

    Returns:
        final_cmp: textcomparisonresulttext,shape=(num_cmps,)
    """
    ot = get_ot_protocol()
    num_digits = config.num_digits

    # textinputtextcorrecttext
    if cmp_shares.dim() == 1:
        cmp_shares = cmp_shares.unsqueeze(1)
        eq_shares = eq_shares.unsqueeze(1)

    # textdata
    cmp = cmp_shares.clone()  # (num_digits, num_cmps)
    eq = eq_shares.clone()

    # text:textstride=1start,text
    stride = 1
    while stride < num_digits:
        # textcomputetext j: j ∈ {0, 2*stride, 4*stride, ...} where j + stride < num_digits
        j_values = torch.arange(0, num_digits - stride, 2 * stride, device=cmp.device)

        if len(j_values) == 0:
            break

        # text(text Python text)
        # MUXtext: eq[j+stride] AND (cmp[j] XOR cmp[j+stride])
        diff = cmp[j_values] ^ cmp[j_values + stride]
        and_x_batch = eq[j_values + stride]  # (batch, num_cmps)
        and_y_batch = diff
        eq_x_batch = eq[j_values]
        eq_y_batch = eq[j_values + stride]

        # text AND
        combined_x = torch.cat([and_x_batch, eq_x_batch], dim=0)
        combined_y = torch.cat([and_y_batch, eq_y_batch], dim=0)

        # text AND(text 1 textcommunication)
        combined_result = ot.batch_bit_and(combined_x, combined_y, bitwidth=1)

        # textresult
        batch_len = len(j_values)
        and_result = combined_result[:batch_len]
        eq_result = combined_result[batch_len:]

        # text(text Python text)
        # MUXtext: new_cmp = cmp[j+stride] XOR (eq[j+stride] AND (cmp[j] XOR cmp[j+stride]))
        cmp[j_values] = cmp[j_values + stride] ^ and_result
        eq[j_values] = eq_result

        stride *= 2

    # returntextresult
    result = cmp[0]
    if result.dim() > 1:
        return result.squeeze()
    return result


def and_tree_reduction_single(
    cmp_shares: torch.Tensor,
    eq_shares: torch.Tensor,
    config: MillionaireConfig
) -> torch.Tensor:
    """
    textcomparisontextANDtext

    Args:
        cmp_shares: comparisonresulttext,shape=(num_digits,)
        eq_shares: textresulttext,shape=(num_digits,)
        config: Millionaireconfiguration

    Returns:
        final_cmp: textcomparisonresulttext,text
    """
    return and_tree_reduction(
        cmp_shares.unsqueeze(1),
        eq_shares.unsqueeze(1),
        config
    ).squeeze()


# ============================================================================
# optimizationtext:textcommunication AND text
# ============================================================================

def and_tree_reduction_single_round(
    cmp_shares: torch.Tensor,
    eq_shares: torch.Tensor,
    config: MillionaireConfig
) -> torch.Tensor:
    """
    textcommunicationtext AND text(optimizationtext)

    text AND text,text 1 textcommunication(text log2(num_digits) text).

    text:
    - textcomputetext AND text (x, y)
    - text AND textcompute
    - textresult

    text:AND text(text O(num_digits) text O(2 * num_digits))

    Args:
        cmp_shares: comparisonresulttext,shape=(num_digits, num_cmps),1bittext
        eq_shares: textresulttext,shape=(num_digits, num_cmps),1bittext
        config: Millionaireconfiguration

    Returns:
        final_cmp: textcomparisonresulttext,shape=(num_cmps,)
    """
    ot = get_ot_protocol()
    num_digits = config.num_digits

    # textinputtextcorrecttext
    if cmp_shares.dim() == 1:
        cmp_shares = cmp_shares.unsqueeze(1)
        eq_shares = eq_shares.unsqueeze(1)

    num_cmps = cmp_shares.shape[1]
    device = cmp_shares.device

    # textdata
    cmp = cmp_shares.clone()  # (num_digits, num_cmps)
    eq = eq_shares.clone()

    # ========== stage 1: textcomputetext AND text ==========
    all_and_x = []
    all_and_y = []
    layer_info = []  # text [(j_values, batch_len, type), ...]

    stride = 1
    while stride < num_digits:
        j_values = torch.arange(0, num_digits - stride, 2 * stride, device=device)
        if len(j_values) == 0:
            break

        batch_len = len(j_values)

        # MUX AND: eq[j+stride] AND (cmp[j] XOR cmp[j+stride])
        # text:cmp[j] text cmp[j+stride] textstarttext
        # text,cmp text,text

        # text
        layer_info.append({
            'stride': stride,
            'j_values': j_values.clone(),
            'batch_len': batch_len
        })

        stride *= 2

    # textdatatext,textcomputetext AND
    # text AND text(text)
    #
    # textoptimizationtext(Turbo AND text)
    # text,text
    #
    # text:text,textcomputetext

    # ========== stage 2: text(textcomputetext)==========
    for layer in layer_info:
        stride = layer['stride']
        j_values = layer['j_values']
        batch_len = layer['batch_len']

        # text
        diff = cmp[j_values] ^ cmp[j_values + stride]
        and_x_batch = eq[j_values + stride]
        and_y_batch = diff
        eq_x_batch = eq[j_values]
        eq_y_batch = eq[j_values + stride]

        # text AND
        combined_x = torch.cat([and_x_batch, eq_x_batch], dim=0)
        combined_y = torch.cat([and_y_batch, eq_y_batch], dim=0)

        # text AND(1 textcommunication)
        combined_result = ot.batch_bit_and(combined_x, combined_y, bitwidth=1)

        # textresult
        and_result = combined_result[:batch_len]
        eq_result = combined_result[batch_len:]

        # text
        cmp[j_values] = cmp[j_values + stride] ^ and_result
        eq[j_values] = eq_result

    # returntextresult
    result = cmp[0]
    if result.dim() > 1:
        return result.squeeze()
    return result


# ============================================================================
# text:text(text)
# ============================================================================

def and_tree_reduction(
    cmp_shares: torch.Tensor,
    eq_shares: torch.Tensor,
    config: MillionaireConfig
) -> torch.Tensor:
    """
    AND text

    text.texttesttext,text and_tree_reduction_single_round.
    """
    return and_tree_reduction_original(cmp_shares, eq_shares, config)
