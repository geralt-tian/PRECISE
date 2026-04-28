#!/usr/bin/env python3

from __future__ import annotations

import crypten
import torch
from crypten.config import cfg
from crypten.common.functions import approximations as _approx

_PATCH_FLAG = "_mpca_degree14_fix16_patched"


def _degree14_fix16_gelu(self, approximate="none"):
    tau = 4.0
    scale_divisor = 3.0

    c0 = 11 / 65536
    c1 = 98305 / 65536
    c2 = 234429 / 65536
    c4 = -341105 / 65536
    c6 = 414407 / 65536
    c8 = -343325 / 65536
    c10 = 180524 / 65536
    c12 = -53740 / 65536
    c14 = 6845 / 65536

    orig_shape = self.size()
    x_flat = self.flatten()
    n = x_flat.size(0)

    _approx._init_rk8_imports()
    compare_bitwidth = int(getattr(cfg.functions, "gelu_rk8_compare_bitwidth", 32))

    if _approx._comm.get().get_world_size() == 2:
        use_cuda = bool(getattr(cfg.functions, "use_cuda", False))
        _approx._ensure_dealer_relu_dynamic(
            bitwidth=compare_bitwidth,
            radix_base=4,
            use_cuda=use_cuda,
        )

    scale = x_flat._tensor.encoder.scale
    tau_int = int(tau * scale)

    x_share = x_flat._tensor.share
    x_doubled_share = x_share.repeat(2)
    x_doubled = _approx._ArithmeticSharedTensor.from_shares(x_doubled_share, precision=0)
    x_doubled.encoder = x_flat._tensor.encoder

    tau_doubled = torch.empty(2 * n, dtype=torch.long, device=self.device)
    tau_doubled[:n].fill_(tau_int)
    tau_doubled[n:].fill_(-tau_int)

    cmp_xor = _approx._millionaire_gt_public(
        x_doubled,
        tau_doubled,
        bitwidth=compare_bitwidth,
        radix_base=4,
        signed=True,
    )
    cmp_binary = _approx._BinarySharedTensor.from_shares(cmp_xor.share, precision=0)
    cmp_arith = _approx._convert(cmp_binary, _approx._Ptype.arithmetic, bits=1, precision=0)

    b1_share, b2_share = cmp_arith.share[:n], cmp_arith.share[n:]
    b1 = _approx._MPCTensor.from_shares(b1_share, precision=0)
    b2 = _approx._MPCTensor.from_shares(b2_share, precision=0)
    b1._tensor.encoder._scale = 1
    b2._tensor.encoder._scale = 1

    z = x_flat.div(scale_divisor)
    s = z * z
    s2 = s * s

    left_r3 = crypten.cat([s, s2], dim=0)
    right_r3 = crypten.cat([s2, s2], dim=0)
    result_r3 = left_r3 * right_r3
    s3, s4 = result_r3[:n], result_r3[n:]

    high = c8 + c10 * s + c12 * s2 + c14 * s3
    high_term = s4 * high
    p_x = c0 + c1 * z + c2 * s + c4 * s2 + c6 * s3 + high_term

    x_minus_p = x_flat - p_x
    left_mask = crypten.cat([b1, b2], dim=0)
    right_mask = crypten.cat([x_minus_p, p_x], dim=0)
    mask_result = left_mask * right_mask
    term_hi, term_mid = mask_result[:n], mask_result[n:]

    result_flat = term_hi + term_mid
    return result_flat.reshape(orig_shape)


def maybe_install_degree14_fix16_patch() -> None:
    if getattr(_approx.gelu, _PATCH_FLAG, False):
        return

    original_gelu = _approx.gelu

    def gelu_with_degree14_fix16(self, approximate="none"):
        if getattr(cfg.functions, "gelu_method", None) != "degree14":
            return original_gelu(self, approximate=approximate)
        return _degree14_fix16_gelu(self, approximate=approximate)

    setattr(gelu_with_degree14_fix16, _PATCH_FLAG, True)
    _approx.gelu = gelu_with_degree14_fix16
    try:
        crypten.CrypTensor.gelu = gelu_with_degree14_fix16
    except Exception:
        pass
