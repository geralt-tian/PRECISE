#!/usr/bin/env python3

from __future__ import annotations

import crypten
import torch
from crypten.config import cfg
from crypten.common.functions import approximations as _approx

_PATCH_FLAG = "_mpca_degree14_fixed16_patched"


def _degree14_gelu(self, approximate="none"):
    tau = 4.0
    scale_divisor = 3.0

    d0 = 11 / 65536
    d1 = 98305 / 65536
    d2 = 234429 / 65536
    d4 = -341105 / 65536
    d6 = 414407 / 65536
    d8 = -343325 / 65536
    d10 = 180524 / 65536
    d12 = -53740 / 65536
    d14 = 6845 / 65536

    orig_shape = self.size()
    x_flat = self.flatten()
    n = x_flat.size(0)

    _approx._init_rk8_imports()
    compare_bitwidth = int(
        getattr(
            cfg.functions,
            "gelu_degree14_compare_bitwidth",
            getattr(cfg.functions, "gelu_rk8_compare_bitwidth", 32),
        )
    )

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

    b_hi_share, b_mid_share = cmp_arith.share[:n], cmp_arith.share[n:]
    b_hi = _approx._MPCTensor.from_shares(b_hi_share, precision=0)
    b_mid = _approx._MPCTensor.from_shares(b_mid_share, precision=0)
    b_hi._tensor.encoder._scale = 1
    b_mid._tensor.encoder._scale = 1

    z = x_flat.div(scale_divisor)
    s = z * z
    s2 = s * s

    left = crypten.cat([s, s2], dim=0)
    right = crypten.cat([s2, s2], dim=0)
    batched = left * right
    s3, s4 = batched[:n], batched[n:]

    high = d8 + d10 * s + d12 * s2 + d14 * s3
    high_term = s4 * high
    p_x = d0 + d1 * z + d2 * s + d4 * s2 + d6 * s3 + high_term

    x_minus_p = x_flat - p_x
    left_mask = crypten.cat([b_hi, b_mid], dim=0)
    right_mask = crypten.cat([x_minus_p, p_x], dim=0)
    masked = left_mask * right_mask
    term_hi, term_mid = masked[:n], masked[n:]

    result_flat = term_hi + term_mid
    return result_flat.reshape(orig_shape)


def maybe_install_degree14_patch() -> None:
    if getattr(_approx.gelu, _PATCH_FLAG, False):
        return

    original_gelu = _approx.gelu

    def gelu_with_degree14(self, approximate="none"):
        if getattr(cfg.functions, "gelu_method", None) != "degree14":
            return original_gelu(self, approximate=approximate)
        return _degree14_gelu(self, approximate=approximate)

    setattr(gelu_with_degree14, _PATCH_FLAG, True)
    _approx.gelu = gelu_with_degree14
    try:
        crypten.CrypTensor.gelu = gelu_with_degree14
    except Exception:
        pass
