#!/usr/bin/env python3
"""Runtime patch: degree-17 Tanh via the PRECISE four-opening masked kernel.

Bit-exact flow (Q16 input x, guarded interval [-4.5, 4.5], lambda=30):
    u  = LT5(x)                  # Q13 (x/4), |u| <= 9216
    s  = LT15(u^2)               # Q11
    t  = s - 1296                # Q11, |t| <= 1296
    w  = LT12(t^2)               # Q10, |w| <= 410
    Y1 = 1063 + LT18(-298345 t) + LT17(402883 w) + LT22(11476 t w)
         + LT22(-31314 w^2) + LT21(-23 t w^2) + LT22(118 w^3)      # Q10
    Y0 = LT15(328513 u) + LT17(-481 u t) + LT17(u w Y1)            # Q16

Odd function: no constant term in Y0; wrapper selects among -1, Y0, +1
at nominal thresholds +-4 via the 13-bit interval guard.

Online cost: four masked openings (C_u, C_t, C_w, C_y1) = 8l bits in
four rounds. Dealer material: same fifteen shared ring elements as the
degree-17 Sigmoid instance.

Enable with cfg.functions.tanh_method = "degree17".
"""

from __future__ import annotations

import crypten
import crypten.communicator as comm
import torch
from crypten.config import cfg
from crypten.common.functions import approximations as _approx
from crypten.common.rng import generate_random_ring_element
from crypten.common.util import torch_cat, torch_stack
from crypten.mpc.primitives import ArithmeticSharedTensor

_PATCH_FLAG = "_precise_tanh17_masked_patched"
_T_CENTER = 1296
_Y1_CONST = 1063          # Q10, includes +5 LSB floor-bias compensation


def _lt_share(v: torch.Tensor, k: int, rank: int) -> torch.Tensor:
    if rank == 0:
        return v >> k
    return -((-v) >> k)


def _dealer_material(n: int, device):
    r = generate_random_ring_element((4, n), device=device)
    r_u, r_t, r_w, r_y = r[0], r[1], r[2], r[3]
    items = [
        r_u, r_u * r_u,
        r_t, r_t * r_t,
        r_w, r_w * r_w,
        r_t * r_w,
        r_w * r_w * r_w,
        r_t * r_w * r_w,
        r_y,
        r_u * r_t,
        r_u * r_w,
        r_u * r_y,
        r_w * r_y,
        r_u * r_w * r_y,
    ]
    stacked = torch_stack(items)
    shared = ArithmeticSharedTensor(stacked, precision=0, src=0)
    return [shared.share[i] for i in range(len(items))]


def _open(diff_share: torch.Tensor) -> torch.Tensor:
    return comm.get().all_reduce(diff_share)


def _kernel_y0_share(x_share: torch.Tensor, rank: int, device) -> torch.Tensor:
    n = x_share.numel()
    (Ru, Ru2, Rt, Rt2, Rw, Rw2, RtRw, Rw3, RtRw2,
     Ry, RuRt, RuRw, RuRy, RwRy, RuRwRy) = _dealer_material(n, device)

    u = _lt_share(x_share, 5, rank)
    C_u = _open(u - Ru)                     # opening 1
    s_raw = 2 * C_u * Ru + Ru2
    if rank == 0:
        s_raw = s_raw + C_u * C_u
    t = _lt_share(s_raw, 15, rank)
    if rank == 0:
        t = t - _T_CENTER

    C_t = _open(t - Rt)                     # opening 2
    w_raw = 2 * C_t * Rt + Rt2
    if rank == 0:
        w_raw = w_raw + C_t * C_t
    w = _lt_share(w_raw, 12, rank)

    C_w = _open(w - Rw)                     # opening 3

    CwRw = C_w * Rw
    Cw2 = C_w * C_w
    CtCw = C_t * C_w
    tw = C_t * Rw + C_w * Rt + RtRw
    w2 = 2 * CwRw + Rw2
    w3 = 3 * Cw2 * Rw + 3 * C_w * Rw2 + Rw3
    tw2 = 2 * C_t * CwRw + C_t * Rw2 + Cw2 * Rt + 2 * C_w * RtRw + RtRw2
    if rank == 0:
        tw = tw + CtCw
        w2 = w2 + Cw2
        w3 = w3 + Cw2 * C_w
        tw2 = tw2 + C_t * Cw2

    y1 = (_lt_share(-298345 * t, 18, rank)
          + _lt_share(402883 * w, 17, rank)
          + _lt_share(11476 * tw, 22, rank)
          + _lt_share(-31314 * w2, 22, rank)
          + _lt_share(-23 * tw2, 21, rank)
          + _lt_share(118 * w3, 22, rank))
    if rank == 0:
        y1 = y1 + _Y1_CONST

    C_y = _open(y1 - Ry)                    # opening 4

    CuCw = C_u * C_w
    ut = C_u * Rt + C_t * Ru + RuRt
    uwy = (CuCw * Ry + C_u * C_y * Rw + C_w * C_y * Ru
           + C_u * RwRy + C_w * RuRy + C_y * RuRw + RuRwRy)
    if rank == 0:
        ut = ut + C_u * C_t
        uwy = uwy + CuCw * C_y

    y0 = (_lt_share(328513 * u, 15, rank)
          + _lt_share(-481 * ut, 17, rank)
          + _lt_share(uwy, 17, rank))
    return y0


def _degree17_masked_tanh(self):
    tau = 4.0

    _approx._init_rk8_imports()

    orig_shape = self.size()
    x_flat = self.flatten()
    n = x_flat.size(0)

    rank = comm.get().get_rank()
    device = self.device
    x_share = x_flat._tensor.share
    scale = x_flat._tensor.encoder.scale

    y0_share = _kernel_y0_share(x_share, rank, device)
    p_x = _approx._MPCTensor.from_shares(y0_share, precision=0)
    p_x._tensor.encoder = x_flat._tensor.encoder

    if bool(getattr(cfg.functions, "tanh_degree17_kernel_only", False)):
        return p_x.reshape(orig_shape)

    # ---- 13-bit interval guard ----
    compare_bitwidth = int(getattr(cfg.functions, "tanh_degree17_compare_bitwidth", 13))
    guard_shift = 15
    if _approx._comm.get().get_world_size() == 2:
        use_cuda = bool(getattr(cfg.functions, "use_cuda", False))
        _approx._ensure_dealer_relu_dynamic(
            bitwidth=compare_bitwidth, radix_base=4, use_cuda=use_cuda,
        )

    tau_int = int(tau * scale)
    if rank == 0:
        d_hi = tau_int - x_share
        d_lo = x_share + tau_int
    else:
        d_hi = -x_share
        d_lo = x_share
    d_hi = _lt_share(d_hi, guard_shift, rank)
    d_lo = _lt_share(d_lo, guard_shift, rank)

    d_doubled_share = torch_cat([d_hi, d_lo])
    d_doubled = _approx._ArithmeticSharedTensor.from_shares(d_doubled_share, precision=0)
    d_doubled.encoder = x_flat._tensor.encoder

    neg_one = torch.full((2 * n,), -1, dtype=torch.long, device=device)
    cmp_xor = _approx._millionaire_gt_public(
        d_doubled, neg_one,
        bitwidth=compare_bitwidth, radix_base=4, signed=True,
    )
    cmp_share = cmp_xor.share.clone()
    if rank == 0:
        cmp_share[:n] = cmp_share[:n] ^ 1
    cmp_binary = _approx._BinarySharedTensor.from_shares(cmp_share, precision=0)
    cmp_arith = _approx._convert(cmp_binary, _approx._Ptype.arithmetic, bits=1, precision=0)

    b1_share, b2_share = cmp_arith.share[:n], cmp_arith.share[n:]
    b1 = _approx._MPCTensor.from_shares(b1_share, precision=0)
    b2 = _approx._MPCTensor.from_shares(b2_share, precision=0)
    b1._tensor.encoder._scale = 1
    b2._tensor.encoder._scale = 1

    # b1 = 1{x > tau} -> +1;  b2 = 1{x > -tau} -> Y0;  else -> -1
    # result = b1*(1 - Y0) + b2*(Y0 + 1) - 1
    one_minus_p = p_x.neg() + 1.0
    p_plus_one = p_x + 1.0

    left_mask = crypten.cat([b1, b2], dim=0)
    right_mask = crypten.cat([one_minus_p, p_plus_one], dim=0)
    mask_result = left_mask * right_mask
    term_hi, term_mid = mask_result[:n], mask_result[n:]

    result_flat = term_hi + term_mid - 1.0
    return result_flat.reshape(orig_shape)


def maybe_install_tanh17_patch() -> None:
    if getattr(_approx, _PATCH_FLAG, False):
        return

    original_tanh = getattr(_approx, "tanh", None)

    def tanh_with_degree17(self):
        if getattr(cfg.functions, "tanh_method", None) != "degree17":
            if original_tanh is not None:
                return original_tanh(self)
            return 2.0 * (2.0 * self).sigmoid() - 1.0
        return _degree17_masked_tanh(self)

    setattr(tanh_with_degree17, _PATCH_FLAG, True)
    setattr(_approx, _PATCH_FLAG, True)
    _approx.tanh = tanh_with_degree17
    try:
        crypten.CrypTensor.tanh = tanh_with_degree17
    except Exception:
        pass
