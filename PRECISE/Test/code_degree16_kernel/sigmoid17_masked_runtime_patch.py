#!/usr/bin/env python3
"""Runtime patch: degree-17 Sigmoid via the PRECISE four-opening masked kernel.

Bit-exact flow (Q16 input x, guarded interval [-8.5, 8.5]):
    u  = LT6(x)                  # Q13 (x/8), |u| <= 8704
    s  = LT15(u^2)               # Q11
    t  = s - 1280                # Q11, |t| <= 1280
    w  = LT12(t^2)               # Q10, |w| <= 400
    Y1 = LT25(16183994267) + LT24(-7297249 t) + LT23(23161783 w)
         + LT27(32670 t w) + LT23(-89491 w^2) + LT24(-56 t w^2)
         + LT23(231 w^3)         # Q10
    Y0 = 32768 + LT18(1323023 u) + LT19(-999 u t) + LT17(u w Y1)  # Q16

All per-term true values are bounded by ~2^34, so share-local truncation
is safe at every node (error probability < 2^-29 per node).

Online cost: exactly four masked openings (C_u, C_t, C_w, C_y1)
= 8l bits per value in four rounds. Cross terms (t*w, w^2, w^3, t*w^2,
u*t, u*w*Y1) are evaluated locally from the open differences and dealer
cross material.

Enable with cfg.functions.sigmoid_method = "degree17".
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

_PATCH_FLAG = "_precise_sigmoid17_masked_patched"
_T_CENTER = 1280


def _lt_share(v: torch.Tensor, k: int, rank: int) -> torch.Tensor:
    """SecureML share-local truncation."""
    if rank == 0:
        return v >> k
    return -((-v) >> k)


def _dealer_material(n: int, device):
    """Dealer material: masks, squares, and all cross products needed by
    the B1/B0 blocks (TFP semantics: generated in-process, shared via PRZS).
    """
    r = generate_random_ring_element((4, n), device=device)
    r_u, r_t, r_w, r_y = r[0], r[1], r[2], r[3]

    items = [
        r_u,                    # 0
        r_u * r_u,              # 1
        r_t,                    # 2
        r_t * r_t,              # 3
        r_w,                    # 4
        r_w * r_w,              # 5
        r_t * r_w,              # 6
        r_w * r_w * r_w,        # 7
        r_t * r_w * r_w,        # 8
        r_y,                    # 9
        r_u * r_t,              # 10
        r_u * r_w,              # 11
        r_u * r_y,              # 12
        r_w * r_y,              # 13
        r_u * r_w * r_y,        # 14
    ]
    stacked = torch_stack(items)
    shared = ArithmeticSharedTensor(stacked, precision=0, src=0)
    return [shared.share[i] for i in range(len(items))]


def _open(diff_share: torch.Tensor) -> torch.Tensor:
    return comm.get().all_reduce(diff_share)


def _kernel_y0_share(x_share: torch.Tensor, rank: int, device) -> torch.Tensor:
    """Four-opening masked evaluation of the degree-17 Sigmoid central branch."""
    n = x_share.numel()
    (Ru, Ru2, Rt, Rt2, Rw, Rw2, RtRw, Rw3, RtRw2,
     Ry, RuRt, RuRw, RuRy, RwRy, RuRwRy) = _dealer_material(n, device)

    # ---- squaring stage 1: u -> t ----
    u = _lt_share(x_share, 6, rank)
    C_u = _open(u - Ru)                     # opening 1
    s_raw = 2 * C_u * Ru + Ru2
    if rank == 0:
        s_raw = s_raw + C_u * C_u
    t = _lt_share(s_raw, 15, rank)
    if rank == 0:
        t = t - _T_CENTER

    # ---- squaring stage 2: t -> w ----
    C_t = _open(t - Rt)                     # opening 2
    w_raw = 2 * C_t * Rt + Rt2
    if rank == 0:
        w_raw = w_raw + C_t * C_t
    w = _lt_share(w_raw, 12, rank)

    # ---- block B1 ----
    C_w = _open(w - Rw)                     # opening 3

    # shares of bounded cross products, built from open C values + dealer material;
    # public-only parts folded into rank 0 BEFORE any truncation.
    # Common public subexpressions computed once.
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

    y1 = (_lt_share(-7297249 * t, 24, rank)
          + _lt_share(23161783 * w, 23, rank)
          + _lt_share(32670 * tw, 27, rank)
          + _lt_share(-89491 * w2, 23, rank)
          + _lt_share(-56 * tw2, 24, rank)
          + _lt_share(231 * w3, 23, rank))
    if rank == 0:
        y1 = y1 + (16183994267 >> 25)

    # ---- block B0 ----
    C_y = _open(y1 - Ry)                    # opening 4

    CuCw = C_u * C_w
    ut = C_u * Rt + C_t * Ru + RuRt
    uwy = (CuCw * Ry + C_u * C_y * Rw + C_w * C_y * Ru
           + C_u * RwRy + C_w * RuRy + C_y * RuRw + RuRwRy)
    if rank == 0:
        ut = ut + C_u * C_t
        uwy = uwy + CuCw * C_y

    y0 = (_lt_share(1323023 * u, 18, rank)
          + _lt_share(-999 * ut, 19, rank)
          + _lt_share(uwy, 17, rank))
    if rank == 0:
        y0 = y0 + 32768

    return y0


def _degree17_masked_sigmoid(self):
    tau = 8.0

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

    if bool(getattr(cfg.functions, "sigmoid_degree17_kernel_only", False)):
        return p_x.reshape(orig_shape)

    # ---- 13-bit interval guard (paper Sec. "Efficient Interval Test") ----
    compare_bitwidth = int(getattr(cfg.functions, "sigmoid_degree17_compare_bitwidth", 13))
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
    # cmp[:n] = 1{tau - x >= 0}; flip on rank 0 to get b1 = 1{x > tau}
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

    # b1 = 1{x > tau} -> 1;  b2 = 1{x > -tau} -> central;  else -> 0
    # result = b1*(1 - p) + b2*p
    # (public scalar constant: no shared-tensor creation needed)
    one_minus_p = p_x.neg() + 1.0

    left_mask = crypten.cat([b1, b2], dim=0)
    right_mask = crypten.cat([one_minus_p, p_x], dim=0)
    mask_result = left_mask * right_mask
    term_hi, term_mid = mask_result[:n], mask_result[n:]

    result_flat = term_hi + term_mid
    return result_flat.reshape(orig_shape)


def maybe_install_sigmoid17_patch() -> None:
    if getattr(_approx, _PATCH_FLAG, False):
        return

    original_sigmoid = getattr(_approx, "sigmoid", None)

    def sigmoid_with_degree17(self):
        if getattr(cfg.functions, "sigmoid_method", None) != "degree17":
            if original_sigmoid is not None:
                return original_sigmoid(self)
            return 1.0 / (1.0 + (-self).exp())
        return _degree17_masked_sigmoid(self)

    setattr(sigmoid_with_degree17, _PATCH_FLAG, True)
    setattr(_approx, _PATCH_FLAG, True)
    _approx.sigmoid = sigmoid_with_degree17
    try:
        crypten.CrypTensor.sigmoid = sigmoid_with_degree17
    except Exception:
        pass
