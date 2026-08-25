#!/usr/bin/env python3
"""Runtime patch: degree-16 GELU via the PRECISE four-opening masked kernel.

Bit-exact flow (Q16 input x):
    u  = LT2(x)                      # Q16 normalized (x/4)
    s  = LT17(u^2)                   # Q15
    t  = s - 23552                   # Q15 shifted square
    w  = LT18(t^2)                   # Q12
    Y1 = LT18(a0 + a1 t + a2 w + a3 t*w + a4 w^2)          # Q18
    r  = LT16(b0 + b1 t + b2 w + b3 t*w + b4 w^2 - Y1^2)   # Q16
    Y0 = LT1(x) + r                  # Q16

Online cost of the kernel: exactly four masked openings
(C_u, C_t, C_w, C_y1) = 8l bits per value in four rounds.
Cross terms t*w and w^2 are evaluated locally from the already-open
C_t, C_w using dealer cross material (R_t*R_w, R_w^2); the same share
values are reused in both blocks.

Dealer material per value (TFP provider semantics, generated like
TrustedFirstParty.square): R_u, R_u^2, R_t, R_t^2, R_w, R_w^2,
R_t*R_w, R_y1, R_y1^2.

Enable with cfg.functions.gelu_method = "degree16".
Set cfg.functions.gelu_degree16_kernel_only = True to bypass the
interval guard and branch selection (kernel cost measurement).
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

_PATCH_FLAG = "_precise_degree16_masked_patched"

_T_CENTER = 23552
_A = (-5651639633, -102711, -687400, -36, 1615)
_B = (7741656742, 172747, -302102, 20, -394)


def _dealer_material(n: int, device):
    """Dealer-precomputed correlated randomness (TFP: generated in-process,
    shared via PRZS, not counted as online communication).

    One batched RNG draw for all four masks; products assembled into a
    single (9, n) buffer so the PRZS sharing happens in one call."""
    r = generate_random_ring_element((4, n), device=device)
    r_u, r_t, r_w, r_y = r[0], r[1], r[2], r[3]
    stacked = torch_stack(
        [
            r_u,
            r_u * r_u,
            r_t,
            r_t * r_t,
            r_w,
            r_w * r_w,
            r_t * r_w,
            r_y,
            r_y * r_y,
        ]
    )
    shared = ArithmeticSharedTensor(stacked, precision=0, src=0)
    return [shared.share[i] for i in range(9)]


def _open(diff_share: torch.Tensor) -> torch.Tensor:
    """One masked opening: both parties exchange shares of the difference.
    The difference is always a freshly allocated temporary, so no defensive
    clone is needed before the collective."""
    return comm.get().all_reduce(diff_share)


def _lt_share(v: torch.Tensor, k: int, rank: int) -> torch.Tensor:
    """SecureML share-local truncation: P0 floors its share, P1 negates,
    floors, and negates back (ceil), so the pairwise error stays in
    {-1, 0, +1} without systematic bias."""
    if rank == 0:
        return v >> k
    return -((-v) >> k)


def _kernel_y0_share(x_share: torch.Tensor, rank: int, device) -> torch.Tensor:
    """Four-opening masked evaluation of the degree-16 central branch.

    Returns this party's additive share of Y0 (Q16)."""
    n = x_share.numel()
    Ru, Ru2, Rt, Rt2, Rw, Rw2, RtRw, Ry, Ry2 = _dealer_material(n, device)

    u = _lt_share(x_share, 2, rank)
    C_u = _open(u - Ru)  # opening 1
    s_raw = 2 * C_u * Ru + Ru2
    if rank == 0:
        s_raw = s_raw + C_u * C_u
    t = _lt_share(s_raw, 17, rank)
    if rank == 0:
        t = t - _T_CENTER

    C_t = _open(t - Rt)  # opening 2
    w_raw = 2 * C_t * Rt + Rt2
    if rank == 0:
        w_raw = w_raw + C_t * C_t
    w = _lt_share(w_raw, 18, rank)

    C_w = _open(w - Rw)  # opening 3
    tw = C_t * Rw + C_w * Rt + RtRw
    w2 = 2 * C_w * Rw + Rw2
    if rank == 0:
        tw = tw + C_t * C_w
        w2 = w2 + C_w * C_w
    y1_raw = _A[1] * t + _A[2] * w + _A[3] * tw + _A[4] * w2
    if rank == 0:
        y1_raw = y1_raw + _A[0]
    y1 = _lt_share(y1_raw, 18, rank)

    C_y = _open(y1 - Ry)  # opening 4
    y1sq = 2 * C_y * Ry + Ry2
    if rank == 0:
        y1sq = y1sq + C_y * C_y
    r_raw = _B[1] * t + _B[2] * w + _B[3] * tw + _B[4] * w2 - y1sq
    if rank == 0:
        r_raw = r_raw + _B[0]
    r = _lt_share(r_raw, 16, rank)

    return _lt_share(x_share, 1, rank) + r


def _degree16_masked_gelu(self, approximate="none"):
    tau = 4.0

    orig_shape = self.size()
    x_flat = self.flatten()
    n = x_flat.size(0)

    _approx._init_rk8_imports()

    rank = comm.get().get_rank()
    device = self.device
    x_share = x_flat._tensor.share

    y0_share = _kernel_y0_share(x_share, rank, device)
    p_x = _approx._MPCTensor.from_shares(y0_share, precision=0)
    p_x._tensor.encoder = x_flat._tensor.encoder

    if bool(getattr(cfg.functions, "gelu_degree16_kernel_only", False)):
        return p_x.reshape(orig_shape)

    # ---- 13-bit interval guard (paper Sec. "Efficient Interval Test") ----
    # d_hi = LT15(tau*2^16 - x), d_lo = LT15(x + tau*2^16); both fit in a
    # signed 13-bit ring for the public input range, so the sign tests run
    # as 13-bit comparisons against -1 (d >= 0  <=>  d > -1).
    _approx._init_rk8_imports()
    compare_bitwidth = int(getattr(cfg.functions, "gelu_degree16_compare_bitwidth", 13))
    guard_shift = 15

    if _approx._comm.get().get_world_size() == 2:
        use_cuda = bool(getattr(cfg.functions, "use_cuda", False))
        _approx._ensure_dealer_relu_dynamic(
            bitwidth=compare_bitwidth,
            radix_base=4,
            use_cuda=use_cuda,
        )

    scale = x_flat._tensor.encoder.scale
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

    neg_one = torch.full((2 * n,), -1, dtype=torch.long, device=self.device)

    cmp_xor = _approx._millionaire_gt_public(
        d_doubled,
        neg_one,
        bitwidth=compare_bitwidth,
        radix_base=4,
        signed=True,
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

    # ---- branch selection: b1 -> x, b2 -> Y0, else 0 ----
    x_minus_p = x_flat - p_x
    left_mask = crypten.cat([b1, b2], dim=0)
    right_mask = crypten.cat([x_minus_p, p_x], dim=0)
    mask_result = left_mask * right_mask
    term_hi, term_mid = mask_result[:n], mask_result[n:]

    result_flat = term_hi + term_mid
    return result_flat.reshape(orig_shape)


def maybe_install_degree16_patch() -> None:
    if getattr(_approx.gelu, _PATCH_FLAG, False):
        return

    original_gelu = _approx.gelu

    def gelu_with_degree16(self, approximate="none"):
        if getattr(cfg.functions, "gelu_method", None) != "degree16":
            return original_gelu(self, approximate=approximate)
        return _degree16_masked_gelu(self, approximate=approximate)

    setattr(gelu_with_degree16, _PATCH_FLAG, True)
    _approx.gelu = gelu_with_degree16
    try:
        crypten.CrypTensor.gelu = gelu_with_degree16
    except Exception:
        pass
