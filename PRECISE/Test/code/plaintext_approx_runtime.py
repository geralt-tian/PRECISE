#!/usr/bin/env python3

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from operator_tap_runtime import ComparisonRuntime, ReferenceWriter


_GELU_FOURIER_BETA = torch.tensor(
    [-0.0818, -0.0809, -0.0424, -0.0176, -0.0079, -0.0043, -0.0026, -0.0017],
    dtype=torch.float32,
)
_GELU_FOURIER_BETA_TANH = torch.tensor(
    [-0.0817, -0.0812, -0.0424, -0.0175, -0.0079, -0.0043, -0.0026, -0.0017],
    dtype=torch.float32,
)
_MASK_SENTINEL_THRESHOLD = -1e4
_DEFAULT_SOFTMAX_ODE_ITER = 32
_DEFAULT_SOFTMAX_RK2_ITER = 32


def _approx_exp_limit(x: torch.Tensor, iterations: int = 8) -> torch.Tensor:
    result = 1 + x / float(2**iterations)
    for _ in range(iterations):
        result = result * result
    return result


def _approx_reciprocal_nr(
    x: torch.Tensor,
    *,
    nr_iters: int = 10,
    initial: float | None = None,
) -> torch.Tensor:
    if initial is None:
        result = 3 * _approx_exp_limit(1 - 2 * x, iterations=8) + 0.003
    else:
        result = torch.full_like(x, float(initial))
    for _ in range(nr_iters):
        result = 2 * result - result * result * x
    return result


def _approx_softmax_reciprocal(
    x: torch.Tensor,
    dim: int,
    *,
    apply_max_shift: bool = True,
) -> torch.Tensor:
    valid_mask = (x > _MASK_SENTINEL_THRESHOLD).to(dtype=x.dtype)
    if torch.all(valid_mask > 0):
        masked_x = x
    else:
        masked_x = torch.where(valid_mask > 0, x, torch.full_like(x, _MASK_SENTINEL_THRESHOLD))
    if apply_max_shift:
        maximum_value = masked_x.max(dim=dim, keepdim=True).values
        logits = torch.where(valid_mask > 0, masked_x - maximum_value, torch.zeros_like(x))
    else:
        logits = torch.where(valid_mask > 0, masked_x, torch.zeros_like(x))
    numerator = _approx_exp_limit(logits, iterations=8) * valid_mask
    denominator = numerator.sum(dim=dim, keepdim=True)
    inv_denominator = _approx_reciprocal_nr(denominator, nr_iters=10, initial=None)
    return numerator * inv_denominator


def _clip_for_rk2(x: torch.Tensor, upper: float = 12.0, lower: float = -4.0) -> torch.Tensor:
    return x - torch.relu(x - upper) + torch.relu(lower - x)


def _uniform_init_from_mask(valid_mask: torch.Tensor, valid_count, dim: int) -> torch.Tensor:
    if isinstance(valid_count, torch.Tensor):
        return valid_mask / valid_count
    return valid_mask * (1.0 / float(valid_count))


def _normalize_or_uniform(candidate: torch.Tensor, valid_mask: torch.Tensor, valid_count, dim: int) -> torch.Tensor:
    masked = candidate * valid_mask
    row_sum = masked.sum(dim=dim, keepdim=True)
    uniform = _uniform_init_from_mask(valid_mask, valid_count, dim)
    safe = masked / row_sum.clamp_min(1e-12)
    return torch.where(row_sum > 1e-12, safe, uniform)


def _approx_softmax_rk2(
    x: torch.Tensor,
    dim: int,
    iter_num: int = _DEFAULT_SOFTMAX_RK2_ITER,
    *,
    clip_upper: float = 12.0,
    clip_lower: float = -4.0,
    public_shift: float = 0.0,
    apply_max_shift: bool = False,
    variant: str = "baseline",
) -> torch.Tensor:
    valid_mask = (x > _MASK_SENTINEL_THRESHOLD).to(dtype=x.dtype)
    if torch.all(valid_mask > 0):
        valid_count = x.size(dim)
    else:
        valid_count = valid_mask.sum(dim=dim, keepdim=True).clamp_min(1.0)
    working_x = torch.where(valid_mask > 0, x, torch.zeros_like(x))
    if public_shift:
        working_x = torch.where(valid_mask > 0, working_x + float(public_shift), torch.zeros_like(working_x))
    if apply_max_shift:
        maximum_value = torch.where(valid_mask > 0, x, torch.full_like(x, _MASK_SENTINEL_THRESHOLD)).max(dim=dim, keepdim=True).values
        working_x = torch.where(valid_mask > 0, working_x - maximum_value, torch.zeros_like(working_x))
    clipped = _clip_for_rk2(working_x, upper=clip_upper, lower=clip_lower)
    scaled = clipped / float(iter_num)

    if variant == "baseline" or variant == "posclamp" or variant == "posclamp_stepnorm":
        g = _uniform_init_from_mask(valid_mask, valid_count, dim)
    elif variant == "affine_init" or variant == "affine_init_posclamp_stepnorm":
        g = _normalize_or_uniform(torch.relu(1.0 + scaled), valid_mask, valid_count, dim)
    else:
        raise ValueError(f"Unsupported rk2 variant: {variant}")

    for _ in range(iter_num):
        inner_prod1 = (g * scaled).sum(dim=dim, keepdim=True)
        k1 = ((scaled - inner_prod1) * g) * valid_mask
        g_temp = (g + k1) * valid_mask
        if variant in {"posclamp", "posclamp_stepnorm", "affine_init_posclamp_stepnorm"}:
            g_temp = torch.relu(g_temp) * valid_mask
        inner_prod2 = (g_temp * scaled).sum(dim=dim, keepdim=True)
        k2 = ((scaled - inner_prod2) * g_temp) * valid_mask
        g = (g + 0.5 * (k1 + k2)) * valid_mask
        if variant in {"posclamp", "posclamp_stepnorm", "affine_init_posclamp_stepnorm"}:
            g = torch.relu(g) * valid_mask
        if variant in {"posclamp_stepnorm", "affine_init_posclamp_stepnorm"}:
            g = _normalize_or_uniform(g, valid_mask, valid_count, dim)

    denominator = g.sum(dim=dim, keepdim=True).clamp_min(1e-12)
    return g / denominator


def _approx_softmax_ode(
    x: torch.Tensor,
    dim: int,
    iter_num: int = _DEFAULT_SOFTMAX_ODE_ITER,
    *,
    clip_upper: float = 12.0,
    clip_lower: float = -4.0,
    apply_max_shift: bool = False,
) -> torch.Tensor:
    valid_mask = (x > _MASK_SENTINEL_THRESHOLD).to(dtype=x.dtype)
    if torch.all(valid_mask > 0):
        valid_count = x.size(dim)
    else:
        valid_count = valid_mask.sum(dim=dim, keepdim=True).clamp_min(1.0)
    working_x = torch.where(valid_mask > 0, x, torch.zeros_like(x))
    if apply_max_shift:
        maximum_value = torch.where(valid_mask > 0, x, torch.full_like(x, _MASK_SENTINEL_THRESHOLD)).max(dim=dim, keepdim=True).values
        working_x = torch.where(valid_mask > 0, working_x - maximum_value, torch.zeros_like(working_x))
    clipped = _clip_for_rk2(working_x, upper=clip_upper, lower=clip_lower)
    scaled = clipped / float(iter_num)
    if isinstance(valid_count, torch.Tensor):
        g = valid_mask / valid_count
    else:
        g = valid_mask * (1.0 / float(valid_count))

    for _ in range(iter_num):
        inner_prod = (g * scaled).sum(dim=dim, keepdim=True)
        g = (g + (scaled - inner_prod) * g) * valid_mask

    denominator = g.sum(dim=dim, keepdim=True).clamp_min(1e-12)
    return g / denominator


def _fourier_series(x: torch.Tensor, beta_sin: torch.Tensor, period: float = 8.0) -> torch.Tensor:
    beta = beta_sin.to(device=x.device, dtype=x.dtype)
    view_shape = (-1,) + (1,) * x.dim()
    harmonic = torch.arange(1, beta.numel() + 1, device=x.device, dtype=x.dtype).view(view_shape)
    angle = harmonic * (2 * math.pi / period) * x.unsqueeze(0)
    return (beta.view(view_shape) * torch.sin(angle)).sum(dim=0)


def _approx_gelu_fourier(x: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    relu_x = torch.relu(x)
    abs_x = torch.abs(x)
    do_fs = (abs_x < 4.0).to(dtype=x.dtype)
    beta = _GELU_FOURIER_BETA_TANH if approximate == "tanh" else _GELU_FOURIER_BETA
    return relu_x + do_fs * _fourier_series(abs_x, beta, period=8.0)


def _eval_poly(x: torch.Tensor, coeffs: list[float], bias: float = 0.0) -> torch.Tensor:
    result = torch.zeros_like(x) + float(coeffs[-1])
    for coeff in reversed(coeffs[:-1]):
        result = result * x + float(coeff)
    if bias:
        result = result + float(bias)
    return result


def _approx_gelu_secformer(x: torch.Tensor) -> torch.Tensor:
    bound = 1.7 * math.sqrt(2.0)
    inside = ((x > -bound) & (x < bound)).to(dtype=x.dtype)
    above = (x >= bound).to(dtype=x.dtype)
    x_scaled = x / math.sqrt(2.0)
    gelu_exact = 0.5 * x * (1.0 + torch.erf(x_scaled))
    return inside * gelu_exact + above * x


def _approx_gelu_poly(x: torch.Tensor) -> torch.Tensor:
    relu_x = torch.relu(x)
    abs_x = torch.abs(x)
    do_poly = (abs_x < 3.0).to(dtype=x.dtype)
    poly_x = _eval_poly(abs_x, [-0.55386347, 0.5658561, -0.19719836, 0.02328962], bias=0.00410626)
    return relu_x + do_poly * poly_x


def _approx_gelu_bolt(x: torch.Tensor) -> torch.Tensor:
    relu_x = torch.relu(x)
    abs_x = torch.abs(x)
    do_poly = (abs_x < 2.7).to(dtype=x.dtype)
    poly_x = _eval_poly(
        abs_x,
        [-0.53798164612714154, 0.5410550166368381, -0.18352506127082727, 0.020848611754127593],
        bias=0.001620808531841547,
    )
    return relu_x + do_poly * poly_x


def _approx_gelu_rk8(x: torch.Tensor) -> torch.Tensor:
    tau = 2.8
    c0 = 61 / 65536
    c1 = 32769 / 65536
    c2 = 25707 / 65536
    c4 = -3780 / 65536
    c6 = 378 / 65536
    c8 = -16 / 65536

    s = x * x
    p_x = c0 + c1 * x + c2 * s + c4 * (s * s) + c6 * (s * s * s) + c8 * (s * s * s * s)
    gt_pos_tau = (x > tau).to(dtype=x.dtype)
    gt_neg_tau = (x > -tau).to(dtype=x.dtype)
    return gt_pos_tau * (x - p_x) + gt_neg_tau * p_x


def _approx_gelu_degree14(x: torch.Tensor) -> torch.Tensor:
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

    z = x / scale_divisor
    s = z * z
    s2 = s * s
    s3 = s * s2
    s4 = s2 * s2

    high = c8 + c10 * s + c12 * s2 + c14 * s3
    p_x = c0 + c1 * z + c2 * s + c4 * s2 + c6 * s3 + s4 * high

    gt_pos_tau = (x > tau).to(dtype=x.dtype)
    gt_neg_tau = (x > -tau).to(dtype=x.dtype)
    return gt_pos_tau * (x - p_x) + gt_neg_tau * p_x


def _approx_gelu_degree16(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact Q16 replay of the degree-16 masked-kernel GELU flow."""
    tau = 4.0
    xd = x.double()
    xq = (torch.sign(xd) * torch.floor(torch.abs(xd) * 65536.0)).long()
    u = xq >> 2
    s = (u * u) >> 17
    t = s - 23552
    w = (t * t) >> 18
    y1 = (-5651639633 - 102711 * t - 687400 * w - 36 * t * w + 1615 * w * w) >> 18
    r = (7741656742 + 172747 * t - 302102 * w + 20 * t * w - 394 * w * w - y1 * y1) >> 16
    y0 = (xq >> 1) + r
    p_x = (y0.double() / 65536.0).to(x.dtype)

    gt_pos_tau = (x > tau).to(dtype=x.dtype)
    gt_neg_tau = (x > -tau).to(dtype=x.dtype)
    return gt_pos_tau * (x - p_x) + gt_neg_tau * p_x


def compute_softmax(
    input_tensor: torch.Tensor,
    dim: Optional[int],
    method: str,
    dtype=None,
    *,
    softmax_ode_iter: int = _DEFAULT_SOFTMAX_ODE_ITER,
    softmax_rk2_iter: int = _DEFAULT_SOFTMAX_RK2_ITER,
    softmax_clip_upper: float = 12.0,
    softmax_clip_lower: float = -4.0,
    softmax_public_shift: float = 0.0,
    softmax_apply_max_shift: bool = False,
    softmax_disable_max_shift: bool = False,
    softmax_rk2_variant: str = "baseline",
) -> torch.Tensor:
    if dtype is not None:
        input_tensor = input_tensor.to(dtype)
    if dim is None:
        raise ValueError("approximate softmax requires an explicit dim")
    if method == "ideal":
        return input_tensor.softmax(dim=dim, dtype=dtype)
    if method == "reciprocal":
        return _approx_softmax_reciprocal(
            input_tensor,
            dim,
            apply_max_shift=not softmax_disable_max_shift,
        )
    if method == "ode":
        return _approx_softmax_ode(
            input_tensor,
            dim,
            iter_num=softmax_ode_iter,
            clip_upper=softmax_clip_upper,
            clip_lower=softmax_clip_lower,
            apply_max_shift=softmax_apply_max_shift,
        )
    if method == "rk2":
        return _approx_softmax_rk2(
            input_tensor,
            dim,
            iter_num=softmax_rk2_iter,
            clip_upper=softmax_clip_upper,
            clip_lower=softmax_clip_lower,
            public_shift=softmax_public_shift,
            apply_max_shift=softmax_apply_max_shift,
            variant=softmax_rk2_variant,
        )
    raise ValueError(f"Unsupported plaintext softmax method: {method}")


def compute_gelu(input_tensor: torch.Tensor, method: str, approximate: str = "none") -> torch.Tensor:
    if method == "ideal":
        return F.gelu(input_tensor, approximate=approximate)
    if method == "fourier":
        return _approx_gelu_fourier(input_tensor, approximate=approximate)
    if method == "secformer":
        return _approx_gelu_secformer(input_tensor)
    if method == "poly":
        return _approx_gelu_poly(input_tensor)
    if method == "bolt":
        return _approx_gelu_bolt(input_tensor)
    if method == "rk8":
        return _approx_gelu_rk8(input_tensor)
    if method == "degree14":
        return _approx_gelu_degree14(input_tensor)
    if method == "degree16":
        return _approx_gelu_degree16(input_tensor)
    raise ValueError(f"Unsupported plaintext GELU method: {method}")


def _manual_scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    softmax_method: str,
    softmax_ode_iter: int = _DEFAULT_SOFTMAX_ODE_ITER,
    softmax_rk2_iter: int = _DEFAULT_SOFTMAX_RK2_ITER,
    softmax_clip_upper: float = 12.0,
    softmax_clip_lower: float = -4.0,
    softmax_public_shift: float = 0.0,
    softmax_apply_max_shift: bool = False,
    softmax_rk2_variant: str = "baseline",
) -> torch.Tensor:
    scale_factor = (1.0 / math.sqrt(query.size(-1))) if scale is None else scale
    attn_scores = torch.matmul(query, key.transpose(-2, -1)) * scale_factor

    if is_causal:
        l, s = query.size(-2), key.size(-2)
        causal_mask = torch.ones((l, s), dtype=torch.bool, device=query.device).tril(diagonal=0)
        attn_scores = attn_scores.masked_fill(~causal_mask, float("-inf"))

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn_scores = attn_scores.masked_fill(~attn_mask, float("-inf"))
        else:
            attn_scores = attn_scores + attn_mask.to(dtype=attn_scores.dtype)

    attn_probs = compute_softmax(
        attn_scores,
        dim=-1,
        method=softmax_method,
        softmax_ode_iter=softmax_ode_iter,
        softmax_rk2_iter=softmax_rk2_iter,
        softmax_clip_upper=softmax_clip_upper,
        softmax_clip_lower=softmax_clip_lower,
        softmax_public_shift=softmax_public_shift,
        softmax_apply_max_shift=softmax_apply_max_shift,
        softmax_rk2_variant=softmax_rk2_variant,
    )
    if dropout_p and dropout_p > 0:
        attn_probs = torch.dropout(attn_probs, dropout_p, train=True)
    return torch.matmul(attn_probs, value), attn_probs


@dataclass
class PlaintextOperatorTap:
    mode: str
    writer: Optional[ReferenceWriter] = None
    runtime: Optional[ComparisonRuntime] = None
    report_path: Optional[Path] = None

    @classmethod
    def record(cls, output_dir: str | Path) -> "PlaintextOperatorTap":
        return cls(mode="record", writer=ReferenceWriter(output_dir))

    @classmethod
    def compare(
        cls,
        *,
        reference_dir: str | Path,
        report_path: str | Path | None = None,
        strict: bool = True,
    ) -> "PlaintextOperatorTap":
        return cls(
            mode="compare",
            runtime=ComparisonRuntime(reference_dir=reference_dir, strict=strict),
            report_path=None if report_path is None else Path(report_path),
        )

    def set_sample_key(self, sample_key: Optional[str]) -> None:
        if self.mode == "record":
            if sample_key is None:
                assert self.writer is not None
                self.writer.finish_sample()
            else:
                assert self.writer is not None
                self.writer.start_sample(sample_key)
            return
        assert self.runtime is not None
        self.runtime.set_sample_key(sample_key)

    def record_tensor(self, family: str, tensor: torch.Tensor) -> None:
        if self.mode == "record":
            assert self.writer is not None
            self.writer.record(family, tensor)
            return
        assert self.runtime is not None
        self.runtime.record_plaintext(family, tensor)

    def finalize(self, extra: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        if self.mode == "record":
            assert self.writer is not None
            self.writer.close()
            return {}
        assert self.runtime is not None
        report = self.runtime.build_report()
        if self.report_path is not None:
            self.runtime.save_report(self.report_path, extra=extra)
        return report


@contextmanager
def patched_plaintext_approximations(
    *,
    softmax_method: str,
    gelu_method: str,
    softmax_ode_iter: int = _DEFAULT_SOFTMAX_ODE_ITER,
    softmax_rk2_iter: int = _DEFAULT_SOFTMAX_RK2_ITER,
    softmax_clip_upper: float = 12.0,
    softmax_clip_lower: float = -4.0,
    softmax_public_shift: float = 0.0,
    softmax_apply_max_shift: bool = False,
    softmax_disable_max_shift: bool = False,
    softmax_rk2_variant: str = "baseline",
    tap: Optional[PlaintextOperatorTap] = None,
) -> Iterator[None]:
    originals: Dict[str, object] = {
        "F.softmax": F.softmax,
        "torch.softmax": torch.softmax,
        "Tensor.softmax": torch.Tensor.softmax,
        "nn.Softmax.forward": nn.Softmax.forward,
        "F.scaled_dot_product_attention": F.scaled_dot_product_attention,
        "F.gelu": F.gelu,
        "nn.GELU.forward": nn.GELU.forward,
    }

    transformers_items: Dict[str, object] = {}
    try:
        import transformers.activations as hf_activations  # type: ignore

        transformers_items["module"] = hf_activations
        transformers_items["gelu"] = getattr(hf_activations, "gelu", None)
        transformers_items["GELUActivation_forward"] = getattr(
            getattr(hf_activations, "GELUActivation", None), "forward", None
        )
    except Exception:
        hf_activations = None

    def _record(family: str, result: torch.Tensor) -> None:
        if tap is not None:
            tap.record_tensor(family, result)

    def _softmax_api(input_tensor: torch.Tensor, dim=None, _stacklevel=3, dtype=None):
        del _stacklevel
        if softmax_method == "ideal":
            if dim is None:
                raise ValueError("softmax requires an explicit dim")
            result = originals["Tensor.softmax"](input_tensor, dim, dtype=dtype)
        else:
            current = input_tensor.to(dtype) if dtype is not None else input_tensor
            if softmax_method == "reciprocal":
                result = _approx_softmax_reciprocal(
                    current,
                    dim,
                    apply_max_shift=not softmax_disable_max_shift,
                )
            elif softmax_method == "ode":
                result = _approx_softmax_ode(
                    current,
                    dim,
                    iter_num=softmax_ode_iter,
                    clip_upper=softmax_clip_upper,
                    clip_lower=softmax_clip_lower,
                    apply_max_shift=softmax_apply_max_shift,
                )
            else:
                result = _approx_softmax_rk2(
                    current,
                    dim,
                    iter_num=softmax_rk2_iter,
                    clip_upper=softmax_clip_upper,
                    clip_lower=softmax_clip_lower,
                    public_shift=softmax_public_shift,
                    apply_max_shift=softmax_apply_max_shift,
                    variant=softmax_rk2_variant,
                )
        _record("softmax", result)
        return result

    def _tensor_softmax(self: torch.Tensor, dim=None, dtype=None):
        return _softmax_api(self, dim=dim, dtype=dtype)

    def _nn_softmax_forward(self: nn.Softmax, input_tensor: torch.Tensor) -> torch.Tensor:
        return _softmax_api(input_tensor, dim=self.dim)

    def _scaled_dot_product_attention_api(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: Optional[float] = None,
    ) -> torch.Tensor:
        output, attn_probs = _manual_scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            softmax_method=softmax_method,
            softmax_ode_iter=softmax_ode_iter,
            softmax_rk2_iter=softmax_rk2_iter,
            softmax_clip_upper=softmax_clip_upper,
            softmax_clip_lower=softmax_clip_lower,
            softmax_public_shift=softmax_public_shift,
            softmax_apply_max_shift=softmax_apply_max_shift,
            softmax_disable_max_shift=softmax_disable_max_shift,
            softmax_rk2_variant=softmax_rk2_variant,
        )
        _record("softmax", attn_probs)
        return output

    def _gelu_api(input_tensor: torch.Tensor, approximate: str = "none") -> torch.Tensor:
        if gelu_method == "ideal":
            result = originals["F.gelu"](input_tensor, approximate=approximate)
        elif gelu_method == "fourier":
            result = _approx_gelu_fourier(input_tensor, approximate=approximate)
        elif gelu_method == "secformer":
            result = _approx_gelu_secformer(input_tensor)
        elif gelu_method == "poly":
            result = _approx_gelu_poly(input_tensor)
        elif gelu_method == "bolt":
            result = _approx_gelu_bolt(input_tensor)
        elif gelu_method == "degree14":
            result = _approx_gelu_degree14(input_tensor)
        elif gelu_method == "degree16":
            result = _approx_gelu_degree16(input_tensor)
        else:
            result = _approx_gelu_rk8(input_tensor)
        _record("gelu", result)
        return result

    def _nn_gelu_forward(self: nn.GELU, input_tensor: torch.Tensor) -> torch.Tensor:
        return _gelu_api(input_tensor, approximate=getattr(self, "approximate", "none"))

    F.softmax = _softmax_api
    torch.softmax = _softmax_api
    torch.Tensor.softmax = _tensor_softmax
    nn.Softmax.forward = _nn_softmax_forward
    F.scaled_dot_product_attention = _scaled_dot_product_attention_api
    F.gelu = _gelu_api
    nn.GELU.forward = _nn_gelu_forward

    if hf_activations is not None:
        if transformers_items["gelu"] is not None:
            hf_activations.gelu = _gelu_api
        gelu_activation_cls = getattr(hf_activations, "GELUActivation", None)
        if gelu_activation_cls is not None and transformers_items["GELUActivation_forward"] is not None:
            gelu_activation_cls.forward = _nn_gelu_forward

    try:
        yield
    finally:
        F.softmax = originals["F.softmax"]
        torch.softmax = originals["torch.softmax"]
        torch.Tensor.softmax = originals["Tensor.softmax"]
        nn.Softmax.forward = originals["nn.Softmax.forward"]
        F.scaled_dot_product_attention = originals["F.scaled_dot_product_attention"]
        F.gelu = originals["F.gelu"]
        nn.GELU.forward = originals["nn.GELU.forward"]
        if hf_activations is not None:
            if transformers_items["gelu"] is not None:
                hf_activations.gelu = transformers_items["gelu"]
            gelu_activation_cls = getattr(hf_activations, "GELUActivation", None)
            if gelu_activation_cls is not None and transformers_items["GELUActivation_forward"] is not None:
                gelu_activation_cls.forward = transformers_items["GELUActivation_forward"]
