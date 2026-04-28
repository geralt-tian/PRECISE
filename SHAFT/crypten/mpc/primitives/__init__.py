#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from .arithmetic import ArithmeticSharedTensor
from .binary import BinarySharedTensor
from .lookup_scalar import scalar_lookup, batched_scalar_lookup
from .msnzb_prefix import prefix_or, msnzb_one_hot
from .merged_a2b_msnzb import merged_a2b_msnzb, merged_a2b_msnzb_with_prefix
from .msnzb_comparison import msnzb_comparison, msnzb_comparison_index

# Try to import legacy msnzb module (may not have source file)
try:
    from .msnzb import msnzb, msnzb_with_normalization
    _has_legacy_msnzb = True
except ImportError:
    _has_legacy_msnzb = False
    msnzb = None
    msnzb_with_normalization = None

# Try to import sirnn_rsqrt module (may not have source file)
try:
    from .sirnn_rsqrt import sirnn_rsqrt, sirnn_rsqrt_v2, build_rsqrt_lut
    _has_sirnn_rsqrt = True
except ImportError:
    _has_sirnn_rsqrt = False
    sirnn_rsqrt = None
    sirnn_rsqrt_v2 = None
    build_rsqrt_lut = None


__all__ = [
    "ArithmeticSharedTensor",
    "BinarySharedTensor",
    "scalar_lookup",
    "batched_scalar_lookup",
    "prefix_or",
    "msnzb_one_hot",
    "merged_a2b_msnzb",
    "merged_a2b_msnzb_with_prefix",
    "msnzb_comparison",
    "msnzb_comparison_index",
]

if _has_legacy_msnzb:
    __all__.extend(["msnzb", "msnzb_with_normalization"])

if _has_sirnn_rsqrt:
    __all__.extend(["sirnn_rsqrt", "sirnn_rsqrt_v2", "build_rsqrt_lut"])

# Try to import Millionaire comparison module
try:
    from .millionaire.config import MillionaireConfig
    from .millionaire.ot_interface import (
        OTProtocol,
        register_ot_protocol,
        get_ot_protocol,
        is_ot_registered,
    )
    from .millionaire.millionaire_compare import (
        millionaire_msb,
        millionaire_lt,
        millionaire_gt,
        millionaire_le,
        millionaire_ge,
        millionaire_eq,
    )
    from .millionaire.ideal_ot import IdealOTProtocol, register_ideal_ot
    _has_millionaire = True
    __all__.extend([
        "MillionaireConfig",
        "OTProtocol",
        "register_ot_protocol",
        "get_ot_protocol",
        "is_ot_registered",
        "millionaire_msb",
        "millionaire_lt",
        "millionaire_gt",
        "millionaire_le",
        "millionaire_ge",
        "millionaire_eq",
        "IdealOTProtocol",
        "register_ideal_ot",
    ])
except ImportError:
    _has_millionaire = False
