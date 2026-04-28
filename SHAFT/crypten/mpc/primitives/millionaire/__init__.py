#!/usr/bin/env python3

# Millionaire Protocol Module
# Based on EzPC's implementation with adaptations for crypten's secret sharing

from .config import MillionaireConfig
from .ot_interface import OTProtocol, register_ot_protocol, get_ot_protocol
from .millionaire_compare import (
    millionaire_msb,
    millionaire_lt,
    millionaire_gt,
    millionaire_le,
    millionaire_ge,
    millionaire_eq,
    millionaire_lt_public,
    millionaire_gt_public,
    millionaire_le_public,
    millionaire_ge_public,
)

# Dealer and OT Protocol
from .dealer import Dealer
from .dealer_ot_packed import DealerOTProtocolPacked, register_dealer_ot_packed
from .dealer_relu import relu_millionaire_dealer, setup_dealer_relu, setup_dealer_relu_dynamic, ensure_dealer_relu_dynamic, get_millionaire_offline_time, reset_millionaire_stats
from .dealer_provider import DealerProvider, set_dealer_provider, reset_dealer_provider

__all__ = [
    # Config
    'MillionaireConfig',

    # OT Interface
    'OTProtocol',
    'register_ot_protocol',
    'get_ot_protocol',

    # Dealer and Protocol
    'Dealer',
    'DealerOTProtocolPacked',
    'register_dealer_ot_packed',
    'relu_millionaire_dealer',
    'setup_dealer_relu',
    'setup_dealer_relu_dynamic',
    'ensure_dealer_relu_dynamic',
    'get_millionaire_offline_time',
    'reset_millionaire_stats',
    'DealerProvider',
    'set_dealer_provider',
    'reset_dealer_provider',

    # Core comparison functions (secret vs secret)
    'millionaire_msb',
    'millionaire_lt',
    'millionaire_gt',
    'millionaire_le',
    'millionaire_ge',
    'millionaire_eq',

    # Public comparison functions (secret vs public)
    'millionaire_lt_public',
    'millionaire_gt_public',
    'millionaire_le_public',
    'millionaire_ge_public',
]
