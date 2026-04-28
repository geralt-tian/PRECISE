#!/usr/bin/env python3

# Millionaire Protocol Configuration
# Based on EzPC's Millionaire implementation

import math
from dataclasses import dataclass


@dataclass
class MillionaireConfig:
    """Millionaireprotocolconfiguration

    Attributes:
        bitwidth: comparisonbittext (1-65)
            - textcomparison:textbittext
            - textcomparison:textbittext+1(text64bittext65bit)
        radix_base: Radixtext (1-8),text4textdigittext4bit
    """
    bitwidth: int = 64
    radix_base: int = 4

    def __post_init__(self):
        assert 1 <= self.bitwidth <= 65, "bittext1-65text"
        assert 1 <= self.radix_base <= 8, "radix_basetext1-8text"

    @property
    def num_digits(self) -> int:
        """Radix digittext"""
        return math.ceil(self.bitwidth / self.radix_base)

    @property
    def beta_pow(self) -> int:
        """2^radix_base,OTtext"""
        return 1 << self.radix_base

    @property
    def remainder(self) -> int:
        """textbitdigittextbittext"""
        r = self.bitwidth % self.radix_base
        return r if r != 0 else self.radix_base

    @property
    def num_and_triples(self) -> int:
        """textAND tripletext (textANDtext)"""
        return 2 * self.num_digits - 2

    @property
    def mask_beta(self) -> int:
        """Radix digittext"""
        if self.radix_base == 8:
            return 0xFF
        return (1 << self.radix_base) - 1

    @property
    def mask_remainder(self) -> int:
        """textbitdigittext"""
        return (1 << self.remainder) - 1
