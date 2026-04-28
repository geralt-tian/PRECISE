#!/usr/bin/env python3

from __future__ import annotations


_PATCHED = False


def maybe_install_crypten_compat_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return

    from crypten.mpc.mpc import MPCTensor
    from crypten.mpc.primitives.arithmetic import ArithmeticSharedTensor

    original_arithmetic_function = ArithmeticSharedTensor._arithmetic_function

    def patched_arithmetic_function(self, y, op, inplace=False, *args, **kwargs):
        if isinstance(y, MPCTensor):
            y = y._tensor
        return original_arithmetic_function(self, y, op, inplace=inplace, *args, **kwargs)

    ArithmeticSharedTensor._arithmetic_function = patched_arithmetic_function
    _PATCHED = True
