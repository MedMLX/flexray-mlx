"""Torch-CPU-exact float32 arithmetic helpers for FleXray probabilities and TTA."""

from __future__ import annotations

import numpy as np

from flexray_mlx._types import FloatArray, RealArray


def fma32(
    a: RealArray | np.floating | float,
    b: RealArray | np.floating | float,
    c: RealArray | np.floating | float,
) -> FloatArray:
    """Correctly rounded float32 ``a * b + c`` (one rounding), elementwise.

    The float64 product of two float32 values is exact. The float64 sum can
    round once more; when it lands exactly on a float32 rounding midpoint, the
    TwoSum error term decides the direction, so the result equals a hardware FMA.
    """

    product = np.multiply(
        np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32), dtype=np.float64
    )
    addend = np.asarray(c, dtype=np.float32)
    total = np.asarray(product + addend, dtype=np.float64)
    bits = total.view(np.uint64)
    midpoint = (bits & np.uint64(0x1FFFFFFF)) == np.uint64(0x10000000)
    # Only midpoint sums can double-round. Correct just those values with TwoSum.
    if np.any(midpoint):
        partial = total[midpoint]
        left = np.broadcast_to(product, total.shape)[midpoint]
        right = np.broadcast_to(addend, total.shape)[midpoint]
        virtual = partial - left
        error = (left - (partial - virtual)) + (right - virtual)
        total[midpoint] = np.where(
            error != 0.0, np.nextafter(partial, np.copysign(np.inf, error)), partial
        )
    return np.asarray(total, dtype=np.float32)


_R_LN2 = np.float32(1.442695040888963407359924681001892137426645954152985934135449406931)
_L2U = np.float32(0.693145751953125)
_L2L = np.float32(1.428606765330187045e-06)
_EXP_COEFFICIENTS = tuple(
    np.float32(value)
    for value in (
        0.000198527617612853646278381,
        0.00139304355252534151077271,
        0.00833336077630519866943359,
        0.0416664853692054748535156,
        0.166666671633720397949219,
        0.5,
    )
)


def sleef_expf(d: FloatArray) -> FloatArray:
    """SLEEF ``expf`` (1.0-ULP, FMA) as used by Torch's vectorized CPU ``sigmoid``."""

    d = np.asarray(d, dtype=np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        q = np.rint(d * _R_LN2).astype(np.int32)
        qf = q.astype(np.float32)
        s = fma32(qf, -_L2U, d)
        s = fma32(qf, -_L2L, s)
        u = np.full_like(d, _EXP_COEFFICIENTS[0])
        for coefficient in _EXP_COEFFICIENTS[1:]:
            u = fma32(u, s, coefficient)
        u = np.float32(1.0) + fma32(s * s, u, s)
        half = q >> 1
        u = u * np.ldexp(np.float32(1.0), half).astype(np.float32)
        u = u * np.ldexp(np.float32(1.0), q - half).astype(np.float32)
        u = np.where(d < np.float32(-104.0), np.float32(0.0), u)
        u = np.where(np.float32(100.0) < d, np.float32(np.inf), u)
    return u.astype(np.float32)


def multilabel_probabilities(logits: FloatArray) -> FloatArray:
    """``torch.sigmoid`` on float32 CPU logits: ``1 / (exp(0 - x) + 1)``."""

    logits = np.asarray(logits, dtype=np.float32)
    values = logits.reshape(-1)
    probabilities = np.empty(logits.shape, dtype=np.float32)
    output = probabilities.reshape(-1)
    # Bound the FP64 FMA-emulation temporaries while retaining each FP32 rounding.
    block_size = 16384
    for start in range(0, values.size, block_size):
        stop = start + block_size
        exponent = sleef_expf(np.float32(0.0) - values[start:stop])
        output[start:stop] = np.float32(1.0) / (exponent + np.float32(1.0))
    return probabilities
