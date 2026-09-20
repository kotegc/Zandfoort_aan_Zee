# src/zandvoort/utils/normalize.py
"""
Range mapping, shared by the package and the Grasshopper server.

A solver's output has whatever range its dynamics produce. This maps that range
onto a physical one, which is what turns a field into millimetres of relief.
"""
from typing import Any

import numpy as np


def normalize_field(field: Any, hmin: float, hmax: float) -> np.ndarray:
    """Map the full range of `field` onto [hmin, hmax]."""
    field = np.asarray(field, dtype=float)
    if hmax <= hmin:
        raise ValueError(f"hmax must be greater than hmin, got {hmin} to {hmax}")

    v_lo, v_hi = field.min(), field.max()
    if v_hi - v_lo < 1e-12:
        return np.full_like(field, 0.5 * (hmin + hmax))

    # Interpolate rather than `hmin + t * (hmax - hmin)`: this form returns
    # hmin and hmax exactly at the endpoints, so the relief is the relief that
    # was asked for rather than an ulp short of it.
    t = (field - v_lo) / (v_hi - v_lo)
    return (1.0 - t) * hmin + t * hmax
