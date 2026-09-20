# src/zandvoort/field.py
"""
The infinite field, and how windows are cut out of it.

The solvers run on a periodic domain, so their output is not really an NxN
image - it is one period of a field that extends forever in both directions.
This module treats it that way.

Two things act on that field, and neither affects the other:

    depth     the field's range mapped onto millimetres  (depth_map)
    window    which part is cut out, and from where      (sample_window)

Everything here is millimetres. The conversion from solver units happens before
the field arrives: `domain_mm` says how many millimetres one period spans, and
that single number is all the geometry needs.
"""
import numpy as np

from .utils.normalize import normalize_field


def depth_map(raw: np.ndarray, relief_mm: float) -> np.ndarray:
    """Map raw solver output onto +/- relief_mm of relief, in millimetres."""
    # Mapped over the whole field, never a crop: normalizing a crop would make
    # the same feature a different depth depending on what else was in frame,
    # so sliding the window would silently redesign the object.
    return normalize_field(np.asarray(raw, dtype=float), -relief_mm, relief_mm)


def sample_window(depth: np.ndarray, *,
                  domain_mm: float,
                  width_mm: float,
                  height_mm: float,
                  ncols: int,
                  nrows: int,
                  offset_x_mm: float = 0.0,
                  offset_y_mm: float = 0.0) -> np.ndarray:
    """Cut an `nrows x ncols` window out of the infinite field."""
    depth = np.asarray(depth, dtype=float)
    if depth.ndim != 2:
        raise ValueError(f"depth must be 2D, got shape {depth.shape}")
    if domain_mm <= 0:
        raise ValueError(f"domain_mm must be positive, got {domain_mm}")
    if ncols < 2 or nrows < 2:
        raise ValueError(f"need at least 2x2 samples, got {nrows}x{ncols}")

    nr, nc = depth.shape

    # Millimetres -> fractional cell indices. Both axes divide by the same
    # domain_mm, so the window is isotropic by construction. The endpoint is
    # included, matching the x coordinates geometry.build_layers lays the
    # toolpath on.
    fx = (offset_x_mm + np.linspace(0.0, width_mm, ncols)) * nc / domain_mm
    fy = (offset_y_mm + np.linspace(0.0, height_mm, nrows)) * nr / domain_mm

    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    tx = (fx - x0)[None, :]
    ty = (fy - y0)[:, None]

    # Modulo is what makes the field infinite. Python's % is non-negative for
    # positive moduli, so negative offsets wrap correctly too.
    X0 = (x0 % nc)[None, :]
    X1 = ((x0 + 1) % nc)[None, :]
    Y0 = (y0 % nr)[:, None]
    Y1 = ((y0 + 1) % nr)[:, None]

    return (depth[Y0, X0] * (1.0 - tx) * (1.0 - ty)
            + depth[Y0, X1] * tx * (1.0 - ty)
            + depth[Y1, X0] * (1.0 - tx) * ty
            + depth[Y1, X1] * tx * ty)
