# src/zandvoort/field.py
"""
The infinite pattern, and how windows are cut out of it.

The spectral solvers run on a periodic domain, which means their output is not
really an NxN image - it is one tile of a pattern that extends forever in both
directions. This module treats it that way.

Three things act on that field, and none of them affects the others:

    scale    how many millimetres one ripple spans        (scale_mm)
    depth    how field values become millimetres of relief (depth_map)
    section  which window is cut out, and from where       (sample_window)

Keeping them separate is the whole point. Previously the field was stretched to
fit the wall, so ripple size depended on wall width and a non-square wall
squashed the pattern. Here the millimetre-to-solver-unit factor comes only from
`scale_mm`, identically on both axes, so ripples are the size you asked for and
round whatever shape the section is.
"""
import numpy as np

from .utils.normalize import normalize_field

# The `wavelength` argument of solve_swift_hohenberg, in solver units. Only
# meaningful for solvers that take one; see JobConfig.supports_scale.
DEFAULT_SOLVER_WAVELENGTH = 6.0


def depth_map(raw: np.ndarray) -> np.ndarray:
    """
    Turn raw solver output into relief in [-1, 1].

    Computed once over the **whole** field, never over a cut-out section. That
    is what makes depth independent of the window: percentile-normalizing a crop
    would mean the same ripple came out a different depth depending on what else
    happened to be in frame, so sliding the window would silently redesign the
    object.
    """
    return normalize_field(np.asarray(raw, dtype=float), hmin=-1.0, hmax=1.0)


def sample_window(depth: np.ndarray, *,
                  L: float,
                  scale_mm: float,
                  width_mm: float,
                  height_mm: float,
                  ncols: int,
                  nrows: int,
                  offset_x_mm: float = 0.0,
                  offset_y_mm: float = 0.0,
                  solver_wavelength: float = DEFAULT_SOLVER_WAVELENGTH) -> np.ndarray:
    """
    Cut an `nrows x ncols` window out of the infinite pattern.

    `depth` is one period of a field that tiles every `L` solver units.
    `width_mm`/`height_mm` give the window's physical size and `offset_*_mm`
    where it sits, so a window may start anywhere and may be larger than `L` -
    it simply wraps, seamlessly, because the solver domain is periodic.

    Sampling is bilinear with modular indexing. Both axes are converted with the
    same millimetres-to-units factor, so the result is isotropic by construction
    rather than by coincidence.
    """
    depth = np.asarray(depth, dtype=float)
    if depth.ndim != 2:
        raise ValueError(f"depth must be 2D, got shape {depth.shape}")
    if L <= 0:
        raise ValueError(f"L must be positive, got {L}")
    if scale_mm <= 0:
        raise ValueError(f"scale_mm must be positive, got {scale_mm}")
    if ncols < 2 or nrows < 2:
        raise ValueError(f"need at least 2x2 samples, got {nrows}x{ncols}")

    nr, nc = depth.shape
    units_per_mm = solver_wavelength / scale_mm

    # Endpoint included: the window spans the full width and height of the
    # section, so column 0 sits at x=0 and the last at x=width_mm - matching the
    # x coordinates geometry.build_layers lays the toolpath on.
    xs = (offset_x_mm + np.linspace(0.0, width_mm, ncols)) * units_per_mm
    ys = (offset_y_mm + np.linspace(0.0, height_mm, nrows)) * units_per_mm

    # Solver units -> fractional cell indices.
    fx = xs * nc / L
    fy = ys * nr / L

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


def ripples_across(span_mm: float, scale_mm: float) -> float:
    """How many ripples fit across `span_mm`. Used for validation messages."""
    return span_mm / scale_mm if scale_mm > 0 else 0.0
