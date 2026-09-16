# src/zandvoort/geometry.py
"""
Turn a pattern field into printable layer loops.

Each printed layer is one closed loop: a patterned front profile, a flat back,
and four Hermite fillets rounding the corners so the nozzle never has to stop
dead and turn. One row of the pattern field drives one layer's front profile.
"""
from dataclasses import dataclass

import numpy as np

from .config import DepthConfig, PrintConfig, SectionConfig, WallConfig, layer_count


@dataclass(frozen=True)
class Layer:
    """One closed toolpath loop at a fixed Z. `x` and `y` are millimetres."""
    index: int
    z: float
    x: np.ndarray
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.x)


def hermite_fillet(p0, t0, p1, t1, n: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """
    Cubic Hermite curve from p0 to p1 with tangent directions t0 and t1.

    Tangents are normalized and then scaled by the chord length, which keeps the
    curve's fullness proportional to the corner it is rounding rather than
    depending on how the caller happened to scale its direction vectors.
    """
    p0 = np.array(p0)
    p1 = np.array(p1)
    t0 = np.array(t0, dtype=float)
    t1 = np.array(t1, dtype=float)

    t0 = t0 / np.linalg.norm(t0)
    t1 = t1 / np.linalg.norm(t1)

    d = np.linalg.norm(p1 - p0)
    t0_scaled = t0 * d
    t1_scaled = t1 * d

    pts_x, pts_y = [], []
    for i in range(n + 1):
        s = i / n
        h00 =  2*s**3 - 3*s**2 + 1
        h10 =    s**3 - 2*s**2 + s
        h01 = -2*s**3 + 3*s**2
        h11 =    s**3 -   s**2
        p = h00*p0 + h10*t0_scaled + h01*p1 + h11*t1_scaled
        pts_x.append(p[0])
        pts_y.append(p[1])

    return np.array(pts_x), np.array(pts_y)


def build_layer_loop(x_mm: np.ndarray, y_front: np.ndarray, y_back: float,
                     fillet_length: float = 3.0,
                     fillet_pts: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """
    One closed loop: patterned front, flat back, four rounded corners.

    The loop is walked front-left to front-right, up the right side, across the
    back right-to-left, down the left side, and closed back onto its start.
    """
    n = len(x_mm)
    if n < 4:
        raise ValueError(f"need at least 4 columns to build a loop, got {n}")

    x_left  = x_mm[0]
    x_right = x_mm[-1]

    # Where the patterned front face gives way to the corner fillets. Both
    # indices are clamped away from the ends because the tangents below are
    # one-sided differences: idx_c1 looks back to idx_c1 - 1, idx_c2 forward to
    # idx_c2 + 1. Unclamped, a fillet shorter than one grid column puts idx_c2
    # at the last element and the forward difference runs off the array - which
    # is exactly what happens on a coarse grid, where width/(n-1) grows past
    # fillet_length.
    idx_c1 = int(np.clip(np.searchsorted(x_mm, x_left + fillet_length), 1, n - 3))
    idx_c2 = int(np.clip(np.searchsorted(x_mm, x_right - fillet_length), idx_c1 + 1, n - 2))

    p0_c1 = np.array([x_mm[idx_c1], y_front[idx_c1]])
    t0_c1 = np.array([x_mm[idx_c1] - x_mm[idx_c1-1],
                      y_front[idx_c1] - y_front[idx_c1-1]])
    p1_c1 = np.array([x_left, y_front[0] + fillet_length])
    t1_c1 = np.array([0.0, 1.0])

    p0_c2 = np.array([x_mm[idx_c2], y_front[idx_c2]])
    t0_c2 = np.array([x_mm[idx_c2+1] - x_mm[idx_c2],
                      y_front[idx_c2+1] - y_front[idx_c2]])
    p1_c2 = np.array([x_right, y_front[-1] + fillet_length])
    t1_c2 = np.array([0.0, 1.0])

    p0_c3 = np.array([x_right, y_back - fillet_length])
    t0_c3 = np.array([0.0, 1.0])
    p1_c3 = np.array([x_right - fillet_length, y_back])
    t1_c3 = np.array([-1.0, 0.0])

    p0_c4 = np.array([x_left + fillet_length, y_back])
    t0_c4 = np.array([-1.0, 0.0])
    p1_c4 = np.array([x_left, y_back - fillet_length])
    t1_c4 = np.array([0.0, -1.0])

    x_loop, y_loop = [], []

    x_loop.extend(x_mm[idx_c1:idx_c2+1])
    y_loop.extend(y_front[idx_c1:idx_c2+1])

    fx, fy = hermite_fillet(p0_c2, t0_c2, p1_c2, t1_c2, n=fillet_pts)
    x_loop.extend(fx); y_loop.extend(fy)

    x_loop.extend([x_right, x_right])
    y_loop.extend([y_front[-1] + fillet_length, y_back - fillet_length])

    fx, fy = hermite_fillet(p0_c3, t0_c3, p1_c3, t1_c3, n=fillet_pts)
    x_loop.extend(fx); y_loop.extend(fy)

    x_loop.extend([x_right - fillet_length, x_left + fillet_length])
    y_loop.extend([y_back, y_back])

    fx, fy = hermite_fillet(p0_c4, t0_c4, p1_c4, t1_c4, n=fillet_pts)
    x_loop.extend(fx); y_loop.extend(fy)

    x_loop.extend([x_left, x_left])
    y_loop.extend([y_back - fillet_length, y_front[0] + fillet_length])

    fx, fy = hermite_fillet(p1_c1, -t1_c1, p0_c1, t0_c1, n=fillet_pts)
    x_loop.extend(fx); y_loop.extend(fy)

    x_loop.append(x_mm[idx_c1])
    y_loop.append(y_front[idx_c1])

    return np.array(x_loop), np.array(y_loop)


def build_layers(window: np.ndarray, section: SectionConfig, wall: WallConfig,
                 printer: PrintConfig, depth: DepthConfig,
                 fillet_pts: int = 20) -> list[Layer]:
    """
    A sampled window -> stack of printable loops, bottom to top.

    `window` has already been cut out of the infinite field by
    `field.sample_window`: one row per printed layer, values in [-1, 1]. Scale,
    position and the depth map were all applied there, so the only job left here
    is turning a height profile into closed toolpaths.

    Z starts at one layer height, not zero: the first pass is laid down with the
    nozzle one layer above the bed, so `layers[0].z == printer.layer_height`.
    This is the single place that decision is made — the exporter reads
    `Layer.z` rather than recomputing it, so the preview and the G-code cannot
    disagree about where a layer sits.
    """
    window = np.asarray(window, dtype=float)
    if window.ndim != 2:
        raise ValueError(f"window must be 2D, got shape {window.shape}")

    n_layers = layer_count(section.height_mm, printer.layer_height)
    if n_layers < 1:
        raise ValueError(
            f"section height {section.height_mm}mm is less than one "
            f"{printer.layer_height}mm layer"
        )
    if window.shape[0] != n_layers:
        raise ValueError(
            f"window has {window.shape[0]} rows but the section needs "
            f"{n_layers} layers — sample it with nrows=n_layers"
        )

    x_mm = np.linspace(0.0, section.width_mm, window.shape[1])
    y_back = wall.y_back_mm

    layers = []
    for i in range(n_layers):
        y_front = wall.y_front_center_mm + window[i, :] * depth.amplitude_mm
        x_loop, y_loop = build_layer_loop(
            x_mm, y_front, y_back,
            fillet_length=wall.fillet_length_mm,
            fillet_pts=fillet_pts,
        )
        layers.append(Layer(
            index=i,
            z=(i + 1) * printer.layer_height,
            x=x_loop,
            y=y_loop,
        ))
    return layers
