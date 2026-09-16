# src/zandvoort/solvers/gray_scott/solver.py
from typing import Literal

import numpy as np

# Boundary handling for the Laplacian. "wrap" makes the domain a torus (the
# pattern tiles seamlessly); "reflect" mirrors at the edges (a bounded patch).
BCMode = Literal["wrap", "reflect"]

# Fraction of cells seeded into the opposite state to kick off the reaction —
# see `seed_fields`.
_SEED_FRACTION = 0.05


def _lap9(field: np.ndarray, bc_mode: BCMode) -> np.ndarray:
    """
    Nine-point discrete Laplacian.

    The five-point stencil (N/S/E/W only) is cheaper but its error is
    direction-dependent, which on a pattern-formation model shows up as
    structures visibly aligned to the grid axes. Including the four diagonals
    with weights 1/20 (diagonals) and 1/5 (edges) against a centre of -1 makes
    the operator very nearly isotropic, so emergent patterns pick their own
    orientation instead of inheriting the grid's.
    """
    if bc_mode == "wrap":
        c = field
        n  = np.roll(c, -1, 0)
        s  = np.roll(c,  1, 0)
        e  = np.roll(c, -1, 1)
        w  = np.roll(c,  1, 1)
        ne = np.roll(n, -1, 1)
        nw = np.roll(n,  1, 1)
        se = np.roll(s, -1, 1)
        sw = np.roll(s,  1, 1)
    else:  # reflect
        p  = np.pad(field, 1, mode="reflect")
        c  = p[1:-1, 1:-1]
        n  = p[0:-2, 1:-1]
        s  = p[2:,   1:-1]
        e  = p[1:-1, 2:  ]
        w  = p[1:-1, 0:-2]
        ne = p[0:-2, 2:  ]
        nw = p[0:-2, 0:-2]
        se = p[2:,   2:  ]
        sw = p[2:,   0:-2]

    return (
        0.05 * (ne + nw + se + sw) +   # diagonals, 1/20 each
        0.20 * (n + s + e + w) -       # edge neighbours, 1/5 each
        1.00 * c                       # centre; the eight weights sum to 1
    )


def seed_fields(N: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Initial U/V concentration fields.

    Gray-Scott needs a perturbation to grow from: U saturated everywhere, V
    absent, and a scattered ~5% of cells flipped to the opposite state to give
    the reaction somewhere to start. A perfectly uniform field is a fixed point
    and would never develop a pattern.
    """
    U = np.ones((N, N))
    V = np.zeros((N, N))
    mask = rng.random((N, N)) < _SEED_FRACTION
    U[mask] = 0.0
    V[mask] = 1.0
    return U, V


def solve_gray_scott(N: int = 256, steps: int = 6000, dt: float = 0.5,
                      Du: float = 1.0, Dv: float = 0.5, F: float = 0.0367, K: float = 0.0649,
                      seed: int = 5, noise: float = 0.05, bc_mode: BCMode = "wrap",
                      clamp: bool = False) -> tuple[np.ndarray, dict]:
    """
    Gray-Scott reaction-diffusion (explicit Euler, nine-point Laplacian):
        U_t = Du*lap(U) - U*V^2 + F*(1 - U)
        V_t = Dv*lap(V) + U*V^2 - (F + K)*V

    F (feed) and K (kill) are the parameters that select which pattern regime
    appears; the defaults sit in the stripe/labyrinth region that resembles
    sand ripples.

    Returns (V, info) where V is the V field as an NxN numpy array and
    info is {"model", "status", ...params used}.
    All parameters have defaults matching the original Hops component.
    """
    N = int(N)
    rng = np.random.default_rng(seed)
    U, V = seed_fields(N, rng)

    if noise > 0:
        eps = noise * (rng.random((N, N)) - 0.5)
        V += eps
        U -= eps

    for _ in range(steps):
        Lu = _lap9(U, bc_mode)
        Lv = _lap9(V, bc_mode)
        UVV = U * V * V
        U = U + dt * (Du * Lu - UVV + F * (1 - U))
        V = V + dt * (Dv * Lv + UVV - (F + K) * V)
        if clamp:
            U = np.clip(U, 0, 1)
            V = np.clip(V, 0, 1)

    info = {
        "model": "gray_scott",
        "status": "OK",
        "N": N, "steps": int(steps), "dt": float(dt),
        "Du": float(Du), "Dv": float(Dv), "F": float(F), "K": float(K),
        "seed": int(seed), "noise": float(noise), "bc_mode": bc_mode,
        "clamp": bool(clamp),
    }
    return V, info
