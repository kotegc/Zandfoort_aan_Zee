# src/zandvoort/solvers/swift_hohenberg/solver.py
import numpy as np


def _ridge_shape(phi: np.ndarray, a2: float = 0.22, a3: float = 0.10) -> np.ndarray:
    """Sharpen mid-slopes and flatten crests by adding two harmonics."""
    return np.sin(phi) + a2 * np.sin(2.0 * phi) + a3 * np.sin(3.0 * phi)


def solve_swift_hohenberg(N: int = 256, L: float = 40.0, steps: int = 2000, dt: float = 0.02,
                          wavelength: float = 6.0, r: float = 0.35, gamma: float = 1.0,
                          seed: int = 0, ridge: bool = True,
                          a2: float = 0.22, a3: float = 0.10) -> tuple[np.ndarray, dict]:
    """
    Swift-Hohenberg (spectral, semi-implicit Euler):
        u_t = r*u - (k0^2 + laplacian)^2 u - gamma*u^3

    Returns (u, info), u being an NxN array.
    """
    N          = int(N)
    steps      = int(steps)
    L          = float(L)
    dt         = float(dt)
    wavelength = float(wavelength)
    r          = float(r)
    gamma      = float(gamma)
    seed       = int(seed)
    a2         = float(a2)
    a3         = float(a3)

    dx = L / N
    k0 = 2.0 * np.pi / wavelength
    rng = np.random.default_rng(seed)

    kx = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    KX, KY = np.meshgrid(kx, ky, indexing="xy")
    K2 = KX**2 + KY**2
    # Fourier symbol of (k0^2 + laplacian)^2, since laplacian -> -K2.
    Lk = (k0**2 - K2)**2

    u = 0.01 * rng.standard_normal((N, N))

    # The stiff linear term goes implicit, the cubic explicit - the standard
    # split, and what lets dt stay this large.
    for _ in range(steps):
        Uhat = np.fft.fft2(u)
        rhs  = Uhat + dt * np.fft.fft2(r * u - gamma * u**3)
        u    = np.fft.ifft2(rhs / (1.0 + dt * Lk)).real

    if ridge:
        u = _ridge_shape(u, a2=a2, a3=a3)

    info = {
        "model": "swift_hohenberg",
        "status": "OK",
        "N": N, "L": L, "steps": steps, "dt": dt,
        "wavelength": wavelength, "r": r, "gamma": gamma, "seed": seed,
        "ridge": bool(ridge), "a2": a2, "a3": a3,
        "min": float(np.min(u)), "max": float(np.max(u)),
    }
    return u, info
