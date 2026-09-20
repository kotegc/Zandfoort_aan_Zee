# tests/conftest.py
"""
Shared fixtures.

Everything here is deliberately tiny. The tests are about configuration,
sampling, geometry and export, so they use closed-form fields and small
tiles rather than running a solver at print resolution.
"""
from pathlib import Path

import numpy as np
import pytest

from zandvoort.config import (
    DepthConfig,
    JobConfig,
    ModelConfig,
    PrintConfig,
    TileConfig,
    WallConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# 3mm tall at 0.3mm layers = 10 layers. Enough to check ordering and spacing,
# small enough that a full build is instant.
TEST_LAYERS = 10
TEST_COLUMNS = 60
TEST_RELIEF_MM = 3.0

# A preset small enough to solve in the time a test should take. The real
# presets/default.toml is a ten-second solve at print resolution.
TINY_PRESET = """
[model]
name          = "swift_hohenberg"
wavelength_mm = 30.0
domain_mm     = 120.0
solver_n      = 32
steps         = 5
seed          = 0

[model.params]
r     = 0.35
ridge = true

[tile]
width_mm   = 120.0
height_mm  = 3.0
resolution = 60

[depth]
relief_mm = 3.0

[wall]
depth_mm          = 20.0
y_front_center_mm = 20.0
fillet_length_mm  = 3.0

[printer]
layer_height = 0.3
"""


@pytest.fixture
def presets_dir(tmp_path) -> Path:
    """A presets directory holding one fast preset named `tiny`."""
    d = tmp_path / "presets"
    d.mkdir()
    (d / "tiny.toml").write_text(TINY_PRESET, encoding="utf-8")
    return d


@pytest.fixture
def tile() -> TileConfig:
    return TileConfig(
        width_mm=120.0, height_mm=3.0, resolution=TEST_COLUMNS)


@pytest.fixture
def wall() -> WallConfig:
    return WallConfig(depth_mm=20.0, y_front_center_mm=20.0, fillet_length_mm=3.0)


@pytest.fixture
def printer() -> PrintConfig:
    return PrintConfig(layer_height=0.3)


@pytest.fixture
def depth_cfg() -> DepthConfig:
    return DepthConfig(relief_mm=TEST_RELIEF_MM)


@pytest.fixture
def job(tile, wall, printer, depth_cfg) -> JobConfig:
    return JobConfig(
        model=ModelConfig(domain_mm=120.0, solver_n=32, steps=5),
        tile=tile, wall=wall, printer=printer, depth=depth_cfg)


@pytest.fixture
def window() -> np.ndarray:
    """A smooth window, one row per layer, in millimetres of relief."""
    return make_window(TEST_LAYERS, TEST_COLUMNS)


def make_window(rows: int, cols: int, relief_mm: float = TEST_RELIEF_MM) -> np.ndarray:
    """A closed-form stand-in for a sampled window, in millimetres."""
    y, x = np.meshgrid(
        np.linspace(0, 2 * np.pi, rows),
        np.linspace(0, 6 * np.pi, cols),
        indexing="ij",
    )
    return np.sin(x) * np.cos(y) * relief_mm


def striped_field(n: int, L: float, wavelength: float, angle: float = 0.0) -> np.ndarray:
    """
    A periodic field of exactly known wavelength, for validating measurement.

    Sampled at `n` cells over `L` units so it tiles the way real solver output
    does. `L` must be a whole number of wavelengths, or the field does not
    actually join up at the wrap and the seam shows up as a spurious frequency -
    which silently corrupts any wavelength measured across more than one period.
    """
    periods = L / wavelength
    if abs(periods - round(periods)) > 1e-9:
        raise ValueError(
            f"L={L} is {periods:.4f} wavelengths of {wavelength} - not periodic. "
            f"Pick an L that is a whole multiple, e.g. {round(periods) * wavelength}."
        )
    coords = np.arange(n) * L / n
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    k = 2 * np.pi / wavelength
    return np.sin(k * (np.cos(angle) * xx + np.sin(angle) * yy))


def measure_wavelength_mm(window: np.ndarray, width_mm: float, height_mm: float) -> float:
    """
    Physical wavelength of a window, from its dominant 2D wavevector.

    A per-axis FFT would report stripe *orientation* rather than wavelength, so
    this takes the 2D peak and converts it through both spans. Expect a few
    percent of error from FFT bin quantization when the window is not a whole
    number of periods - `test_field.py` pins that down against a known field
    before relying on it.
    """
    s = window - window.mean()
    power = np.abs(np.fft.fft2(s)) ** 2
    nrows, ncols = window.shape
    iy, ix = np.unravel_index(power.argmax(), power.shape)
    ky = iy if iy <= nrows // 2 else iy - nrows     # cycles across the height
    kx = ix if ix <= ncols // 2 else ix - ncols     # cycles across the width
    cycles_per_mm = np.hypot(kx / width_mm, ky / height_mm)
    return 1.0 / cycles_per_mm
