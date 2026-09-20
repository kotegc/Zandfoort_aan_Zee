# tests/test_field.py
"""
The infinite field and the windows cut from it.

These are the tests that matter most for this design: they pin down that
wavelength, depth and tile are genuinely independent of each other.

The first group validates the *measurement* against a field of known
wavelength. Without that, every later assertion about feature size would be
resting on an unverified ruler - which is exactly how the original bug survived.
"""
import numpy as np
import pytest

from conftest import measure_wavelength_mm, striped_field
from zandvoort.field import depth_map, sample_window

# The synthetic field holds exactly 7 periods across its tile. 42 solver units
# at wavelength 6 is a whole number of periods, so the field genuinely joins up
# at the wrap; 40 (the production default) is 6.67 periods, which leaves a seam -
# fine for a real solver field, which is periodic by construction, but not for a
# hand-built sinusoid.
PERIODS = 7
SOLVER_L = 42.0
SOLVER_WAVELENGTH = 6.0
N = 128

# Map that tile onto 210mm and one period comes out at 30mm.
DOMAIN_MM = 210.0
WAVELENGTH_MM = DOMAIN_MM / PERIODS


def a_field(n: int = N, angle: float = 0.0) -> np.ndarray:
    return striped_field(n, SOLVER_L, SOLVER_WAVELENGTH, angle)


def window_of(field, domain_mm=DOMAIN_MM, width_mm=200.0, height_mm=200.0,
              ox=0.0, oy=0.0, ncols=256, nrows=256):
    return sample_window(
        field, domain_mm=domain_mm, width_mm=width_mm, height_mm=height_mm,
        offset_x_mm=ox, offset_y_mm=oy, ncols=ncols, nrows=nrows)


# --- validate the ruler before using it -----------------------------------

@pytest.mark.parametrize("angle,name", [
    (0.0, "horizontal"), (np.pi / 4, "diagonal"), (np.pi / 2, "vertical"),
])
def test_measurement_recovers_a_known_wavelength(angle, name):
    """A 7-period field over a 210mm domain must measure ~30mm at any angle."""
    measured = measure_wavelength_mm(window_of(a_field(angle=angle)), 200.0, 200.0)
    assert measured == pytest.approx(WAVELENGTH_MM, rel=0.08), f"{name} stripes"


# --- scale is independent of everything else ------------------------------

@pytest.mark.parametrize("wavelength_mm", [15.0, 30.0, 60.0])
def test_domain_mm_sets_the_physical_wavelength(wavelength_mm):
    """
    The domain is the only thing the sampler scales by: a field of 7 periods
    stretched over 7 x W millimetres puts one period at W.

    Measured over a window holding exactly 10 periods, which puts the signal on
    an exact FFT bin so this asserts the real value rather than a neighbour.
    """
    span = 10 * wavelength_mm
    win = window_of(a_field(), domain_mm=PERIODS * wavelength_mm,
                    width_mm=span, height_mm=span)
    assert measure_wavelength_mm(win, span, span) == pytest.approx(
        wavelength_mm, rel=1e-6)


@pytest.mark.parametrize("width_mm,height_mm", [
    (120.0, 60.0), (300.0, 150.0), (600.0, 600.0), (150.0, 240.0), (90.0, 420.0),
])
def test_wavelength_does_not_depend_on_the_tile(width_mm, height_mm):
    """
    The original bug: feature size was width_mm / 6.67, so changing the wall
    silently changed the design. It must now be fixed by the domain alone,
    whatever the tile's size or shape.
    """
    win = window_of(a_field(angle=0.0), width_mm=width_mm, height_mm=height_mm)
    assert measure_wavelength_mm(win, width_mm, height_mm) == pytest.approx(
        WAVELENGTH_MM, rel=1e-6)


def test_a_non_square_tile_does_not_distort_the_pattern():
    """
    The other half of the original bug: a square field stretched onto a
    non-square wall squashed the pattern by the aspect ratio.
    """
    field = a_field(angle=np.pi / 4)
    wide = measure_wavelength_mm(window_of(field, width_mm=300.0, height_mm=100.0),
                                 300.0, 100.0)
    tall = measure_wavelength_mm(window_of(field, width_mm=100.0, height_mm=300.0),
                                 100.0, 300.0)
    assert wide == pytest.approx(tall, rel=0.1)


def test_sample_spacing_is_equal_on_both_axes():
    """Isotropy is structural: both axes divide by the same domain_mm."""
    # A square window of a 45-degree stripe field must be symmetric under
    # transposition.
    win = window_of(a_field(angle=np.pi / 4), width_mm=120.0, height_mm=120.0,
                    ncols=128, nrows=128)
    assert np.allclose(win, win.T, atol=1e-9)


# --- the field is infinite ------------------------------------------------

def test_offset_moves_the_window():
    a = window_of(a_field(), ncols=64, nrows=64)
    b = window_of(a_field(), ox=7.5, ncols=64, nrows=64)
    assert np.abs(a - b).mean() > 1e-3


def test_offset_by_one_domain_wraps_seamlessly():
    """Sliding by exactly one domain must land on precisely the same pattern."""
    a = window_of(a_field(), ncols=64, nrows=64)
    b = window_of(a_field(), ox=DOMAIN_MM, oy=DOMAIN_MM, ncols=64, nrows=64)
    assert np.abs(a - b).max() < 1e-12


def test_negative_offset_wraps_too():
    a = window_of(a_field(), ncols=64, nrows=64)
    b = window_of(a_field(), ox=-DOMAIN_MM, ncols=64, nrows=64)
    assert np.abs(a - b).max() < 1e-12


def test_a_window_larger_than_the_domain_repeats():
    """
    Not a sampler defect - the domain is finite, so a big window tiles. This is
    why `JobConfig.validate` rejects a tile wider than domain_mm.

    Sampling includes the endpoint, so 129 columns across two domains put
    column 64 exactly one domain from column 0.
    """
    win = window_of(a_field(angle=np.pi / 3), width_mm=2 * DOMAIN_MM,
                    height_mm=DOMAIN_MM, ncols=129, nrows=65)
    assert np.abs(win[:, :65] - win[:, 64:]).max() < 1e-9


# --- depth is independent of the window -----------------------------------

@pytest.mark.parametrize("relief_mm", [1.0, 3.0, 12.5])
def test_depth_map_reaches_exactly_the_requested_relief(relief_mm):
    """The field's own range is mapped onto +/- relief_mm, whatever it was."""
    for scale in (0.01, 1.0, 400.0):
        d = depth_map(a_field() * scale, relief_mm)
        assert d.min() == pytest.approx(-relief_mm, abs=1e-12)
        assert d.max() == pytest.approx(relief_mm, abs=1e-12)


def test_depth_map_does_not_clip():
    """
    Regression guard. Percentile normalization used to clamp at the 5th and
    95th percentiles, flattening 10% of every field onto the rails so that
    every crest and trough printed as a plateau.
    """
    d = depth_map(a_field(angle=np.pi / 5), 3.0)
    on_a_rail = np.mean(np.abs(np.abs(d) - 3.0) < 1e-9)
    assert on_a_rail < 0.001, f"{on_a_rail:.1%} of the field is flat"


def test_depth_map_is_linear_in_the_relief():
    raw = a_field(angle=np.pi / 5)
    assert depth_map(raw, 5.0) == pytest.approx(depth_map(raw, 3.0) * 5.0 / 3.0)


def test_an_offset_field_maps_to_the_same_relief():
    """Only the range matters, not where it sits - Gray-Scott's V is all
    positive while Swift-Hohenberg straddles zero."""
    raw = a_field()
    assert depth_map(raw + 100.0, 3.0) == pytest.approx(depth_map(raw, 3.0))


def test_a_flat_field_maps_to_the_midpoint():
    d = depth_map(np.full((8, 8), 7.0), 3.0)
    assert np.all(d == 0.0)


def test_a_point_keeps_its_depth_when_the_window_moves():
    """
    The reason depth is mapped before cutting rather than after. Two windows
    that overlap must agree about the overlapping region - percentile-normalizing
    each crop separately would make the same feature a different depth depending
    on what else was in frame.
    """
    d = depth_map(a_field(angle=np.pi / 5), 3.0)
    # Window B starts 30mm right of A; A's samples from 30mm on are B's from 0.
    a = window_of(d, width_mm=120.0, height_mm=60.0, ncols=5, nrows=3, ox=0.0)
    b = window_of(d, width_mm=120.0, height_mm=60.0, ncols=5, nrows=3, ox=30.0)
    assert a[:, 1] == pytest.approx(b[:, 0])


# --- solver resolution is a cost knob, not a design knob -------------------

def test_solver_resolution_does_not_change_the_wavelength():
    mc = measure_wavelength_mm(window_of(a_field(64)), 200.0, 200.0)
    mf = measure_wavelength_mm(window_of(a_field(256)), 200.0, 200.0)
    assert mc == pytest.approx(mf, rel=0.02)


# --- guard rails ----------------------------------------------------------

def test_window_shape_is_what_was_asked_for():
    assert window_of(a_field(), ncols=37, nrows=11).shape == (11, 37)


@pytest.mark.parametrize("kwargs,match", [
    (dict(domain_mm=0.0), "domain_mm must be positive"),
    (dict(domain_mm=-5.0), "domain_mm must be positive"),
    (dict(ncols=1), "at least 2x2"),
    (dict(nrows=1), "at least 2x2"),
])
def test_nonsense_inputs_are_rejected(kwargs, match):
    base = dict(domain_mm=DOMAIN_MM, width_mm=100.0, height_mm=100.0,
                ncols=16, nrows=16)
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        sample_window(a_field(32), **base)


def test_a_1d_field_is_rejected():
    with pytest.raises(ValueError, match="2D"):
        sample_window(np.zeros(10), domain_mm=DOMAIN_MM, width_mm=10.0,
                      height_mm=10.0, ncols=4, nrows=4)
