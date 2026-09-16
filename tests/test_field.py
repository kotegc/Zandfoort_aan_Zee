# tests/test_field.py
"""
The infinite field and the windows cut from it.

These are the tests that matter most for this design: they pin down that scale,
depth and section are genuinely independent of each other, which is the property
the whole restructure exists to provide.

The first group validates the *measurement* against a field of known
wavelength. Without that, every later assertion about ripple size would be
resting on an unverified ruler - which is exactly how the original bug survived.
"""
import numpy as np
import pytest

from conftest import measure_wavelength_mm, striped_field
from zandvoort.field import DEFAULT_SOLVER_WAVELENGTH, depth_map, sample_window

# 42 units is exactly 7 wavelengths of 6, so the synthetic test field genuinely
# joins up at the wrap. 40 (the production default) is 6.67 wavelengths, which
# leaves a seam - fine for a real solver field, whose content is periodic by
# construction, but not for a hand-built sinusoid.
L = 42.0
N = 128
# One period of the field in millimetres, at the 30mm ripple size used below.
PERIOD_MM = L * 30.0 / DEFAULT_SOLVER_WAVELENGTH   # 210mm


def window_of(field, scale_mm=30.0, width_mm=200.0, height_mm=200.0,
              ox=0.0, oy=0.0, ncols=256, nrows=256):
    return sample_window(
        field, L=L, scale_mm=scale_mm,
        width_mm=width_mm, height_mm=height_mm,
        offset_x_mm=ox, offset_y_mm=oy, ncols=ncols, nrows=nrows)


# --- validate the ruler before using it -----------------------------------

@pytest.mark.parametrize("angle,name", [
    (0.0, "horizontal"), (np.pi / 4, "diagonal"), (np.pi / 2, "vertical"),
])
def test_measurement_recovers_a_known_wavelength(angle, name):
    """
    A field whose wavelength is exactly 6 solver units, sampled at 30mm per
    ripple, must measure ~30mm whatever the stripe orientation.
    """
    field = striped_field(N, L, DEFAULT_SOLVER_WAVELENGTH, angle)
    measured = measure_wavelength_mm(window_of(field), 200.0, 200.0)
    assert measured == pytest.approx(30.0, rel=0.08), f"{name} stripes"


# --- scale is independent of everything else ------------------------------

@pytest.mark.parametrize("scale_mm", [15.0, 30.0, 60.0])
def test_scale_mm_sets_the_physical_ripple_size(scale_mm):
    """
    Measured over a window holding exactly 10 ripples. Sizing the window to the
    wavelength puts the signal on an exact FFT bin, so this asserts the real
    value rather than a quantized neighbour.
    """
    field = striped_field(N, L, DEFAULT_SOLVER_WAVELENGTH)
    span = 10 * scale_mm
    win = window_of(field, scale_mm=scale_mm, width_mm=span, height_mm=span)
    assert measure_wavelength_mm(win, span, span) == pytest.approx(scale_mm, rel=1e-6)


@pytest.mark.parametrize("width_mm,height_mm", [
    (120.0, 60.0), (300.0, 150.0), (600.0, 600.0), (150.0, 240.0), (90.0, 420.0),
])
def test_ripple_size_does_not_depend_on_the_section(width_mm, height_mm):
    """
    The original bug: ripple size was width_mm / 6.67, so changing the wall
    silently changed the design. It must now be fixed at scale_mm whatever the
    section's size or shape.

    Horizontal stripes and widths that are whole multiples of 30mm keep the
    signal on an exact bin, so any deviation here is real rather than measurement
    noise.
    """
    field = striped_field(N, L, DEFAULT_SOLVER_WAVELENGTH, angle=0.0)
    win = window_of(field, width_mm=width_mm, height_mm=height_mm)
    assert measure_wavelength_mm(win, width_mm, height_mm) == pytest.approx(30.0, rel=1e-6)


def test_a_non_square_section_does_not_distort_the_pattern():
    """
    The other half of the original bug: a square field stretched onto a
    non-square wall squashed the ripples by the aspect ratio. Sampling a
    circularly symmetric pattern must now give the same wavelength whichever way
    the section is elongated.
    """
    field = striped_field(N, L, DEFAULT_SOLVER_WAVELENGTH, angle=np.pi / 4)
    wide = measure_wavelength_mm(window_of(field, width_mm=300.0, height_mm=100.0),
                                 300.0, 100.0)
    tall = measure_wavelength_mm(window_of(field, width_mm=100.0, height_mm=300.0),
                                 100.0, 300.0)
    assert wide == pytest.approx(tall, rel=0.1)


def test_sample_spacing_is_equal_on_both_axes():
    """Isotropy is structural: both axes use the same mm-to-units factor."""
    field = striped_field(N, L, DEFAULT_SOLVER_WAVELENGTH, angle=np.pi / 4)
    # A square section sampled squarely must be symmetric under transposition
    # for a 45-degree stripe field.
    win = window_of(field, width_mm=120.0, height_mm=120.0, ncols=128, nrows=128)
    assert np.allclose(win, win.T, atol=1e-9)


# --- the field is infinite ------------------------------------------------

def test_offset_moves_the_window():
    field = striped_field(N, L, DEFAULT_SOLVER_WAVELENGTH)
    a = window_of(field, ncols=64, nrows=64)
    b = window_of(field, ox=7.5, ncols=64, nrows=64)
    assert np.abs(a - b).mean() > 1e-3


def test_offset_by_one_period_wraps_seamlessly():
    """
    Sliding by exactly one period must land on precisely the same pattern.
    This is what lets sections larger than the solved domain tile without a seam.
    """
    field = striped_field(N, L, DEFAULT_SOLVER_WAVELENGTH)
    a = window_of(field, ncols=64, nrows=64)
    b = window_of(field, ox=PERIOD_MM, oy=PERIOD_MM, ncols=64, nrows=64)
    assert np.abs(a - b).max() < 1e-12


def test_negative_offset_wraps_too():
    field = striped_field(N, L, DEFAULT_SOLVER_WAVELENGTH)
    a = window_of(field, ncols=64, nrows=64)
    b = window_of(field, ox=-PERIOD_MM, ncols=64, nrows=64)
    assert np.abs(a - b).max() < 1e-12


def test_a_section_larger_than_the_domain_repeats():
    """
    Not a defect - the solver domain is finite, so a big section tiles.

    Sampling includes the endpoint, so 129 columns across two periods put
    column 64 exactly one period from column 0. Using 128 would space the
    samples over 127 intervals and compare points that are not a period apart.
    """
    field = striped_field(N, L, DEFAULT_SOLVER_WAVELENGTH, angle=np.pi / 3)
    win = window_of(field, width_mm=2 * PERIOD_MM, height_mm=PERIOD_MM,
                    ncols=129, nrows=65)
    assert np.abs(win[:, :65] - win[:, 64:]).max() < 1e-9


# --- depth is independent of the section ----------------------------------

def test_depth_map_is_computed_over_the_whole_field():
    raw = striped_field(N, L, DEFAULT_SOLVER_WAVELENGTH) * 4.0
    d = depth_map(raw)
    assert d.min() == pytest.approx(-1.0, abs=0.05)
    assert d.max() == pytest.approx(1.0, abs=0.05)


def test_a_point_keeps_its_depth_when_the_window_moves():
    """
    The reason depth is mapped before cutting rather than after. Two windows
    that overlap must agree about the overlapping region - percentile-normalizing
    each crop separately would make the same ripple a different depth depending
    on what else was in frame.
    """
    raw = striped_field(N, L, DEFAULT_SOLVER_WAVELENGTH, angle=np.pi / 5)
    d = depth_map(raw)
    # Window B starts 30mm right of A; A's samples from 30mm on are B's from 0.
    a = window_of(d, width_mm=120.0, height_mm=60.0, ncols=5, nrows=3, ox=0.0)
    b = window_of(d, width_mm=120.0, height_mm=60.0, ncols=5, nrows=3, ox=30.0)
    assert a[:, 1] == pytest.approx(b[:, 0])


# --- solver resolution is a cost knob, not a design knob -------------------

def test_solver_resolution_does_not_change_the_ripple_size():
    coarse = striped_field(64, L, DEFAULT_SOLVER_WAVELENGTH)
    fine = striped_field(256, L, DEFAULT_SOLVER_WAVELENGTH)
    mc = measure_wavelength_mm(window_of(coarse), 200.0, 200.0)
    mf = measure_wavelength_mm(window_of(fine), 200.0, 200.0)
    assert mc == pytest.approx(mf, rel=0.02)


# --- guard rails ----------------------------------------------------------

def test_window_shape_is_what_was_asked_for():
    field = striped_field(N, L, DEFAULT_SOLVER_WAVELENGTH)
    assert window_of(field, ncols=37, nrows=11).shape == (11, 37)


@pytest.mark.parametrize("kwargs,match", [
    (dict(L=0.0), "L must be positive"),
    (dict(scale_mm=0.0), "scale_mm must be positive"),
    (dict(ncols=1), "at least 2x2"),
    (dict(nrows=1), "at least 2x2"),
])
def test_nonsense_inputs_are_rejected(kwargs, match):
    field = striped_field(32, L, DEFAULT_SOLVER_WAVELENGTH)
    base = dict(L=L, scale_mm=30.0, width_mm=100.0, height_mm=100.0,
                ncols=16, nrows=16)
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        sample_window(field, **base)


def test_a_1d_field_is_rejected():
    with pytest.raises(ValueError, match="2D"):
        sample_window(np.zeros(10), L=L, scale_mm=30.0, width_mm=10.0,
                      height_mm=10.0, ncols=4, nrows=4)
