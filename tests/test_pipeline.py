# tests/test_pipeline.py
"""
Composition: what `pipeline` decides to pass to the layers below it.

`test_field.py` pins that `sample_window` is isotropic. These pin that
`pipeline.cut` actually calls it that way - which is where the old distortion
lived, because two of the three models were handed a square patch and printed
it across a non-square wall.
"""
import numpy as np
import pytest

from conftest import measure_wavelength_mm, striped_field
from zandvoort import pipeline
from zandvoort.config import JobConfig, ModelConfig, PrintConfig, TileConfig

ALL_MODELS = ["swift_hohenberg", "kuramoto_sivashinsky", "gray_scott"]

# A field of 7 known periods, mapped onto a 210mm domain -> 30mm wavelength.
DOMAIN_MM = 210.0
WAVELENGTH_MM = 30.0
LAYER_HEIGHT = 0.5


def a_field(angle=np.pi / 4):
    return striped_field(96, 42.0, 6.0, angle)


def a_job(name, width_mm, height_mm):
    return JobConfig(
        model=ModelConfig(name=name, domain_mm=DOMAIN_MM,
                          wavelength_mm=WAVELENGTH_MM),
        tile=TileConfig(width_mm=width_mm, height_mm=height_mm, resolution=160),
        printer=PrintConfig(layer_height=LAYER_HEIGHT),
    )


def sampled_height_mm(job):
    """Rows are one layer apart, so n rows span (n - 1) layer heights."""
    return (job.n_layers - 1) * job.printer.layer_height


@pytest.mark.parametrize("name", ALL_MODELS)
def test_cut_does_not_distort_a_non_square_tile(name):
    """
    The old behaviour, for every model but swift_hohenberg: a square patch
    stretched across the tile, measured at 1.67x on a 3:1 wall.
    """
    raw = a_field()
    wide_job = a_job(name, 210.0, 70.0)
    tall_job = a_job(name, 70.0, 210.0)

    _, wide = pipeline.cut(wide_job, raw)
    _, tall = pipeline.cut(tall_job, raw)

    mw = measure_wavelength_mm(wide, 210.0, sampled_height_mm(wide_job))
    mt = measure_wavelength_mm(tall, 70.0, sampled_height_mm(tall_job))
    assert mw == pytest.approx(mt, rel=0.1)


@pytest.mark.parametrize("name", ALL_MODELS)
def test_cut_honours_the_offsets_for_every_model(name):
    """They used to be hardcoded to zero on the two non-wavelength models."""
    raw = a_field()
    here = a_job(name, 210.0, 70.0)
    moved = JobConfig(model=here.model, printer=here.printer,
                      tile=TileConfig(width_mm=210.0, height_mm=70.0,
                                      resolution=160, offset_x_mm=17.0))
    _, a = pipeline.cut(here, raw)
    _, b = pipeline.cut(moved, raw)
    assert np.abs(a - b).mean() > 1e-3


@pytest.mark.parametrize("name", ALL_MODELS)
def test_cut_gives_one_row_per_printed_layer(name):
    job = a_job(name, 210.0, 70.0)
    _, window = pipeline.cut(job, a_field())
    assert window.shape == (job.n_layers, job.tile.resolution)


def test_rows_are_sampled_one_layer_height_apart():
    """
    Horizontal and vertical scale must agree. Sampling the full tile height
    over n rows would space them height/(n-1), not layer_height, compressing
    the pattern vertically by 0.25% at the shipped settings.
    """
    job = a_job("swift_hohenberg", 210.0, 70.0)
    # A 45-degree field is symmetric under transposition only if both axes use
    # the same millimetres per sample. Width is set to the height the rows
    # actually span, and the column count to the row count, so any mismatch
    # between the two spacings breaks the symmetry.
    square = JobConfig(
        model=job.model, printer=job.printer,
        tile=TileConfig(width_mm=sampled_height_mm(job),
                        height_mm=70.0, resolution=job.n_layers))
    _, win = pipeline.cut(square, a_field(angle=np.pi / 4))
    assert win.shape[0] == win.shape[1]
    assert np.allclose(win, win.T, atol=1e-9)


def test_solve_refuses_a_diverged_field(monkeypatch):
    """
    Two of three solvers hardcode status "OK", so a non-finite field used to
    travel all the way to the G-code and come out as literal 'Xnan'.
    """
    from zandvoort import models

    def diverged(model, n, overrides=None):
        field = np.full((n, n), np.nan)
        return field, {"model": model.name, "status": "OK"}

    monkeypatch.setattr(models, "solve", diverged)
    with pytest.raises(RuntimeError, match="non-finite"):
        pipeline.solve(JobConfig(model=ModelConfig(solver_n=16)))


def test_build_refuses_a_non_finite_window():
    """The second guard, at the entry to geometry, in case a caller skips solve."""
    job = a_job("swift_hohenberg", 210.0, 70.0)
    window = np.full((job.n_layers, job.tile.resolution), np.nan)
    with pytest.raises(ValueError, match="non-finite"):
        pipeline.build(job, window)
