# tests/test_geometry.py
import numpy as np
import pytest

from conftest import TEST_COLUMNS, TEST_LAYERS, TEST_RELIEF_MM, make_window
from zandvoort.geometry import Layer, build_layers, hermite_fillet


# --- hermite_fillet -------------------------------------------------------

def test_fillet_starts_and_ends_where_asked():
    x, y = hermite_fillet((0.0, 0.0), (1.0, 0.0), (10.0, 10.0), (0.0, 1.0), n=20)
    assert (x[0], y[0]) == pytest.approx((0.0, 0.0))
    assert (x[-1], y[-1]) == pytest.approx((10.0, 10.0))


def test_fillet_returns_n_plus_one_points():
    x, y = hermite_fillet((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), n=20)
    assert len(x) == len(y) == 21


def test_fillet_ignores_tangent_magnitude():
    """Tangents are normalized, so only their direction should matter."""
    a = hermite_fillet((0.0, 0.0), (1.0, 0.0), (10.0, 10.0), (0.0, 1.0), n=12)
    b = hermite_fillet((0.0, 0.0), (99.0, 0.0), (10.0, 10.0), (0.0, 7.0), n=12)
    assert a[0] == pytest.approx(b[0])
    assert a[1] == pytest.approx(b[1])


def test_fillet_leaves_along_its_start_tangent():
    x, y = hermite_fillet((0.0, 0.0), (1.0, 0.0), (10.0, 10.0), (0.0, 1.0), n=50)
    # The first step should be essentially horizontal.
    assert abs(y[1] - y[0]) < abs(x[1] - x[0]) * 0.1


# --- build_layers ---------------------------------------------------------

def test_one_layer_per_printed_layer(window, tile, wall, printer):
    layers = build_layers(window, tile, wall, printer)
    assert len(layers) == TEST_LAYERS


def test_every_loop_closes(window, tile, wall, printer):
    """The exporter emits a final move back to the start; it must be a short one."""
    for layer in build_layers(window, tile, wall, printer):
        gap = np.hypot(layer.x[0] - layer.x[-1], layer.y[0] - layer.y[-1])
        assert gap < 1e-9, f"layer {layer.index} does not close (gap {gap})"


def test_point_count_is_the_same_on_every_layer(window, tile, wall, printer):
    counts = {len(layer) for layer in build_layers(window, tile, wall, printer)}
    assert len(counts) == 1


def test_z_starts_at_one_layer_height_not_zero(window, tile, wall, printer):
    """The first pass is laid down with the nozzle one layer above the bed."""
    layers = build_layers(window, tile, wall, printer)
    assert layers[0].z == pytest.approx(printer.layer_height)


def test_z_is_monotonic_and_evenly_spaced(window, tile, wall, printer):
    layers = build_layers(window, tile, wall, printer)
    steps = np.diff([layer.z for layer in layers])
    assert np.all(steps > 0)
    assert steps == pytest.approx(printer.layer_height)


def test_top_layer_matches_the_section_height(window, tile, wall, printer):
    layers = build_layers(window, tile, wall, printer)
    assert layers[-1].z == pytest.approx(tile.height_mm)


def test_layer_indices_are_sequential(window, tile, wall, printer):
    layers = build_layers(window, tile, wall, printer)
    assert [layer.index for layer in layers] == list(range(len(layers)))


def test_loop_stays_within_the_section_footprint(window, tile, wall, printer):
    for layer in build_layers(window, tile, wall, printer):
        assert layer.x.min() >= -1e-9
        assert layer.x.max() <= tile.width_mm + 1e-9
        # Y spans the patterned front face through to the flat back.
        assert layer.y.min() >= wall.y_front_center_mm - TEST_RELIEF_MM - 1e-9
        assert layer.y.max() <= wall.y_back_mm + 1e-9


def test_back_face_is_flat_at_y_back(window, tile, wall, printer):
    for layer in build_layers(window, tile, wall, printer):
        assert layer.y.max() == pytest.approx(wall.y_back_mm)


def test_the_window_is_taken_as_millimetres_not_rescaled(tile, wall, printer):
    """
    build_layers no longer applies a depth: field.depth_map already mapped the
    field's range onto millimetres, so the window is added to the front centre
    as it stands.
    """
    deep = make_window(TEST_LAYERS, TEST_COLUMNS, relief_mm=5.0)
    shallow = make_window(TEST_LAYERS, TEST_COLUMNS, relief_mm=1.0)

    def front_min(window):
        return min(layer.y.min()
                   for layer in build_layers(window, tile, wall, printer))

    assert front_min(deep) == pytest.approx(wall.y_front_center_mm + deep.min())
    assert front_min(shallow) == pytest.approx(wall.y_front_center_mm + shallow.min())


def test_a_fillet_finer_than_the_grid_does_not_overrun(tile, wall, printer):
    """
    Regression guard. The corner tangents are one-sided differences, so an
    unclamped index at the end of a row runs off the array. A coarse window puts
    the fillet there: 60mm across 10 columns is 6.67mm per column, wider than the
    3mm fillet.
    """
    from dataclasses import replace

    narrow = replace(tile, width_mm=60.0, resolution=10)
    coarse = make_window(TEST_LAYERS, 10)
    layers = build_layers(coarse, narrow, wall, printer)
    assert len(layers) == TEST_LAYERS
    for layer in layers:
        assert np.isfinite(layer.x).all()
        assert np.isfinite(layer.y).all()


@pytest.mark.parametrize("columns", [4, 5, 7, 10, 33, 100])
def test_loops_build_and_close_at_any_window_width(columns, tile, wall, printer):
    from dataclasses import replace

    small = replace(tile, resolution=columns)
    for layer in build_layers(make_window(TEST_LAYERS, columns), small, wall, printer):
        gap = np.hypot(layer.x[0] - layer.x[-1], layer.y[0] - layer.y[-1])
        assert gap < 1e-9


def test_too_few_columns_is_rejected_clearly(tile, wall, printer):
    with pytest.raises(ValueError, match="at least 4 columns"):
        build_layers(make_window(TEST_LAYERS, 3), tile, wall, printer)


def test_a_1d_window_is_rejected(tile, wall, printer):
    with pytest.raises(ValueError, match="2D"):
        build_layers(np.zeros(10), tile, wall, printer)


def test_a_window_with_the_wrong_row_count_is_rejected(tile, wall, printer):
    """
    Rows must already be one-per-layer. Silently resampling here would put the
    same job in two minds about how many layers it has.
    """
    with pytest.raises(ValueError, match="rows but the tile needs"):
        build_layers(make_window(TEST_LAYERS + 3, TEST_COLUMNS),
                     tile, wall, printer)


def test_a_section_under_one_layer_is_rejected(window, tile, wall, printer):
    from dataclasses import replace

    with pytest.raises(ValueError, match="less than one"):
        build_layers(window, replace(tile, height_mm=0.1), wall, printer)


def test_layer_len_is_its_point_count(window, tile, wall, printer):
    layer = build_layers(window, tile, wall, printer)[0]
    assert len(layer) == len(layer.x) == len(layer.y)
    assert isinstance(layer, Layer)
