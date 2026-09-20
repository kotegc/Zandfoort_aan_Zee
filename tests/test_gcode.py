# tests/test_gcode.py
import math
import re

import pytest

from zandvoort import export
from zandvoort.export.gcode import extrusion_length, generate_gcode
from zandvoort.geometry import build_layers

# Decimal points are optional: the header's "G1 Z5 F720" and the footer's
# "G1 X125 Y200 F18000" are hand-written whole numbers, while the toolpath
# moves are formatted to three places.
_N = r"-?\d+(?:\.\d+)?"
G1 = re.compile(
    r"^G1"
    rf"(?: X(?P<x>{_N}))?"
    rf"(?: Y(?P<y>{_N}))?"
    rf"(?: Z(?P<z>{_N}))?"
    rf"(?: E(?P<e>{_N}))?"
    r"(?: F(?P<f>\d+))?"
    r"(?:\s+;.*)?$",
    re.MULTILINE,
)


def _speeds(block: str) -> set[int]:
    """Every F word in a block, as numbers - so F1800 isn't found inside F18000."""
    return {int(m) for m in re.findall(r"\bF(\d+)\b", block)}


@pytest.fixture
def layers(window, tile, wall, printer):
    return build_layers(window, tile, wall, printer)


@pytest.fixture
def text(layers, printer):
    return generate_gcode(layers, printer)


# --- extrusion maths ------------------------------------------------------

def test_extrusion_length_matches_volume_over_cross_section():
    """
    The bead is a rectangle with semicircular ends, not a rectangular prism -
    the corners the nozzle cannot fill are worth h^2(1 - pi/4). This is the
    model every slicer uses.
    """
    dist, nozzle, lh, filament = 10.0, 0.8, 0.3, 1.75
    cross_section = nozzle * lh - lh**2 * (1 - math.pi / 4)   # 0.2207 mm^2
    filament_area = math.pi * (filament / 2) ** 2             # 2.405 mm^2
    assert extrusion_length(dist, nozzle, lh, filament) == pytest.approx(
        dist * cross_section / filament_area
    )


def test_a_square_bead_model_would_over_feed():
    """Guards the fix: the old rectangular model was ~8.8% heavy, which in vase
    mode has no infill to absorb it."""
    square = 10.0 * 0.8 * 0.3 / (math.pi * (1.75 / 2) ** 2)
    assert extrusion_length(10.0, 0.8, 0.3, 1.75) == pytest.approx(
        square / 1.0875, rel=1e-3)


def test_extrusion_is_linear_in_distance():
    a = extrusion_length(1.0, 0.8, 0.3, 1.75)
    b = extrusion_length(7.0, 0.8, 0.3, 1.75)
    assert b == pytest.approx(7.0 * a)


@pytest.mark.parametrize("multiplier", [0.5, 1.0, 2.0])
def test_extrusion_multiplier_scales_the_feed(multiplier):
    base = extrusion_length(10.0, 0.8, 0.3, 1.75)
    assert extrusion_length(10.0, 0.8, 0.3, 1.75, multiplier) == pytest.approx(
        base * multiplier)


def test_thicker_filament_needs_less_length_for_the_same_bead():
    thin = extrusion_length(10.0, 0.8, 0.3, 1.75)
    thick = extrusion_length(10.0, 0.8, 0.3, 2.85)
    assert thick < thin


def test_zero_distance_extrudes_nothing():
    assert extrusion_length(0.0, 0.8, 0.3, 1.75) == 0.0


# --- structure ------------------------------------------------------------

def test_one_layer_change_marker_per_layer(text, layers):
    assert text.count(";LAYER_CHANGE") == len(layers)


def test_header_sets_up_the_machine(text):
    for code in ("G21", "G90", "M83", "G28", "G92 E0"):
        assert code in text, f"{code} missing from header"


def test_header_carries_the_configured_temperatures(text, printer):
    assert f"M104 S{printer.hotend_temp}" in text
    assert f"M140 S{printer.bed_temp}" in text
    assert f"M109 S{printer.hotend_temp}" in text
    assert f"M190 S{printer.bed_temp}" in text


def test_footer_shuts_everything_down(text):
    tail = text.splitlines()[-7:]
    joined = "\n".join(tail)
    for code in ("M104 S0", "M140 S0", "M107", "M84"):
        assert code in joined, f"{code} missing from footer"


def test_fan_is_commanded_explicitly(layers, printer):
    """Silence means the part inherits whatever the previous job left running."""
    from dataclasses import replace
    text = generate_gcode(layers, replace(printer, fan_speed=170))
    assert "M106 S170" in text


def test_the_header_does_not_claim_a_model_it_may_not_be(text):
    """It used to say "Swift-Hohenberg" on every file, including gray_scott's."""
    assert "Swift-Hohenberg" not in text


def test_park_position_comes_from_the_config(layers, printer):
    from dataclasses import replace
    text = generate_gcode(layers, replace(printer, park_x=10.0, park_y=20.0))
    assert f"G1 X10 Y20 F{printer.travel_speed}" in text


def test_head_is_raised_clear_of_the_finished_part(text, layers):
    assert f"G1 Z{layers[-1].z + 10:.3f} F720" in text


def test_every_g1_line_parses(text):
    for line in text.splitlines():
        if line.startswith("G1"):
            assert G1.match(line), f"unparseable: {line!r}"


def test_first_layer_uses_the_slower_speed(text, printer):
    speeds = _speeds(text.split(";LAYER_CHANGE")[1])
    assert printer.first_layer_speed in speeds
    assert printer.print_speed not in speeds


def test_later_layers_use_the_print_speed(text, printer):
    speeds = _speeds(text.split(";LAYER_CHANGE")[2])
    assert printer.print_speed in speeds
    assert printer.first_layer_speed not in speeds


# --- the layer-Z consistency this refactor fixed ---------------------------

def test_z_in_the_gcode_matches_the_layer_it_came_from(text, layers):
    """
    Regression guard. The notebook built layers at z = i * layer_height but the
    exporter recomputed z = (i + 1) * layer_height, so the preview drew every
    layer one layer-height below where it actually printed. Layer.z is now the
    single source of truth and the exporter only reads it.
    """
    emitted = [float(m) for m in re.findall(r"^;Z:(\d+\.\d+)$", text, re.MULTILINE)]
    assert emitted == pytest.approx([layer.z for layer in layers])


def test_declared_z_matches_the_z_actually_moved_to(text):
    """The ;Z: comment and the G1 Z move must agree, layer for layer."""
    declared = [float(m) for m in re.findall(r"^;Z:(\d+\.\d+)$", text, re.MULTILINE)]
    moved = [float(m) for m in re.findall(r"^G1 Z(\d+\.\d+) F720$", text, re.MULTILINE)]
    assert declared == pytest.approx(moved)


def test_no_layer_is_printed_at_z_zero(text):
    """Printing at Z0 would drag the nozzle through the bed."""
    assert ";Z:0.000" not in text


# --- geometry round trip --------------------------------------------------

def test_each_layer_ends_where_it_started(text, layers):
    """The exporter closes each loop with an explicit move back to its start."""
    for layer, block in zip(layers, text.split(";LAYER_CHANGE")[1:]):
        positioned = [m for m in G1.finditer(block) if m.group("x") and m.group("y")]
        # The travel move that opens the layer carries no E; the closing move
        # does. Filtering on E also skips the footer's park move, which lands in
        # the last layer's block.
        extrusions = [m for m in positioned if m.group("e")]
        start, close = positioned[0], extrusions[-1]
        assert float(start.group("x")) == pytest.approx(float(close.group("x")))
        assert float(start.group("y")) == pytest.approx(float(close.group("y")))
        assert float(start.group("x")) == pytest.approx(layer.x[0], abs=1e-3)
        assert float(start.group("y")) == pytest.approx(layer.y[0], abs=1e-3)


def test_retract_and_deretract_are_balanced_per_layer(text, layers, printer):
    """Every layer retracts once to move, then puts the same amount back."""
    out = text.count(f"G1 E-{printer.retract_length:.2f} F{printer.retract_speed}")
    back = text.count(f"G1 E{printer.retract_length:.2f} F{printer.retract_speed}")
    assert out == len(layers) + 1        # once per layer, plus the final retract
    assert back == len(layers)


# --- the writer and the registry ------------------------------------------

def test_export_writes_the_file(layers, printer, tmp_path):
    path = export.write("gcode", layers, printer, tmp_path / "out.gcode")
    assert path.exists()
    assert path.read_text(encoding="utf-8").startswith(";")


def test_export_creates_missing_parent_directories(layers, printer, tmp_path):
    path = export.write("gcode", layers, printer, tmp_path / "a" / "b" / "out.gcode")
    assert path.exists()


def test_unknown_format_is_rejected_and_lists_the_real_ones():
    with pytest.raises(ValueError) as exc:
        export.get("stl")
    assert "stl" in str(exc.value) and "gcode" in str(exc.value)


def test_registry_reports_the_extension():
    assert export.extension("gcode") == ".gcode"


def test_empty_layer_list_is_rejected(printer):
    with pytest.raises(ValueError, match="no layers"):
        generate_gcode([], printer)
