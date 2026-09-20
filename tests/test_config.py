# tests/test_config.py
import pytest

from zandvoort.config import (
    DepthConfig,
    JobConfig,
    ModelConfig,
    PrintConfig,
    TileConfig,
    WallConfig,
    job_from_dict,
    layer_count,
    load_job,
    to_dict,
)

PRESET = """
[model]
name          = "gray_scott"
wavelength_mm = 45
domain_mm     = 150.0
steps         = 500

[model.params]
F = 0.04

[tile]
width_mm  = 150
height_mm = 90.0

[printer]
layer_height = 0.2
"""


# --- layer_count ----------------------------------------------------------

def test_layer_count_truncates_a_real_remainder():
    # 200 / 0.3 = 666.67 - the last layer genuinely does not fit.
    assert layer_count(200.0, 0.3) == 666


@pytest.mark.parametrize("height,lh,expected", [
    (50.4, 0.2, 252),    # raw 251.99999999999997
    (50.3, 0.1, 503),    # raw 502.99999999999994
    (50.4, 0.4, 126),    # raw 125.99999999999999
    (0.15, 0.05, 3),     # raw 2.9999999999999996
])
def test_layer_count_does_not_lose_a_layer_to_float_error(height, lh, expected):
    """
    These heights are exact multiples in decimal but land just below an integer
    in binary floating point, where a plain int() drops a layer that fits.
    """
    assert height / lh < expected, "precondition: the division really does undershoot"
    assert layer_count(height, lh) == expected


@pytest.mark.parametrize("height,lh,expected", [
    (10.0, 0.1, 100), (0.3, 0.3, 1), (0.2, 0.3, 0), (100.0, 0.25, 400),
])
def test_layer_count_cases(height, lh, expected):
    assert layer_count(height, lh) == expected


def test_layer_count_survives_a_nonsense_layer_height():
    assert layer_count(100.0, 0.0) == 0
    assert layer_count(100.0, -1.0) == 0


# --- loading --------------------------------------------------------------

def test_load_preset_reads_every_group(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text(PRESET, encoding="utf-8")
    job = load_job(path)

    assert job.model.name == "gray_scott"
    assert job.model.wavelength_mm == 45.0
    assert job.tile.width_mm == 150.0
    assert job.printer.layer_height == 0.2
    assert job.model.params == {"F": 0.04}


def test_toml_whole_numbers_become_floats(tmp_path):
    """`width_mm = 150` is an int in TOML but the field wants a float."""
    path = tmp_path / "p.toml"
    path.write_text(PRESET, encoding="utf-8")
    job = load_job(path)
    assert isinstance(job.tile.width_mm, float)
    assert isinstance(job.model.wavelength_mm, float)


def test_absent_settings_fall_back_to_defaults(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text("[tile]\nwidth_mm = 10.0\n", encoding="utf-8")
    job = load_job(path)
    assert job.tile.width_mm == 10.0
    assert job.tile.height_mm == TileConfig().height_mm
    assert job.printer == PrintConfig()
    assert job.depth == DepthConfig()
    assert job.wall == WallConfig()


def test_utf8_bom_is_tolerated(tmp_path):
    """Windows editors write these routinely; tomllib rejects them raw."""
    path = tmp_path / "p.toml"
    path.write_bytes(b"\xef\xbb\xbf[tile]\nwidth_mm = 42.0\n")
    assert load_job(path).tile.width_mm == 42.0


def test_unknown_key_is_rejected_and_lists_alternatives(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text("[tile]\nwidht_mm = 10.0\n", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_job(path)
    assert "widht_mm" in str(exc.value)
    assert "width_mm" in str(exc.value)


def test_unknown_group_is_rejected(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text("[tiles]\nwidth_mm = 10.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tiles"):
        load_job(path)


def test_a_preset_using_the_old_names_is_rejected(tmp_path):
    """[pattern]/[section] were renamed; an old preset must not go quiet."""
    path = tmp_path / "p.toml"
    path.write_text("[pattern]\nscale_mm = 30.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pattern"):
        load_job(path)


def test_a_field_in_the_wrong_group_is_rejected(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text("[wall]\nwidth_mm = 200.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="width_mm"):
        load_job(path)


def test_missing_preset_names_the_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.toml"):
        load_job(tmp_path / "nope.toml")


def test_malformed_toml_is_reported_as_such(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text("[tile\nwidth_mm =", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid TOML"):
        load_job(path)


# --- derived values -------------------------------------------------------

def test_n_layers_comes_from_the_tile_height():
    job = JobConfig(tile=TileConfig(height_mm=30.0),
                    printer=PrintConfig(layer_height=0.3))
    assert job.n_layers == 100


def test_domain_L_matches_the_solver_default_at_the_shipped_settings():
    """
    A 200mm domain at 30mm wavelength is L = 40.0, which is exactly
    solve_swift_hohenberg's own default - the committed tile was implicitly a
    30mm-wavelength design all along.
    """
    assert JobConfig().domain_L == pytest.approx(40.0)


@pytest.mark.parametrize("wavelength_mm,domain_mm,expected_L", [
    (30.0, 200.0, 40.0),
    (15.0, 200.0, 80.0),    # finer pattern -> more periods per domain
    (60.0, 200.0, 20.0),
    (30.0, 400.0, 80.0),    # bigger domain -> bigger L
])
def test_domain_L_scales_with_both_knobs(wavelength_mm, domain_mm, expected_L):
    job = JobConfig(model=ModelConfig(wavelength_mm=wavelength_mm,
                                      domain_mm=domain_mm))
    assert job.domain_L == pytest.approx(expected_L)


def test_solver_wavelength_follows_an_override():
    job = JobConfig(model=ModelConfig(params={"wavelength": 12.0}))
    assert job.solver_wavelength == 12.0
    assert job.domain_L == pytest.approx(200.0 * 12.0 / 30.0)


def test_has_wavelength_is_true_only_for_swift_hohenberg():
    assert JobConfig(model=ModelConfig(name="swift_hohenberg")).has_wavelength
    assert not JobConfig(model=ModelConfig(name="gray_scott")).has_wavelength
    assert not JobConfig(model=ModelConfig(name="kuramoto_sivashinsky")).has_wavelength


@pytest.mark.parametrize("name", ["gray_scott", "kuramoto_sivashinsky"])
def test_a_model_without_a_wavelength_reports_no_domain_L(name):
    """
    The sidecar must not claim a solver-unit domain size for a solver that
    never receives one - it used to report 40.0 for all three.
    """
    job = JobConfig(model=ModelConfig(name=name))
    assert job.domain_L is None
    assert job.solver_wavelength is None


def test_y_back_is_front_centre_plus_depth():
    wall = WallConfig(y_front_center_mm=20.0, depth_mm=20.0)
    assert wall.y_back_mm == 40.0


# --- validation -----------------------------------------------------------

def _errors(job):
    return [p for p in job.validate() if p.level == "error"]


def _warnings(job):
    return [p for p in job.validate() if p.level == "warning"]


def test_the_shipped_defaults_are_printable():
    assert _errors(JobConfig()) == []


def test_a_height_that_is_not_a_whole_number_of_layers_is_not_a_finding():
    """
    200 / 0.3 leaves the wall 0.2mm short. That is truncation, bounded by one
    layer height and well inside print tolerance - not something to report.
    """
    assert JobConfig().validate() == []


@pytest.mark.parametrize("kwargs,needle", [
    (dict(model=ModelConfig(wavelength_mm=0.0)), "wavelength_mm"),
    (dict(model=ModelConfig(domain_mm=-1.0)), "domain_mm"),
    (dict(model=ModelConfig(solver_n=4)), "solver_n"),
    (dict(tile=TileConfig(width_mm=0.0)), "width_mm"),
    (dict(tile=TileConfig(resolution=2)), "resolution"),
    (dict(printer=PrintConfig(layer_height=0.0)), "layer_height"),
    (dict(wall=WallConfig(fillet_length_mm=12.0)), "fillet_length_mm"),
    (dict(wall=WallConfig(y_front_center_mm=1.0)), "behind the origin"),
    (dict(wall=WallConfig(depth_mm=0.0)), "depth_mm"),
    (dict(depth=DepthConfig(relief_mm=-1.0)), "relief_mm"),
    (dict(depth=DepthConfig(relief_mm=0.0)), "relief_mm"),
    (dict(model=ModelConfig(name="nope")), "nope"),
])
def test_impossible_settings_are_errors(kwargs, needle):
    job = JobConfig(**kwargs)
    assert any(needle in p.message for p in _errors(job))


@pytest.mark.parametrize("kwargs,needle", [
    (dict(hotend_temp=0), "hotend_temp"),
    (dict(hotend_temp=20), "hotend_temp"),
    (dict(hotend_temp=500), "hotend_temp"),
    (dict(bed_temp=-5), "bed_temp"),
    (dict(bed_temp=400), "bed_temp"),
    (dict(fan_speed=300), "fan_speed"),
    (dict(fan_speed=-1), "fan_speed"),
    (dict(print_speed=0), "print_speed"),
    (dict(first_layer_speed=-100), "first_layer_speed"),
    (dict(travel_speed=0), "travel_speed"),
    (dict(retract_speed=0), "retract_speed"),
    (dict(retract_length=-0.8), "retract_length"),
    (dict(extrusion_multiplier=0.0), "extrusion_multiplier"),
])
def test_printer_settings_that_would_command_the_machine_badly_are_errors(kwargs, needle):
    """
    These reach hardware directly: hotend_temp = 0 used to pass validation and
    emit M109 S0, telling the machine to extrude through a cold nozzle.
    """
    job = JobConfig(printer=PrintConfig(**kwargs))
    assert any(needle in p.message for p in _errors(job))


def test_a_tile_shorter_than_one_layer_is_an_error():
    job = JobConfig(tile=TileConfig(height_mm=0.1),
                    printer=PrintConfig(layer_height=0.3))
    assert any("nothing to print" in p.message for p in _errors(job))


def test_param_the_chosen_model_does_not_accept_is_an_error():
    job = JobConfig(model=ModelConfig(name="gray_scott",
                                      params={"wavelength": 6.0}))
    assert any("wavelength" in p.message for p in _errors(job))


def test_a_derived_param_set_by_hand_is_an_error():
    """L is derived from domain_mm and wavelength_mm; it used to be accepted
    under [model.params] and then silently discarded."""
    job = JobConfig(model=ModelConfig(params={"L": 80.0}))
    assert any("'L'" in p.message for p in _errors(job))


def test_too_few_wavelengths_across_the_tile_warns():
    job = JobConfig(model=ModelConfig(wavelength_mm=150.0))
    assert any("wavelengths fit across" in p.message for p in _warnings(job))


@pytest.mark.parametrize("name", ["swift_hohenberg", "gray_scott",
                                  "kuramoto_sivashinsky"])
def test_a_tile_bigger_than_the_domain_is_an_error_for_every_model(name):
    """The field is periodic, so it would silently print the same pattern twice."""
    job = JobConfig(tile=TileConfig(width_mm=400.0),
                    model=ModelConfig(name=name, domain_mm=200.0))
    assert any("repeat" in p.message for p in _errors(job))


def test_a_tile_exactly_the_size_of_the_domain_is_allowed():
    """One period across shows no repetition inside the window; it is the default."""
    job = JobConfig(tile=TileConfig(width_mm=200.0, height_mm=200.0),
                    model=ModelConfig(domain_mm=200.0))
    assert not any("repeat" in p.message for p in _errors(job))


def test_a_model_without_a_wavelength_warns_that_it_is_ignored():
    job = JobConfig(model=ModelConfig(name="gray_scott"))
    assert _errors(job) == []
    assert any("wavelength_mm is not honoured" in p.message for p in _warnings(job))


def test_swift_hohenberg_does_not_get_that_warning():
    job = JobConfig()
    assert not any("not honoured" in p.message for p in _warnings(job))


# --- serialization --------------------------------------------------------

def test_to_dict_includes_derived_values():
    """They are properties, so asdict alone would silently drop them."""
    data = to_dict(JobConfig())
    assert data["derived"]["n_layers"] == 666
    assert data["derived"]["domain_L"] == pytest.approx(40.0)
    assert data["derived"]["has_wavelength"] is True
    assert data["tile"]["width_mm"] == 200.0


def test_to_dict_round_trips_through_job_from_dict():
    original = JobConfig(
        model=ModelConfig(name="gray_scott", params={"F": 0.04}),
        tile=TileConfig(width_mm=123.0, offset_x_mm=7.5),
        depth=DepthConfig(relief_mm=2.0),
    )
    data = to_dict(original)
    data.pop("derived")
    assert job_from_dict(data) == original


def test_config_is_frozen():
    job = JobConfig()
    with pytest.raises(Exception):
        job.tile.width_mm = 1.0
