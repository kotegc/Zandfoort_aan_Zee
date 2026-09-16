# tests/test_config.py
import pytest

from zandvoort.config import (
    DepthConfig,
    JobConfig,
    PatternConfig,
    PrintConfig,
    SectionConfig,
    WallConfig,
    job_from_dict,
    layer_count,
    load_job,
    to_dict,
)

PRESET = """
[pattern]
model            = "gray_scott"
scale_mm         = 45
unique_extent_mm = 150.0
steps            = 500

[pattern.params]
F = 0.04

[section]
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

def test_load_preset_reads_every_section(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text(PRESET, encoding="utf-8")
    job = load_job(path)

    assert job.pattern.model == "gray_scott"
    assert job.pattern.scale_mm == 45.0
    assert job.section.width_mm == 150.0
    assert job.printer.layer_height == 0.2
    assert job.pattern.params == {"F": 0.04}


def test_toml_whole_numbers_become_floats(tmp_path):
    """`width_mm = 150` is an int in TOML but the field wants a float."""
    path = tmp_path / "p.toml"
    path.write_text(PRESET, encoding="utf-8")
    job = load_job(path)
    assert isinstance(job.section.width_mm, float)
    assert isinstance(job.pattern.scale_mm, float)


def test_absent_settings_fall_back_to_defaults(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text("[section]\nwidth_mm = 10.0\n", encoding="utf-8")
    job = load_job(path)
    assert job.section.width_mm == 10.0
    assert job.section.height_mm == SectionConfig().height_mm
    assert job.printer == PrintConfig()
    assert job.depth == DepthConfig()
    assert job.wall == WallConfig()


def test_utf8_bom_is_tolerated(tmp_path):
    """Windows editors write these routinely; tomllib rejects them raw."""
    path = tmp_path / "p.toml"
    path.write_bytes(b"\xef\xbb\xbf[section]\nwidth_mm = 42.0\n")
    assert load_job(path).section.width_mm == 42.0


def test_unknown_key_is_rejected_and_lists_alternatives(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text("[section]\nwidht_mm = 10.0\n", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_job(path)
    assert "widht_mm" in str(exc.value)
    assert "width_mm" in str(exc.value)


def test_unknown_section_is_rejected(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text("[sections]\nwidth_mm = 10.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sections"):
        load_job(path)


def test_a_field_in_the_wrong_section_is_rejected(tmp_path):
    """width_mm moved from [wall] to [section]; an old preset must not go quiet."""
    path = tmp_path / "p.toml"
    path.write_text("[wall]\nwidth_mm = 200.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="width_mm"):
        load_job(path)


def test_missing_preset_names_the_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.toml"):
        load_job(tmp_path / "nope.toml")


def test_malformed_toml_is_reported_as_such(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text("[section\nwidth_mm =", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid TOML"):
        load_job(path)


# --- derived values -------------------------------------------------------

def test_n_layers_comes_from_the_section_height():
    job = JobConfig(section=SectionConfig(height_mm=30.0),
                    printer=PrintConfig(layer_height=0.3))
    assert job.n_layers == 100


def test_domain_L_matches_the_solver_default_at_the_shipped_settings():
    """
    200mm of unique pattern at 30mm ripples is L = 40.0, which is exactly
    solve_swift_hohenberg's own default - the committed tile was implicitly a
    30mm-ripple design all along.
    """
    assert JobConfig().domain_L == pytest.approx(40.0)


@pytest.mark.parametrize("scale_mm,extent_mm,expected_L", [
    (30.0, 200.0, 40.0),
    (15.0, 200.0, 80.0),    # finer ripples -> more of them per period
    (60.0, 200.0, 20.0),
    (30.0, 400.0, 80.0),    # more unique pattern -> bigger domain
])
def test_domain_L_scales_with_both_knobs(scale_mm, extent_mm, expected_L):
    job = JobConfig(pattern=PatternConfig(scale_mm=scale_mm,
                                          unique_extent_mm=extent_mm))
    assert job.domain_L == pytest.approx(expected_L)


def test_solver_wavelength_follows_an_override():
    job = JobConfig(pattern=PatternConfig(params={"wavelength": 12.0}))
    assert job.solver_wavelength == 12.0
    assert job.domain_L == pytest.approx(200.0 * 12.0 / 30.0)


def test_supports_scale_is_true_only_for_swift_hohenberg():
    assert JobConfig(pattern=PatternConfig(model="swift_hohenberg")).supports_scale
    assert not JobConfig(pattern=PatternConfig(model="gray_scott")).supports_scale
    assert not JobConfig(
        pattern=PatternConfig(model="kuramoto_sivashinsky")).supports_scale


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


def test_height_not_a_multiple_of_layer_height_warns_but_does_not_block():
    """The project's own default is 200 / 0.3, so this must not be an error."""
    job = JobConfig()
    assert _errors(job) == []
    assert any("not a whole number" in p.message for p in _warnings(job))


def test_exact_height_produces_no_shortfall_warning():
    job = JobConfig(section=SectionConfig(height_mm=60.0),
                    printer=PrintConfig(layer_height=0.3))
    assert not any("not a whole number" in p.message for p in _warnings(job))


@pytest.mark.parametrize("kwargs,needle", [
    (dict(pattern=PatternConfig(scale_mm=0.0)), "scale_mm"),
    (dict(pattern=PatternConfig(unique_extent_mm=-1.0)), "unique_extent_mm"),
    (dict(pattern=PatternConfig(solver_n=4)), "solver_n"),
    (dict(section=SectionConfig(width_mm=0.0)), "width_mm"),
    (dict(section=SectionConfig(resolution=2)), "resolution"),
    (dict(printer=PrintConfig(layer_height=0.0)), "layer_height"),
    (dict(wall=WallConfig(fillet_length_mm=12.0)), "fillet_length_mm"),
    (dict(wall=WallConfig(y_front_center_mm=1.0)), "behind the origin"),
    (dict(pattern=PatternConfig(model="nope")), "nope"),
])
def test_impossible_settings_are_errors(kwargs, needle):
    job = JobConfig(**kwargs)
    assert any(needle in p.message for p in _errors(job))


def test_a_section_shorter_than_one_layer_is_an_error():
    job = JobConfig(section=SectionConfig(height_mm=0.1),
                    printer=PrintConfig(layer_height=0.3))
    assert any("nothing to print" in p.message for p in _errors(job))


def test_param_the_chosen_model_does_not_accept_is_an_error():
    job = JobConfig(pattern=PatternConfig(model="gray_scott",
                                          params={"wavelength": 6.0}))
    assert any("wavelength" in p.message for p in _errors(job))


def test_too_few_ripples_across_the_section_warns():
    job = JobConfig(pattern=PatternConfig(scale_mm=150.0))
    assert any("ripples fit across" in p.message for p in _warnings(job))


def test_a_section_bigger_than_the_unique_pattern_warns_about_repeating():
    job = JobConfig(section=SectionConfig(width_mm=400.0),
                    pattern=PatternConfig(unique_extent_mm=200.0))
    assert any("visibly" in p.message for p in _warnings(job))


def test_a_model_without_a_wavelength_warns_that_scale_is_ignored():
    job = JobConfig(pattern=PatternConfig(model="gray_scott"))
    assert _errors(job) == []
    assert any("scale_mm is not honoured" in p.message for p in _warnings(job))


def test_swift_hohenberg_does_not_get_that_warning():
    job = JobConfig()
    assert not any("not honoured" in p.message for p in _warnings(job))


# --- serialization --------------------------------------------------------

def test_to_dict_includes_derived_values():
    """They are properties, so asdict alone would silently drop them."""
    data = to_dict(JobConfig())
    assert data["derived"]["n_layers"] == 666
    assert data["derived"]["domain_L"] == pytest.approx(40.0)
    assert data["derived"]["supports_scale"] is True
    assert data["section"]["width_mm"] == 200.0


def test_to_dict_round_trips_through_job_from_dict():
    original = JobConfig(
        pattern=PatternConfig(model="gray_scott", params={"F": 0.04}),
        section=SectionConfig(width_mm=123.0, offset_x_mm=7.5),
        depth=DepthConfig(amplitude_mm=2.0),
    )
    data = to_dict(original)
    data.pop("derived")
    assert job_from_dict(data) == original


def test_config_is_frozen():
    job = JobConfig()
    with pytest.raises(Exception):
        job.section.width_mm = 1.0
