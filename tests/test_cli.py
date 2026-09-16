# tests/test_cli.py
"""
The CLI runs verbs and takes no parameters, so these tests are about preset
resolution, output, and exit codes - the last of those being what a script
calling `zan` actually reacts to.

Most run against the `tiny` preset from conftest rather than the real
presets/default.toml, which solves at print resolution.
"""
import json

import pytest

from conftest import REPO_ROOT
from zandvoort.cli import main


def run(*argv: str) -> int:
    return main(list(argv))


# --- the positional preset ------------------------------------------------

def test_bare_command_resolves_the_default_preset(monkeypatch, capsys):
    """`zan validate` with no arguments should read presets/default.toml."""
    monkeypatch.chdir(REPO_ROOT)
    assert run("validate") == 0
    out = capsys.readouterr().out
    assert "swift_hohenberg" in out
    assert "200.0" in out, "expected default.toml's 200mm section"


def test_a_path_works_as_well_as_a_name(presets_dir, capsys):
    assert run("validate", str(presets_dir / "tiny.toml")) == 0
    assert "120.0" in capsys.readouterr().out


def test_preset_is_looked_up_under_presets_dir(presets_dir, capsys):
    assert run("validate", "tiny", "--presets-dir", str(presets_dir)) == 0
    assert "120.0" in capsys.readouterr().out


def test_an_unknown_preset_name_lists_what_is_available(presets_dir, capsys):
    """
    The useful answer here is what you *could* have typed. Telling someone to
    run from the repo root is wrong advice when they already are.
    """
    assert run("validate", "nope", "--presets-dir", str(presets_dir)) == 1
    err = capsys.readouterr().err
    assert "nope" in err
    assert "tiny" in err, "should list the presets that do exist"
    assert "repo root" not in err, "the presets dir was found; that advice misleads"


def test_a_missing_presets_directory_says_so(tmp_path, capsys):
    assert run("validate", "--presets-dir", str(tmp_path / "absent")) == 1
    err = capsys.readouterr().err
    assert "no presets directory" in err
    assert "repo root" in err, "here the advice is right"


def test_an_empty_presets_directory_says_so(tmp_path, capsys):
    empty = tmp_path / "presets"
    empty.mkdir()
    assert run("validate", "--presets-dir", str(empty)) == 1
    assert "is empty" in capsys.readouterr().err


def test_there_are_no_parameter_flags(presets_dir, capsys):
    """
    Settings live in the preset file, deliberately. If a --layer-height ever
    reappears, this catches it - two places to change one value is the thing
    this design is avoiding.
    """
    with pytest.raises(SystemExit):
        run("generate", "tiny", "--presets-dir", str(presets_dir),
            "--layer-height", "0.2")
    assert "unrecognized arguments" in capsys.readouterr().err


# --- generate -------------------------------------------------------------

def test_generate_writes_gcode_and_a_sidecar(presets_dir, tmp_path):
    out = tmp_path / "o"
    assert run("generate", "tiny", "--presets-dir", str(presets_dir),
               "--out-dir", str(out), "--quiet") == 0
    assert (out / "tiny.gcode").exists()
    assert (out / "tiny.config.json").exists()


def test_output_is_named_for_the_preset(presets_dir, tmp_path):
    out = tmp_path / "o"
    run("generate", "tiny", "--presets-dir", str(presets_dir),
        "--out-dir", str(out), "--quiet")
    assert (out / "tiny.gcode").exists()


def test_name_flag_overrides_the_output_basename(presets_dir, tmp_path):
    out = tmp_path / "o"
    run("generate", "tiny", "--presets-dir", str(presets_dir),
        "--out-dir", str(out), "--name", "custom", "--quiet")
    assert (out / "custom.gcode").exists()


def test_sidecar_records_what_actually_produced_the_file(presets_dir, tmp_path):
    out = tmp_path / "o"
    run("generate", "tiny", "--presets-dir", str(presets_dir),
        "--out-dir", str(out), "--quiet")
    sidecar = json.loads((out / "tiny.config.json").read_text())
    assert sidecar["derived"]["n_layers"] == 10
    assert sidecar["derived"]["domain_L"] == pytest.approx(120.0 * 6.0 / 30.0)
    assert sidecar["solver_info"]["status"] == "OK"
    assert sidecar["outputs"]["path"] == "tiny.gcode"


def test_the_solver_actually_received_the_derived_domain(presets_dir, tmp_path):
    """
    scale_mm and unique_extent_mm are meaningless unless L reaches the solver.
    The sidecar records what the solver reports it used, so this checks the
    value made the whole trip rather than just being computed.
    """
    out = tmp_path / "o"
    run("generate", "tiny", "--presets-dir", str(presets_dir),
        "--out-dir", str(out), "--quiet")
    sidecar = json.loads((out / "tiny.config.json").read_text())
    assert sidecar["solver_info"]["L"] == pytest.approx(24.0)


def test_an_unprintable_config_exits_before_solving(presets_dir, tmp_path, capsys):
    """Validation must fail fast rather than after the solver's work."""
    # A fillet wider than the gap between the front and back faces. Written
    # standalone rather than appended to tiny.toml, which already has a [wall].
    bad = presets_dir / "bad.toml"
    bad.write_text(
        '[pattern]\nmodel = "swift_hohenberg"\nsolver_n = 32\nsteps = 5\n'
        '[section]\nwidth_mm = 120.0\nheight_mm = 3.0\nresolution = 60\n'
        '[wall]\nfillet_length_mm = 12.0\n'
        '[printer]\nlayer_height = 0.3\n',
        encoding="utf-8")
    assert run("generate", "bad", "--presets-dir", str(presets_dir),
               "--out-dir", str(tmp_path / "o"), "--quiet") == 1
    assert "fillet_length_mm" in capsys.readouterr().err
    assert not (tmp_path / "o" / "bad.gcode").exists()


# --- preview --------------------------------------------------------------

def test_preview_html_writes_html(presets_dir, tmp_path):
    out = tmp_path / "o"
    assert run("preview", "tiny", "--presets-dir", str(presets_dir),
               "--out-dir", str(out), "--quiet", "--html") == 0
    assert (out / "tiny_preview.html").exists()
    assert not (out / "tiny_preview.png").exists()


def test_preview_without_html_writes_png(presets_dir, tmp_path):
    pytest.importorskip("kaleido", reason="static image export needs kaleido")
    out = tmp_path / "o"
    assert run("preview", "tiny", "--presets-dir", str(presets_dir),
               "--out-dir", str(out), "--quiet") == 0
    assert (out / "tiny_preview.png").exists()


# --- solve ----------------------------------------------------------------

def test_solve_writes_the_raw_field(presets_dir, tmp_path):
    out = tmp_path / "o"
    assert run("solve", "tiny", "--presets-dir", str(presets_dir),
               "--out-dir", str(out), "--quiet", "--no-image") == 0
    assert (out / "tiny_field.npy").exists()


# --- models without a wavelength ------------------------------------------

def test_a_model_without_a_wavelength_warns_but_still_generates(presets_dir, tmp_path, capsys):
    gs = presets_dir / "gs.toml"
    gs.write_text(
        '[pattern]\nmodel = "gray_scott"\nsolver_n = 32\nsteps = 5\n'
        '[section]\nwidth_mm = 120.0\nheight_mm = 3.0\nresolution = 60\n'
        '[printer]\nlayer_height = 0.3\n',
        encoding="utf-8")
    out = tmp_path / "o"
    assert run("generate", "gs", "--presets-dir", str(presets_dir),
               "--out-dir", str(out), "--quiet") == 0
    assert "scale_mm is not honoured" in capsys.readouterr().out
    assert (out / "gs.gcode").exists()


# --- listing commands -----------------------------------------------------

def test_presets_lists_the_real_recipes(monkeypatch, capsys):
    monkeypatch.chdir(REPO_ROOT)
    assert run("presets") == 0
    assert "default" in capsys.readouterr().out


def test_models_lists_all_three_solvers(capsys):
    assert run("models") == 0
    out = capsys.readouterr().out
    for model in ("swift_hohenberg", "kuramoto_sivashinsky", "gray_scott"):
        assert model in out


def test_models_flags_which_solvers_ignore_scale(capsys):
    run("models")
    out = capsys.readouterr().out
    for line in out.splitlines():
        if line.startswith("gray_scott"):
            assert "not applicable" in line
        if line.startswith("swift_hohenberg"):
            assert "not applicable" not in line


def test_unknown_command_exits_nonzero():
    with pytest.raises(SystemExit) as exc:
        run("nonsense")
    assert exc.value.code != 0
