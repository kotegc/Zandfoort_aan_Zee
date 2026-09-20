# tests/test_models.py
"""
The model registry and the three solvers.

Signature introspection is exactly the kind of code that breaks silently under a
refactor: rename a solver parameter and every preset using it starts failing
with a confusing message while nothing else notices.
"""
import inspect

import numpy as np
import pytest

from zandvoort import models
from zandvoort.config import ModelConfig

ALL_MODELS = sorted(models.MODELS)

# Small enough to run in the time a test should take, large enough to pattern.
# The domain size matters as much as the grid: what has to stay reasonable is
# the cell size L/N, so shrinking N without shrinking L under-resolves the
# dynamics and diverges. Kuramoto-Sivashinsky ships L=200 against N=256.
FAST = {
    "swift_hohenberg":      dict(n=48, steps=80,  overrides={"L": 40.0}),
    "kuramoto_sivashinsky": dict(n=64, steps=80,  overrides={"L": 50.0}),
    "gray_scott":           dict(n=48, steps=400, overrides={}),
}


def run_fast(name: str, **cfg):
    f = FAST[name]
    return models.solve(ModelConfig(name=name, steps=f["steps"], **cfg),
                        n=f["n"], overrides=f["overrides"])


# --- registry -------------------------------------------------------------

@pytest.mark.parametrize("name", ALL_MODELS)
def test_accepted_params_matches_the_real_signature(name):
    real = set(inspect.signature(models.MODELS[name]).parameters)
    assert set(models.accepted_params(name)) == real - set(models.RESERVED)


@pytest.mark.parametrize("name", ALL_MODELS)
def test_defaults_and_accepted_params_agree_on_what_is_reserved(name):
    """They used to disagree, so the CLI had to re-filter at the call site."""
    assert set(models.defaults(name)) <= set(models.accepted_params(name))


@pytest.mark.parametrize("name", ALL_MODELS)
def test_no_model_exposes_a_pipeline_owned_parameter(name):
    for reserved in models.RESERVED:
        assert reserved not in models.accepted_params(name)
        assert reserved not in models.defaults(name)


def test_has_wavelength_reads_the_signature_not_a_hardcoded_list():
    assert models.has_wavelength("swift_hohenberg")
    assert not models.has_wavelength("gray_scott")
    assert not models.has_wavelength("kuramoto_sivashinsky")
    assert not models.has_wavelength("nope")


def test_an_unknown_key_names_the_accepted_ones():
    problems = models.check_params(ModelConfig(name="gray_scott",
                                               params={"wavelength": 6.0}))
    assert len(problems) == 1
    assert "has no parameter 'wavelength'" in problems[0]
    assert "Du" in problems[0]


@pytest.mark.parametrize("key", models.RESERVED)
def test_a_pipeline_owned_key_is_rejected_rather_than_discarded(key):
    """All four used to be either rejected (N/steps/seed) or, for L, accepted
    and then silently overwritten by the derived value."""
    problems = models.check_params(ModelConfig(params={key: 1.0}))
    assert any(f"set {key!r} directly" in p for p in problems)


def test_solve_refuses_a_bad_param_rather_than_raising_a_typeerror():
    with pytest.raises(ValueError, match="has no parameter"):
        models.solve(ModelConfig(name="gray_scott", params={"nope": 1}), n=16)


# --- the solvers themselves ------------------------------------------------

@pytest.mark.parametrize("name", ALL_MODELS)
def test_a_solver_returns_a_finite_field_and_says_it_is_ok(name):
    """
    A non-finite field used to reach the G-code as literal 'Xnan': only one of
    the three solvers checked, and the pipeline trusted their `status`.
    """
    field, info = run_fast(name, seed=0)
    assert field.shape == (FAST[name]["n"],) * 2
    assert np.isfinite(field).all()
    assert info["status"] == "OK"
    assert info["model"] == name


@pytest.mark.parametrize("name", ALL_MODELS)
def test_the_same_seed_gives_the_same_field(name):
    a, _ = run_fast(name, seed=3)
    b, _ = run_fast(name, seed=3)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name", ALL_MODELS)
def test_a_different_seed_gives_a_different_field(name):
    a, _ = run_fast(name, seed=1)
    b, _ = run_fast(name, seed=2)
    assert not np.allclose(a, b)


def test_kuramoto_sivashinsky_reports_a_blowup_rather_than_returning_garbage():
    # errstate: the overflow is the point of the test, not a surprise.
    with np.errstate(all="ignore"):
        _, info = models.solve(
            ModelConfig(name="kuramoto_sivashinsky", steps=200,
                        params={"dt": 50.0}), n=64, overrides={"L": 50.0})
    assert info["status"].startswith("BLOWUP")
