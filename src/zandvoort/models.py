# src/zandvoort/models.py
"""
Registry over the pattern-formation models.

The solvers in `zandvoort.solvers` are deliberately standalone - they know
nothing about configs, printers or G-code, and nothing here modifies them. This
module is the thin layer that lets one model name reach all three despite their
genuinely different signatures: gray_scott takes F/K/Du/Dv and no domain size,
kuramoto_sivashinsky takes init_amp/dealias, swift_hohenberg takes wavelength
and ridge shaping.

Rather than maintain a union of every parameter, `ModelConfig.params` is
free-form and checked against the chosen solver's actual signature. A wrong key
becomes "gray_scott has no parameter 'wavelength'" instead of a TypeError from
three frames down.
"""
import inspect
from typing import Any, Callable

import numpy as np

from .config import ModelConfig
from .solvers.gray_scott.solver import solve_gray_scott
from .solvers.kuramoto_sivashinsky.solver import solve_kuramoto_sivashinsky
from .solvers.swift_hohenberg.solver import solve_swift_hohenberg

MODELS: dict[str, Callable[..., tuple[np.ndarray, dict]]] = {
    "swift_hohenberg":      solve_swift_hohenberg,
    "kuramoto_sivashinsky": solve_kuramoto_sivashinsky,
    "gray_scott":           solve_gray_scott,
}

# Set by the pipeline from ModelConfig/JobConfig, so setting them again through
# `params` would be ambiguous about which wins.
RESERVED = ("N", "steps", "seed", "L")


def _parameters(name: str) -> dict[str, inspect.Parameter]:
    return dict(inspect.signature(MODELS[name]).parameters)


def has_wavelength(name: str) -> bool:
    """Whether `wavelength_mm` can be honoured - the solver must take both a
    wavelength and a domain size for millimetres to mean anything to it."""
    if name not in MODELS:
        return False
    params = _parameters(name)
    return "wavelength" in params and "L" in params


def accepted_params(name: str) -> list[str]:
    """Every parameter the model accepts, minus the ones the pipeline owns."""
    return [p for p in _parameters(name) if p not in RESERVED]


def defaults(name: str) -> dict[str, Any]:
    """The solver's own default for each parameter the user may set."""
    return {
        key: p.default
        for key, p in _parameters(name).items()
        if key not in RESERVED and p.default is not inspect.Parameter.empty
    }


def check_params(model: ModelConfig) -> list[str]:
    """Problems with `model.params`. Empty means fine."""
    if model.name not in MODELS:
        return [
            f"unknown model {model.name!r} - choose one of "
            f"{', '.join(sorted(MODELS))}"
        ]
    ok = accepted_params(model.name)
    problems = []
    for key in sorted(model.params):
        if key in RESERVED:
            problems.append(
                f"set {key!r} directly rather than under [model.params] "
                f"- the pipeline derives it"
            )
        elif key not in ok:
            problems.append(
                f"{model.name} has no parameter {key!r} - it accepts "
                f"{', '.join(ok)}"
            )
    return problems


def solve(model: ModelConfig, n: int,
          overrides: dict[str, Any] | None = None) -> tuple[np.ndarray, dict]:
    """Run the model at NxN and return `(field, info)`."""
    problems = check_params(model)
    if problems:
        raise ValueError("; ".join(problems))

    kwargs: dict[str, Any] = dict(model.params)
    # Values the pipeline derives rather than the user setting them - currently
    # the domain size L, from wavelength_mm and domain_mm. check_params rejects
    # these under [model.params], so nothing is being overwritten here.
    if overrides:
        kwargs.update(overrides)
    kwargs["N"] = int(n)
    # None means "whatever this solver considers sensible" - the three disagree
    # (gray_scott wants 6000 steps and seed 5; the others want fewer and 0).
    if model.steps is not None:
        kwargs["steps"] = int(model.steps)
    if model.seed is not None:
        kwargs["seed"] = int(model.seed)

    return MODELS[model.name](**kwargs)
