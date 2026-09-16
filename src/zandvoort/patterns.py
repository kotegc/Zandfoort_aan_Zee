# src/zandvoort/patterns.py
"""
Registry over the pattern-formation solvers.

The solvers in `zandvoort.solvers` are deliberately standalone — they know
nothing about configs, printers or G-code, and nothing here modifies them. This
module is the thin layer that lets one `--model` flag reach all three despite
their genuinely different signatures: gray_scott takes F/K/Du/Dv and no domain
size, kuramoto_sivashinsky takes init_amp/dealias, swift_hohenberg takes
wavelength and ridge shaping.

Rather than maintain a union of every parameter, `PatternConfig.params` is
free-form and checked against the chosen solver's actual signature. A wrong key
becomes "gray_scott has no parameter 'wavelength'" instead of a TypeError from
three frames down.
"""
import inspect
from typing import Any, Callable

import numpy as np

from .config import PatternConfig
from .solvers.gray_scott.solver import solve_gray_scott
from .solvers.kuramoto_sivashinsky.solver import solve_kuramoto_sivashinsky
from .solvers.swift_hohenberg.solver import solve_swift_hohenberg

SOLVERS: dict[str, Callable[..., tuple[np.ndarray, dict]]] = {
    "swift_hohenberg":      solve_swift_hohenberg,
    "kuramoto_sivashinsky": solve_kuramoto_sivashinsky,
    "gray_scott":           solve_gray_scott,
}

# Passed positionally by the pipeline from PatternConfig/JobConfig, so setting
# them again through `params` would be ambiguous about which wins.
RESERVED = ("N", "steps", "seed")


def accepted_params(model: str) -> list[str]:
    """Every parameter `model` accepts, minus the ones the pipeline owns."""
    fn = SOLVERS[model]
    return [
        name for name in inspect.signature(fn).parameters
        if name not in RESERVED
    ]


def defaults(model: str) -> dict[str, Any]:
    """The solver's own default for each of its parameters."""
    fn = SOLVERS[model]
    return {
        name: p.default
        for name, p in inspect.signature(fn).parameters.items()
        if p.default is not inspect.Parameter.empty
    }


def check_params(pattern: PatternConfig) -> list[str]:
    """Problems with `pattern.params` against its model. Empty means fine."""
    if pattern.model not in SOLVERS:
        return [
            f"unknown model {pattern.model!r} — choose one of "
            f"{', '.join(sorted(SOLVERS))}"
        ]
    ok = accepted_params(pattern.model)
    problems = []
    for key in sorted(pattern.params):
        if key in RESERVED:
            problems.append(
                f"set {key!r} directly rather than under [pattern.params] "
                f"— it is shared by every model"
            )
        elif key not in ok:
            problems.append(
                f"{pattern.model} has no parameter {key!r} — it accepts "
                f"{', '.join(ok)}"
            )
    return problems


def solve(pattern: PatternConfig, n: int,
          overrides: dict[str, Any] | None = None) -> tuple[np.ndarray, dict]:
    """
    Run the configured model at NxN and return `(field, info)`.

    `info` is the solver's own dict — it carries `status` plus every parameter
    actually used, which is what ends up in the provenance sidecar. `status` is
    not checked here; the pipeline decides whether a blown-up field is fatal.
    """
    problems = check_params(pattern)
    if problems:
        raise ValueError("; ".join(problems))

    kwargs: dict[str, Any] = dict(pattern.params)
    # Values the pipeline derives rather than the user setting them - currently
    # the domain size L, computed from scale_mm and unique_extent_mm so one
    # period covers a known number of millimetres. These win over params: a
    # derived physical quantity should not be silently contradicted by a
    # leftover solver-unit value.
    if overrides:
        kwargs.update(overrides)
    kwargs["N"] = int(n)
    # None means "whatever this solver considers sensible" — the three disagree
    # (gray_scott wants 6000 steps and seed 5; the others want fewer and 0), and
    # inheriting each one's own default is more useful than imposing a number.
    if pattern.steps is not None:
        kwargs["steps"] = int(pattern.steps)
    if pattern.seed is not None:
        kwargs["seed"] = int(pattern.seed)

    return SOLVERS[pattern.model](**kwargs)
