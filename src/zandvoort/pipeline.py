# src/zandvoort/pipeline.py
"""
The whole chain, composed: config -> field -> window -> layers -> file.

This is the only module that knows the order of operations. Everything it calls
is independently usable - the notebook reaches past this into `patterns`,
`field` and `geometry` directly when it wants to inspect a middle step - but
anything that just wants a finished print calls `run`.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import export, field, geometry, patterns
from .config import JobConfig, write_sidecar
from .geometry import Layer

Progress = Callable[[str], None]


def _silent(message: str) -> None:
    pass


@dataclass(frozen=True)
class Artifacts:
    """Everything one run produced, in memory and on disk."""
    job: JobConfig
    raw: np.ndarray
    depth: np.ndarray
    window: np.ndarray
    info: dict
    layers: list[Layer]
    output: Path | None = None
    sidecar: Path | None = None
    preview: Path | None = None
    field_image: Path | None = None

    @property
    def files(self) -> list[Path]:
        return [p for p in (self.output, self.sidecar, self.preview, self.field_image) if p]


def solve(job: JobConfig, on_progress: Progress = _silent) -> tuple[np.ndarray, dict]:
    """
    Run the configured model, returning the raw field and the solver's own info.

    When the model supports it, the solver's domain size is derived from
    `unique_extent_mm` and `scale_mm` so that one period covers exactly the
    requested amount of physical pattern. Models without a wavelength parameter
    (gray_scott, kuramoto_sivashinsky) are left to their own scale; `validate`
    warns about that rather than letting it pass silently.
    """
    overrides: dict[str, float] = {}
    if job.supports_scale:
        overrides["L"] = job.domain_L
        on_progress(
            f"solving {job.pattern.model} at {job.pattern.solver_n}x{job.pattern.solver_n}, "
            f"L={job.domain_L:.3f} ({job.pattern.unique_extent_mm:g}mm of unique pattern "
            f"at {job.pattern.scale_mm:g}mm ripples)"
        )
    else:
        on_progress(
            f"solving {job.pattern.model} at {job.pattern.solver_n}x{job.pattern.solver_n} "
            f"(scale_mm not applicable to this model)"
        )

    raw, info = patterns.solve(job.pattern, n=job.pattern.solver_n, overrides=overrides)

    status = info.get("status", "OK")
    if status != "OK":
        raise RuntimeError(
            f"{job.pattern.model} did not converge: {status}. "
            f"Try fewer steps or a smaller dt."
        )
    on_progress(f"  field {raw.shape}, range {raw.min():.3f} to {raw.max():.3f}")
    return raw, info


def cut(job: JobConfig, raw: np.ndarray,
        on_progress: Progress = _silent) -> tuple[np.ndarray, np.ndarray]:
    """
    Depth-map the whole field once, then cut the configured window out of it.

    Returns `(depth, window)` - the full depth map and the sampled section - so
    callers can inspect the pattern the section was taken from.
    """
    depth = field.depth_map(raw)

    sec = job.section
    if job.supports_scale:
        window = field.sample_window(
            depth,
            L=job.domain_L,
            scale_mm=job.pattern.scale_mm,
            solver_wavelength=job.solver_wavelength,
            width_mm=sec.width_mm,
            height_mm=sec.height_mm,
            offset_x_mm=sec.offset_x_mm,
            offset_y_mm=sec.offset_y_mm,
            ncols=sec.resolution,
            nrows=job.n_layers,
        )
    else:
        # No physical scale to honour, so stretch the one period across the
        # section - the old behaviour, kept for models without a wavelength.
        window = field.sample_window(
            depth,
            L=job.domain_L,
            scale_mm=job.pattern.scale_mm,
            solver_wavelength=job.solver_wavelength,
            width_mm=job.pattern.unique_extent_mm,
            height_mm=job.pattern.unique_extent_mm,
            offset_x_mm=0.0,
            offset_y_mm=0.0,
            ncols=sec.resolution,
            nrows=job.n_layers,
        )

    on_progress(
        f"cut a {sec.width_mm:g}x{sec.height_mm:g}mm window "
        f"({window.shape[1]}x{window.shape[0]} samples) at "
        f"offset {sec.offset_x_mm:g},{sec.offset_y_mm:g}mm"
    )
    return depth, window


def build(job: JobConfig, window: np.ndarray,
          on_progress: Progress = _silent) -> list[Layer]:
    """Sampled window -> printable layer loops."""
    layers = geometry.build_layers(
        window, job.section, job.wall, job.printer, job.depth)
    on_progress(
        f"built {len(layers)} layers, {len(layers[0])} points each, "
        f"top at {layers[-1].z:.2f}mm"
    )
    return layers


def run(job: JobConfig, out_dir: str | Path, name: str = "wall",
        fmt: str = "gcode", preview: bool = False, field_image: bool = False,
        every: int = 10, on_progress: Progress = _silent) -> Artifacts:
    """
    Solve, cut, build, optionally draw, export, and record what was used.

    Raises on any validation error before doing the solver's work - finding out
    that `fillet_length_mm` was impossible should not cost ten seconds.
    """
    problems = [p for p in job.validate() if p.level == "error"]
    if problems:
        raise ValueError(
            "config is not printable:\n  " + "\n  ".join(p.message for p in problems)
        )

    out_dir = Path(out_dir)
    raw, info = solve(job, on_progress)
    depth, window = cut(job, raw, on_progress)
    layers = build(job, window, on_progress)

    field_image_path = None
    if field_image:
        from . import visualize
        field_image_path = out_dir / f"{name}_field.png"
        # The raw field, not the depth map: the depth map is clamped at its 5th
        # and 95th percentiles, so plotting it shows flat saturated plateaus
        # where the solver actually has smooth gradation.
        visualize.plot_field(raw, out_path=field_image_path)
        on_progress(f"wrote {field_image_path}")

    preview_path = None
    if preview:
        from . import visualize
        preview_path = out_dir / f"{name}_preview.png"
        visualize.plot_toolpath(
            layers, out_path=preview_path, every=every,
            title=f"{job.pattern.model} layer loops (every {every}th)",
        )
        on_progress(f"wrote {preview_path}")

    output = export.write(fmt, layers, job.printer, out_dir / f"{name}{export.extension(fmt)}")
    on_progress(f"wrote {output} ({output.stat().st_size / 1024 / 1024:.1f} MB)")

    sidecar = write_sidecar(
        job,
        out_dir / f"{name}.config.json",
        extra={
            "solver_info": info,
            "outputs": {
                "format": fmt,
                "path": output.name,
                "n_layers": len(layers),
                "points_per_layer": len(layers[0]),
                "top_z_mm": layers[-1].z,
            },
        },
    )
    on_progress(f"wrote {sidecar}")

    return Artifacts(
        job=job, raw=raw, depth=depth, window=window, info=info, layers=layers,
        output=output, sidecar=sidecar,
        preview=preview_path, field_image=field_image_path,
    )
