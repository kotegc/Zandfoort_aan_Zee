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

from . import export, field, geometry, models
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
    """Run the configured model, returning the raw field and the solver's info."""
    mod = job.model
    overrides: dict[str, float] = {}
    if job.has_wavelength:
        # The solver's domain size, derived so one period of the field covers
        # exactly domain_mm at the requested wavelength.
        overrides["L"] = job.domain_L
        on_progress(
            f"solving {mod.name} at {mod.solver_n}x{mod.solver_n}, "
            f"L={job.domain_L:.3f} ({mod.domain_mm:g}mm domain "
            f"at {mod.wavelength_mm:g}mm wavelength)"
        )
    else:
        on_progress(
            f"solving {mod.name} at {mod.solver_n}x{mod.solver_n} "
            f"({mod.domain_mm:g}mm domain; wavelength_mm not applicable)"
        )

    raw, info = models.solve(mod, n=mod.solver_n, overrides=overrides)

    status = info.get("status", "OK")
    if status != "OK":
        raise RuntimeError(
            f"{mod.name} did not converge: {status}. Try fewer steps or a smaller dt."
        )
    # Checked here rather than trusting each solver's `status`: only one of the
    # three reports a blowup, and a non-finite field otherwise reaches the
    # G-code as literal 'nan' coordinates.
    if not np.isfinite(raw).all():
        raise RuntimeError(
            f"{mod.name} produced a non-finite field - it diverged. "
            f"Try fewer steps or a smaller dt."
        )
    on_progress(f"  field {raw.shape}, range {raw.min():.3f} to {raw.max():.3f}")
    return raw, info


def cut(job: JobConfig, raw: np.ndarray,
        on_progress: Progress = _silent) -> tuple[np.ndarray, np.ndarray]:
    """Depth-map the whole field once, then cut the configured tile out of it."""
    depth = field.depth_map(raw, job.depth.relief_mm)
    tile = job.tile

    # Rows are printed one layer_height apart, so n rows span (n - 1) of them.
    # Sampling over tile.height_mm instead would stretch the pattern vertically
    # by nrows/(nrows - 1) and break isotropy.
    window = field.sample_window(
        depth,
        domain_mm=job.model.domain_mm,
        width_mm=tile.width_mm,
        height_mm=(job.n_layers - 1) * job.printer.layer_height,
        offset_x_mm=tile.offset_x_mm,
        offset_y_mm=tile.offset_y_mm,
        ncols=tile.resolution,
        nrows=job.n_layers,
    )

    on_progress(
        f"cut a {tile.width_mm:g}x{tile.height_mm:g}mm tile "
        f"({window.shape[1]}x{window.shape[0]} samples) at "
        f"offset {tile.offset_x_mm:g},{tile.offset_y_mm:g}mm"
    )
    return depth, window


def build(job: JobConfig, window: np.ndarray,
          on_progress: Progress = _silent) -> list[Layer]:
    """Sampled window -> printable layer loops."""
    layers = geometry.build_layers(window, job.tile, job.wall, job.printer)
    on_progress(
        f"built {len(layers)} layers, {len(layers[0])} points each, "
        f"top at {layers[-1].z:.2f}mm"
    )
    return layers


def run(job: JobConfig, out_dir: str | Path, name: str = "wall",
        fmt: str = "gcode", preview: bool = False, field_image: bool = False,
        every: int = 10, on_progress: Progress = _silent) -> Artifacts:
    """Solve, cut, build, optionally draw, export, and record what was used."""
    # Validated before any solver work: finding out that fillet_length_mm was
    # impossible should not cost ten seconds.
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
        # The raw field, so the colourbar reads in the solver's own units. The
        # depth map is a linear rescale of it, so the picture is the same.
        visualize.plot_field(raw, out_path=field_image_path)
        on_progress(f"wrote {field_image_path}")

    preview_path = None
    if preview:
        from . import visualize
        preview_path = out_dir / f"{name}_preview.png"
        visualize.plot_toolpath(
            layers, out_path=preview_path, every=every,
            title=f"{job.model.name} layer loops (every {every}th)",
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
