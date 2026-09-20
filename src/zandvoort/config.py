# src/zandvoort/config.py
"""
Typed configuration for a fabrication job.

The config file is the interface: every value a user changes lives in a TOML
preset, not on the command line. The dataclasses here mirror that file's five
groups, and are frozen - once a `JobConfig` exists it cannot be edited in place,
so a G-code file can never have been produced by a config different from the one
that was passed in.

    [model]     which model, how big its domain is, how big one wavelength is
    [tile]      the window cut out of it: size, position, sample resolution
    [depth]     how field values become millimetres of relief
    [wall]      the printed object beyond the patterned face
    [printer]   machine settings

Presets are TOML (read with stdlib `tomllib`); provenance sidecars are JSON.
"""
import json
import tomllib
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


def layer_count(height_mm: float, layer_height: float) -> int:
    """How many whole layers fit in `height_mm`."""
    if layer_height <= 0:
        return 0
    raw = height_mm / layer_height
    # Some heights that divide exactly in decimal land just below an integer in
    # binary floating point - 50.4 / 0.2 is 251.99999999999997 - where a plain
    # int() would drop a layer that genuinely fits. Sweeping exact multiples of
    # the common layer heights, that hits about one height in six. Only a
    # division within a hair of an integer is snapped; a real remainder
    # (200 / 0.3 = 666.67) still truncates, so the wall never overshoots.
    nearest = round(raw)
    if abs(raw - nearest) < 1e-9 * max(1.0, abs(raw)):
        return int(nearest)
    return int(raw)


@dataclass(frozen=True)
class ModelConfig:
    """The infinite field: which model generates it, and at what physical size."""
    name: str = "swift_hohenberg"
    # How many millimetres one period of the field spans. The tile is cut from
    # this, so it must be at least as large as the tile or the pattern repeats.
    domain_mm: float = 200.0
    # Physical size of one wavelength. Only models that take a `wavelength`
    # parameter can honour it; see JobConfig.has_wavelength.
    wavelength_mm: float = 30.0
    # Solver grid resolution. Purely a quality-versus-speed knob now that
    # sampling is decoupled from it: 256 gives ~38 cells per wavelength in about
    # ten seconds, where 666 takes two minutes for no visible gain.
    solver_n: int = 256
    # None means "use the solver's own default" - the three disagree about what
    # is sensible (gray_scott wants 6000 steps and seed 5, the others fewer
    # and 0), and inheriting each one's judgement beats imposing a number here.
    steps: int | None = None
    seed: int | None = None
    # Free-form, and validated against the chosen solver's signature rather than
    # a union of every model's vocabulary. See models.check_params.
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TileConfig:
    """One physical printed piece, cut out of the model's domain."""
    width_mm: float = 200.0
    height_mm: float = 200.0
    # Slide the window around the domain to find a nicer crop, without
    # re-solving or changing the seed. Adjacent offsets give tiles whose pattern
    # runs continuously across the seam.
    offset_x_mm: float = 0.0
    offset_y_mm: float = 0.0
    # Samples across the width; the number of points on each layer's front
    # profile before fillets are added. 666 over 200mm is ~0.3mm spacing, which
    # matches the default layer height.
    resolution: int = 666


@dataclass(frozen=True)
class DepthConfig:
    # The field's range is mapped onto +/- this, so the front face reaches
    # exactly this far either side of wall.y_front_center_mm.
    relief_mm: float = 3.0


@dataclass(frozen=True)
class WallConfig:
    depth_mm: float = 20.0
    y_front_center_mm: float = 20.0
    fillet_length_mm: float = 3.0

    @property
    def y_back_mm(self) -> float:
        return self.y_front_center_mm + self.depth_mm


@dataclass(frozen=True)
class PrintConfig:
    layer_height: float = 0.3
    nozzle_width: float = 0.8
    filament_diameter: float = 1.75
    # Flow calibration. 1.0 is the geometric bead volume; raise it if walls come
    # out thin, lower it if they bulge.
    extrusion_multiplier: float = 1.0
    hotend_temp: int = 245
    bed_temp: int = 85
    # 0-255. Stated explicitly so a part does not inherit whatever the previous
    # job left running.
    fan_speed: int = 0
    print_speed: int = 1800
    first_layer_speed: int = 900
    travel_speed: int = 18000
    retract_length: float = 0.8
    retract_speed: int = 1500
    # Where the head goes when the print finishes.
    park_x: float = 125.0
    park_y: float = 200.0


@dataclass(frozen=True)
class Problem:
    """A validation finding. `level` is "error" (blocking) or "warning"."""
    level: str
    message: str

    def __str__(self) -> str:
        return f"{self.level}: {self.message}"


@dataclass(frozen=True)
class JobConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    tile: TileConfig = field(default_factory=TileConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    wall: WallConfig = field(default_factory=WallConfig)
    printer: PrintConfig = field(default_factory=PrintConfig)

    @property
    def n_layers(self) -> int:
        return layer_count(self.tile.height_mm, self.printer.layer_height)

    @property
    def printed_height_mm(self) -> float:
        return self.n_layers * self.printer.layer_height

    @property
    def has_wavelength(self) -> bool:
        """Whether this model can honour `wavelength_mm`."""
        from . import models  # local import: models imports this module
        return models.has_wavelength(self.model.name)

    @property
    def solver_wavelength(self) -> float | None:
        """The wavelength the solver will use, in its own units."""
        from . import models  # local import: models imports this module
        if not self.has_wavelength:
            return None
        default = models.defaults(self.model.name)["wavelength"]
        return float(self.model.params.get("wavelength", default))

    @property
    def domain_L(self) -> float | None:
        """The solver's domain size in its own units."""
        wavelength = self.solver_wavelength
        if wavelength is None or self.model.wavelength_mm <= 0:
            return None
        # Makes one solver wavelength come out at wavelength_mm millimetres, so
        # one period of the field spans exactly domain_mm.
        return self.model.domain_mm * wavelength / self.model.wavelength_mm

    def validate(self) -> list[Problem]:
        errors: list[Problem] = []
        warnings: list[Problem] = []

        mod, tile, dep, w, p = (
            self.model, self.tile, self.depth, self.wall, self.printer)

        # --- printer ---
        for name, value in (("layer_height", p.layer_height),
                            ("nozzle_width", p.nozzle_width),
                            ("filament_diameter", p.filament_diameter),
                            ("extrusion_multiplier", p.extrusion_multiplier),
                            ("print_speed", p.print_speed),
                            ("first_layer_speed", p.first_layer_speed),
                            ("travel_speed", p.travel_speed),
                            ("retract_speed", p.retract_speed)):
            if value <= 0:
                errors.append(Problem("error", f"{name} must be positive, got {value}"))
        if p.retract_length < 0:
            errors.append(Problem(
                "error", f"retract_length cannot be negative, got {p.retract_length}"))
        if not 150 <= p.hotend_temp <= 350:
            errors.append(Problem(
                "error",
                f"hotend_temp {p.hotend_temp} is outside 150-350C - the printer "
                f"would be told to extrude through a cold or overheated nozzle",
            ))
        if not 0 <= p.bed_temp <= 150:
            errors.append(Problem(
                "error", f"bed_temp {p.bed_temp} is outside 0-150C"))
        if not 0 <= p.fan_speed <= 255:
            errors.append(Problem(
                "error", f"fan_speed must be 0-255, got {p.fan_speed}"))

        # --- model ---
        for name, value in (("wavelength_mm", mod.wavelength_mm),
                            ("domain_mm", mod.domain_mm)):
            if value <= 0:
                errors.append(Problem("error", f"{name} must be positive, got {value}"))
        if mod.solver_n < 8:
            errors.append(Problem(
                "error", f"solver_n must be at least 8, got {mod.solver_n}"))
        if mod.steps is not None and mod.steps < 1:
            errors.append(Problem("error", f"steps must be at least 1, got {mod.steps}"))

        from . import models  # local import: models imports this module
        if mod.name not in models.MODELS:
            errors.append(Problem(
                "error",
                f"unknown model {mod.name!r} - choose one of "
                f"{', '.join(sorted(models.MODELS))}",
            ))
        else:
            errors.extend(Problem("error", m) for m in models.check_params(mod))

        # --- tile ---
        for name, value in (("width_mm", tile.width_mm), ("height_mm", tile.height_mm)):
            if value <= 0:
                errors.append(Problem("error", f"tile {name} must be positive, got {value}"))
        if tile.resolution < 4:
            errors.append(Problem(
                "error", f"tile resolution must be at least 4, got {tile.resolution}"))

        # The field is periodic, so a tile larger than the domain does not fail -
        # it silently wraps and prints the same pattern twice.
        biggest = max(tile.width_mm, tile.height_mm)
        if mod.domain_mm > 0 and biggest > mod.domain_mm + 1e-9:
            errors.append(Problem(
                "error",
                f"the tile is {biggest:g}mm across but the field repeats every "
                f"{mod.domain_mm:g}mm - the pattern would visibly repeat. Raise "
                f"domain_mm to at least {biggest:g} (and solver_n with it).",
            ))

        if p.layer_height > 0 and self.n_layers < 1:
            errors.append(Problem(
                "error",
                f"tile height_mm {tile.height_mm} is smaller than one layer "
                f"({p.layer_height}mm) - nothing to print",
            ))

        # --- geometry ---
        if dep.relief_mm <= 0:
            errors.append(Problem(
                "error",
                f"relief_mm must be positive, got {dep.relief_mm} - the field's "
                f"range is mapped onto +/- this",
            ))
        if w.depth_mm <= 0:
            errors.append(Problem(
                "error", f"wall depth_mm must be positive, got {w.depth_mm}"))

        front_min = w.y_front_center_mm - dep.relief_mm
        if front_min < 0:
            errors.append(Problem(
                "error",
                f"front face reaches y={front_min:.2f}mm, behind the origin - raise "
                f"y_front_center_mm above {dep.relief_mm}",
            ))

        # Front and back fillets must not collide. The front ones rise to
        # (front peak + fillet); the back ones start at (y_back - fillet).
        gap = w.depth_mm - dep.relief_mm
        if w.fillet_length_mm * 2 >= gap:
            errors.append(Problem(
                "error",
                f"fillet_length_mm {w.fillet_length_mm} is too large for a "
                f"{w.depth_mm}mm deep wall with {dep.relief_mm}mm relief - "
                f"must be under {gap / 2:.2f}mm or the front and back fillets collide",
            ))
        if w.fillet_length_mm * 2 >= tile.width_mm:
            errors.append(Problem(
                "error",
                f"fillet_length_mm {w.fillet_length_mm} is at least half the tile "
                f"width {tile.width_mm} - the two corner fillets would overlap",
            ))
        if w.fillet_length_mm < 0:
            errors.append(Problem(
                "error", f"fillet_length_mm cannot be negative, got {w.fillet_length_mm}"))

        # --- warnings ---
        if mod.name in models.MODELS and not self.has_wavelength:
            warnings.append(Problem(
                "warning",
                f"wavelength_mm is not honoured for {mod.name} - its feature size "
                f"comes from the dynamics, not a wavelength parameter. Scale the "
                f"pattern with domain_mm instead.",
            ))
        elif mod.wavelength_mm > 0:
            across = min(tile.width_mm, tile.height_mm) / mod.wavelength_mm
            if across < 2.0:
                warnings.append(Problem(
                    "warning",
                    f"only {across:.1f} wavelengths fit across the tile at "
                    f"wavelength_mm {mod.wavelength_mm} - the pattern will not read "
                    f"as one. Lower wavelength_mm or enlarge the tile.",
                ))

        if p.nozzle_width > 0 and p.layer_height / p.nozzle_width > 0.75:
            warnings.append(Problem(
                "warning",
                f"layer_height {p.layer_height} is more than 75% of nozzle_width "
                f"{p.nozzle_width} - layers may not bond reliably",
            ))

        return errors + warnings


# --- TOML presets ---------------------------------------------------------

GROUPS: dict[str, type] = {
    "model": ModelConfig,
    "tile": TileConfig,
    "depth": DepthConfig,
    "wall": WallConfig,
    "printer": PrintConfig,
}


def _coerce(default: Any, value: Any) -> Any:
    """Nudge a TOML scalar to the type the field's default implies."""
    # TOML writes whole numbers without a decimal point, so `width_mm = 200`
    # arrives as an int where a float is wanted. Using the default as the type
    # oracle avoids depending on how a Python version stores annotations. bool
    # is checked first because it is a subclass of int.
    if isinstance(value, bool) or isinstance(default, bool):
        return value
    if isinstance(default, float) and isinstance(value, int):
        return float(value)
    if isinstance(default, int) and isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _default_of(f: Any) -> Any:
    """A field's default, calling its factory when it has one."""
    if f.default is not MISSING:
        return f.default
    if f.default_factory is not MISSING:
        return f.default_factory()
    return None


def _group_from_dict(cls: type, data: dict[str, Any], where: str) -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(
            f"unknown setting(s) in [{where}]: {', '.join(sorted(unknown))}. "
            f"Valid: {', '.join(sorted(known))}"
        )
    return cls(**{name: _coerce(_default_of(known[name]), value)
                  for name, value in data.items()})


def job_from_dict(data: dict[str, Any]) -> JobConfig:
    """Build a JobConfig from a nested dict, as parsed from TOML."""
    unknown = set(data) - set(GROUPS)
    if unknown:
        raise ValueError(
            f"unknown config section(s): {', '.join(sorted(unknown))}. "
            f"Valid: {', '.join(sorted(GROUPS))}"
        )
    built = {
        name: _group_from_dict(cls, dict(data.get(name, {})), name)
        for name, cls in GROUPS.items()
    }
    return JobConfig(**built)


def load_job(path: str | Path) -> JobConfig:
    """Read a TOML preset. Anything absent falls back to the dataclass default."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError(f"no preset at {path}") from None
    try:
        # utf-8-sig, not utf-8: plenty of Windows editors write a UTF-8 BOM, and
        # tomllib rejects the resulting leading character with a baffling
        # "Invalid statement at line 1, column 1".
        data = tomllib.loads(raw.decode("utf-8-sig"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path} is not valid TOML: {exc}") from None
    try:
        return job_from_dict(data)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None


def to_dict(job: JobConfig, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """The resolved job as plain data, for the provenance sidecar."""
    out: dict[str, Any] = asdict(job)
    # asdict drops properties, so the derived values are re-added by hand.
    out["derived"] = {
        "n_layers": job.n_layers,
        "printed_height_mm": job.printed_height_mm,
        "has_wavelength": job.has_wavelength,
        "solver_wavelength": job.solver_wavelength,
        "domain_L": job.domain_L,
        "y_back_mm": job.wall.y_back_mm,
    }
    if extra:
        out.update(extra)
    return out


def write_sidecar(job: JobConfig, path: str | Path,
                  extra: dict[str, Any] | None = None) -> Path:
    """Write the resolved config as JSON next to whatever it produced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_dict(job, extra), indent=2, default=str), encoding="utf-8")
    return path


def describe(job: JobConfig) -> str:
    """Human-readable dump of a resolved job, for `zan validate`."""
    lines = []
    for name in GROUPS:
        group = getattr(job, name)
        lines.append(f"[{name}]")
        for f in fields(group):
            lines.append(f"  {f.name:<20} {getattr(group, f.name)}")

    domain_L = job.domain_L
    lines.append("[derived]")
    lines.append(f"  {'n_layers':<20} {job.n_layers}")
    lines.append(f"  {'printed_height_mm':<20} {job.printed_height_mm:.2f}")
    lines.append(f"  {'domain_L':<20} "
                 f"{'n/a (no wavelength)' if domain_L is None else f'{domain_L:.3f}'}")
    if job.model.wavelength_mm > 0 and job.has_wavelength:
        lines.append(f"  {'wavelengths across':<20} "
                     f"{job.tile.width_mm / job.model.wavelength_mm:.1f} x "
                     f"{job.tile.height_mm / job.model.wavelength_mm:.1f}")
    lines.append(f"  {'y_back_mm':<20} {job.wall.y_back_mm}")
    return "\n".join(lines)
