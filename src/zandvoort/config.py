# src/zandvoort/config.py
"""
Typed configuration for a fabrication job.

The config file is the interface: every value a user changes lives in a TOML
preset, not on the command line. The dataclasses here mirror that file's five
groups, and are frozen - once a `JobConfig` exists it cannot be edited in place,
so a G-code file can never have been produced by a config different from the one
that was passed in.

    [pattern]   the infinite field: which model, how big a ripple is
    [section]   the window cut from it: size, position, sample resolution
    [depth]     how field values become millimetres of relief
    [wall]      the printed object beyond the patterned face
    [printer]   machine settings

Presets are TOML (read with stdlib `tomllib`); provenance sidecars are JSON.
"""
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .field import DEFAULT_SOLVER_WAVELENGTH


def layer_count(height_mm: float, layer_height: float) -> int:
    """
    How many layers fit in `height_mm`.

    Truncating rather than rounding means the wall comes out at or just under
    the requested height, never over. Lives at module level so that anything
    handed only a height and a layer height arrives at the same number the
    config reports.

    The near-integer check is load-bearing, not defensive. Some heights that
    divide exactly in decimal land just *below* an integer in binary floating
    point, where a plain int() would quietly drop a layer that genuinely fits:
    50.4 / 0.2 is 251.99999999999997, so a 50.4mm wall at 0.2mm layers would
    come out 251 layers and 0.2mm short. Sweeping exact multiples of the common
    layer heights, this hits roughly one height in six. Only a division that is
    within a hair of an integer is snapped; a real remainder (200 / 0.3 =
    666.67) still truncates, which is what keeps the wall from overshooting.
    """
    if layer_height <= 0:
        return 0
    raw = height_mm / layer_height
    nearest = round(raw)
    if abs(raw - nearest) < 1e-9 * max(1.0, abs(raw)):
        return int(nearest)
    return int(raw)


@dataclass(frozen=True)
class PatternConfig:
    """
    The infinite field: which model generates it and at what physical scale.

    `params` is deliberately free-form: the three solvers take genuinely
    different arguments (gray_scott has F/K/Du/Dv and no domain size;
    kuramoto_sivashinsky has init_amp/dealias). Anything in here is forwarded to
    the chosen solver and validated against *its* signature by
    `patterns.check_params`, so this module needs to know nothing about one
    model's vocabulary versus another's.
    """
    model: str = "swift_hohenberg"
    # Physical size of one ripple. The knob that used to not exist - ripple size
    # was an accident of wall width.
    scale_mm: float = 30.0
    # How much pattern exists before it repeats. The physical spelling of the
    # solver's domain size L; a section wider than this will visibly tile.
    unique_extent_mm: float = 200.0
    # Solver grid resolution. Purely a quality-versus-speed knob now that
    # sampling is decoupled from it: 256 gives ~38 cells per ripple in about ten
    # seconds, where 666 takes two minutes for no visible gain.
    solver_n: int = 256
    # None means "use the solver's own default" - the three disagree about what
    # is sensible (gray_scott wants 6000 steps and seed 5, the others fewer
    # and 0), and inheriting each one's judgement beats imposing a number here.
    steps: int | None = None
    seed: int | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SectionConfig:
    """The window cut out of the infinite field. All lengths in millimetres."""
    width_mm: float = 200.0
    height_mm: float = 200.0
    # Slide the window around the pattern to find a nicer crop, without
    # re-solving or changing the seed.
    offset_x_mm: float = 0.0
    offset_y_mm: float = 0.0
    # Samples across the width; the number of points on each layer's front
    # profile before fillets are added. 666 over 200mm is ~0.3mm spacing, which
    # matches the default layer height.
    resolution: int = 666


@dataclass(frozen=True)
class DepthConfig:
    """How field values in [-1, 1] become millimetres of relief."""
    amplitude_mm: float = 3.0


@dataclass(frozen=True)
class WallConfig:
    """The printed object, beyond the patterned front face."""
    depth_mm: float = 20.0
    y_front_center_mm: float = 20.0
    fillet_length_mm: float = 3.0

    @property
    def y_back_mm(self) -> float:
        """Y of the flat back face."""
        return self.y_front_center_mm + self.depth_mm


@dataclass(frozen=True)
class PrintConfig:
    """Machine settings. Speeds are mm/min, matching G-code F words."""
    layer_height: float = 0.3
    nozzle_width: float = 0.8
    filament_diameter: float = 1.75
    hotend_temp: int = 245
    bed_temp: int = 85
    print_speed: int = 1800
    first_layer_speed: int = 900
    travel_speed: int = 18000
    retract_length: float = 0.8
    retract_speed: int = 1500


@dataclass(frozen=True)
class Problem:
    """A validation finding. `level` is "error" (blocking) or "warning"."""
    level: str
    message: str

    def __str__(self) -> str:
        return f"{self.level}: {self.message}"


@dataclass(frozen=True)
class JobConfig:
    pattern: PatternConfig = field(default_factory=PatternConfig)
    section: SectionConfig = field(default_factory=SectionConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    wall: WallConfig = field(default_factory=WallConfig)
    printer: PrintConfig = field(default_factory=PrintConfig)

    @property
    def n_layers(self) -> int:
        """
        Count of physical print layers - one per row of the sampled window.

        With the default 200mm section at 0.3mm layers that is 666 layers and a
        real height of 199.8mm; `validate` warns about the shortfall rather than
        erroring, because it is usually fine and occasionally not.
        """
        return layer_count(self.section.height_mm, self.printer.layer_height)

    @property
    def printed_height_mm(self) -> float:
        return self.n_layers * self.printer.layer_height

    @property
    def solver_wavelength(self) -> float:
        """Ripple wavelength in solver units, as the chosen solver sees it."""
        return float(self.pattern.params.get("wavelength", DEFAULT_SOLVER_WAVELENGTH))

    @property
    def domain_L(self) -> float:
        """
        Solver domain size, derived so that one period spans
        `unique_extent_mm` of physical pattern.

        At the defaults: 200 * 6 / 30 = 40.0, which is exactly the solver's own
        default - the committed 200x200 tile was implicitly a 30mm-ripple design
        all along.
        """
        return self.pattern.unique_extent_mm * self.solver_wavelength / self.pattern.scale_mm

    @property
    def supports_scale(self) -> bool:
        """
        Whether `scale_mm` can be honoured for the chosen model.

        Setting a physical ripple size requires a solver that takes both a
        domain size and a wavelength. Only swift_hohenberg does: kuramoto
        _sivashinsky has a domain but no wavelength, and gray_scott has neither -
        their pattern scale comes out of the dynamics, not a parameter.
        """
        from . import patterns  # local import: patterns imports this module
        if self.pattern.model not in patterns.SOLVERS:
            return False
        accepted = patterns.accepted_params(self.pattern.model)
        return "L" in accepted and "wavelength" in accepted

    def validate(self) -> list[Problem]:
        """Return everything wrong or suspicious about this job, errors first."""
        errors: list[Problem] = []
        warnings: list[Problem] = []

        pat, sec, dep, w, p = (
            self.pattern, self.section, self.depth, self.wall, self.printer)

        # --- printer ---
        for name, value in (("layer_height", p.layer_height),
                            ("nozzle_width", p.nozzle_width),
                            ("filament_diameter", p.filament_diameter)):
            if value <= 0:
                errors.append(Problem("error", f"{name} must be positive, got {value}"))

        # --- pattern scale ---
        for name, value in (("scale_mm", pat.scale_mm),
                            ("unique_extent_mm", pat.unique_extent_mm)):
            if value <= 0:
                errors.append(Problem("error", f"{name} must be positive, got {value}"))
        if pat.solver_n < 8:
            errors.append(Problem(
                "error", f"solver_n must be at least 8, got {pat.solver_n}"))

        # --- section ---
        for name, value in (("width_mm", sec.width_mm), ("height_mm", sec.height_mm)):
            if value <= 0:
                errors.append(Problem("error", f"section {name} must be positive, got {value}"))
        if sec.resolution < 4:
            errors.append(Problem(
                "error",
                f"section resolution must be at least 4, got {sec.resolution}"))

        if p.layer_height > 0 and self.n_layers < 1:
            errors.append(Problem(
                "error",
                f"section height_mm {sec.height_mm} is smaller than one layer "
                f"({p.layer_height}mm) - nothing to print",
            ))

        # --- geometry ---
        front_min = w.y_front_center_mm - dep.amplitude_mm
        if front_min < 0:
            errors.append(Problem(
                "error",
                f"front face reaches y={front_min:.2f}mm, behind the origin - raise "
                f"y_front_center_mm above {dep.amplitude_mm}",
            ))

        # Front and back fillets must not collide. The front ones rise to
        # (front peak + fillet); the back ones start at (y_back - fillet).
        gap = w.depth_mm - dep.amplitude_mm
        if w.fillet_length_mm * 2 >= gap:
            errors.append(Problem(
                "error",
                f"fillet_length_mm {w.fillet_length_mm} is too large for a "
                f"{w.depth_mm}mm deep wall with {dep.amplitude_mm}mm amplitude - "
                f"must be under {gap / 2:.2f}mm or the front and back fillets collide",
            ))
        if w.fillet_length_mm * 2 >= sec.width_mm:
            errors.append(Problem(
                "error",
                f"fillet_length_mm {w.fillet_length_mm} is at least half the section "
                f"width {sec.width_mm} - the two corner fillets would overlap",
            ))
        if w.fillet_length_mm < 0:
            errors.append(Problem(
                "error", f"fillet_length_mm cannot be negative, got {w.fillet_length_mm}"))

        # --- model ---
        from . import patterns  # local import: patterns imports this module
        if pat.model not in patterns.SOLVERS:
            errors.append(Problem(
                "error",
                f"unknown model {pat.model!r} - choose one of "
                f"{', '.join(sorted(patterns.SOLVERS))}",
            ))
        else:
            errors.extend(Problem("error", m) for m in patterns.check_params(pat))

        if pat.steps is not None and pat.steps < 1:
            errors.append(Problem("error", f"steps must be at least 1, got {pat.steps}"))

        # --- warnings ---
        shortfall = sec.height_mm - self.printed_height_mm
        if shortfall > 1e-9:
            warnings.append(Problem(
                "warning",
                f"section height_mm {sec.height_mm} is not a whole number of "
                f"{p.layer_height}mm layers - printing {self.n_layers} layers = "
                f"{self.printed_height_mm:.2f}mm, {shortfall:.2f}mm short",
            ))

        if pat.model in patterns.SOLVERS and not self.supports_scale:
            warnings.append(Problem(
                "warning",
                f"scale_mm is not honoured for {pat.model} - its pattern scale "
                f"comes from the dynamics, not a wavelength parameter. The field "
                f"will be sampled across the section instead.",
            ))
        elif pat.scale_mm > 0:
            across = min(sec.width_mm, sec.height_mm) / pat.scale_mm
            if across < 2.0:
                warnings.append(Problem(
                    "warning",
                    f"only {across:.1f} ripples fit across the section at "
                    f"scale_mm {pat.scale_mm} - the pattern will not read as one. "
                    f"Lower scale_mm or enlarge the section.",
                ))
            biggest = max(sec.width_mm, sec.height_mm)
            if biggest > pat.unique_extent_mm + 1e-9:
                warnings.append(Problem(
                    "warning",
                    f"the section is {biggest:g}mm across but the pattern only has "
                    f"{pat.unique_extent_mm:g}mm of unique detail - it will visibly "
                    f"repeat. Raise unique_extent_mm (and solver_n with it).",
                ))

        if p.nozzle_width > 0 and p.layer_height / p.nozzle_width > 0.75:
            warnings.append(Problem(
                "warning",
                f"layer_height {p.layer_height} is more than 75% of nozzle_width "
                f"{p.nozzle_width} - layers may not bond reliably",
            ))

        return errors + warnings


# --- TOML presets ---------------------------------------------------------

SECTIONS: dict[str, type] = {
    "pattern": PatternConfig,
    "section": SectionConfig,
    "depth": DepthConfig,
    "wall": WallConfig,
    "printer": PrintConfig,
}


def _coerce(default: Any, value: Any) -> Any:
    """
    Nudge a TOML scalar to the type the field's default implies.

    TOML writes whole numbers without a decimal point, so `width_mm = 200`
    arrives as an int where a float is wanted. Using the dataclass default as
    the type oracle avoids depending on how a given Python version happens to
    store annotations.
    """
    if isinstance(value, bool) or isinstance(default, bool):
        return value
    if isinstance(default, float) and isinstance(value, int):
        return float(value)
    if isinstance(default, int) and isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _section_from_dict(cls: type, data: dict[str, Any], where: str) -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(
            f"unknown setting(s) in [{where}]: {', '.join(sorted(unknown))}. "
            f"Valid: {', '.join(sorted(known))}"
        )
    return cls(**{name: _coerce(known[name].default, value)
                  for name, value in data.items()})


def job_from_dict(data: dict[str, Any]) -> JobConfig:
    """Build a JobConfig from a nested dict, as parsed from TOML."""
    unknown = set(data) - set(SECTIONS)
    if unknown:
        raise ValueError(
            f"unknown config section(s): {', '.join(sorted(unknown))}. "
            f"Valid: {', '.join(sorted(SECTIONS))}"
        )
    built = {
        name: _section_from_dict(cls, dict(data.get(name, {})), name)
        for name, cls in SECTIONS.items()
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
        # "Invalid statement at line 1, column 1". Decoding with -sig strips a
        # BOM if present and is otherwise identical.
        data = tomllib.loads(raw.decode("utf-8-sig"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path} is not valid TOML: {exc}") from None
    try:
        return job_from_dict(data)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None


def to_dict(job: JobConfig, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    The fully resolved job as plain data, for the provenance sidecar.

    Derived values are included explicitly: they are properties, so `asdict`
    would otherwise drop the very numbers someone reading the sidecar most wants
    to check.
    """
    out: dict[str, Any] = asdict(job)
    out["derived"] = {
        "n_layers": job.n_layers,
        "printed_height_mm": job.printed_height_mm,
        "domain_L": job.domain_L,
        "solver_wavelength": job.solver_wavelength,
        "supports_scale": job.supports_scale,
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
    for name in SECTIONS:
        group = getattr(job, name)
        lines.append(f"[{name}]")
        for f in fields(group):
            lines.append(f"  {f.name:<20} {getattr(group, f.name)}")
    lines.append("[derived]")
    lines.append(f"  {'n_layers':<20} {job.n_layers}")
    lines.append(f"  {'printed_height_mm':<20} {job.printed_height_mm:.2f}")
    lines.append(f"  {'domain_L':<20} {job.domain_L:.3f}")
    lines.append(f"  {'ripples across':<20} "
                 f"{job.section.width_mm / job.pattern.scale_mm:.1f} x "
                 f"{job.section.height_mm / job.pattern.scale_mm:.1f}")
    lines.append(f"  {'y_back_mm':<20} {job.wall.y_back_mm}")
    return "\n".join(lines)
