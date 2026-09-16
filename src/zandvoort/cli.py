# src/zandvoort/cli.py
"""
Command-line front end.

The CLI runs verbs; it does not take parameters. Every value that describes the
job lives in a TOML preset, so the way to change something is to edit the file
and re-run. That keeps one description of a design in one place - a G-code file
and its config sidecar always correspond to a preset you can open and read,
rather than to a shell command someone has since scrolled past.

The only flags here are about *this invocation*: which preset, where to write,
how much to print, whether to draw a figure.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from . import export, patterns, pipeline
from .config import describe, load_job

DEFAULT_PRESETS_DIR = Path("presets")
DEFAULT_OUT_DIR = Path("output")
DEFAULT_PRESET = "default"


def _add_preset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "preset", nargs="?", default=DEFAULT_PRESET, metavar="PRESET",
        help=f"preset name from {DEFAULT_PRESETS_DIR}/, or a path to a .toml "
             f"(default: {DEFAULT_PRESET})",
    )
    parser.add_argument(
        "--presets-dir", type=Path, default=DEFAULT_PRESETS_DIR,
        help=f"where bare preset names are looked up (default: {DEFAULT_PRESETS_DIR})",
    )


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out-dir", "-o", type=Path, default=DEFAULT_OUT_DIR,
                        help=f"directory for generated files (default: {DEFAULT_OUT_DIR})")
    parser.add_argument("--name", "-n", default=None,
                        help="basename for generated files (default: the preset name)")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="suppress progress output")


def _resolve_preset(value: str, presets_dir: Path) -> Path:
    """Accept either a path to a .toml or a bare preset name."""
    candidate = Path(value)
    if candidate.suffix or candidate.exists():
        return candidate
    return presets_dir / f"{value}.toml"


def _job_from_args(args: argparse.Namespace):
    """Load the preset named on the command line."""
    path = _resolve_preset(args.preset, args.presets_dir)
    try:
        job = load_job(path)
    except FileNotFoundError:
        raise FileNotFoundError(_missing_preset_message(path, args.presets_dir)) from None
    return job, path.stem


def _missing_preset_message(path: Path, presets_dir: Path) -> str:
    """
    Explain a missing preset in terms of what is actually wrong.

    The two causes need opposite advice, and telling someone to "run from the
    repo root" while they are standing in it is worse than saying nothing.
    """
    where = presets_dir.resolve()
    if presets_dir.is_dir():
        available = sorted(p.stem for p in presets_dir.glob("*.toml"))
        if available:
            return (f"no preset named {path.stem!r}. Available in {where}: "
                    f"{', '.join(available)}")
        return (f"no preset named {path.stem!r}, and {where} is empty — "
                f"add a .toml there or pass a path to one")
    return (f"no presets directory at {where} — run from the repo root, "
            f"pass --presets-dir, or give a path to a .toml")


def _progress(args: argparse.Namespace):
    if args.quiet:
        return pipeline._silent
    return lambda message: print(message, flush=True)


def _report_problems(job) -> int:
    """Print validation findings. Returns the number of errors."""
    problems = job.validate()
    errors = [p for p in problems if p.level == "error"]
    for p in problems:
        print(f"{p.level}: {p.message}",
              file=sys.stderr if p.level == "error" else sys.stdout)
    return len(errors)


# --- commands -------------------------------------------------------------

def cmd_generate(args: argparse.Namespace) -> int:
    job, stem = _job_from_args(args)
    name = args.name or stem
    if _report_problems(job):
        return 1
    pipeline.run(
        job, out_dir=args.out_dir, name=name, fmt=args.format,
        preview=args.preview, field_image=args.field_image,
        every=args.every, on_progress=_progress(args),
    )
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    job, stem = _job_from_args(args)
    name = args.name or stem
    if _report_problems(job):
        return 1
    on_progress = _progress(args)
    raw, _ = pipeline.solve(job, on_progress)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    npy = args.out_dir / f"{name}_field.npy"
    np.save(npy, raw)
    on_progress(f"wrote {npy}")

    if not args.no_image:
        from . import visualize
        png = args.out_dir / f"{name}_field.png"
        visualize.plot_field(raw, out_path=png)
        on_progress(f"wrote {png}")
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    from . import visualize

    job, stem = _job_from_args(args)
    name = args.name or stem
    if _report_problems(job):
        return 1
    on_progress = _progress(args)
    raw, _ = pipeline.solve(job, on_progress)
    _, window = pipeline.cut(job, raw, on_progress)
    layers = pipeline.build(job, window, on_progress)

    out = args.out_dir / f"{name}_preview{'.html' if args.html else '.png'}"
    visualize.plot_toolpath(
        layers, out_path=out, every=args.every,
        title=f"{job.pattern.model} layer loops (every {args.every}th)",
    )
    on_progress(f"wrote {out}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    job, _ = _job_from_args(args)
    print(describe(job))
    print()
    n_errors = _report_problems(job)
    if n_errors:
        print(f"\n{n_errors} error(s) — not printable", file=sys.stderr)
        return 1
    print("\nOK")
    return 0


def cmd_presets(args: argparse.Namespace) -> int:
    if not args.presets_dir.is_dir():
        print(f"no presets directory at {args.presets_dir}", file=sys.stderr)
        return 1
    found = sorted(args.presets_dir.glob("*.toml"))
    if not found:
        print(f"no presets in {args.presets_dir}", file=sys.stderr)
        return 1
    for path in found:
        try:
            job = load_job(path)
        except ValueError as exc:
            print(f"{path.stem:<12} INVALID: {exc}")
            continue
        print(
            f"{path.stem:<12} {job.pattern.model:<22} "
            f"{job.section.width_mm:g}x{job.section.height_mm:g}mm section  "
            f"{job.pattern.scale_mm:g}mm ripples  {job.n_layers} layers"
        )
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    for name in sorted(patterns.SOLVERS):
        accepted = patterns.accepted_params(name)
        scaled = "L" in accepted and "wavelength" in accepted
        note = "" if scaled else "   (scale_mm not applicable)"
        print(f"{name}{note}")
        for key, value in patterns.defaults(name).items():
            if key in patterns.RESERVED:
                continue
            print(f"    {key:<14} {value}")
    return 0


# --- wiring ---------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zandvoort",
        description="Generate pattern-formation geometry and export it for "
                    "printing. Settings live in the preset file, not on this "
                    "command line — edit presets/default.toml and re-run.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="run the whole pipeline to a printable file")
    _add_preset_args(gen)
    _add_output_args(gen)
    gen.add_argument("--format", "-f", default="gcode", choices=sorted(export.EXPORTERS),
                     help="output format (default: gcode)")
    gen.add_argument("--preview", action="store_true", help="also write a toolpath figure")
    gen.add_argument("--field-image", action="store_true", help="also write the pattern field")
    gen.add_argument("--every", type=int, default=10,
                     help="draw every Nth layer in the preview (default: 10)")
    gen.set_defaults(func=cmd_generate)

    slv = sub.add_parser("solve", help="run a model and save the raw field")
    _add_preset_args(slv)
    _add_output_args(slv)
    slv.add_argument("--no-image", action="store_true", help="save only the .npy")
    slv.set_defaults(func=cmd_solve)

    pre = sub.add_parser("preview", help="solve, build layers, and draw the toolpath")
    _add_preset_args(pre)
    _add_output_args(pre)
    pre.add_argument("--every", type=int, default=10,
                     help="draw every Nth layer (default: 10)")
    pre.add_argument("--html", action="store_true",
                     help="interactive HTML page instead of a PNG (needs no kaleido)")
    pre.set_defaults(func=cmd_preview)

    val = sub.add_parser("validate", help="resolve the config, print it, and check it")
    _add_preset_args(val)
    val.set_defaults(func=cmd_validate)

    lst = sub.add_parser("presets", help="list available presets")
    lst.add_argument("--presets-dir", type=Path, default=DEFAULT_PRESETS_DIR)
    lst.set_defaults(func=cmd_presets)

    mdl = sub.add_parser("models", help="list solvers and their parameters")
    mdl.set_defaults(func=cmd_models)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
