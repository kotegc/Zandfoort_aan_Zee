# src/zandvoort/export/__init__.py
"""
Exporters, registered by name.

Everything here turns a stack of `Layer`s plus a `PrintConfig` into a file. The
registry exists so the CLI's `--format` can grow a mesh or STL writer without
the CLI learning anything about it.

To add one, write a module exposing exactly two names:

    EXTENSION: str                                          e.g. ".stl"
    write(layers, printer, path) -> Path                    creates parents, returns path

then list it in EXPORTERS below. Nothing else has to change - the CLI reads its
`--format` choices straight off this dict.
"""
from pathlib import Path
from types import ModuleType

from ..config import PrintConfig
from ..geometry import Layer
from . import gcode

EXPORTERS: dict[str, ModuleType] = {
    "gcode": gcode,
}


def get(name: str) -> ModuleType:
    """Look up an exporter module by name."""
    try:
        return EXPORTERS[name]
    except KeyError:
        raise ValueError(
            f"unknown export format {name!r} — choose one of "
            f"{', '.join(sorted(EXPORTERS))}"
        ) from None


def write(name: str, layers: list[Layer], printer: PrintConfig, path: str | Path) -> Path:
    """Export `layers` in format `name` to `path`."""
    return get(name).write(layers, printer, Path(path))


def extension(name: str) -> str:
    """The file extension format `name` writes, including the dot."""
    return get(name).EXTENSION


__all__ = ["EXPORTERS", "extension", "gcode", "get", "write"]
