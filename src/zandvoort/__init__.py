# src/zandvoort/__init__.py
"""
Zandvoort aan Zee - pattern-formation models exported as printable geometry.

The pipeline, in order:

    config   -> what to make            (JobConfig, TOML presets)
    models   -> the field               (wraps zandvoort.solvers)
    field    -> depth map, cut a tile   (sample_window)
    geometry -> printable layer loops   (Layer)
    export   -> a file on disk          (G-code)

`visualize` draws any of the middle steps; `pipeline.run` composes the whole
chain. Each module is usable on its own - the notebook calls them one at a time
to inspect what comes out between stages.
"""
__version__ = "0.2.0"

__all__ = [
    "config",
    "export",
    "field",
    "geometry",
    "models",
    "pipeline",
    "solvers",
    "utils",
    "visualize",
]
