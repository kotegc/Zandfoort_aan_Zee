# src/zandvoort/visualize.py
"""
Figures for a pattern field and a toolpath.

matplotlib and Plotly are optional extras, imported inside the functions that
need them rather than at module scope. That keeps `zandvoort.geometry` and the
G-code path importable on a machine with nothing but numpy — generating a print
should never require a plotting stack.
"""
from pathlib import Path
from typing import Sequence

import numpy as np

from .geometry import Layer

_INSTALL_HINT = (
    "install the plotting extras with: pip install -e \".[viz]\""
)


def _require(module: str, package: str):
    try:
        return __import__(module, fromlist=["__name__"])
    except ImportError:
        raise ImportError(
            f"{package} is needed to draw this figure but is not installed — {_INSTALL_HINT}"
        ) from None


def plot_field(field: np.ndarray, out_path: str | Path | None = None,
               cmap: str = "magma", dpi: int = 150, show: bool = False):
    """
    Heatmap of a raw pattern field. Returns the matplotlib Figure.

    `out_path` is explicit rather than inferred — the notebook used to guess at
    `Path.cwd().parent`, which only worked when it happened to be run from
    `notebooks/`.
    """
    plt = _require("matplotlib.pyplot", "matplotlib")

    fig, ax = plt.subplots()
    im = ax.imshow(field, cmap=cmap)
    fig.colorbar(im, ax=ax)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def _padded_range(values: Sequence[float], frac: float = 0.25) -> list[float]:
    """
    Pad an axis by a fraction of its own span.

    Every axis gets the same *proportional* padding, so the wall's real
    200x200x20mm proportions render honestly — no cropping and no distortion —
    whatever the camera angle. Padding by a fixed number of millimetres instead
    would visibly squash the 20mm depth axis against the 200mm ones.
    """
    lo, hi = min(values), max(values)
    pad = (hi - lo) * frac
    return [lo - pad, hi + pad]


def plot_toolpath(layers: list[Layer], out_path: str | Path | None = None,
                  every: int = 10, width: int = 1400, height: int = 1000,
                  scale: int = 2, show: bool = False,
                  title: str = "Layer loops"):
    """
    3D preview of the toolpath, coloured bottom-to-top. Returns the Plotly Figure.

    `every` thins the stack — drawing all 666 loops is unreadable and slow, and
    every tenth reads as a solid form while staying interactive.

    Writing a raster `out_path` needs kaleido; an `.html` suffix writes an
    interactive page instead and needs nothing extra.
    """
    go = _require("plotly.graph_objects", "plotly")
    from plotly.colors import sample_colorscale

    if not layers:
        raise ValueError("no layers to preview")
    if every < 1:
        raise ValueError(f"every must be at least 1, got {every}")

    fig = go.Figure()
    plotted_x: list[float] = []
    plotted_y: list[float] = []
    plotted_z: list[float] = []

    span = max(len(layers) - 1, 1)
    for i, layer in enumerate(layers):
        if i % every != 0:
            continue
        fig.add_trace(go.Scatter3d(
            x=layer.x,
            y=layer.y,
            z=[layer.z] * len(layer.x),
            mode="lines",
            line=dict(color=sample_colorscale("magma", i / span)[0], width=2),
            showlegend=False,
        ))
        plotted_x.extend(layer.x)
        plotted_y.extend(layer.y)
        plotted_z.append(layer.z)

    fig.update_layout(
        scene=dict(
            xaxis=dict(title="X (mm)", showgrid=False, showbackground=False,
                       range=_padded_range(plotted_x)),
            yaxis=dict(title="Y (mm)", showgrid=False, showbackground=False,
                       range=_padded_range(plotted_y)),
            zaxis=dict(title="Z (mm)", showgrid=False, showbackground=False,
                       range=_padded_range(plotted_z)),
            aspectmode="data",
            camera=dict(
                eye=dict(x=1.8, y=-1.8, z=1.8),
                projection=dict(type="orthographic"),
            ),
        ),
        title=title,
    )

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".html":
            fig.write_html(str(out_path))
        else:
            try:
                fig.write_image(str(out_path), width=width, height=height, scale=scale)
            except Exception as exc:
                raise RuntimeError(
                    f"could not write {out_path}: static image export needs kaleido "
                    f"({_INSTALL_HINT}). Use an .html suffix for an interactive "
                    f"preview with no extra dependency. Original error: {exc}"
                ) from None
    if show:
        fig.show()
    return fig
