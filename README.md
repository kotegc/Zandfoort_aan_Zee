# Zandvoort aan Zee
### A Study on Spatial Computing of Naturally Occurring Geometry

This self-directed study examines the underlying geometric structure of
naturally occurring surfaces, and demonstrates several computational
methods for modeling them. The project began as an exercise in
understanding how geometric data is represented from mathematical
expressions, and how those expressions can be modeled, manipulated, and
visualized. No novel algorithms are proposed. Rather, the work's intent is
to document an incremental learning process. The resulting workflow offers
a transparent reference for others intent on translating mathematical
concepts into physical outcomes.

In summer of 2025, I had the privilege of visiting Haarlem, in the
Netherlands, for the Amsterdam 2025 edition of CDFAM Computational Design
Symposium. On my day off, I traveled to Zandvoort aan Zee for a beach day,
and something captured my attention: intricate, loosely repeating patterns
carved into the sand bar by wave currents. As a designer, I could not help
but marvel at the aesthetic harmony of what I saw. As an engineer, I had
to ponder what logic underpinned it. I noticed that the patterns could be
grouped together with similar traits, and that the wave currents produced
several uniquely discernible pattern types. Pictured below is a
non-exhaustive set of the phenomena I was able to photograph.

| ![sand pattern A](assets/sand_photos/A_06.jpg) | ![sand pattern A](assets/sand_photos/A_07.jpg) | ![sand pattern B](assets/sand_photos/B_02.jpg) |
|---|---|---|
| ![sand pattern B](assets/sand_photos/B_04.jpg) | ![sand pattern C](assets/sand_photos/C_03.jpg) | ![sand pattern C](assets/sand_photos/C_04.jpg) |

Swift-Hohenberg is one exploratory direction toward reproducing these
patterns — not the most sophisticated method, and not a one-for-one
match, but an early step that already produces a strikingly similar
texture:

![Swift-Hohenberg generated pattern field](assets/figures/pattern_field.png)

**Status**: pattern generation and G-code export both work end to end.
Most active development is happening in
[`notebooks/G-Code_Generator.ipynb`](notebooks/G-Code_Generator.ipynb),
which has grown from a G-code exporter into the main workspace for
tying pattern generation through to fabrication output.

## How it works

- **`solvers/`** — the pattern-formation models themselves
  (`swift_hohenberg`, `kuramoto_sivashinsky`, `gray_scott`), written as
  standalone, typed Python so they're reusable outside any particular
  tool. Each returns `(field, info)`, where `info` carries a `status`
  field and the parameters actually used.
- **`notebooks/`** — `G-Code_Generator.ipynb`, the current active
  workspace: generate a pattern, turn it into a surface, export a
  3D-printer toolpath.

  ![Toolpath preview, colored by layer](assets/figures/toolpath_preview.png)
- **`utils/`** — shared helpers (field normalization, etc.) used by the
  notebook and the Grasshopper layer. The solvers deliberately don't depend
  on it, so they stay standalone.
- **`grasshopper_prototyping/`** *(optional)* — a
  [Hops](https://developer.rhino3d.com/guides/grasshopper/hops-component/)
  server exposing the same models directly inside Grasshopper, for
  prototyping against CAD geometry. Not the main deliverable — a sketch
  layer for working with these patterns in Rhino. Includes
  `components/sand_analysis.py`, which measures dominant ripple
  wavelength (2D FFT), orientation/anisotropy (structure-tensor
  analysis), and defect density (skeletonization) from a photo, used to
  check generated patterns against the real sandbars.

## Roadmap

- An image classifier trained on the sand-pattern photography, to sort
  real patterns into subgroups and use that to refine which models (and
  which parameters) actually match what's on the beach.
- A lightweight frontend — both a public demo of the project and an
  internal tool for exploring patterns and settings interactively.
- Eventually, growing that frontend into a tile-design tool: define a
  space and a pattern, auto-generate a tile layout, export mesh and
  G-code ready to print.

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -e ".[notebook]"
jupyter lab
```
Open `notebooks/G-Code_Generator.ipynb` — that's the main entry point.

## Grasshopper prototyping (optional)

The chain here is: a Grasshopper sketch calls a [Hops](https://developer.rhino3d.com/guides/grasshopper/hops-component/)
server, and that server exposes the `solvers/` maths as components. **The
server has to be running first** — Grasshopper talks to it over HTTP, so
nothing works until it's up.

```
pip install -e ".[grasshopper]"
python grasshopper_prototyping/app.py
```

On Windows, [`grasshopper_prototyping/run_server.ps1`](grasshopper_prototyping/run_server.ps1)
does the same thing but activates `venv/` first and restarts the server if it
crashes — convenient when iterating on a component while Grasshopper stays
open.

With the server up, add a Hops component in Grasshopper pointed at e.g.
`http://localhost:5000/gray_scott` — or open
[`grasshopper_prototyping/examples/061026_ZAN_Sketch_Models_01.gh`](grasshopper_prototyping/examples/061026_ZAN_Sketch_Models_01.gh)
for a ready-made starting point.

## License

MIT — see [LICENSE](LICENSE).
