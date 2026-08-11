# Zandvoort aan Zee

A computational-design project that started from a walk on the beach at
Zandvoort aan Zee, where the patterns cut into the shallow sandbars by
the tide were striking enough to want to model — not to simulate them
physically, but to understand and riff on them aesthetically.

The approach: explore reaction-diffusion and pattern-formation models
that produce similar structure — Swift-Hohenberg, Gray-Scott,
Kuramoto-Sivashinsky, with more to come — and keep them grounded
against reference photography of the real sand patterns rather than
let them drift into pure abstraction. The end goal is a physical
artifact: architectural tiles, generated from these patterns and
printed on a large-format ceramic FDM printer.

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
- **`utils/`** — shared helpers (field normalization, etc.) used across
  solvers and the notebook.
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

```
pip install -e ".[grasshopper]"
python grasshopper_prototyping/app.py
```
Then in Grasshopper, add a Hops component pointed at e.g.
`http://localhost:5000/gray_scott` — or open
[`grasshopper_prototyping/examples/061026_ZAN_Sketch_Models_01.gh`](grasshopper_prototyping/examples/061026_ZAN_Sketch_Models_01.gh)
once the server is running for a ready-made starting point.

## License

MIT — see [LICENSE](LICENSE).
