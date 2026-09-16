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

From there the field becomes wall geometry and a printable toolpath:

![Toolpath preview, colored by layer](assets/figures/toolpath_preview.png)

## Status

Working end to end: generate a pattern, build layer geometry, export
G-code. Three solvers are implemented (`swift_hohenberg`,
`kuramoto_sivashinsky`, `gray_scott`), though only Swift-Hohenberg has
been tuned against the real sand patterns.

This is an ongoing study, not a finished tool. Still ahead: an image
classifier over the sand photography to work out which models actually
match what's on the beach; a frontend for exploring parameters
interactively; and eventually a tile-design tool that lays out a whole
surface rather than one wall.

```
src/zandvoort/           the library — config, patterns, geometry, visualize, export, pipeline, cli
  solvers/               the three pattern-formation models, standalone
presets/                 fabrication recipes (TOML)
notebooks/               workbench — calls the library rather than reimplementing it
grasshopper_prototyping/ optional Hops server for Rhino
tests/
```

## Install

Windows PowerShell, Python 3.11 or newer.

```powershell
git clone https://github.com/kotegc/Zandvoort_aan_Zee.git
cd Zandvoort_aan_Zee
python -m venv venv
venv\Scripts\activate
pip install -e ".[notebook,dev]"
```

Check it worked:

```powershell
zan presets
```

Activating the venv is what puts `zan` on your PATH — start every session with
`venv\Scripts\activate`.

## Use

```powershell
zan presets     # list available presets
zan models      # list solvers and the parameters each accepts
zan validate    # resolve a config and check it, without solving
zan generate    # pattern -> layer geometry -> G-code
zan preview     # solve and draw the toolpath
zan solve       # just the pattern field, as .npy and .png
```

```powershell
zan generate            # -> output\default.gcode, about ten seconds
zan generate --preview  # plus a toolpath figure
zan preview --html      # interactive preview in a browser
```

**Settings are not command-line flags.** Everything that describes a design
lives in [`presets/default.toml`](presets/default.toml) — change a value there
and re-run. That keeps one description of a design in one place: a G-code file
and its `.config.json` sidecar always correspond to a preset you can open and
read, not to a shell command someone has scrolled past.

Copy the file to make a variant; `zan generate myvariant` reads
`presets/myvariant.toml`.

### What's in the config

The model is one **infinite** Swift-Hohenberg pattern. Three independent things
act on it, and changing any one leaves the other two alone:

| group | sets | key values |
|---|---|---|
| `[pattern]` | the infinite field | `scale_mm` — how big one ripple is; `unique_extent_mm` — how much pattern before it repeats; `solver_n` — quality vs speed |
| `[section]` | the window cut out of it | `width_mm`, `height_mm`, `offset_x_mm`/`offset_y_mm` to slide around the pattern, `resolution` |
| `[depth]` | field value → relief | `amplitude_mm` |
| `[wall]` | the printed object | `depth_mm`, `fillet_length_mm` |
| `[printer]` | the machine | `layer_height`, speeds, temperatures |

So `scale_mm = 15` halves the ripple size without touching the wall, and
changing `width_mm` resizes the wall without touching the ripples. The offsets
let you hunt for a nicer crop without re-solving or changing the seed.

Each run writes a `.config.json` beside its output recording the resolved
settings and the parameters the solver actually used, so any file can be traced
back to what produced it.

**Notebook** — `jupyter lab`, then open
[`notebooks/G-Code_Generator.ipynb`](notebooks/G-Code_Generator.ipynb). Runs the
same pipeline a step at a time, and is the place to sketch on top of it.

**Tests** — `pytest`.

## Grasshopper (optional)

A [Hops](https://developer.rhino3d.com/guides/grasshopper/hops-component/)
server exposing the solvers as Grasshopper components, for prototyping
against CAD geometry. A separate app that imports the library. Also includes
`components/sand_analysis.py`, which measures ripple wavelength (2D FFT),
orientation (structure tensor) and defect density (skeletonization) from a
photo — used to check generated patterns against the real sandbars.

The server has to be running before Grasshopper can reach it:

```
pip install -e ".[grasshopper]"
python grasshopper_prototyping/app.py
```

[`run_server.ps1`](grasshopper_prototyping/run_server.ps1) does the same but
activates `venv/` and restarts on crash. Then point a Hops component at
`http://localhost:5000/gray_scott`, or open
[the example file](grasshopper_prototyping/examples/061026_ZAN_Sketch_Models_01.gh).

## License

MIT — see [LICENSE](LICENSE).
