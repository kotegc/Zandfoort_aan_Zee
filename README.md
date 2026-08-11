# Zandvoort aan Zee

A computational-design pipeline for pattern-driven digital fabrication: PDE-based pattern generators exposed to Rhino/Grasshopper as remote components, plus a custom G-code toolpath generator that turns the resulting surfaces into 3D-printable output.

**Status:** working pipeline — pattern generation through Grasshopper into a validated G-code toolpath (confirmed in PrusaSlicer).

## How it works

- **`hops_server/`** — a [Hops](https://developer.rhino3d.com/guides/grasshopper/hops-component/) server (Flask + `ghhops_server`) that exposes pattern-generation components directly inside Grasshopper: Swift-Hohenberg, Kuramoto-Sivashinsky, and Gray-Scott reaction-diffusion pattern generators, a heightfield-to-mesh converter, and a sand-texture analysis component.
- **`solvers/`** — the underlying PDE solvers (`swift_hohenberg`, `kuramoto_sivashinsky`, `gray_scott`) as standalone Python, independent of the Grasshopper wrapper.
- **`notebooks/`** — `G-Code_Generator.ipynb`, which takes a generated pattern/surface and produces a 3D-printer toolpath.
- **`utils/`** — shared helpers (field normalization, etc.) used across solvers and components.

## Running

```
pip install -r requirements.txt   # currently a placeholder — populate from your working environment
python hops_server/app.py         # starts the Hops server for Grasshopper to call into
```
`notebooks/G-Code_Generator.ipynb` runs standalone in Jupyter once you have a pattern/mesh to convert.

## License

MIT — see [LICENSE](LICENSE).
