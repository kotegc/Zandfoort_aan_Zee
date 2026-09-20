# Code review — `src/zandvoort`

Reviewed at `aebe007` on 2026-09-20. Scope: all 20 Python files under [src/](src/), ~2,030 lines. `tests/`, `grasshopper_prototyping/` and `notebooks/` appear only as evidence about `src`.

---

## 1. Summary

This is a well-built codebase. The layering is real — `config → patterns → field → geometry → export`, with `pipeline` as the only module that knows the order — and each layer genuinely can be used on its own. The config surface is the strongest part: frozen dataclasses, a validation pass that returns findings rather than raising, TOML coercion that handles the BOM and integer-literal problems, and a `layer_count` whose float-error handling is both correct and correctly explained. Seeding is reproducible everywhere. The registry patterns in [export/\_\_init\_\_.py](src/zandvoort/export/__init__.py) and [patterns.py](src/zandvoort/patterns.py) are the right call and are implemented cleanly.

The defects below are real, but they are defects in something mostly right. Read the list as a punch-list, not a verdict.

Two themes run through them. First, **the guards are asymmetric**: the pipeline checks a `status` field that two of the three solvers never set truthfully, so a numerically diverged run has an unobstructed path to a `.gcode` file full of `nan`. Second, **several docstrings describe an intent the code only half-delivers** — [field.py](src/zandvoort/field.py)'s opening claim about isotropy holds for `swift_hohenberg` and is false for the other two models; `ripples_across` documents a caller it doesn't have. Docstrings this confident are load-bearing, and where they've drifted they now actively mislead.

### Findings

| # | Sev | Module | Finding |
|---|-----|--------|---------|
| [1](#f1) | **Blocking** | solvers, pipeline | A diverged field reaches G-code as literal `Xnan`; 2 of 3 solvers hardcode `status: "OK"` |
| [2](#f2) | **Blocking** | config | `validate` never checks temperatures or speeds — `hotend_temp = 0` passes |
| [3](#f3) | Correctness | pipeline | Non-wavelength models distort the pattern on a non-square section (1.67× at 3:1) |
| [4](#f4) | Correctness | config, pipeline | `derived.domain_L` in the sidecar is wrong for 2 of 3 models |
| [5](#f5) | Correctness | export | `extrusion_length` over-feeds ~8.8% — rectangular bead model |
| [6](#f6) | Correctness | patterns | `[pattern.params] L` is validated as legal, then silently discarded |
| [7](#f7) | Design | utils | The depth map pins 10.0% of the field dead-flat at ±1 |
| [8](#f8) | Design | export | No fan control, hardcoded model name in the header, magic park position, no embedded provenance |
| [9](#f9) | Design | field, geometry | Vertical ripple scale is 0.25% off horizontal |
| [10](#f10) | Design | pipeline | The no-scale branch silently ignores `offset_x_mm` / `offset_y_mm` |
| [11](#f11) | Design | — | Zero tests for `patterns`, `pipeline`, `visualize`, `normalize`, and all three solvers |
| [12](#f12) | Polish | geometry, export | Duplicated closing point → one zero-length `E0.00000` move per layer |
| [13](#f13) | Polish | export | The whole G-code file is built in RAM before a byte is written |
| [14](#f14) | Polish | field | `ripples_across` is dead code with a docstring naming a caller it doesn't have |
| [15](#f15) | Polish | swift_hohenberg | `gain` has exactly zero effect on printed geometry |
| [16](#f16) | Polish | config | `_coerce` silently no-ops on any `default_factory` field |
| [17](#f17) | Polish | visualize | Field PNG is vertically mirrored relative to the printed object |
| [18](#f18) | Polish | various | Assorted: figure leak, complex arithmetic on a real symbol, `normalize_field`'s range rewriting, `defaults` vs `accepted_params` asymmetry, the `config`↔`patterns` cycle |

---

## 2. Architecture

The dependency chain is clean and mostly one-directional:

```
utils/normalize  ──►  field  ──►  config  ──►  patterns  ──►  pipeline
                                    │            ▲               │
                                    └────────────┘               │
                                  (cycle, broken by              │
                                   function-local imports)       │
                        geometry ──►  export  ─────────────────►─┤
                        visualize ───────────────────────────────┤
                        cli ─────────────────────────────────────┘
```

Each layer owns one decision and owns it exclusively, which is what makes the design work:

- **`config`** owns *what to make*. Everything a user can change lives here and only here.
- **`field`** owns *scale, depth and windowing* — three concerns the module docstring correctly insists must stay independent of each other.
- **`geometry`** owns *Z*. [geometry.py:154-157](src/zandvoort/geometry.py#L154-L157) calls this out explicitly: the exporter reads `Layer.z` rather than recomputing it, so the preview and the G-code cannot disagree about where a layer sits. That's exactly the right instinct, and the gcode module honours it.
- **`export`** owns *file format*. Adding an STL writer touches one dict.
- **`pipeline`** owns *order*. Nothing else knows the sequence.

**The one structural wart** is the `config`↔`patterns` cycle. [config.py:25](src/zandvoort/config.py#L25) imports `DEFAULT_SOLVER_WAVELENGTH` from `field` at module scope; `patterns` imports `config` at module scope; and `config.supports_scale` / `config.validate` import `patterns` inside the function body with an apologetic comment. It works, but it means `config` — the module with no business knowing about solvers — needs to reach into the solver registry to answer `supports_scale`.

Worse, `DEFAULT_SOLVER_WAVELENGTH = 6.0` at [field.py:27](src/zandvoort/field.py#L27) is a hand-copy of `solve_swift_hohenberg`'s own signature default at [solver.py:10](src/zandvoort/solvers/swift_hohenberg/solver.py#L10). Nothing keeps the two in sync, and nothing tests that they agree. Change the solver's default wavelength and every `domain_L` in the codebase silently becomes wrong while every test still passes. Since `patterns.defaults("swift_hohenberg")["wavelength"]` already exists and returns exactly this number, the duplication buys nothing.

---

## 3. Module-by-module

### 3.1 `utils/normalize.py`

The only module in `src` with no module docstring, a different comment style, and a different parameter-naming convention (`F`, `hmin`, `p_lo`). It reads as imported from elsewhere — and indeed [grasshopper_prototyping/components/normalize.py](grasshopper_prototyping/components/normalize.py) is its other consumer. It has not had the attention the rest of the package has, which matters because it single-handedly determines the relief of the printed object.

#### `normalize_field(F, hmin=-3.0, hmax=3.0, p_lo=5.0, p_hi=95.0, clamp=True)`

Percentile-normalizes a field onto `[hmin, hmax]`: take the 5th and 95th percentiles as the input range, map affinely, clip. Two degenerate-input fallbacks — fall back to full min/max if the percentile window collapses, then to a constant midpoint field if that also collapses. Both are sensible and both are unreachable in normal use.

<a id="f7"></a>**Finding 7 (Design) — 10.0% of the field is flattened to the rails.** By construction: `p_lo=5`, `p_hi=95`, `clamp=True`. I measured it on a real Swift–Hohenberg field — 0.1001 of cells land exactly on ±1. Every ripple peak and trough in the printed object is a dead-flat plateau, not a curve.

This may well be what you want — flattened crests read as sand ripples and they print more reliably than knife-edges. But it is currently an accident of a utility's default arguments, not a design decision recorded anywhere. [pipeline.py:166-168](src/zandvoort/pipeline.py#L166-L168) comments on the effect for *plotting* ("the depth map is clamped at its 5th and 95th percentiles, so plotting it shows flat saturated plateaus") — so the consequence is understood — but nothing says it's intentional for the geometry, and `p_lo`/`p_hi` are not reachable from any preset. If it's deliberate, it belongs in `DepthConfig` as a knob with a comment. If it isn't, 10% of your surface is being clipped by default.

**Finding 18a (Polish) — `hmin = -abs(hmin)` silently rewrites the caller's range.** [normalize.py:23-24](src/zandvoort/utils/normalize.py#L23-L24) forces the target range to straddle zero. Ask for `[2, 5]` and you get `[-2, 5]` with no complaint. The docstring does say "(forced negative)", so it's documented — but a function that quietly returns a different range than the one requested is a trap, and the `if hmin == 0.0 and hmax == 0.0: hmin, hmax = -5.0, 5.0` magic fallback below it compounds the surprise. The only caller in `src` passes `(-1.0, 1.0)`, so nothing is currently affected.

**Finding 18b (Polish) — the defaults are misleading.** `hmin=-3.0, hmax=3.0` are never used by anything; `field.depth_map` always passes `(-1.0, 1.0)`. Defaults nobody exercises are defaults nobody has checked.

**Verdict:** functionally correct, stylistically orphaned, and more consequential than its position in `utils/` suggests. See also Finding 1 — this function is the reason NaN propagates.

---

### 3.2 `solvers/swift_hohenberg/solver.py`

The default model and the only one that supports physical scaling.

#### `_ridge_shape(phi, a2=0.22, a3=0.10)`

Maps the field through `sin(φ) + a₂·sin(2φ) + a₃·sin(3φ)`, treating the field value as a phase.

Worth noting what this actually does at the shipped parameters, because it isn't obvious from the code. With `r=0.35, gamma=1.0` the saturated field amplitude is roughly `√(4r/3) ≈ 0.68`, so `φ` stays within about ±0.7 — nowhere near a full period. Over that range the map's derivative runs from 1.74 at the origin down to 0.69 at the extremes, so it steepens the mid-slopes and flattens the peaks. That *is* a ridge-sharpening effect and it is a real one (~35% gain at the extremes), but it's a happy accident of where the field amplitude lands rather than the harmonic-shaping the formula suggests. If `r` were ever raised enough to push `|φ|` past π/2 the map would start folding back on itself and the peaks would invert. Nothing guards that.

#### `solve_swift_hohenberg(N, L, steps, dt, wavelength, r, gamma, seed, guard_clip, ridge, a2, a3, gain)`

Spectral semi-implicit Euler on `u_t = r·u − (k₀² + ∇²)²u − γu³`.

The numerics are right. `Lk = (k0**2 - K2)**2` at [line 43](src/zandvoort/solvers/swift_hohenberg/solver.py#L43) is the correct Fourier symbol for `(k₀² + ∇²)²` given `∇² → −K²`, and treating that stiff linear term implicitly while the cubic goes explicit is the standard and correct split. `np.meshgrid(kx, ky)` relies on the default `indexing="xy"`, which correctly pairs `KX` with axis 1 — the KS solver spells the same thing out explicitly at [solver.py:51](src/zandvoort/solvers/kuramoto_sivashinsky/solver.py#L51), so this is an inconsistency of style, not of behaviour.

Two observations:

<a id="f15"></a>**Finding 15 (Polish) — `gain` has exactly zero effect on the printed object.** [line 58](src/zandvoort/solvers/swift_hohenberg/solver.py#L58) multiplies the field by a scalar; [field.depth_map](src/zandvoort/field.py#L40) then percentile-normalizes it, and percentile normalization is scale-invariant by construction. I ran `gain=0.3` against `gain=7.0`: the resulting depth maps differ by 6.7e-16, i.e. float noise. The parameter only moves `info["min"]`/`info["max"]`, the raw `.npy`, and the field PNG's colorbar. It appears in `zan models` output as a tunable knob. It is not one.

**Finding 18c (Polish) — `guard_clip` is a per-step no-op.** [lines 52-53](src/zandvoort/solvers/swift_hohenberg/solver.py#L52-L53) clip to ±5 every step, but the saturated amplitude is ~0.68 — it never triggers at any sane parameter set. It costs 2,000 array allocations per solve for nothing. Harmless, but it's dead insurance, and unlike a real blowup check (see Finding 1) it doesn't *report* anything when it does fire — it just silently deforms the dynamics.

**Verdict:** the numerics are sound. Two of the thirteen parameters don't do what the interface implies.

---

### 3.3 `solvers/gray_scott/solver.py`

#### `_lap9(field, bc_mode)`

Nine-point Laplacian with 1/20 diagonal and 1/5 edge weights against a −1 centre. The weights sum to zero, as they must. The docstring's justification — that the five-point stencil's directional error shows up as grid-aligned structure in a pattern-formation model — is correct and is exactly the right reason to pay for the diagonals here.

The `"wrap"` branch uses `np.roll`, the `"reflect"` branch uses `np.pad`. Both correct.

**Finding 18d (Design) — `bc_mode="reflect"` silently breaks a downstream assumption.** [field.sample_window](src/zandvoort/field.py#L93-L98) indexes the field modularly, on the stated premise that "the solver domain is periodic". That premise is a `bc_mode` setting away from being false. Set `bc_mode = "reflect"` in a preset — which `check_params` accepts as perfectly valid, since it's in the signature — and the sampler will wrap a non-periodic field, producing a visible seam wherever the window crosses the tile boundary. Nothing warns.

#### `seed_fields(N, rng)`

U saturated, V empty, ~5% of cells flipped. The docstring correctly notes that a uniform field is a fixed point and would never pattern. Clean and well-explained.

#### `solve_gray_scott(N, steps, dt, Du, Dv, F, K, seed, noise, bc_mode, clamp)`

Explicit Euler on the standard Gray–Scott system. The equations at [lines 102-103](src/zandvoort/solvers/gray_scott/solver.py#L102-L103) match the docstring.

Note the Laplacian carries no `dx` — it's in grid units, so `Du`/`dt` are dimensionless relative to the grid. At the shipped `dt=0.5, Du=1.0` this is stable: the stencil's worst-case eigenvalue magnitude is 1.6 (checkerboard mode), giving `dt·Du·1.6 = 0.8`, comfortably inside the explicit-Euler limit of 2. But that margin is undocumented and unenforced — raise `Du` past 2.5 or `dt` past 1.25 in a preset and it diverges, which brings us to the main finding.

<a id="f1"></a>**Finding 1 (Blocking) — a diverged field reaches the G-code as `Xnan`.**

[pipeline.solve:72-77](src/zandvoort/pipeline.py#L72-L77) does the right thing:

```python
status = info.get("status", "OK")
if status != "OK":
    raise RuntimeError(f"{job.pattern.model} did not converge: {status}. ...")
```

But that guard only works if solvers set `status` honestly. Only `kuramoto_sivashinsky` does — it checks `np.isfinite` every 25 steps and again after the inverse transform, returning a `"BLOWUP: ..."` status ([solver.py:108-114](src/zandvoort/solvers/kuramoto_sivashinsky/solver.py#L108-L114)). That's the correct pattern.

`gray_scott` hardcodes `"status": "OK"` at [line 110](src/zandvoort/solvers/gray_scott/solver.py#L110) and never inspects the field. `swift_hohenberg` does the same at [line 62](src/zandvoort/solvers/swift_hohenberg/solver.py#L62). So for two of three models the pipeline's convergence check is checking a constant.

The failure path is unobstructed, and I traced it end to end:

1. Explicit Euler diverges → `V` contains `inf`, then `nan`.
2. `info["status"]` says `"OK"`. `pipeline.solve` passes it through.
3. `normalize_field` computes `np.percentile` → `nan`. The degeneracy guard is `abs(v_hi - v_lo) < 1e-12`, which is **False** for NaN — so the fallback doesn't fire. `np.clip` preserves NaN.
4. `build_layers` produces NaN coordinates. No check.
5. `generate_gcode` formats them: `f"{nan:.3f}"` → `"nan"`.

I verified step 5 directly — the emitted line is `G1 Xnan Ynan E...`. The result is a syntactically plausible file, of plausible size, that a printer will either reject mid-job or interpret unpredictably with a hot nozzle over a heated bed.

The fix is small and belongs in two places: have every solver check `np.isfinite(...).all()` and set `status` accordingly (copy the KS pattern), and add a belt-and-braces finiteness assertion in `geometry.build_layers` or `export.gcode.generate_gcode` so that no future solver can reintroduce the path. Given that the output drives hardware, the exporter is the right place for the last line of defence.

**Verdict:** correct model, correct stencil, missing the one guard that matters.

---

### 3.4 `solvers/kuramoto_sivashinsky/solver.py`

#### `_phi1(z)`, `_phi2(z)`, `_phi3(z)`

The ETDRK4 φ-functions, each with a small-`z` Taylor branch to dodge catastrophic cancellation. The escalating thresholds — 1e-8, 1e-6, 1e-4 — are correct reasoning: each higher-order φ divides by a higher power of `z`, so cancellation bites earlier. Using `np.expm1` rather than `exp(z) - 1` is likewise right. This is careful, knowledgeable numerical code.

**Finding 18e (Polish) — complex arithmetic on a purely real symbol.** `z = dt * Lk` where `Lk = K2 - K4` is real. All three functions allocate `np.empty_like(z, dtype=np.complex128)`, so every φ evaluation and every subsequent coefficient multiply carries an imaginary part that is identically zero. It works and costs roughly 2× the arithmetic and memory on the coefficient arrays. Since they're precomputed once outside the step loop it's not a hot-path concern — worth knowing, not worth rushing to fix.

#### `solve_kuramoto_sivashinsky(N, L, dt, steps, seed, init_amp, dealias)`

ETDRK4 with 2/3 dealiasing. Well implemented:

- `u_hat[0, 0] = 0.0` every step ([line 106](src/zandvoort/solvers/kuramoto_sivashinsky/solver.py#L106)) removes the mean mode, which is the standard and necessary treatment for KS.
- The dealiasing mask is built once and applied inside `Nhat`, which is the correct place — the quadratic nonlinearity is what aliases.
- `Lk = K2 - K4` gives growth at low `k` and sharp damping at high `k`, correct for KS. At the shipped `L=200, N=256, dt=0.15`, `dt·Lk` reaches about −39 at the Nyquist mode, so `E = exp(dt·Lk)` underflows to zero cleanly rather than overflowing.
- The blowup detection is the only such check in the package, and it's done properly: checked periodically rather than every step, checked again after the inverse transform, and returning a zeroed field plus a descriptive status rather than raising.

**Verdict:** the best-implemented of the three solvers, and the one whose error handling the other two should copy.

---

### 3.5 `field.py`

The module docstring is the clearest statement of intent in the repo — scale, depth and windowing are three independent concerns, and keeping them independent is the whole point. The module delivers on that. `pipeline` does not, entirely (Finding 3).

#### `depth_map(raw)`

One line, wrapping `normalize_field` to `[-1, 1]`. The docstring carries the important part: normalization is computed over the **whole** field, never a crop, because percentile-normalizing a crop would make the same ripple a different depth depending on what else was in frame — so sliding the window would silently redesign the object. That's a subtle trap correctly identified and correctly avoided, and [test_field.py](tests/test_field.py) pins it (`test_depth_map_is_computed_over_the_whole_field`, `test_a_point_keeps_its_depth_when_the_window_moves`).

#### `sample_window(depth, *, L, scale_mm, width_mm, height_mm, ncols, nrows, offset_x_mm, offset_y_mm, solver_wavelength)`

Bilinear sampling with modular indexing — the function that makes the periodic tile behave as an infinite field. Keyword-only, which is right for ten parameters. Input validation is thorough and the messages are good.

The core is correct and elegantly stated. `units_per_mm = solver_wavelength / scale_mm` is computed once and applied to **both** axes ([lines 76-82](src/zandvoort/field.py#L76-L82)), so isotropy is structural rather than incidental — exactly as the docstring claims. `X0 = (x0 % nc)` relies on Python's non-negative modulo for positive divisors, which makes negative offsets wrap correctly with no special case; the comment says so.

<a id="f9"></a>**Finding 9 (Design) — vertical ripple scale is 0.25% off horizontal.**

Rows are sampled with `np.linspace(0.0, height_mm, nrows)`, endpoint included, so with `nrows = n_layers = 666` over 200mm the row spacing is 200/665 = **0.300752mm**. But those rows are printed at `layer_height` = **0.300mm** ([geometry.py:188](src/zandvoort/geometry.py#L188)). The pattern's vertical extent is therefore compressed by a factor of 665/666: a ripple specified at 30mm comes out 29.925mm tall while its horizontal counterpart is exactly 30mm.

X is unaffected, because [geometry.py:175](src/zandvoort/geometry.py#L175) lays the toolpath on the same endpoint-inclusive `linspace(0, width_mm, ncols)` the sampler used — those two agree by construction, and the comment at [field.py:78-80](src/zandvoort/field.py#L78-L80) shows that was deliberate. The Y axis has no equivalent handshake: the sampler and the Z-stepper each pick their own spacing and nobody reconciles them.

0.25% is well below visibility and this is not urgent. It's listed because this is the one module whose stated purpose is isotropy, and because the fix is a one-character change in intent — sample rows with `endpoint=False` plus one extra row, or sample `nrows` rows over `(nrows-1) * layer_height`.

<a id="f14"></a>**Finding 14 (Polish) — `ripples_across` is dead code.** [field.py:106](src/zandvoort/field.py#L106) says "Used for validation messages". It isn't. [config.validate:302](src/zandvoort/config.py#L302) computes `min(sec.width_mm, sec.height_mm) / pat.scale_mm` inline, and [describe:449-451](src/zandvoort/config.py#L449-L451) computes both axes inline again. I grepped every caller across the repo: the only match outside the definition is a *test name* (`test_too_few_ripples_across_the_section_warns`), which exercises `validate`, not this function. Either route the two call sites through it or delete it — a docstring asserting a relationship that doesn't exist is worse than no docstring.

**Verdict:** the best module in the package. The isotropy argument is sound and the implementation honours it.

---

### 3.6 `config.py`

453 lines, the largest module and the one carrying the most design thought. Frozen dataclasses throughout, so the invariant in the module docstring holds: "a G-code file can never have been produced by a config different from the one that was passed in."

#### `layer_count(height_mm, layer_height)`

Deserves specific praise. The docstring explains that `50.4 / 0.2 = 251.99999999999997`, so naive truncation drops a layer that genuinely fits, and that sweeping exact multiples of common layer heights this hits roughly one height in six. The implementation snaps only divisions within `1e-9 * max(1.0, abs(raw))` of an integer — relative tolerance, so it scales — and lets a real remainder (`200 / 0.3 = 666.67`) truncate as intended. The rationale for truncating rather than rounding is given (the wall comes out at or under the requested height, never over), and the reason it lives at module level is given (so anything handed a height and a layer height arrives at the same number the config reports). [test_config.py](tests/test_config.py) covers all of it including the float-error cases.

This is what the rest of the numerical code should look like.

#### `PatternConfig`, `SectionConfig`, `DepthConfig`, `WallConfig`, `PrintConfig`

Five frozen dataclasses mirroring the five TOML groups. Well-commented at the field level — the comments explain *why* a default is what it is (`solver_n: 256 gives ~38 cells per ripple in about ten seconds, where 666 takes two minutes for no visible gain`), which is the useful kind.

`PatternConfig.params` being free-form, validated against the chosen solver's signature rather than against a union of every model's vocabulary, is the right architectural call — see §3.7.

`steps: int | None` and `seed: int | None` defaulting to `None` meaning "inherit the solver's own default" is also right, and the comment explains why (the three solvers genuinely disagree about what's sensible).

`WallConfig.y_back_mm` — a derived property rather than a stored field, so it can't drift. Good.

#### `Problem` / `__str__`

A two-field frozen record with a `level` of `"error"` or `"warning"`. Using a string discriminant rather than an enum is a small looseness — `p.level == "error"` is compared in three places ([cli.py:95](src/zandvoort/cli.py#L95), [cli.py:98](src/zandvoort/cli.py#L98), [pipeline.py:151](src/zandvoort/pipeline.py#L151)) and a typo in any of them fails open, silently downgrading errors to warnings. Low risk, trivially removed with an enum or two module constants.

#### `JobConfig.n_layers`, `.printed_height_mm`

Thin derivations over `layer_count`. Correct.

#### `JobConfig.solver_wavelength`

```python
return float(self.pattern.params.get("wavelength", DEFAULT_SOLVER_WAVELENGTH))
```

Returns 6.0 for **every** model, including the two that have no `wavelength` parameter at all. That's harmless where it's used for scaling (the factor cancels — see Finding 4), but it means the property's docstring, "Ripple wavelength in solver units, as the chosen solver sees it", is false for two of three models: they don't see one.

#### `JobConfig.domain_L`

`unique_extent_mm * solver_wavelength / scale_mm`. The derivation is right — it makes one solver period span exactly `unique_extent_mm` of physical pattern — and the docstring's observation that the defaults reproduce the solver's own `L=40.0` is a nice sanity check, pinned by `test_domain_L_matches_the_solver_default_at_the_shipped_settings`.

<a id="f4"></a>**Finding 4 (Correctness) — `derived.domain_L` is wrong for two of three models in every sidecar.**

`domain_L` is computed unconditionally, but it is only ever *given to the solver* when `supports_scale` is true ([pipeline.py:57-58](src/zandvoort/pipeline.py#L57-L58)). For the other two models the solver runs at its own default. I printed all three:

| model | `supports_scale` | `derived.domain_L` says | solver actually used |
|---|---|---|---|
| `swift_hohenberg` | True | 40.0 | 40.0 ✓ |
| `kuramoto_sivashinsky` | False | 40.0 | **200.0** ✗ |
| `gray_scott` | False | 40.0 | **no `L` parameter exists** ✗ |

[to_dict:415-422](src/zandvoort/config.py#L415-L422) writes this into the `derived` block of every provenance sidecar, and [describe:448](src/zandvoort/config.py#L448) prints it in every `zan validate`. The sidecar's entire purpose is to record what produced a file, and here it contradicts the solver's own `info` dict sitting a few keys away in the same JSON (`solver_info` does carry the true `L`, so the information is recoverable — but a reader has no reason to distrust the field explicitly labelled `derived`).

Make it `None` or omit it when `supports_scale` is false. Same for `solver_wavelength`.

#### `JobConfig.supports_scale`

Introspects the chosen solver's signature for both `L` and `wavelength`. A neat way to ask the question without hardcoding a model list, and correctly returns `False` for an unknown model rather than raising. The docstring explains the logic per model accurately.

#### `JobConfig.validate()`

The centrepiece — 125 lines returning a list of findings, errors first, with genuinely good messages. Several are excellent: the fillet-collision check at [lines 252-259](src/zandvoort/config.py#L252-L259) derives the bound and quotes it back (`must be under 8.50mm or the front and back fillets collide`) rather than just saying no. The geometry checks are correct — I verified the collision condition algebraically: front peak `y_c + amp`, plus fillet, must clear `y_back − fillet`, giving `2·fillet < depth − amp`, which is exactly what `gap` encodes.

Returning findings rather than raising is the right shape: it lets `zan validate` print everything at once, lets warnings be non-blocking, and lets `pipeline.run` filter to errors only.

<a id="f2"></a>**Finding 2 (Blocking) — no validation of temperatures or speeds.**

`PrintConfig` has ten fields. `validate` checks three of them (`layer_height`, `nozzle_width`, `filament_diameter`). It never looks at `hotend_temp`, `bed_temp`, `print_speed`, `first_layer_speed`, `travel_speed`, `retract_length` or `retract_speed`.

So `hotend_temp = 0` in a preset produces, without a single complaint, a file containing `M104 S0` / `M109 S0` — which instructs the machine to wait for the hotend to reach 0°C and then attempt to extrude through it. `print_speed = 0` emits `F0`. A negative `retract_length` emits `G1 E--0.80`, which is a syntax error most firmware will choke on mid-print.

This is the one finding where I'd argue the current behaviour is actively wrong rather than merely incomplete. Everywhere else the module is admirably paranoid — it checks that `solver_n >= 8` and that `resolution >= 4`. The fields it doesn't check are the ones that command hardware. A handful of range checks (temps within, say, 0 or 150–300, speeds positive, retract non-negative) would close it, and they belong next to the existing printer block at [lines 209-214](src/zandvoort/config.py#L209-L214).

**Also unchecked:** `depth.amplitude_mm` (a negative value silently inverts the pattern and passes every existing check, since `front_min = y_c − (−amp)` only gets larger) and `wall.depth_mm` (a negative value is caught, but only indirectly and with a confusing fillet message).

**Finding 18f (Polish) — warning ordering.** The `elif pat.scale_mm > 0` at [line 301](src/zandvoort/config.py#L301) means a model without wavelength support gets the "scale not honoured" warning but is then skipped for the "too few ripples" and "pattern will repeat" checks. Arguably correct — those checks are meaningless without scaling — but combined with Finding 3 it means the two non-scaling models get *fewer* warnings than the one model that actually behaves correctly.

#### `_coerce(default, value)`

Nudges TOML scalars toward the type the dataclass default implies, using the default as a type oracle rather than reading annotations. The rationale in the docstring is right — TOML writes `200` where a float is wanted, and introspecting annotations is version-dependent. The `isinstance(value, bool)` guard comes first, correctly, since `bool` is a subclass of `int`.

<a id="f16"></a>**Finding 16 (Polish) — silently no-ops on `default_factory` fields.** [line 366](src/zandvoort/config.py#L366) reads `known[name].default`, which for any field declared with `default_factory` is `dataclasses.MISSING`, not the factory's product. `_coerce(MISSING, value)` fails every `isinstance` check and returns the value untouched.

Currently harmless — the only such field is `PatternConfig.params`, a dict that needs no coercion. But it's a latent trap: add a float field with a `default_factory` and coercion silently stops applying to it, with no error and no test failure. A one-line guard reading `default_factory()` when `default is MISSING` would make it robust.

#### `_section_from_dict(cls, data, where)` / `job_from_dict(data)`

Both reject unknown keys and list the valid ones in the message. `unknown setting(s) in [printer]: nozzel_width. Valid: bed_temp, filament_diameter, ...` is the right error. Covered by tests including the nice `test_a_field_in_the_wrong_section_is_rejected`.

#### `load_job(path)`

The `utf-8-sig` decode at [line 397](src/zandvoort/config.py#L397) with its comment about Windows editors and tomllib's baffling "Invalid statement at line 1, column 1" is exactly the kind of hard-won detail worth writing down. `from None` on all three re-raises suppresses noise appropriately.

#### `to_dict(job, extra)` / `write_sidecar(job, path, extra)` / `describe(job)`

`to_dict` explicitly re-adds derived values because `asdict` drops properties — correct reasoning, correctly commented. `describe` produces the aligned dump for `zan validate`. Both are undermined by Finding 4 for two of three models.

`write_sidecar` uses `default=str` in `json.dumps`, which will silently stringify anything unexpected in the solver's `info` dict rather than failing. Defensible for a provenance file, but it means a NumPy scalar sneaking into `info` becomes `"np.float64(0.3)"` in the JSON rather than a number.

**Verdict:** the strongest module, with one blocking gap in what it validates.

---

### 3.7 `patterns.py`

The adapter between one `model` name and three incompatible solver signatures. The design — free-form `params` checked against `inspect.signature` rather than a maintained union of every model's vocabulary — is the right call, and the payoff is concrete: a wrong key becomes `gray_scott has no parameter 'wavelength' — it accepts N, steps, dt, Du, Dv, ...` instead of a `TypeError` three frames down.

#### `accepted_params(model)`

Signature parameters minus `RESERVED`. Three lines.

#### `defaults(model)`

Every parameter's default. **Does not filter `RESERVED`**, unlike `accepted_params`. [cmd_models:200-201](src/zandvoort/cli.py#L200-L201) compensates by filtering at the call site. Two sibling functions with different filtering contracts is a small inconsistency that the next caller will get wrong — either filter in both or neither.

#### `check_params(pattern)`

Returns a list of problem strings. Distinguishes the two failure modes properly: a `RESERVED` key gets "set `steps` directly rather than under `[pattern.params]`", an unknown key gets the accepted list. Both messages tell you what to do instead of what you did wrong.

#### `solve(pattern, n, overrides)`

<a id="f6"></a>**Finding 6 (Correctness) — `L` under `[pattern.params]` is validated as legal, then silently discarded.**

`L` is not in `RESERVED = ("N", "steps", "seed")`. So for `swift_hohenberg`, `check_params` sees `L` in the signature, pronounces it valid, and `validate` reports no problem. Then [line 99-100](src/zandvoort/patterns.py#L99-L100) applies `overrides` — which `pipeline.solve` has populated with the derived `domain_L` — on top of it.

The comment acknowledges the precedence deliberately ("These win over params: a derived physical quantity should not be silently contradicted by a leftover solver-unit value"), and that precedence is the right choice. The problem is the *silence*. A user who sets `L = 80.0` in a preset gets no error, no warning, a successful run, and a pattern at the wrong scale — with a sidecar that reports `derived.domain_L = 40.0` while `[pattern.params]` in the same file says 80. That's the worst combination: accepted, validated, and ignored.

Add `L` to `RESERVED` (the message "set `L` directly rather than under `[pattern.params]`" is nearly right already — it would want rewording toward `unique_extent_mm`/`scale_mm`), or have `check_params` emit a warning for any key that `overrides` will clobber. The latter generalises as more derived quantities appear.

**Also:** `kwargs["N"] = int(n)` is applied after `overrides`, so `N` genuinely can't be overridden from either path. Correct and consistent with `RESERVED`.

**Verdict:** the right abstraction, with one hole where the override precedence isn't surfaced to the user.

**Coverage note:** this module has no test file. Signature introspection is precisely the kind of code that breaks silently under a refactor — rename a solver parameter and every preset using it starts failing with a confusing message, while nothing in the suite notices.

---

### 3.8 `geometry.py`

#### `Layer` / `__len__`

Frozen dataclass: `index`, `z`, `x`, `y`. `__len__` returns the point count. Minimal and right.

#### `hermite_fillet(p0, t0, p1, t1, n=20)`

Standard cubic Hermite basis, correctly written (`h00 = 2s³ − 3s² + 1` etc.).

The design decision worth noting: tangents are normalized and *then* scaled by the chord length `d`. That makes the curve's fullness proportional to the corner it's rounding rather than dependent on how the caller happened to scale its direction vectors — so callers can pass `(0, 1)` or `(0, 47)` and get the same curve. The docstring says this and `test_fillet_ignores_tangent_magnitude` pins it.

**Edge case:** if `p0 == p1` then `d = 0`, both scaled tangents vanish, and the function returns `n+1` copies of the same point. Not currently reachable — the closest approach is `fillet_length = 0`, where the clamping below puts `idx_c1` at 1, leaving a chord of one grid column (~0.3mm). Worth a guard if `fillet_length` ever becomes more freely configurable.

The implementation is a Python loop over `n+1` points. At 4 fillets × 666 layers × 21 points that's ~56k iterations — irrelevant, and vectorizing would cost readability for nothing.

#### `build_layer_loop(x_mm, y_front, y_back, fillet_length, fillet_pts)`

The most intricate function in the package, and it's correct. The loop is walked front-left → front-right → up the right side → back right-to-left → down the left side → closed, with four Hermite fillets at the corners. Tangent continuity holds at every junction: the front fillet ends at `(x_right, y_front[-1] + fillet)` with tangent `(0, 1)`, which is exactly the direction of the straight right-side segment that follows.

The index clamping at [lines 85-86](src/zandvoort/geometry.py#L85-L86) is the subtle part and the comment earns its length:

```python
idx_c1 = int(np.clip(np.searchsorted(x_mm, x_left + fillet_length), 1, n - 3))
idx_c2 = int(np.clip(np.searchsorted(x_mm, x_right - fillet_length), idx_c1 + 1, n - 2))
```

Both indices are clamped away from the ends because the tangents are one-sided differences — `idx_c1` looks back one, `idx_c2` looks forward one. Without the clamp, a fillet shorter than one grid column puts `idx_c2` at the last element and the forward difference runs off the array. The comment correctly identifies when that happens in practice (a coarse grid where `width/(n-1)` exceeds `fillet_length`), and `test_a_fillet_finer_than_the_grid_does_not_overrun` pins it. This reads like a bug that was found and fixed properly.

One consequence worth stating explicitly, since nothing does: **the pattern is discarded over the first and last `fillet_length` of each layer.** At the defaults that's 3mm of each 200mm edge — about 3% of the surface — replaced by fillet curves. Intentional, but a reader has to derive it.

<a id="f12"></a>**Finding 12 (Polish) — the loop closes twice.** [lines 136-137](src/zandvoort/geometry.py#L136-L137) append `x_mm[idx_c1], y_front[idx_c1]`, which is the same point the loop started on. Then [gcode.py:89-94](src/zandvoort/export/gcode.py#L89-L94) computes a *further* closing move from the last point back to the first — which, because they're already identical, has `dist = 0` and emits `G1 X... Y... E0.00000`. One redundant zero-length move per layer, 666 wasted lines in the default job. Harmless to the print; the firmware will drop it. But the two modules each believe they're responsible for closing the loop, and that ambiguity is worth resolving in one direction or the other.

#### `build_layers(window, section, wall, printer, depth, fillet_pts=20)`

Validates the window is 2D and that its row count matches `n_layers` — a genuinely valuable check, since a mismatch would otherwise produce a silently wrong-height object. The error message tells you the fix (`sample it with nrows=n_layers`).

`z = (i + 1) * printer.layer_height` at [line 189](src/zandvoort/geometry.py#L188) is the single place Z is decided, and the docstring at [lines 152-157](src/zandvoort/geometry.py#L152-L157) explains both the choice (first pass is laid one layer above the bed) and why it's centralised (so the preview and the G-code can't disagree). The exporter honours it. This is the cleanest piece of ownership in the package, and [test_gcode.py](tests/test_gcode.py) pins it from the other side (`test_declared_z_matches_the_z_actually_moved_to`, `test_no_layer_is_printed_at_z_zero`).

**Verdict:** correct, well-tested (25 tests), and the tricky part is both right and explained.

---

### 3.9 `export/__init__.py`

#### `get(name)` / `write(name, layers, printer, path)` / `extension(name)`

A three-function registry over a `dict[str, ModuleType]`. The contract is documented precisely — a new exporter exposes exactly `EXTENSION` and `write(layers, printer, path)`, and gets listed in `EXPORTERS`. [cli.py:220](src/zandvoort/cli.py#L220) reads `sorted(export.EXPORTERS)` straight into `choices`, so `--format` grows automatically. `get` converts the `KeyError` into a `ValueError` naming the real options, with `from None`.

Nothing to fix. This is 50 lines doing exactly what it should.

---

### 3.10 `export/gcode.py`

#### `extrusion_length(dist, nozzle_width, layer_height, filament_diameter)`

<a id="f5"></a>**Finding 5 (Correctness) — systematic ~8.8% over-extrusion.**

The bead is modelled as a rectangular prism: `volume = dist × nozzle_width × layer_height`. A real extruded bead is a rectangle with semicircular ends — the standard slicer model is `w·h − h²(1 − π/4)`. At the shipped 0.8mm × 0.3mm:

| model | cross-section |
|---|---|
| rectangular (current) | 0.2400 mm² |
| rounded-rectangle | 0.2207 mm² |
| **over-feed** | **+8.8%** |

In a normal print, modest over-extrusion is partly absorbed by perimeters and infill. In vase mode there is nothing to absorb it — every gram goes into a single wall, so the error accumulates as bulging, elephant-footing at the base, and a surface finish that progressively degrades up the part. On a 666-layer part that matters.

Whether to fix depends on whether the current output has been tuned around it. If you've been compensating with a flow multiplier on the printer, changing this will silently double-correct. If not, switching to the rounded model (one extra term) or exposing an `extrusion_multiplier` in `PrintConfig` would both work — I'd lean toward the latter since it's honest about being a calibration knob.

The function is otherwise clean and well-tested (`test_extrusion_length_matches_volume_over_cross_section`, `test_extrusion_is_linear_in_distance`, `test_thicker_filament_needs_less_length_for_the_same_bead`).

#### `generate_gcode(layers, printer)`

Correct vase-mode structure: header, then per layer — retract, Z step, travel to loop start, deretract, extrude around, repeat. Relative extrusion via `M83` with per-move `E` values is the right choice and is consistently applied. Speeds are handled correctly (`first_layer_speed` for layer 0, `print_speed` after). Z is read from `layer.z`, never recomputed — honouring geometry's ownership.

The travel between layers is benign, incidentally: because each loop is closed, the end of layer *n* and the start of layer *n+1* are at nearly the same XY, so the "travel" is a few hundredths of a millimetre. No Z-hop is needed and none is missing.

<a id="f8"></a>**Finding 8 (Design) — four gaps in the emitted file.**

1. **No fan control anywhere.** Not a single `M106`/`M107`. At 245°C hotend / 85°C bed this is PETG or ASA, where cooling is a deliberate choice — but *no* fan command at all means the part inherits whatever the previous job left running. For single-wall vase mode, where each layer has nothing to bond to but the one below, that's the difference between a clean part and a sagging one. Even `M106 S0` stated explicitly would be better than silence.
2. **Header hardcodes the model.** [line 41](src/zandvoort/export/gcode.py#L41) emits `; Swift-Hohenberg vase mode` regardless of which model produced the field. A `gray_scott` job claims to be Swift–Hohenberg in its own first line.
3. **Magic park position.** [line 102](src/zandvoort/export/gcode.py#L102): `G1 X125 Y200 F18000`. Both coordinates and the feedrate are literals, not `PrintConfig` values — and `F18000` duplicates `travel_speed`'s default rather than reading it. On a machine with a different bed this parks into a wall.
4. **No embedded provenance.** The config lives entirely in the sidecar JSON. Separate the `.gcode` from its `.config.json` — which happens the moment you copy one file to an SD card — and there is nothing in it identifying the preset, the model, the seed, or the version that made it. Slicers all embed this as trailing comments for exactly this reason, and you already have `config.to_dict()` producing the data.

Also minor: `G92 E0` at [line 53](src/zandvoort/export/gcode.py#L53) is harmless under `M83` but suggests absolute-extrusion thinking; and there is no prime/purge line, so the first layer starts with an unprimed nozzle after `G28`.

<a id="f13"></a>**Finding 13 (Polish) — the whole file is built in RAM.** `lines` accumulates roughly 930,000 strings for the default job before `"\n".join()` produces a single ~60MB string, which is then handed to `write_text`. It works at 666 layers. Raise `resolution` or `height_mm` and it becomes a memory cliff with no warning. Streaming to an open handle would be a smaller function, not a larger one.

#### `write(layers, printer, path)`

Creates parents, writes UTF-8, returns the path. Matches the exporter contract exactly.

**Verdict:** structurally correct G-code with a calibration bias and four omissions, two of which (fan, park position) are machine-safety-adjacent.

---

### 3.11 `pipeline.py`

#### `_silent(message)` / `Artifacts` / `Artifacts.files`

A no-op default progress callback — better than `if on_progress:` scattered through four functions. `Artifacts` is a frozen record of everything a run produced, in memory and on disk; `files` filters the four optional paths to those that exist. Clean.

#### `solve(job, on_progress)`

Sets up the `L` override when the model supports it, calls `patterns.solve`, then checks `info["status"]`. The progress messages are genuinely informative — `solving swift_hohenberg at 256x256, L=40.000 (200mm of unique pattern at 30mm ripples)` tells you what you asked for in both unit systems.

The status check is correct code undermined by Finding 1 — it's checking a constant for two of three models.

#### `cut(job, raw, on_progress)`

Depth-maps the whole field once, then samples the window. Returns both so callers can inspect the source pattern.

<a id="f3"></a>**Finding 3 (Correctness) — the no-scale branch reintroduces the exact distortion `field.py` claims to have eliminated.**

[field.py:15-19](src/zandvoort/field.py#L15-L19) states the fix plainly:

> Previously the field was stretched to fit the wall, so ripple size depended on wall width and a non-square wall squashed the pattern. Here the millimetre-to-solver-unit factor comes only from `scale_mm`, identically on both axes, so ripples are the size you asked for and round whatever shape the section is.

True for `swift_hohenberg`. False for the other two, because of the `else` branch at [pipeline.py:106-120](src/zandvoort/pipeline.py#L106-L120):

```python
window = field.sample_window(
    depth, L=job.domain_L, scale_mm=job.pattern.scale_mm,
    width_mm=job.pattern.unique_extent_mm,     # square
    height_mm=job.pattern.unique_extent_mm,    # square
    ncols=sec.resolution, nrows=job.n_layers,
)
```

A **square** patch of pattern is sampled into an `ncols × nrows` grid that is then printed across a **non-square** section. On a 300×100mm wall I measured the distortion at **1.67×** — ripples stretched two-thirds wider than tall. That is the old bug, unchanged, for two of three models.

The comment is honest about the mechanism ("stretch the one period across the section — the old behaviour, kept for models without a wavelength") and keeping the behaviour is defensible: without a wavelength parameter there's no physical scale to honour, so *something* arbitrary has to happen. What's missing is that `validate`'s warning says only that `scale_mm` isn't honoured ([config.py:294-300](src/zandvoort/config.py#L294-L300)). It says nothing about distortion. A user picks `gray_scott`, reads "the field will be sampled across the section instead", designs a 3:1 wall, and gets squashed ripples with no indication that was coming.

Either extend the warning to name the aspect-ratio consequence when the section isn't square, or sample a section-shaped region of the tile instead of a square one — the latter would remove the distortion entirely at the cost of showing less unique pattern.

Note also that `L=job.domain_L` in this branch is *meaningless but self-cancelling*: `xs` spans `unique_extent_mm × (wavelength/scale_mm)`, which is exactly `domain_L`, so `fx = xs · nc / L` spans 0 to `nc` regardless of what the numbers are. The branch works by cancellation rather than by correctness, which is why Finding 4's wrong `domain_L` never shows up as a visible bug — only as a wrong sidecar.

<a id="f10"></a>**Finding 10 (Design) — the no-scale branch silently drops the offsets.** The same block hardcodes `offset_x_mm=0.0, offset_y_mm=0.0`. A user on `gray_scott` who sets `offset_x_mm = 50` to find a nicer crop — which is precisely what [config.py:91-92](src/zandvoort/config.py#L91-L92) advertises the knob for ("Slide the window around the pattern to find a nicer crop, without re-solving or changing the seed") — sees no change and gets no warning. Two settings that work for one model and are silently inert for the others.

#### `build(job, window, on_progress)`

A three-line delegation to `geometry.build_layers` plus a progress line. Fine.

#### `run(job, out_dir, name, fmt, preview, field_image, every, on_progress)`

Validates errors up front and raises before doing any solver work — the docstring's justification ("finding out that `fillet_length_mm` was impossible should not cost ten seconds") is exactly right. Then solve → cut → build → optional figures → export → sidecar, with the images written before the G-code so a failed export still leaves you something to look at.

The `visualize` imports are function-local ([lines 164](src/zandvoort/pipeline.py#L164), [174](src/zandvoort/pipeline.py#L174)), keeping the plotting stack optional. Consistent with `visualize`'s own lazy imports and with the `[viz]` extra in [pyproject.toml](pyproject.toml).

The comment at [lines 166-168](src/zandvoort/pipeline.py#L166-L168) explaining why the field image plots `raw` rather than `depth` — the depth map's percentile clamp would show flat saturated plateaus — is good, and is the same observation as Finding 7 applied to a different output.

**One gap:** `run` filters to errors and discards warnings entirely. The CLI reports them separately via `_report_problems` before calling `run`, so interactive users see them — but a library caller (the notebook, a script) never does. Returning them on `Artifacts`, or passing them to `on_progress`, would cost nothing.

**Verdict:** the composition is right; the `cut` branch is where two real findings live.

**Coverage note:** no test file, though [test_cli.py](tests/test_cli.py) exercises `run` indirectly through `cmd_generate`.

---

### 3.12 `visualize.py`

#### `_require(module, package)`

Wraps `__import__` to convert `ImportError` into a message naming the missing package and the install command. The right pattern for optional dependencies. Minor: `importlib.import_module` is the modern spelling and avoids the `fromlist=["__name__"]` incantation.

#### `plot_field(field, out_path, cmap, dpi, show)`

Heatmap plus colorbar. The docstring notes that `out_path` is explicit rather than inferred because the notebook "used to guess at `Path.cwd().parent`, which only worked when it happened to be run from `notebooks/`" — a good fix, well recorded.

<a id="f17"></a>**Finding 17 (Polish) — the figure is vertically mirrored relative to the print.** `ax.imshow(field, cmap=cmap)` uses matplotlib's default `origin="upper"`, putting row 0 at the **top** of the image. But row 0 of the sampled window is layer 0, which is the **bottom** of the printed wall ([geometry.py:188](src/zandvoort/geometry.py#L188) — `z = (i+1) * layer_height`). So the reference image is upside-down relative to the object. Passing `origin="lower"` fixes it. (The field PNG shows the raw solver tile rather than the cut window, so it isn't a like-for-like comparison anyway — but the orientation convention should still match.)

**Finding 18g (Polish) — the figure is never closed.** `plt.subplots()` registers a figure in matplotlib's global state and nothing releases it. `cmd_solve` and `pipeline.run` each call this once per invocation, so it doesn't matter today; call it in a loop from the notebook and you'll accumulate figures until matplotlib starts warning. Returning the figure means the caller *could* close it, but nothing documents that obligation.

#### `_padded_range(values, frac=0.25)`

Pads an axis by a fraction of its own span. The docstring's reasoning is correct and worth keeping: proportional padding preserves the wall's real 200×200×20mm proportions, where padding by a fixed number of millimetres would visibly squash the 20mm depth axis against the 200mm ones. Combined with `aspectmode="data"` and an orthographic camera, the preview is geometrically honest. This looks like the resolution of the "distorted proportions in toolpath figure" commit and it's the right one.

#### `plot_toolpath(layers, out_path, every, width, height, scale, show, title)`

Builds one `Scatter3d` trace per drawn layer, coloured bottom-to-top by `sample_colorscale("magma", i / span)`. `every` thins the stack, with the docstring explaining why (666 loops is unreadable and slow).

The `.html` fallback is a thoughtful touch: raster export needs `kaleido`, an `.html` suffix needs nothing, and the error handler at [lines 136-141](src/zandvoort/visualize.py#L136-L141) catches the failure and says so explicitly, including the original exception. Surfaced in the CLI as `--html`.

Two small things: `from plotly.colors import sample_colorscale` at [line 83](src/zandvoort/visualize.py#L83) is a direct import that bypasses `_require`'s friendly error — harmless, since plotly is known present by then. And `plotted_z.append(layer.z)` alongside `plotted_x.extend(...)` at [lines 107-109](src/zandvoort/visualize.py#L107-L109) looks like an inconsistency but is correct: Z is constant per layer, so one value per layer is all `_padded_range` needs.

**Verdict:** the camera/padding work is done properly. Only the `origin` convention is wrong.

---

### 3.13 `cli.py`

The module docstring states the governing principle: **the CLI runs verbs, it does not take parameters.** Every value describing a job lives in a preset; the only flags are about *this invocation* — which preset, where to write, how much to print, whether to draw. The payoff is that a `.gcode` file and its sidecar always correspond to a file you can open, rather than to a shell command someone has scrolled past.

This is a strong, opinionated choice and the module keeps to it — `test_there_are_no_parameter_flags` pins it against regression, which is a nice touch.

#### `_add_preset_args` / `_add_output_args`

Shared argument blocks. `preset` is positional with `nargs="?"`, so `zan generate` works bare. Help strings interpolate the actual defaults.

#### `_resolve_preset(value, presets_dir)`

`if candidate.suffix or candidate.exists(): return candidate` — accepts a path or a bare name, disambiguating on the suffix. Simple and right.

#### `_job_from_args(args)` / `_missing_preset_message(path, presets_dir)`

`_missing_preset_message` is the best small function in the CLI. It distinguishes three cases and gives each the advice it needs: directory exists with presets → list them; directory exists but empty → say so; directory missing → suggest running from the repo root. The docstring nails why: *"telling someone to 'run from the repo root' while they are standing in it is worse than saying nothing."* All three branches are tested.

#### `_progress(args)` / `_report_problems(job)`

`_progress` returns `pipeline._silent` or a printing lambda. It reaches into another module's underscore-private name — trivial, but `pipeline` could export it.

`_report_problems` routes errors to stderr and warnings to stdout and returns the error count. Correct stream discipline; means `zan generate ... 2>/dev/null` still shows warnings.

#### `cmd_generate` / `cmd_solve` / `cmd_preview` / `cmd_validate` / `cmd_presets` / `cmd_models`

All six follow the same shape: load, report problems, bail on errors, do the work, return a code. Consistent and easy to extend.

- `cmd_solve` saves the `.npy` and optionally the field PNG. Sensible split.
- `cmd_preview` re-runs solve → cut → build to draw the figure, which means previewing costs a full solve. Acceptable for a preview command, and there's no cache to consult.
- `cmd_validate` prints `describe(job)` then the findings — affected by Finding 4, since `describe` prints the wrong `domain_L` for two models.
- `cmd_presets` catches `ValueError` per preset and prints `INVALID: ...` rather than aborting the listing. Right call. It doesn't catch `FileNotFoundError`, but since the paths come from `glob` that can't fire.
- `cmd_models` filters `RESERVED` at the call site, compensating for `patterns.defaults` not doing it (§3.7). It also flags which solvers ignore `scale_mm`, which is genuinely useful given Finding 3.

#### `build_parser()`

Six subcommands, `required=True` on the subparser so a bare `zan` errors usefully. `--format` choices read from `export.EXPORTERS`, so the registry stays authoritative.

#### `main(argv=None)`

Catches `ValueError`, `FileNotFoundError`, `RuntimeError`, `ImportError` → `error: {exc}`, exit 1. Catches `KeyboardInterrupt` → exit 130, which is the correct POSIX convention and a detail most CLIs get wrong.

**One note:** there is no `--debug`/`--traceback` escape hatch. A `RuntimeError` from a solver blowup prints one line with no stack, which is right for users and frustrating for you. `if os.environ.get("ZAN_DEBUG"): raise` would cost two lines.

**Verdict:** the best-designed CLI surface I'd expect at this size. 21 tests, covering the interesting paths.

---

### 3.14 `__init__.py` and `__main__.py`

`__init__.py` carries a good orientation docstring — the pipeline in order, with the note that each module is usable alone because the notebook calls them one at a time. `__version__ = "0.2.0"` matches [pyproject.toml](pyproject.toml).

**Small note:** `__all__` lists eight submodule names but the module imports none of them. `from zandvoort import *` works (Python imports submodules named in `__all__`), but the more natural `import zandvoort; zandvoort.config` raises `AttributeError`. Either import them at the top or the list is documentation rather than API.

`__main__.py` is eight lines and correct — `python -m zandvoort` sets `__name__` to `"__main__"`, so the guard fires.

The five empty `__init__.py` files under `solvers/`, `solvers/*/` and `utils/` are plain package markers. Nothing to review.

---

## 4. Cross-cutting

### 4.1 Docstring drift

The docstrings in this package are unusually good — they explain *why*, they name the bug that motivated a fix, and several (`layer_count`, `_missing_preset_message`, `build_layer_loop`'s clamping, `_padded_range`) are the clearest available account of their own code.

That quality is what makes the drift dangerous. Three docstrings currently assert something the code doesn't deliver:

- [field.py:15-19](src/zandvoort/field.py#L15-L19) — isotropy "whatever shape the section is". Holds for one model of three (Finding 3).
- [field.py:107](src/zandvoort/field.py#L107) — "Used for validation messages". It has no callers (Finding 14).
- [config.py:170](src/zandvoort/config.py#L170) — "as the chosen solver sees it". Two solvers don't see a wavelength at all (Finding 4).

A reader who has learned to trust these docstrings — which the rest of them earn — will believe all three. Worth a pass specifically for claims that were true when written and have since been outgrown.

### 4.2 Validation coverage

`validate` is thorough about geometry and pattern scale and silent about the machine. It checks `solver_n >= 8`; it does not check that the hotend temperature is above room temperature. Findings 2 and 11 are the same gap seen from the config side and the test side.

The related asymmetry: `validate` catches configuration that is wrong *before* the solve, but nothing at all checks the *result* of the solve for two of three models (Finding 1). The package is front-loaded on validation and has essentially none at the back.

### 4.3 Error handling

Consistently good where it exists. `from None` is used correctly throughout to suppress chained noise. Error messages name the valid alternatives (`unknown model 'swift_hohenburg' — choose one of gray_scott, kuramoto_sivashinsky, swift_hohenberg`). `main`'s exception tuple is deliberate rather than a bare `except`.

The one structural gap is the `status` contract (Finding 1): a convention that two of three implementations don't honour, with nothing enforcing it. If `solve_*` functions returned a documented protocol — or if `pipeline` verified finiteness itself rather than trusting a self-report — the whole class of failure would close.

### 4.4 The untested surface

<a id="f11"></a>**Finding 11.** 113 tests across five files, and they're good tests — behavioural names, parametrised edge cases, real assertions about physical properties (`test_ripple_size_does_not_depend_on_the_section`, `test_a_non_square_section_does_not_distort_the_pattern`, `test_z_in_the_gcode_matches_the_layer_it_came_from`). Several pin exactly the bugs the recent commits fixed.

But the coverage is unevenly distributed:

| module | tests |
|---|---|
| `config.py` | 32 |
| `geometry.py` | 25 |
| `cli.py` | 21 |
| `export/gcode.py` | 20 |
| `field.py` | 15 |
| `patterns.py` | **0** |
| `pipeline.py` | **0** |
| `visualize.py` | **0** |
| `utils/normalize.py` | **0** |
| all three solvers | **0** |

The untested half is the numerical core plus the function that decides the actual relief of the object. Four tests would cover most of the exposure: that each solver returns a finite field and sets `status` correctly at its shipped defaults; that `normalize_field` maps a known input to a known output; that `patterns.accepted_params` matches each solver's real signature; and that `pipeline.cut` produces the sampling the docstring promises for each model.

Note that `test_a_non_square_section_does_not_distort_the_pattern` exists and passes — it tests `field.sample_window` directly, which is correct. Finding 3 lives in `pipeline.cut`, which chooses *what to pass* to that function, and is untested.

---

## 5. Recommendations

In order of payoff.

**1. Close the NaN path (Finding 1).** Add `np.isfinite(...).all()` checks to `solve_gray_scott` and `solve_swift_hohenberg`, setting `status` the way `solve_kuramoto_sivashinsky` already does. Then add one assertion in `generate_gcode` so no future solver can reopen the path. This is the only finding where the current behaviour can send garbage to hardware.

**2. Validate the printer block (Finding 2).** Temperatures in a plausible range, speeds positive, `retract_length` non-negative. Five lines next to the existing printer checks. Same reasoning as above: this is the output that commands a machine.

**3. Fix or flag the non-square distortion (Finding 3).** Cheapest version: extend the existing `scale_mm is not honoured` warning to name the aspect-ratio consequence when `width_mm != height_mm`. Better version: sample a section-shaped region rather than a square one, which removes the distortion at the cost of less unique pattern. Either way, correct the `field.py` docstring so it stops claiming a property the package only partly has.

**4. Make the sidecar honest (Finding 4).** Omit or null `derived.domain_L` and `derived.solver_wavelength` when `supports_scale` is false. A provenance record that contradicts itself is worse than one with fewer fields.

**5. Decide about extrusion (Finding 5).** Check whether the current output has been calibrated around the 8.8% over-feed. If not, either switch to the rounded-rectangle model or add an explicit `extrusion_multiplier` to `PrintConfig` — I'd prefer the latter, since it names the thing as a calibration knob rather than hiding a correction inside a geometry formula.

**6. Surface the silently-ignored settings (Findings 6, 10).** `L` under `[pattern.params]`, and `offset_x_mm`/`offset_y_mm` on non-scaling models. All three are currently accepted, validated, and discarded without a word. A warning from `check_params` for any key that `overrides` will clobber generalises to whatever derived quantity comes next.

**7. Fill the test gaps (Finding 11).** The four tests named in §4.4. The solver tests in particular would have caught Finding 1 at the time it was introduced.

**8. Add the missing G-code (Finding 8).** Explicit fan control, the real model name in the header, park position from `PrintConfig`, and the config dumped as trailing comments so a `.gcode` carries its own provenance.

**9. Housekeeping.** Delete or wire up `ripples_across` (14); pick one place to close the loop (12); pass `origin="lower"` to `imshow` (17); drop `gain`, or move the scaling somewhere it survives normalization (15); harden `_coerce` against `default_factory` (16); derive `DEFAULT_SOLVER_WAVELENGTH` from the solver signature rather than copying it (§2). None of these are urgent; all are small.

**One thing to decide rather than fix (Finding 7).** The 10% percentile clamp is currently an inherited default in a utility module, and it flattens every peak and trough in the printed object. If that's the look you want, promote it to a named, commented setting in `DepthConfig`. If it isn't, it's the single largest unintended influence on the finished surface.
