# grasshopper_prototyping/components/gray_scott.py
import json

import ghhops_server as hs

from zandvoort.solvers.gray_scott.solver import solve_gray_scott


def register_gray_scott(hops: hs.Hops) -> None:
    @hops.component(
        "/gray_scott",
        name="GrayScott",
        description="Gray-Scott reaction diffusion (stable 9-point)",
        inputs=[
            hs.HopsBoolean("run",   "run",   "Run",              default=True),
            hs.HopsInteger("N",     "N",     "Grid resolution",  default=256),
            hs.HopsInteger("steps", "steps", "Iterations",       default=6000),
            hs.HopsNumber( "dt",    "dt",    "Time step",        default=0.5),
            hs.HopsNumber( "Du",    "Du",    "Diffusion U",      default=1.0),
            hs.HopsNumber( "Dv",    "Dv",    "Diffusion V",      default=0.5),
            hs.HopsNumber( "F",     "F",     "Feed",             default=0.0367),
            hs.HopsNumber( "K",     "K",     "Kill",             default=0.0649),
            hs.HopsInteger("seed",  "seed",  "Seed",             default=5),
            hs.HopsNumber( "noise", "noise", "Noise",            default=0.05),
            hs.HopsInteger("bc",    "bc",    "Boundary 0=wrap 1=reflect", default=0),
            hs.HopsBoolean("clamp", "clamp", "Clamp [0,1]",      default=False),
        ],
        outputs=[
            hs.HopsNumber("F",    "F", "Field", access=hs.HopsParamAccess.LIST),
            hs.HopsString("info", "info", "Info JSON"),
        ],
    )
    def gray_scott(run: bool, N: int, steps: int, dt: float, Du: float, Dv: float,
                   F: float, K: float, seed: int, noise: float, bc: int, clamp: bool):
        if not run:
            return [], json.dumps({"ran": False})

        field, solver_info = solve_gray_scott(
            N=int(N), steps=int(steps), dt=float(dt),
            Du=float(Du), Dv=float(Dv), F=float(F), K=float(K),
            seed=int(seed), noise=float(noise),
            # Grasshopper has no enum input type, so the component keeps an
            # integer toggle (and existing .gh files keep working); the solver's
            # own API takes the readable "wrap"/"reflect" form.
            bc_mode="wrap" if int(bc) == 0 else "reflect",
            clamp=bool(clamp)
        )

        info = json.dumps({"ran": True, **solver_info})

        return field.reshape(-1).tolist(), info
