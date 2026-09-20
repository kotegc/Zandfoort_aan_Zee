# grasshopper_prototyping/components/normalize.py
import json
import numpy as np
import ghhops_server as hs
from zandvoort.utils.normalize import normalize_field


def register_field_normalize(hops: hs.Hops) -> None:
    @hops.component(
        "/field_normalize",
        name="FieldNormalize",
        description="Map a flat field's full range onto [hmin, hmax]",
        inputs=[
            hs.HopsNumber("F",    "F",    "Flattened field (row-major, length N*N)", access=hs.HopsParamAccess.LIST),
            hs.HopsNumber("hmin", "hmin", "Target min height (mm)",                  default=-1.0),
            hs.HopsNumber("hmax", "hmax", "Target max height (mm)",                  default=1.0),
        ],
        outputs=[
            hs.HopsNumber("H",     "H",     "Normalized heights", access=hs.HopsParamAccess.LIST),
            hs.HopsString("stats", "stats", "Stats JSON"),
        ],
    )
    def field_normalize(F: list, hmin: float, hmax: float):
        try:
            F_arr = np.asarray(list(F), dtype=float)
        except Exception as e:
            return [], json.dumps({"ok": False, "reason": str(e)})

        if F_arr.size < 4:
            return [], json.dumps({"ok": False, "reason": "F empty or too small", "size": F_arr.size})

        out = normalize_field(F_arr, float(hmin), float(hmax))

        stats = json.dumps({
            "ok":   True,
            "size": F_arr.size,
            "in_min":  float(F_arr.min()),
            "in_max":  float(F_arr.max()),
            "out_min": float(out.min()),
            "out_max": float(out.max()),
        })

        return out.flatten().tolist(), stats
