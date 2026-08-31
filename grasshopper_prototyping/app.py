# grasshopper_prototyping/app.py
from flask import Flask
import ghhops_server as hs

# Absolute package imports (not bare `components.*`), so this works both as
# `python grasshopper_prototyping/app.py` and `python -m grasshopper_prototyping.app`.
# Requires the editable install from the README: pip install -e ".[grasshopper]"
from grasshopper_prototyping.components.swift_hohenberg       import register_swift_hohenberg
from grasshopper_prototyping.components.kuramoto_sivashinsky  import register_kuramoto
from grasshopper_prototyping.components.gray_scott            import register_gray_scott
from grasshopper_prototyping.components.normalize             import register_field_normalize
from grasshopper_prototyping.components.geom_mesh             import register_heightfield_mesh
from grasshopper_prototyping.components.sand_analysis         import register_sand_analysis


def create_app() -> Flask:
    app  = Flask(__name__)
    hops = hs.Hops(app)

    register_swift_hohenberg(hops)
    register_kuramoto(hops)
    register_gray_scott(hops)
    register_field_normalize(hops)
    register_heightfield_mesh(hops)
    register_sand_analysis(hops)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=True)