import blenderproc as bproc
# Run with blenderproc run measure_assets.py --assets ASSETS (after fetch_assets.py).
"""Record each model's imported bounding box (metres, Blender axes) in catalog.json.

Poly Haven API dimensions do not always follow the imported axes; layouts use these
measured footprints instead.
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene import import_asset
from catalog import SUPPORTS


def top_surface(size):
    """Heights hit by downward rays over the central 60% of the footprint."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    heights = []
    for u in np.linspace(-.3, .3, 9):
        for v in np.linspace(-.3, .3, 9):
            hit, loc, *_ = bpy.context.scene.ray_cast(depsgraph, Vector((u*size[0], v*size[1], size[2]+1)), Vector((0, 0, -1)))
            heights.append(loc.z if hit else np.nan)
    return np.array(heights)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets', type=Path, required=True)
    a = p.parse_args()
    bproc.init()
    path = a.assets/'catalog.json'
    catalog = json.loads(path.read_text())
    for name, entry in catalog['assets'].items():
        if entry['kind'] != 'model':
            continue
        bproc.clean_up()
        _, _, size = import_asset(a.assets/entry['file'], name)
        entry['measured_m'] = [round(float(v), 4) for v in size]
        if name in SUPPORTS:
            heights = top_surface(size)
            entry['top_m'] = round(float(np.nanmedian(heights)), 4)
            entry['top_spread_m'] = round(float(np.nanmax(heights)-np.nanmin(heights)), 4)
            print('support', name, entry['top_m'], entry['top_spread_m'], int(np.isnan(heights).sum()), flush=True)
        print(name, entry['dimensions_m'], entry['measured_m'], flush=True)
    path.write_text(json.dumps(catalog, indent=2))


if __name__ == '__main__':
    main()
