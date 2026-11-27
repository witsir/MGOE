"""Verified dataset copies on faster storage.

A dataset whose copy carries <root>/.<dataset>.verified is read from <root> through OCCAM_<DATASET>_ROOT
when OCCAM_FAST_ROOT is set; without the marker it stays on the default data root. Variables already set
in the environment are left alone.
"""
import os
from pathlib import Path

FAST_DATASETS = ("hypersim", "blendedmvs", "kitti360", "scannetpp")


def apply_fast_data_roots(env=os.environ):
    fast_root = env.get("OCCAM_FAST_ROOT")
    root = Path(fast_root) if fast_root else None
    used = {}
    for ds in FAST_DATASETS:
        key = "OCCAM_{}_ROOT".format(ds.upper())
        if root is not None and key not in env and (root / ".{}.verified".format(ds)).is_file():
            env[key] = str(root)
        if key in env:
            used[ds] = env[key]
    return used
