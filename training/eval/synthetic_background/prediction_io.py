"""Safe prediction writes for reused prediction directories.

A reused prediction is a plain symlink to another run.  Opening that path with
``np.savez`` would follow the link and truncate the parent prediction.  This
helper writes to a sibling temporary file and atomically replaces the target;
it also refuses existing files/symlinks unless ``overwrite=True``.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def save_npz_atomic(path, overwrite=False, **arrays):
    path = Path(path)
    if path.is_dir():
        raise IsADirectoryError(path)
    if path.exists() or path.is_symlink():
        if not overwrite:
            raise FileExistsError(
                f"refusing to overwrite existing prediction: {path}; pass overwrite=True")
        if path.is_symlink():
            path.unlink()
    tmp = path.parent / (path.stem + ".tmp.npz")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return path
