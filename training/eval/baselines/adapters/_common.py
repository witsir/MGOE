"""Small, dependency-light helpers shared by the external-method adapters.

The adapters run with each method's own Python/venv.  They must not import OCCAM
training code or the OCCAM VGGT package; only the public input directory and the
prediction contract cross the process boundary.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager

import numpy as np


def read_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, sort_keys=True)
    os.replace(tmp, path)


def load_input(input_dir: str):
    doc = read_json(os.path.join(input_dir, "input.json"))
    paths = [os.path.join(input_dir, f["rgb"]) for f in doc["frames"]]
    if len(paths) != doc["n_frames"]:
        raise ValueError("input frame count mismatch")
    for i, p in enumerate(paths):
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        if os.path.basename(p) != f"{i:06d}.png":
            raise ValueError(f"input order/name mismatch: {p}")
    return doc, paths


def save_prediction(out_dir: str, ext_cw: np.ndarray, doc: dict,
                    native: dict | None = None) -> None:
    ext_cw = np.asarray(ext_cw, dtype=np.float64)
    n = len(doc["frames"])
    if ext_cw.shape != (n, 3, 4):
        raise ValueError(f"extrinsics_cw shape {ext_cw.shape} != {(n, 3, 4)}")
    if not np.isfinite(ext_cw).all():
        raise ValueError("non-finite prediction")
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, "prediction.npz"),
        extrinsics_cw=ext_cw,
        input_indices=np.arange(n, dtype=np.int64),
        frame_ids=np.asarray([f["frame_id"] for f in doc["frames"]]),
        timestamps=np.asarray([f["timestamp"] for f in doc["frames"]], dtype=np.float64),
    )
    if native is not None:
        np.savez_compressed(os.path.join(out_dir, "prediction_native.npz"), **native)


def c2w_to_cw(c2w: np.ndarray) -> np.ndarray:
    """Convert camera-to-world [N,4,4] to camera-from-world [N,3,4]."""
    c2w = np.asarray(c2w, dtype=np.float64)
    if c2w.shape[-2:] != (4, 4):
        raise ValueError(f"c2w shape {c2w.shape}")
    R = c2w[:, :3, :3]
    t = c2w[:, :3, 3]
    # R_cw = R_c2w^T, t_cw = -R_cw t_c2w
    Rcw = np.transpose(R, (0, 2, 1))
    tcw = -np.einsum("nij,nj->ni", Rcw, t)
    return np.concatenate([Rcw, tcw[..., None]], axis=2)


def sync_cuda() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def peak_mem_mb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    except Exception:
        pass
    return None


def gpu_name() -> str | None:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name()
    except Exception:
        pass
    return None


def precision_name() -> str:
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            return "bf16"
        if torch.cuda.is_available():
            return "fp16"
    except Exception:
        pass
    return "unknown"


@contextmanager
def timer():
    t0 = time.time()
    box = {}
    try:
        yield box
    finally:
        box["seconds"] = time.time() - t0


def save_timing(out_dir: str, timings: dict, extra: dict | None = None) -> None:
    doc = dict(timings)
    doc.update(dict(gpu=gpu_name(), precision=precision_name(), peak_mem_mb=peak_mem_mb()))
    if extra:
        doc.update(extra)
    write_json(os.path.join(out_dir, "timing.json"), doc)


def save_pairs(out_dir: str, doc: dict, pairs, graph: str, symmetrize: bool) -> None:
    """Persist actual edges using input indices, frame ids and timestamps."""
    rows = []
    for i, j in pairs:
        rows.append(dict(
            i=int(i), j=int(j),
            frame_id_i=int(doc["frames"][int(i)]["frame_id"]),
            frame_id_j=int(doc["frames"][int(j)]["frame_id"]),
            timestamp_i=float(doc["frames"][int(i)]["timestamp"]),
            timestamp_j=float(doc["frames"][int(j)]["timestamp"]),
        ))
    write_json(os.path.join(out_dir, "pair_graph.json"),
               dict(graph=graph, symmetrize=bool(symmetrize), n_edges=len(rows), edges=rows))
