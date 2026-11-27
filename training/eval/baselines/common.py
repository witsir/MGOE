"""Shared contracts for external pose baselines.

This package is deliberately separate from the OCCAM checkpoint evaluators: external
methods run in their own repositories/venvs and exchange only an ordered image list
plus a prediction contract.  No ground-truth pose is passed to a method process.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from typing import Any, Iterable

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BASELINES_ROOT = os.path.abspath(os.environ.get(
    "OCCAM_BASELINES_ROOT",
    os.path.join(os.path.dirname(REPO), "OCCAM-baselines")))
SHARED_ROOT = os.path.join(BASELINES_ROOT, "OCCAM_shared_data", "pose_baselines")
OUTPUT_ROOT = os.path.join(REPO, "output", "baselines", "pose")
PROTOCOL_VERSION = "pose_baselines_v1"

METHODS = ("more_fa", "easi3r_dust3r", "monst3r_go")
METHOD_LABELS = {
    "more_fa": "MoRe-FA",
    "easi3r_dust3r": "Easi3R-DUSt3R",
    "monst3r_go": "MonST3R-GO",
}
METHOD_REPOS = {
    "more_fa": os.path.join(BASELINES_ROOT, "baseline_git_repos", "MoRe"),
    "easi3r_dust3r": os.path.join(BASELINES_ROOT, "baseline_git_repos", "Easi3R"),
    "monst3r_go": os.path.join(BASELINES_ROOT, "baseline_git_repos", "monst3r"),
}
METHOD_VENVS = {k: os.path.join(v, ".venv", "bin", "python") for k, v in METHOD_REPOS.items()}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest_json(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def write_json_atomic(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, sort_keys=True, default=_json_default)
    os.replace(tmp, path)


def read_json(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


def sanitize_id(text: str) -> str:
    """Filesystem-safe stable id; the original id is retained in input.json."""
    return re.sub(r"[^A-Za-z0-9._-]+", "__", text).strip("_") or "sample"


def git_rev(repo: str) -> str | None:
    if not os.path.isdir(os.path.join(repo, ".git")) and not os.path.exists(os.path.join(repo, ".git")):
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return None


def git_diff_sha256(repo: str) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", repo, "diff", "--binary"], stderr=subprocess.DEVNULL)
        return hashlib.sha256(out).hexdigest()
    except Exception:
        return None


def git_submodules(repo: str) -> dict[str, str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", repo, "submodule", "status"], stderr=subprocess.DEVNULL, text=True)
    except Exception:
        return {}
    rows = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            rows[parts[1]] = parts[0].lstrip("+-")
    return rows


def content_hash(arrays: dict[str, np.ndarray]) -> str:
    """Same algorithm as training/eval/bonn/windows.content_hash (packed booleans included)."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def load_bonn_cache(path: str, expected_hash: str | None = None) -> dict:
    """Load one frozen v2 cache without importing torch."""
    z = dict(np.load(path, allow_pickle=False))
    if expected_hash is not None and content_hash(z) != expected_hash:
        raise ValueError(f"{path}: cache content hash != manifest")
    out = {k: z[k] for k in ("D_s", "D", "T_gt_cam", "ts", "rgb", "frames")}
    out["seq"] = str(z["seq"])
    for k in ("V_vis", "dyn_raw", "excl_raw", "M_dyn", "M_box", "G_static",
              "stale", "D_valid", "R", "R_box"):
        out[k] = np.unpackbits(z[k], axis=-1, count=640).astype(bool)
    return out


def validate_prediction(path: str, n_expected: int | None = None) -> dict:
    """Validate the method-independent prediction contract and return the arrays.

    `extrinsics_cw` is camera-from-world [N,3,4].  A method may return camera-to-world
    natively, but conversion must happen in its adapter and is recorded there.
    """
    z = np.load(path, allow_pickle=False)
    required = ("extrinsics_cw", "input_indices", "frame_ids", "timestamps")
    missing = [k for k in required if k not in z]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    ext = np.asarray(z["extrinsics_cw"], dtype=np.float64)
    idx = np.asarray(z["input_indices"], dtype=np.int64)
    fids = np.asarray(z["frame_ids"])
    ts = np.asarray(z["timestamps"], dtype=np.float64)
    n = len(ext)
    if ext.shape != (n, 3, 4):
        raise ValueError(f"{path}: extrinsics_cw shape {ext.shape} != ({n},3,4)")
    if not (len(idx) == len(fids) == len(ts) == n):
        raise ValueError(f"{path}: contract arrays have different lengths")
    if n_expected is not None and n != n_expected:
        raise ValueError(f"{path}: n={n} != expected {n_expected}")
    if not np.array_equal(idx, np.arange(n)):
        raise ValueError(f"{path}: input_indices must be 0..N-1 in order")
    if len(set(fids.tolist())) != n:
        raise ValueError(f"{path}: duplicate frame_ids")
    if not np.isfinite(ext).all() or not np.isfinite(ts).all():
        raise ValueError(f"{path}: NaN/inf in prediction")
    R = ext[:, :3, :3]
    # Proper rotation: R^T R = I and det = +1.  Translation is not checked for scale.
    err = np.max(np.abs(np.einsum("nij,nkj->nik", R, R) - np.eye(3)[None]))
    det = np.linalg.det(R)
    # VGGT-style camera heads regress rotation matrices without an SO(3) projection;
    # the existing OCCAM evaluator consumes them as-is.  Reject grossly invalid
    # matrices, but do not re-orthonormalise one method differently from another.
    # A few VGGT-style camera-head outputs are 1-2% off SO(3) because the head
    # regresses matrices without projection; the OCCAM evaluator consumes them as-is.
    # Reject grossly invalid matrices (5% band), record the actual deviation, and do
    # not re-orthonormalise one method differently from another.
    if err > 5e-2 or np.max(np.abs(det - 1.0)) > 5e-2:
        raise ValueError(f"{path}: non-rotation camera matrix (orth err={err:.2e}, det range={det.min():.6f}..{det.max():.6f})")
    return dict(extrinsics_cw=ext, input_indices=idx, frame_ids=fids, timestamps=ts,
                rotation_orth_err=float(err), det_range=[float(det.min()), float(det.max())])


def write_status(sample_dir: str, status: str, **extra) -> None:
    write_json_atomic(os.path.join(sample_dir, "status.json"), dict(status=status, **extra))


def method_config(method: str, overrides: dict | None = None) -> dict:
    """Resolved, frozen method configurations (values copied from official entry points)."""
    common = dict(precision="bf16", seed=0)
    if method == "more_fa":
        cfg = dict(
            variant="MoRe Full Attention",
            repo="https://github.com/HellexF/MoRe",
            entry="training/config/omniworld_full.yaml + pretrained/more_full.pt",
            config="training/config/omniworld_full.yaml",
            checkpoint="pretrained/more_full.pt",
            image_size=518,
            scene_graph="all-pairs feed-forward",
            global_alignment=False,
            conf_percentile=50.0,
            predict_motion=False,
        )
    elif method == "easi3r_dust3r":
        cfg = dict(
            variant="Easi3R, DUSt3R ViT-L backbone, no SAM2 refinement",
            repo="https://github.com/Inception3D/Easi3R",
            entry="demo.py",
            checkpoint="checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth",
            image_size=512,
            scene_graph="swinstride-5-noncyclic",
            batch_size=1,
            niter=300,
            schedule="linear",
            lr=0.01,
            shared_focal=True,
            temporal_smoothing_weight=0.0,
            translation_weight=1.0,
            flow_loss_weight=0.01,
            flow_loss_start_iter=0.1,
            flow_loss_threshold=25.0,
            use_atten_mask=True,
            sam2_mask_refine=False,
            use_gt_mask=False,
            flow_checkpoint="third_party/RAFT/models/Tartan-C-T-TSKH-spring540x960-M.pth",
        )
    elif method == "monst3r_go":
        cfg = dict(
            variant="MonST3R, pairwise inference + official global optimization",
            repo="https://github.com/Junyi42/monst3r",
            entry="demo.py",
            checkpoint="checkpoints/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt.safetensors",
            model_config="checkpoints/config.json",
            image_size=512,
            scene_graph="swinstride-5-noncyclic",
            batch_size=16,
            niter=300,
            schedule="linear",
            lr=0.01,
            shared_focal=True,
            temporal_smoothing_weight=0.01,
            translation_weight=1.0,
            flow_loss_weight=0.01,
            flow_loss_start_iter=0.1,
            flow_loss_threshold=25.0,
            use_self_mask=True,
            use_gt_mask=False,
            sam2_mask_refine=True,
            flow_checkpoint="third_party/RAFT/models/Tartan-C-T-TSKH-spring540x960-M.pth",
            sam2_checkpoint="third_party/sam2/checkpoints/sam2.1_hiera_large.pt",
            real_time=False,
            window_wise=False,
        )
    else:
        raise KeyError(method)
    cfg.update(common)
    if overrides:
        cfg.update(overrides)
    return cfg
