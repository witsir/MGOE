"""Shared constants and small IO helpers for the A2/A5 mechanistic analysis.

The analysis is deliberately read-only with respect to training: checkpoints are
opened with ``mmap`` where possible, and all derived products go under
``output/mechanistic_analysis/a2_a5_v1``.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT_ROOT = REPO / "output" / "mechanistic_analysis" / "a2_a5_v1"
BONN_MANIFEST = REPO / "training" / "eval" / "bonn" / "windows_v2.json"
BONN_CACHE = REPO / "output" / "bonn" / "v2" / "cache"
BONN_RESULTS = REPO / "output" / "bonn" / "v2" / "results"

# The four cells of the completion-off 2x2 factorial design.
ARMS = ("A1", "A2", "A5", "A2b")
ARM_LABEL = {
    "A1": "A1 (no mask conditioning)",
    "A2": "A2 (FiLM)",
    "A5": "A5-attnbias",
    "A2b": "A2b (FiLM + attn-bias)",
}
ABLATION = {"A1": "A1", "A2": "A2", "A5": "A5_attnbias", "A2b": "A2b"}
RUN_DIR = {"A1": "A1", "A2": "A2", "A5": "A5ab", "A2b": "A2b"}
PHASES = ("p1", "p2")


def ckpt_path(arm: str, phase: str) -> Path:
    return REPO / "training" / "logs" / f"r1_{RUN_DIR[arm]}_{phase}" / "ckpts" / "checkpoint.pt"


def config_path(arm: str, phase: str) -> Path:
    # The effective config is the Hydra composition; this is the arm-specific leaf.
    return REPO / "training" / "config" / "ablation" / f"{ABLATION[arm]}.yaml"


def sha256_file(path: os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_json(path: os.PathLike):
    with open(path) as f:
        return json.load(f)


def write_json(path: os.PathLike, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def write_csv(path: os.PathLike, rows: list[dict], fields: list[str] | None = None) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def ensure_out(path: os.PathLike) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_manifest() -> dict:
    return read_json(BONN_MANIFEST)


def stage2_samples(manifest: dict, tier: int = 10) -> list[dict]:
    """Dynamic videos available at ``tier``, sorted by sequence name.

    The ordering is fixed before any model output is inspected; the analysis
    script can take the first N, the middle, or all of them.
    """
    out = []
    for v in manifest["videos"]:
        if v.get("group") != "dynamic":
            continue
        t = v["tiers"][str(tier)]
        if not t.get("available"):
            continue
        out.append(v)
    return sorted(out, key=lambda v: v["seq"])
