"""Produce a repaired attention tree without overwriting the original run.

The old ``cross_visible_mass`` was ``1 - own_visible_mass``.  For the same
query/category/head aggregation,

    correct = visible_key_mass - own_visible_mass
            = visible_key_mass + old_cross_visible_mass - 1

is exact for the stored means.  We also copy the run's Stage 1 summary and build
per-arm run metadata from the actual attention sample set, so a later smoke run
cannot masquerade as the full run.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
import sys
sys.path.insert(0, str(HERE))
from common import OUT_ROOT, read_json, write_json  # noqa: E402


def _git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return None


def _digest(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def repair_attention(src: Path, dst: Path):
    src_dir = src / "stage2" / "attention"
    dst_dir = dst / "stage2" / "attention"
    if not src_dir.is_dir():
        raise FileNotFoundError(src_dir)
    shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
    changed, skipped = [], []
    for p in sorted(dst_dir.glob("*/*.json")):
        d = read_json(p)
        g = d.get("attention", {}).get("global", {})
        vis = g.get("visible_key_mass", {})
        old = g.get("cross_visible_mass", {})
        if not vis or not old:
            skipped.append(str(p.relative_to(dst_dir)))
            continue
        for cat in sorted(set(vis) & set(old)):
            for layer in sorted(set(vis[cat]) & set(old[cat])):
                v = np.asarray(vis[cat][layer]["mean"], dtype=np.float64)
                o = np.asarray(old[cat][layer]["mean"], dtype=np.float64)
                if v.shape != o.shape:
                    raise ValueError(f"{p}: {cat}/{layer} shape {v.shape} vs {o.shape}")
                # Exact linear recovery from the two means that were accumulated
                # together.  Clip only floating-point overshoot.
                c = np.clip(v + o - 1.0, 0.0, v)
                old[cat][layer]["mean"] = c.tolist()
        d.setdefault("repair", {})["cross_visible"] = dict(
            version="cross_visible_v1",
            formula="visible_key_mass + old_cross_visible_mass - 1",
            source=str(src_dir),
            note="old cross_visible_mass was 1 - own_visible_mass; old files are preserved",
        )
        write_json(p, d)
        changed.append(str(p.relative_to(dst_dir)))
    return changed, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(OUT_ROOT))
    ap.add_argument("--dst", default=str(REPO / "output" / "mechanistic_analysis" / "a2_a5_v1_repaired"))
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    changed, skipped = repair_attention(src, dst)
    # Copy selected-token vectors for frame-0 token clustering.  Their aggregate
    # frame-0-mask statistics are not used by the repaired report; the tree is
    # marked as not re-collected in the manifest.
    features = src / "stage2" / "features"
    if features.is_dir():
        shutil.copytree(features, dst / "stage2" / "features", dirs_exist_ok=True)
    # Stage 1 summary is independent of the attention bug and is needed by the report.
    stage1 = src / "stage1" / "summary.json"
    if stage1.exists():
        (dst / "stage1").mkdir(parents=True, exist_ok=True)
        shutil.copy2(stage1, dst / "stage1" / "summary.json")
    # Rebuild run metadata from the actual attention files, not from the smoke overwrite.
    runs = {}
    for arm_dir in sorted((dst / "stage2" / "attention").glob("*")):
        files = sorted(arm_dir.glob("*.json"))
        samples = [read_json(f)["seq"] for f in files]
        sha = _digest(files)
        run = dict(
            arm=arm_dir.name, tier=10, run_id="repaired_v1",
            n_samples=len(samples), samples=samples,
            status="complete", run_type="repaired", source_run=args.src,
            attention_sha256=sha, code_git_rev=_git_rev(),
            repaired_at=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        )
        runs[arm_dir.name] = run
        write_json(dst / "stage2" / "runs" / f"{arm_dir.name}_n10.json", run)
    write_json(dst / "repair_manifest.json", dict(
        version="a2_a5_v1_repaired", source=str(src), created_at=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        code_git_rev=_git_rev(), cross_visible_formula="visible + old_cross_visible - 1",
        changed_attention_files=changed, skipped=skipped, runs=runs,
        note="Original output directory is preserved; this tree is the corrected analysis input.",
        features_note="features tree copied for frame-0 selected-token clustering; frame/feature/residual aggregate stats were not re-collected and must not be used.",
    ))
    print(f"[repair] {len(changed)} attention files -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
