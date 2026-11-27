"""Assemble reused clean/unsupported/sham predictions for a derived suite.

The new prediction directory gets symlinks to the parent run's per-case files
for the three unchanged conditions.  The new supported predictions are written
by ``infer.py --conditions supported``.  ``reuse.json`` records the source path,
size and SHA256 of every reused file, plus the parent run identity, so the
mixture of new and reused predictions is auditable.

This script only creates links and metadata; it never writes through a link.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path

DEFAULT_CONDITIONS = ("clean", "unsupported", "sham")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_record(case, condition, source, target):
    st = source.stat()
    return dict(case=case, condition=condition, source=str(source),
                target=str(target), size=st.st_size, sha256=sha256(source))


def assemble(old, new, manifest_path, conditions=DEFAULT_CONDITIONS,
             arms=None, force=False, workers=8, write_root_manifest=True):
    old = Path(old).resolve()
    new = Path(new).resolve()
    manifest = json.loads(Path(manifest_path).read_text())
    if old == new:
        raise ValueError("old and new prediction roots must differ")
    cases = sorted({row["case"] for row in manifest["rows"]})
    new_manifest_sha = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    old_manifest_sha = manifest.get("parent_manifest_sha256")
    if not old_manifest_sha:
        raise ValueError("new manifest has no parent_manifest_sha256")

    selected_arms = arms or sorted(p.name for p in old.iterdir()
                                   if p.is_dir() and (p / "run.json").exists())
    if not selected_arms:
        raise ValueError(f"no arm directories with run.json under {old}")
    summary = dict(protocol="source_clean_prediction_reuse_v1",
                   old_root=str(old), new_root=str(new),
                   new_manifest_sha256=new_manifest_sha,
                   old_manifest_sha256=old_manifest_sha,
                   conditions=list(conditions), arms={})
    new.mkdir(parents=True, exist_ok=True)
    for arm in selected_arms:
        arm_old, arm_new = old / arm, new / arm
        old_run = json.loads((arm_old / "run.json").read_text())
        if old_run.get("suite") and Path(old_run["suite"]).name != "indoor_balloon_v2":
            raise ValueError(f"{arm}: old run is not the parent suite: {old_run.get('suite')}")
        missing = [c for c in cases if not (arm_old / c / "clean.npz").exists()]
        if missing:
            raise FileNotFoundError(f"{arm}: missing old cases, e.g. {missing[0]}")
        records = []
        for case in cases:
            (arm_new / case).mkdir(parents=True, exist_ok=True)
            for condition in conditions:
                source = arm_old / case / f"{condition}.npz"
                target = arm_new / case / f"{condition}.npz"
                if not source.exists():
                    raise FileNotFoundError(source)
                if target.exists() or target.is_symlink():
                    correct = target.is_symlink() and target.resolve() == source.resolve()
                    if not correct:
                        if not force:
                            raise FileExistsError(f"{target} exists; pass --force")
                        target.unlink()
                        target.symlink_to(source)
                else:
                    target.symlink_to(source)
                records.append((case, condition, source, target))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            files = list(pool.map(lambda r: _file_record(*r), records))
        info = dict(arm=arm, old_run=old_run, conditions=list(conditions),
                    counts={c: sum(1 for f in files if f["condition"] == c)
                            for c in conditions},
                    files=files)
        (arm_new / "reuse.json").write_text(json.dumps(info, indent=2))
        summary["arms"][arm] = dict(counts=info["counts"], files=len(files),
                                    old_run=old_run)
        print(f"{arm}: {len(files)} reused files", flush=True)
    if write_root_manifest:
        (new / "reuse_manifest.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old", type=Path, required=True,
                   help="parent prediction root (indoor_balloon_v2)")
    p.add_argument("--new", type=Path, required=True,
                   help="new source-clean prediction root")
    p.add_argument("--manifest", type=Path, required=True,
                   help="new source-clean suite manifest.json")
    p.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS),
                   choices=("clean", "unsupported", "sham"))
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-root-manifest", action="store_true",
                   help="write only per-arm reuse.json (parallel jobs)")
    a = p.parse_args()
    assemble(a.old, a.new, a.manifest, tuple(a.conditions), a.arms,
             a.force, a.workers, not a.no_root_manifest)


if __name__ == "__main__":
    main()
