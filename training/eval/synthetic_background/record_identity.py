"""Record post-hoc checkpoint/code identity for an existing prediction run.

This does not modify predictions or ``run.json``.  It writes
``identity_posthoc.json`` next to each arm's ``run.json`` and optionally a
copy under ``--out-dir``.  The record is explicitly scoped as post-hoc: the
digests are computed after the run from the paths recorded in ``run.json``,
not captured at inference time.

For a run made from a clean commit, pass ``--code-ref`` to hash the code files
as they existed at that commit (``git show REF:path``) instead of the current
working tree.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_show_sha(ref, relpath):
    data = subprocess.check_output(["git", "-C", str(REPO), "show",
                                    f"{ref}:{relpath}"], stderr=subprocess.DEVNULL)
    return sha256_bytes(data), len(data)


def git_identity():
    try:
        head = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", str(REPO), "status", "--porcelain"],
            text=True, stderr=subprocess.DEVNULL).strip())
        return dict(head=head, dirty=dirty)
    except Exception:
        return dict(head=None, dirty=None)


def code_identity(code_ref):
    rel = {"infer.py": "training/eval/synthetic_background/infer.py",
           "protocol.py": "training/eval/synthetic_background/protocol.py"}
    out = {}
    if code_ref:
        for name, relpath in rel.items():
            digest, size = git_show_sha(code_ref, relpath)
            out[name] = dict(sha256=digest, size=size, source=f"git:{code_ref}")
    else:
        for name in rel:
            path = HERE / name
            out[name] = dict(sha256=sha256_file(path),
                             size=path.stat().st_size,
                             source="working-tree")
    return out


def record_arm(pred_root, arm, code_ref, out_dir):
    arm_dir = Path(pred_root) / arm
    run_path = arm_dir / "run.json"
    run = json.loads(run_path.read_text())
    ckpt = Path(run["ckpt"])
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    st = ckpt.stat()
    record = dict(
        protocol="source_clean_prediction_identity_posthoc_v1",
        arm=arm,
        identity_scope="posthoc",
        note="Computed after inference from the paths recorded in run.json; "
             "this is not a runtime record.",
        verified_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        run_json=str(run_path),
        run_json_sha256=sha256_file(run_path),
        ckpt=dict(path=str(ckpt), sha256=sha256_file(ckpt),
                  size=int(st.st_size), mtime_ns=int(st.st_mtime_ns)),
        code=code_identity(code_ref),
        code_ref=code_ref,
        repo_git=git_identity(),
    )
    target = arm_dir / "identity_posthoc.json"
    target.write_text(json.dumps(record, indent=2))
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / f"{arm}.identity_posthoc.json").write_text(
            json.dumps(record, indent=2))
    return arm, record["ckpt"]["sha256"], record["ckpt"]["size"]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred-root", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--code-ref", default=None,
                   help="git ref used for infer.py/protocol.py hashes")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(
            lambda arm: record_arm(a.pred_root, arm, a.code_ref, a.out_dir),
            a.arms))
    for arm, digest, size in results:
        print(f"{arm} {size/1e9:.2f} GB {digest}", flush=True)
    print(f"wrote {len(results)} post-hoc identity records", flush=True)


if __name__ == "__main__":
    main()
