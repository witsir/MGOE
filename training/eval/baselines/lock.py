"""Create the reproducibility lock for the three external methods."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BASELINES_ROOT, METHOD_REPOS, METHODS, REPO, git_diff_sha256,
                    git_rev, git_submodules, method_config, sha256_file,
                    write_json_atomic)

ADAPTERS = {
    "more_fa": os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapters", "more_fa.py"),
    "easi3r_dust3r": os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapters", "easi3r.py"),
    "monst3r_go": os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapters", "monst3r_go.py"),
}
PATCHES = {
    "more_fa": os.path.join(os.path.dirname(os.path.abspath(__file__)), "patches",
                            "more_inference_compat.patch"),
    "easi3r_dust3r": os.path.join(os.path.dirname(os.path.abspath(__file__)), "patches",
                                  "Easi3R_raft_downsample.patch"),
    "monst3r_go": os.path.join(os.path.dirname(os.path.abspath(__file__)), "patches",
                               "monst3r_raft_downsample.patch"),
}


def _venv_info(repo: str) -> dict:
    py = os.path.join(repo, ".venv", "bin", "python")
    try:
        ver = subprocess.check_output([py, "-V"], text=True, stderr=subprocess.STDOUT).strip()
        freeze = subprocess.check_output([py, "-m", "pip", "freeze"], text=True,
                                          stderr=subprocess.DEVNULL).splitlines()
    except Exception as e:
        return dict(python=py, error=str(e), freeze=[])
    return dict(python=py, version=ver, freeze=freeze)


def build() -> dict:
    out = dict(version="pose_baselines_v1", occam_commit=git_rev(REPO),
               baselines_root=BASELINES_ROOT, methods={})
    for m in METHODS:
        repo = METHOD_REPOS[m]
        cfg = method_config(m)
        files = [cfg["checkpoint"]]
        for k in ("flow_checkpoint", "sam2_checkpoint", "model_config", "config"):
            if cfg.get(k):
                files.append(cfg[k])
        entries = {}
        for rel in files:
            p = os.path.join(repo, rel)
            if os.path.exists(p):
                entries[rel] = dict(size=os.path.getsize(p), sha256=sha256_file(p))
            else:
                entries[rel] = dict(missing=True)
        patches = {}
        for p in [PATCHES.get(m)] if PATCHES.get(m) else []:
            if p and os.path.exists(p):
                patches[os.path.basename(p)] = sha256_file(p)
        out["methods"][m] = dict(
            config=cfg, repo=repo, repo_url=cfg.get("repo"),
            repo_commit=git_rev(repo), submodules=git_submodules(repo),
            repo_worktree_diff_sha256=git_diff_sha256(repo),
            files=entries, patches=patches,
            adapter=os.path.relpath(ADAPTERS[m], REPO),
            adapter_sha256=sha256_file(ADAPTERS[m]),
            environment=_venv_info(repo),
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASELINES_ROOT, "method_locks",
                                                   "pose_baselines_v1.json"))
    args = ap.parse_args()
    doc = build()
    write_json_atomic(args.out, doc)
    print(f"[lock] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
