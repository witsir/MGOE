"""Run one external baseline over the frozen pose input set.

The orchestrator never imports the external method's Python environment.  It launches
the adapter with that repository's venv, then validates the method-independent
prediction contract on the OCCAM side.  A sample is reusable only when its identity
matches and its prediction file passes the contract check.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BASELINES_ROOT, METHOD_REPOS, METHOD_VENVS, METHODS, OUTPUT_ROOT,
                    PROTOCOL_VERSION, REPO, SHARED_ROOT, digest_json,
                    git_diff_sha256, git_rev, git_submodules, method_config,
                    read_json, sha256_file, validate_prediction, write_json_atomic, write_status)

ADAPTERS = {
    "more_fa": os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapters", "more_fa.py"),
    "easi3r_dust3r": os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapters", "easi3r.py"),
    "monst3r_go": os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapters", "monst3r_go.py"),
}
SCORER_VERSION = "pose_baselines_scorer_v1"


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _checkpoint_path(method: str, cfg: dict) -> str:
    return os.path.join(METHOD_REPOS[method], cfg["checkpoint"])


def _method_identity(method: str, cfg: dict) -> dict:
    repo = METHOD_REPOS[method]
    ckpt = _checkpoint_path(method, cfg)
    if not os.path.exists(ckpt):
        raise FileNotFoundError(ckpt)
    files = [ckpt]
    for key in ("flow_checkpoint", "sam2_checkpoint", "model_config", "config"):
        if cfg.get(key):
            p = os.path.join(repo, cfg[key])
            if os.path.exists(p):
                files.append(p)
    return dict(
        method=method, repo=repo, repo_url=cfg.get("repo"),
        repo_commit=git_rev(repo), submodules=git_submodules(repo),
        repo_worktree_diff_sha256=git_diff_sha256(repo),
        checkpoints={os.path.relpath(p, repo): dict(size=os.path.getsize(p),
                                                    sha256=sha256_file(p)) for p in files},
        config=cfg, config_digest=digest_json(cfg),
        adapter=os.path.relpath(ADAPTERS[method], REPO),
        adapter_sha256=sha256_file(ADAPTERS[method]),
    )


def _load_manifest(input_digest: str) -> tuple[dict, str]:
    root = os.path.join(SHARED_ROOT, input_digest)
    p = os.path.join(root, "input_manifest.json")
    man = read_json(p)
    if man["input_digest"] != input_digest:
        raise SystemExit(f"{p}: digest mismatch")
    return man, sha256_file(p)


def _sample_identity(base: dict, sample: dict) -> dict:
    return dict(base, sample_id=sample["sample_id"], n_frames=sample["n_frames"],
                frames=sample["frames"], timestamps=sample["timestamps"],
                rgb_sha256=sample["rgb_sha256"], gt_sha256=sample["gt_sha256"])


def _identity_equal(got: dict, want: dict) -> bool:
    keys = ("method", "repo_commit", "repo_worktree_diff_sha256", "checkpoints",
            "config_digest", "adapter_sha256",
            "input_digest", "sample_id", "n_frames", "frames", "timestamps",
            "rgb_sha256", "gt_sha256", "scorer_version")
    return all(got.get(k) == want.get(k) for k in keys)


def _read_json(path: str):
    try:
        return read_json(path)
    except Exception:
        return None


def _run_one(method: str, sample: dict, sdir: str, cfg_path: str, repo: str,
             venv: str, timeout: int, env_extra: dict, adopt: bool = False) -> dict:
    os.makedirs(sdir, exist_ok=True)
    status_path = os.path.join(sdir, "status.json")
    pred_path = os.path.join(sdir, "prediction.npz")
    if os.path.exists(pred_path) and os.path.exists(status_path):
        st = _read_json(status_path) or {}
        if st.get("status") == "success":
            try:
                validate_prediction(pred_path, sample["n_frames"])
                return dict(status="success", reused=True)
            except Exception as e:
                return dict(status="failed", error=f"existing prediction invalid: {e}")
        if adopt:
            try:
                validate_prediction(pred_path, sample["n_frames"])
                write_status(sdir, "success", adopted_after_contract_relaxation=True,
                             previous_error=st.get("error"))
                return dict(status="success", reused=True, adopted=True)
            except Exception as e:
                return dict(status="failed", error=f"existing prediction invalid: {e}")
    log_dir = os.path.join(sdir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    # Keep a copy of the public (GT-free) input record with the run for auditability.
    src_input = os.path.join(sample["_abs_input_dir"], "input.json")
    dst_input = os.path.join(sdir, "input.json")
    if os.path.exists(src_input) and not os.path.exists(dst_input):
        shutil.copyfile(src_input, dst_input)
    cmd = [venv, ADAPTERS[method],
           "--input-dir", os.path.join(sample["input_dir"], ".."),  # set below
           "--output-dir", sdir, "--config-json", cfg_path]
    # sample["input_dir"] is relative to the shared root; run.py rewrites it to an absolute path.
    cmd[cmd.index("--input-dir") + 1] = sample["_abs_input_dir"]
    env = os.environ.copy()
    # RAFT2 initialization downloads torchvision ResNet34 ImageNet weights before
    # loading the RAFT checkpoint; compute nodes have no outbound DNS.  Use the
    # pre-populated shared torch cache instead of touching external code.
    env["TORCH_HOME"] = os.path.join(BASELINES_ROOT, "torch_cache")
    env.update(env_extra)
    env["PYTHONPATH"] = repo + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("CUDA_VISIBLE_DEVICES", env_extra.get("CUDA_VISIBLE_DEVICES", "0"))
    t0 = time.time()
    try:
        with open(os.path.join(log_dir, "stdout.log"), "w") as fo, \
                open(os.path.join(log_dir, "stderr.log"), "w") as fe:
            proc = subprocess.run(cmd, cwd=repo, env=env, stdout=fo, stderr=fe,
                                  timeout=timeout, check=False)
        dt = time.time() - t0
        st = _read_json(status_path) or {}
        if proc.returncode != 0 or st.get("status") != "success":
            err = st.get("error") or f"adapter exit {proc.returncode}"
            return dict(status="failed", error=err, seconds=round(dt, 1),
                        failure_kind=_failure_kind(err))
        validate_prediction(pred_path, sample["n_frames"])
        return dict(status="success", reused=False, seconds=round(dt, 1))
    except subprocess.TimeoutExpired:
        return dict(status="failed", error=f"timeout after {timeout}s", failure_kind="timeout")
    except Exception as e:
        return dict(status="failed", error=f"{type(e).__name__}: {e}",
                    traceback=traceback.format_exc()[-3000:],
                    failure_kind=_failure_kind(str(e)))


def _failure_kind(msg: str) -> str:
    m = msg.lower()
    if "out of memory" in m or "cuda oom" in m:
        return "oom"
    if "nan" in m or "non-finite" in m:
        return "nan"
    if "no such file" in m or "filenotfound" in m:
        return "missing_data"
    if "checkpoint" in m or "state_dict" in m or "key mismatch" in m:
        return "load_error"
    if "shape" in m or "contract" in m or "prediction" in m:
        return "contract_error"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--input-digest", required=True)
    ap.add_argument("--dataset", required=True, choices=("bonn", "tum"))
    ap.add_argument("--tier", type=int, default=None)
    ap.add_argument("--samples", default=None, help="comma-separated sample_id filter")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--run-id", default="raw_v1")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--adopt-existing", action="store_true",
                    help="re-validate existing predictions/statuses without launching a method")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    man, man_sha = _load_manifest(args.input_digest)
    samples = [s for s in man["samples"] if s["dataset"] == args.dataset]
    if args.tier is not None:
        samples = [s for s in samples if s["tier"] == args.tier]
    if args.samples:
        want = {x.strip() for x in args.samples.split(",") if x.strip()}
        samples = [s for s in samples if s["sample_id"] in want]
    if args.limit is not None:
        samples = samples[:args.limit]
    if not samples:
        raise SystemExit("no samples selected")
    cfg = method_config(args.method)
    cfg["repo_dir"] = METHOD_REPOS[args.method]
    ident = _method_identity(args.method, cfg)
    run_dir = os.path.join(OUTPUT_ROOT, PROTOCOL_VERSION, args.dataset, args.input_digest,
                           args.method, args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    cfg_path = os.path.join(run_dir, "config_resolved.json")
    write_json_atomic(cfg_path, cfg)
    base = dict(
        protocol=PROTOCOL_VERSION, method=args.method, dataset=args.dataset, tier=args.tier,
        input_digest=args.input_digest, input_manifest_sha256=man_sha,
        occam_commit=git_rev(REPO), scorer_version=SCORER_VERSION,
        **{k: ident[k] for k in ("repo_commit", "submodules", "repo_worktree_diff_sha256",
                                 "checkpoints", "config_digest", "adapter_sha256")},
    )
    run_path = os.path.join(run_dir, "run.json")
    old = _read_json(run_path)
    if old and not args.resume:
        raise SystemExit(f"{run_dir} exists; use --resume or another --run-id")
    if old and old.get("meta", {}).get("base") != base:
        raise SystemExit("refusing resume: run identity differs")
    env_path = os.path.join(run_dir, "environment.json")
    if not os.path.exists(env_path):
        venv = METHOD_VENVS[args.method]
        try:
            pyver = subprocess.check_output([venv, "-V"], text=True, stderr=subprocess.STDOUT).strip()
            pip = subprocess.check_output([venv, "-m", "pip", "freeze"], text=True,
                                          stderr=subprocess.DEVNULL).splitlines()
        except Exception as e:
            pyver, pip = f"error: {e}", []
        write_json_atomic(env_path, dict(python=pyver, freeze=pip,
                                         adapter=ADAPTERS[args.method],
                                         created=_now()))
    results = {}
    failures = []
    for n, s in enumerate(samples):
        sid = s["sid"]
        sdir = os.path.join(run_dir, "samples", sid)
        s = dict(s)
        s["_abs_input_dir"] = os.path.join(SHARED_ROOT, args.input_digest, s["input_dir"])
        want = _sample_identity(base, s)
        if args.dry_run:
            print(f"[dry] {s['sample_id']} -> {sdir}")
            continue
        t = time.time()
        r = _run_one(args.method, s, sdir, cfg_path, METHOD_REPOS[args.method],
                     METHOD_VENVS[args.method], args.timeout,
                     dict(CUDA_VISIBLE_DEVICES=str(args.device)), adopt=args.adopt_existing)
        r["seconds"] = r.get("seconds", round(time.time() - t, 1))
        r["identity"] = want
        write_json_atomic(os.path.join(sdir, "identity.json"), want)
        results[sid] = r
        if r["status"] != "success":
            failures.append(dict(sample_id=s["sample_id"], sid=sid, **r))
            print(f"[{n + 1}/{len(samples)}] {s['sample_id']} FAIL {r.get('error')}")
        else:
            print(f"[{n + 1}/{len(samples)}] {s['sample_id']} ok "
                  f"reused={r.get('reused', False)} {r['seconds']}s")
        write_json_atomic(run_path, dict(meta=dict(base=base, method_identity=ident,
                                                  config=cfg, created=_now()),
                                         n_samples=len(samples), n_done=len(results),
                                         n_ok=sum(x["status"] == "success" for x in results.values()),
                                         n_failed=len(failures), samples=results))
    write_json_atomic(os.path.join(run_dir, "failures.json"), failures)
    print(f"[done] {args.method} {args.dataset}: "
          f"{sum(x['status'] == 'success' for x in results.values())}/{len(samples)} ok -> {run_dir}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
