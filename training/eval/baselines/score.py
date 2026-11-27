"""Score external baseline predictions with the OCCAM Bonn/TUM pose evaluators.

Only the method-independent prediction contract is read.  GT comes from the exported
``gt.npz`` (a copy of the frozen OCCAM cache / frames.tsv GT); it never enters the
method process.  Bonn and TUM use their existing metric modules and conventions.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (OUTPUT_ROOT, PROTOCOL_VERSION, REPO, SHARED_ROOT, read_json,
                    sha256_file, validate_prediction, write_json_atomic)

SCORER_VERSION = "pose_baselines_scorer_v1"
BONN_MANIFEST = os.path.join(REPO, "training", "eval", "bonn", "windows_v2.json")


def _import_metrics(dataset: str):
    if dataset == "bonn":
        sys.path.insert(0, os.path.join(REPO, "training", "eval", "bonn"))
        import metrics as bm  # noqa: WPS433
        return bm
    if dataset == "tum":
        sys.path.insert(0, os.path.join(REPO, "training", "eval", "tum"))
        import metrics as tm  # noqa: WPS433
        return tm
    raise KeyError(dataset)


def _bonn_fixed10(seq: str, frames: list[int], ext_cw: np.ndarray, T: np.ndarray, bm) -> dict | None:
    man = read_json(BONN_MANIFEST)
    v = next((x for x in man["videos"] if x["seq"] == seq), None)
    if v is None or not v["tiers"]["10"].get("available"):
        return None
    f10 = [int(x) for x in v["tiers"]["10"]["frames"]]
    if not all(f in frames for f in f10):
        return None
    pos = [frames.index(f) for f in f10]
    return bm.pose_metrics(ext_cw[pos], T[pos])


def _score_one(sample_dir: str, dataset: str, metrics_mod, run_base: dict,
               sample_rec: dict, args_input_digest: str) -> dict:
    inp = read_json(os.path.join(sample_dir, "input.json"))
    pred = validate_prediction(os.path.join(sample_dir, "prediction.npz"), inp["n_frames"])
    # GT stays in the shared input tree, not in the method-visible run directory.
    gt_path = os.path.join(SHARED_ROOT, args_input_digest, sample_rec["input_dir"], "gt.npz")
    if sha256_file(gt_path) != sample_rec["gt_sha256"]:
        raise ValueError(f"{sample_rec['sample_id']}: GT hash mismatch")
    gt = np.load(gt_path, allow_pickle=False)
    frames = [int(x) for x in gt["frame_ids"]]
    if frames != [int(f["frame_id"]) for f in inp["frames"]]:
        raise ValueError(f"{sample_rec['sample_id']}: prediction/GT frame order mismatch")
    T = np.asarray(gt["T_gt_cam"], dtype=np.float64)
    pose = metrics_mod.pose_metrics(pred["extrinsics_cw"], T)
    rec = dict(
        scorer_version=SCORER_VERSION,
        meta=dict(run_base=run_base, sample_id=sample_rec["sample_id"],
                  prediction_sha256=sha256_file(os.path.join(sample_dir, "prediction.npz")),
                  input_sha256=sha256_file(os.path.join(sample_dir, "input.json")),
                  gt_sha256=sha256_file(gt_path),
                  rotation_orth_err=pred.get("rotation_orth_err"),
                  det_range=pred.get("det_range")),
        sample=dict(dataset=dataset, sample_id=sample_rec["sample_id"],
                    seq=inp["seq"], group=inp["group"], tier=inp["tier"],
                    is_static_ref=inp["is_static_ref"], n_frames=inp["n_frames"],
                    source=inp["source"]),
        pose=pose,
    )
    if dataset == "bonn":
        fx = _bonn_fixed10(inp["seq"], frames, pred["extrinsics_cw"], T, metrics_mod)
        rec["pose_fixed10"] = fx
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--input-digest", required=True)
    ap.add_argument("--dataset", required=True, choices=("bonn", "tum"))
    ap.add_argument("--run-id", default="raw_v1")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    run_dir = os.path.join(OUTPUT_ROOT, PROTOCOL_VERSION, args.dataset, args.input_digest,
                           args.method, args.run_id)
    run = read_json(os.path.join(run_dir, "run.json"))
    base = run["meta"]["base"]
    metrics_mod = _import_metrics(args.dataset)
    man = read_json(os.path.join(SHARED_ROOT, args.input_digest, "input_manifest.json"))
    by_id = {s["sample_id"]: s for s in man["samples"] if s["dataset"] == args.dataset}
    n_ok = n_fail = n_skip = 0
    failures = []
    for sid in sorted(os.listdir(os.path.join(run_dir, "samples"))):
        sdir = os.path.join(run_dir, "samples", sid)
        if not os.path.isdir(sdir):
            continue
        try:
            identity = read_json(os.path.join(sdir, "identity.json"))
            sample_id = identity["sample_id"]
            sample_rec = by_id[sample_id]
        except Exception:
            continue
        out = os.path.join(sdir, "metrics.json")
        if os.path.exists(out):
            old = read_json(out)
            if (args.resume and old.get("meta", {}).get("run_base") == base
                    and old.get("meta", {}).get("sample_id") == sample_id):
                n_skip += 1
                continue
        try:
            rec = _score_one(sdir, args.dataset, metrics_mod, base, sample_rec,
                             args.input_digest)
            write_json_atomic(out, rec)
            n_ok += 1
        except Exception as e:
            n_fail += 1
            failures.append(dict(sample_id=sample_id, error=f"{type(e).__name__}: {e}"))
    write_json_atomic(os.path.join(run_dir, "score_failures.json"), failures)
    print(f"[score] {args.method} {args.dataset}: ok={n_ok} skip={n_skip} fail={n_fail} -> {run_dir}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
