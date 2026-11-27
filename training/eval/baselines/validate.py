"""Validate a baseline run's identities, prediction contracts and score coverage."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (METHODS, OUTPUT_ROOT, PROTOCOL_VERSION, SHARED_ROOT, read_json,
                    sha256_file, validate_prediction, write_json_atomic)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-digest", required=True)
    ap.add_argument("--run-id", default="raw_v1")
    ap.add_argument("--dataset", required=True, choices=("bonn", "tum"))
    ap.add_argument("--tier", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    man_path = os.path.join(SHARED_ROOT, args.input_digest, "input_manifest.json")
    man = read_json(man_path)
    if man["input_digest"] != args.input_digest:
        raise SystemExit("input manifest digest mismatch")
    expected = {s["sample_id"]: s for s in man["samples"] if s["dataset"] == args.dataset
                and (args.tier is None or s["tier"] == args.tier)}
    report = dict(input_digest=args.input_digest, dataset=args.dataset, tier=args.tier,
                  input_manifest_sha256=sha256_file(man_path), methods={})
    all_ok = True
    for method in METHODS:
        run_dir = os.path.join(OUTPUT_ROOT, PROTOCOL_VERSION, args.dataset, args.input_digest,
                               method, args.run_id)
        rec = dict(run_dir=run_dir, n_expected=len(expected), n_pred=0, n_metrics=0,
                   errors=[])
        rp = os.path.join(run_dir, "run.json")
        if not os.path.exists(rp):
            rec["errors"].append("missing run.json")
            report["methods"][method] = rec
            all_ok = False
            continue
        run = read_json(rp)
        base = run.get("meta", {}).get("base", {})
        if base.get("input_digest") != args.input_digest:
            rec["errors"].append("run input_digest mismatch")
        for s in expected.values():
            sdir = os.path.join(run_dir, "samples", s["sid"])
            pp = os.path.join(sdir, "prediction.npz")
            mp = os.path.join(sdir, "metrics.json")
            if not os.path.exists(pp):
                rec["errors"].append(f"{s['sample_id']}: missing prediction.npz")
                continue
            try:
                validate_prediction(pp, s["n_frames"])
                rec["n_pred"] += 1
            except Exception as e:
                rec["errors"].append(f"{s['sample_id']}: {e}")
            if not os.path.exists(mp):
                rec["errors"].append(f"{s['sample_id']}: missing metrics.json")
                continue
            m = read_json(mp)
            if m.get("meta", {}).get("run_base") != base:
                rec["errors"].append(f"{s['sample_id']}: score identity mismatch")
            else:
                rec["n_metrics"] += 1
        if rec["n_pred"] != len(expected) or rec["n_metrics"] != len(expected):
            all_ok = False
        report["methods"][method] = rec
    report["ok"] = all_ok
    if args.out:
        write_json_atomic(args.out, report)
    print(json.dumps({m: dict(n_pred=r["n_pred"], n_metrics=r["n_metrics"],
                              errors=len(r["errors"])) for m, r in report["methods"].items()},
                     indent=1))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
