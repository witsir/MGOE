"""Summarize fixed-supported-scale sensitivity from score.py outputs.

``score.py`` stores ``supported_scale_absrel`` for every condition: AbsRel after
aligning the prediction with the control region using the supported condition's
scale.  This script aggregates that column over all cases and writes the same
structure as the v2 ``fixed_scale_summary.json``.

Usage:
  python fixed_scale_summary.py --dir output/synthetic_background/v2 \
      --out output/synthetic_background/v2/fixed_scale_summary.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

CONDITIONS = ("clean", "supported", "unsupported", "sham")


def summarize(scores):
    rows = scores["rows"]
    per_case = {c: [] for c in CONDITIONS}
    fixed = {c: [] for c in CONDITIONS}
    for row in rows:
        for c in CONDITIONS:
            per_case[c].append(float(row["scores"][c]["absrel"]))
            fixed[c].append(float(row["scores"][c]["supported_scale_absrel"]))
    mean = lambda xs: float(sum(xs) / len(xs)) if xs else None
    return dict(
        n_cases=len(rows),
        conds={c: dict(per_case_scale=mean(per_case[c]),
                       fixed_supported_scale=mean(fixed[c])) for c in CONDITIONS},
        fixed_support_effect=mean(fixed["unsupported"]) - mean(fixed["supported"]),
        fixed_sham_adjusted_effect=mean(fixed["unsupported"]) - mean(fixed["sham"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="directory with scores_<arm>.json")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    files = sorted(glob.glob(os.path.join(a.dir, "scores_*.json")))
    if not files:
        raise SystemExit(f"no scores_*.json under {a.dir}")
    result = {}
    for path in files:
        arm = os.path.basename(path)[len("scores_"):-len(".json")]
        result[arm] = summarize(json.load(open(path)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    json.dump(result, open(tmp, "w"), indent=2, sort_keys=True)
    os.replace(tmp, a.out)
    print(f"written {a.out} ({len(result)} arms)")


if __name__ == "__main__":
    main()
