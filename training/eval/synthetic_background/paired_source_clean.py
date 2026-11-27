"""Paired comparisons for the source-clean supported condition.

Reads new and parent ``scores_*.json`` files (common or object-only) and reports
absolute errors plus paired differences.  Intervals resample the 8 seed
clusters, not the 96/64 cases, because geometry/texture/baseline variants share
a seed layout.

Usage:
  python paired_source_clean.py --new output/synthetic_background/v2_source_clean \
      --old output/synthetic_background/v2 \
      --out output/synthetic_background/v2_source_clean/paired_common.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random

CONDITIONS = ("clean", "supported", "unsupported", "sham")
COMPARISONS = (
    ("supported_vs_clean", "supported", "clean"),
    ("supported_vs_unsupported", "supported", "unsupported"),
    ("sham_vs_unsupported", "sham", "unsupported"),
    ("supported_vs_sham", "supported", "sham"),
)
N_BOOT = 2000
RNG_SEED = 20261113


def _seed(case):
    return case.split("/")[0].split("_")[0]


def _mean(xs):
    return float(sum(xs) / len(xs)) if xs else None


def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    pos = q / 100.0 * (len(xs) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(xs) - 1)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def _boot(values_by_seed, rng):
    seeds = list(values_by_seed)
    if not seeds:
        return None
    means = []
    for _ in range(N_BOOT):
        pool = [v for s in (rng.choice(seeds) for _ in seeds)
                for v in values_by_seed[s]]
        means.append(sum(pool) / len(pool))
    return [_pct(means, 2.5), _pct(means, 97.5)]


def _by_seed(rows, fn):
    out = {}
    for row in rows:
        out.setdefault(_seed(row["case"]), []).append(fn(row))
    return out


def summarize_arm(new_rows, old_rows):
    old_by_case = {r["case"]: r for r in old_rows}
    new_by_case = {r["case"]: r for r in new_rows}
    if set(old_by_case) != set(new_by_case):
        raise ValueError("new and old score cases differ")
    rng = random.Random(RNG_SEED)
    out = dict(n_cases=len(new_rows), n_seeds=len({_seed(r["case"]) for r in new_rows}),
               conditions={})
    for c in CONDITIONS:
        vals = [r["scores"][c]["absrel"] for r in new_rows]
        out["conditions"][c] = dict(mean=_mean(vals),
                                    seed_boot_ci=_boot(_by_seed(new_rows, lambda r, c=c: r["scores"][c]["absrel"]), rng))
    out["old_supported"] = dict(
        mean=_mean([r["scores"]["supported"]["absrel"] for r in old_rows]),
        seed_boot_ci=_boot(_by_seed(old_rows, lambda r: r["scores"]["supported"]["absrel"]), rng))
    out["comparisons"] = {}
    for name, a, b in COMPARISONS:
        fn = lambda r, a=a, b=b: r["scores"][a]["absrel"] - r["scores"][b]["absrel"]
        out["comparisons"][name] = dict(
            delta_mean=_mean([fn(r) for r in new_rows]),
            delta_seed_boot_ci=_boot(_by_seed(new_rows, fn), rng))
    delta_new_old = lambda r: r["scores"]["supported"]["absrel"] - old_by_case[r["case"]]["scores"]["supported"]["absrel"]
    out["comparisons"]["supported_vs_old_supported"] = dict(
        delta_mean=_mean([delta_new_old(r) for r in new_rows]),
        delta_seed_boot_ci=_boot(_by_seed(new_rows, delta_new_old), rng))
    # Independent-scale sanity: unchanged conditions must not move.
    for c in ("clean", "unsupported", "sham"):
        diffs = [r["scores"][c]["absrel"] - old_by_case[r["case"]]["scores"][c]["absrel"]
                 for r in new_rows]
        out["comparisons"][f"new_vs_old_{c}_absrel"] = dict(
            delta_mean=_mean(diffs), delta_seed_boot_ci=_boot(_by_seed(new_rows,
                lambda r, c=c: r["scores"][c]["absrel"] - old_by_case[r["case"]]["scores"][c]["absrel"]), rng))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--new", required=True, help="dir with new scores_<arm>.json")
    p.add_argument("--old", required=True, help="dir with parent scores_<arm>.json")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    new_files = {os.path.basename(p)[len("scores_"):-len(".json")]: p
                 for p in glob.glob(os.path.join(a.new, "scores_*.json"))}
    old_files = {os.path.basename(p)[len("scores_"):-len(".json")]: p
                 for p in glob.glob(os.path.join(a.old, "scores_*.json"))}
    arms = sorted(set(new_files) & set(old_files))
    if not arms:
        raise SystemExit("no overlapping arms")
    result = {}
    for arm in arms:
        new = json.load(open(new_files[arm]))["rows"]
        old = json.load(open(old_files[arm]))["rows"]
        result[arm] = summarize_arm(new, old)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    json.dump(result, open(tmp, "w"), indent=2, sort_keys=True)
    os.replace(tmp, a.out)
    print(f"written {a.out} ({len(result)} arms)")


if __name__ == "__main__":
    main()
