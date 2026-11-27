"""Link attention/feature statistics to Bonn v2 geometry outcomes.

Reads only existing per-video metrics and Stage 2 JSONs.  Pairwise and factorial
intervals resample videos, not patches or heads.
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(REPO / "training"),
                str(REPO / "training" / "eval"), str(HERE)]

from common import BONN_RESULTS, OUT_ROOT, ensure_out, read_json, write_csv, write_json
from cluster_stats import paired_stats

ARM_FILES = {"A1": "A1", "A2": "A2", "A5": "A5ab", "A2b": "A2b"}
MODES = ("raw", "masked", "masked_box")
METRICS = (
    "R.abs_rel", "R_hidden.abs_rel", "R.delta_1_25",
    "R_box.abs_rel", "R_box_hidden.abs_rel", "R_box.delta_1_25",
    "leakage.fg_residual_rate", "leakage.signed_m",
    "control.abs_rel", "pose.ate_m", "pose.rpe_t_m", "pose.rpe_r_deg",
)
ATT_METRICS = (
    "masked_key_mass", "visible_key_mass", "cross_frame_mass",
    "cross_visible_mass", "attention_entropy", "effective_key_count",
)
QUERY_CATS = ("masked", "visible", "partial")


def _get(d, path):
    for p in path.split("."):
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return float(d) if isinstance(d, (int, float)) and math.isfinite(float(d)) else None


def load_results(tier: int):
    out = {}
    for arm, stem in ARM_FILES.items():
        p = BONN_RESULTS / f"n{tier}" / f"{stem}.json"
        if not p.exists():
            out[arm] = None
            continue
        d = read_json(p)
        meta = d.get("meta", {})
        if meta.get("benchmark") != "bonn_dynamic_v2" or int(meta.get("tier", -1)) != tier:
            raise ValueError(f"{p}: unexpected benchmark/tier")
        out[arm] = d
    return out


def common_videos(results, mode):
    keys = None
    for arm, d in results.items():
        if d is None:
            continue
        k = {v for v, rec in d.get("per_video", {}).items()
             if rec.get("group") == "dynamic" and mode in rec.get("modes", {})}
        keys = k if keys is None else keys & k
    return sorted(keys or [])


def per_metric(results, mode, metric):
    out = {}
    for arm, d in results.items():
        if d is None:
            continue
        vals = {}
        for seq, rec in d.get("per_video", {}).items():
            if rec.get("group") != "dynamic" or mode not in rec.get("modes", {}):
                continue
            x = _get(rec["modes"][mode], metric)
            if x is not None:
                vals[seq] = x
        out[arm] = vals
    return out


def paired_deltas(results, mode):
    per = {m: per_metric(results, mode, m) for m in METRICS}
    out = {}
    pairs = (("A2", "A1"), ("A5", "A1"), ("A2b", "A1"), ("A2b", "A2"), ("A2b", "A5"))
    for m in METRICS:
        out[m] = {}
        for a, b in pairs:
            if a not in per[m] or b not in per[m]:
                continue
            st = paired_stats(per[m][a], per[m][b], higher_better=False, cluster=None)
            if st:
                out[m][f"{a}-{b}"] = st
    return out


def factorial(results, mode):
    if results.get("A2b") is None:
        return {"available": False, "reason": "A2b Bonn v2 result missing"}
    per = {m: per_metric(results, mode, m) for m in METRICS}
    out = {}
    for m in METRICS:
        need = ("A1", "A2", "A5", "A2b")
        if any(not per[m].get(a) for a in need):
            continue
        keys = sorted(set.intersection(*(set(per[m][a]) for a in need)))
        e_film = {k: per[m]["A2"][k] - per[m]["A1"][k] for k in keys}
        e_bias = {k: per[m]["A5"][k] - per[m]["A1"][k] for k in keys}
        e_int = {k: per[m]["A2b"][k] - per[m]["A2"][k] - per[m]["A5"][k] + per[m]["A1"][k]
                 for k in keys}
        # paired_stats expects two aligned dicts; use a zero baseline for a one-sample median CI.
        out[m] = {
            "n": len(keys),
            "E_FiLM": paired_stats(e_film, {k: 0.0 for k in keys}, False, None),
            "E_Bias": paired_stats(e_bias, {k: 0.0 for k in keys}, False, None),
            "E_Interaction": paired_stats(e_int, {k: 0.0 for k in keys}, False, None),
        }
    return {"available": True, "metrics": out}


def _load_att(arm, seq, tier, in_root):
    p = in_root / "stage2" / "attention" / arm / f"{seq}.json"
    if not p.exists():
        return None
    d = read_json(p)
    return d if int(d.get("tier", -1)) == int(tier) else None


def attention_scalar(doc, metric, cat):
    """Average a global-attention metric over layers/heads for a query category."""
    vals = []
    x = doc.get("attention", {}).get("global", {}).get(metric, {}).get(cat, {})
    for layer in x.values():
        vals.extend(layer.get("mean", []))
    return float(np.mean(vals)) if vals else None


def attention_link(results, tier, mode, in_root):
    out = {}
    for arm in ("A1", "A2", "A5", "A2b"):
        if results.get(arm) is None:
            continue
        for metric in ATT_METRICS:
            for cat in QUERY_CATS:
                xs, ys, seqs = [], [], []
                for seq, rec in results[arm].get("per_video", {}).items():
                    if rec.get("group") != "dynamic" or mode not in rec.get("modes", {}):
                        continue
                    doc = _load_att(arm, seq, tier, in_root)
                    if doc is None:
                        continue
                    x = attention_scalar(doc, metric, cat)
                    y = _get(rec["modes"][mode], "R.abs_rel")
                    if x is None or y is None:
                        continue
                    xs.append(x); ys.append(y); seqs.append(seq)
                if len(xs) < 5:
                    continue
                from scipy.stats import spearmanr
                rho, p = spearmanr(xs, ys)
                key = f"{arm}/{metric}/{cat}/{mode}"
                out[key] = dict(n=len(xs), rho=float(rho), p=float(p),
                                x_mean=float(np.mean(xs)), y_mean=float(np.mean(ys)))
    # Benjamini-Hochberg over the exploratory correlation family.
    if out:
        keys = list(out)
        ps = np.array([out[k]["p"] for k in keys])
        order = np.argsort(ps)
        q = np.empty_like(ps)
        prev = 1.0
        for rank in range(len(ps) - 1, -1, -1):
            i = order[rank]
            val = ps[i] * len(ps) / (rank + 1)
            prev = min(prev, val)
            q[i] = prev
        for k, qv in zip(keys, q):
            out[k]["q_bh"] = float(qv)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, default=10)
    ap.add_argument("--in-dir", default=str(OUT_ROOT))
    ap.add_argument("--out-dir", default=str(OUT_ROOT.with_name(OUT_ROOT.name + "_repaired")))
    args = ap.parse_args()
    out = ensure_out(args.out_dir)
    in_root = Path(args.in_dir)
    results = load_results(args.tier)
    payload = dict(version="a2_a5_v1", tier=args.tier,
                   availability={a: results[a] is not None for a in ARM_FILES},
                   common_dynamic={m: common_videos(results, m) for m in MODES},
                   paired={m: paired_deltas(results, m) for m in MODES},
                   factorial={m: factorial(results, m) for m in MODES},
                   attention_link={m: (attention_link(results, args.tier, m, in_root)
                                       if int(args.tier) == 10 else {}) for m in MODES},
                   attention_link_note=("attention was collected only at n10; n16/n24 links are intentionally empty"
                                        if int(args.tier) != 10 else "same-tier n10 attention link"),
                   notes=[
                       "Pairwise and factorial intervals resample videos; patches/heads are not independent.",
                       "Attention links are exploratory correlations, not causal effects.",
                       "A2b needs the Bonn v2 three-tier run to complete the factorial cells.",
                   ])
    write_json(out / "stage2" / "geometry_link" / f"bonn_n{args.tier}.json", payload)
    rows = []
    for mode in MODES:
        for metric, pairs in payload["paired"][mode].items():
            for pair, st in pairs.items():
                rows.append(dict(mode=mode, metric=metric, comparison=pair, n=st["n"],
                                 median_delta=st["median_delta"],
                                 ci_lo=st["ci95"][0], ci_hi=st["ci95"][1]))
    write_csv(out / "stage2" / "geometry_link" / f"bonn_n{args.tier}_paired.csv", rows)
    print(f"[geometry-link] {out / 'stage2' / 'geometry_link'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
