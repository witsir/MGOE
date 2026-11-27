"""Aggregate external-baseline metrics and pre-declared paired comparisons.

The unit of pairing is the frozen sample (Bonn: one input set per video; TUM: one
24-frame window).  Bonn absolute summaries separate dynamic/static groups; native pose pairs pool both; TUM motion main uses
source-sequence-equal medians and its two static-reference sequences are separate.
All comparisons are computed for every available OCCAM arm, not selected after seeing
the result.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (METHOD_LABELS, METHODS, OUTPUT_ROOT, PROTOCOL_VERSION, REPO,
                    SHARED_ROOT, read_json, write_json_atomic)

sys.path.insert(0, os.path.join(REPO, "training", "eval"))
sys.path.insert(0, os.path.join(REPO, "training", "eval", "tum"))
from cluster_stats import paired_stats  # noqa: E402
import tum_io  # noqa: E402

BONN_ROOT = os.path.join(REPO, "output", "bonn", "v2", "results")
TUM_ROOT = os.path.join(REPO, "output", "tum", "raw_pose", "v1", "48fcf0ca39c2")
ARMS = ("stock", "A0ft", "A1", "A2", "A2geo", "A3nb", "A3nbl05", "A5ab", "A5abgeo")
METRICS = ("ate_m", "rpe_t_m", "rpe_r_deg")
FIXED_METRICS = ("ate_m", "rpe_t_m", "rpe_r_deg")


def _median(xs):
    xs = [float(x) for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else None


def _mean(xs):
    xs = [float(x) for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else None


def _get(d, path):
    for p in path.split("."):
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def _load_ext(dataset: str, tier: int, method: str, run_id: str, man: dict, input_digest: str) -> dict:
    run_dir = os.path.join(OUTPUT_ROOT, PROTOCOL_VERSION, dataset, input_digest, method, run_id)
    run_path = os.path.join(run_dir, "run.json")
    if not os.path.exists(run_path):
        raise FileNotFoundError(run_path)
    run = read_json(run_path)
    by_sid = {s["sid"]: s for s in man["samples"]
              if s["dataset"] == dataset and s["tier"] == tier}
    per = {}
    failed = {}
    for sid, s in by_sid.items():
        mp = os.path.join(run_dir, "samples", sid, "metrics.json")
        if not os.path.exists(mp):
            failed[s["sample_id"]] = "missing metrics.json"
            continue
        m = read_json(mp)
        if m.get("meta", {}).get("run_base") != run["meta"]["base"]:
            failed[s["sample_id"]] = "identity mismatch"
            continue
        per[s["sample_id"]] = dict(pose=m["pose"], pose_fixed10=m.get("pose_fixed10"),
                                   group=s["group"], seq=s["seq"], n_frames=s["n_frames"])
    return dict(per=per, failed=failed, run=run, n_expected=len(by_sid))


def _load_occam(dataset: str, tier: int, arm: str) -> dict:
    if dataset == "bonn":
        p = os.path.join(BONN_ROOT, f"n{tier}", f"{arm}.json")
        if not os.path.exists(p):
            return {}
        d = read_json(p)
        out = {}
        for seq, v in d.get("per_video", {}).items():
            raw = v.get("modes", {}).get("raw")
            if raw:
                out[seq] = dict(pose=raw.get("pose"), pose_fixed10=raw.get("pose_fixed10"),
                                group=v.get("group"))
        return out
    p = os.path.join(TUM_ROOT, arm, "results.json")
    if not os.path.exists(p):
        return {}
    d = read_json(p)
    out = {}
    for sid, v in d.get("per_sample", {}).items():
        out[sid] = dict(pose=v, pose_fixed10=None,
                        group="static" if sid.split("#")[0] in tum_io.STATIC_REF else "dynamic")
    return out


def _summary_units(per: dict, units, metrics, prefix: str) -> dict:
    out = {}
    for m in metrics:
        vals = [_get(per[u].get(prefix) or {}, m) for u in units if u in per]
        out[m] = dict(median=_median(vals), mean=_mean(vals),
                      n=sum(x is not None and np.isfinite(x) for x in vals))
    return out


def _tum_seq_equal(per: dict, units, metrics, prefix: str) -> dict:
    by_seq = defaultdict(list)
    for u in units:
        by_seq[u.split("#")[0]].append(u)
    out = {}
    for m in metrics:
        meds = []
        for ks in by_seq.values():
            vals = [_get(per[u].get(prefix) or {}, m) for u in ks if u in per]
            mx = _median(vals)
            if mx is not None:
                meds.append(mx)
        out[m] = dict(median=_median(meds), mean=_mean(meds), n_seqs=len(meds))
    return out


def _summaries(per: dict, dataset: str, units, metrics, prefix: str) -> dict:
    if dataset == "tum":
        motion = [u for u in units if u.split("#")[0] not in tum_io.STATIC_REF]
        static = [u for u in units if u.split("#")[0] in tum_io.STATIC_REF]
        return dict(motion_main=_tum_seq_equal(per, motion, metrics, prefix),
                    static_ref=_tum_seq_equal(per, static, metrics, prefix),
                    motion_pool=_summary_units(per, motion, metrics, prefix),
                    static_pool=_summary_units(per, static, metrics, prefix),
                    n_motion_units=len(motion), n_static_units=len(static))
    dyn = [u for u in units if per.get(u, {}).get("group") == "dynamic"]
    static = [u for u in units if per.get(u, {}).get("group") == "static"]
    return dict(dynamic=_summary_units(per, dyn, metrics, prefix),
                static=_summary_units(per, static, metrics, prefix),
                n_dynamic=len(dyn), n_static=len(static))


def _pair(ext: dict, arms: dict, dataset: str, prefix: str) -> dict:
    cluster = (lambda k: k.split("#")[0]) if dataset == "tum" else None
    out = {}
    for arm, ref in arms.items():
        if not ref:
            continue
        for m in METRICS:
            ua = {u: _get(ext[u].get(prefix) or {}, m) for u in ext}
            ub = {u: _get(ref[u].get(prefix) or {}, m) for u in ref}
            ua = {k: v for k, v in ua.items() if v is not None and np.isfinite(v)}
            ub = {k: v for k, v in ub.items() if v is not None and np.isfinite(v)}
            st = paired_stats(ua, ub, higher_better=False, cluster=cluster)
            if st is not None:
                out.setdefault(arm, {})[m] = st
    return out


def build(dataset: str, tier: int, input_digest: str, run_id: str) -> dict:
    man = read_json(os.path.join(SHARED_ROOT, input_digest, "input_manifest.json"))
    units_all = [s["sample_id"] for s in man["samples"]
                 if s["dataset"] == dataset and s["tier"] == tier]
    result = dict(protocol=PROTOCOL_VERSION, dataset=dataset, tier=tier,
                  input_digest=input_digest, run_id=run_id,
                  n_expected=len(units_all), methods={}, occam={})
    for arm in ARMS:
        ref = _load_occam(dataset, tier, arm)
        if ref:
            result["occam"][arm] = dict(per=ref)

    loaded = {}
    for method in METHODS:
        try:
            ext = _load_ext(dataset, tier, method, run_id, man, input_digest)
        except FileNotFoundError:
            result["methods"][method] = dict(status="missing_run")
            continue
        per = ext["per"]
        # Pairing units must match OCCAM keys: Bonn uses the video seq, TUM uses the
        # manifest sample id without the "tum/" export prefix.
        per_units = {rec["seq"] if dataset == "bonn" else sid[len("tum/"):]: rec
                     for sid, rec in per.items()}
        loaded[method] = (ext, per, per_units)

    # Main table uses one common valid set.  The stock result is the anchor; when it
    # is missing, use the intersection of the external methods that did run.
    stock = set(result["occam"].get("stock", {}).get("per", {}))
    sets = [stock] if stock else []
    sets += [set(v[2]) for v in loaded.values() if v[2]]
    common = set.intersection(*sets) if sets else set()
    result["common_units"] = sorted(common)
    result["n_common"] = len(common)
    for arm, rec in result["occam"].items():
        units = [u for u in common if u in rec["per"]]
        rec["summary"] = dict(
            pose=_summaries(rec["per"], dataset, units, METRICS, "pose"),
            pose_fixed10=_summaries(rec["per"], dataset, units, FIXED_METRICS,
                                    "pose_fixed10"))
        rec["n_common"] = len(units)

    for method, (ext, per, per_units) in loaded.items():
        units = [u for u in common if u in per_units]
        rec = dict(
            status="ok" if per else "no_metrics",
            label=METHOD_LABELS[method],
            n_expected=ext["n_expected"], n_ok=len(per), n_fail=len(ext["failed"]),
            n_common=len(units), common_units=units,
            failures=ext["failed"], per=per,
            summary=dict(pose=_summaries(per_units, dataset, units, METRICS, "pose"),
                         pose_fixed10=_summaries(per_units, dataset, units,
                                                 FIXED_METRICS, "pose_fixed10")),
            paired=_pair(per_units, {a: r["per"] for a, r in result["occam"].items()},
                         dataset, "pose"),
            paired_fixed10=_pair(per_units, {a: r["per"] for a, r in result["occam"].items()},
                                 dataset, "pose_fixed10"),
        )
        result["methods"][method] = rec
    return result


def _fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def absolute_table(result, group, prefix="pose"):
    """One dataset, tier, population and metric per comparison."""
    rows = []
    for name in (*ARMS, *METHODS):
        rec = result["occam"].get(name) or result["methods"].get(name)
        if not rec or "summary" not in rec:
            continue
        summary = rec["summary"][prefix]
        stats = summary[group]
        count = stats["ate_m"].get("n", stats["ate_m"].get("n_seqs"))
        mode = "前馈" if name in ARMS or name == "more_fa" else "GO"
        rows.append((rec.get("label", name), mode, count, [stats[m]["median"] for m in METRICS]))
    minima = [min((r[3][i] for r in rows if r[3][i] is not None), default=None) for i in range(3)]
    lines = ["| 方法 | 推理 | 视频/源序列数 | ATE (m) ↓ | RPE_t (m) ↓ | RPE_r (°) ↓ |",
             "|---|---|---:|---:|---:|---:|"]
    for label, mode, n, values in rows:
        cells = []
        for i, v in enumerate(values):
            cell = _fmt(v, 3 if i == 2 else 4)
            cells.append(f"**{cell}**" if v is not None and v == minima[i] else cell)
        lines.append(f"| {label} | {mode} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_markdown(result: dict) -> str:
    ds, tier = result["dataset"], result["tier"]
    main, ref = ("dynamic", "static") if ds == "bonn" else ("motion_main", "static_ref")
    lines = [f"## {'Bonn' if ds == 'bonn' else 'TUM'} n{tier}", "",
             "动态主表：", "", absolute_table(result, main), "",
             "静态参照：", "", absolute_table(result, ref), ""]
    if ds == "bonn":
        fixed = absolute_table(result, main, "pose_fixed10")
        same = all(r["summary"]["pose"]["dynamic"] == r["summary"]["pose_fixed10"]["dynamic"]
                   for r in (*result["occam"].values(), *result["methods"].values()) if "summary" in r)
        if tier == 10 and same:
            lines += ["本档原生与共同 10 帧的动态汇总相同，见上表。", ""]
        else:
            lines += ["共同 10 帧（同一次预测，动态组）：", "", fixed, ""]
    lines.append("全样本配对（含静态参照；Δ = 外部 − OCCAM；负值表示外部更低；95% bootstrap CI）：")
    lines.append("")
    lines.append("| 外部方法 | 对照 | metric | Δ 中位 | 95% CI | n | 外部更好/OCCAM 更好 |")
    lines.append("|---|---|---|---:|---|---:|---:|")
    for method, rec in result["methods"].items():
        if rec.get("status") != "ok":
            continue
        for arm, metrics in rec["paired"].items():
            for m, st in metrics.items():
                lo, hi = st["ci95"]
                lines.append(f"| {rec['label']} | {arm} | {m} | {st['median_delta']:+.4f} | "
                             f"[{lo:+.4f}, {hi:+.4f}] | {st['n']} | "
                             f"{st['first_better']}/{st['second_better']} |")
    if ds == "bonn":
        lines.append("")
        lines.append("`pose_fixed10` 配对比较：")
        lines.append("")
        lines.append("| 外部方法 | 对照 | metric | Δ 中位 | 95% CI | n | 外部更好/OCCAM 更好 |")
        lines.append("|---|---|---|---:|---|---:|---:|")
        for method, rec in result["methods"].items():
            if rec.get("status") != "ok":
                continue
            for arm, metrics in rec.get("paired_fixed10", {}).items():
                for m, st in metrics.items():
                    lo, hi = st["ci95"]
                    lines.append(f"| {rec['label']} | {arm} | {m} | {st['median_delta']:+.4f} | "
                                 f"[{lo:+.4f}, {hi:+.4f}] | {st['n']} | "
                                 f"{st['first_better']}/{st['second_better']} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-digest", required=True)
    ap.add_argument("--dataset", required=True, choices=("bonn", "tum"))
    ap.add_argument("--tier", type=int, required=True)
    ap.add_argument("--run-id", default="raw_v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--markdown", default=None)
    args = ap.parse_args()
    result = build(args.dataset, args.tier, args.input_digest, args.run_id)
    write_json_atomic(args.out, result)
    if args.markdown:
        os.makedirs(os.path.dirname(os.path.abspath(args.markdown)), exist_ok=True)
        with open(args.markdown, "w") as f:
            f.write(render_markdown(result) + "\n")
    print(f"[report] {args.dataset} n{args.tier} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
