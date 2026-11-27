"""合成背景观测配对诊断的汇总 (2026-10-29 首轮 9 臂)。

读取 score.py 的逐案例输出, 按规格汇总并写 JSON 报告 (纯标准库, 数据量小, 可直接在登录节点跑):
  - 绝对 AbsRel: clean / supported / unsupported / sham × texture × baseline (同一 split 内 24 案例取均值)
  - support_effect (unsupported − supported) 与 sham_adjusted_effect (unsupported − sham) 同口径
  - 几何深度响应: empty→object / empty→object_large 的 delta_relative_error / delta_mae_m / direction_accuracy
    × condition × texture × baseline (8 案例取均值)
  - 区间估计以 seed 为重采样单元 (bootstrap, 1000 次, 2.5–97.5 分位); 不宣称显著性

用法 (training/ 下):
  python3 eval/synthetic_background/aggregate_report.py --scores output/synthetic_background/scores_<tag>.json ...
  python3 eval/synthetic_background/aggregate_report.py --dir output/synthetic_background --out output/synthetic_background/report_round1.json
"""
import argparse
import glob
import json
import os
import random
import statistics

CONDITIONS = ("clean", "supported", "unsupported", "sham")
TEXTURES = ("textured", "low")
BASELINES = ("narrow", "wide")


def _split(case):
    """'seed000_low_narrow/empty' -> ('low', 'narrow', 'empty')"""
    block, geom = case.split("/")
    parts = block.split("_")
    return parts[1], parts[2], geom


def _mean(v):
    return float(statistics.mean(v)) if len(v) else None


def _percentile(vals, q):
    vals = sorted(vals)
    if not vals:
        return None
    if len(vals) == 1:
        return float(vals[0])
    pos = q / 100.0 * (len(vals) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(vals) - 1)
    return float(vals[lo] + (vals[hi] - vals[lo]) * (pos - lo))


def _boot_seed(vals_by_seed, rng):
    """vals_by_seed: 各 seed 的取值列表 (seed 为单元); 重采样 seed 得均值的分位区间。"""
    if not vals_by_seed:
        return None
    seeds = list(vals_by_seed)
    means = []
    for _ in range(1000):
        pool = [v for s in (rng.choice(seeds) for _ in seeds) for v in vals_by_seed[s]]
        means.append(sum(pool) / len(pool))
    return [_percentile(means, 2.5), _percentile(means, 97.5)]


def aggregate(scores):
    """scores: score.py 输出 dict。返回 {texture}/{baseline} 分层的汇总。"""
    rng = random.Random(20261029)
    rows = scores["rows"]
    out = {}
    for tex in TEXTURES:
        for base in BASELINES:
            sel = [r for r in rows if _split(r["case"])[:2] == (tex, base)]
            key = f"{tex}/{base}"
            d = {}
            # 绝对 AbsRel 与效应量: 按 seed 分组做重采样
            for cond in CONDITIONS:
                by_seed = {}
                for r in sel:
                    seed = r["case"].split("/")[0].split("_")[0]
                    by_seed.setdefault(seed, []).append(r["scores"][cond]["absrel"])
                d[cond] = dict(mean=_mean([v for vs in by_seed.values() for v in vs]),
                               seed_boot_ci=_boot_seed(by_seed, rng),
                               n_cases=len(sel))
            for eff in ("support_effect", "sham_adjusted_effect"):
                by_seed = {}
                for r in sel:
                    seed = r["case"].split("/")[0].split("_")[0]
                    by_seed.setdefault(seed, []).append(r[eff])
                d[eff] = dict(mean=_mean([v for vs in by_seed.values() for v in vs]),
                              seed_boot_ci=_boot_seed(by_seed, rng))
            # 几何深度响应: variant = object / object_large, 按 condition 分层
            d["geometry_response"] = {}
            geos = [g for g in scores["geometry_response"]
                    if _split(g["block"] + "/empty")[:2] == (tex, base)]
            for cond in CONDITIONS:
                for var in ("object", "object_large"):
                    selg = [g for g in geos if g["variant"] == var and g["condition"] == cond]
                    if not selg:
                        continue
                    d["geometry_response"][f"{cond}/{var}"] = dict(
                        delta_relative_error=_mean([g["delta_relative_error"] for g in selg]),
                        delta_mae_m=_mean([g["delta_mae_m"] for g in selg]),
                        direction_accuracy=_mean([g["direction_accuracy"] for g in selg]),
                        n=len(selg))
            out[key] = d
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="*", default=[], help="scores_<tag>.json 列表")
    ap.add_argument("--dir", default=None, help="scores_<tag>.json 所在目录 (读取全部)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(a.scores or glob.glob(os.path.join(a.dir, "scores_*.json")))
    assert files, "没有找到 scores_*.json"
    report = {}
    for f in files:
        tag = os.path.basename(f)[len("scores_"):-len(".json")]
        report[tag] = aggregate(json.load(open(f)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(report, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(f"written {a.out} ({len(report)} tags)")


if __name__ == "__main__":
    main()
