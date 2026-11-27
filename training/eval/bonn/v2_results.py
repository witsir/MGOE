"""Bonn v2 结果身份与共同视频集合; `bonn_dynamic.compare*` 与 `eval_evidence.py` 共用。

受控配对的前提是协议、档位、选帧 digest、mask 版本、实际帧列表与缓存内容哈希一致。
缺任一项就拒绝配对, 不用视频名相同来推断可比性; 共同视频集合也按同一规则筛选。
"""

from __future__ import annotations

import math

import numpy as np

BENCHMARK = "bonn_dynamic_v2"
TIERS = (10, 16, 24)
META_KEYS = ("protocol", "tier", "selection_digest", "mask_version")


def _get(d, path):
    for part in path.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return float(d) if isinstance(d, (int, float)) and not (isinstance(d, float) and math.isnan(d)) else None


def meta_error(meta) -> str | None:
    if not isinstance(meta, dict):
        return "缺少 meta"
    if meta.get("benchmark") != BENCHMARK:
        return f"benchmark 不是 {BENCHMARK}"
    for k in META_KEYS:
        if meta.get(k) in (None, ""):
            return f"缺少 meta.{k}"
    try:
        tier = int(meta["tier"])
    except (TypeError, ValueError):
        return f"meta.tier 非法: {meta.get('tier')!r}"
    if tier not in TIERS:
        return f"meta.tier 不在 {TIERS}: {tier}"
    return None


def video_identity(v: dict) -> dict:
    return dict(frames=[int(x) for x in v.get("frames", [])],
                cache_key=v.get("cache_key"),
                cache_hash=v.get("cache_hash"))


def video_identity_error(va: dict, vb: dict) -> str | None:
    if va.get("group") != vb.get("group"):
        return "视频分组不同"
    ia, ib = video_identity(va), video_identity(vb)
    if not ia["frames"] or not ib["frames"]:
        return "缺少实际帧列表"
    if ia["frames"] != ib["frames"]:
        return "实际帧列表不同"
    if not ia["cache_hash"] or not ib["cache_hash"]:
        return "缺少缓存内容哈希"
    if ia["cache_hash"] != ib["cache_hash"]:
        return "缓存内容哈希不同"
    if not ia["cache_key"] or not ib["cache_key"]:
        return "缺少缓存 key"
    if ia["cache_key"] != ib["cache_key"]:
        return "缓存 key 不同"
    return None


def pair_error(a: dict, b: dict) -> str | None:
    ea, eb = meta_error(a.get("meta")), meta_error(b.get("meta"))
    if ea or eb:
        return ea or eb
    ma, mb = a["meta"], b["meta"]
    for k in META_KEYS:
        if ma[k] != mb[k]:
            return f"meta.{k} 不同: {ma[k]!r} vs {mb[k]!r}"
    return None


def paired_video_keys(a: dict, b: dict):
    """返回 (共同且身份一致的视频 key, 错误)。任一共同视频身份不一致即拒绝整对。"""
    err = pair_error(a, b)
    if err:
        return [], err
    keys = sorted(set(a.get("per_video", {})) & set(b.get("per_video", {})))
    for k in keys:
        e = video_identity_error(a["per_video"][k], b["per_video"][k])
        if e:
            return [], f"{k}: {e}"
    return keys, None


def common_video_keys(results_by_tier: dict):
    """同一 checkpoint 的 10/16/24 结果 → 三档都有且身份一致的视频。

    返回 (common_keys, rejected {key: reason}, error)。共同比较只使用 common_keys;
    rejected 中的视频不参与任何跨档统计。
    """
    missing = [t for t in TIERS if t not in results_by_tier]
    if missing:
        return [], {}, f"缺少档位结果: {missing}"
    for t in TIERS:
        e = meta_error(results_by_tier[t].get("meta"))
        if e:
            return [], {}, f"n{t}: {e}"
        if int(results_by_tier[t]["meta"]["tier"]) != t:
            return [], {}, f"n{t} 结果实际声明为档位 {results_by_tier[t]['meta']['tier']}"
    ref = results_by_tier[TIERS[0]]["meta"]
    for t in TIERS[1:]:
        m = results_by_tier[t]["meta"]
        for k in ("protocol", "selection_digest", "mask_version", "ckpt", "ablation"):
            if ref.get(k) != m.get(k):
                return [], {}, f"档位 n{t} 的 meta.{k} 与 n{TIERS[0]} 不同: {m.get(k)!r} vs {ref.get(k)!r}"
    keys = set(results_by_tier[TIERS[0]].get("per_video", {}))
    for t in TIERS[1:]:
        keys &= set(results_by_tier[t].get("per_video", {}))
    common, rejected = [], {}
    for k in sorted(keys):
        vs = {t: results_by_tier[t]["per_video"][k] for t in TIERS}
        if len({v.get("group") for v in vs.values()}) != 1:
            rejected[k] = "各档视频分组不同"
            continue
        ids = {t: video_identity(vs[t]) for t in TIERS}
        hashes = {v["cache_hash"] for v in ids.values()}
        keys_ = {v["cache_key"] for v in ids.values()}
        if None in hashes or "" in hashes:
            rejected[k] = "缺少缓存内容哈希"
            continue
        if len(hashes) != 1:
            rejected[k] = "各档缓存内容哈希不同"
            continue
        if None in keys_ or "" in keys_:
            rejected[k] = "缺少缓存 key"
            continue
        if len(keys_) != 1:
            rejected[k] = "各档缓存 key 不同"
            continue
        s = {t: set(ids[t]["frames"]) for t in TIERS}
        if not (s[10] <= s[16] <= s[24]):
            rejected[k] = "三档实际帧列表不是 10 ⊂ 16 ⊂ 24"
            continue
        if any(len(ids[t]["frames"]) != t for t in TIERS):
            rejected[k] = "档位帧数与档位不符"
            continue
        common.append(k)
    return common, rejected, None


def metric_values(result: dict, keys, mode: str, metric: str, group: str = "dynamic") -> dict:
    """共同 key 中该指标的有效值; 缺指标/空值/非有限不计入, 不做零填充。"""
    out = {}
    for k in keys:
        v = result.get("per_video", {}).get(k)
        if v is None or (group and v.get("group") != group):
            continue
        if mode not in v.get("modes", {}):
            continue
        x = _get(v["modes"][mode], metric)
        if x is not None and math.isfinite(x):
            out[k] = x
    return out


def median_or_none(values) -> float | None:
    vals = list(values.values()) if isinstance(values, dict) else list(values)
    return float(np.median(vals)) if vals else None
