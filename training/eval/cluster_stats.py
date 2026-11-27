"""配对统计的唯一实现: 中位数差 + 按簇（源序列/视频）成组重采样的 bootstrap 95% CI。

结果报告（training/eval/tum/tum_raw_pose.py compare）与机读台账（training/scripts/eval_evidence.py）
都从这里导入，避免两处 CI 口径再次不一致（review 2026-11-05）。seed 与重采样次数保持原台账实现
（default_rng(0), 5000 次；簇内片段保持相关性，整簇重采样）。
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

BOOT_N = 5000
BOOT_SEED = 0


def paired_stats(ua: dict, ub: dict, higher_better: bool, cluster) -> dict | None:
    """ua/ub: {unit: value}。Δ = ua − ub，higher_better=False 时负值表示前者更好（保持调用方语义）。

    cluster=None 时逐单元重采样；否则按 cluster(unit) 分组，整组重采样（同序列片段相关）。
    """
    keys = sorted(k for k in ua if k in ub)
    if not keys:
        return None
    d = np.array([ua[k] - ub[k] for k in keys]) * (-1.0 if higher_better else 1.0)
    rng = np.random.default_rng(BOOT_SEED)
    if cluster is None:
        idx = rng.integers(0, len(d), (BOOT_N, len(d)))
        boot = np.median(d[idx], axis=1)
    else:
        groups = defaultdict(list)
        for k, x in zip(keys, d):
            groups[cluster(k)].append(x)
        g = [np.array(v) for v in groups.values()]
        boot = np.array([np.median(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]))
                         for _ in range(BOOT_N)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n=len(d), median_delta=float(np.median(d)), ci95=[float(lo), float(hi)],
                first_better=int((d < 0).sum()), second_better=int((d > 0).sum()))
