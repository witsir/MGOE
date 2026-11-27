"""帧清单: 均匀采样与显式帧校验 (stdlib/numpy only, 供 torch-free 的 prepare 复用)。

训练时 img_nums: [2, 24] (training/config/default_dataset.yaml), 24 是模型见过的帧数上限。
"""

import numpy as np

TRAINED_MAX_FRAMES = 24


def select_frames(n_src: int, num_frames: int, frame_range=None) -> list:
    """在 [lo, hi] 内均匀取 num_frames 帧 (含端点)。frame_range=(lo, hi), None = 全序列。"""
    lo, hi = (0, n_src - 1) if frame_range is None else frame_range
    lo = max(0, min(int(lo), n_src - 1))
    hi = max(lo, min(int(hi) if hi is not None else n_src - 1, n_src - 1))
    n = max(1, min(int(num_frames), hi - lo + 1))
    if n < num_frames:
        print(f"[seq] 范围 [{lo},{hi}] 只有 {hi - lo + 1} 帧, num_frames 从 "
              f"{num_frames} 降到 {n}")
    if n > TRAINED_MAX_FRAMES:
        print(f"[seq] warn: {n} 帧超出训练 img_nums 上限 {TRAINED_MAX_FRAMES}, "
              "出了训练分布, 结果仅供参考")
    return np.linspace(lo, hi, n).round().astype(int).tolist()


def validate_explicit_frames(frame_ids, n_src: int, name: str = "") -> list:
    """校验显式帧下标: 非空、无重复、按升序。返回 int list。

    升序是硬性要求: 后续四条件比较用 (frame, pixel) 对应关系, 帧顺序不一致会让
    逐像素对齐静默错位。
    """
    ids = [int(i) for i in frame_ids]
    assert ids, f"{name}: frame_ids 为空"
    assert len(set(ids)) == len(ids), f"{name}: frame_ids 有重复 {ids}"
    bad = [i for i in ids if i < 0 or i >= n_src]
    assert not bad, f"{name}: frame_ids 越界 {bad} (共 {n_src} 帧)"
    assert ids == sorted(ids), f"{name}: frame_ids 必须按升序给出, 收到 {ids}"
    return ids
