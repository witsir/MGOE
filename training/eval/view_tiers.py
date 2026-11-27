"""评测推理帧数分档的嵌套抽样 (静态评测 {4, 10, 24} 档，ETH3D 另含 31 档)。

每个单元 (scene / scan / clip) 用 SeedSequence([seed, crc32(key)]) 生成一个视图排列, N 帧档取排列的前 N 个、
再按原顺序排序。同一 seed 下 4 ⊂ 10 ⊂ 24 (ETH3D 再加 31) 自动成立 (等价于先抽最高档、再从中抽次档),
与被测臂无关, stock 与各臂用同一份帧清单。视图数不足 N 时取全部, 并由调用方记录实际帧数。
"""
import zlib

import numpy as np

# 通用静态评测档位；DTU / ScanNet / 旧 ETH3D 协议使用这一组。
TIERS_STATIC = (4, 10, 24)
# ETH3D v2 额外评估 31 帧；不要用它替换 TIERS_STATIC，其他 benchmark 未验证 31 档。
TIERS_ETH3D = (4, 10, 24, 31)


def nested_order(n, seed, key):
    """长度 n 的视图排列, 只由 (seed, key) 决定。"""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(str(key).encode())]))
    return rng.permutation(n)


def nested_subset(n, num_views, seed, key):
    """N 帧档的视图下标 (升序)。num_views ≥ n 时返回全部。"""
    if num_views >= n:
        return list(range(n))
    return sorted(int(i) for i in nested_order(n, seed, key)[:num_views])
