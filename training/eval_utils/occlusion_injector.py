"""确定性遮挡注入 (stress eval 专用, 独立于随机训练路径 OcclusionAugmentor)。

上一轮评估协议「鲁棒性指标·确定性独立路径」（文档已删除，见 Git 历史）: 标准测试集叠加固定档 (10/30/50%) 合成遮挡,
用 generate_occlusion_mask_with_metric(coverage_options=[r], seed=固定) 注入, seed 从
(sample, frame, r) 派生 ⇒ 同一 sample 同一档 r 的 mask 在任何模型、任何运行间比特级一致,
使 baseline vs 增强模型的退化曲线可直接对比。mean-fill 语义与训练路径 (augmentation.py) 对齐。
"""
from typing import Sequence, Tuple

import torch

from data.occlusion.occlusion_mask_generate import generate_occlusion_mask_with_metric

# 与 default_dataset.yaml augs.occlusion.mean_fill 对齐 (ImageNet 均值, [0,1] 空间)
MEAN_FILL_DEFAULT: Tuple[float, float, float] = (0.485, 0.456, 0.406)


def deterministic_seed(
    sample_idx: int, frame_idx: int, coverage: float, base_seed: int = 0
) -> int:
    """从 (sample, frame, r) 派生稳定 seed, 不依赖任何全局 RNG 状态。

    coverage 量化到千分位进 seed, 使不同档 r 得到不同 mask; 结果落在 [0, 2**31)。
    """
    cov_key = int(round(coverage * 1000))
    raw = (
        base_seed * 1_000_003
        + sample_idx * 10_007
        + frame_idx * 101
        + cov_key
    )
    return raw % (2**31)


def inject_deterministic_occlusion(
    images: torch.Tensor,
    coverage: float,
    sample_idx: int,
    mean_fill: Sequence[float] = MEAN_FILL_DEFAULT,
    base_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """对一条序列的所有帧确定性注入固定比例遮挡。

    Args:
        images: [S, 3, H, W] in [0, 1] (composed_dataset 输出, 已 resize)。
        coverage: 目标遮挡率; 0.0 = clean 档, 原图直通 + 全零 mask。
        sample_idx: 序列索引, 参与 seed 派生。
        mean_fill: 遮挡区填充值 (每通道)。
        base_seed: 全局基准 seed。

    Returns:
        (occluded [S,3,H,W], occ_mask [S,H,W] bool)。stress 档全帧注入 (每帧独立确定性 mask);
        clean 档返回原图与全零 mask。
    """
    S, _, H, W = images.shape
    if coverage <= 0.0:
        return images.clone(), torch.zeros(S, H, W, dtype=torch.bool)

    mean = torch.tensor(mean_fill, dtype=images.dtype).view(1, 3, 1, 1)
    masks = []
    for s in range(S):
        seed = deterministic_seed(sample_idx, s, coverage, base_seed)
        mask, _, _, _ = generate_occlusion_mask_with_metric(
            H, W, coverage_options=[coverage], seed=seed
        )
        masks.append(torch.from_numpy(mask.astype(bool)))
    occ = torch.stack(masks, dim=0)  # [S,H,W] bool
    # mean-fill 语义逐行复刻 OcclusionAugmentor.__call__ (augmentation.py:39-41), 非 in-place
    occluded = torch.where(occ.unsqueeze(1), mean, images)
    return occluded, occ
