# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional, Dict
from torchvision import transforms
import torch
import random
from .occlusion.occlusion_mask_generate import (
    generate_occlusion_mask_with_metric,
    render_primitives,
)
from .occlusion.recovery import compute_candidate_masks, compute_recovery_mask


class OcclusionAugmentor:
    """几何引导的整组遮挡生成, 同时产出跨视图恢复监督的合格像素 recovery_mask。

    每个样本按 per-frame Bernoulli (p^S = tau) 选定遮挡帧, 各次尝试共用这组帧。
    每次尝试: 图元中心从候选区 C_s (GT 有效且在其他帧可见) 采样, C_s 为空则全图均匀放置;
    合格像素不足 min_recovery_pixels 时随机撤掉 1 个图元再重算一次; 仍不足则整组重生成,
    至多 max_attempts 次。阈值只触发继续尝试, 最终保留实际 mask 与真实合格像素。
    """

    def __init__(self, conf):
        self.tau = conf.tau
        self.p_cap = conf.p_cap
        self.mean = torch.tensor(conf.mean_fill).view(
            1, 3, 1, 1
        )  # ImageNet 均值, [0,1] 空间
        self.gen_kwargs = dict(
            coverage_options=conf.coverage_options,
            max_primitives=conf.max_primitives,
        )
        self.z_tol = conf.z_tol
        self.min_recovery_pixels = conf.min_recovery_pixels
        self.max_attempts = conf.max_attempts
        self.last_stats = None  # 最近一次调用的生成统计, 供离线检查读取
        self.last_primitives = None  # {frame: [Primitive]}, 最近一次调用的图元 (离线可视化用)

    def __call__(self, images, depths, extrinsics, intrinsics, world_points, point_masks, base_occ=None):
        """images: [S,3,H,W] in [0,1]; 几何字段为 ComposedDataset 中未归一化的原始坐标。

        base_occ = D: optional [S,H,W] bool region the loader says must be excluded (e.g. KITTI-360
        moving objects; depth GT under it is the static background). The final mask is M = D ∪ P:
          - D is the initial occlusion of every frame; the per-frame Bernoulli only decides whether
            synthetic primitives P are added, and coverage is the target for the whole M
          - removing a primitive / regenerating only changes P, D is always kept
          - every pixel of M is mean-filled (D included), so the raw foreground never reaches the input
          - recovery_mask = M ∧ point_masks ∧ input-covisible, support outside M (recovery.py)
          - candidate centres for P exclude D (targets and support)

        Returns: (occluded [S,3,H,W], occ = M [S,H,W] bool, recovery_mask [S,H,W] bool)
        """
        S, _, H, W = images.shape
        base = torch.zeros(S, H, W, dtype=torch.bool) if base_occ is None else base_occ.bool()
        p = min(self.p_cap, self.tau ** (1.0 / S))  # per-frame Bernoulli, p^S = tau
        frames = [s for s in range(S) if random.random() < p]
        occ = base.clone()
        stats = dict(num_frames=S, occluded_frames=len(frames), clean=not frames and not base.any(),
                     attempts=0, removed=0, fallback_frames=0, occluded_pixels=0, recovery_pixels=0,
                     dynamic_pixels=int(base.sum()), added_pixels=0,
                     dynamic_recovery_pixels=0, added_recovery_pixels=0,
                     target_coverage=0.0, actual_coverage=0.0)
        geom = (world_points, extrinsics, intrinsics, depths, point_masks)
        targets = {}
        prims = {}
        if not frames:
            recovery = compute_recovery_mask(*geom, occ, z_tol=self.z_tol) if base.any() \
                else torch.zeros(S, H, W, dtype=torch.bool)
        else:
            cand = compute_candidate_masks(world_points, extrinsics, intrinsics, depths, point_masks & ~base,
                                           frames, z_tol=self.z_tol).numpy()
            stats["fallback_frames"] = sum(not cand[s].any() for s in frames)
            init = {s: base[s].numpy() if base[s].any() else None for s in frames}

            for attempt in range(1, self.max_attempts + 1):
                prims = {}
                for s in frames:
                    m, targets[s], _, prims[s] = generate_occlusion_mask_with_metric(
                        H, W, candidate_mask=cand[s], initial_mask=init[s], **self.gen_kwargs
                    )
                    occ[s] = torch.from_numpy(m > 0) | base[s]
                recovery = compute_recovery_mask(*geom, occ, z_tol=self.z_tol)

                # 修复: 随机撤掉 1 个新增图元后统一重算 (D 不变); 不逐个试撤, 不回滚
                pool = [(s, i) for s in frames for i in range(len(prims[s]))]
                if recovery.sum() < self.min_recovery_pixels and len(pool) > 1:
                    s, i = random.choice(pool)
                    del prims[s][i]
                    occ[s] = torch.from_numpy(render_primitives(prims[s], H, W) > 0) | base[s]
                    recovery = compute_recovery_mask(*geom, occ, z_tol=self.z_tol)
                    stats["removed"] += 1

                if recovery.sum() >= self.min_recovery_pixels:
                    break
            stats["attempts"] = attempt
            stats["target_coverage"] = round(sum(targets.values()) / len(frames), 4)
            stats["actual_coverage"] = round(float(occ[frames].float().mean()), 4)

        self.last_primitives = prims
        stats.update(occluded_pixels=int(occ.sum()), recovery_pixels=int(recovery.sum()),
                     added_pixels=int((occ & ~base).sum()),
                     dynamic_recovery_pixels=int((recovery & base).sum()),
                     added_recovery_pixels=int((recovery & ~base).sum()))
        self.last_stats = stats
        return fill_occluded(images, occ, self.mean), occ, recovery


MEAN_FILL = (0.485, 0.456, 0.406)  # ImageNet mean in [0,1]; default when no occlusion config is given


def fill_occluded(images, occ, mean=None):
    """Mean-fill every pixel of the final mask M ([S,H,W] bool) in images [S,3,H,W]; non in-place."""
    if not occ.any():
        return images
    mean = torch.tensor(MEAN_FILL).view(1, 3, 1, 1) if mean is None else mean
    return torch.where(occ.unsqueeze(1), mean.to(images.dtype), images)


def get_image_augmentation(
    color_jitter: Optional[Dict[str, float]] = None,
    gray_scale: bool = False,
    gau_blur: bool = False,
) -> Optional[transforms.Compose]:
    """Create a composition of photometric augmentations.

    OCCAM 默认不做 photometric augmentation (color_jitter=None, gray_scale=False),
    训练只保留 OcclusionAugmentor; 颜色鲁棒性作为可选 ablation 显式开启。
    与上游 VGGT 不同, None 不再回落到强 jitter 默认值 (0.5/0.5/0.5/0.1, p=0.9)。

    Args:
        color_jitter: None 表示不加 ColorJitter。给定 dict 时:
            - brightness / contrast / saturation / hue: 缺省 0 (该项不扰动)
            - p: probability of applying (缺省 1.0)
        gray_scale: Whether to apply RandomGrayscale(p=0.05)
        gau_blur: Whether to apply gaussian blur

    Returns:
        A Compose object of transforms or None if no transforms are added
    """
    transform_list = []

    if color_jitter is not None:
        transform_list.append(
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=color_jitter.get("brightness", 0.0),
                        contrast=color_jitter.get("contrast", 0.0),
                        saturation=color_jitter.get("saturation", 0.0),
                        hue=color_jitter.get("hue", 0.0),
                    )
                ],
                p=color_jitter.get("p", 1.0),
            )
        )

    if gray_scale:
        transform_list.append(transforms.RandomGrayscale(p=0.05))

    if gau_blur:
        transform_list.append(
            transforms.RandomApply(
                [transforms.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.05
            )
        )

    return transforms.Compose(transform_list) if transform_list else None
