"""Stress eval 的几何指标 (guardrail 版): depth / point map / camera pose。

全部输入均为**归一化后** (第一帧相机系 + avg-scale 归一, 见 normalization.py) 的张量,
与 loss.py 的比对口径一致。valid_mask 一律只用 point_masks (几何 GT 有效性), **绝不与
occlusion_mask AND** (几何监督方案: occlusion_mask 与 point_masks 正交)。

pose 指标基于 batch 内 pairwise relative pose (RRA/RTA), 对第一帧对齐与全局 scale 天然不敏感。
"""
import math
from typing import Tuple

import numpy as np
import torch


def depth_metrics(
    pred_depth: torch.Tensor,
    gt_depth: torch.Tensor,
    valid_mask: torch.Tensor,
    align: str = "none",
) -> dict:
    """AbsRel 与 δ<1.25。

    Args:
        pred_depth: [B,S,H,W,1] 或 [B,S,H,W] (depth_head 输出)。
        gt_depth:   [B,S,H,W] 归一化后 batch["depths"]。
        valid_mask: [B,S,H,W] bool = batch["point_masks"] (几何监督方案, 不与 occ AND)。
        align: "none" (默认, 与 depth loss 同口径) | "median" (逐序列 median-scale 对齐, 稳健副指标)。
    """
    pred = pred_depth.squeeze(-1) if pred_depth.dim() == gt_depth.dim() + 1 else pred_depth
    pred = pred.float()
    gt = gt_depth.float()
    mask = valid_mask.bool() & (gt > 1e-6)
    if mask.sum() == 0:
        return {"absrel": float("nan"), "delta_1.25": float("nan"), "n_valid": 0}

    if align == "median":
        # 逐序列 (B,S) 用 masked median 比对齐 pred 到 gt scale
        pred = pred.clone()
        for b in range(pred.shape[0]):
            for s in range(pred.shape[1]):
                m = mask[b, s]
                if m.sum() > 0:
                    ratio = torch.median(gt[b, s][m]) / torch.median(pred[b, s][m]).clamp(min=1e-6)
                    pred[b, s] = pred[b, s] * ratio

    p = pred[mask]
    g = gt[mask]
    absrel = (torch.abs(p - g) / g).mean().item()
    ratio = torch.maximum(p / g.clamp(min=1e-6), g / p.clamp(min=1e-6))
    delta = (ratio < 1.25).float().mean().item()
    return {"absrel": absrel, "delta_1.25": delta, "n_valid": int(mask.sum().item())}


def pointmap_metrics(
    pred_points: torch.Tensor,
    gt_points: torch.Tensor,
    valid_mask: torch.Tensor,
) -> dict:
    """masked per-pixel L2 (mean / median), 均在第一帧相机系 + 归一 scale 下。

    Args:
        pred_points: [B,S,H,W,3] 由调用方 unproject_depth_map_to_point_map(pred_depth, pred_extri, pred_intri) 得到。
        gt_points:   [B,S,H,W,3] 归一化后 batch["world_points"]。
        valid_mask:  [B,S,H,W] bool = batch["point_masks"]。
    """
    mask = valid_mask.bool()
    if mask.sum() == 0:
        return {"pt_l2_mean": float("nan"), "pt_l2_med": float("nan"), "n_valid": 0}
    l2 = torch.linalg.norm(pred_points.float() - gt_points.float(), dim=-1)  # [B,S,H,W]
    vals = l2[mask]
    return {
        "pt_l2_mean": vals.mean().item(),
        "pt_l2_med": vals.median().item(),
        "n_valid": int(mask.sum().item()),
    }


def _to_homog(extri: torch.Tensor) -> torch.Tensor:
    """[...,3,4] → [...,4,4] 齐次。"""
    shape = extri.shape[:-2]
    bottom = torch.zeros(*shape, 1, 4, dtype=extri.dtype, device=extri.device)
    bottom[..., 0, 3] = 1.0
    return torch.cat([extri, bottom], dim=-2)


def relative_pose_errors(
    pred_extri: torch.Tensor, gt_extri: torch.Tensor
) -> Tuple[np.ndarray, np.ndarray]:
    """batch 内 pairwise (i<j) 的相对旋转/平移角度误差 (度)。

    相对变换 E_rel = E_j @ inv(E_i); RRA = angle(R_rel_pred, R_rel_gt),
    RTA = t_rel_pred 与 t_rel_gt 方向夹角。二者对第一帧对齐与全局 scale 均不敏感
    (RTA 只看方向)。camera-from-world OpenCV 口径 (pose_enc.py)。

    Args:
        pred_extri / gt_extri: [B,S,3,4]。
    Returns:
        (rra_deg, rta_deg): 各为所有 batch 元素、所有 (i<j) 对拉平的 1D np.ndarray。
    """
    pred_h = _to_homog(pred_extri.float())
    gt_h = _to_homog(gt_extri.float())
    B, S = pred_h.shape[:2]
    rra_all, rta_all = [], []
    for b in range(B):
        for i in range(S):
            for j in range(i + 1, S):
                rra_all.append(_rel_rot_err(pred_h[b, i], pred_h[b, j], gt_h[b, i], gt_h[b, j]))
                rta_all.append(_rel_trans_err(pred_h[b, i], pred_h[b, j], gt_h[b, i], gt_h[b, j]))
    return np.array(rra_all), np.array(rta_all)


def _rel_rot_err(Ep_i, Ep_j, Eg_i, Eg_j) -> float:
    R_rel_p = (Ep_j @ torch.linalg.inv(Ep_i))[:3, :3]
    R_rel_g = (Eg_j @ torch.linalg.inv(Eg_i))[:3, :3]
    R_err = R_rel_p.transpose(-1, -2) @ R_rel_g
    cos = ((torch.trace(R_err) - 1.0) / 2.0).clamp(-1.0, 1.0)
    return math.degrees(math.acos(cos.item()))


def _rel_trans_err(Ep_i, Ep_j, Eg_i, Eg_j) -> float:
    t_rel_p = (Ep_j @ torch.linalg.inv(Ep_i))[:3, 3]
    t_rel_g = (Eg_j @ torch.linalg.inv(Eg_i))[:3, 3]
    np_ = t_rel_p.norm()
    ng_ = t_rel_g.norm()
    if np_ < 1e-8 or ng_ < 1e-8:
        return 0.0  # 无平移 (纯旋转对) → 方向未定义, 记 0 不惩罚
    cos = (t_rel_p @ t_rel_g / (np_ * ng_)).clamp(-1.0, 1.0)
    return math.degrees(math.acos(cos.item()))


def pose_auc(errors: np.ndarray, max_threshold: float = 15.0) -> float:
    """accuracy@τ 曲线在 [0, max_threshold] 上的归一化数值积分 (面积∈[0,1])。

    errors 传 max(RRA, RTA) (双达标口径, RelPose++/VGGT 惯例); 空数组返回 nan。
    """
    if errors.size == 0:
        return float("nan")
    thresholds = np.linspace(0, max_threshold, 100)
    acc = (errors[None, :] <= thresholds[:, None]).mean(axis=1)  # accuracy@τ
    return float(np.trapz(acc, thresholds) / max_threshold)
