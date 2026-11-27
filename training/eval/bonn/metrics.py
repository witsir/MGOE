"""Bonn dynamic benchmark 第一版指标: 相机、恢复区 / control 区深度、前景残留。

- 相机: 每窗口对预测与 GT 相机中心做 Sim(3) (Umeyama) 对齐, ATE-RMSE (GT 米);
  相邻帧 RPE 平移 (GT 米, 预测按对齐尺度缩放) 与旋转 (度)。
- 深度: 每窗口一个尺度 s = median(D_s / pred), 只在 control region 上估计 (评价区不参与对齐);
  与渲染静态深度 D_s 比较 AbsRel、平均绝对误差 (×σ 换成 GT 米)、δ<1.25。
- 前景残留: 真实动态像素 dyn_raw ∩ D_s 有效上, 缩放后的预测仍比静态表面近 tau 以上的比例,
  以及平均有符号误差 (GT 米)。
"""

from __future__ import annotations

import numpy as np

from bonn_io import SIGMA
from gt import tau


def umeyama_sim3(src: np.ndarray, dst: np.ndarray):
    """dst ≈ s R src + t (最小二乘)。"""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ E) / max(var_s, 1e-12))
    return s, R, mu_d - s * R @ mu_s


def _rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def pose_metrics(pred_extri: np.ndarray, T_gt_cam: np.ndarray) -> dict:
    """pred_extri: [S,3,4] camera-from-world (预测 world = 首帧相机); T_gt_cam: [S,4,4] 传感器→GT。"""
    R_cw = pred_extri[:, :3, :3]
    t_cw = pred_extri[:, :3, 3]
    c_pred = -np.einsum("sji,sj->si", R_cw, t_cw)  # 相机中心 = -R^T t
    R_pred = np.transpose(R_cw, (0, 2, 1))  # camera→world
    c_gt = T_gt_cam[:, :3, 3]
    R_gt = T_gt_cam[:, :3, :3] / SIGMA

    s, R, t = umeyama_sim3(c_pred, c_gt)
    ate = float(np.sqrt(np.mean(np.sum((s * c_pred @ R.T + t - c_gt) ** 2, 1))))
    rpe_t, rpe_r = [], []
    for i in range(len(c_gt) - 1):
        dp = R_pred[i].T @ (c_pred[i + 1] - c_pred[i]) * s
        dg = R_gt[i].T @ (c_gt[i + 1] - c_gt[i])
        rpe_t.append(float(np.linalg.norm(dp - dg)))
        rpe_r.append(_rot_angle_deg((R_pred[i].T @ R_pred[i + 1]).T @ (R_gt[i].T @ R_gt[i + 1])))
    return dict(ate_m=ate, rpe_t_m=float(np.mean(rpe_t)), rpe_r_deg=float(np.mean(rpe_r)), sim3_scale=s)


def depth_scale(pred: np.ndarray, D_s: np.ndarray, control: np.ndarray) -> float:
    ok = control & (pred > 0) & np.isfinite(pred)
    if ok.sum() < 100:
        return float("nan")
    return float(np.median(D_s[ok] / pred[ok]))


def region_depth(pred_s: np.ndarray, D_s: np.ndarray, region: np.ndarray) -> dict:
    ok = region & np.isfinite(pred_s) & (pred_s > 0)
    n = int(ok.sum())
    if n == 0:
        return dict(n_px=0, abs_rel=None, abs_m=None, delta_1_25=None)
    p, g = pred_s[ok], D_s[ok]
    return dict(n_px=n, abs_rel=float(np.mean(np.abs(p - g) / g)),
                abs_m=float(np.mean(np.abs(p - g)) * SIGMA),
                delta_1_25=float(np.mean(np.maximum(p / g, g / p) < 1.25)))


def leakage(pred_s: np.ndarray, D_s: np.ndarray, dyn_raw: np.ndarray, Ds_valid: np.ndarray) -> dict:
    ok = dyn_raw & Ds_valid & np.isfinite(pred_s) & (pred_s > 0)
    n = int(ok.sum())
    if n == 0:
        return dict(n_px=0, fg_residual_rate=None, signed_m=None)
    p, g = pred_s[ok], D_s[ok]
    return dict(n_px=n, fg_residual_rate=float(np.mean(p < g - tau(g))),
                signed_m=float(np.mean(p - g) * SIGMA))
