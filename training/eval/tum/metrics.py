"""TUM raw pose 指标: 与 Bonn 第一版 pose_metrics 同公式 (training/eval/bonn/metrics.py),
但 TUM GT 无 T_ROS / T_M / SIGMA (Bonn 的标定尺度修正只属于 Bonn, TUM 深度与位姿都是公制米)。

- 每样本对预测与 GT 相机中心做一次 Sim(3) (Umeyama) 对齐 (24 帧全部参与)。
- ate_m: 对齐后相机中心 ATE-RMSE (米)。
- rpe_t_m / rpe_r_deg: 相邻**实际输入帧**对的相对平移 (预测按对齐尺度缩放) / 相对旋转误差均值。
  输入帧间隔 ≈0.5 s 但不严格相等 (去抖动选帧允许 ±0.15 s), 不是严格固定时间间隔的 RPE。
- sim3_scale: 对齐尺度。
- 近静止 / 近纯旋转轨迹只记录退化诊断 (near_static / near_pure_rotation / sim3_scale_undefined),
  不据此删样本、不把不可算指标填零。
"""

from __future__ import annotations

import numpy as np

NEAR_STATIC_M = 0.02   # 相机中心最大两两距离低于该值 → near_static
PURE_ROT_DEG = 5.0     # near_static 且朝向跨度超过该值 → near_pure_rotation
VAR_S_EPS = 1e-10      # 中心协方差低于该值视为退化的尺度 (s 记 1.0 并打 flag)


def umeyama_sim3(src: np.ndarray, dst: np.ndarray):
    """dst ≈ s R src + t (最小二乘)。与 bonn/metrics.py 相同。"""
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


def _pairwise_extents(c, R):
    """相机中心最大两两距离 (m) 与朝向最大两两夹角 (deg)。"""
    d = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
    tr = np.einsum("sij,tij->st", R, R)
    ang = np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))
    return float(d.max()), float(ang.max())


def pose_metrics(pred_extri: np.ndarray, T_gt_cam: np.ndarray) -> dict:
    """pred_extri: [S,3,4] camera-from-world (VGGT 输出, 预测世界 = 首帧相机系);
    T_gt_cam: [S,4,4] camera-to-world (TUM groundtruth.txt)。"""
    R_cw = pred_extri[:, :3, :3]
    t_cw = pred_extri[:, :3, 3]
    c_pred = -np.einsum("sji,sj->si", R_cw, t_cw)  # 相机中心 = -R^T t
    R_pred = np.transpose(R_cw, (0, 2, 1))  # camera→world
    c_gt = T_gt_cam[:, :3, 3]
    R_gt = T_gt_cam[:, :3, :3]

    pos_extent, rot_extent = _pairwise_extents(c_gt, R_gt)
    flags = []
    if pos_extent < NEAR_STATIC_M:
        flags.append("near_static")
    if pos_extent < NEAR_STATIC_M and rot_extent > PURE_ROT_DEG:
        flags.append("near_pure_rotation")

    s, R, t = umeyama_sim3(c_pred, c_gt)
    if np.var(c_pred, axis=0).sum() < VAR_S_EPS:
        # 预测中心几乎重合时 Umeyama 尺度无定义; 记 s=1.0 并按 s=1 重算平移
        # (Umeyama 返回的 t 是按退化尺度 s≈0 算的, 直接复用会得到错误的 ATE), 并打 flag, 不填零、不跳过。
        s = 1.0
        t = c_gt.mean(0) - R @ c_pred.mean(0)
        flags.append("sim3_scale_undefined")
    ate = float(np.sqrt(np.mean(np.sum((s * c_pred @ R.T + t - c_gt) ** 2, 1))))
    rpe_t, rpe_r = [], []
    for i in range(len(c_gt) - 1):
        dp = R_pred[i].T @ (c_pred[i + 1] - c_pred[i]) * s
        dg = R_gt[i].T @ (c_gt[i + 1] - c_gt[i])
        rpe_t.append(float(np.linalg.norm(dp - dg)))
        rpe_r.append(_rot_angle_deg((R_pred[i].T @ R_pred[i + 1]).T @ (R_gt[i].T @ R_gt[i + 1])))
    return dict(ate_m=ate, rpe_t_m=float(np.mean(rpe_t)), rpe_r_deg=float(np.mean(rpe_r)),
                sim3_scale=s, pos_extent_m=pos_extent, rot_extent_deg=rot_extent,
                degenerate_flags=flags)
