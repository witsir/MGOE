"""Bonn 静态几何真值: 渲染 Leica 静态地图、逐帧像素分类与评价集合。

记号 (每帧, 去畸变后的 640x480 网格; D = 传感器深度, D_s = 渲染静态深度, 均为传感器米):
  tau     = max(10 cm, 5% D_s)
  V_vis   可见静态:      D、D_s 均有效且 |D - D_s| <= tau
  dyn_raw 动态前景(收缩): D 有效且 D_s - D > tau, 补连通域内部空洞并去掉小碎块
  excl_raw 排除区域 (收缩前): 序列级认定的 SAM3 视频轨迹的并集 (见 instances.py); dyn_raw 只作几何证据
  M_dyn   exclusion mask: excl_raw 膨胀 DILATE_PX 像素
  M_box   框档 mask:      各排除实例的轴对齐框, 宽高两侧各外扩 BOX_PAD, 取并集
  stale   地图过时:      D 有效且 D - D_s > tau (地图里有、当前帧已不在)
  G_static 静态 GT 可用: D_s 有效、非 stale, 且当前可见 (V_vis) 或被动态遮挡 (在 M_dyn 内)
D 缺失且不在 M_dyn 内、或 D_s 无效的像素不进入任何 GT 集合。

恢复集合 R(M) = M ∩ G_static ∩ V_other-input(M): 目标点在窗口内至少一个其他输入帧
落在该帧的 V_vis 上、深度一致 (|z - D_s| <= tau) 且未被该帧的输入 mask M 排除。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from bonn_io import H, K, W

TAU_ABS = 0.10
TAU_REL = 0.05
DILATE_PX = 5
MIN_COMPONENT_FRAC = 0.001
BOX_PAD = 0.04
RENDER_CHUNK = 20_000_000
SEE_THROUGH_WIN = 5  # 邻域窗口: 比邻域最近深度远出 tau 的像素视为透过点云空隙看到的远处


def tau(depth):
    return torch.clamp(TAU_REL * depth, min=TAU_ABS) if torch.is_tensor(depth) \
        else np.maximum(TAU_REL * depth, TAU_ABS)


def load_cloud(path: str, device) -> torch.Tensor:
    pts = np.load(path, mmap_mode="r")
    return torch.from_numpy(np.ascontiguousarray(pts, dtype=np.float32)).to(device)


@torch.no_grad()
def render_static_depth(cloud: torch.Tensor, T_gt_cam: np.ndarray) -> torch.Tensor:
    """静态地图在该帧 (去畸变针孔网格) 的 z-buffer 深度, 传感器米; 无效 = 0。"""
    dev = cloud.device
    T = torch.from_numpy(np.linalg.inv(T_gt_cam)).float().to(dev)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    zbuf = torch.full((H * W,), float("inf"), device=dev)
    for s in range(0, len(cloud), RENDER_CHUNK):
        P = cloud[s:s + RENDER_CHUNK] @ T[:3, :3].T + T[:3, 3]
        z = P[:, 2]
        keep = z > 0.05
        P, z = P[keep], z[keep]
        u = torch.round(fx * P[:, 0] / z + cx).long()
        v = torch.round(fy * P[:, 1] / z + cy).long()
        inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        zbuf.scatter_reduce_(0, (v * W + u)[inb], z[inb], reduce="amin")
    d = zbuf.view(1, 1, H, W)
    local_min = -F.max_pool2d(-d, SEE_THROUGH_WIN, stride=1, padding=SEE_THROUGH_WIN // 2)
    d = torch.where(d > local_min + tau(local_min), torch.full_like(d, float("inf")), d)
    d = d.view(H, W)
    return torch.where(torch.isinf(d), torch.zeros_like(d), d)


def _clean_dynamic(raw: np.ndarray) -> np.ndarray:
    filled = ndimage.binary_fill_holes(raw)
    lab, n = ndimage.label(filled)
    if n == 0:
        return filled
    area = ndimage.sum(filled, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = area >= MIN_COMPONENT_FRAC * H * W
    return keep[lab]


_DISK = None


def _disk():
    global _DISK
    if _DISK is None:
        r = DILATE_PX
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        _DISK = xx ** 2 + yy ** 2 <= r ** 2
    return _DISK


def base_classify(D: np.ndarray, D_s: np.ndarray, inb: np.ndarray) -> dict:
    """逐帧几何证据 (与 exclusion mask 来源无关), numpy [H,W]。"""
    t = tau(D_s)
    vD, vS = (D > 0) & inb, (D_s > 0) & inb
    return dict(V_vis=vD & vS & (np.abs(D - D_s) <= t),
                stale=vD & vS & (D - D_s > t),
                dyn_raw=_clean_dynamic(vD & vS & (D_s - D > t)),
                Ds_valid=vS, D_valid=vD)


def box_mask(instance_masks) -> np.ndarray:
    """每个实例取轴对齐框, 宽高两侧各外扩 BOX_PAD, 取并集。"""
    box = np.zeros((H, W), bool)
    for m in instance_masks:
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        py, px = BOX_PAD * (y1 - y0), BOX_PAD * (x1 - x0)
        box[max(0, int(np.floor(y0 - py))):min(H, int(np.ceil(y1 + py))),
            max(0, int(np.floor(x0 - px))):min(W, int(np.ceil(x1 + px)))] = True
    return box


def finalize(base: dict, excl_raw: np.ndarray, m_box: np.ndarray, inb: np.ndarray) -> dict:
    """由收缩前的排除区域 excl_raw 与框档 m_box 得到最终 mask 与静态 GT 可用区。"""
    m_dyn = ndimage.binary_dilation(excl_raw, structure=_disk()) & inb
    g_static = base["Ds_valid"] & ~base["stale"] & (base["V_vis"] | m_dyn)
    return dict(base, excl_raw=excl_raw, M_dyn=m_dyn, M_box=m_box & inb, G_static=g_static)


@torch.no_grad()
def supported_elsewhere(i: int, target: torch.Tensor, D_s: torch.Tensor, V_vis: torch.Tensor,
                        M: torch.Tensor, T_gt_cam: torch.Tensor) -> torch.Tensor:
    """帧 i 的 target 像素 (按 D_s 反投影的静态点) 是否在窗口内其他帧有未被遮挡的可见观测。

    D_s / V_vis / M: [S,H,W]; T_gt_cam: [S,4,4] (float64)。返回 [H,W] bool。
    """
    S = D_s.shape[0]
    out = torch.zeros(H, W, dtype=torch.bool, device=D_s.device)
    ys, xs = target.nonzero(as_tuple=True)
    if ys.numel() == 0:
        return out
    Kt = torch.as_tensor(K, dtype=torch.float64, device=D_s.device)
    z = D_s[i, ys, xs].double()
    X = torch.stack([(xs.double() - Kt[0, 2]) / Kt[0, 0] * z, (ys.double() - Kt[1, 2]) / Kt[1, 1] * z, z], 1)
    Xw = X @ T_gt_cam[i, :3, :3].T + T_gt_cam[i, :3, 3]
    found = torch.zeros(len(z), dtype=torch.bool, device=D_s.device)
    for j in range(S):
        if j == i:
            continue
        Tj = torch.linalg.inv(T_gt_cam[j])
        P = Xw @ Tj[:3, :3].T + Tj[:3, 3]
        zj = P[:, 2]
        u = torch.round(Kt[0, 0] * P[:, 0] / zj.clamp(min=1e-6) + Kt[0, 2]).long()
        v = torch.round(Kt[1, 1] * P[:, 1] / zj.clamp(min=1e-6) + Kt[1, 2]).long()
        ok = (zj > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v = u.clamp(0, W - 1), v.clamp(0, H - 1)
        ds = D_s[j, v, u].double()
        ok &= V_vis[j, v, u] & ~M[j, v, u] & ((zj - ds).abs() <= tau(ds))
        found |= ok
    out[ys[found], xs[found]] = True
    return out
