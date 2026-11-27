"""DTU 读取/评估工具 (MVSNet-format cams + 官方 STL GT + ObsMask/Plane)。

供 dtu_coverage_check.py 与 dtu_mvs.py 共用 (自写, 非 vendor)。官方 Acc/Comp/Overall
点云 mm 口径: 预测点云 vs STL 激光, 限制在 ObsMask 观测区 + Plane 上方, 距离 cap 20mm。
坐标: cams `extrinsic` 是 w2c (mm), 相机中心 C = -Rᵀt。
"""

import glob
import os

import numpy as np
import torch
from plyfile import PlyData
from scipy.io import loadmat

# MVSNet/DUSt3R/MASt3R 22 eval scans (见数据侧 vggt_dev/scripts/dtu/README.md)
EVAL_SCANS = [1, 4, 9, 10, 11, 12, 13, 15, 23, 24, 29, 32, 33, 34, 48, 49, 62, 75, 77, 110, 114, 118]


def voxel_downsample(pts, voxel):
    """体素下采样: 每 voxel 取一代表点 (int64 哈希)。官方 DTU eval 下采到 0.2mm。"""
    if voxel <= 0 or len(pts) == 0:
        return pts
    q = np.floor(pts / voxel).astype(np.int64)
    q -= q.min(0)
    dims = q.max(0) + 1
    h = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
    _, idx = np.unique(h, return_index=True)
    return pts[idx]


def read_cam(path):
    """MVSNet `*_cam.txt` → (extrinsic[4,4] w2c, intrinsic[3,3], depth_min, depth_interval)。"""
    with open(path) as f:
        toks = f.read().split()
    i = toks.index("extrinsic")
    extr = np.array(toks[i + 1 : i + 17], np.float64).reshape(4, 4)
    j = toks.index("intrinsic")
    intr = np.array(toks[j + 1 : j + 10], np.float64).reshape(3, 3)
    depth_min = float(toks[j + 10])
    depth_interval = float(toks[j + 11]) if len(toks) > j + 11 else 0.0
    return extr, intr, depth_min, depth_interval


def camera_center(extr):
    """相机中心 C = -Rᵀt (w2c extrinsic)。"""
    return -extr[:3, :3].T @ extr[:3, 3]


def scan_images(test_dir, scan):
    """scan 的 (image_paths, cams) 按 view id 排序; 只取有图的 view (通常 0..48)。"""
    d = os.path.join(test_dir, f"scan{scan}")
    imgs = sorted(glob.glob(os.path.join(d, "images", "*.jpg")))
    cams = []
    for p in imgs:
        vid = os.path.splitext(os.path.basename(p))[0]
        cams.append(read_cam(os.path.join(d, "cams", f"{vid}_cam.txt")))
    return imgs, cams


def load_stl(gt_dir, scan):
    """STL 激光 GT → [N,3] mm。"""
    v = PlyData.read(os.path.join(gt_dir, "Points", "stl", f"stl{scan:03d}_total.ply"))["vertex"]
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)


def load_obsmask(gt_dir, scan):
    """官方 ObsMask + Plane → dict(BB[2,3], Res, Margin, grid[uint8], P[4])。"""
    om = loadmat(os.path.join(gt_dir, "ObsMask", f"ObsMask{scan}_10.mat"))
    pl = loadmat(os.path.join(gt_dir, "ObsMask", f"Plane{scan}.mat"))
    return {
        "BB": np.asarray(om["BB"], np.float64),
        "Res": int(np.asarray(om["Res"]).ravel()[0]),
        "Margin": int(np.asarray(om["Margin"]).ravel()[0]),
        "grid": np.asarray(om["ObsMask"]),
        "P": np.asarray(pl["P"], np.float64).ravel(),
    }


def in_obsmask(pts, om):
    """点是否落在 ObsMask 观测区 grid 内 (bool[N])。idx = round((p - BB_min) / Res), 与 DTUeval-python 的 np.around 一致。"""
    idx = np.around((pts - om["BB"][0]) / om["Res"]).astype(np.int64)
    g = om["grid"]
    ok = np.all((idx >= 0) & (idx < np.array(g.shape)), 1)
    out = np.zeros(len(pts), bool)
    ii = idx[ok]
    out[ok] = g[ii[:, 0], ii[:, 1], ii[:, 2]] > 0
    return out


def in_bbox(pts, om, patch=60.0):
    """点是否在 [BB_min − patch, BB_max + 2·patch) 内 (DTUeval-python 的 inbound, patch 默认 60 mm)。"""
    return np.all((pts >= om["BB"][0] - patch) & (pts < om["BB"][1] + 2 * patch), 1)


def above_plane(pts, om):
    """点在背景 Plane 上方 (P·[x,y,z,1] > 0, bool[N]) —— 剔 DTU 转台背景。"""
    P = om["P"]
    return (pts @ P[:3] + P[3]) > 0


# --- masked-region 幻觉指标: GT 点云 → 逐视图 z-buffer 深度图 -------------------
#
# 用途见 dtu_mvs.halluc_stats。这里只做"把点云投成深度图"这一件事, GPU 上做
# (每 scan 数百万点 × 49 视图, numpy np.minimum.at 太慢)。
#
# argmin 编码: scatter_reduce 只有 amin 没有 argmin, 故把 (量化 z, 点下标) 打包进一个
# int64 —— key = round(z*100) << IDX_BITS | idx。amin 先按 z 排序, z 相同再按下标, 于是
# 取回的 key 既给出最近 z 也给出胜出点的下标 (用于查 ObsMask/Plane 有效性, 并用**原始**
# float z 而非量化值回填, 不损精度)。
_IDX_BITS = 25  # 支持 ≤ 33.5M 点 (DTU STL 0.2mm 下采后约 3M)
_Z_QUANT = 100.0  # 0.01mm


def render_gt_depth(pts, extr, intr, hw, keep=None):
    """GT 点云 → 该视图的 z-buffer 深度图 (torch, 在 pts 所在 device 上)。

    Args:
        pts:  torch [N,3] float32, GT 世界系 (mm), 已在 GPU 上 (跨视图复用, 只搬一次)。
        extr: [4,4] w2c (numpy 或 torch), GT 相机外参 (mm)。
        intr: [3,3] 内参, **已按目标网格缩放** (见 scale_intrinsic)。
        hw:   (H, W) 目标网格。
        keep: torch bool [N] 或 None —— 胜出点须满足的 GT 侧有效性 (ObsMask ∧ Plane)。
              注意语义: z-buffer 用**全部**点算最近面 (物理遮挡关系正确), 之后再看胜出的那个
              点是否有效; 若先滤掉无效点再取 min, 会把被背景挡住的地方误判为有 GT。

    Returns:
        z   [H,W] float32, 该像素最近 GT 面深度 (相机光轴 z, mm); 无点处 nan
        cnt [H,W] int32,   落入该像素的 GT 点数 (用于 min-pts 敏感性)
        ok  [H,W] bool,    有点 ∧ 胜出点通过 keep
    """
    N = pts.shape[0]
    assert N < (1 << _IDX_BITS), f"点数 {N} 超出 argmin 编码位宽"
    dev = pts.device
    H, W = int(hw[0]), int(hw[1])
    E = torch.as_tensor(np.asarray(extr), dtype=torch.float32, device=dev)
    K = torch.as_tensor(np.asarray(intr), dtype=torch.float32, device=dev)

    cam = pts @ E[:3, :3].T + E[:3, 3]  # [N,3] 相机系
    z = cam[:, 2]
    m = z > 1e-6
    uvw = cam @ K.T
    u = torch.round(uvw[:, 0] / z).long()
    v = torch.round(uvw[:, 1] / z).long()
    m &= (u >= 0) & (u < W) & (v >= 0) & (v < H)

    lin = (v * W + u)[m]
    zq = torch.clamp((z[m] * _Z_QUANT).round().long(), min=0)
    idx = torch.nonzero(m, as_tuple=True)[0]
    key = (zq << _IDX_BITS) | idx

    EMPTY = torch.iinfo(torch.int64).max
    buf = torch.full((H * W,), EMPTY, dtype=torch.int64, device=dev)
    buf.scatter_reduce_(0, lin, key, reduce="amin", include_self=True)
    cnt = torch.zeros(H * W, dtype=torch.int32, device=dev)
    cnt.scatter_add_(0, lin, torch.ones_like(lin, dtype=torch.int32))

    has = buf != EMPTY
    win = (buf & ((1 << _IDX_BITS) - 1)).clamp(min=0, max=N - 1)
    zmap = torch.full((H * W,), float("nan"), dtype=torch.float32, device=dev)
    zmap[has] = z[win[has]]  # 用原始 float z 回填, 不用量化值
    ok = has.clone()
    if keep is not None:
        ok[has] &= keep[win[has]]
    return zmap.view(H, W), cnt.view(H, W), ok.view(H, W)


def scale_intrinsic(intr, src_hw, dst_hw):
    """把 native 分辨率的内参缩放到目标网格 (各轴独立, 纯像素重采样, 不改 z)。"""
    sy = dst_hw[0] / src_hw[0]
    sx = dst_hw[1] / src_hw[1]
    K = np.asarray(intr, np.float64).copy()
    K[0] *= sx
    K[1] *= sy
    return K
