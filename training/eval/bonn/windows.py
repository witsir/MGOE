"""Bonn 逐帧 GT 缓存与恢复集合统计。

v1: 候选窗口 = S 帧、时间步长 k 帧 (关联后的帧序), 从序列开头按窗口跨度不重叠切分。
v2: 输入集合由 selection.py 按整段视频的代表位姿与清晰度选出 (每视频一个集合, 10/16/24 嵌套),
    本模块只负责逐帧渲染/分类、缓存, 以及按任意帧集合重算 R / R_box (bonn_dynamic.tier_cache)。
筛选维度 (docs/specs/dynamic-benchmark.md):
  motion_path_m / motion_rot_deg  相邻帧 GT 相机中心路径长度 / 累计旋转
  static_covis                     各帧 (V_vis 且不在 M_dyn) 像素在其他帧可见的平均比例
  static_view_change               1 - 首帧上述像素在末帧仍可见的比例
  dyn_cov_mean / dyn_frames_frac   排除区域 (收缩前) 平均像素占比 / 含排除区域 (>1%) 的帧比例
另记 R / R_box 的大小与比例、B_occ 中未通过共视检查的比例 (恢复子集按 R 阈值筛)。
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
import torch

import bonn_io
import gt as bgt
import instances as binst

S_DEFAULT = 16
K_DEFAULT = 6
DYN_FRAME_MIN = 0.01


def candidate_windows(seq: bonn_io.Sequence, S: int = S_DEFAULT, k: int = K_DEFAULT):
    span = S * k
    return [list(range(s, s + span, k)) for s in range(0, len(seq.frames) - (S - 1) * k, span)]


@torch.no_grad()
def window_rasters(seq: bonn_io.Sequence, idx, cloud: torch.Tensor, root: str, mask_version: str) -> dict:
    """窗口内逐帧的渲染深度、传感器深度、几何证据与最终 mask, 以及两种 mask 下的恢复集合。

    排除区域读取发布的 mask 版本 (instances.window_exclusion), 各窗口继承同一序列级物体编号。
    """
    dev = cloud.device
    inb = bonn_io.valid_region()
    frames = [seq.frames[i] for i in idx]
    D = np.stack([bonn_io.read_depth(fr) for fr in frames])
    Ds = np.stack([bgt.render_static_depth(cloud, fr.T_gt_cam).cpu().numpy() for fr in frames])
    T_np = np.stack([f.T_gt_cam for f in frames])
    base = [bgt.base_classify(D[i], Ds[i], inb) for i in range(len(frames))]
    excl, insts = binst.window_exclusion(frames, seq.name, root, mask_version)
    cls = [bgt.finalize(base[i], excl[i], bgt.box_mask(insts[i]), inb) for i in range(len(frames))]
    st = {k: torch.from_numpy(np.stack([c[k] for c in cls])).to(dev) for k in cls[0]}
    Ds_t = torch.from_numpy(Ds).to(dev)
    T = torch.from_numpy(T_np).to(dev)

    def recovery(M):
        return torch.stack([bgt.supported_elsewhere(i, M[i] & st["G_static"][i], Ds_t, st["V_vis"], M, T)
                            for i in range(len(frames))])

    return dict(frames=frames, D=D, D_s=Ds,
                **{k: v.cpu().numpy() for k, v in st.items()},
                R=recovery(st["M_dyn"]).cpu().numpy(),
                R_box=recovery(st["M_box"]).cpu().numpy(),
                _t=dict(Ds=Ds_t, T=T, **st))


@torch.no_grad()
def window_stats(seq: bonn_io.Sequence, idx, ras: dict) -> dict:
    t = ras["_t"]
    S = len(idx)
    target = t["V_vis"] & ~t["M_dyn"]
    covis = []
    for i in range(S):
        sup = bgt.supported_elsewhere(i, target[i], t["Ds"], t["V_vis"], t["M_dyn"], t["T"])
        covis.append(sup.sum().item() / max(target[i].sum().item(), 1))
    pair = [0, S - 1]
    first_last = bgt.supported_elsewhere(0, target[0], t["Ds"][pair], t["V_vis"][pair], t["M_dyn"][pair], t["T"][pair])

    centers = np.stack([f.center for f in ras["frames"]])
    rots = [f.rotation for f in ras["frames"]]
    rot_deg = sum(np.degrees(np.arccos(np.clip((np.trace(rots[i].T @ rots[i + 1]) - 1) / 2, -1, 1)))
                  for i in range(S - 1))
    dyn_frac = ras["excl_raw"].reshape(S, -1).mean(1)
    occ_hidden = ras["M_dyn"] & ras["G_static"] & ~ras["V_vis"]
    npx = lambda m: int(m.sum())  # noqa: E731
    return dict(
        seq=seq.name, static_seq=seq.is_static, frames=[int(i) for i in idx],
        ts=[f.ts for f in ras["frames"]],
        motion_path_m=float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()),
        motion_rot_deg=float(rot_deg),
        static_covis=float(np.mean(covis)),
        static_view_change=float(1 - first_last.sum().item() / max(target[0].sum().item(), 1)),
        dyn_cov_mean=float(dyn_frac.mean()),
        dyn_frames_frac=float((dyn_frac > DYN_FRAME_MIN).mean()),
        Ds_cover=float(ras["Ds_valid"].mean()),
        stale_frac=float(ras["stale"].mean()),
        M_dyn_px=npx(ras["M_dyn"]), R_px=npx(ras["R"]),
        R_over_Mdyn=npx(ras["R"]) / max(npx(ras["M_dyn"]), 1),
        occ_hidden_px=npx(occ_hidden),
        occ_hidden_unsupported=1 - npx(ras["R"] & occ_hidden) / max(npx(occ_hidden), 1),
        M_box_px=npx(ras["M_box"]), R_box_px=npx(ras["R_box"]),
        R_box_vis_px=npx(ras["R_box"] & ras["V_vis"]),
        R_box_over_Mbox=npx(ras["R_box"]) / max(npx(ras["M_box"]), 1),
        mapout_px=npx(ras["dyn_raw"]),
        mapout_excluded_frac=npx(ras["dyn_raw"] & ras["excl_raw"]) / max(npx(ras["dyn_raw"]), 1),
    )


CACHE_KEYS_BOOL = ("V_vis", "dyn_raw", "excl_raw", "M_dyn", "M_box", "G_static", "stale", "D_valid", "R", "R_box")


def subset_raster(ras: dict, sel) -> dict:
    """按帧位置取 raster 的子集 (帧轴 = 0 的数组 / _t 内的数组 / frames 列表)。"""
    sel = list(sel)
    n = len(ras["frames"])
    out = {}
    for k, v in ras.items():
        if k == "_t":
            out[k] = {kk: vv[sel] for kk, vv in v.items()}
        elif k == "frames":
            out[k] = [v[i] for i in sel]
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n:
            out[k] = v[sel]
        else:
            out[k] = v
    return out


def cache_dict(ras: dict, seq_name: str, idx) -> dict:
    """window_rasters 的输出 -> 与 load_window_cache 相同的逐帧结构, 供 tier_cache 使用。"""
    out = dict(D_s=ras["D_s"], D=ras["D"], T_gt_cam=np.stack([f.T_gt_cam for f in ras["frames"]]),
               ts=np.array([f.ts for f in ras["frames"]]),
               rgb=np.array([os.path.join(seq_name, "rgb", os.path.basename(f.rgb)) for f in ras["frames"]]),
               seq=seq_name, frames=np.array(idx))
    out.update({k: ras[k] for k in CACHE_KEYS_BOOL})
    return out


def save_window_cache(path: str, seq_name: str, idx, ras: dict) -> str:
    """冻结窗口的逐帧 GT 缓存 (npz), 返回内容哈希供清单校验。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = dict(
        D_s=ras["D_s"].astype(np.float32), D=ras["D"].astype(np.float32),
        T_gt_cam=np.stack([f.T_gt_cam for f in ras["frames"]]),
        ts=np.array([f.ts for f in ras["frames"]]),
        rgb=np.array([os.path.join(seq_name, "rgb", os.path.basename(f.rgb)) for f in ras["frames"]]),
        seq=np.array(seq_name), frames=np.array(idx),
        **{k: np.packbits(ras[k].astype(bool), axis=-1) for k in CACHE_KEYS_BOOL})
    np.savez_compressed(path, **arrays)
    return content_hash(arrays)


def load_window_cache(path: str, expected_hash: str = None) -> dict:
    z = dict(np.load(path))
    if expected_hash is not None and content_hash(z) != expected_hash:
        raise ValueError(f"{path}: 缓存内容与清单哈希不符, 需按清单重新 freeze")
    out = {k: z[k] for k in ("D_s", "D", "T_gt_cam", "ts", "rgb", "frames")}
    out["seq"] = str(z["seq"])
    for k in CACHE_KEYS_BOOL:
        out[k] = np.unpackbits(z[k], axis=-1, count=bonn_io.W).astype(bool)
    return out


def content_hash(arrays: dict) -> str:
    """数组内容 (按键排序的 dtype / shape / 字节) 的 sha256; 不受 npz 文件时间戳影响。"""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()
