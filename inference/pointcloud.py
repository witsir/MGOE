"""点云: pose_enc -> extri/intri -> depth 反投影 -> 各帧 concat -> 鲁棒归一化 -> npz。

**反投影是唯一路径, 不是选择。** point head 在所有臂上都关着 (enable_point: False,
见 ADR-0014), predictions 里根本没有 world_points, 所以点云只能由「预测 depth + 预测 camera」
反投影得到 —— 这也正是 VGGT 论文主推的 *Ours (Depth + Cam)* 口径。与
training/eval/stress.py:197 及 training/eval/eth3d_pointmap.py:156 同一条路。

各帧的预测都在**第一帧相机系**下, 所以合并 = 直接 concat, 不需要任何配准。

**不做 conf 筛点。** per-point conf 原样存进 npz, 筛选交给 viewer 的滑块。理由: 模型对
mean-fill 灰块区的 depth 天然低 conf, 导出时按 conf 砍点会把「mask 区有没有留下灰块伪影」
这个待观察的现象直接删掉 —— 阈值自己造出「干净」。滑块是可逆的, 而删点不可逆。

归一化只为**视觉可比**, 不声称度量对齐: VGGT 的预测只到相似变换那一级, 每个 ckpt 有自己的
尺度约定, 两个臂的云直接叠会一个大一个小, 读者会误读成重建质量差异。center/scale 写进
npz 与 manifest, 原尺度可完全恢复。
"""

import numpy as np
import torch

import inference._paths  # noqa: F401  (sys.path bootstrap)
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

# 归一化只用「conf 高于中位数」的点算 center/scale, 免得被少量 floater 把尺度拉偏。
NORM_CONF_PERCENTILE = 50.0


def _to_uint8_hwc(x: torch.Tensor) -> np.ndarray:
    """[S,3,H,W] float [0,1] -> [S,H,W,3] uint8。"""
    return (x.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def _cam_to_world(extri: np.ndarray) -> np.ndarray:
    """camera-from-world [S,3,4] (OpenCV) -> world-from-camera [S,3,4]。"""
    R, t = extri[:, :, :3], extri[:, :, 3]
    Rt = np.transpose(R, (0, 2, 1))
    return np.concatenate([Rt, -np.einsum("sij,sj->si", Rt, t)[:, :, None]], axis=2)


def compute_normalization(xyz: np.ndarray, conf: np.ndarray) -> tuple:
    """鲁棒归一化 (center, scale): 只用 conf 高于中位数的点, 防少量 floater 拉偏。

    单独成函数是因为 bonn_window 要给**两份**云套同一组 (center, scale) (参照臂定规范),
    不能各自归一化 —— 各自归一等于各套一个 gauge, 又回到不可比。
    """
    if xyz.shape[0] == 0:
        return np.zeros(3, dtype=np.float32), np.float32(1.0)
    thr = np.percentile(conf, NORM_CONF_PERCENTILE)
    hi = conf >= thr
    ref = xyz[hi] if hi.any() else xyz
    center = np.median(ref, axis=0).astype(np.float32)
    d = np.median(np.linalg.norm(ref - center, axis=1))
    scale = np.float32(d if d > 1e-8 else 1.0)
    return center, scale


def apply_normalization(cloud: dict, center: np.ndarray, scale) -> None:
    """就地归一化点与相机; norm_center / norm_scale 写回, 原尺度可完全恢复。"""
    cloud["xyz"] = ((cloud["xyz"] - center) / scale).astype(np.float32)
    c2w = cloud["cam_to_world"]
    c2w[:, :, 3] = (c2w[:, :, 3] - center) / scale  # 相机跟着点走, 否则画不到一起
    cloud["cam_to_world"] = c2w.astype(np.float32)
    cloud["norm_center"] = center
    cloud["norm_scale"] = np.array(scale, dtype=np.float32)


def apply_similarity(cloud: dict, s: float, R: np.ndarray = None, t: np.ndarray = None) -> None:
    """就地套 y = s·R·x + t (R 缺省为单位阵, t 缺省为 0), **点与相机一起**。

    为什么相机必须跟着: 点云是「预测 depth + 预测 camera」反投影出来的, 相机位姿就是这套
    坐标的定义。只缩放 depth (点) 而不缩相机平移, 会得到「按 GT 尺度量的点 + 模型尺度的相机」
    的混合坐标, 相机与点云不再处于同一相似变换下。Bonn viz 把每臂深度按 eval 口径乘上
    depth_scale s 时, 必须同时把 cam_to_world 的平移乘 s (旋转不变), 否则 viewer 里相机
    与点云的相对位置是错的, 且 compare_clouds 的 sim3 会把这项不一致当成几何差异拟合掉。
    """
    R = np.eye(3) if R is None else np.asarray(R, dtype=np.float64)
    t = np.zeros(3) if t is None else np.asarray(t, dtype=np.float64)
    cloud["xyz"] = (s * (cloud["xyz"] @ R.T) + t).astype(np.float32)
    c2w = cloud["cam_to_world"]
    R_wc, t_wc = c2w[:, :, :3].astype(np.float64), c2w[:, :, 3].astype(np.float64)
    c2w = np.concatenate([np.einsum("ij,sjk->sik", R, R_wc),
                          (s * np.einsum("ij,sj->si", R, t_wc) + t)[:, :, None]], axis=2)
    cloud["cam_to_world"] = c2w.astype(np.float32)


def unproject_predictions(preds: dict) -> dict:
    """preds (B=1) -> 全像素几何缓存 (numpy, 模型原始尺度)。

    DAVIS 批量缓存需要把**完整** depth/pose/point-map 落盘, 供后续四条件比较使用;
    点云只保留有限点, 不能拿来重选 control。这里把反投影集中成一条路径, 免得
    build_pointcloud 与缓存脚本各写一份。
    """
    depth = preds["depth"].float().cpu()  # [1,S,H,W,1]
    S, H, W = depth.shape[1:4]
    extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"].float().cpu(), (H, W))
    extri_np = extri[0].numpy()  # [S,3,4] camera-from-world
    intri_np = intri[0].numpy()  # [S,3,3]
    xyz = unproject_depth_map_to_point_map(depth[0], extri_np, intri_np)  # [S,H,W,3]
    conf = preds["depth_conf"].float()[0].cpu().numpy()  # [S,H,W]
    return {
        "depth": depth[0, ..., 0].numpy(),  # [S,H,W]
        "conf": conf,
        "extri": extri_np,
        "intri": intri_np,
        "world_xyz": xyz,
        "hw": (H, W),
        "cam_to_world": _cam_to_world(extri_np),
    }


def build_pointcloud(preds: dict, seq, normalize: bool = True, extra_pixel_fields=None) -> dict:
    """preds (B=1) + LoadedSequence -> 扁平点云 dict (全是 numpy, 可直接 np.savez)。

    extra_pixel_fields: {name: array [S,H,W,...]} 逐像素颜色/来源字段, 用与 xyz 相同的 keep 过滤;
    配合 `pix_index` (过滤后每个点对应的 S*H*W 扁平像素下标) 保证照片帧与点云颜色严格同源。
    """
    geo = unproject_predictions(preds)
    depth = geo["depth"]
    S, H, W = depth.shape
    extri_np = geo["extri"]
    intri_np = geo["intri"]
    xyz = geo["world_xyz"]
    conf = geo["conf"]

    rgb_input = _to_uint8_hwc(seq.masked_images)  # 着色用 mean-fill 后的输入
    rgb_comp = None
    if "comp_rgb" in preds:  # A3/A4/A6 才有; 另存一路供 viewer 切换, 不作为默认着色
        rgb_comp = (
            preds["comp_rgb"].float()[0].clamp(0, 1).cpu().numpy() * 255
        ).astype(np.uint8)  # [S,H,W,3]

    occ = seq.occ_mask.cpu().numpy()  # [S,H,W] bool
    frame_of_point = np.repeat(np.arange(S, dtype=np.int16), H * W)

    flat_xyz = xyz.reshape(-1, 3).astype(np.float32)
    flat_conf = conf.reshape(-1).astype(np.float32)
    keep = np.isfinite(flat_xyz).all(axis=1) & np.isfinite(flat_conf)
    n_dropped = int((~keep).sum())

    out = {
        "xyz": flat_xyz[keep],
        "conf": flat_conf[keep],
        "rgb_input": rgb_input.reshape(-1, 3)[keep],
        "occ_flag": occ.reshape(-1)[keep],
        "frame_idx": frame_of_point[keep],
        # 过滤后点到 S*H*W 扁平像素的稳定下标: 照片帧/来源图均可按此取同一像素
        "pix_index": np.flatnonzero(keep).astype(np.int64),
        "extri": extri_np.astype(np.float32),
        "intri": intri_np.astype(np.float32),
        "hw": np.array([H, W], dtype=np.int32),
    }
    if rgb_comp is not None:
        out["rgb_comp"] = rgb_comp.reshape(-1, 3)[keep]
    extra_names = []
    for name, arr in (extra_pixel_fields or {}).items():
        a = np.asarray(arr)
        assert a.shape[:3] == (S, H, W), f"extra field {name}: {a.shape} != {(S, H, W)}"
        out[name] = a.reshape(-1, *a.shape[3:])[keep]
        extra_names.append(name)

    out["cam_to_world"] = _cam_to_world(extri_np).astype(np.float32)

    center = np.zeros(3, dtype=np.float32)
    scale = np.float32(1.0)
    if normalize and out["xyz"].shape[0] > 0:
        center, scale = compute_normalization(out["xyz"], out["conf"])
        apply_normalization(out, center, scale)
    if "norm_center" not in out:  # normalize=False 时也要写默认值: compare_* 反解依赖这两个键
        out["norm_center"] = center
        out["norm_scale"] = np.array(scale, dtype=np.float32)

    out["_meta"] = {
        "n_points": int(out["xyz"].shape[0]),
        "n_dropped_nonfinite": n_dropped,
        "norm_center": center.tolist(),
        "norm_scale": float(scale),
        "has_comp_rgb": rgb_comp is not None,
        "extra_pixel_fields": extra_names,
        "conf_min": float(out["conf"].min()) if out["conf"].size else float("nan"),
        "conf_max": float(out["conf"].max()) if out["conf"].size else float("nan"),
    }
    return out


def save_npz(path: str, cloud: dict) -> None:
    arrays = {k: v for k, v in cloud.items() if not k.startswith("_")}
    np.savez(path, **arrays)
