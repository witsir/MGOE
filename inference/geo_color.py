"""基于预测几何的跨帧 RGB 取色 (post-hoc, 不参与前馈)。

目标: 对某个输入条件真正填掉的目标像素, 用**该 arm 自己的预测深度/相机**把像素投到同一
输入集合的其余帧, 只在通过可见性检查的来源观测上取色。照片帧与点云共用这一份颜色数组
(点云按同一像素索引取色), 所以两者不会出现"照片补了、点云没补"的分叉。

与训练损失 `training/loss.geometric_completion` 的区别 (不能直接复用):
  - 训练版来源帧由 GT `support_views` 固定, 且把越界/混入填充的采样也计入损失;
    这里来源帧只由**预测几何**决定, 越界/遮挡/填充污染一律拒绝;
  - 训练版用 GT clean RGB 作为来源颜色; 这里用**实际模型输入**(按条件填充后的图),
    并对来源 mask 与双线性邻域都做排除, 保证不会把填充值当成观测;
  - 这里完全没有 GT 深度/位姿/共视信息。

有效性检查 (所有 arm 用同一套规则与阈值):
  1. 目标深度 > 0; 反投影后投到来源帧需 z > 0 且落在 [0,W-1]x[0,H-1];
  2. 来源帧双线性采样的 4 邻域都必须是有效深度, 且都不在来源 mask 内
     (来源 mask = 该条件实际填掉的区域, M_dyn 或 M_box; raw 为无);
  3. 深度一致性: |z - depth_source(u,v)| <= abs_tol + rel_tol * max(z, depth_source),
     同时拒绝来源深度 <= 0 —— 这条同时承担遮挡检查 (被遮挡的表面深度不一致);
  4. 来源仅限同一输入集合内的其余帧, 不递归使用其他帧的 geo/head 颜色。
  未通过检查只表示"本算法未找到可靠来源", 不是"所有输入都不可见"。

多来源: 逐像素按 (深度残差, -confidence, 来源帧下标) 取最小 (严格小于才替换, 平局保留下标
更小的来源), 完全确定。confidence 只用于平局排序, 不替代几何检查。

算法版本与阈值写进 manifest; 修改规则时同步更新 ALGO_VERSION。
"""

from __future__ import annotations

import colorsys

import numpy as np

ALGO_VERSION = "geo_color_v2"
BLEND_VERSION = "geo_blend_v2"
DEFAULT_ABS_TOL = 0.02   # 模型尺度 (与预测 camera 平移同一单位)
DEFAULT_REL_TOL = 0.05
DEPTH_EPS = 1e-6
RESID_EPS = 1e-9

# 局部颜色校正: 只用目标 mask 外一圈背景估计每个来源帧的受限 gain/bias
DEFAULT_RING_RADIUS = 8
DEFAULT_SMOOTH_RADIUS = 3
DEFAULT_MIN_PAIRS = 64
DEFAULT_GAIN_RANGE = (0.8, 1.25)
DEFAULT_BIAS_RANGE = (-0.08, 0.08)
OVEREXPOSED = 0.98
MIN_RING_VAR = 1e-4


def _bilinear_terms(u, v, h, w):
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    u1 = np.minimum(u0 + 1, w - 1)
    v1 = np.minimum(v0 + 1, h - 1)
    wu = u - u0
    wv = v - v0
    return (u0, v0, u1, v1,
            (1 - wu) * (1 - wv), (1 - wu) * wv, wu * (1 - wv), wu * wv)


def _four_neighbor_mask(mask, u0, v0, u1, v1):
    return mask[v0, u0] | mask[v0, u1] | mask[v1, u0] | mask[v1, u1]


def _four_neighbor_valid(depth, u0, v0, u1, v1):
    return (depth[v0, u0] > 0) & (depth[v0, u1] > 0) & (depth[v1, u0] > 0) & (depth[v1, u1] > 0)


def _bilinear_sample(img, u0, v0, u1, v1, w00, w01, w10, w11):
    """按 `_bilinear_terms` 的坐标/权重约定采样; 标量与 RGB 共用同一实现。

    权重命名严格对应像素位置:
      w00=(u0,v0), w01=(u0,v1), w10=(u1,v0), w11=(u1,v1)。
    深度、confidence 与 RGB 都必须走这里, 不允许在调用处重排索引。
    """
    if img.ndim == 2:
        return (img[v0, u0] * w00 + img[v1, u0] * w01
                + img[v0, u1] * w10 + img[v1, u1] * w11)
    return (img[v0, u0] * w00[..., None] + img[v1, u0] * w01[..., None]
            + img[v0, u1] * w10[..., None] + img[v1, u1] * w11[..., None])


def colorize_from_geometry(depth, extri, intri, images, target_mask, source_mask=None,
                           depth_conf=None, abs_tol=DEFAULT_ABS_TOL, rel_tol=DEFAULT_REL_TOL):
    """对 target_mask 内的像素做跨帧取色, 返回颜色/有效性/来源帧/统计。

    depth      [S,H,W]  float, 模型尺度 (与 extri 平移同一单位), >0 有效
    extri      [S,3,4]  camera-from-world (OpenCV), 与 depth 同一尺度
    intri      [S,3,3]  该分辨率下的内参
    images     [S,H,W,3] float [0,1], **实际模型输入** (按条件填充后的图)
    target_mask[S,H,W]  bool, 本条件实际填掉的区域 (raw 为全 False)
    source_mask[S,H,W]  bool 或 None, 采样来源时必须排除的填充区域 (通常同 target_mask)
    depth_conf [S,H,W]  float 或 None, 仅用于来源平局排序

    -> dict:
      color          [S,H,W,3] float32, 未补位置保留模型输入 (不是伪造颜色)
      valid          [S,H,W] bool, 本帧该像素是否取到可靠来源
      source_frame   [S,H,W] int16, 来源在输入集合中的下标; 无效为 -1
      residual       [S,H,W] float32, 所用来源的深度残差; 无效为 nan
      n_sources      [S,H,W] uint8, 通过检查的来源数
      stats          dict, 含逐帧目标/有效数与候选拒绝计数
    """
    depth = np.asarray(depth, dtype=np.float64)
    extri = np.asarray(extri, dtype=np.float64)
    intri = np.asarray(intri, dtype=np.float64)
    images = np.asarray(images, dtype=np.float32)
    target_mask = np.asarray(target_mask, dtype=bool)
    S, H, W = depth.shape
    assert images.shape == (S, H, W, 3), f"images 形状 {images.shape} 与 {S,H,W} 不符"
    assert target_mask.shape == (S, H, W)
    assert extri.shape == (S, 3, 4) and intri.shape == (S, 3, 3)
    src_mask = np.zeros((S, H, W), bool) if source_mask is None else np.asarray(source_mask, bool)
    assert src_mask.shape == (S, H, W)
    conf = None if depth_conf is None else np.asarray(depth_conf, dtype=np.float64)
    if conf is not None:
        assert conf.shape == (S, H, W)

    color = images.copy()
    valid = np.zeros((S, H, W), bool)
    source_frame = np.full((S, H, W), -1, np.int16)
    residual = np.full((S, H, W), np.nan, np.float32)
    n_sources = np.zeros((S, H, W), np.uint8)
    per_frame = []

    vv, uu = np.mgrid[0:H, 0:W]
    uu = uu.ravel().astype(np.float64)
    vv = vv.ravel().astype(np.float64)
    pix = np.stack([uu, vv, np.ones_like(uu)], -1)  # [N,3]

    for i in range(S):
        st = {"frame_index": int(i), "n_target": int(target_mask[i].sum()),
              "n_valid": 0, "n_geo_missing": 0,
              "candidate_checks": 0, "rejected_out_of_bounds": 0, "rejected_source_mask": 0,
              "rejected_depth_invalid": 0, "rejected_depth_inconsistent": 0}
        if st["n_target"] == 0:
            per_frame.append(st)
            continue
        ys, xs = target_mask[i].nonzero()
        d = depth[i, ys, xs]
        target_ok = d > 0
        pix_t = np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones_like(xs, dtype=np.float64)], -1)
        # camera-from-world (R,t): X = R^T (x_cam - t)
        R_i, t_i = extri[i, :, :3], extri[i, :, 3]
        cam = (pix_t @ np.linalg.inv(intri[i]).T) * d[:, None]
        X = (cam - t_i) @ R_i  # 行向量: (R^T (cam - t))^T = (cam - t) R

        n = len(ys)
        best_resid = np.full(n, np.inf)
        best_conf = np.full(n, -np.inf)
        best_src = np.full(n, -1, np.int64)
        best_color = np.zeros((n, 3), np.float32)
        count_src = np.zeros(n, np.int64)
        reject = {k: np.zeros(n, np.int64) for k in
                  ("oob", "mask", "depth_invalid", "depth_inconsistent")}
        candidate = np.zeros(n, np.int64)

        for t in range(S):
            if t == i:
                continue
            candidate[target_ok] += 1
            R_t, t_t = extri[t, :, :3], extri[t, :, 3]
            K_t = intri[t]
            x_cam = X @ R_t.T + t_t
            z = x_cam[:, 2]
            in_front = z > DEPTH_EPS
            uv = x_cam @ K_t.T
            u = np.divide(uv[:, 0], z, out=np.full(n, np.nan), where=in_front)
            v = np.divide(uv[:, 1], z, out=np.full(n, np.nan), where=in_front)
            inb = target_ok & in_front & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
            # 非目标像素也参与计数? 只对 target_mask 内像素统计
            reject["oob"] += target_ok & ~inb

            idx = np.flatnonzero(inb)
            if idx.size:
                ui, vi = u[idx], v[idx]
                u0, v0, u1, v1, w00, w01, w10, w11 = _bilinear_terms(ui, vi, H, W)
                hit_mask = _four_neighbor_mask(src_mask[t], u0, v0, u1, v1)
                depth_ok = _four_neighbor_valid(depth[t], u0, v0, u1, v1)
                d_src = _bilinear_sample(depth[t], u0, v0, u1, v1,
                                         w00, w01, w10, w11)
                z_i = z[idx]
                limit = abs_tol + rel_tol * np.maximum(z_i, d_src)
                resid = np.abs(z_i - d_src)
                consistent = depth_ok & (d_src > 0) & (resid <= limit)
                # 统计拒绝原因 (来源 mask 与双线性污染合并为一类)
                reject["mask"][idx] += hit_mask
                reject["depth_invalid"][idx] += ~depth_ok
                reject["depth_inconsistent"][idx] += depth_ok & ~consistent

                use = (~hit_mask) & consistent
                use_idx = idx[use]
                if use_idx.size:
                    c = _bilinear_sample(images[t], u0[use], v0[use], u1[use], v1[use],
                                         w00[use], w01[use], w10[use], w11[use])
                    r = resid[use]
                    if conf is None:
                        q = np.zeros(use_idx.size)
                    else:
                        q = _bilinear_sample(conf[t], u0[use], v0[use], u1[use], v1[use],
                                             w00[use], w01[use], w10[use], w11[use])
                    better = (r < best_resid[use_idx] - RESID_EPS) | (
                        (np.abs(r - best_resid[use_idx]) <= RESID_EPS) & (q > best_conf[use_idx] + 1e-12))
                    pick = use_idx[better]
                    best_resid[pick] = r[better]
                    best_conf[pick] = q[better]
                    best_src[pick] = t
                    best_color[pick] = c[better]
                    count_src[use_idx] += 1

        filled = best_src >= 0
        if filled.any():
            color[i, ys[filled], xs[filled]] = np.clip(best_color[filled], 0, 1)
            valid[i, ys[filled], xs[filled]] = True
            source_frame[i, ys[filled], xs[filled]] = best_src[filled].astype(np.int16)
            residual[i, ys[filled], xs[filled]] = best_resid[filled].astype(np.float32)
            n_sources[i, ys[filled], xs[filled]] = np.minimum(count_src[filled], 255).astype(np.uint8)
        st.update(
            n_valid=int(filled.sum()), n_geo_missing=int(st["n_target"] - filled.sum()),
            candidate_checks=int(candidate.sum()),
            rejected_out_of_bounds=int(reject["oob"].sum()),
            rejected_source_mask=int(reject["mask"].sum()),
            rejected_depth_invalid=int(reject["depth_invalid"].sum()),
            rejected_depth_inconsistent=int(reject["depth_inconsistent"].sum()))
        per_frame.append(st)

    total_target = sum(s["n_target"] for s in per_frame)
    total_valid = sum(s["n_valid"] for s in per_frame)
    stats = {
        "algorithm": ALGO_VERSION,
        "abs_tol": float(abs_tol), "rel_tol": float(rel_tol),
        "depth_eps": DEPTH_EPS,
        "source_rule": "other input frames only; 4-neighbor mask/depth checks; "
                       "best (residual, -conf, source index); confidence only tie-break",
        "n_frames": S, "n_target": total_target, "n_geo_valid": total_valid,
        "geo_coverage": (total_valid / total_target) if total_target else None,
        "n_geo_missing": total_target - total_valid,
        "per_frame": per_frame,
    }
    return {"color": color, "valid": valid, "source_frame": source_frame,
            "residual": residual, "n_sources": n_sources, "stats": stats}


def _dilate2d(mask, r):
    """二值膨胀 (分离式, 不依赖 cv2)。"""
    out = mask.copy()
    m = mask.copy()
    for k in range(1, int(r) + 1):
        out[:, k:] |= m[:, :-k]
        out[:, :-k] |= m[:, k:]
    m = out.copy()
    for k in range(1, int(r) + 1):
        out[k:, :] |= m[:-k, :]
        out[:-k, :] |= m[k:, :]
    return out


def _box_sum(a, r):
    """(2r+1)x(2r+1) 窗口和; a 可为 [H,W] 或 [H,W,C]。零填充 + 积分图。"""
    r = int(r)
    if r <= 0:
        return a.astype(np.float64)
    pad = [(r, r), (r, r)] + [(0, 0)] * (a.ndim - 2)
    p = np.pad(a.astype(np.float64), pad)
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, [(1, 0), (1, 0)] + [(0, 0)] * (a.ndim - 2))
    h, w = a.shape[:2]
    k = 2 * r + 1
    return c[k:k + h, k:k + w] - c[0:h, k:k + w] - c[k:k + h, 0:w] + c[0:h, 0:w]


def _fit_affine(source_rgb, target_rgb, gain_range, bias_range):
    """逐通道 target ≈ gain * source + bias; 方差不足时只估计偏移。"""
    gain = np.ones(3)
    bias = np.zeros(3)
    for c in range(3):
        s, t = source_rgb[:, c].astype(np.float64), target_rgb[:, c].astype(np.float64)
        var = float(np.var(s))
        if var > MIN_RING_VAR:
            gain[c] = float(np.cov(s, t, ddof=0)[0, 1] / var)
        else:
            gain[c] = 1.0
        bias[c] = float(np.mean(t) - gain[c] * np.mean(s))
        gain[c] = float(np.clip(gain[c], gain_range[0], gain_range[1]))
        bias[c] = float(np.clip(bias[c], bias_range[0], bias_range[1]))
    return gain, bias


def harmonize_geo(depth, extri, intri, images, target_mask, geo_color, geo_valid,
                  geo_source, source_mask=None, depth_conf=None,
                  abs_tol=DEFAULT_ABS_TOL, rel_tol=DEFAULT_REL_TOL,
                  ring_radius=DEFAULT_RING_RADIUS, smooth_radius=DEFAULT_SMOOTH_RADIUS,
                  min_pairs=DEFAULT_MIN_PAIRS, gain_range=DEFAULT_GAIN_RANGE,
                  bias_range=DEFAULT_BIAS_RANGE):
    """局部颜色校正 + 窄范围接缝修饰; 只改补色区域, 不扩大 geo 有效覆盖。

    参照只取目标 mask 外一圈背景 (不含 mask 内前景)。对每个 (目标帧 i, 来源帧 t):
      1. 用预测几何把 ring 像素投到来源帧, 复用与取色相同的可见性/来源 mask/深度一致性检查;
      2. 排除目标或来源过曝像素;
      3. 拟合受限的逐通道 gain/bias (target ≈ gain*source+bias); 对应不足或拟合变差时保留原结果;
      4. 对 valid 像素施加校正, 再只对"校正量"做窄范围平滑 (不模糊图像纹理, 不与填充灰色混合)。

    -> dict(color=geo_blend, stats, transforms)
    """
    depth = np.asarray(depth, dtype=np.float64)
    extri = np.asarray(extri, dtype=np.float64)
    intri = np.asarray(intri, dtype=np.float64)
    images = np.asarray(images, dtype=np.float32)
    target_mask = np.asarray(target_mask, bool)
    geo_color = np.asarray(geo_color, dtype=np.float32)
    geo_valid = np.asarray(geo_valid, bool)
    geo_source = np.asarray(geo_source)
    S, H, W = depth.shape
    src_mask = np.zeros((S, H, W), bool) if source_mask is None else np.asarray(source_mask, bool)
    conf = None if depth_conf is None else np.asarray(depth_conf, dtype=np.float64)
    over = images.max(axis=-1) >= OVEREXPOSED

    corrected = geo_color.copy()
    source_stats, per_frame = [], []
    n_pairs_all = 0
    n_corr_all = 0
    n_ident_all = 0

    for i in range(S):
        if not target_mask[i].any():
            per_frame.append({"frame_index": int(i), "ring_px": 0, "n_pairs": 0,
                              "n_corrected_sources": 0, "n_identity_sources": 0,
                              "mean_abs_delta": 0.0})
            continue
        ring = _dilate2d(target_mask[i], ring_radius) & ~target_mask[i] & (depth[i] > 0) & ~over[i]
        ys, xs = ring.nonzero()
        st = {"frame_index": int(i), "ring_px": int(ring.sum()), "n_pairs": 0,
              "n_corrected_sources": 0, "n_identity_sources": 0, "mean_abs_delta": 0.0}
        if ys.size:
            d = depth[i][ys, xs]
            pix = np.stack([xs.astype(np.float64), ys.astype(np.float64),
                            np.ones_like(xs, dtype=np.float64)], -1)
            R_i, t_i = extri[i, :, :3], extri[i, :, 3]
            cam = (pix @ np.linalg.inv(intri[i]).T) * d[:, None]
            X = (cam - t_i) @ R_i
            target_rgb = images[i][ys, xs]
            for t in range(S):
                if t == i:
                    continue
                R_t, t_t = extri[t, :, :3], extri[t, :, 3]
                x_cam = X @ R_t.T + t_t
                z = x_cam[:, 2]
                in_front = z > DEPTH_EPS
                uv = x_cam @ intri[t].T
                u = np.divide(uv[:, 0], z, out=np.full(len(ys), np.nan), where=in_front)
                v = np.divide(uv[:, 1], z, out=np.full(len(ys), np.nan), where=in_front)
                ok = in_front & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
                idx = np.flatnonzero(ok)
                if not idx.size:
                    continue
                u0, v0, u1, v1, w00, w01, w10, w11 = _bilinear_terms(u[idx], v[idx], H, W)
                hit = _four_neighbor_mask(src_mask[t], u0, v0, u1, v1)
                depth_ok = _four_neighbor_valid(depth[t], u0, v0, u1, v1)
                d_src = _bilinear_sample(depth[t], u0, v0, u1, v1,
                                         w00, w01, w10, w11)
                z_i = z[idx]
                resid = np.abs(z_i - d_src)
                consistent = depth_ok & (d_src > 0) & (
                    resid <= abs_tol + rel_tol * np.maximum(z_i, d_src))
                use = (~hit) & consistent
                use_idx = idx[use]
                if use_idx.size < min_pairs:
                    source_stats.append({"frame_index": int(i), "source_index": int(t),
                                         "n_pairs": int(use_idx.size), "corrected": False})
                    st["n_identity_sources"] += 1
                    continue
                s_rgb = _bilinear_sample(images[t], u0[use], v0[use], u1[use], v1[use],
                                         w00[use], w01[use], w10[use], w11[use])
                t_rgb = target_rgb[use_idx]
                keep = (s_rgb.max(axis=1) < OVEREXPOSED) & (t_rgb.max(axis=1) < OVEREXPOSED)
                s_rgb, t_rgb = s_rgb[keep], t_rgb[keep]
                if s_rgb.shape[0] < min_pairs:
                    source_stats.append({"frame_index": int(i), "source_index": int(t),
                                         "n_pairs": int(s_rgb.shape[0]), "corrected": False})
                    st["n_identity_sources"] += 1
                    continue
                gain, bias = _fit_affine(s_rgb, t_rgb, gain_range, bias_range)
                before = float(np.mean(np.abs(s_rgb - t_rgb)))
                after = float(np.mean(np.abs(s_rgb * gain + bias - t_rgb)))
                usable = after <= before
                if usable:
                    m = geo_valid[i] & (geo_source[i] == t)
                    corrected[i][m] = np.clip(geo_color[i][m] * gain + bias, 0, 1)
                    st["n_corrected_sources"] += 1
                    n_corr_all += 1
                else:
                    st["n_identity_sources"] += 1
                    n_ident_all += 1
                st["n_pairs"] += int(s_rgb.shape[0])
                n_pairs_all += int(s_rgb.shape[0])
                source_stats.append({"frame_index": int(i), "source_index": int(t),
                                     "n_pairs": int(s_rgb.shape[0]),
                                     "gain": [float(x) for x in gain],
                                     "bias": [float(x) for x in bias],
                                     "corrected": bool(usable),
                                     "resid_before": before, "resid_after": after})
        delta_i = (corrected[i] - geo_color[i]).astype(np.float32)
        if smooth_radius > 0 and geo_valid[i].any():
            w = _box_sum(geo_valid[i].astype(np.float64), smooth_radius)
            ds = _box_sum(delta_i * geo_valid[i][..., None], smooth_radius)
            sm = np.divide(ds, np.maximum(w, 1.0)[..., None],
                           out=np.zeros_like(ds), where=w[..., None] > 0)
            blended = np.clip(geo_color[i] + sm.astype(np.float32), 0, 1)
            blended[~geo_valid[i]] = geo_color[i][~geo_valid[i]]
            corrected[i] = blended
        st["mean_abs_delta"] = float(np.mean(np.abs(corrected[i][geo_valid[i]]
                                                    - geo_color[i][geo_valid[i]]))) \
            if geo_valid[i].any() else 0.0
        per_frame.append(st)

    stats = {
        "algorithm": BLEND_VERSION,
        "ring_radius": int(ring_radius), "smooth_radius": int(smooth_radius),
        "min_pairs": int(min_pairs), "gain_range": [float(x) for x in gain_range],
        "bias_range": [float(x) for x in bias_range], "overexposed_threshold": OVEREXPOSED,
        "source_rule": "ring outside target mask only; same visibility/source-mask/depth checks; "
                       "per-(target,source) gain+bias; identity if insufficient or worse",
        "n_pairs": int(n_pairs_all), "n_corrected_sources": int(n_corr_all),
        "n_identity_sources": int(n_ident_all), "per_frame": per_frame, "sources": source_stats,
        "note": "correction applied only to valid geo pixels; coverage unchanged; "
                "no alpha blending with the mean-fill input",
    }
    return {"color": corrected, "stats": stats}


def compose_layers(input_rgb, geo_rgb, geo_valid, target_mask, comp_rgb=None,
                   geo_blend_rgb=None):
    """input / geo / head / geo+head 四层后处理合成; 不改变几何。

    规则:
      input  = 实际模型输入
      geo    = input 的 mask 外用 input; mask 内用有效 geo 颜色; 其余保留 input(缺失)
      head   = input 的 mask 外用 input; mask 内用 comp_rgb (无 head 时不输出)
      hybrid = geo 优先; geo 缺失的 mask 像素用 comp_rgb 补 (无 head 时不输出)
    """
    input_rgb = np.asarray(input_rgb, dtype=np.float32)
    geo_rgb = np.asarray(geo_rgb, dtype=np.float32)
    geo_valid = np.asarray(geo_valid, dtype=bool)
    target_mask = np.asarray(target_mask, dtype=bool)
    geo = input_rgb.copy()
    fill = target_mask & geo_valid
    geo[fill] = geo_rgb[fill]
    out = {"input": input_rgb, "geo": np.clip(geo, 0, 1)}
    base = out["geo"]
    target = int(target_mask.sum())
    stats = {"n_target_px": target, "n_geo_valid": int(fill.sum()),
             "n_geo_missing": target - int(fill.sum())}
    if geo_blend_rgb is not None:
        gb = input_rgb.copy()
        gb[fill] = np.clip(np.asarray(geo_blend_rgb, dtype=np.float32)[fill], 0, 1)
        out["geo_blend"] = gb
        base = out["geo_blend"]
        stats["n_geo_blend_valid"] = int(fill.sum())
    if comp_rgb is not None:
        comp = np.clip(np.asarray(comp_rgb, dtype=np.float32), 0, 1)
        head = input_rgb.copy()
        head[target_mask] = comp[target_mask]
        hybrid = base.copy()
        missing = target_mask & ~geo_valid
        hybrid[missing] = comp[missing]
        out.update(head=head, hybrid=np.clip(hybrid, 0, 1))
        stats.update(n_head_filled=target, n_hybrid_from_head=int(missing.sum()),
                     n_hybrid_missing=0)  # head 覆盖全部剩余 mask 像素
    else:
        stats["n_final_missing"] = stats["n_geo_missing"]
    if comp_rgb is not None:
        stats["n_final_missing"] = 0
    return out, stats


def cloud_color_fields(depth, extri, intri, images, target_mask, depth_conf=None,
                       abs_tol=DEFAULT_ABS_TOL, rel_tol=DEFAULT_REL_TOL,
                       blend=True, ring_radius=DEFAULT_RING_RADIUS,
                       smooth_radius=DEFAULT_SMOOTH_RADIUS,
                       min_pairs=DEFAULT_MIN_PAIRS):
    """generic infer 用: 生成可直接塞进 cloud.npz 的 geo/geo_blend 颜色字段。

    返回 dict:
      extra   {rgb_geo, rgb_geo_blend?, geo_valid, geo_source, geo_n_sources, geo_residual}
      layers  compose_layers 的 float [0,1] 图层 (供 2D 外观图)
      stats   写入 manifest 的算法/覆盖/校正统计
    数据语义与 Bonn 的 `bonn_window` 相同: images 是实际模型输入 (填充后), target_mask
    是实际填掉的区域; 不使用 GT。
    """
    target_mask = np.asarray(target_mask, dtype=bool)
    geo = colorize_from_geometry(
        depth, extri, intri, images, target_mask, source_mask=target_mask,
        depth_conf=depth_conf, abs_tol=abs_tol, rel_tol=rel_tol)
    blend_out = None
    if blend and bool(target_mask.any()):
        blend_out = harmonize_geo(
            depth, extri, intri, images, target_mask, geo["color"], geo["valid"],
            geo["source_frame"], source_mask=target_mask, depth_conf=depth_conf,
            abs_tol=abs_tol, rel_tol=rel_tol, ring_radius=ring_radius,
            smooth_radius=smooth_radius, min_pairs=min_pairs)
    layers, compose = compose_layers(
        images, geo["color"], geo["valid"], target_mask,
        geo_blend_rgb=None if blend_out is None else blend_out["color"])

    def u8(x):
        return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)

    extra = {
        "rgb_geo": u8(layers["geo"]),
        "geo_valid": geo["valid"],
        "geo_source": geo["source_frame"],
        "geo_n_sources": geo["n_sources"],
        "geo_residual": geo["residual"],
    }
    if "geo_blend" in layers:
        extra["rgb_geo_blend"] = u8(layers["geo_blend"])
    stats = {
        "geo": geo["stats"],
        "geo_blend": (blend_out["stats"] if blend_out is not None else
                      {"algorithm": "disabled", "note": "blend disabled or no target"}),
        "compose": compose,
    }
    return {"extra": extra, "layers": layers, "source": geo["source_frame"],
            "stats": stats}


def source_palette(n_frames: int) -> list:
    """来源帧的确定性离散色 (RGB 0..255); 无效来源用黑色。"""
    out = []
    for t in range(n_frames):
        r, g, b = colorsys.hsv_to_rgb((t * 0.61803398875) % 1.0, 0.75, 0.95)
        out.append((int(r * 255), int(g * 255), int(b * 255)))
    return out


def render_source_map(source_frame, valid=None, palette=None):
    """[H,W] int16 来源帧下标 -> RGB uint8; 无效 (-1 或 valid=False) 为黑。"""
    src = np.asarray(source_frame)
    h, w = src.shape
    out = np.zeros((h, w, 3), np.uint8)
    ok = src >= 0 if valid is None else (np.asarray(valid, bool) & (src >= 0))
    if palette is None:
        palette = source_palette(max(int(src.max()) + 1 if src.size else 0, 1))
    for t in range(len(palette)):
        m = ok & (src == t)
        if m.any():
            out[m] = palette[t]
    return out
