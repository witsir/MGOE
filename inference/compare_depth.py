"""两个(或多个)臂的深度图并排比较, **共用一把标尺**。

要回答的问题: A3 把 mask 掉的前景直接压平到背景了, 而 A0 还在那儿重建出一个人形 —— 这个
差别肉眼能不能一眼看出来, 并且看出来的是真差别。

为什么不能直接看 `frames/depth/*.png`
------------------------------------
那些图是**逐帧各自按 2/98 分位归一**后上色的 (panel.py:colorize_depth), 纯粹为了单帧好看。
两个臂的同一帧各自拉伸到自己的动态范围, 颜色**互不可比**: 前景被压平会让该帧的深度直方图
整个变窄, 归一化再把它拉回满量程, 于是"塌陷"这件事在图上被抹掉了。本脚本给所有面板配
**同一个 vmin/vmax + 同一根 colorbar**, 差异才留在图上。

两条口径纪律
------------
1. **共享标尺之前必须先对齐尺度。** VGGT 的预测只到相似变换那一级 (gauge 自由度), 不同
   ckpt 的"一个单位"不一样长。直接共用 colorbar 会把 gauge 差异整片读成深度差异 (实测量级
   可达 3%, 见 inference/README.md「量化比较两份点云」)。这里只需要标量 scale: 用**非遮挡
   区**的深度中位数比值把对比臂套到参照臂上, 因子打进图注与 JSON。遮挡区被排除在拟合之外,
   否则待观察的现象自己参与了定标。
2. **深度从 cloud.npz 反解, 不重跑推理。** xyz 是归一化后的世界点, 配 extri + norm_center /
   norm_scale 能精确还原每帧的相机系 z。前提是点云覆盖完整光栅 (n_points == S*H*W);
   `n_dropped_nonfinite` 非 0 的运行会破坏 reshape, 直接 fail-fast 而不是错位对齐。

用法 (vggt env; 需要 cv2, occam_viser 里没有):

    python -m inference.compare_depth \\
        tmp/inference_out/breakdance-flare__A0stock__fill-mean__n16__dil5 \\
        tmp/inference_out/breakdance-flare__A3__fill-mean__n16__dil5 \\
        --out tmp/cmp.png

第一份是**参照臂**: 标尺范围与尺度对齐都以它为准。输出每帧一行:

    [参照 depth | 对比 depth | ... | 相对差异] + 右侧共享 colorbar

差异面板是 `(d_对比 - d_参照) / d_参照`, 走自己那根双向 colorbar (蓝 = 对比臂更近,
红 = 更远), 因为它的量纲和深度不同, 不能共用同一把尺。

Bonn 窗口 (有 GT) 走 `build_figure_gt`: 两臂都对齐到 GT 尺度, 标尺从 GT 分位定,
差异列换成逐臂的 (pred − D_s)/D_s 误差图, 详见 inference/bonn_window.py。
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

# 深度色标: 与 panel.py 同一个 TURBO, 只是范围从"逐帧 2/98"换成"全局共享"
DEPTH_CMAP = cv2.COLORMAP_TURBO
# 差异面板的双向饱和点: ±25% 相对深度差
DIFF_SPAN = 0.25
BAR_W = 76  # colorbar 宽 (含刻度文字)


def load_depth(run: str) -> dict:
    """run 目录 (或 cloud.npz 路径) -> {depth [S,H,W], occ [S,H,W] bool, name, meta}。"""
    npz_path = run if run.endswith(".npz") else os.path.join(run, "cloud.npz")
    assert os.path.isfile(npz_path), f"找不到 cloud.npz: {npz_path}"
    z = np.load(npz_path)
    H, W = (int(v) for v in z["hw"])
    extri = z["extri"].astype(np.float64)  # [S,3,4] camera-from-world
    S = extri.shape[0]
    xyz = z["xyz"].astype(np.float64)
    assert xyz.shape[0] == S * H * W, (
        f"{npz_path}: 点数 {xyz.shape[0]} != S*H*W = {S}*{H}*{W} = {S * H * W}。"
        "该运行丢过非有限点 (manifest 的 n_dropped_nonfinite != 0), 光栅顺序已断, "
        "无法反解成深度图 —— 重跑那次 infer 再比。"
    )
    # 反归一化回模型尺度, 再投到各自相机系取 z
    world = xyz.reshape(S, H * W, 3) * float(z["norm_scale"]) + z["norm_center"]
    R, t = extri[:, :, :3], extri[:, :, 3]
    depth = (np.einsum("sij,snj->sni", R, world) + t[:, None, :])[..., 2]
    return {
        "name": os.path.basename(os.path.abspath(os.path.dirname(npz_path))),
        "depth": depth.reshape(S, H, W),
        "occ": z["occ_flag"].reshape(S, H, W).astype(bool),
        "rgb": z["rgb_input"].reshape(S, H, W, 3),
        "path": npz_path,
    }


def fit_scale(ref: dict, other: dict) -> float:
    """只用**非遮挡区**的有效深度拟一个标量, 把 other 套到 ref 的尺度上。"""
    a, b = ref["depth"], other["depth"]
    assert a.shape == b.shape, (
        f"两份运行的形状不同 {a.shape} vs {b.shape} —— 序列/抽帧/分辨率必须一致才能逐帧比"
    )
    m = (~ref["occ"]) & np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if not m.any():
        return 1.0
    return float(np.median(a[m] / b[m]))


def _colorize(depth, vmin, vmax):
    d = np.clip((np.nan_to_num(depth, nan=vmin) - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    return cv2.applyColorMap((d * 255).astype(np.uint8), DEPTH_CMAP)


def _diverging_lut():
    """蓝-白-红 256 级 BGR LUT (cv2 没有 coolwarm, 自己搭)。"""
    t = np.linspace(-1.0, 1.0, 256)[:, None]
    cold = np.array([[0.90, 0.35, 0.10]])  # BGR 蓝
    warm = np.array([[0.15, 0.20, 0.90]])  # BGR 红
    w = np.abs(t)
    return np.clip((1 - w) + w * np.where(t < 0, cold, warm), 0, 1) * 255


def _colorize_diff(rel, span=DIFF_SPAN):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t = np.clip(np.nan_to_num(rel) / span, -1, 1)
    idx = ((t + 1) * 127.5).astype(np.uint8)
    return _diverging_lut()[idx].astype(np.uint8)


def _outline(img, occ, color=(255, 255, 255)):
    """遮挡区描边 —— 不填色, 免得挡住待观察的那块深度。"""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edge = cv2.morphologyEx(occ.astype(np.uint8), cv2.MORPH_GRADIENT, k) > 0
    out = img.copy()
    out[edge] = color
    return out


def _label(img, text, org=(8, 20)):
    out = img.copy()
    for c, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, th, cv2.LINE_AA)
    return out


def _bar(h, vmin, vmax, cmap_fn, fmt="{:.2f}", title=""):
    """竖直 colorbar: 渐变条 + 5 档刻度 + 顶栏标题。"""
    strip_w, pad, top = 18, 6, 22  # top = 给标题留的行高, 否则标题压住最高档刻度
    hs = h - top - 6
    grad = np.linspace(1, 0, hs)[:, None].repeat(strip_w, 1)
    bar = np.zeros((h, BAR_W, 3), np.uint8)
    bar[top:top + hs, pad:pad + strip_w] = cmap_fn(grad)
    for f in np.linspace(0, 1, 5):
        y = top + int(round((1 - f) * (hs - 1)))
        cv2.line(bar, (pad, y), (pad + strip_w - 1, y), (255, 255, 255), 1)
        cv2.putText(bar, fmt.format(vmin + f * (vmax - vmin)),
                    (pad + strip_w + 3, min(max(y + 4, 10), h - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    if title:
        cv2.putText(bar, title, (pad, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def occ_vs_bg(depth, occ):
    """遮挡区 / 非遮挡区 的深度中位数与比值 —— 图旁边配的那个数, 尺度无关。"""
    v = np.isfinite(depth) & (depth > 0)
    a, b = occ & v, (~occ) & v
    if not a.any() or not b.any():
        return {"occ_median": None, "bg_median": None, "ratio": None}
    o, g = float(np.median(depth[a])), float(np.median(depth[b]))
    return {"occ_median": o, "bg_median": g, "ratio": o / g}


def build_figure(runs, frames, vmin, vmax, diff=True):
    """runs = [dict(已对齐尺度)]; frames = 帧下标列表 -> (BGR 图, 每帧统计)。"""
    ref = runs[0]
    rows, stats = [], []
    for s in frames:
        cells, row_stat = [], {"frame_index": int(s)}
        for i, r in enumerate(runs):
            img = _outline(_colorize(r["depth"][s], vmin, vmax), ref["occ"][s])
            st = occ_vs_bg(r["depth"][s], ref["occ"][s])
            tag = f"{r['name'][:38]}"
            if st["ratio"] is not None:
                tag += f"   occ/bg={st['ratio']:.3f}"
            cells.append(_label(img, tag))
            row_stat[r["name"]] = st
        if diff and len(runs) > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = (runs[-1]["depth"][s] - ref["depth"][s]) / ref["depth"][s]
            cells.append(_label(_outline(_colorize_diff(rel), ref["occ"][s],
                                         (0, 0, 0)),
                                f"(last-ref)/ref  +/-{DIFF_SPAN:.0%}"))
        rows.append(np.hstack(cells))
        stats.append(row_stat)

    fig = np.vstack(rows)
    h = fig.shape[0]
    bars = [_bar(h, vmin, vmax, lambda g: _colorize(g * (vmax - vmin) + vmin, vmin, vmax),
                 title="depth")]
    if diff and len(runs) > 1:
        bars.append(_bar(h, -DIFF_SPAN, DIFF_SPAN, lambda g: _colorize_diff(g * 2 - 1, 1.0),
                         fmt="{:+.0%}", title="diff"))
    return np.hstack([fig] + bars), stats


def _mask_black(img, ok):
    """无效像素涂黑 —— GT / 误差图里 D_s 无效的像素既不是 0 误差也不是最小深度, 不能上色。"""
    out = img.copy()
    out[~ok] = 0
    return out


def _outline_opt(img, occ, color=(255, 255, 255)):
    return img if occ is None else _outline(img, occ, color)


def _header(width, lines):
    """图顶信息带: 视频/档位/单位/误差定义等说明。ASCII 文本 (cv2.putText 限制)。"""
    lh, pad = 18, 10
    img = np.zeros((lh * len(lines) + pad, width, 3), np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (8, lh * i + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (235, 235, 235), 1, cv2.LINE_AA)
    return img


def build_figure_gt(runs, frames, vmin, vmax, gt_depth, gt_ok, outline=None,
                    lead_cells=None, lead_names=(), err_span=DIFF_SPAN, abs_rel=None,
                    frame_labels=None, header_lines=None):
    """GT 对齐的 Bonn 并排图: [前导格… | 深度×runs | GT(D_s) | 误差×runs] + 两根 colorbar。

    build_figure 的无 GT 变体(两臂互相比)不适合 Bonn: 那里有静态背景 GT D_s, 两臂都按
    eval 口径 (control 区 median(D_s/pred)) 对齐到 **GT 尺度**, 标尺范围由调用方从 GT 有效
    深度分位定 —— 换臂不换尺。前导格 (原图 / mean-fill 输入) 由调用方转成 BGR uint8 传入;
    outline 默认画恢复集合 R; 深度格标注该帧 R 区 abs_rel (与台账同口径的 region_depth),
    误差格是 (pred − GT)/GT 走双向 colorbar。格标签一律 ASCII (cv2.putText 不支持 Unicode)。

    frame_labels: 与完整帧数组等长, 给第一格前缀源帧号 (如 "f00028");
    header_lines: 图顶说明行 (视频/档位/单位/误差定义), 整图宽度。

    -> (BGR 图, 每帧统计)
    """
    abs_rel = abs_rel or {}
    rows, stats = [], []
    for s in frames:
        outline_s = None if outline is None else outline[s]
        cells, row_stat = [], {"frame_index": int(s)}
        for j, (cell, nm) in enumerate(zip(lead_cells or (), lead_names)):
            tag = f"{frame_labels[s]} · {nm}" if (frame_labels is not None and j == 0) else nm
            cells.append(_label(cell[s], tag))
        for r in runs:
            ar = (abs_rel.get(r["name"]) or [None] * r["depth"].shape[0])[s]
            tag = r["name"][:38]
            if ar is not None:
                tag += f"  R.abs_rel={ar:.3f}"
            cells.append(_label(_outline_opt(_colorize(r["depth"][s], vmin, vmax), outline_s), tag))
            row_stat.setdefault("runs", {})[r["name"]] = ar
        cells.append(_label(_outline_opt(_mask_black(_colorize(gt_depth[s], vmin, vmax), gt_ok[s]),
                                        outline_s), "GT D_s (static bg)"))
        for r in runs:
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = (r["depth"][s] - gt_depth[s]) / gt_depth[s]
            cells.append(_label(_outline_opt(_mask_black(_colorize_diff(rel, err_span), gt_ok[s]),
                                             outline_s, (0, 0, 0)),
                                f"err {r['name']}  +/-{err_span:.0%}"))
        rows.append(np.hstack(cells))
        stats.append(row_stat)

    fig = np.vstack(rows)
    h = fig.shape[0]
    bars = [_bar(h, vmin, vmax, lambda g: _colorize(g * (vmax - vmin) + vmin, vmin, vmax),
                 title="depth")]
    bars.append(_bar(h, -err_span, err_span, lambda g: _colorize_diff(g * 2 - 1, 1.0),
                     fmt="{:+.0%}", title="err"))
    out = np.hstack([fig] + bars)
    if header_lines:
        out = np.vstack([_header(out.shape[1], header_lines), out])
    return out, stats


def _pick_frames(S, want, max_rows):
    if want:
        assert all(0 <= w < S for w in want), f"帧下标越界 (共 {S} 帧): {want}"
        return list(want)
    return np.linspace(0, S - 1, min(max_rows, S)).round().astype(int).tolist()


def main(argv=None):
    p = argparse.ArgumentParser(prog="inference.compare_depth", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="运行目录或 cloud.npz; 第一份是参照臂")
    p.add_argument("--out", default="compare_depth.png")
    p.add_argument("--frames", nargs="*", type=int, default=None,
                   help="要画的帧**下标** (0..S-1, 不是源帧号); 默认均匀抽 --max-rows 帧")
    p.add_argument("--max-rows", type=int, default=4)
    p.add_argument("--percentile", nargs=2, type=float, default=[2.0, 98.0],
                   metavar=("LO", "HI"), help="共享标尺的分位范围, 只在参照臂上统计")
    p.add_argument("--no-scale-align", action="store_true",
                   help="不做尺度对齐 (只有确认两臂同尺度时才用; 默认对齐)")
    p.add_argument("--no-diff", action="store_true", help="不画差异列")
    p.add_argument("--json", default=None, help="把逐帧 occ/bg 比值也写一份 JSON")
    a = p.parse_args(argv)

    assert len(a.runs) >= 1, "至少给一份运行"
    runs = [load_depth(r) for r in a.runs]
    ref = runs[0]
    scales = {ref["name"]: 1.0}
    for r in runs[1:]:
        s = 1.0 if a.no_scale_align else fit_scale(ref, r)
        r["depth"] = r["depth"] * s
        scales[r["name"]] = s
        print(f"[cmp] {r['name']}: 尺度对齐因子 x{s:.4f} "
              f"({'关闭' if a.no_scale_align else '非遮挡区中位数比'})")

    # 标尺范围只在参照臂的有效深度上定, 保证换对比臂时标尺不变、两张图之间也可比
    d = ref["depth"]
    v = np.isfinite(d) & (d > 0)
    vmin, vmax = (float(x) for x in np.percentile(d[v], a.percentile))
    frames = _pick_frames(d.shape[0], a.frames, a.max_rows)
    print(f"[cmp] 共享标尺 [{vmin:.3f}, {vmax:.3f}] (参照 {ref['name']} 的 "
          f"{a.percentile[0]:g}/{a.percentile[1]:g} 分位), 画帧下标 {frames}")

    fig, stats = build_figure(runs, frames, vmin, vmax, diff=not a.no_diff)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    cv2.imwrite(a.out, fig, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    print(f"[cmp] -> {a.out}  ({fig.shape[1]}x{fig.shape[0]})")

    for r in runs:
        allf = occ_vs_bg(np.stack([r["depth"][s] for s in frames]),
                         np.stack([ref["occ"][s] for s in frames]))
        ratio = "—" if allf["ratio"] is None else format(allf["ratio"], ".4f")
        print(f"[cmp] {r['name']:<44} occ/bg 深度中位数比 = {ratio}")
    print("[cmp] 读法: 比值 ≈1 ⇒ 遮挡区深度与背景同水平 (前景被压平); "
          "明显 <1 ⇒ 遮挡区仍比背景近, 即填充块被重建成实体。")
    print("[cmp] 这是定性诊断, 不是论文指标 (参照是模型自己的预测, 无 GT)。")

    if a.json:
        with open(a.json, "w") as f:
            json.dump({"runs": [r["path"] for r in runs], "scales": scales,
                       "vmin": vmin, "vmax": vmax, "frames": frames,
                       "per_frame": stats}, f, indent=2, ensure_ascii=False)
        print(f"[cmp] -> {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
