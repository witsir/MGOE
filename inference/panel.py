"""2D 快检拼图: 每帧一行 `clean | masked | comp_rgb? | depth`。

用途是**批量筛序列时的目视 triage** —— 50 个序列的点云不可能一个个开 viser 看, 先扫拼图
挑出值得细看的。不是论文主视觉。

深度着色与 历史 completion transfer 实现 的 colorize_depth 同形 (2/98 分位
归一 + TURBO), 这里独立实现是因为 training/eval 侧只读不改、也不值得为 20 行做跨目录 import。
它是展示代码, 不是几何口径, 漂移无害。
"""

import os

import cv2
import numpy as np


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    """[H,W] float -> BGR uint8 (2/98 分位裁剪后 TURBO 上色)。"""
    d = depth.astype(np.float32)
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    return cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def _rgb_to_bgr_u8(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype == np.uint8:  # source map 等已经是 0..255
        return a[..., ::-1].copy()
    return (np.clip(a, 0, 1) * 255).astype(np.uint8)[..., ::-1]


def build_panel(seq, preds, max_rows: int = 8) -> tuple:
    """-> (panel BGR uint8, 列名字符串)。max_rows 封顶行数, 帧多时均匀抽。"""
    depth = preds["depth"].float()[0, ..., 0].cpu().numpy()  # [S,H,W]
    comp = None
    if "comp_rgb" in preds:
        comp = preds["comp_rgb"].float()[0].clamp(0, 1).cpu().numpy()  # [S,H,W,3]

    clean = seq.images.permute(0, 2, 3, 1).numpy()
    masked = seq.masked_images.permute(0, 2, 3, 1).numpy()

    S = clean.shape[0]
    rows_idx = np.linspace(0, S - 1, min(max_rows, S)).round().astype(int)
    rows = []
    for s in rows_idx:
        cells = [_rgb_to_bgr_u8(clean[s]), _rgb_to_bgr_u8(masked[s])]
        if comp is not None:
            cells.append(_rgb_to_bgr_u8(comp[s]))
        cells.append(colorize_depth(depth[s]))
        rows.append(np.hstack(cells))
    cols = "clean|masked" + ("|comp_rgb" if comp is not None else "") + "|depth"
    return np.vstack(rows), cols


def save_panel(path: str, seq, preds, max_rows: int = 8) -> str:
    panel, cols = build_panel(seq, preds, max_rows)
    cv2.imwrite(path, panel, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return cols


def save_appearance_panel(path: str, seq, layers: dict, source_frame, geo_valid,
                          max_rows: int = 8) -> str:
    """geo/geo_blend 外观拼图: observed | input | geo | geo_blend? | source。

    layers 是 `geo_color.compose_layers` 的输出; source 列按来源帧下标上色, 黑=未取到。
    """
    from inference.geo_color import render_source_map

    observed = seq.images.permute(0, 2, 3, 1).numpy()
    source = np.stack([render_source_map(source_frame[i], geo_valid[i])
                       for i in range(observed.shape[0])])
    fields = [("observed", observed), ("input", layers["input"]), ("geo", layers["geo"])]
    if "geo_blend" in layers:
        fields.append(("geo_blend", layers["geo_blend"]))
    fields.append(("source", source))
    S = observed.shape[0]
    rows_idx = np.linspace(0, S - 1, min(max_rows, S)).round().astype(int)
    rows = []
    for s in rows_idx:
        rows.append(np.hstack([_rgb_to_bgr_u8(arr[s]) for _, arr in fields]))
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "|".join(name for name, _ in fields)


def save_components(out_dir: str, seq, preds) -> dict:
    """把 panel 的每一格单独存成 PNG, 按通道分子目录、按**源帧号**命名。

    与 panel 的关系: panel 为了能一屏看完只放 max_rows 行, 这里存**全部**帧; 每格的像素
    与 panel 里对应格逐像素相同 (depth 同样按 2/98 分位逐帧归一, 不改口径), 所以这些文件
    就是 panel 的可单独查阅版本, 不是另一套渲染。

    文件名用源序列里的帧号 (f00007.png = 原始第 7 帧), 不是 0..S-1 的下标 —— 这样能直接
    跟源目录中排序后的第 7 帧对上。PNG 无损, 免得 JPEG 伪影混进你要看的东西里。
    """
    depth = preds["depth"].float()[0, ..., 0].cpu().numpy()
    comp = None
    if "comp_rgb" in preds:
        comp = preds["comp_rgb"].float()[0].clamp(0, 1).cpu().numpy()

    chans = {
        "clean": [_rgb_to_bgr_u8(x) for x in seq.images.permute(0, 2, 3, 1).numpy()],
        "masked": [_rgb_to_bgr_u8(x)
                   for x in seq.masked_images.permute(0, 2, 3, 1).numpy()],
        "depth": [colorize_depth(d) for d in depth],
        "occ_mask": [(m.numpy().astype(np.uint8) * 255) for m in seq.occ_mask],
    }
    if comp is not None:
        chans["comp_rgb"] = [_rgb_to_bgr_u8(x) for x in comp]

    written = {}
    for chan, frames in chans.items():
        d = os.path.join(out_dir, chan)
        os.makedirs(d, exist_ok=True)
        for src_idx, img in zip(seq.frame_idx, frames):
            cv2.imwrite(os.path.join(d, f"f{src_idx:05d}.png"), img)
        written[chan] = len(frames)
    return written
