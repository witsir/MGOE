"""SAM3 视频轨迹 → 序列级排除对象认定, 各窗口继承同一身份与决定。

轨迹来自 sam3_video_masks.py (序列网格帧, 原始 RGB 网格), 这里用与 depth 相同的 nearest 重映射到去畸变网格。
认定 (docs/specs/dynamic-benchmark.md):
  target  箱子类序列中按任务确认的目标实例 (targets_v1.json) → 在其出现的所有帧中排除, 不因停顿或放稳取消;
  text    person / balloon 文本轨迹 → 排除; 仅用地图外证据过滤 SAM 误检: 在至多 SAMPLE_FRAMES 个抽样帧上,
          轨迹像素中 D、D_s 均有效处传感器比静态地图近 tau 以上的比例 (中位数) 低于 MAP_OUT_MIN 时视为误检
          (例如墙上的人像), 不排除。
其余物体 (含 Leica 扫描后新增、从未移动的物体) 不排除; 它们在 GT 侧照常因与地图不符而不进入评价集合。
序列级信息只用于构造统一 mask; 恢复评价仍限定于当前窗口实际输入帧可见的背景 (gt.supported_elsewhere)。

发布的 mask 版本 (export_sequence 生成, 用户检查、修改后发布; 评估只读发布版本):
  <bonn 根>/<序列>/mask_<版本>/<rgb 文件名>     调色板 PNG, 与原始 (未去畸变) RGB / depth 同网格;
                                                0 = 保留, k >= 1 = 第 k 个排除物体 (序列内编号一致), 未膨胀
  <bonn 根>/<序列>/overlay_<版本>/<rgb 文件名>  核查用叠加图: 排除物体按编号着色, 品红 = 未被排除物体解释的
                                                深度差异证据 (传感器比静态地图近 tau 以上)
v1 只在序列网格帧 (每 k 帧) 有 mask; v2 按选帧结果发布任意选中帧。v2 的选中帧若已有参考版本
(如 mask_v1) 的确认 mask, 直接继承其像素与物体编号; 只有缺失帧使用 sam3_video_masks.py 的新轨迹。
track_map 的 mapped 写物体编号, not_excluded 留背景, unmapped / ambiguous / 缺记录直接报错,
不把身份映射失败当作背景。上下文跟踪帧只用于传播, 不写 mask、不成为模型输入或 R 的观测来源。
"""

from __future__ import annotations

import json
import os
import shutil

import cv2
import numpy as np

import bonn_io
from gt import tau

MAP_OUT_MIN = 0.3
SAMPLE_FRAMES = 12
MIN_EVIDENCE_PX = 200


def read_track_ids(sam_root: str, seq: str, rgb_path: str) -> np.ndarray:
    """去畸变网格上的轨迹 id 图 uint16 (0 = 背景)。"""
    path = os.path.join(sam_root, seq, os.path.basename(rgb_path))
    ids = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if ids is None:
        raise FileNotFoundError(f"缺 SAM3 视频输出: {path} (帧须在跟踪清单中并被发布)")
    mx, my, _ = bonn_io._undistort_maps()
    return cv2.remap(ids, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def designate_sequence(seq: bonn_io.Sequence, sam_root: str, render) -> dict:
    """返回 {轨迹 id: 证据与决定}; render(T_gt_cam) -> D_s (numpy)。"""
    with open(os.path.join(sam_root, seq.name, "tracks.json")) as f:
        tracks = json.load(f)
    inb = bonn_io.valid_region()
    cache = {}
    out = {}
    for tid, info in tracks.items():
        frames = info["frames"]
        pick = [frames[i] for i in np.unique(np.linspace(0, len(frames) - 1, min(len(frames), SAMPLE_FRAMES)).astype(int))]
        map_out = []
        for idx in pick:
            if idx not in cache:
                fr = seq.frames[idx]
                cache[idx] = (bonn_io.read_depth(fr), render(fr.T_gt_cam), read_track_ids(sam_root, seq.name, fr.rgb))
            d, ds, ids = cache[idx]
            ev = (ids == int(tid)) & (d > 0) & (ds > 0) & inb
            if ev.sum() >= MIN_EVIDENCE_PX:
                map_out.append(float(((ds - d) > tau(ds))[ev].mean()))
        mo = float(np.median(map_out)) if map_out else float("nan")
        if info["source"] == "target":
            excluded, reason = True, "confirmed target"
        elif mo >= MAP_OUT_MIN:
            excluded, reason = True, "agent"
        else:
            excluded, reason = False, "in map (SAM false positive)" if map_out else "no geometric evidence"
        out[tid] = dict(source=info["source"], prompt=info["prompt"], n_frames=len(frames), first=frames[0],
                        last=frames[-1], mean_prob=info["mean_prob"], map_out=mo, excluded=excluded, reason=reason)
    return out


def excluded_tracks(designations: dict, seq: str) -> set:
    return {int(t) for t, d in designations.get(seq, {}).items() if d["excluded"]}


# ----------------------------------------------------------------- 发布的 mask 版本


def mask_path(root: str, seq: str, version: str, rgb_path: str, kind: str = "mask") -> str:
    return os.path.join(root, seq, f"{kind}_{version}", os.path.basename(rgb_path))


def _palette():
    import matplotlib
    cols = [matplotlib.colormaps["tab10"](i)[:3] for i in range(10)] + \
           [matplotlib.colormaps["Set2"](i)[:3] for i in range(8)]
    cols = [c for c in cols if not (c[0] > 0.8 and c[2] > 0.6 and c[1] < 0.5)]  # 品红留给证据
    pal = [(0, 0, 0)] + [tuple(int(255 * v) for v in cols[i % len(cols)]) for i in range(255)]
    return np.array(pal, np.uint8)


def read_object_ids(root: str, seq: str, version: str, rgb_path: str) -> np.ndarray:
    """发布版本的排除物体编号, 重映射到去畸变网格, uint8 (0 = 保留)。"""
    from PIL import Image
    path = mask_path(root, seq, version, rgb_path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"缺 mask: {path} (该帧须在发布清单中, 版本须已发布)")
    img = Image.open(path)
    if img.mode not in ("P", "L"):
        raise ValueError(f"{path}: mask 须为调色板或灰度 PNG (像素值 = 物体编号), 实为 {img.mode}")
    return bonn_io.undistort_labels(np.asarray(img).astype(np.uint8))


def _read_mask_ids(path: str) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        if im.mode not in ("P", "L"):
            raise ValueError(f"{path}: mask 须为调色板或灰度 PNG (像素值 = 物体编号), 实为 {im.mode}")
        return np.array(im).astype(np.uint8)


def resolve_track_ids(tracks: np.ndarray, track_map: dict):
    """按 track_map 状态解析新轨迹: mapped → 物体编号, not_excluded → 背景, 其余报错。"""
    raw = np.zeros(tracks.shape, np.uint8)
    not_excluded_px = 0
    for tid in np.unique(tracks[tracks > 0]):
        info = track_map.get(str(int(tid))) if track_map else None
        if info is None:
            raise ValueError(f"轨迹 {int(tid)} 缺 track_map 记录, 不能导出为背景")
        status = info.get("status")
        if status == "mapped":
            obj = int(info.get("object", 0))
            if obj <= 0 or obj > 255:
                raise ValueError(f"轨迹 {int(tid)} mapped 但物体编号非法: {obj}")
            raw[tracks == tid] = obj
        elif status == "not_excluded":
            not_excluded_px += int((tracks == tid).sum())
        else:
            raise ValueError(f"轨迹 {int(tid)} 状态 {status!r} ({info.get('reason', '')}), 不能导出为背景")
    return raw, not_excluded_px


def frame_object_ids(root: str, seq: str, version: str, reference_version: str, rgb_path: str,
                     tracks: np.ndarray, track_map: dict, table):
    """一帧的物体编号图: 有参考版本 mask 时直接继承, 否则按 track_map/table 从新轨迹生成。

    返回 (raw_ids, inherited, not_excluded_px)。参考 mask 存在时不读取新轨迹, 不重新分割。
    """
    if reference_version and reference_version != version:
        ref = mask_path(root, seq, reference_version, rgb_path)
        if os.path.exists(ref):
            return _read_mask_ids(ref), True, 0
    if track_map is not None:
        if tracks is None:
            raise ValueError(f"{seq}/{os.path.basename(rgb_path)}: 缺新轨迹图且无参考 mask")
        raw, not_excl = resolve_track_ids(tracks, track_map)
        return raw, False, not_excl
    if table is None:
        raise ValueError(f"{seq}/{os.path.basename(rgb_path)}: 无参考 mask、track_map 或 designations")
    if tracks is None:
        raise ValueError(f"{seq}/{os.path.basename(rgb_path)}: 缺 SAM3 轨迹图")
    raw = np.zeros(tracks.shape, np.uint8)
    for k, t, _ in table:
        raw[tracks == t] = k
    return raw, False, 0


def window_exclusion(frames, seq: str, root: str, version: str):
    """窗口各帧的排除区域 excl_raw [S,H,W] 与逐帧各排除物体的 mask 列表 (框档用)。"""
    excl = np.zeros((len(frames), bonn_io.H, bonn_io.W), bool)
    insts = [[] for _ in frames]
    for i, fr in enumerate(frames):
        ids = read_object_ids(root, seq, version, fr.rgb)
        excl[i] = ids > 0
        insts[i] = [ids == k for k in np.unique(ids[ids > 0])]
    return excl, insts


def object_table(designations: dict, seq: str) -> list:
    """排除轨迹 → 物体编号 (1 起): 目标实例在前, 文本轨迹按 id 排序。"""
    ex = designations.get(seq, {})
    tids = sorted(excluded_tracks(designations, seq), key=lambda t: (ex[str(t)]["source"] != "target", t))
    return [(k + 1, t, ex[str(t)]["prompt"]) for k, t in enumerate(tids)]


def _draw_overlay(rgb: np.ndarray, ids: np.ndarray, evidence: np.ndarray, legend: str, pal) -> np.ndarray:
    vis = rgb.astype(np.float32)
    for k in np.unique(ids[ids > 0]):
        m = ids == k
        vis[m] = vis[m] * 0.45 + pal[k] * 0.55
    ev = evidence & (ids == 0)
    vis[ev] = vis[ev] * 0.35 + np.array([255, 0, 255]) * 0.65
    vis = vis.astype(np.uint8)
    for k in np.unique(ids[ids > 0]):
        cs, _ = cv2.findContours((ids == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cs, -1, tuple(int(v) for v in pal[k]), 1)
    for j, line in enumerate(legend.split("\n")):
        for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(vis, line, (6, 16 + 16 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, th, cv2.LINE_AA)
    return vis


def export_sequence(seq: bonn_io.Sequence, frames, root: str, version: str, render,
                    sam_root: str = None, designations: dict = None,
                    track_map: dict = None, reference_version: str = None,
                    overlay_only: bool = False) -> dict:
    """写出指定帧的 mask 与 overlay。

    v1: track_map=None, 由 object_table(designations) 把 SAM3 序列轨迹编号为物体。
    v2: track_map 来自 sam3_video_masks.py, 状态为 mapped / not_excluded / unmapped / ambiguous。
        `reference_version` 帧 (如 v1) 已有确认 mask 时直接继承其像素与物体编号, 不重新分割;
        只有缺参考 mask 的帧才使用新轨迹。缺 track_map 记录、unmapped 或 ambiguous 的轨迹直接报错,
        不导出为背景; 明确 not_excluded 的轨迹留背景并记录像素数。
        overlay_only 时读取已有 mask 只重画 overlay。
    """
    from PIL import Image
    from scipy import ndimage

    from gt import _disk, base_classify

    if reference_version and reference_version == version:
        raise ValueError("reference_version 不能等于要发布的 version")
    pal = _palette()
    table = object_table(designations, seq.name) if designations else None
    if not overlay_only and track_map is None and table is None and not reference_version:
        raise ValueError("export_sequence: 需要参考 mask、track_map 或 designations")
    os.makedirs(os.path.join(root, seq.name, f"mask_{version}"), exist_ok=True)
    os.makedirs(os.path.join(root, seq.name, f"overlay_{version}"), exist_ok=True)
    inb = bonn_io.valid_region()
    n_obj_frames, ev_px = 0, 0
    n_inherited = n_generated = not_excluded_px = 0
    present_tracks = set()
    for idx in frames:
        fr = seq.frames[idx]
        tracks = None
        if overlay_only:
            raw_ids = _read_mask_ids(mask_path(root, seq.name, version, fr.rgb))
        else:
            ref_exists = bool(reference_version and reference_version != version
                              and os.path.exists(mask_path(root, seq.name, reference_version, fr.rgb)))
            if not ref_exists:
                if not sam_root:
                    raise ValueError(f"{seq.name}/{os.path.basename(fr.rgb)}: 缺参考 mask 且未给 SAM3 轨迹目录")
                tracks = cv2.imread(os.path.join(sam_root, seq.name, os.path.basename(fr.rgb)),
                                    cv2.IMREAD_UNCHANGED)
                if tracks is None:
                    raise FileNotFoundError(f"缺 SAM3 轨迹图: {sam_root}/{seq.name}/{os.path.basename(fr.rgb)}")
                present_tracks.update(int(t) for t in np.unique(tracks[tracks > 0]))
            raw_ids, inherited, not_excl = frame_object_ids(
                root, seq.name, version, reference_version, fr.rgb, tracks, track_map, table)
            n_inherited += int(inherited)
            n_generated += int(not inherited)
            not_excluded_px += int(not_excl)
            if inherited:
                shutil.copyfile(mask_path(root, seq.name, reference_version, fr.rgb),
                                mask_path(root, seq.name, version, fr.rgb))
            else:
                img = Image.frombytes("P", (raw_ids.shape[1], raw_ids.shape[0]), raw_ids.tobytes())
                img.putpalette(pal.ravel().tolist())
                img.save(mask_path(root, seq.name, version, fr.rgb))
        ids = bonn_io.undistort_labels(raw_ids)
        dyn = base_classify(bonn_io.read_depth(fr), render(fr.T_gt_cam), inb)["dyn_raw"]
        evidence = bonn_io.distort_labels((dyn & ~ndimage.binary_dilation(ids > 0, structure=_disk())).astype(np.uint8)) > 0
        present = [int(k) for k in np.unique(raw_ids[raw_ids > 0])]
        names = {k: p for k, _, p in table} if table else {}
        legend = f"{seq.name[10:]}  frame {idx}  magenta = depth evidence not in mask\n" + \
                 "  ".join(f"{k}:{names.get(k, '')[:18]}" for k in present)
        rgb = cv2.cvtColor(cv2.imread(fr.rgb, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        vis = _draw_overlay(rgb, raw_ids, evidence, legend, pal)
        cv2.imwrite(mask_path(root, seq.name, version, fr.rgb, "overlay"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        n_obj_frames += bool(present)
        ev_px += int(evidence.sum())
    return dict(frames=len(frames), frames_with_objects=n_obj_frames,
                evidence_px_mean=ev_px // max(len(frames), 1),
                inherited_frames=n_inherited, generated_frames=n_generated,
                not_excluded_px=not_excluded_px, n_present_tracks=len(present_tracks),
                objects={k: dict(track=t, prompt=p) for k, t, p in table} if table else None)

