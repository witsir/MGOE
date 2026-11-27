"""TUM raw pose v1 选帧 (2026-11-04): 不重叠短轨迹片段 + 去抖动选帧。CPU, 不运行模型。

规则 (用户 2026-11-04 计划; 协议名 tum_raw_pose_v1_n24):
  1. 候选 = 帧库全部关联有效帧 (extract_frames.py, 已按 rgb 帧去重), 按 stamp 排序。
  2. 连续段: 相邻帧时间差 > gap_s (0.1 s) 处切开, 作用于全部有效帧 (降采样之前)。
  3. 片段: 每段按约 piece_s (12 s) 均衡切分 (k = round(L/12), 至少 1), 互不重叠、不跨断档;
     时长 < min_piece_s (6 s) 的片段记录为不足, 不建样本。尾段由均衡切分消化, 不留碎片。
  4. 每片段 n_frames (24) 个目标时刻 t_k = t0 + (k+0.5) * span / n_frames, 间隔约 0.5 s;
     每目标在 ±search_s (0.15 s) 邻域内 (裁剪到片段内、且严格晚于上一已选帧) 选帧:
     优先 exposure_ok 且 quality_ok 且非抖动, 再按 Laplacian 方差最高; 抖动帧只在邻域内
     无干净帧时选用并记录原因。
  5. 24 帧唯一、时间严格递增; 不足 24 个合格帧则记录失败原因, 不重复帧凑数。
  6. 去抖动只通过选邻近合格帧完成, 不改图像、不改 GT。无法可靠自动判别的抖动标记人工检查,
     不声称已完全自动去除。

清晰度/曝光沿用 Bonn selection._quality_one 的实现 (统一尺寸灰度图 Laplacian 方差 + 平均亮度
与过曝/欠曝比例), 阈值在 audit 诊断后核对 TUM 分布, 于查看模型成绩前固定 (SELECTION_V1)。
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

PROTOCOL = "tum_raw_pose_v1"
PROTOCOL_VERSION = "tum_raw_pose_v1_n24"

# 2026-11-04 固定 (依据 audit/select 诊断接触表; 查看任何模型成绩前不再改动)。
SELECTION_V1 = dict(
    gap_s=0.1,             # 相邻有效帧时间差 > 该值 → 连续段切开
    piece_s=12.0,          # 片段目标时长 (秒)
    min_piece_s=6.0,       # 短于该值的片段不建样本, 记录原因
    n_frames=24,           # 每样本帧数
    search_s=0.15,         # 目标时刻邻域搜索半径 (秒)
    min_dt_s=0.1,          # 相邻已选帧最小时间间隔 (避免短片段里选出近重复帧)
    quality_size=(320, 240),   # 清晰度/曝光统一尺寸 (宽, 高), 同 Bonn
    exposure_mean=(0.15, 0.85),
    # 曝光 clip 阈值按 TUM 分布核定为 0.12 (Bonn 为 0.08): TUM 全部 exposure 异常均为 clip 8–11%
    # (画面含高光物体的正常帧, mean 0.39–0.58 正常), clip 超 0.08 的帧占 fr2 的 10.7%,
    # 0.12 覆盖其 p99 (0.099) 且不误伤正常帧; 依据 selection_v1 诊断, 查看模型成绩前固定。
    exposure_clip=0.12,
    jitter_abs_m=0.02,     # 平移抖动绝对下限 (米)
    jitter_ratio=3.0,      # 相对局部中位步长 (窗口 ±10 帧) 的倍数
    jitter_rev_cos=-0.5,   # 快速往返: 相邻步方向余弦低于该值
    jitter_rot_deg=0.3,    # 旋转抖动绝对下限 (度)
)


# ----------------------------------------------------------------- 片段切分

def contiguous_segments(ts: np.ndarray, gap_s: float) -> list:
    """按相邻帧时间差 > gap_s 切连续段; 返回 [(i0, i1) 半开区间] 帧索引范围。"""
    segs = []
    i0 = 0
    for i in range(1, len(ts)):
        if ts[i] - ts[i - 1] > gap_s:
            segs.append((i0, i))
            i0 = i
    segs.append((i0, len(ts)))
    return segs


def piece_ranges(ts: np.ndarray, seg: tuple, piece_s: float) -> list:
    """一个连续段均衡切成 k = round(时长/piece_s) (至少 1) 个互不重叠片段 (帧索引范围)。"""
    i0, i1 = seg
    L = float(ts[i1 - 1] - ts[i0])
    k = max(1, int(round(L / piece_s)))
    bounds = np.linspace(i0, i1, k + 1).round().astype(int)
    return [(int(bounds[j]), int(bounds[j + 1])) for j in range(k) if bounds[j] < bounds[j + 1]]


# ----------------------------------------------------------------- 清晰度 / 曝光 (同 Bonn selection._quality_one)

def _quality_one(task):
    path, size, mean_lo, mean_hi, clip_max = task
    import cv2
    cv2.setNumThreads(1)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return dict(quality_ok=False, sharpness=None, mean=None, clip=None, exposure_ok=False)
    img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)
    g = img.astype(np.float32) / 255.0
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    mean = float(g.mean())
    clip = float(np.mean((g < 0.01) | (g > 0.99)))
    return dict(quality_ok=True, sharpness=float(lap.var()), mean=mean, clip=clip,
                exposure_ok=bool(mean_lo <= mean <= mean_hi and clip <= clip_max))


def score_quality(seq, params, workers: int = 16):
    """为序列全部帧计算清晰度/曝光; 返回逐帧 dict 列表与读取失败数。按 idx 顺序。"""
    lo, hi = params["exposure_mean"]
    tasks = [(os.path.join(seq["dir"], "rgb", f"{int(i):06d}.png"), params["quality_size"],
              lo, hi, params["exposure_clip"]) for i in seq["idx"]]
    workers = max(1, int(workers))
    if workers == 1:
        results = [_quality_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_quality_one, tasks, chunksize=64))
    return results


# ----------------------------------------------------------------- 抖动标记

def jitter_flags(seq, params) -> np.ndarray:
    """孤立快速往返抖动标记 (逐帧 bool; 增量的两端帧都可能持有错位姿, 故同时标记)。

    平移: 步长 s_i = |c_{i+1}-c_i| 超过 max(jitter_abs_m, jitter_ratio * 局部中位 (窗口 ±10 帧))
    且与下一步方向余弦 < jitter_rev_cos (快速往返); 旋转: 增量旋转角 θ_i 超过
    max(jitter_rot_deg, jitter_ratio * 局部中位 θ)。持续旋转/正常快速运动整体抬高中位,
    不会被误标; 只标孤立尖峰。"""
    c = seq["T"][:, :3, 3]
    R = seq["T"][:, :3, :3]
    n = len(c)
    steps = np.zeros(n)
    steps[:-1] = np.linalg.norm(np.diff(c, axis=0), axis=1)
    rots = np.zeros(n)
    for i in range(n - 1):
        dR = R[i + 1] @ R[i].T
        tr = np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)
        rots[i] = np.degrees(np.arccos(tr))
    med = np.zeros(n)
    med_r = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - 10), min(n, i + 11)
        med[i] = np.median(steps[lo:hi]) if hi > lo else 0.0
        med_r[i] = np.median(rots[lo:hi]) if hi > lo else 0.0
    spike = steps > np.maximum(params["jitter_abs_m"], params["jitter_ratio"] * med)
    spike_r = rots > np.maximum(params["jitter_rot_deg"], params["jitter_ratio"] * med_r)
    rev = np.zeros(n, bool)
    for i in range(n - 1):
        if steps[i] > 1e-12 and steps[i + 1] > 1e-12:
            d = np.dot(c[i + 1] - c[i], c[i + 2] - c[i + 1]) / (steps[i] * steps[i + 1])
            rev[i] = d < params["jitter_rev_cos"]
    # 增量 i (i→i+1) 异常时, 两端帧的位姿都可能是错的那一个: 帧 i 与帧 i+1 同时标记
    # (只标 i 会漏掉"仅第 i+1 帧位姿偏离"的尖峰帧, 见 tests/test_tum_eval.py 回归)。
    flags = np.zeros(n, bool)
    for i in range(n - 1):
        if (spike[i] and rev[i]) or spike_r[i]:
            flags[i] = True
            flags[i + 1] = True
    return flags


# ----------------------------------------------------------------- 样本构造

def _pick(ts, cand, quality, jit, last_ts):
    """在候选索引中挑一帧: 干净类 (exposure_ok & quality_ok & ~jitter) 优先, 再按 sharpness 最高;
    次选 exposure_ok, 再 quality_ok, 最后其余; 类内按 sharpness 降序。返回 (索引, note)。"""
    def cls(i):
        q = quality[i]
        ok = bool(q["quality_ok"])
        if ok and q["exposure_ok"] and not jit[i]:
            return 0, 3
        if ok and q["exposure_ok"]:
            return 1, 2
        if ok:
            return 2, 1
        return 3, 0
    scored = [(i,) + cls(i) for i in cand]
    scored.sort(key=lambda t: (t[1], -(quality[t[0]]["sharpness"] or -1.0)))
    best = scored[0][0]
    note = []
    if scored[0][1] != 0:
        q = quality[best]
        if not q["quality_ok"]:
            note.append("unreadable-or-missing-quality")
        elif not q["exposure_ok"]:
            note.append("exposure_anomaly")
        if jit[best]:
            note.append("jitter-flagged")
    return best, (note or None)


def build_samples(seq, params, quality, jit) -> dict:
    """一个源序列 → 样本列表 + 丢弃记录。"""
    ts = seq["ts"]
    samples, dropped = [], []
    for si, (i0, i1) in enumerate(contiguous_segments(ts, params["gap_s"])):
        for pi, (p0, p1) in enumerate(piece_ranges(ts, (i0, i1), params["piece_s"])):
            t0, t1 = float(ts[p0]), float(ts[p1 - 1])
            span = t1 - t0
            rec = dict(seq=seq["name"], segment=si, piece=pi, t0=t0, t1=t1, span_s=span,
                       n_frames_piece=p1 - p0)
            if span < params["min_piece_s"]:
                dropped.append(dict(rec, reason=f"piece too short ({span:.2f}s < {params['min_piece_s']}s)"))
                continue
            if p1 - p0 < params["n_frames"]:
                dropped.append(dict(rec, reason=f"piece has only {p1 - p0} frames"))
                continue
            targets = t0 + (np.arange(params["n_frames"]) + 0.5) * span / params["n_frames"]
            chosen, last_ts = [], -np.inf
            for tk in targets:
                lo, hi = max(t0, tk - params["search_s"]), min(t1, tk + params["search_s"])
                cand = [i for i in range(p0, p1)
                        if lo <= ts[i] <= hi and ts[i] > last_ts + params["min_dt_s"]]
                if not cand:
                    dropped.append(dict(rec, reason=f"no frame in window around t={tk - t0:.2f}s"))
                    chosen = []
                    break
                best, note = _pick(ts, cand, quality, jit, last_ts)
                chosen.append(best)
                last_ts = ts[best]
                if note:
                    pass  # 逐帧 notes 汇总在下
            if len(chosen) != params["n_frames"]:
                continue
            frames = [int(seq["idx"][i]) for i in chosen]
            fts = [float(ts[i]) for i in chosen]
            notes = []
            n_expo = sum(not quality[i]["exposure_ok"] for i in chosen)
            n_jit = sum(bool(jit[i]) for i in chosen)
            n_badq = sum(not quality[i]["quality_ok"] for i in chosen)
            if n_expo:
                notes.append(f"{n_expo}/24 exposure anomaly")
            if n_jit:
                notes.append(f"{n_jit}/24 jitter-flagged frames kept (no clean frame in window)")
            if n_badq:
                notes.append(f"{n_badq}/24 unreadable for quality")
            T = seq["T"][chosen]
            c = T[:, :3, 3]
            dpos = np.linalg.norm(np.diff(c, axis=0), axis=1)
            dR = np.einsum("sij,tij->st", T[:, :3, :3], T[:, :3, :3])
            ang = np.degrees(np.arccos(np.clip((np.diag(dR, 1) - 1) / 2, -1.0, 1.0)))
            samples.append(dict(
                # 段号参与 id: 断档较多的序列 (freiburg2) 有多个段, 每段 piece 都从 0 编号, 不加段号会撞 id
                sample_id=f"{seq['name']}#s{si}p{pi}", seq=seq["name"], segment=si, piece=pi,
                t0=t0, t1=t1, span_s=span,
                frames=frames, ts=fts, rgb=[f"rgb/{i:06d}.png" for i in frames],
                adjacent_dt=[round(b - a, 4) for a, b in zip(fts[:-1], fts[1:])],
                pos_path_m=float(dpos.sum()), rot_path_deg=float(ang.sum()),
                quality=dict(sharpness=[quality[i]["sharpness"] for i in chosen],
                             exposure_ok=[bool(quality[i]["exposure_ok"]) for i in chosen],
                             quality_ok=[bool(quality[i]["quality_ok"]) for i in chosen],
                             jitter=[bool(jit[i]) for i in chosen]),
                notes=notes or None))
    return dict(samples=samples, dropped=dropped)


def lib_sha256(seq) -> str:
    """帧库内容哈希 (meta.json + frames.tsv 字节): 覆盖帧清单、时间戳与 GT 位姿。
    重提取帧库或修改 GT 必然改变这两个文件; rgb 像素不在此哈希内 (评估时逐帧读取,
    逐文件校验成本过高), 由 data 根 README 与 manifest 的 frames_library 字段记录来源。"""
    h = hashlib.sha256()
    for name in ("meta.json", "frames.tsv"):
        with open(os.path.join(seq["dir"], name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def selection_digest(samples, params) -> str:
    payload = dict(protocol=PROTOCOL, params=params,
                   samples=[dict(sample_id=s["sample_id"], frames=s["frames"], ts=s["ts"])
                            for s in samples])
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_manifest(seq_docs, params, git_rev: str, selection_report_path: str) -> dict:
    samples = [s for d in seq_docs for s in d["samples"]]
    digest = selection_digest(samples, params)
    return dict(
        version=PROTOCOL_VERSION, protocol=PROTOCOL, selection_digest=digest,
        git_rev=git_rev, selection=dict(params),
        selection_report=selection_report_path,
        pose_source="TUM groundtruth.txt (camera-to-world); offline evaluation input only, never given to the model",
        frames_library="tum_rgbd/derived/frames_v1 (preprocess_datasets_scripts/tum_rgbd/extract_frames.py, 2026-11-04)",
        notes=[
            "每样本固定 24 帧, 时间严格递增; 样本互不重叠、不跨 >0.1s 断档。",
            "目标时刻间隔约 0.5 s (片段跨度/24), 实际帧在 ±0.15 s 邻域内按清晰度/曝光/抖动选取。",
            "去抖动只通过选邻近合格帧完成; 不改图像、不改 GT; jitter-flagged 保留帧在样本 notes 记录。",
            "sitting_static / walking_static 为相机近静止参照 (仍含动态人物), 单列不混入运动相机主表。",
        ],
        sequences=seq_docs,
        samples=samples,
        n_samples=len(samples),
        dropped=[d for doc in seq_docs for d in doc["dropped"]],
    )
