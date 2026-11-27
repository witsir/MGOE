"""Bonn v2 选帧: 每个视频一个输入集合, 先选互补位姿, 再在相近位姿内挑清晰帧, 形成 10/16/24 嵌套分档。

与 windows_v1 的固定时间步长切窗不同, 这里不按窗口数量取样, 也不使用累计路径长度作为视点分散度:
  1. 候选帧来自整段关联有效的视频 (bonn_io.load_sequence), 按 RGB 文件名去重; 记录时间戳、RGB、相机中心与朝向。
  2. 位姿邻域: 以每个邻域的首帧为基准, 平移 <= slot_pos_m 且旋转 <= slot_rot_deg 的帧归入同一邻域。
  3. 代表位姿: 在最远位姿对之上做最远点采样 (max-min), 新帧优先补覆盖不足的位姿; 邻近位姿按
     min_sep_pos_m / min_sep_rot_deg 去重, 不足 24 个不同位姿时不重复取帧凑数。
  4. 清晰度: 只在同一邻域内排序; 统一缩放到 quality_size 的灰度图上算 Laplacian 方差, 并检查曝光
     (平均亮度与过曝/欠曝像素比例)。选帧限制在邻域核心, 选后记录相对代表位姿的偏差与覆盖。
  5. 分档: 最远点采样的前 10 / 16 / 24 个位姿构成嵌套集合; 输入顺序固定为 10 帧档最早帧作为参考帧,
     其余按时间升序。若不同位姿不足, 对应档位标为不可用并记录原因。

参数在查看任何模型成绩前固定 (SELECTION_V2), 只用 GT 位姿、RGB 与候选分布; 不运行模型。
GT 位姿只用于构造离线评估输入, 不提供给模型; 这不是可部署的自动选帧器。
Leica 静态地图不参与选帧, 只在 freeze 后用于检查共视与构造评价集合 (R / R_box)。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import bonn_io

PROTOCOL = "bonn_v2_pose_cover"
TIERS = (10, 16, 24)
DISTINCT_CAP = 256  # 诊断计数上限: 只需区分是否 >= 24, 不为超长静态序列做全量 O(K^3) 计数

# 2026-10-31 固定, 依据候选位姿分布与清晰度接触表; 查看模型成绩前不再改动。
# 位姿邻域 / 去重 / 覆盖 / 链接 / 清晰度阈值均为显式参数, 写入清单。
SELECTION_V2 = dict(
    slot_pos_m=0.04,       # 同一取景邻域的平移容差
    slot_rot_deg=4.0,      # 同一取景邻域的朝向容差
    min_sep_pos_m=0.05,    # 不同代表位姿之间的最小平移差
    min_sep_rot_deg=5.0,   # 不同代表位姿之间的最小朝向差
    cover_pos_m=0.10,      # 候选帧被代表位姿覆盖的平移容差
    cover_rot_deg=8.0,     # 候选帧被代表位姿覆盖的朝向容差
    link_pos_m=0.35,       # 时间相邻代表位姿仍视为视图重叠的平移上限
    link_rot_deg=20.0,     # 时间相邻代表位姿仍视为视图重叠的朝向上限
    core_frac=0.8,         # 清晰帧须落在邻域核心的比例
    quality_size=(320, 240),  # (宽, 高), 统一尺度
    exposure_mean=(0.15, 0.85),
    exposure_clip=0.08,
    tiers=TIERS,
    ref_tier=10,
    input_order="ref_then_time",
)


# ----------------------------------------------------------------- 位姿工具


def rot_angle_deg(R1, R2) -> float:
    """两个旋转矩阵之间的夹角 (度)。"""
    tr = float(np.sum(np.asarray(R1) * np.asarray(R2)))
    return float(np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))))


def rot_angles_to(R, Rs) -> np.ndarray:
    """R 与一组旋转矩阵的夹角 (度), Rs: [K,3,3]。"""
    tr = np.einsum("ij,kij->k", np.asarray(R), np.asarray(Rs))
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def rot_mean(Rs) -> np.ndarray:
    """SO(3) 弦均值: 矩阵和的最接近旋转。"""
    M = np.sum(np.asarray(Rs, np.float64), axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U = U.copy()
        U[:, -1] *= -1
        R = U @ Vt
    return R


def pose_components(c1, R1, c2, R2):
    """平移差 (m) 与朝向差 (deg)。"""
    return float(np.linalg.norm(np.asarray(c1) - np.asarray(c2))), rot_angle_deg(R1, R2)


def _parse_rgb_ts(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    try:
        return float(stem)
    except ValueError:
        return None


# ----------------------------------------------------------------- 候选帧与清晰度


def candidate_frames(seq: bonn_io.Sequence, root: str) -> dict:
    """整段关联有效视频的候选帧; 同一 RGB 只保留关联误差最小的一帧。"""
    seen = {}
    n_dup = 0
    for i, fr in enumerate(seq.frames):
        rel = os.path.relpath(fr.rgb, root)
        rgb_ts = _parse_rgb_ts(fr.rgb)
        err = abs(rgb_ts - fr.ts) if rgb_ts is not None else float("inf")
        key = os.path.basename(fr.rgb)
        rec = dict(idx=int(i), ts=float(fr.ts), rgb=rel, center=[float(x) for x in fr.center],
                   R=[float(x) for x in fr.rotation.ravel()], assoc_err=err if math.isfinite(err) else None)
        if key in seen:
            n_dup += 1
            prev = seen[key]
            prev_err = prev["assoc_err"] if prev["assoc_err"] is not None else float("inf")
            if err < prev_err:
                seen[key] = rec
        else:
            seen[key] = rec
    cands = sorted(seen.values(), key=lambda c: c["idx"])
    return dict(n_frames_associated=len(seq.frames), n_candidates=len(cands),
                n_duplicate_rgb=n_dup, candidates=cands)


def _quality_one(task):
    path, size, mean_lo, mean_hi, clip_max = task
    import cv2
    cv2.setNumThreads(1)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return dict(quality_ok=False, sharpness=None, grad=None, mean=None, clip=None, contrast=None,
                    exposure_ok=False)
    img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)
    g = img.astype(np.float32) / 255.0
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mean = float(g.mean())
    clip = float(np.mean((g < 0.01) | (g > 0.99)))
    return dict(quality_ok=True, sharpness=float(lap.var()), grad=float(np.mean(np.hypot(gx, gy))),
                mean=mean, clip=clip, contrast=float(g.std()),
                exposure_ok=bool(mean_lo <= mean <= mean_hi and clip <= clip_max))


def score_quality(cands, params: dict, root: str, workers: int = 16) -> int:
    """为候选帧计算清晰度/曝光; 返回读取失败的帧数。修改 cands 原地。"""
    lo, hi = params["exposure_mean"]
    tasks = [(os.path.join(root, c["rgb"]), params["quality_size"], lo, hi, params["exposure_clip"]) for c in cands]
    workers = max(1, int(workers))
    if workers == 1:
        results = [_quality_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_quality_one, tasks, chunksize=64))
    n_fail = 0
    for c, q in zip(cands, results):
        c.update(q)
        n_fail += not q["quality_ok"]
    return n_fail


# ----------------------------------------------------------------- 位姿邻域与代表位姿


def pose_slots(cands, params: dict) -> list:
    """以邻域首帧为基准做 leader 聚类; 返回 slot 列表 (内部标记成员与质心)。"""
    slots = []
    for ci, c in enumerate(cands):
        if len(slots):
            centers = np.array([s["exemplar_center"] for s in slots])
            rots = np.array([s["exemplar_R"] for s in slots])
            d = np.linalg.norm(centers - np.asarray(c["center"]), axis=1)
            a = rot_angles_to(np.asarray(c["R"]).reshape(3, 3), rots)
            ok = (d <= params["slot_pos_m"]) & (a <= params["slot_rot_deg"])
            if ok.any():
                score = (d / params["slot_pos_m"]) ** 2 + (a / params["slot_rot_deg"]) ** 2
                score[~ok] = np.inf
                si = int(np.argmin(score))
                slots[si]["members"].append(ci)
                continue
        R = np.asarray(c["R"], np.float64).reshape(3, 3)
        slots.append(dict(id=len(slots), members=[ci], exemplar=ci,
                          exemplar_center=np.asarray(c["center"], np.float64), exemplar_R=R))
    for s in slots:
        centers = np.array([cands[i]["center"] for i in s["members"]], np.float64)
        rots = np.array([np.asarray(cands[i]["R"], np.float64).reshape(3, 3) for i in s["members"]])
        s["center"] = centers.mean(0)
        s["R"] = rot_mean(rots)
        s["t0"] = float(min(cands[i]["ts"] for i in s["members"]))
        s["t1"] = float(max(cands[i]["ts"] for i in s["members"]))
        s["n_frames"] = len(s["members"])
        d = np.linalg.norm(centers - s["center"], axis=1)
        a = rot_angles_to(s["R"], rots)
        med = int(np.argmin((d / max(params["slot_pos_m"], 1e-9)) ** 2
                            + (a / max(params["slot_rot_deg"], 1e-9)) ** 2))
        s["medoid"] = s["members"][med]
        s["spread_m"] = float(d.max())
        s["spread_deg"] = float(a.max())
    return slots


def _pose_distance_matrix(slots, params):
    centers = np.array([s["center"] for s in slots])
    rots = np.array([s["R"] for s in slots])
    dpos = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    K = len(slots)
    drot = np.zeros((K, K))
    for i in range(K):
        drot[i] = rot_angles_to(rots[i], rots)
    return dpos, drot


def distinct_slot_count(slots, params: dict, cap: int = DISTINCT_CAP) -> int:
    """不设 24 上限时按同一最远点/去重规则能取到的不同位姿数, 至多计到 cap。"""
    if not slots:
        return 0
    p = dict(params)
    p["tiers"] = (min(len(slots), cap),)
    return len(order_slots(slots, p))


def order_slots(slots, params: dict) -> list:
    """最远点采样得到代表位姿顺序; 首两个为最远位姿对, 之后每次补当前最远的未覆盖位姿。

    与已选位姿在平移和朝向上都过近的位姿被跳过 (不靠近乎重复的视点凑数)。
    """
    K = len(slots)
    max_n = max(params["tiers"])
    if K == 0:
        return []
    dpos, drot = _pose_distance_matrix(slots, params)
    D = np.sqrt((dpos / params["link_pos_m"]) ** 2 + (drot / params["link_rot_deg"]) ** 2)
    if K == 1:
        return [0]
    i, j = np.unravel_index(int(np.argmax(D)), D.shape)
    if dpos[i, j] < params["min_sep_pos_m"] and drot[i, j] < params["min_sep_rot_deg"]:
        return [int(i)]  # 全部候选落在同一个视点附近
    order = [int(i), int(j)]
    min_sep = lambda k: np.any((dpos[k, order] < params["min_sep_pos_m"])  # noqa: E731
                               & (drot[k, order] < params["min_sep_rot_deg"]))
    while len(order) < max_n:
        rest = [k for k in range(K) if k not in order]
        if not rest:
            break
        mind = D[np.ix_(rest, order)].min(1)
        eligible = [k for k, ok in zip(rest, [not min_sep(k) for k in rest]) if ok]
        if not eligible:
            break
        vals = [(float(D[k, order].min()), int(slots[k]["t0"]), k) for k in eligible]
        vals.sort(key=lambda x: (-x[0], x[1], x[2]))
        order.append(int(vals[0][2]))
    return order


# ----------------------------------------------------------------- 邻域内清晰帧


def _slot_pose_dev(cand, slot, params):
    d = float(np.linalg.norm(np.asarray(cand["center"]) - slot["center"]))
    a = rot_angle_deg(np.asarray(cand["R"]).reshape(3, 3), slot["R"])
    return d, a


def choose_frames(cands, slots, params: dict) -> dict:
    """每个代表位姿选一帧: 邻域核心内清晰度最高且曝光正常; 无核心时用整个邻域并记录。"""
    out = {}
    for s in slots:
        members = s["members"]
        dev = {i: _slot_pose_dev(cands[i], s, params) for i in members}
        core = [i for i in members if dev[i][0] <= params["core_frac"] * params["slot_pos_m"]
                and dev[i][1] <= params["core_frac"] * params["slot_rot_deg"]]
        scored = [i for i in members if cands[i].get("quality_ok")]
        core_scored = [i for i in core if cands[i].get("quality_ok")]
        pool = core_scored or scored or core or members
        exposed = [i for i in pool if cands[i].get("exposure_ok")]
        rank = exposed or pool
        def rank_key(i):
            sh = cands[i].get("sharpness")
            return (-1.0 if sh is None else float(sh),
                    -dev[i][0] / max(params["slot_pos_m"], 1e-9),
                    -dev[i][1] / max(params["slot_rot_deg"], 1e-9),
                    -cands[i]["idx"])
        best = max(rank, key=rank_key)
        out[s["id"]] = dict(cand=int(best), frame=int(cands[best]["idx"]), ts=float(cands[best]["ts"]),
                            rgb=cands[best]["rgb"], sharpness=cands[best].get("sharpness"),
                            exposure_ok=bool(cands[best].get("exposure_ok")),
                            quality_ok=bool(cands[best].get("quality_ok")),
                            pose_dev_m=float(dev[best][0]), pose_dev_deg=float(dev[best][1]),
                            core=bool(best in core), n_members=len(members),
                            n_scored=len(scored),
                            note=None if best in core else "no core frame")
    return out


# ----------------------------------------------------------------- 分档与覆盖


def _coverage(cands, slots, selected_slots, chosen, params):
    """候选帧 / 位姿被选中帧覆盖的比例, 以及时间链的位姿间距。"""
    sel = [chosen[s]["cand"] for s in selected_slots]
    C = np.array([cands[i]["center"] for i in sel])
    R = np.array([np.asarray(cands[i]["R"], np.float64).reshape(3, 3) for i in sel])
    allC = np.array([c["center"] for c in cands])
    dpos = np.linalg.norm(allC[:, None, :] - C[None, :, :], axis=2)
    drot = np.stack([rot_angles_to(np.asarray(c["R"]).reshape(3, 3), R) for c in cands])
    covered = ((dpos <= params["cover_pos_m"]) & (drot <= params["cover_rot_deg"])).any(1)
    slotC = np.array([s["center"] for s in slots])
    sd = np.linalg.norm(slotC[:, None, :] - C[None, :, :], axis=2)
    sa = np.stack([rot_angles_to(s["R"], R) for s in slots])
    slot_cov = ((sd <= params["cover_pos_m"]) & (sa <= params["cover_rot_deg"])).any(1)

    order_time = sorted(sel, key=lambda i: cands[i]["ts"])
    gaps = []
    for a, b in zip(order_time[:-1], order_time[1:]):
        d, r = pose_components(cands[a]["center"], np.asarray(cands[a]["R"]).reshape(3, 3),
                               cands[b]["center"], np.asarray(cands[b]["R"]).reshape(3, 3))
        gaps.append((d, r, d <= params["link_pos_m"] and r <= params["link_rot_deg"]))
    pair_d = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)
    pair_r = np.stack([rot_angles_to(R[i], R) for i in range(len(R))])
    iu = np.triu_indices(len(sel), 1)
    dev_m = [chosen[s]["pose_dev_m"] for s in selected_slots]
    dev_r = [chosen[s]["pose_dev_deg"] for s in selected_slots]
    return dict(
        cand_cover_frac=float(covered.mean()) if len(covered) else None,
        slot_cover_frac=float(slot_cov.mean()) if len(slot_cov) else None,
        pos_extent_m=float(pair_d[iu].max()) if len(iu[0]) else 0.0,
        rot_extent_deg=float(pair_r[iu].max()) if len(iu[0]) else 0.0,
        chain_link_frac=float(np.mean([g[2] for g in gaps])) if gaps else 1.0,
        chain_gap_max_m=float(max(g[0] for g in gaps)) if gaps else 0.0,
        chain_gap_max_deg=float(max(g[1] for g in gaps)) if gaps else 0.0,
        n_chain_gaps=int(sum(not g[2] for g in gaps)),
        pose_dev_max_m=float(max(dev_m)), pose_dev_max_deg=float(max(dev_r)),
    )


def _quality_summary(chosen, selected_slots):
    vals = [chosen[s]["sharpness"] for s in selected_slots if chosen[s]["sharpness"] is not None]
    return dict(
        sharpness_min=float(min(vals)) if vals else None,
        sharpness_median=float(np.median(vals)) if vals else None,
        n_exposure_anomaly=int(sum(not chosen[s]["exposure_ok"] for s in selected_slots)),
        n_no_core=int(sum(not chosen[s]["core"] for s in selected_slots)),
        n_quality_missing=int(sum(not chosen[s]["quality_ok"] for s in selected_slots)),
    )


def _tier_record(cands, slots, order_usable, chosen, n, params):
    if len(order_usable) < n:
        return dict(available=False, n_frames=len(order_usable),
                    reason=f"only {len(order_usable)} distinct pose slots (need {n})")
    sel = order_usable[:n]
    ref_slots = order_usable[:params["ref_tier"]] if n >= params["ref_tier"] else sel
    ref_frame = min(chosen[s]["frame"] for s in ref_slots)
    frames = [chosen[s]["frame"] for s in sel]
    ordered = [ref_frame] + sorted(f for f in frames if f != ref_frame)
    by_frame = {chosen[s]["frame"]: s for s in sel}
    rgb = {c["idx"]: c["rgb"] for c in cands}
    ts = {c["idx"]: c["ts"] for c in cands}
    cov = _coverage(cands, slots, sel, chosen, params)
    q = _quality_summary(chosen, sel)
    return dict(
        available=True, n_frames=n, frames=ordered, ts=[ts[f] for f in ordered],
        rgb=[rgb[f] for f in ordered], slot_ids=[by_frame[f] for f in ordered],
        ref_frame=ref_frame, coverage=cov, quality=q,
        notes=[f"tier {n}: {cov['n_chain_gaps']} time-consecutive gap(s) above link thresholds"]
        if cov["n_chain_gaps"] else [],
        cache_key=None, cache_hash=None, positions=None, stats=None,
    )


def _slot_summary(s, cands, chosen=None, tier=None):
    med = cands[s["medoid"]]
    vals = [cands[i].get("sharpness") for i in s["members"] if cands[i].get("sharpness") is not None]
    out = dict(id=int(s["id"]), n_frames=int(s["n_frames"]), t0=s["t0"], t1=s["t1"],
               center=[float(x) for x in s["center"]], R=[float(x) for x in s["R"].ravel()],
               medoid=dict(idx=int(med["idx"]), ts=float(med["ts"])),
               spread_m=s["spread_m"], spread_deg=s["spread_deg"],
               sharpness_median=float(np.median(vals)) if vals else None,
               selected_tier=tier)
    if chosen is not None and s["id"] in chosen:
        c = chosen[s["id"]]
        out["chosen"] = {k: c[k] for k in ("frame", "ts", "rgb", "sharpness", "exposure_ok",
                                           "quality_ok", "pose_dev_m", "pose_dev_deg", "core", "note")}
    return out


def build_video_record(seq_name: str, is_static: bool, scan: dict, params: dict) -> dict:
    cands = scan["candidates"]
    slots = pose_slots(cands, params)
    order = order_slots(slots, params)
    n_distinct = distinct_slot_count(slots, params)
    chosen = choose_frames(cands, slots, params)
    order_usable = [s for s in order if chosen.get(s) is not None
                    and chosen[s].get("quality_ok", False)]
    tiers = {str(n): _tier_record(cands, slots, order_usable, chosen, n, params) for n in params["tiers"]}
    tier_of = {}
    for n in params["tiers"]:
        if tiers[str(n)]["available"]:
            for s in order_usable[:n]:
                tier_of.setdefault(s, n)
    notes = []
    if scan["n_duplicate_rgb"]:
        notes.append(f"deduplicated {scan['n_duplicate_rgb']} RGB(s)")
    if scan["n_quality_failed"]:
        notes.append(f"{scan['n_quality_failed']} RGB(s) unreadable for sharpness")
    n_dropped = sum(1 for s in slots
                    if chosen.get(s["id"]) is None or not chosen[s["id"]].get("quality_ok", False))
    if n_dropped:
        notes.append(f"{n_dropped} slot(s) without a usable frame")
    if len(order_usable) < min(params["tiers"]):
        notes.append(f"insufficient distinct poses: {len(order_usable)} < {min(params['tiers'])}")
    if n_distinct >= DISTINCT_CAP and len(slots) > DISTINCT_CAP:
        notes.append(f"at least {DISTINCT_CAP} distinct poses; first {max(params['tiers'])} used")
    elif n_distinct > max(params["tiers"]):
        notes.append(f"{n_distinct} distinct poses; first {max(params['tiers'])} used")
    for n in params["tiers"]:
        t = tiers[str(n)]
        if t["available"]:
            notes += t["notes"]
    return dict(
        seq=seq_name, is_static=bool(is_static), group="static" if is_static else "dynamic",
        n_frames_associated=int(scan["n_frames_associated"]),
        n_candidates=int(scan["n_candidates"]), n_duplicate_rgb=int(scan["n_duplicate_rgb"]),
        n_quality_failed=int(scan["n_quality_failed"]),
        n_slots=len(slots), n_distinct_slots=n_distinct, n_used_slots=len(order_usable),
        status="ok" if tiers["10"]["available"] else "insufficient",
        notes=notes,
        slots=[_slot_summary(s, cands, chosen, tier_of.get(s["id"])) for s in slots],
        order_slot_ids=[int(s) for s in order_usable],
        tiers=tiers,
    )


def selection_digest(videos, params, mask_version):
    payload = dict(protocol=PROTOCOL, params=params, mask_version=mask_version,
                   tiers={v["seq"]: {n: v["tiers"][n].get("frames") if v["tiers"][n]["available"] else None
                                     for n in map(str, params["tiers"])} for v in videos})
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_manifest(candidates_doc: dict, params: dict, mask_version: str, git_rev: str) -> dict:
    videos = []
    for rec in candidates_doc["sequences"]:
        videos.append(build_video_record(rec["seq"], rec["is_static"], rec, params))
    digest = selection_digest(videos, params, mask_version)
    return dict(
        version="windows_v2", protocol=PROTOCOL, mask_version=mask_version,
        pose_source="GT poses (offline evaluation input; never given to the model)",
        selection=dict(params), selection_digest=digest, git_rev=git_rev,
        notes=[
            "每段视频一个输入集合; 10 ⊂ 16 ⊂ 24 按代表位姿嵌套, 帧不替换。",
            "先选互补位姿, 再在相近位姿内按 Laplacian 方差与曝光选清晰帧。",
            "不同位姿不足以填满的档位标为不可用; 不重复帧凑数。",
            "Leica 地图不参与选帧; 共视与 R/R_box 在 freeze 时按各档实际输入计算。",
        ],
        videos=videos,
    )


# ----------------------------------------------------------------- 诊断图


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_pose(path, seq, cands, slots, chosen=None, order=None, title=None):
    if not cands:
        return
    plt = _mpl()
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    step = max(1, len(cands) // 2000)
    C = np.array([c["center"] for c in cands])[::step]
    ax.plot(C[:, 0], C[:, 1], C[:, 2], color="#999999", lw=0.8, alpha=0.7, label="trajectory")
    ax.scatter(C[:, 0], C[:, 1], C[:, 2], c=np.arange(len(C)), cmap="viridis", s=3)
    if chosen is None:
        SC = np.array([slots[s]["center"] for s in (order or range(len(slots)))])
        ax.scatter(SC[:, 0], SC[:, 1], SC[:, 2], c="#d62728", s=18, label="pose slot")
    else:
        colors = {10: "#d62728", 16: "#ff7f0e", 24: "#1f77b4"}
        labeled = set()
        for s in (order or sorted(chosen)):
            t = _tier_of(order, s)
            lab = None if t in labeled else f"n{t}" if t else "other"
            labeled.add(t)
            ax.scatter(*cands[chosen[s]["cand"]]["center"], color=colors.get(t, "#333"), s=24, label=lab)
        ax.legend(loc="upper right", fontsize=7)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title(title or seq, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _tier_of(order, s):
    if order is None:
        return None
    for n in (10, 16, 24):
        if s in order[:n]:
            return n
    return None


def plot_quality(path, seq, cands, chosen=None, title=None):
    if not cands:
        return
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    t = np.array([c["ts"] for c in cands])
    s = np.array([c.get("sharpness") if c.get("sharpness") is not None else np.nan for c in cands])
    ok = np.array([c.get("exposure_ok", False) for c in cands])
    ax.scatter(t[ok], s[ok], s=5, color="#4C72B0", label="exposure ok")
    ax.scatter(t[~ok], s[~ok], s=7, color="#d62728", label="exposure anomaly / missing")
    if chosen is not None:
        cs = list(chosen.values())
        ax.scatter([c["ts"] for c in cs], [c["sharpness"] if c["sharpness"] is not None else np.nan for c in cs],
                   s=28, facecolors="none", edgecolors="black", label="selected")
    ax.set_xlabel("timestamp (s)"); ax.set_ylabel("Laplacian variance")
    ax.set_title(title or seq, fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def contact_sheet(path, cands, chosen, order, seq, root):
    """最终选中帧的缩略图接触表, 标注档位归属与清晰度。"""
    import cv2
    labels = []
    for n in (10, 16, 24):
        for s in order[:n]:
            if s in chosen and _tier_of(order, s) == n:
                labels.append((n, s, chosen[s]))
    if not labels:
        return
    cols = 8
    rows = max(1, (len(labels) + cols - 1) // cols)
    tw, th, bar = 160, 120, 26
    img = np.full((rows * (th + bar), cols * tw, 3), 255, np.uint8)
    for k, (n, s, c) in enumerate(labels):
        r, col = divmod(k, cols)
        im = cv2.imread(os.path.join(root, c["rgb"]), cv2.IMREAD_COLOR)
        if im is None:
            im = np.zeros((th, tw, 3), np.uint8)
        else:
            im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        y0 = r * (th + bar)
        img[y0:y0 + th, col * tw:(col + 1) * tw] = im
        txt = f"n{n} slot{s} s={c['sharpness']:.4g}" if c["sharpness"] is not None else f"n{n} slot{s}"
        cv2.putText(img, txt[:24], (col * tw + 3, y0 + th + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)
