"""TUM masked pose: SAM3 候选跟踪的 CPU 侧驱动（lattice / 认定 / 审核材料 / mask 发布）。

协议 (用户 2026-11-05): 复用 Bonn 的 SAM3 视频跟踪，提示词 people / chair，生成候选轨迹；
人全部排除，椅子只排除确认发生移动的；人与椅子重叠取并集；第一版不膨胀、不做 box mask。
mask 保持原 RGB 分辨率 (640x480)，评估预处理时 nearest 缩放。

子命令:
  export-frames  由 manifest + 原始 rgb.txt 构建跟踪 lattice（~10 fps + 全部冻结帧，
                 RGB 时间断档 > gap_s 切会话；不把仅 GT/深度缺失造成的断档当跳切）
  designate      SAM3 轨迹 → 候选、深度重投影运动证据、跨块/重检测链接、候选认定
  review         叠加视频（每序列）+ 每样本接触表 + 认定索引（供人工审核）
  export-masks   由**已确认**认定写二值 exclusion mask + mask_manifest（含 digest/内容哈希）
  residual       冻结帧上的未覆盖动态证据（跨帧深度一致性，排除所有候选 mask）

Usage (with OCCAM_TUM_* pointing to the TUM data roots):
  python training/eval/tum/tum_masks.py export-frames --out output/tum/masks/v1/<digest>
  python training/eval/tum/tum_masks.py designate --sam3 output/tum/masks/v1/<digest>/sam3_tracks \
      --lattice output/tum/masks/v1/<digest>/lattice.json --out output/tum/masks/v1/<digest>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from bisect import bisect_left
from collections import defaultdict

import numpy as np

TUM_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.dirname(TUM_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EVAL_DIR))
for p in (TUM_DIR, EVAL_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import tum_io  # noqa: E402

DATA_ROOT = os.environ.get("OCCAM_TUM_DATA_ROOT", os.path.dirname(tum_io.DEFAULT_ROOT))
SEQ_ROOT = os.environ.get("OCCAM_TUM_SEQ_ROOT", os.path.join(DATA_ROOT, "sequences"))
FRAMES_ROOT = tum_io.DEFAULT_ROOT
DEFAULT_MANIFEST = os.path.join(TUM_DIR, "manifest_v1.json")
OUT_ROOT = os.path.join(REPO_ROOT, "output", "tum", "masks", "v1")

PROMPTS = ("people", "chair")
PERSON_PROMPTS = ("people", "person")  # SAM3 文本提示的两种写法都按人物处理
LATTICE_FPS = 10.0
# 会话切分阈值：只切真实的 RGB 视频断档（freiburg2 有 1 个 2.59 s 断档）。10 fps 网格的
# 相邻间隔本身可到 ~0.1 s，且 TUM 的深度/GT 关联丢帧不是视频跳切，不能据此切会话。
GAP_S = 0.5
SCORE_THR = 0.5
PERSON_MIN_PROB = 0.5
PERSON_MIN_AREA = 300  # 640x480 的 ~0.1%；更小的区域不自动当人物排除，交人工
CHAIR_DYN_MED = 0.7          # 重投影一致率中位数低于此值 → 移动
CHAIR_DYN_BAD_FRAC = 0.3     # 一致率 < 0.5 的帧对占比达到此值 → 移动
CHAIR_STATIC_MED = 0.9
CHAIR_MIN_PAIRS = 3
LINK_GAP_S = 2.0
LINK_DIST_M = {"people": 0.35, "chair": 0.20}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def _rel(path: str) -> str:
    try:
        return os.path.relpath(path, REPO_ROOT)
    except ValueError:
        return path


# ----------------------------------------------------------------- lattice

def _read_rgb_list(seq_dir: str):
    """rgb.txt -> [(stamp, 'rgb/xxx.png')]，按时间排序。"""
    rows = []
    for line in open(os.path.join(seq_dir, "rgb.txt")):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        rows.append((float(p[0]), p[1]))
    return sorted(rows)


def cmd_export_frames(args):
    man = json.load(open(args.manifest))
    digest = man["selection_digest"]
    frozen = defaultdict(set)
    for s in man["samples"]:
        frozen[s["seq"]].update(int(f) for f in s["frames"])
    lattice = dict(selection_digest=digest, fps=args.fps, gap_s=args.gap_s,
                   context_s=args.context_s, manifest=_rel(os.path.abspath(args.manifest)),
                   sequences={})
    rows_out = []
    for seq in sorted(frozen):
        seq_dir = os.path.join(args.seq_root, seq)
        rows = _read_rgb_list(seq_dir)
        rgb_ts = np.array([t for t, _ in rows])
        lib = tum_io.load_sequence(seq, args.frames_root)
        assert np.array_equal(lib["idx"], np.arange(lib["n"])), f"{seq}: idx != position"
        stamp_to_lib = {round(float(t), 6): i for i, t in enumerate(lib["ts"])}
        # 冻结帧必须精确落到 rgb.txt 的一行
        frozen_rows = {}
        for f in sorted(frozen[seq]):
            stamp = float(lib["ts"][f])
            j = int(np.argmin(np.abs(rgb_ts - stamp)))
            if abs(rgb_ts[j] - stamp) > 1e-4:
                raise SystemExit(f"{seq} 帧 {f}: stamp {stamp} 不在 rgb.txt")
            frozen_rows[j] = f
        # ~fps 的时间网格 + 全部冻结帧
        step = 1.0 / args.fps
        pick, last = [], -1e9
        for j, (t, _) in enumerate(rows):
            if t - last >= step - 1e-3:
                pick.append(j)
                last = t
        pick = sorted(set(pick) | set(frozen_rows))
        if args.time_range:
            # seq:t0:t1（同一序列可多次）；t0/t1 为序列内时间戳秒
            ranges = defaultdict(list)
            for spec in args.time_range:
                sq, a, b = spec.rsplit(":", 2)
                ranges[sq].append((float(a), float(b)))
            if seq in ranges:
                ctx = args.context_s
                keep = []
                for j in pick:
                    t = rows[j][0]
                    if any(a - ctx <= t <= b + ctx for a, b in ranges[seq]):
                        keep.append(j)
                pick = keep
        missing = [f for j, f in frozen_rows.items() if j not in set(pick)]
        # 会话: RGB 时间断档 > gap_s 处切开（真实视频断档，不是 GT 缺失）
        sessions = []
        cur = [pick[0]] if pick else []
        for a, b in zip(pick[:-1], pick[1:]):
            if rows[b][0] - rows[a][0] > args.gap_s:
                sessions.append(cur)
                cur = [b]
            else:
                cur.append(b)
        if cur:
            sessions.append(cur)
        frames, sess_ids, g = {}, [], 0
        for sess in sessions:
            ids = []
            for j in sess:
                frames[str(g)] = dict(rgb=rows[j][1], stamp=float(rows[j][0]),
                                      lib_idx=stamp_to_lib.get(round(rows[j][0], 6)),
                                      frozen=bool(j in frozen_rows))
                ids.append(g)
                rows_out.append(f"{seq}\t{g}\t{rows[j][1]}")
                g += 1
            sess_ids.append(ids)
        lattice["sequences"][seq] = dict(n_rgb=len(rows), frames=frames,
                                         sessions=sess_ids, frozen_missing=missing)
        print(f"[{seq}] rgb={len(rows)} lattice={g} frozen={len(frozen_rows)} "
              f"sessions={len(sess_ids)} missing_frozen={len(missing)}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    _write_json_atomic(os.path.join(args.out, "lattice.json"), lattice)
    with open(os.path.join(args.out, "tracking.txt"), "w") as f:
        f.write("\n".join(rows_out) + "\n")
    print(f"[done] {args.out}/{{lattice.json,tracking.txt}} digest={digest[:12]}")


# ----------------------------------------------------------------- SAM3 轨迹读取与证据

def _load_track_map(sam3_dir: str, seq: str, grid: int) -> np.ndarray:
    p = os.path.join(sam3_dir, seq, f"{grid:06d}.png")
    if not os.path.exists(p):
        raise FileNotFoundError(f"缺少跟踪图: {p}")
    m = _cv2().imread(p, _cv2().IMREAD_UNCHANGED)
    if m is None or m.ndim != 2:
        raise ValueError(f"跟踪图须为单通道: {p} shape={None if m is None else m.shape}")
    return m


_CV2 = None


def _cv2():
    global _CV2
    if _CV2 is None:
        import cv2
        _CV2 = cv2
    return _CV2


def _load_depth(seq: str, lib_idx: int, frames_root: str | None = None) -> np.ndarray:
    p = os.path.join(frames_root or FRAMES_ROOT, seq, "depth", f"{lib_idx:06d}.png")
    d = _cv2().imread(p, _cv2().IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(p)
    return d.astype(np.float32) / 5000.0


def _scan_tracks(sam3_dir: str, seq: str, lattice: dict):
    """一遍扫描轨迹图：每轨迹面积列表、首末 grid、出现帧列表。"""
    frames = lattice["sequences"][seq]["frames"]
    order = sorted(int(g) for g in frames)
    stats = defaultdict(lambda: dict(areas=[], grids=[]))
    for g in order:
        tmap = _load_track_map(sam3_dir, seq, g)
        ids, counts = np.unique(tmap[tmap > 0], return_counts=True)
        for tid, cnt in zip(ids.tolist(), counts.tolist()):
            rec = stats[int(tid)]
            rec["areas"].append(int(cnt))
            rec["grids"].append(int(g))
    return stats


def _depth_pose_ctx(seq: str, lattice: dict, lib):
    """返回 (K, T) 供证据计算。"""
    K = lib["meta"]["K"]
    return np.asarray(K, float), lib["T"]


def _centroid3d(sam3_dir, seq, grid, tid, lattice, lib, frames_root=None):
    """轨迹在该帧的粗略 3D 质心（中位深度/中位像素反投影到世界系）。"""
    fa = lattice["sequences"][seq]["frames"][str(grid)]
    ia = fa.get("lib_idx")
    if ia is None:
        return None
    tmap = _load_track_map(sam3_dir, seq, grid)
    d = _load_depth(seq, ia, frames_root)
    sel = (tmap == tid) & (d > 0)
    if int(sel.sum()) < 10:
        return None
    ys, xs = np.nonzero(sel)
    z = float(np.median(d[sel]))
    u, v = float(np.median(xs)), float(np.median(ys))
    K = np.asarray(lib["meta"]["K"], float)
    X = np.array([(u - K[2]) / K[0] * z, (v - K[3]) / K[1] * z, z])
    T = lib["T"][ia]
    return (T[:3, :3] @ X + T[:3, 3]).astype(float)


def _pair_consistency(sam3_dir, seq, a, b, tid, person_ids, lattice, lib, depth_cache,
                      frames_root=None):
    """把帧 a 的轨迹像素按深度反投影、GT 位姿投到帧 b，统计与 b 深度一致的比例。"""
    fa, fb = lattice["sequences"][seq]["frames"][str(a)], lattice["sequences"][seq]["frames"][str(b)]
    ia, ib = fa.get("lib_idx"), fb.get("lib_idx")
    if ia is None or ib is None:
        return None
    if ia not in depth_cache:
        depth_cache[ia] = _load_depth(seq, ia, frames_root)
    if ib not in depth_cache:
        depth_cache[ib] = _load_depth(seq, ib, frames_root)
    Da, Db = depth_cache[ia], depth_cache[ib]
    K = np.asarray(lib["meta"]["K"], float)
    fx, fy, cx, cy = K
    H, W = Da.shape
    ta = _load_track_map(sam3_dir, seq, a)
    tb = _load_track_map(sam3_dir, seq, b)
    pa = np.isin(ta, person_ids) if len(person_ids) else np.zeros_like(ta, bool)
    pb = np.isin(tb, person_ids) if len(person_ids) else np.zeros_like(tb, bool)
    sel = (ta == tid) & (Da > 0) & ~pa
    if int(sel.sum()) < 50:
        return None
    ys, xs = np.nonzero(sel)
    z = Da[sel]
    X = np.stack([(xs - cx) / fx * z, (ys - cy) / fy * z, z], 1)
    Ta, Tb = lib["T"][ia], lib["T"][ib]
    Xw = X @ Ta[:3, :3].T + Ta[:3, 3]
    Xb = (Xw - Tb[:3, 3]) @ Tb[:3, :3]
    zb = Xb[:, 2]
    ok = zb > 0.05
    ub = np.round(fx * Xb[:, 0] / np.maximum(zb, 1e-6) + cx).astype(int)
    vb = np.round(fy * Xb[:, 1] / np.maximum(zb, 1e-6) + cy).astype(int)
    ok &= (ub >= 0) & (ub < W) & (vb >= 0) & (vb < H)
    if int(ok.sum()) < 50:
        return None
    ub, vb, zb = ub[ok], vb[ok], zb[ok]
    dref = Db[vb, ub]
    ok2 = (dref > 0) & ~pb[vb, ub]
    if int(ok2.sum()) < 50:
        return None
    thr = np.maximum(0.05, 0.05 * dref[ok2])
    cv2 = _cv2()
    own = (tb == tid).astype(np.uint8)
    own_d = cv2.dilate(own, np.ones((7, 7), np.uint8)) > 0  # 3 px 容差，容忍深度噪声造成的投影偏移
    return dict(consistency=float(np.mean(np.abs(zb[ok2] - dref[ok2]) <= thr)),
                on_own=float(np.mean(own_d[vb[ok2], ub[ok2]])))


def _motion_evidence(sam3_dir, seq, tid, track_grids, person_ids, lattice, lib,
                     frames_root=None, max_pairs=12):
    frames = lattice["sequences"][seq]["frames"]
    grids = sorted(g for g in track_grids if frames[str(g)].get("lib_idx") is not None)
    if len(grids) < 2:
        return None
    ts = {g: frames[str(g)]["stamp"] for g in grids}
    pairs = [(a, b) for a, b in zip(grids[:-1], grids[1:]) if 0 < ts[b] - ts[a] <= 0.4]
    if len(pairs) < CHAIR_MIN_PAIRS:
        pairs = [(a, b) for a, b in zip(grids[:-1], grids[1:]) if 0 < ts[b] - ts[a] <= 1.0]
    if not pairs:
        return None
    idx = sorted(set(np.linspace(0, len(pairs) - 1, min(max_pairs, len(pairs))).round().astype(int).tolist()))
    pairs = [pairs[i] for i in idx]
    depth_cache = {}
    cons, own = [], []
    for a, b in pairs:
        r = _pair_consistency(sam3_dir, seq, a, b, tid, person_ids, lattice, lib, depth_cache,
                              frames_root)
        if r is not None:
            cons.append(r["consistency"])
            own.append(r["on_own"])
    if not cons:
        return None
    return dict(valid_pairs=len(cons), median_consistency=float(np.median(cons)),
                bad_frac=float(np.mean(np.asarray(cons) < 0.5)),
                median_on_own=float(np.median(own)),
                consistencies=[round(float(c), 3) for c in cons],
                on_own=[round(float(c), 3) for c in own])


def _classify(rec: dict):
    if rec["prompt"] in PERSON_PROMPTS:
        if rec["mean_prob"] >= PERSON_MIN_PROB and rec["area_median_px"] >= PERSON_MIN_AREA:
            return "exclude", "confirmed person (prob >= %.2f, area >= %d px)" % (PERSON_MIN_PROB, PERSON_MIN_AREA)
        return "keep", "low-confidence person; not auto-excluded (review)"
    m = rec.get("motion")
    if m is None:
        return "keep", "no depth evidence; not auto-excluded (review)"
    if m["valid_pairs"] < CHAIR_MIN_PAIRS:
        return "keep", f"insufficient motion evidence ({m['valid_pairs']} pairs); not auto-excluded"
    low_cons = m["median_consistency"] < CHAIR_DYN_MED or m["bad_frac"] >= CHAIR_DYN_BAD_FRAC
    # 第二证据: 反投影点在后帧是否仍落在该椅子自身 mask 内。静止椅子即使被人短暂遮挡，
    # 其表面仍应在原处；移动椅子的旧位置会落到背景/别处。两个证据同时支持才判移动，
    # 避免人物遮挡造成的深度不一致把静止椅子误删（用户口径：只排除确认移动的椅子）。
    low_own = m.get("median_on_own", 1.0) < 0.5
    if low_cons and low_own:
        return "exclude", ("moving chair: reprojection consistency median %.2f, bad-pair frac %.2f, "
                           "on-own-mask median %.2f"
                           % (m["median_consistency"], m["bad_frac"], m["median_on_own"]))
    if (not low_cons) and (not low_own):
        return "keep", ("static chair: reprojection consistent (median %.2f) and lands on own mask "
                        "(%.2f)" % (m["median_consistency"], m["median_on_own"]))
    return "keep", ("uncertain chair motion (consistency %.2f, bad frac %.2f, on-own %.2f); "
                    "not auto-excluded"
                    % (m["median_consistency"], m["bad_frac"], m["median_on_own"]))


def _groups(records: dict, prompt: str, stamps: dict, first_c, last_c):
    ids = sorted(t for t, r in records.items() if r["prompt"] == prompt)
    parent = {t: t for t in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    max_d = LINK_DIST_M[prompt]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            ra, rb = records[a], records[b]
            if ra["last_grid"] < rb["first_grid"]:
                gap = stamps[rb["first_grid"]] - stamps[ra["last_grid"]]
                ca, cb = last_c.get(a), first_c.get(b)
            elif rb["last_grid"] < ra["first_grid"]:
                gap = stamps[ra["first_grid"]] - stamps[rb["last_grid"]]
                ca, cb = last_c.get(b), first_c.get(a)
            else:
                continue  # 时间重叠 = 不同对象
            if gap <= LINK_GAP_S and ca is not None and cb is not None \
                    and float(np.linalg.norm(np.asarray(ca) - np.asarray(cb))) <= max_d:
                union(a, b)
    groups = defaultdict(list)
    for t in ids:
        groups[find(t)].append(t)
    return {str(k): v for k, v in groups.items()}


def cmd_designate(args):
    lattice = json.load(open(args.lattice))
    digest = lattice["selection_digest"]
    sam3_meta = {}
    out = dict(version="tum_mask_v1_candidate", status="candidate", selection_digest=digest,
               sam3_dir=_rel(os.path.abspath(args.sam3)), lattice=_rel(os.path.abspath(args.lattice)),
               prompts=list(PROMPTS), score_thr=SCORE_THR, created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
               sequences={})
    for seq in (getattr(args, "sequences", None) or sorted(lattice["sequences"])):
        t0 = time.time()
        tracks_path = os.path.join(args.sam3, seq, "tracks.json")
        if not os.path.exists(tracks_path):
            raise SystemExit(f"缺少 {tracks_path}")
        tracks = json.load(open(tracks_path))
        if os.path.exists(os.path.join(args.sam3, seq, "meta.json")):
            sam3_meta[seq] = json.load(open(os.path.join(args.sam3, seq, "meta.json")))
        if not tracks:
            out["sequences"][seq] = dict(n_tracks=0, no_candidates=True, tracks={}, groups={},
                                         note="SAM3 未产生候选; 需人工确认后注明 no_candidates_confirmed")
            print(f"[{seq}] 无候选", flush=True)
            continue
        lib = tum_io.load_sequence(seq, FRAMES_ROOT)
        frames = lattice["sequences"][seq]["frames"]
        stamps = {int(g): float(f["stamp"]) for g, f in frames.items()}
        stats = _scan_tracks(args.sam3, seq, lattice)
        person_ids = np.array(sorted(int(t) for t, v in tracks.items() if v.get("prompt") == "people"),
                              dtype=np.int64)
        records, first_c, last_c = {}, {}, {}
        for tid_s, info in sorted(tracks.items(), key=lambda kv: int(kv[0])):
            tid = int(tid_s)
            st = stats.get(tid)
            if not st:
                continue
            areas = np.asarray(st["areas"])
            grids = st["grids"]
            rec = dict(prompt=info.get("prompt"), n_frames=len(grids),
                       mean_prob=float(info.get("mean_prob", 0.0)),
                       area_median_px=float(np.median(areas)),
                       area_median_frac=float(np.median(areas) / (tum_io.H * tum_io.W)),
                       first_grid=int(grids[0]), last_grid=int(grids[-1]),
                       first_stamp=stamps[grids[0]], last_stamp=stamps[grids[-1]])
            # 所有轨迹都算运动证据（人也被记录，供审核参考；人的排除决定仍按提示词/置信度/面积）。
            # 排除人物像素时要去掉轨迹自身，否则人轨迹的证据会被自己全部遮掉。
            pid = person_ids[person_ids != tid] if person_ids.size else person_ids
            rec["motion"] = _motion_evidence(args.sam3, seq, tid, grids, pid, lattice, lib,
                                             args.frames_root)
            decision, reason = _classify(rec)
            rec["decision"], rec["reason"], rec["flags"] = decision, reason, []
            records[tid_s] = rec
            if rec["motion"] is None and rec["prompt"] == "chair":
                rec["flags"].append("no-depth-evidence")
            first_c[tid_s] = _centroid3d(args.sam3, seq, rec["first_grid"], tid, lattice, lib,
                                         args.frames_root)
            last_c[tid_s] = _centroid3d(args.sam3, seq, rec["last_grid"], tid, lattice, lib,
                                        args.frames_root)
        groups = {}
        for prompt in sorted({r["prompt"] for r in records.values()}):
            groups.update(_groups(records, prompt, stamps, first_c, last_c))
        # 组内传播: 同一对象的任一片段确认 → 全组排除
        group_rec = {}
        for gid, members in groups.items():
            prompt = records[members[0]]["prompt"]
            excl = [t for t in members if records[t]["decision"] == "exclude"]
            if excl:
                for t in members:
                    if records[t]["decision"] != "exclude":
                        records[t]["decision"] = "exclude"
                        records[t]["reason"] = f"linked to confirmed {'person' if prompt in PERSON_PROMPTS else 'moving chair'} {excl[0]}"
                        records[t]["flags"].append("linked-exclusion")
                group_rec[gid] = dict(prompt=prompt, members=members, decision="exclude",
                                      reason=f"linked to {excl}")
            else:
                group_rec[gid] = dict(prompt=prompt, members=members, decision="keep",
                                      reason="no confirmed dynamic member")
        for t, rec in records.items():
            for gid, members in groups.items():
                if t in members:
                    rec["group"] = gid
        n_ex = sum(r["decision"] == "exclude" for r in records.values())
        n_unc = sum("review" in (r["reason"] or "") or "uncertain" in (r["reason"] or "")
                    for r in records.values())
        out["sequences"][seq] = dict(n_tracks=len(records), n_excluded=n_ex,
                                     n_uncertain=n_unc, tracks=records, groups=group_rec)
        print(f"[{seq}] tracks={len(records)} persons={len(person_ids)} excluded={n_ex} "
              f"groups={len(group_rec)} ({time.time() - t0:.0f}s)", flush=True)
    out["sam3_meta"] = sam3_meta
    os.makedirs(args.out, exist_ok=True)
    _write_json_atomic(os.path.join(args.out, "designations_candidate.json"), out)
    _write_json_atomic(os.path.join(args.out, "candidates.json"), out)
    print(f"[done] {args.out}/designations_candidate.json (status=candidate; 审核后另存 designations.json 并置 status=confirmed)")


# ----------------------------------------------------------------- 审核材料

def _color_for(tid, prompt, excluded):
    if prompt in PERSON_PROMPTS:
        return (0, 0, 255) if excluded else (0, 140, 255)
    return (255, 0, 0) if excluded else (255, 160, 0)


def _overlay(rgb, tmap, decisions, alpha=0.45):
    out = rgb.copy()
    for tid in np.unique(tmap):
        if tid == 0:
            continue
        rec = decisions.get(str(int(tid)))
        if rec is None:
            color, exc = (128, 128, 128), False
        else:
            color, exc = _color_for(int(tid), rec.get("prompt"), rec.get("decision") == "exclude"), rec.get("decision") == "exclude"
        m = tmap == tid
        out[m] = (out[m] * (1 - alpha) + np.asarray(color) * alpha).astype(np.uint8)
    return out


def cmd_review(args):
    lattice = json.load(open(args.lattice))
    desig = json.load(open(args.designations))
    man = json.load(open(args.manifest))
    cv2 = _cv2()
    out = args.out or os.path.dirname(os.path.abspath(args.lattice))
    vdir = os.path.join(out, "review")
    os.makedirs(vdir, exist_ok=True)
    idx_rows = []
    seqs = getattr(args, "sequences", None) or sorted(lattice["sequences"])
    for seq in seqs:
        seq_info = desig["sequences"].get(seq, {})
        decisions = seq_info.get("tracks", {})
        frames = lattice["sequences"][seq]["frames"]
        order = sorted(int(g) for g in frames)
        rgb0 = cv2.imread(os.path.join(args.seq_root, seq, frames[str(order[0])]["rgb"]))
        if rgb0 is None:
            raise SystemExit(f"{seq}: 读不到 RGB")
        H, W = rgb0.shape[:2]
        vpath = os.path.join(vdir, f"{seq}_candidates.mp4")
        vw = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
        if not vw.isOpened():
            raise SystemExit("cv2.VideoWriter 无法打开（检查 ffmpeg/编码器）")
        for n, g in enumerate(order):
            f = frames[str(g)]
            rgb = cv2.imread(os.path.join(args.seq_root, seq, f["rgb"]))
            tmap = _load_track_map(args.sam3, seq, g)
            img = _overlay(rgb, tmap, decisions)
            n_ex = sum(decisions.get(str(int(t)), {}).get("decision") == "exclude" for t in np.unique(tmap) if t > 0)
            frac = float((np.isin(tmap, [int(t) for t, r in decisions.items() if r.get("decision") == "exclude"])).mean()) if decisions else 0.0
            cv2.putText(img, f"{seq.split('_')[-2]}_{seq.split('_')[-1]} t={f['stamp'] - frames[str(order[0])]['stamp']:.1f}s "
                             f"excl={frac * 100:.1f}% objs={n_ex}", (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            vw.write(img)
            if args.max_frames and n >= args.max_frames - 1:
                break
        vw.release()
        idx_rows.append((seq, seq_info.get("n_tracks", 0), seq_info.get("n_excluded", 0)))
        print(f"[review] {vpath}", flush=True)
    # 每样本接触表（只覆盖冻结帧）
    for s in man["samples"]:
        seq = s["seq"]
        if seq not in seqs:
            continue
        seq_info = desig["sequences"].get(seq, {})
        decisions = seq_info.get("tracks", {})
        frames = lattice["sequences"][seq]["frames"]
        gmap = {}
        for g, f in frames.items():
            if f.get("frozen"):
                gmap[int(f["lib_idx"])] = int(g)
        cols, tw, th, bar = 6, 200, 150, 22
        rows_n = (len(s["frames"]) + cols - 1) // cols
        sheet = np.full((rows_n * (th + bar), cols * tw, 3), 255, np.uint8)
        for k, lib_idx in enumerate(s["frames"]):
            g = gmap.get(int(lib_idx))
            if g is None:
                continue
            f = frames[str(g)]
            rgb = cv2.imread(os.path.join(args.seq_root, seq, f["rgb"]))
            tmap = _load_track_map(args.sam3, seq, g)
            img = _overlay(rgb, tmap, decisions)
            img = cv2.resize(img, (tw, th))
            r, c = divmod(k, cols)
            y0 = r * (th + bar)
            sheet[y0:y0 + th, c * tw:(c + 1) * tw] = img
            ex_ids = [int(t) for t, rec in decisions.items() if rec.get("decision") == "exclude"]
            frac = float(np.isin(tmap, ex_ids).mean()) if ex_ids else 0.0
            cv2.putText(sheet, f"{lib_idx} {frac * 100:.1f}%", (c * tw + 3, y0 + th + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(vdir, f"contact_{s['sample_id']}.png"), sheet)
    with open(os.path.join(vdir, "review_index.md"), "w") as f:
        f.write("# TUM mask v1 候选审核索引\n\n")
        f.write("红色 = people（排除），橙色 = people（未排除候选）；蓝色 = chair（排除），"
                "浅蓝 = chair（未排除候选）；灰色 = 无认定记录。\n")
        f.write("motion median = 轨迹像素按 GT 位姿/深度重投影到相邻帧的一致率中位（低 = 移动）；"
                "bad = 一致率 < 0.5 的帧对占比。\n\n")
        f.write("| 序列 | 候选轨迹 | 自动排除 | 叠加视频 |\n|---|---:|---:|---|\n")
        for seq, nt, ne in idx_rows:
            f.write(f"| {seq} | {nt} | {ne} | `{seq}_candidates.mp4` |\n")
        f.write("\n## 轨迹认定表\n\n")
        f.write("| 序列 | tid | prompt | 帧数 | mean_prob | 面积% | motion median | bad | on-own | 认定 | 理由 |\n")
        f.write("|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|\n")
        for seq in seqs:
            for tid, r in sorted(desig["sequences"].get(seq, {}).get("tracks", {}).items(),
                                 key=lambda kv: int(kv[0])):
                m = r.get("motion") or {}
                med = f"{m['median_consistency']:.2f}" if m else "—"
                bad = f"{m['bad_frac']:.2f}" if m else "—"
                own = f"{m.get('median_on_own', float('nan')):.2f}" if m else "—"
                f.write(f"| {seq} | {tid} | {r.get('prompt')} | {r.get('n_frames')} | "
                        f"{r.get('mean_prob', 0):.2f} | {r.get('area_median_frac', 0) * 100:.2f} | "
                        f"{med} | {bad} | {own} | **{r.get('decision')}** | {r.get('reason')} |\n")
        f.write("\n## 需人工重点确认（未排除的椅子 / 带标记的轨迹）\n\n")
        for seq in seqs:
            for tid, r in sorted(desig["sequences"].get(seq, {}).get("tracks", {}).items(),
                                 key=lambda kv: int(kv[0])):
                reason = r.get("reason") or ""
                needs_review = (r.get("flags") or "uncertain" in reason or "no depth" in reason
                                or "low-confidence" in reason or "insufficient" in reason)
                if r.get("decision") == "keep" and needs_review:
                    f.write(f"- {seq} tid={tid} ({r.get('prompt')}): {reason} "
                            f"flags={r.get('flags')}\n")
        f.write("\n接触表: `contact_<sample_id>.png`（每样本 24 个冻结帧）。\n\n")
        f.write("## 审核与发布\n\n")
        f.write("1. 观看叠加视频、抽查接触表，确认人物是否被完整覆盖、椅子是否真的移动、"
                "有无未覆盖的动态物体。\n")
        f.write("2. 如需修改，回复 `seq tid decision reason` 列表（decision = exclude / keep）；"
                "否则回复「全部按候选认定」。\n")
        f.write("3. 确认后 status 置 confirmed，再运行 export-masks 冻结 mask。\n")
    print(f"[done] review -> {vdir}")


# ----------------------------------------------------------------- mask 发布

def cmd_coverage(args):
    """候选/已确认认定下的 mask 覆盖预览（冻结帧）：人物、椅子、并集面积比例。"""
    lattice = json.load(open(args.lattice))
    desig = json.load(open(args.designations))
    man = json.load(open(args.manifest))
    seqs = getattr(args, "sequences", None) or sorted(lattice["sequences"])
    out = dict(selection_digest=lattice["selection_digest"], sequences={}, samples={})
    for seq in seqs:
        info = desig["sequences"].get(seq, {})
        decisions = info.get("tracks", {})
        ex_people = np.array(sorted(int(t) for t, r in decisions.items()
                                    if r.get("decision") == "exclude" and r.get("prompt") in PERSON_PROMPTS),
                             dtype=np.int64)
        ex_chair = np.array(sorted(int(t) for t, r in decisions.items()
                                   if r.get("decision") == "exclude" and r.get("prompt") == "chair"),
                            dtype=np.int64)
        frames = lattice["sequences"][seq]["frames"]
        per = {}
        for g, f in frames.items():
            if not f.get("frozen"):
                continue
            tmap = _load_track_map(args.sam3, seq, int(g))
            pe = np.isin(tmap, ex_people).mean() if len(ex_people) else 0.0
            ch = np.isin(tmap, ex_chair).mean() if len(ex_chair) else 0.0
            per[int(f["lib_idx"])] = dict(people=float(pe), chair=float(ch),
                                          union=float(np.isin(tmap, np.concatenate([ex_people, ex_chair])).mean())
                                          if (len(ex_people) + len(ex_chair)) else 0.0)
        vals = list(per.values())
        out["sequences"][seq] = dict(
            n_frames=len(per),
            frames_with_person=sum(v["people"] > 0 for v in vals),
            frames_with_chair=sum(v["chair"] > 0 for v in vals),
            mean_people_frac=float(np.mean([v["people"] for v in vals])) if vals else 0.0,
            mean_chair_frac=float(np.mean([v["chair"] for v in vals])) if vals else 0.0,
            mean_union_frac=float(np.mean([v["union"] for v in vals])) if vals else 0.0)
        for smp in man["samples"]:
            if smp["seq"] != seq:
                continue
            recs = [per[int(x)] for x in smp["frames"] if int(x) in per]
            out["samples"][smp["sample_id"]] = dict(
                seq=seq, n_frames=len(recs),
                frames_with_person=sum(r["people"] > 0 for r in recs),
                mean_people_frac=float(np.mean([r["people"] for r in recs])) if recs else 0.0,
                mean_chair_frac=float(np.mean([r["chair"] for r in recs])) if recs else 0.0,
                mean_union_frac=float(np.mean([r["union"] for r in recs])) if recs else 0.0)
        print(f"[coverage] {seq}: frozen={len(per)} person={out['sequences'][seq]['frames_with_person']} "
              f"chair={out['sequences'][seq]['frames_with_chair']} "
              f"area={out['sequences'][seq]['mean_union_frac'] * 100:.1f}%", flush=True)
    _write_json_atomic(os.path.join(args.out or os.path.dirname(os.path.abspath(args.lattice)),
                                    "coverage.json"), out)
    return out


def cmd_export_masks(args):
    lattice = json.load(open(args.lattice))
    desig = json.load(open(args.designations))
    if desig.get("status") != "confirmed":
        raise SystemExit("designations 未确认 (status != confirmed); 审核后置 status=confirmed 再发布")
    man = json.load(open(args.manifest))
    cv2 = _cv2()
    mask_root = args.out or os.path.join(os.path.dirname(os.path.abspath(args.lattice)), "masks")
    os.makedirs(mask_root, exist_ok=True)
    sam3_meta = {}
    for seq in sorted(lattice["sequences"]):
        p = os.path.join(args.sam3, seq, "meta.json")
        if os.path.exists(p):
            m = json.load(open(p))
            sam3_meta[seq] = {k: m.get(k) for k in ("model", "sam3_commit", "prompts", "seed_fracs",
                                                    "score_thr", "gpu", "torch", "n_frames", "n_chunks",
                                                    "seconds", "peak_mem_gib")}
    manifest = dict(version="v1", selection_digest=lattice["selection_digest"],
                    sam3_dir=_rel(os.path.abspath(args.sam3)), sam3_meta=sam3_meta,
                    designations=_rel(os.path.abspath(args.designations)),
                    designations_sha256=sha256_file(args.designations),
                    prompts=list(PROMPTS), score_thr=SCORE_THR, lattice_fps=lattice["fps"],
                    gap_s=lattice["gap_s"], dilation_px=0, resolution=[tum_io.W, tum_io.H],
                    created_at=time.strftime("%Y-%m-%d %H:%M:%S"), sequences={})
    hash_entries = []
    prompts_used = set()
    seqs = getattr(args, "sequences", None) or sorted(lattice["sequences"])
    for seq in seqs:
        info = desig["sequences"].get(seq, {})
        decisions = info.get("tracks", {})
        if info.get("no_candidates") and not info.get("no_candidates_confirmed"):
            raise SystemExit(f"{seq}: SAM3 无候选但未确认 no_candidates_confirmed; 不得作为空背景发布")
        ex_people = sorted(int(t) for t, r in decisions.items()
                           if r.get("decision") == "exclude" and r.get("prompt") in PERSON_PROMPTS)
        ex_chair = sorted(int(t) for t, r in decisions.items()
                          if r.get("decision") == "exclude" and r.get("prompt") == "chair")
        ex_all = np.array(sorted(set(ex_people) | set(ex_chair)), dtype=np.int64)
        frames = lattice["sequences"][seq]["frames"]
        seq_frames = []
        for g, f in sorted(frames.items(), key=lambda kv: int(kv[0])):
            if not f.get("frozen"):
                continue
            lib_idx = f["lib_idx"]
            tmap = _load_track_map(args.sam3, seq, int(g))
            if int(tmap.max()) == 0 and len(decisions) == 0 and not info.get("no_candidates_confirmed"):
                raise SystemExit(f"{seq}/{lib_idx}: 跟踪图全空且无候选认定; 疑似生成失败")
            m = np.isin(tmap, ex_all).astype(np.uint8)
            people = np.isin(tmap, np.asarray(ex_people, dtype=np.int64)).astype(np.uint8)
            chair = np.isin(tmap, np.asarray(ex_chair, dtype=np.int64)).astype(np.uint8)
            p = os.path.join(mask_root, seq, f"{int(lib_idx):06d}.png")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            cv2.imwrite(p, m)
            rel = os.path.relpath(p, mask_root)
            h = sha256_file(p)
            n = m.size
            rec = dict(idx=int(lib_idx), grid=int(g), stamp=float(f["stamp"]), path=rel, sha256=h,
                       area_frac=float(m.sum() / n), people_frac=float(people.sum() / n),
                       chair_frac=float(chair.sum() / n),
                       empty_reason=None if m.any() else "no_excluded_object_visible")
            seq_frames.append(rec)
            hash_entries.append((seq, int(lib_idx), h))
        prompts_used.update(r.get("prompt") for r in decisions.values())
        manifest["sequences"][seq] = dict(
            n_frames=len(seq_frames),
            excluded_people=ex_people, excluded_chair=ex_chair,
            tracks={t: dict(prompt=r.get("prompt"), decision=r.get("decision"), reason=r.get("reason"),
                            group=r.get("group"), motion=r.get("motion"), flags=r.get("flags"))
                    for t, r in decisions.items()},
            frames=seq_frames)
        print(f"[{seq}] masks={len(seq_frames)} people={len(ex_people)} chair={len(ex_chair)}", flush=True)
    # 每个冻结帧都必须有 mask（manifest 的 30×24 帧全覆盖）
    have = {(s, r["idx"]) for s, d in manifest["sequences"].items() for r in d["frames"]}
    miss = [(s["sample_id"], int(f)) for s in man["samples"] if s["seq"] in seqs
            for f in s["frames"] if (s["seq"], int(f)) not in have]
    if miss:
        raise SystemExit(f"缺失 {len(miss)} 个冻结帧的 mask: {miss[:5]}")
    manifest["prompts"] = sorted(p for p in prompts_used if p)
    digest = sha256_bytes(json.dumps(
        dict(selection=lattice["selection_digest"], designations=manifest["designations_sha256"],
             hashes=sorted(hash_entries)), sort_keys=True).encode())
    manifest["mask_digest"] = digest
    _write_json_atomic(os.path.join(mask_root, "mask_manifest.json"), manifest)
    # 供报告使用的逐样本覆盖统计
    stats = dict(selection_digest=lattice["selection_digest"], mask_digest=digest, samples={})
    for s in man["samples"]:
        if s["seq"] not in seqs:
            continue
        recs = [r for seq, d in manifest["sequences"].items() if seq == s["seq"]
                for r in d["frames"] if int(r["idx"]) in set(int(x) for x in s["frames"])]
        stats["samples"][s["sample_id"]] = dict(
            seq=s["seq"], n_frames=len(recs),
            mean_area_frac=float(np.mean([r["area_frac"] for r in recs])) if recs else 0.0,
            mean_people_frac=float(np.mean([r["people_frac"] for r in recs])) if recs else 0.0,
            mean_chair_frac=float(np.mean([r["chair_frac"] for r in recs])) if recs else 0.0,
            n_frames_with_mask=sum(r["area_frac"] > 0 for r in recs),
            frames=[dict(idx=r["idx"], area_frac=r["area_frac"], people_frac=r["people_frac"],
                         chair_frac=r["chair_frac"]) for r in recs])
    _write_json_atomic(os.path.join(mask_root, "mask_stats.json"), stats)
    print(f"[done] mask_digest={digest[:12]} -> {mask_root}")


# ----------------------------------------------------------------- 残余动态诊断

def _partner_frame(lattice, seq, target_grid, lo=0.3, hi=1.5):
    frames = lattice["sequences"][seq]["frames"]
    order = [(float(frames[str(g)]["stamp"]), int(g)) for g in sorted(int(x) for x in frames)
             if frames[str(g)].get("lib_idx") is not None]
    if not order:
        return None
    t0 = frames[str(target_grid)]["stamp"]
    best, bd = None, 1e9
    for t, g in order:
        dt = abs(t - t0)
        if g == target_grid or not (lo <= dt <= hi):
            continue
        d = abs(dt - 0.7)
        if d < bd:
            best, bd = g, d
    return best


def cmd_residual(args):
    lattice = json.load(open(args.lattice))
    desig = json.load(open(args.designations))
    man = json.load(open(args.manifest))
    cv2 = _cv2()
    out = args.out or os.path.dirname(os.path.abspath(args.lattice))
    res = dict(selection_digest=lattice["selection_digest"], samples={})
    for s in args.samples or [x["sample_id"] for x in man["samples"]]:
        sample = next(x for x in man["samples"] if x["sample_id"] == s)
        seq = sample["seq"]
        if seq not in lattice["sequences"] or (getattr(args, "sequences", None) and seq not in args.sequences):
            continue
        frames = lattice["sequences"][seq]["frames"]
        gmap = {int(f["lib_idx"]): int(g) for g, f in frames.items() if f.get("frozen")}
        decisions = desig["sequences"].get(seq, {}).get("tracks", {})
        cand_ids = np.array(sorted(int(t) for t in decisions), dtype=np.int64)
        ex_ids = np.array(sorted(int(t) for t, r in decisions.items() if r.get("decision") == "exclude"),
                          dtype=np.int64)
        lib = tum_io.load_sequence(seq, FRAMES_ROOT)
        rows = []
        for lib_idx in sample["frames"]:
            g = gmap.get(int(lib_idx))
            if g is None:
                continue
            partner = _partner_frame(lattice, seq, g)
            if partner is None:
                continue
            ia, ib = int(lib_idx), frames[str(partner)]["lib_idx"]
            if ib is None:
                continue
            Da, Db = _load_depth(seq, ia, args.frames_root), _load_depth(seq, ib, args.frames_root)
            K = np.asarray(lib["meta"]["K"], float)
            fx, fy, cx, cy = K
            Ta, Tb = lib["T"][ia], lib["T"][ib]
            tmap = _load_track_map(args.sam3, seq, g)
            cand = np.isin(tmap, cand_ids) if len(cand_ids) else np.zeros((tum_io.H, tum_io.W), bool)
            excl = np.isin(tmap, ex_ids) if len(ex_ids) else np.zeros((tum_io.H, tum_io.W), bool)
            stride = args.stride
            ys, xs = np.mgrid[0:tum_io.H:stride, 0:tum_io.W:stride]
            z = Da[ys, xs]
            sel = z > 0
            ys, xs, z = ys[sel], xs[sel], z[sel]
            X = np.stack([(xs - cx) / fx * z, (ys - cy) / fy * z, z], 1)
            Xw = X @ Ta[:3, :3].T + Ta[:3, 3]
            Xb = (Xw - Tb[:3, 3]) @ Tb[:3, :3]
            zb = Xb[:, 2]
            ok = zb > 0.05
            ub = np.round(fx * Xb[:, 0] / np.maximum(zb, 1e-6) + cx).astype(int)
            vb = np.round(fy * Xb[:, 1] / np.maximum(zb, 1e-6) + cy).astype(int)
            ok &= (ub >= 0) & (ub < tum_io.W) & (vb >= 0) & (vb < tum_io.H)
            dref = np.zeros_like(zb)
            dref[ok] = Db[vb[ok], ub[ok]]
            ok &= dref > 0
            thr = np.maximum(0.10, 0.10 * dref)
            bad = ok & (np.abs(zb - dref) > thr)
            c = cand[ys, xs]
            e = excl[ys, xs]
            valid = ok & ~c
            rows.append(dict(idx=int(lib_idx), partner_grid=int(partner),
                             partner_idx=int(ib) if ib is not None else None,
                             n_valid=int(valid.sum()),
                             uncovered_inconsistent_frac=float(bad[valid].mean()) if valid.any() else None,
                             n_masked=int((ok & e).sum()),
                             inside_excluded_inconsistent_frac=float(bad[ok & e].mean()) if (ok & e).any() else None))
        vals = [r["uncovered_inconsistent_frac"] for r in rows if r["uncovered_inconsistent_frac"] is not None]
        res["samples"][s] = dict(seq=seq, frames=rows,
                                 median_uncovered=float(np.median(vals)) if vals else None,
                                 max_uncovered=float(np.max(vals)) if vals else None)
        print(f"[residual] {s}: median uncovered inconsistent {res['samples'][s]['median_uncovered']}", flush=True)
    _write_json_atomic(os.path.join(out, "residual.json"), res)
    print(f"[done] residual -> {out}/residual.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ef = sub.add_parser("export-frames")
    ef.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ef.add_argument("--frames-root", default=FRAMES_ROOT)
    ef.add_argument("--seq-root", default=SEQ_ROOT)
    ef.add_argument("--fps", type=float, default=LATTICE_FPS)
    ef.add_argument("--gap-s", type=float, default=GAP_S)
    ef.add_argument("--context-s", type=float, default=1.5)
    ef.add_argument("--time-range", nargs="*", default=None, help="seq:t0:t1（试跑用）")
    ef.add_argument("--out", required=True)
    dg = sub.add_parser("designate")
    dg.add_argument("--sam3", required=True)
    dg.add_argument("--lattice", required=True)
    dg.add_argument("--frames-root", default=FRAMES_ROOT)
    dg.add_argument("--sequences", nargs="*", default=None)
    dg.add_argument("--out", required=True)
    rv = sub.add_parser("review")
    rv.add_argument("--sam3", required=True)
    rv.add_argument("--lattice", required=True)
    rv.add_argument("--designations", required=True)
    rv.add_argument("--manifest", default=DEFAULT_MANIFEST)
    rv.add_argument("--seq-root", default=SEQ_ROOT)
    rv.add_argument("--fps", type=float, default=LATTICE_FPS)
    rv.add_argument("--max-frames", type=int, default=None)
    rv.add_argument("--sequences", nargs="*", default=None)
    rv.add_argument("--out", default=None)
    cv = sub.add_parser("coverage")
    cv.add_argument("--sam3", required=True)
    cv.add_argument("--lattice", required=True)
    cv.add_argument("--designations", required=True)
    cv.add_argument("--manifest", default=DEFAULT_MANIFEST)
    cv.add_argument("--sequences", nargs="*", default=None)
    cv.add_argument("--out", default=None)
    em = sub.add_parser("export-masks")
    em.add_argument("--sam3", required=True)
    em.add_argument("--lattice", required=True)
    em.add_argument("--designations", required=True)
    em.add_argument("--manifest", default=DEFAULT_MANIFEST)
    em.add_argument("--sequences", nargs="*", default=None)
    em.add_argument("--out", default=None)
    rs = sub.add_parser("residual")
    rs.add_argument("--sam3", required=True)
    rs.add_argument("--lattice", required=True)
    rs.add_argument("--designations", required=True)
    rs.add_argument("--manifest", default=DEFAULT_MANIFEST)
    rs.add_argument("--frames-root", default=FRAMES_ROOT)
    rs.add_argument("--samples", nargs="*", default=None)
    rs.add_argument("--sequences", nargs="*", default=None)
    rs.add_argument("--stride", type=int, default=2)
    rs.add_argument("--out", default=None)
    args = ap.parse_args()
    {"export-frames": cmd_export_frames, "designate": cmd_designate, "review": cmd_review,
     "coverage": cmd_coverage, "export-masks": cmd_export_masks,
     "residual": cmd_residual}[args.cmd](args)


if __name__ == "__main__":
    main()
