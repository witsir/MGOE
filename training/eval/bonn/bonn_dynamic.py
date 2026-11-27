"""OCCAM dynamic benchmark: Bonn RGB-D Dynamic 一键离线评估。

v2 (2026-10-31, 现行 Bonn 协议): 每段视频一个输入集合; 先选互补位姿, 再在相近位姿内挑清晰帧,
形成 10 ⊂ 16 ⊂ 24 嵌套分档。prepare 只扫描候选 (CPU, 不运行模型), select 写 windows_v2.json,
freeze 逐视频冻结最大可用档并按各档实际输入重算 R/R_box, eval 用 --tier {10,16,24} 读取冻结清单。
各档分别输出实际应用指标, 并比较固定 10 帧档的 fixed10 / pose_fixed10。v1 窗口协议保留用于历史复现。

子命令 (从 repo 根目录或任意位置运行; GPU 节点上先跑 ~/.local/bin/watchdog_sshfs.sh):
  export-frames  v1: 序列网格帧清单; v2 (--manifest): 跟踪清单 = 网格帧 ∪ 选中帧 ∪ 上下文帧 ∪ 目标提示帧,
                 另写 publish.txt (只含选中帧), 供 sam3_video_masks.py (ProcessData 环境) 做 SAM3 视频跟踪。
  designate      由 SAM3 视频轨迹认定每个序列的排除对象 (人/气球 + 确认的目标箱子), 写 designations.json。
                 v2 沿用 v1 认定, 不因补帧重新改变任务对象。
  export-masks   v1: 由轨迹与认定写出网格帧 mask/overlay; v2 (--frames --reference-version v1): 已有
                 mask_v1 的选中帧直接继承, 只为缺失帧使用新轨迹; track_map 的 unmapped/ambiguous 报错,
                 不导出背景。用户检查、修改后发布该版本, 后续命令只读发布版本。
  prepare   v2 默认: 整段视频候选扫描 (位姿、清晰度/曝光、邻域与诊断图); v1 (--protocol v1): 渲染静态地图、
           逐帧分类、统计候选窗口。v2 不运行模型, 参数见 selection.SELECTION_V2。
  select    v2 默认: 由 candidates.json 写 windows_v2.json (每视频一个集合, 10/16/24 嵌套, 位姿覆盖与质量诊断)。
           v1 (--protocol v1): 按 SELECTION_V1 阈值选窗口。
  freeze   按清单生成逐帧 GT 缓存; v2 逐视频缓存最大可用档, 并把每档 R/R_box 与共视统计写回清单。
  eval     对一个 checkpoint 跑 raw / masked / masked_box 推理; v2 必须给 --tier, 输出逐视频与汇总 JSON。
           stock 补评估可用 --modes masked_white masked_black masked_box_white masked_box_black,
           --skip-static 复用原静态 raw; --resume 按 meta 与逐视频输入身份合并已完成结果。
  compare  两份 eval JSON 配对比较; v2 校验协议/档位/digest/mask/实际帧/缓存哈希, 不一致拒绝配对。
  compare-tiers 同一 checkpoint 的 10/16/24 结果在共同视频集合上比较; fixed10/pose_fixed10 与原生 R_N 分开。

  python training/eval/bonn/bonn_dynamic.py prepare                       # v2 扫描 → output/bonn/v2/prepare
  python training/eval/bonn/bonn_dynamic.py select --mask-version v2      # → training/eval/bonn/windows_v2.json
  python training/eval/bonn/bonn_dynamic.py freeze --manifest training/eval/bonn/windows_v2.json \\
      --cloud <vox2mm.npy> --cache-dir output/bonn/v2/cache
  python training/eval/bonn/bonn_dynamic.py eval --ckpt training/vggt_ckpt/vggt_1b.pt --ablation A0_ft \\
      --manifest training/eval/bonn/windows_v2.json --cache-dir output/bonn/v2/cache --tier 10 \\
      --out output/bonn/v2/results/n10/stock.json
  python training/eval/bonn/bonn_dynamic.py compare output/bonn/v2/results/n10/stock.json \\
      output/bonn/v2/results/n10/A2.json

输入模式 (pixel_mask 约定同 training/eval/runner.py):
  raw         原始帧; 有 mask 通道的臂传全零 pixel_mask, 其余传 None
  masked      M_dyn 内填 ImageNet 均值色; 有通道的臂传 M_dyn
  masked_box  M_box 内填均值色; 有通道的臂传 M_box
  masked_white / masked_black           M_dyn 内填 [1,1,1] / [0,0,0]
  masked_box_white / masked_box_black   M_box 内填 [1,1,1] / [0,0,0]
  posthoc     不额外推理: raw 预测删去 M_dyn 内的点 (前景残留归零, 恢复区无预测)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

BONN_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.dirname(BONN_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EVAL_DIR))
for p in (BONN_DIR, EVAL_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import bonn_io  # noqa: E402
import gt as bgt  # noqa: E402
import instances as binst  # noqa: E402
import metrics as bm  # noqa: E402
import selection as bsel  # noqa: E402
import v2_results as bres  # noqa: E402
import windows as bw  # noqa: E402
from view_tiers import nested_subset  # noqa: E402

MEAN_FILL = np.array([0.485, 0.456, 0.406], dtype=np.float32)
WHITE_FILL = np.array([1.0, 1.0, 1.0], dtype=np.float32)
BLACK_FILL = np.array([0.0, 0.0, 0.0], dtype=np.float32)
# Existing modes stay first so old callers and result files keep their meaning.  The four stock
# fill probes only change the RGB written inside the selected mask; all other evaluation logic is shared.
MODE_SPECS = {
    "raw": dict(mask_type=None, fill="none", fill_rgb=None),
    "masked": dict(mask_type="M_dyn", fill="mean", fill_rgb=MEAN_FILL),
    "masked_box": dict(mask_type="M_box", fill="mean", fill_rgb=MEAN_FILL),
    "masked_white": dict(mask_type="M_dyn", fill="white", fill_rgb=WHITE_FILL),
    "masked_black": dict(mask_type="M_dyn", fill="black", fill_rgb=BLACK_FILL),
    "masked_box_white": dict(mask_type="M_box", fill="white", fill_rgb=WHITE_FILL),
    "masked_box_black": dict(mask_type="M_box", fill="black", fill_rgb=BLACK_FILL),
}
MODES = ("raw", "masked", "masked_box")
STOCK_FILL_MODES = ("masked_white", "masked_black", "masked_box_white", "masked_box_black")
ALL_MODES = tuple(MODE_SPECS)
DEFAULT_CLOUD = os.path.join(bonn_io.DEFAULT_ROOT, "derived", "rgbd_bonn_groundtruth_vox2mm.npy")
V2_DIR = os.path.join(REPO_ROOT, "output", "bonn", "v2")
V2_PREPARE = os.path.join(V2_DIR, "prepare")
V2_CACHE = os.path.join(V2_DIR, "cache")
V2_RESULTS = os.path.join(V2_DIR, "results")
V2_SAM3 = os.path.join(V2_DIR, "sam3_video")


def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return None


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def window_key(seq, frames):
    return f"{seq}@{frames[0]}"


# ----------------------------------------------------------------- prepare


def _overlay(rgb, r):
    vis = rgb.astype(np.float32) / 255 * 0.55
    col = lambda m, c: vis.__setitem__(m, vis[m] * 0.4 + np.array(c) * 0.6)  # noqa: E731
    col(r["V_vis"], (0.1, 0.8, 0.2))
    col(r["stale"], (0.2, 0.3, 1.0))
    col(r["M_dyn"] & ~r["excl_raw"], (1.0, 0.6, 0.0))
    col(r["excl_raw"], (0.9, 0.1, 0.1))
    col(r["dyn_raw"] & ~r["M_dyn"], (0.9, 0.2, 0.9))
    col(r["R"], (0.0, 0.9, 0.9))
    edge = r["M_box"] & ~np.pad(r["M_box"], 1)[2:, 1:-1] | r["M_box"] & ~np.pad(r["M_box"], 1)[1:-1, 2:] \
        | r["M_box"] & ~np.pad(r["M_box"], 1)[:-2, 1:-1] | r["M_box"] & ~np.pad(r["M_box"], 1)[1:-1, :-2]
    vis[edge] = (1.0, 1.0, 0.0)
    return np.clip(vis, 0, 1)


def save_overlay(path, seq, idx, ras, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = [0, len(idx) // 3, 2 * len(idx) // 3, len(idx) - 1]
    fig, axes = plt.subplots(2, len(pick), figsize=(4.2 * len(pick), 6.4), squeeze=False)
    for c, j in enumerate(pick):
        r = {k: ras[k][j] for k in ("V_vis", "stale", "M_dyn", "dyn_raw", "excl_raw", "R", "M_box")}
        rgb = bonn_io.read_rgb(ras["frames"][j])
        axes[0, c].imshow(rgb)
        axes[0, c].set_title(f"frame {idx[j]}", fontsize=8)
        axes[1, c].imshow(_overlay(rgb, r))
        axes[1, c].set_title(f"excl={r['excl_raw'].mean():.1%} mapout-not-excl={(r['dyn_raw'] & ~r['M_dyn']).mean():.1%} "
                             f"R={int(r['R'].sum())}", fontsize=8)
        for a in axes[:, c]:
            a.axis("off")
    fig.suptitle(f"{title}\ngreen=V_vis red=excluded orange=dilation magenta=map-out not excluded blue=stale "
                 f"cyan=R yellow=M_box", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def save_distributions(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = ["motion_path_m", "motion_rot_deg", "static_covis", "static_view_change",
            "dyn_cov_mean", "dyn_frames_frac", "R_over_Mdyn", "R_px", "R_box_over_Mbox", "Ds_cover"]
    dyn = [r for r in rows if not r["static_seq"]]
    fig, axes = plt.subplots(2, 5, figsize=(22, 8))
    for ax, k in zip(axes.ravel(), keys):
        vals = np.array([r[k] for r in dyn], float)
        ax.hist(vals, bins=30, color="#4C72B0")
        q = np.percentile(vals, [10, 25, 50, 75, 90])
        ax.set_title(f"{k}\nq10/25/50/75/90 = " + "/".join(f"{x:.3g}" for x in q), fontsize=9)
    fig.suptitle(f"Bonn candidate windows (dynamic sequences, n={len(dyn)})")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def cmd_prepare(args):
    if getattr(args, "protocol", "v2") == "v1":
        return cmd_prepare_v1(args)
    return cmd_prepare_v2(args)


def cmd_prepare_v2(args):
    """整段视频候选扫描 (CPU): 位姿、清晰度/曝光、位姿邻域与诊断图; 不运行模型。"""
    out = args.out or V2_PREPARE
    os.makedirs(os.path.join(out, "pose"), exist_ok=True)
    os.makedirs(os.path.join(out, "quality"), exist_ok=True)
    seqs = []
    for name in args.sequences or bonn_io.list_sequences(args.root):
        t0 = time.time()
        seq = bonn_io.load_sequence(name, args.root)
        scan = bsel.candidate_frames(seq, args.root)
        scan["n_quality_failed"] = bsel.score_quality(scan["candidates"], bsel.SELECTION_V2, args.root,
                                                      getattr(args, "workers", 16))
        slots = bsel.pose_slots(scan["candidates"], bsel.SELECTION_V2)
        order = bsel.order_slots(slots, bsel.SELECTION_V2)
        scan.update(seq=name, is_static=seq.is_static, n_slots=len(slots),
                    n_distinct_slots=bsel.distinct_slot_count(slots, bsel.SELECTION_V2))
        seqs.append(scan)
        bsel.plot_pose(os.path.join(out, "pose", f"{name}.png"), name, scan["candidates"], slots,
                       order=order, title=f"{name}: {len(scan['candidates'])} candidates, "
                                         f"{len(slots)} pose slots, {len(order)} distinct")
        bsel.plot_quality(os.path.join(out, "quality", f"{name}.png"), name, scan["candidates"],
                          title=f"{name}: sharpness / exposure")
        print(f"[prepare-v2] {name}: frames={scan['n_frames_associated']} candidates={scan['n_candidates']} "
              f"dup_rgb={scan['n_duplicate_rgb']} slots={len(slots)} distinct={len(order)} "
              f"({time.time() - t0:.0f}s)", flush=True)
    doc = dict(meta=dict(protocol=bsel.PROTOCOL, root=args.root, selection=bsel.SELECTION_V2,
                         git_rev=git_rev(), n_sequences=len(seqs),
                         pose_source="GT poses (offline evaluation input; not given to the model)",
                         note="候选扫描不含模型推理; 参数在查看模型成绩前固定"),
               sequences=seqs)
    path = os.path.join(out, "candidates.json")
    with open(path, "w") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
    print(f"[done] {len(seqs)} sequences -> {path}", flush=True)


def cmd_prepare_v1(args):
    import torch
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "overlays"), exist_ok=True)
    cloud = bgt.load_cloud(args.cloud, args.device)
    print(f"[cloud] {len(cloud)} points on {args.device}", flush=True)
    rows, seq_info = [], {}
    for name in args.sequences or bonn_io.list_sequences(args.root):
        seq = bonn_io.load_sequence(name, args.root)
        cands = bw.candidate_windows(seq, args.S, args.k)[: args.max_windows_per_seq]
        seq_info[name] = dict(n_frames=len(seq.frames), depth_listed=seq.n_depth_listed,
                              depth_missing=seq.n_depth_missing, unassociated=seq.n_unassociated,
                              n_candidates=len(cands))
        t0 = time.time()
        for w, idx in enumerate(cands):
            ras = bw.window_rasters(seq, idx, cloud, args.root, args.mask_version)
            st = bw.window_stats(seq, idx, ras)
            rows.append(st)
            if w == len(cands) // 2:
                save_overlay(os.path.join(args.out, "overlays", f"{name}@{idx[0]}.png"), seq, idx, ras,
                             f"{name} frames {idx[0]}..{idx[-1]}")
            del ras
            torch.cuda.empty_cache() if args.device.startswith("cuda") else None
        print(f"[{name}] frames={len(seq.frames)} windows={len(cands)} {time.time() - t0:.0f}s", flush=True)
    out = dict(meta=dict(S=args.S, k=args.k, cloud=args.cloud, git_rev=git_rev(),
                         tau=dict(abs=bgt.TAU_ABS, rel=bgt.TAU_REL), dilate_px=bgt.DILATE_PX,
                         box_pad=bgt.BOX_PAD, min_component_frac=bgt.MIN_COMPONENT_FRAC,
                         assoc_tol_s=bonn_io.ASSOC_TOL, mask_version=args.mask_version),
               sequences=seq_info, windows=rows)
    with open(os.path.join(args.out, "candidates.json"), "w") as f:
        json.dump(out, f, indent=1)
    save_distributions(os.path.join(args.out, "distributions.png"), rows)
    print(f"[done] {len(rows)} candidate windows -> {args.out}", flush=True)


# ----------------------------------------------------------------- designate


def _load_designations(path):
    with open(path) as f:
        return json.load(f)["sequences"]


def cmd_designate(args):
    """序列级排除对象认定 (instances.designate_sequence), 写出 designations.json。"""
    cloud = bgt.load_cloud(args.cloud, args.device)
    render = lambda T: bgt.render_static_depth(cloud, T).cpu().numpy()  # noqa: E731
    result = {}
    for name in args.sequences or bonn_io.list_sequences(args.root):
        t0 = time.time()
        seq = bonn_io.load_sequence(name, args.root)
        result[name] = binst.designate_sequence(seq, args.sam3_video, render)
        ex = [f"{t}:{d['prompt'] if d['source'] == 'text' else 'target'}" for t, d in result[name].items() if d["excluded"]]
        fp = [t for t, d in result[name].items() if not d["excluded"]]
        print(f"[{name}] excluded={ex} not_excluded={fp} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(meta=dict(sam3_video=args.sam3_video, git_rev=git_rev(), map_out_min=binst.MAP_OUT_MIN,
                                 sample_frames=binst.SAMPLE_FRAMES), sequences=result), f, indent=1)
    print(f"[done] -> {args.out}")


# ----------------------------------------------------------------- export-masks


def cmd_export_masks(args):
    """写出 mask_<版本>/ 与 overlay_<版本>/。v1: 网格帧, 由 SAM3 轨迹按 designations 编号。
    v2 (给 --frames): 只写发布清单中的帧; --reference-version 已有的帧直接继承, 缺失帧用 track_map,
    其中 unmapped/ambiguous/缺记录会显式报错, 不导出为背景。"""
    cloud = bgt.load_cloud(args.cloud, args.device)
    render = lambda T: bgt.render_static_depth(cloud, T).cpu().numpy()  # noqa: E731
    designations = _load_designations(args.designations) if args.designations else None
    if args.frames and not args.reference_version and not args.overlay_only:
        raise SystemExit("--frames 需要 --reference-version: 已有确认 mask 的帧必须直接继承")
    frames_by_seq = None
    if args.frames:
        frames_by_seq = {}
        for line in open(args.frames):
            seq, idx, _ = line.split()
            frames_by_seq.setdefault(seq, []).append(int(idx))
    names = args.sequences or (sorted(frames_by_seq) if frames_by_seq else bonn_io.list_sequences(args.root))
    for name in names:
        t0 = time.time()
        seq = bonn_io.load_sequence(name, args.root)
        if frames_by_seq is not None:
            frames = sorted(set(frames_by_seq.get(name, [])))
            if not frames:
                print(f"[{name}] no publish frames, skipped", flush=True)
                continue
        else:
            frames = list(range(0, len(seq.frames), args.lattice))
        track_map = None
        if frames_by_seq is not None and args.sam3_video:
            p = os.path.join(args.sam3_video, name, "track_map.json")
            if os.path.exists(p):
                track_map = json.load(open(p))
            elif not args.overlay_only:
                # 空 map 让缺参考 mask 的帧显式报错; 全部继承参考 mask 的序列仍可发布。
                track_map = {}
        info = binst.export_sequence(seq, frames, args.root, args.version, render, args.sam3_video, designations,
                                     track_map=track_map, reference_version=args.reference_version,
                                     overlay_only=args.overlay_only)
        print(f"[{name}] {info} {time.time() - t0:.0f}s", flush=True)
    print(f"[done] mask_{args.version}/ overlay_{args.version}/ under {args.root}/<序列>/")


# ----------------------------------------------------------------- export-frames


def cmd_export_frames(args):
    """帧清单。v1: 每 k 帧的网格帧。v2 (给 --manifest): 跟踪清单 = 网格帧 ∪ 选中帧 ∪ 上下文帧 ∪ 目标提示帧;
    另写发布清单 (只含选中帧), 上下文帧只用于跟踪, 不成为模型输入或 R 的观测来源。"""
    if args.manifest:
        man = json.load(open(args.manifest))
        if man.get("version") != "windows_v2":
            raise SystemExit("--manifest 须为 windows_v2")
        selected = {}
        for v in man["videos"]:
            fs = set()
            for n in bsel.TIERS:
                t = v["tiers"][str(n)]
                if t["available"]:
                    fs.update(int(f) for f in t["frames"])
            selected[v["seq"]] = fs
        targets = json.load(open(args.targets))["sequences"] if args.targets else {}
        os.makedirs(args.out_dir, exist_ok=True)
        track_rows, pub_rows = [], []
        for name in bonn_io.list_sequences(args.root):
            core = selected.get(name, set())
            if not core:
                print(f"[export-frames-v2] {name}: no available tier, skipped", flush=True)
                continue
            seq = bonn_io.load_sequence(name, args.root)
            lattice = set(range(0, len(seq.frames), args.lattice))
            context = set()
            for i in core:
                context.update(range(max(0, i - args.context), min(len(seq.frames), i + args.context + 1)))
            prompt = set()
            for t in targets.get(name, []):
                prompt.add(int(t["frame"]))
                for p in t.get("extra_prompts", []):
                    prompt.add(int(p["frame"]))
            tracking = sorted(lattice | core | context | prompt)
            rel = lambda i: os.path.join(name, "rgb", os.path.basename(seq.frames[i].rgb))  # noqa: E731
            track_rows += [(name, i, rel(i)) for i in tracking]
            pub_rows += [(name, i, rel(i)) for i in sorted(core)]
            print(f"[export-frames-v2] {name}: track={len(tracking)} publish={len(core)}", flush=True)
        with open(os.path.join(args.out_dir, "tracking.txt"), "w") as f:
            f.writelines(f"{s} {i} {r}\n" for s, i, r in track_rows)
        with open(os.path.join(args.out_dir, "publish.txt"), "w") as f:
            f.writelines(f"{s} {i} {r}\n" for s, i, r in pub_rows)
        print(f"[done] tracking {len(track_rows)} frames, publish {len(pub_rows)} frames -> {args.out_dir}")
        return
    rows = []
    for name in bonn_io.list_sequences(args.root):
        seq = bonn_io.load_sequence(name, args.root)
        rows += [(name, i, os.path.join(name, "rgb", os.path.basename(seq.frames[i].rgb)))
                 for i in range(0, len(seq.frames), args.lattice)]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.writelines(f"{s} {i} {r}\n" for s, i, r in rows)
    print(f"[done] lattice k={args.lattice}: {len(rows)} frames -> {args.out}")


# ----------------------------------------------------------------- select

# 2026-10-08 用户确认 (依据 prepare 分布, 未看任何模型成绩)。静态组只作有效性参照, 静态几何能力由专门评估集承担。
SELECTION_V1 = dict(motion_path_m=0.15, motion_rot_deg=10.0, static_view_change=0.2, static_covis=0.9,
                    dyn_cov_mean=0.02, dyn_frames_frac=0.5, recovery_R_px=50_000, static_per_seq=8)


def select_windows(rows, th):
    """动态组: 相机运动 (路径或旋转) + 视角变化 + 静态共视 + 排除物体覆盖; 恢复子集另要求 R 像素数。
    静态参照组: 同样的运动 / 视角 / 共视条件, 每序列按时间均匀取 static_per_seq 个。"""
    def camera_ok(w):
        return ((w["motion_path_m"] >= th["motion_path_m"] or w["motion_rot_deg"] >= th["motion_rot_deg"])
                and w["static_view_change"] >= th["static_view_change"] and w["static_covis"] >= th["static_covis"])

    out = []
    for w in rows:
        if not w["static_seq"] and camera_ok(w) and w["dyn_cov_mean"] >= th["dyn_cov_mean"] \
                and w["dyn_frames_frac"] >= th["dyn_frames_frac"]:
            out.append(dict(w, group="dynamic", recovery_subset=w["R_px"] >= th["recovery_R_px"]))
    for name in sorted({w["seq"] for w in rows if w["static_seq"]}):
        ok = sorted((w for w in rows if w["seq"] == name and camera_ok(w)), key=lambda w: w["frames"][0])
        pick = np.unique(np.linspace(0, len(ok) - 1, min(th["static_per_seq"], len(ok))).round().astype(int))
        out += [dict(ok[i], group="static", recovery_subset=False) for i in pick]
    keep = ("seq", "frames", "ts", "group", "recovery_subset", "motion_path_m", "motion_rot_deg",
            "static_view_change", "dyn_cov_mean", "R_px")
    return [{k: w[k] for k in keep} for w in out]


def cmd_select(args):
    if getattr(args, "protocol", "v2") == "v1":
        return cmd_select_v1(args)
    return cmd_select_v2(args)


def cmd_select_v2(args):
    """由候选扫描构建 windows_v2: 每视频一个集合, 10/16/24 按代表位姿嵌套; 写最终诊断图。"""
    with open(args.candidates) as f:
        doc = json.load(f)
    man = bsel.build_manifest(doc, bsel.SELECTION_V2, args.mask_version, git_rev())
    with open(args.out, "w") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
        f.write("\n")
    viz = args.viz_dir or os.path.join(V2_PREPARE, "selected")
    os.makedirs(viz, exist_ok=True)
    by_name = {r["seq"]: r for r in doc["sequences"]}
    for v in man["videos"]:
        rec = by_name[v["seq"]]
        cands = rec["candidates"]
        slots = bsel.pose_slots(cands, bsel.SELECTION_V2)
        order = bsel.order_slots(slots, bsel.SELECTION_V2)
        chosen = bsel.choose_frames(cands, slots, bsel.SELECTION_V2)
        usable = [s for s in order if chosen.get(s) is not None and chosen[s].get("quality_ok")]
        sel_chosen = {s: chosen[s] for s in usable}
        bsel.plot_pose(os.path.join(viz, f"pose_{v['seq']}.png"), v["seq"], cands, slots,
                       chosen=sel_chosen, order=usable,
                       title=f"{v['seq']}: selected {len(usable)} distinct poses "
                             f"(n10/n16/n24 = {v['n_distinct_slots']})")
        bsel.plot_quality(os.path.join(viz, f"quality_{v['seq']}.png"), v["seq"], cands,
                          chosen=sel_chosen, title=f"{v['seq']}: selected frames")
        bsel.contact_sheet(os.path.join(viz, f"contact_{v['seq']}.jpg"), cands, chosen, usable,
                           v["seq"], doc["meta"]["root"])
    dyn = [v for v in man["videos"] if v["group"] == "dynamic"]
    sta = [v for v in man["videos"] if v["group"] == "static"]
    avail = {n: sum(v["tiers"][str(n)]["available"] for v in man["videos"]) for n in bsel.TIERS}
    print(f"[done] windows_v2: {len(man['videos'])} videos (dynamic {len(dyn)}, static {len(sta)}); "
          f"available n10={avail[10]} n16={avail[16]} n24={avail[24]}; "
          f"digest={man['selection_digest'][:12]} -> {args.out}", flush=True)


def cmd_select_v1(args):
    with open(args.candidates) as f:
        cand = json.load(f)
    wins = select_windows(cand["windows"], SELECTION_V1)
    man = dict(version=args.version, mask_version=cand["meta"]["mask_version"], thresholds=SELECTION_V1,
               candidates_meta=cand["meta"], git_rev=git_rev(), windows=wins)
    with open(args.out, "w") as f:
        json.dump(man, f, indent=1)
    dyn = [w for w in wins if w["group"] == "dynamic"]
    print(f"[done] {args.version}: dynamic {len(dyn)} (recovery {sum(w['recovery_subset'] for w in dyn)}), "
          f"static {len(wins) - len(dyn)} -> {args.out}")


# ----------------------------------------------------------------- freeze


def cmd_freeze(args):
    with open(args.manifest) as f:
        man = json.load(f)
    if man.get("version") == "windows_v2":
        return cmd_freeze_v2(args, man)
    return cmd_freeze_v1(args, man)


def cmd_freeze_v2(args, man):
    """逐视频冻结最大可用档的逐帧 GT 缓存; 每档按实际输入重算 R / R_box 并记录共视统计。"""
    import torch
    cloud = bgt.load_cloud(args.cloud, args.device)
    cache_dir = args.cache_dir or V2_CACHE
    os.makedirs(cache_dir, exist_ok=True)
    tag = f"v2-{man['mask_version']}-{man['selection_digest'][:8]}"
    man["cache_tag"] = tag
    seqs = {}
    for v in man["videos"]:
        avail = [n for n in bsel.TIERS if v["tiers"][str(n)]["available"]]
        if not avail:
            v["cache"] = dict(available=False, reason="; ".join(v["notes"]) or "insufficient distinct poses")
            print(f"[freeze-v2] {v['seq']}: no tier, skipped", flush=True)
            continue
        nmax = max(avail)
        tmax = v["tiers"][str(nmax)]
        idx = [int(i) for i in tmax["frames"]]
        seq = seqs.get(v["seq"]) or seqs.setdefault(v["seq"], bonn_io.load_sequence(v["seq"], args.root))
        assert all(0 <= i < len(seq.frames) for i in idx), f"{v['seq']}: 帧序号越界"
        ts = [seq.frames[i].ts for i in idx]
        assert np.allclose(ts, tmax["ts"]), f"{v['seq']}: 帧关联与清单不一致"
        assert [os.path.basename(seq.frames[i].rgb) for i in idx] == [os.path.basename(x) for x in tmax["rgb"]], \
            f"{v['seq']}: RGB 与清单不一致"
        ras = bw.window_rasters(seq, idx, cloud, args.root, man["mask_version"])
        key = f"{v['seq']}@{tag}.n{nmax}"
        path = os.path.join(cache_dir, f"{key}.npz")
        h = bw.save_window_cache(path, v["seq"], idx, ras)
        v["cache"] = dict(available=True, key=key, path=os.path.relpath(path, REPO_ROOT), hash=h,
                          n_frames=len(idx), frames=idx, tier=nmax)
        c0 = bw.cache_dict(ras, v["seq"], idx)
        for n in avail:
            t = v["tiers"][str(n)]
            positions = [idx.index(int(f)) for f in t["frames"]]
            ct = tier_cache(c0, positions)
            rt = bw.subset_raster(ras, positions)
            rt["R"], rt["R_box"] = ct["R"], ct["R_box"]
            stats = bw.window_stats(seq, [int(f) for f in t["frames"]], rt)
            t.update(cache_key=key, cache_hash=h, positions=positions, stats=stats)
        print(f"[freeze-v2] {v['seq']}: n{nmax} cache={key} R={int(ras['R'].sum())} "
              f"tiers={avail}", flush=True)
    with open(args.manifest, "w") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"[done] {len(man['videos'])} videos -> {cache_dir}; hashes/stats written to {args.manifest}")


def cmd_freeze_v1(args, man):
    cloud = bgt.load_cloud(args.cloud, args.device)
    cache_dir = args.cache_dir or os.path.join(REPO_ROOT, "output", "bonn", "cache")
    os.makedirs(cache_dir, exist_ok=True)
    seqs = {}
    for w in man["windows"]:
        seq = seqs.get(w["seq"]) or seqs.setdefault(w["seq"], bonn_io.load_sequence(w["seq"], args.root))
        idx = w["frames"]
        ts = [seq.frames[i].ts for i in idx]
        assert np.allclose(ts, w["ts"]), f"{w['seq']}: 帧关联与清单不一致"
        ras = bw.window_rasters(seq, idx, cloud, args.root, man["mask_version"])
        path = os.path.join(cache_dir, f"{window_key(w['seq'], idx)}.npz")
        w["cache_hash"] = bw.save_window_cache(path, w["seq"], idx, ras)
        print(f"[freeze] {window_key(w['seq'], idx)} R={int(ras['R'].sum())}", flush=True)
    with open(args.manifest, "w") as f:
        json.dump(man, f, indent=1)
        f.write("\n")
    print(f"[done] {len(man['windows'])} windows cached -> {cache_dir}; hashes written to {args.manifest}")


# ----------------------------------------------------------------- eval


def preprocess(rgbs, masks):
    """crop 模式 (同 load_and_preprocess_images): 宽 → 518, 高按比例取整到 14 倍数; mask 用 nearest。"""
    import cv2
    from PIL import Image
    h0, w0 = rgbs[0].shape[:2]
    new_w = 518
    new_h = round(h0 * (new_w / w0) / 14) * 14
    assert new_h <= 518
    ims = [np.asarray(Image.fromarray(r).resize((new_w, new_h), Image.Resampling.BICUBIC), np.float32) / 255
           for r in rgbs]
    ms = [cv2.resize(m.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST) > 0 for m in masks]
    return np.stack(ims), np.stack(ms)


def mode_spec_json(mode: str) -> dict:
    """JSON-safe description of one input condition (no numpy arrays)."""
    spec = MODE_SPECS[mode]
    return dict(mask_type=spec["mask_type"], fill=spec["fill"],
                fill_rgb=None if spec["fill_rgb"] is None else [float(x) for x in spec["fill_rgb"]],
                pixel_mask=("zero" if mode == "raw" else "mask"))


def condition_mask(c, mode: str):
    """Mask used for both RGB fill and the corresponding evaluation condition."""
    spec = MODE_SPECS[mode]
    return c["M_dyn"] if spec["mask_type"] is None else c[spec["mask_type"]]


def apply_fill_rgb(ims, ms, fill_rgb):
    """Return a copy of inputs with only `ms` pixels changed to `fill_rgb` (None = no fill)."""
    x = np.array(ims, copy=True)
    if fill_rgb is not None:
        x[ms] = np.asarray(fill_rgb, dtype=x.dtype)
    return x


def run_model(model, passes_mask, ims, ms, fill_rgb, device, dtype):
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    x = apply_fill_rgb(ims, ms, fill_rgb)
    images = torch.from_numpy(x).permute(0, 3, 1, 2)[None].to(device)
    pm = None
    if passes_mask:
        pm = torch.from_numpy(ms if fill_rgb is not None else np.zeros_like(ms)).float()[None, :, None].to(device)
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
        pred = model(images=images, pixel_mask=pm, query_points=None)
    with torch.cuda.amp.autocast(dtype=torch.float64):
        extri, _ = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    depth = pred["depth"][0, ..., 0].float()
    depth = torch.nn.functional.interpolate(depth[:, None], size=(bonn_io.H, bonn_io.W),
                                            mode="bilinear", align_corners=False)[:, 0]
    return extri[0].double().cpu().numpy(), depth.cpu().numpy()


def evaluate_mode(extri, depth, c, mask, posthoc=False):
    control = c["V_vis"] & ~mask
    s = bm.depth_scale(depth, c["D_s"], control)
    pred_s = depth * s
    if posthoc:
        pred_s = np.where(mask, np.nan, pred_s)
    rec = dict(pose=bm.pose_metrics(extri, c["T_gt_cam"]), depth_scale=s,
               control=bm.region_depth(pred_s, c["D_s"], control),
               leakage=bm.leakage(pred_s, c["D_s"], c["dyn_raw"] & c["excl_raw"], c["D_s"] > 0))
    for name, R in (("R", c["R"]), ("R_box", c["R_box"])):
        rec[name] = bm.region_depth(pred_s, c["D_s"], R)
        rec[name + "_vis"] = bm.region_depth(pred_s, c["D_s"], R & c["V_vis"])
        rec[name + "_hidden"] = bm.region_depth(pred_s, c["D_s"], R & ~c["V_vis"])
    return rec


def tier_cache(c, sel):
    """窗口缓存只取 sel 中的帧 (帧轴 = 0 的逐帧数组), 并按这些输入帧重算 R / R_box:
    V_other-input 只看其他**实际输入**帧的共视 (gt.supported_elsewhere), 所以 R 依赖输入集合, 每档都要重算。"""
    import torch
    S = len(c["ts"])
    out = {k: (v[sel] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == S else v) for k, v in c.items()}
    Ds, V = torch.from_numpy(out["D_s"]), torch.from_numpy(out["V_vis"])
    T, G = torch.from_numpy(np.asarray(out["T_gt_cam"], np.float64)), torch.from_numpy(out["G_static"])
    for name, M in (("R", out["M_dyn"]), ("R_box", out["M_box"])):
        Mt = torch.from_numpy(M)
        out[name] = torch.stack([bgt.supported_elsewhere(i, Mt[i] & G[i], Ds, V, Mt, T) for i in range(len(sel))]).numpy()
    return out


def fixed_set_metric(depth_t, ct, mask_t):
    """固定像素集主指标 (v2 为 fixed10): 只评 10 帧档的帧, 像素为 R₁₀ (按这 10 帧输入算的恢复集合)。
    尺度也只用这 10 帧的 control 区 (V_vis 且未被排除) 对齐, 使各档比较同一批目标像素与同一组对齐像素。
    嵌套代表位姿保证 R₁₀ ⊆ R₁₆ ⊆ R₂₄; R₁₀ 为空时只返回 n_px=0, 不把缺失当作零误差。

    `fixed10.leakage` 另用固定前景评价区域: 这 10 帧的 `dyn_raw & excl_raw` (真实动态物体所在像素),
    与 R₁₀ (被排除且其他输入可见的背景) 是不同的评价集合; 尺度同样只用这 10 帧的 control 区。
    它检验更多输入帧是否减少仍留在已删除前景上的预测, 不能与 R₁₀ 背景深度误差混为一项。"""
    s = bm.depth_scale(depth_t, ct["D_s"], ct["V_vis"] & ~mask_t)
    pred = depth_t * s
    rec = {"depth_scale": s, "n_frames": int(len(ct["ts"]))}
    for name in ("R", "R_box"):
        rec[name] = bm.region_depth(pred, ct["D_s"], ct[name])
        rec[name + "_vis"] = bm.region_depth(pred, ct["D_s"], ct[name] & ct["V_vis"])
        rec[name + "_hidden"] = bm.region_depth(pred, ct["D_s"], ct[name] & ~ct["V_vis"])
    rec["leakage"] = bm.leakage(pred, ct["D_s"], ct["dyn_raw"] & ct["excl_raw"], ct["D_s"] > 0)
    return rec


def _flatten(rec, prefix=""):
    out = {}
    for k, v in rec.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and v is not None:
            out[f"{prefix}{k}"] = v
    return out


COVERAGE_STRATA = ((0.0, 0.2), (0.2, 0.6), (0.6, 1.01))


def summarize(per_window, manifest):
    """按组汇总: dynamic (动态组全部)、recovery (恢复子集)、按排除覆盖分档的 dynamic、static (静态参照组, 仅 raw)。"""
    groups = {"dynamic": [], "recovery": [], "static": []}
    for w in manifest["windows"]:
        key = window_key(w["seq"], w["frames"])
        if key not in per_window:
            continue
        groups[w["group"]].append(key)
        if w["recovery_subset"]:
            groups["recovery"].append(key)
        if w["group"] == "dynamic":
            lo, hi = next(b for b in COVERAGE_STRATA if b[0] <= w["dyn_cov_mean"] < b[1])
            groups.setdefault(f"dynamic_cov{lo:g}-{min(hi, 1):g}", []).append(key)
    summary = {}
    for group, keys in groups.items():
        for mode in ALL_MODES + ("posthoc",):
            flat = [_flatten(per_window[k][mode]) for k in keys if mode in per_window[k]]
            if not flat:
                continue
            metric_names = sorted({m for f in flat for m in f})
            summary[f"{group}/{mode}"] = {
                m: dict(mean=float(np.mean([f[m] for f in flat if m in f])),
                        median=float(np.median([f[m] for f in flat if m in f])),
                        n=sum(m in f for f in flat))
                for m in metric_names if not m.endswith("n_px")}
            summary[f"{group}/{mode}"]["n_windows"] = len(flat)
    return summary


def summarize_v2(per_video, manifest, tier):
    """v2 汇总: 以视频为单位, 动态组与静态参照组分开; 数量由清单计算, 不写死。"""
    groups = {"dynamic": [], "static": []}
    for v in manifest["videos"]:
        if v["seq"] in per_video:
            groups[v["group"]].append(v["seq"])
    summary = {}
    for group, keys in groups.items():
        for mode in ALL_MODES + ("posthoc",):
            flat = [_flatten(per_video[k]["modes"][mode]) for k in keys if mode in per_video[k]["modes"]]
            if not flat:
                continue
            names = sorted({m for f in flat for m in f})
            summary[f"{group}/{mode}"] = {
                m: dict(mean=float(np.mean([f[m] for f in flat if m in f])),
                        median=float(np.median([f[m] for f in flat if m in f])),
                        n=sum(m in f for f in flat))
                for m in names
            }
            summary[f"{group}/{mode}"]["n_videos"] = len(flat)
    summary["availability"] = {
        "tier": int(tier),
        "n_dynamic": len(groups["dynamic"]), "n_static": len(groups["static"]),
        "n_videos": len(per_video),
        "manifest_available": {
            "dynamic": sum(v["group"] == "dynamic" and v["tiers"][tier]["available"] for v in manifest["videos"]),
            "static": sum(v["group"] == "static" and v["tiers"][tier]["available"] for v in manifest["videos"]),
        },
    }
    return summary


def cmd_eval(args):
    with open(args.manifest) as f:
        man = json.load(f)
    if man.get("version") == "windows_v2":
        return cmd_eval_v2(args, man)
    return cmd_eval_v1(args, man)


def _write_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def _resume_meta_error(meta: dict, expected: dict) -> str | None:
    for key, want in expected.items():
        got = meta.get(key)
        if got != want:
            return f"meta.{key} 不一致: {got!r} != {want!r}"
    return None


def cmd_eval_v2(args, man):
    """v2: 只读冻结的 10/16/24 帧清单; 各档按实际输入报 R_N, 并报固定 10 帧档的 fixed10 与共同帧 pose。

    `--modes` 可只选新增条件; `--resume` 会按完整 meta/视频输入身份合并已完成视频和模式。
    `--skip-static` 用于只补动态视频的 fill 条件, 静态 raw 由原结果复用, 不重复前馈。
    """
    import torch
    from runner import load_for_eval
    if args.tier is None:
        raise SystemExit("windows_v2 manifest 需要 --tier {10,16,24}")
    tier = str(args.tier)
    requested = list(args.modes or [])
    if not requested:
        raise SystemExit("--modes 不能为空")
    unknown = [m for m in requested if m not in MODE_SPECS]
    if unknown:
        raise SystemExit(f"未知 input mode: {unknown}")
    videos = [v for v in man["videos"] if v["tiers"][tier]["available"]]
    if args.sequences:
        videos = [v for v in videos if v["seq"] in args.sequences]
    if args.skip_static:
        videos = [v for v in videos if v["group"] != "static"]
    if args.max_videos:
        videos = videos[: args.max_videos]
    if not videos:
        raise SystemExit(f"清单中没有可用的 {tier} 帧档视频")
    by_seq = {v["seq"]: v for v in videos}
    device = args.device
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    dtype_name = "bf16" if dtype == torch.bfloat16 else "fp16"
    run_modes = list(requested)
    if any(m in STOCK_FILL_MODES for m in run_modes) and dtype_name != "bf16":
        raise SystemExit("stock fill conditions require bf16; refusing fp16")
    try:
        code_sha = file_sha256(os.path.abspath(__file__))
    except OSError:
        # The source can be replaced while a job is starting (review/fix window); do not make
        # evaluation depend on a transient unlink.  The running interpreter is the actual version.
        code_sha = None
    manifest_sha = file_sha256(args.manifest)
    expected_meta = dict(benchmark="bonn_dynamic_v2", ckpt=args.ckpt, ablation=args.ablation,
                         protocol=man.get("protocol"), selection_digest=man.get("selection_digest"),
                         mask_version=man.get("mask_version"), manifest_sha256=manifest_sha,
                         tier=int(args.tier), dtype=dtype_name, git_rev=git_rev())
    per_video = {}
    old_modes = []
    if os.path.exists(args.out):
        if not args.resume:
            raise SystemExit(f"{args.out} 已存在; 使用 --resume 按完整身份续跑, 或换输出路径")
        with open(args.out) as f:
            old = json.load(f)
        err = _resume_meta_error(old.get("meta", {}), expected_meta)
        if err:
            raise SystemExit(f"拒绝复用已有结果: {err}")
        old_modes = list(old.get("meta", {}).get("modes", []))
        if any(m not in MODE_SPECS for m in old_modes):
            raise SystemExit(f"已有结果含未知 mode: {old_modes}")
        old_specs = old.get("meta", {}).get("mode_specs", {})
        for m in old_modes:
            if old_specs.get(m) != mode_spec_json(m):
                raise SystemExit(f"拒绝复用 {m}: mode_specs 与当前实现不一致")
        per_video = old.get("per_video", {})
        for seq, rec in per_video.items():
            v = by_seq.get(seq)
            if v is None:
                raise SystemExit(f"已有结果包含不在当前档位/筛选中的视频: {seq}")
            t = v["tiers"][tier]
            if rec.get("frames") != [int(f) for f in t["frames"]]:
                raise SystemExit(f"拒绝复用 {seq}: 实际帧列表不一致")
            if rec.get("cache_key") != v["cache"].get("key") or rec.get("cache_hash") != v["cache"].get("hash"):
                raise SystemExit(f"拒绝复用 {seq}: 缓存身份不一致")
            if rec.get("tier") != int(args.tier):
                raise SystemExit(f"拒绝复用 {seq}: tier 不一致")
    wrapped, _cfg, passes_mask = load_for_eval(args.ckpt, args.ablation, args.config, args.overrides, device)
    model = wrapped.model
    cache_dir = args.cache_dir or V2_CACHE
    t0 = time.time()
    ran = 0
    for n, v in enumerate(videos):
        t = v["tiers"][tier]
        static = v["group"] == "static"
        modes_here = ["raw"] if static else run_modes
        have = per_video.get(v["seq"], {})
        missing = [m for m in modes_here if m not in have.get("modes", {})]
        if not missing:
            continue
        cache_path = os.path.join(cache_dir, f"{v['cache']['key']}.npz")
        cache = bw.load_window_cache(cache_path, v["cache"]["hash"])
        cache_frames = [int(x) for x in cache["frames"]]
        pos = [cache_frames.index(int(f)) for f in t["frames"]]
        c = tier_cache(cache, pos)
        t10 = v["tiers"]["10"]
        c10 = p10 = None
        if t10["available"]:
            pos10 = [cache_frames.index(int(f)) for f in t10["frames"]]
            c10 = tier_cache(cache, pos10)
            p10 = [t["frames"].index(int(f)) for f in t10["frames"]]
        frames = [bonn_io.Frame(ts, os.path.join(args.root, str(rgb)), "", T)
                  for ts, rgb, T in zip(c["ts"], c["rgb"], c["T_gt_cam"])]
        rgbs = [bonn_io.read_rgb(f) for f in frames]
        rec = have.get("modes", {})
        for mode in missing:
            spec = MODE_SPECS[mode]
            mask = condition_mask(c, mode)
            ims, ms = preprocess(rgbs, mask)
            extri, depth = run_model(model, passes_mask, ims, ms, fill_rgb=spec["fill_rgb"],
                                     device=device, dtype=dtype)
            rec[mode] = evaluate_mode(extri, depth, c, mask)
            if c10 is not None and not static:
                mask10 = condition_mask(c10, mode)
                rec[mode]["fixed10"] = fixed_set_metric(depth[p10], c10, mask10)
                rec[mode]["pose_fixed10"] = bm.pose_metrics(extri[p10], c["T_gt_cam"][p10])
            if mode == "raw" and not static:
                rec["posthoc"] = evaluate_mode(extri, depth, c, c["M_dyn"], posthoc=True)
        per_video[v["seq"]] = dict(video=v["seq"], group=v["group"], tier=int(args.tier),
                                   frames=[int(f) for f in t["frames"]], n_frames=len(t["frames"]),
                                   cache_key=v["cache"]["key"], cache_hash=v["cache"]["hash"],
                                   stats=t.get("stats"), modes=rec)
        meta_modes = list(dict.fromkeys(old_modes + run_modes))
        if any(x["group"] == "static" for x in videos):
            meta_modes = list(dict.fromkeys(meta_modes + ["raw"]))
        meta = dict(expected_meta, passes_mask=passes_mask, manifest=args.manifest,
                    manifest_version=man.get("version"), modes=meta_modes,
                    mode_specs={m: mode_spec_json(m) for m in meta_modes},
                    code_sha256=code_sha, n_videos=len(per_video))
        out = dict(meta=meta, summary=summarize_v2(per_video, man, tier), per_video=per_video)
        _write_json_atomic(args.out, out)
        ran += 1
        r = rec.get(missing[0], rec.get("masked", rec.get("raw", rec[next(iter(rec))])))
        print(f"[{n + 1}/{len(videos)}] {v['seq']} n{tier} mode={missing[0]} "
              f"ATE={r['pose']['ate_m']:.3f} R.abs_rel={r['R']['abs_rel']} "
              f"leak={r['leakage']['fg_residual_rate']} ({time.time() - t0:.0f}s)", flush=True)
    if ran == 0:
        print(f"[done] all requested modes already complete -> {args.out}")
    else:
        print(f"[done] {ran} videos updated -> {args.out}")


def cmd_eval_v1(args, man):
    import torch
    from runner import load_for_eval
    windows = [w for w in man["windows"] if not args.sequences or w["seq"] in args.sequences]
    windows = windows[: args.max_windows] if args.max_windows else windows
    device = args.device
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    wrapped, _cfg, passes_mask = load_for_eval(args.ckpt, args.ablation, args.config, args.overrides, device)
    model = wrapped.model
    cache_dir = args.cache_dir or os.path.join(REPO_ROOT, "output", "bonn", "cache")
    per_window, t0 = {}, time.time()
    for n, w in enumerate(windows):
        key = window_key(w["seq"], w["frames"])
        c = bw.load_window_cache(os.path.join(cache_dir, f"{key}.npz"), w.get("cache_hash"))
        frames = [bonn_io.Frame(ts, os.path.join(args.root, str(rgb)), "", T)
                  for ts, rgb, T in zip(c["ts"], c["rgb"], c["T_gt_cam"])]
        rgbs = [bonn_io.read_rgb(f) for f in frames]
        c4 = pos4 = None
        if args.num_views:  # 帧数分档: 窗口内嵌套取帧 (4 ⊂ 10 ⊂ 16), 按输入帧重算 R; 另算 4 帧档固定像素集主指标
            sel = nested_subset(len(frames), args.num_views, args.view_seed, key)
            sel4 = nested_subset(len(frames), 4, args.view_seed, key)
            pos4 = [sel.index(i) for i in sel4]
            c4 = tier_cache(c, sel4)
            c = tier_cache(c, sel)
            rgbs = [rgbs[i] for i in sel]
        rec = {}
        static = w["group"] == "static"  # 无排除物体: 三种输入相同, 只跑 raw
        for mode in (["raw"] if static else args.modes):
            spec = MODE_SPECS[mode]
            mask = condition_mask(c, mode)
            ims, ms = preprocess(rgbs, mask)
            extri, depth = run_model(model, passes_mask, ims, ms, fill_rgb=spec["fill_rgb"],
                                     device=device, dtype=dtype)
            rec[mode] = evaluate_mode(extri, depth, c, mask)
            if c4 is not None and not static:
                mask4 = condition_mask(c4, mode)
                rec[mode]["fixed4"] = fixed_set_metric(depth[pos4], c4, mask4)
            if mode == "raw" and not static:
                rec["posthoc"] = evaluate_mode(extri, depth, c, c["M_dyn"], posthoc=True)
        per_window[key] = rec
        r = rec.get("masked", rec.get("raw", rec[next(iter(rec))]))
        print(f"[{n + 1}/{len(windows)}] {key} ATE={r['pose']['ate_m']:.3f} "
              f"R.abs_rel={r['R']['abs_rel']} leak={r['leakage']['fg_residual_rate']} "
              f"({time.time() - t0:.0f}s)", flush=True)
    out = dict(meta=dict(benchmark="bonn_dynamic", ckpt=args.ckpt, ablation=args.ablation,
                         passes_mask=passes_mask, manifest=args.manifest, manifest_version=man.get("version"),
                         modes=list(args.modes), git_rev=git_rev(), n_windows=len(per_window),
                         num_views=args.num_views, view_seed=args.view_seed),
               summary=summarize(per_window, man), per_window=per_window)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[done] {len(per_window)} windows -> {args.out}")


# ----------------------------------------------------------------- compare

LOWER_BETTER = ("ate_m", "rpe_t_m", "rpe_r_deg", "abs_rel", "abs_m", "fg_residual_rate")


def compare_v2(a, b):
    """v2 配对: 协议、档位、选帧 digest、mask 版本、实际帧列表与缓存哈希都一致才配对。"""
    keys, err = bres.paired_video_keys(a, b)
    if err:
        raise SystemExit(f"拒绝受控配对: {err}")
    ma, mb = a["meta"], b["meta"]
    print(f"A = {ma['ckpt']} ({ma['ablation']}) tier n{ma['tier']}\n"
          f"B = {mb['ckpt']} ({mb['ablation']}) tier n{mb['tier']}")
    print(f"paired videos: {len(keys)}  (Δ = B − A; better = B 更优的视频数)")
    show = ["pose.ate_m", "pose.rpe_r_deg", "control.abs_rel", "R.abs_rel", "R.abs_m", "R_box.abs_rel",
            "R_box_vis.abs_rel", "R_box_hidden.abs_rel", "leakage.fg_residual_rate",
            "fixed10.R.abs_rel", "fixed10.R_box.abs_rel", "fixed10.leakage.fg_residual_rate",
            "pose_fixed10.ate_m", "pose_fixed10.rpe_r_deg"]
    modes = sorted({m for k in keys for m in a["per_video"][k]["modes"]}
                   & {m for k in keys for m in b["per_video"][k]["modes"]})
    for mode in modes:
        print(f"\n== {mode}")
        for m in show:
            pairs = []
            for k in keys:
                va_, vb_ = a["per_video"][k]["modes"], b["per_video"][k]["modes"]
                if mode not in va_ or mode not in vb_:
                    continue
                fa, fb = _flatten(va_[mode]), _flatten(vb_[mode])
                if m in fa and m in fb and np.isfinite(fa[m]) and np.isfinite(fb[m]):
                    pairs.append((fa[m], fb[m]))
            if not pairs:
                continue
            va, vb = np.array(pairs).T
            d = vb - va
            sign = -1 if m.split(".")[-1] in LOWER_BETTER else 1
            print(f"  {m:32s} A={np.median(va):.4f} B={np.median(vb):.4f} medianΔ={np.median(d):+.4f} "
                  f"better={int((sign * d > 0).sum())}/{len(d)}")


def compare_v2_tiers(results, mode="masked"):
    """同一 checkpoint 的 10/16/24 结果在共同视频集合上比较; 原生 R_N 与 fixed10 分开。"""
    common, rejected, err = bres.common_video_keys(results)
    if err:
        raise SystemExit(f"拒绝跨档比较: {err}")
    ref = results[10]["meta"]
    print(f"checkpoint = {ref['ckpt']} ({ref['ablation']})  digest={ref['selection_digest'][:12]}  "
          f"mask={ref['mask_version']}")
    n_dyn = sum(results[10]["per_video"][k].get("group") == "dynamic" for k in common)
    n_sta = len(common) - n_dyn
    print(f"共同视频: {len(common)} 条 (dynamic {n_dyn}, static {n_sta})")
    print("名单: " + ", ".join(common))
    if rejected:
        print("剔除的共同候选:")
        for k, why in rejected.items():
            print(f"  {k}: {why}")
    fixed_metrics = ["fixed10.R.abs_rel", "fixed10.R_box_hidden.abs_rel",
                     "fixed10.leakage.fg_residual_rate", "fixed10.leakage.n_px",
                     "pose_fixed10.ate_m", "pose_fixed10.rpe_r_deg"]
    native_metrics = ["R.abs_rel", "R_box_hidden.abs_rel", "leakage.fg_residual_rate",
                      "pose.ate_m", "pose.rpe_r_deg"]
    vals = {(t, m): bres.metric_values(results[t], common, mode, m, "dynamic")
            for t in bres.TIERS for m in fixed_metrics + native_metrics}

    def show(title, metrics):
        print(f"\n== {title} ({mode}, dynamic)")
        for m in metrics:
            line = f"  {m:34s}"
            for t in bres.TIERS:
                x = bres.median_or_none(vals[(t, m)])
                line += f" n{t}={'—' if x is None else f'{x:.5g}'}({len(vals[(t, m)])})"
            print(line)

    show("fixed10 / 共同帧 pose (帧数效果以此为准)", fixed_metrics)
    show("各档原生 R_N / pose (另行报告)", native_metrics)
    if n_sta:
        print(f"\n== static 参照组原生 raw (共同 static {n_sta} 条)")
        for m in ("control.abs_rel", "pose.ate_m", "pose.rpe_r_deg"):
            line = f"  {m:34s}"
            for t in bres.TIERS:
                vals_st = bres.metric_values(results[t], common, "raw", m, "static")
                x = bres.median_or_none(vals_st)
                line += f" n{t}={'—' if x is None else f'{x:.5g}'}({len(vals_st)})"
            print(line)
    print("\n== 帧数效果 (共同有效样本, Δ = 大档 − n10; 负值更好)")
    for m in fixed_metrics:
        if m.endswith(".n_px"):
            continue
        for t in (16, 24):
            ka, kb = set(vals[(10, m)]), set(vals[(t, m)])
            ks = sorted(ka & kb)
            if not ks:
                continue
            d = np.array([vals[(t, m)][k] - vals[(10, m)][k] for k in ks])
            print(f"  n{t}−n10 {m:34s} medianΔ={np.median(d):+.5f} better={int((d < 0).sum())}/{len(d)}")


def cmd_compare_tiers(args):
    results = {n: json.load(open(getattr(args, f"n{n}"))) for n in bres.TIERS}
    compare_v2_tiers(results, mode=args.mode)


def cmd_compare(args):
    a, b = (json.load(open(p)) for p in (args.a, args.b))
    if a["meta"].get("benchmark") == "bonn_dynamic_v2" or b["meta"].get("benchmark") == "bonn_dynamic_v2":
        return compare_v2(a, b)
    keys = sorted(set(a["per_window"]) & set(b["per_window"]))
    print(f"A = {a['meta']['ckpt']} ({a['meta']['ablation']})\nB = {b['meta']['ckpt']} ({b['meta']['ablation']})")
    print(f"paired windows: {len(keys)}  (Δ = B − A; better = B 更优的窗口数)")
    show = ["pose.ate_m", "pose.rpe_r_deg", "control.abs_rel", "R.abs_rel", "R.abs_m", "R_box.abs_rel",
            "R_box_vis.abs_rel", "R_box_hidden.abs_rel", "leakage.fg_residual_rate"]
    for mode in sorted({m for k in keys for m in a["per_window"][k]} & {m for k in keys for m in b["per_window"][k]}):
        print(f"\n== {mode}")
        for m in show:
            pairs = []
            for k in keys:
                if mode not in a["per_window"][k] or mode not in b["per_window"][k]:
                    continue  # static reference windows only run raw
                fa, fb = _flatten(a["per_window"][k][mode]), _flatten(b["per_window"][k][mode])
                if m in fa and m in fb:
                    pairs.append((fa[m], fb[m]))
            if not pairs:
                continue
            va, vb = np.array(pairs).T
            d = vb - va
            sign = -1 if m.split(".")[-1] in LOWER_BETTER else 1
            print(f"  {m:28s} A={np.median(va):.4f} B={np.median(vb):.4f} medianΔ={np.median(d):+.4f} "
                  f"better={int((sign * d > 0).sum())}/{len(d)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "freeze", "eval"):
        sp = sub.add_parser(name)
        sp.add_argument("--root", default=bonn_io.DEFAULT_ROOT)
        sp.add_argument("--device", default="cuda")
        sp.add_argument("--sequences", nargs="*", default=None)
    pr = sub.choices["prepare"]
    pr.add_argument("--protocol", choices=("v1", "v2"), default="v2")
    pr.add_argument("--cloud", default=DEFAULT_CLOUD)
    pr.add_argument("--out", default=None)
    pr.add_argument("--workers", type=int, default=16, help="v2 清晰度并行进程数")
    pr.add_argument("--S", type=int, default=bw.S_DEFAULT)
    pr.add_argument("--k", type=int, default=bw.K_DEFAULT)
    pr.add_argument("--max-windows-per-seq", type=int, default=None)
    pr.add_argument("--mask-version", default=None, help="v1 发布 mask 版本; v2 prepare 不需要 mask")
    se = sub.add_parser("select")
    se.add_argument("--protocol", choices=("v1", "v2"), default="v2")
    se.add_argument("--candidates", default=None)
    se.add_argument("--version", default="windows_v1")
    se.add_argument("--mask-version", default="v2", help="v2 清单引用的 mask 版本")
    se.add_argument("--viz-dir", default=None, help="v2 最终选中帧诊断图目录")
    se.add_argument("--out", default=None)
    fr = sub.choices["freeze"]
    fr.add_argument("--manifest", required=True)
    fr.add_argument("--cloud", default=DEFAULT_CLOUD)
    fr.add_argument("--cache-dir", default=None)
    ev = sub.choices["eval"]
    ev.add_argument("--ckpt", required=True)
    ev.add_argument("--ablation", required=True)
    ev.add_argument("--config", default="default")
    ev.add_argument("--overrides", nargs="*", default=[])
    ev.add_argument("--manifest", required=True)
    ev.add_argument("--cache-dir", default=None)
    ev.add_argument("--modes", nargs="*", default=list(MODES), choices=ALL_MODES)
    ev.add_argument("--skip-static", action="store_true",
                    help="只跑动态视频; 用于补 fill 条件, 静态 raw 复用已有结果")
    ev.add_argument("--resume", action="store_true",
                    help="按完整 meta 与逐视频输入身份合并已有输出, 只补缺失 mode/视频")
    ev.add_argument("--max-windows", type=int, default=None)
    ev.add_argument("--max-videos", type=int, default=None)
    ev.add_argument("--tier", type=int, choices=bsel.TIERS, default=None,
                    help="windows_v2 必填: 只评该冻结帧档")
    ev.add_argument("--num-views", type=int, default=None,
                    help="v1 帧数分档 (4 / 10 / 16): 窗口内嵌套取帧并重算 R; 另报 4 帧档固定像素集主指标 fixed4.*; 不给时为全部 16 帧旧协议")
    ev.add_argument("--view-seed", type=int, default=0)
    ev.add_argument("--out", required=True)
    dg = sub.add_parser("designate")
    dg.add_argument("--root", default=bonn_io.DEFAULT_ROOT)
    dg.add_argument("--device", default="cuda")
    dg.add_argument("--sequences", nargs="*", default=None)
    dg.add_argument("--cloud", default=DEFAULT_CLOUD)
    dg.add_argument("--sam3-video", required=True)
    dg.add_argument("--out", default=os.path.join(REPO_ROOT, "output", "bonn", "sam3_video", "designations.json"))
    em = sub.add_parser("export-masks")
    em.add_argument("--root", default=bonn_io.DEFAULT_ROOT)
    em.add_argument("--device", default="cuda")
    em.add_argument("--sequences", nargs="*", default=None)
    em.add_argument("--cloud", default=DEFAULT_CLOUD)
    em.add_argument("--version", required=True, help="写到 <序列>/mask_<版本>/ 与 overlay_<版本>/")
    em.add_argument("--sam3-video", help="SAM3 视频轨迹目录 (derived/sam3_video/<版本>)")
    em.add_argument("--designations", help="designate 输出")
    em.add_argument("--frames", help="v2 发布帧清单 (export-frames --manifest 写出的 publish.txt)")
    em.add_argument("--reference-version", default=None,
                    help="v2: 已有确认 mask 的版本 (如 v1), 这些帧直接继承, 只为缺失帧生成 mask")
    em.add_argument("--lattice", type=int, default=bw.K_DEFAULT, help="v1 网格步长 k (须与 export-frames 一致)")
    em.add_argument("--overlay-only", action="store_true", help="读取已有 mask 只重画 overlay")
    xf = sub.add_parser("export-frames")
    xf.add_argument("--root", default=bonn_io.DEFAULT_ROOT)
    xf.add_argument("--out", default=os.path.join(REPO_ROOT, "output", "bonn", "sam3_video", "lattice_k6.txt"))
    xf.add_argument("--manifest", default=None, help="windows_v2: 写 v2 跟踪/发布清单")
    xf.add_argument("--out-dir", default=V2_SAM3)
    xf.add_argument("--context", type=int, default=2, help="v2 选中帧前后各取多少关联帧作跟踪上下文")
    xf.add_argument("--targets", default=os.path.join(BONN_DIR, "targets_v1.json"))
    xf.add_argument("--lattice", type=int, default=bw.K_DEFAULT, help="网格步长 k (v2 用作跟踪回映射帧)")
    cp = sub.add_parser("compare")
    cp.add_argument("a")
    cp.add_argument("b")
    ctp = sub.add_parser("compare-tiers")
    ctp.add_argument("--n10", required=True)
    ctp.add_argument("--n16", required=True)
    ctp.add_argument("--n24", required=True)
    ctp.add_argument("--mode", default="masked", choices=ALL_MODES)
    args = p.parse_args()
    if args.cmd == "prepare":
        if args.protocol == "v1":
            if not args.mask_version:
                p.error("prepare --protocol v1 需要 --mask-version")
            args.out = args.out or os.path.join(REPO_ROOT, "output", "bonn", "prepare")
        else:
            args.out = args.out or V2_PREPARE
    elif args.cmd == "select":
        if args.protocol == "v1":
            args.candidates = args.candidates or os.path.join(REPO_ROOT, "output", "bonn", "prepare",
                                                             "candidates.json")
            args.out = args.out or os.path.join(BONN_DIR, "windows_v1.json")
            args.viz_dir = args.viz_dir or os.path.join(REPO_ROOT, "output", "bonn", "prepare")
        else:
            args.candidates = args.candidates or os.path.join(V2_PREPARE, "candidates.json")
            args.out = args.out or os.path.join(BONN_DIR, "windows_v2.json")
            args.viz_dir = args.viz_dir or os.path.join(V2_PREPARE, "selected")
    dict(prepare=cmd_prepare, select=cmd_select, freeze=cmd_freeze, eval=cmd_eval, compare=cmd_compare,
         **{"compare-tiers": cmd_compare_tiers}, designate=cmd_designate,
         **{"export-frames": cmd_export_frames, "export-masks": cmd_export_masks})[args.cmd](args)


if __name__ == "__main__":
    main()
