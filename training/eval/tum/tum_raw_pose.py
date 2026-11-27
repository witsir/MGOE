"""OCCAM TUM RGB-D Dynamic Objects: raw pose 评估 (协议 tum_raw_pose_v1_n24, 2026-11-04)。

评估 stock VGGT 与 OCCAM 各训练臂在真实动态场景中的 raw RGB 相机位姿估计。每个样本固定 24 帧
(约 0.5 s 间隔、去抖动选帧、互不重叠、不跨断档); 本轮只跑 raw: RGB 不做遮挡填充, 消费 mask 的
臂传全零 pixel_mask, 其余传 None。不生成 SAM mask, 不评估深度/背景恢复/外观补全。
GT 为 TUM groundtruth.txt (camera-to-world); 模型输出 extri (camera-from-world) 在 metrics.py 转换。

子命令 (选帧/审计可在 CPU 上运行; eval 在 GPU 节点运行, OCCAM_TUM_ROOT 指向帧库):
  audit    数据核查: 帧数、时间戳、去重、断档、GT 覆盖、内参、文件存在性
  select   分段 + 去抖动选帧 + 诊断接触表 → manifest + output/tum/raw_pose/v1/selection/
  check    清单校验: 24 帧唯一/严格递增/同段不跨断档/样本不重叠/文件存在/digest 一致
  eval     对一个 checkpoint 跑全部冻结样本 (raw), 落盘 prediction.npz / metrics.json / run.json
  summarize 从 samples/ 重新生成 results.json (汇总可再生)
  compare  两份结果配对 (要求同 digest 与样本集): 中位数 Δ + bootstrap 95% CI

示例:
  # CPU 侧数据核查与选帧:
  python training/eval/tum/tum_raw_pose.py audit --root /path/to/OCCAM/tum_rgbd/derived/frames_v1
  python training/eval/tum/tum_raw_pose.py select --root /path/to/OCCAM/tum_rgbd/derived/frames_v1 \
      --out-manifest training/eval/tum/manifest_v1.json --diag-dir output/tum/raw_pose/v1/selection
  # GPU 节点评估 (OCCAM_TUM_ROOT=/path/to/OCCAM/tum_rgbd/derived/frames_v1):
  python training/eval/tum/tum_raw_pose.py eval --ckpt training/vggt_ckpt/vggt_1b.pt --ablation A0_ft \
      --manifest training/eval/tum/manifest_v1.json \
      --out output/tum/raw_pose/v1/<digest>/stock
  python training/eval/tum/tum_raw_pose.py compare output/tum/raw_pose/v1/<digest>/stock/results.json \
      output/tum/raw_pose/v1/<digest>/A2/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np

TUM_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.dirname(TUM_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EVAL_DIR))
for p in (TUM_DIR, EVAL_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import metrics as tm  # noqa: E402
import selection as tsel  # noqa: E402
import tum_io  # noqa: E402
from cluster_stats import paired_stats  # noqa: E402  与台账共用的唯一配对统计实现

OUT_BASE = os.path.join(REPO_ROOT, "output", "tum", "raw_pose", "v1")
SELECTION_DIR = os.path.join(OUT_BASE, "selection")
DEFAULT_MANIFEST = os.path.join(TUM_DIR, "manifest_v1.json")


def git_rev():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, cwd=REPO_ROOT).stdout.strip()
    except Exception:
        return None


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: str) -> str:
    try:
        return os.path.relpath(path, REPO_ROOT)
    except ValueError:
        return path


def _write_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


# ----------------------------------------------------------------- audit

def cmd_audit(args):
    out = dict(root=args.root, sequences=[])
    for name in tum_io.list_sequences(args.root):
        seq = tum_io.load_sequence(name, args.root)
        ts = seq["ts"]
        idx = seq["idx"]
        rec = dict(seq=name, category=tum_io.CATEGORY.get(name),
                   is_static_ref=name in tum_io.STATIC_REF,
                   n=seq["n"],
                   ts_monotonic=bool(np.all(np.diff(ts) > 0)),
                   idx_is_position=bool(np.array_equal(idx, np.arange(seq["n"]))),
                   n_duplicate_ts=int(seq["n"] - len(np.unique(ts))),
                   n_gaps_gt_01s=int(np.sum(np.diff(ts) > tsel.SELECTION_V1["gap_s"])),
                   max_gap_s=float(np.max(np.diff(ts))) if seq["n"] > 1 else 0.0,
                   span_s=float(ts[-1] - ts[0]),
                   K=seq["meta"]["K"], dist=seq["meta"]["dist"],
                   n_missing_rgb=int(sum(not os.path.exists(os.path.join(seq["dir"], "rgb", f"{int(i):06d}.png"))
                                         for i in idx)))
        out["sequences"].append(rec)
        print(f"[{name}] {rec['n']} 帧, span {rec['span_s']:.1f}s, 断档(>0.1s) {rec['n_gaps_gt_01s']}, "
              f"max_gap {rec['max_gap_s']:.2f}s, dup_ts {rec['n_duplicate_ts']}, 缺rgb {rec['n_missing_rgb']}")
    if args.out:
        _write_json_atomic(args.out, out)
        print(f"[done] -> {args.out}")


# ----------------------------------------------------------------- select

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _plot_quality(path, seq, quality, jit, chosen_ts):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(11, 3.6))
    t = seq["ts"]
    s = np.array([q["sharpness"] if q["sharpness"] is not None else np.nan for q in quality])
    ok = np.array([q["exposure_ok"] for q in quality])
    j = np.array(jit)
    ax.scatter(t[ok & ~j], s[ok & ~j], s=5, color="#4C72B0", label="exposure ok")
    ax.scatter(t[~ok], s[~ok], s=7, color="#d62728", label="exposure anomaly")
    ax.scatter(t[j], s[j], s=14, marker="x", color="#2ca02c", label="jitter-flagged")
    ax.scatter(chosen_ts, np.full(len(chosen_ts), np.nanmax(s)), marker="|", s=60, color="black", label="selected")
    ax.set_xlabel("timestamp (s)"); ax.set_ylabel("Laplacian variance")
    ax.set_title(seq["name"], fontsize=9)
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_traj(path, seq, samples, dropped):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(10, 6))
    c = seq["T"][:, :3, 3]
    ax.plot(c[:, 0], c[:, 2], color="#999999", lw=0.7, alpha=0.7)
    cmap = plt.get_cmap("tab10")
    for k, s in enumerate(samples):
        ci = [np.where(seq["idx"] == f)[0][0] for f in s["frames"]]
        ax.scatter(c[ci, 0], c[ci, 2], s=18, color=cmap(k % 10), label=s["sample_id"], zorder=3)
    ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
    ax.set_title(seq["name"], fontsize=9)
    if len(samples) <= 12:
        ax.legend(fontsize=6, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _contact_sheet(path, seq, sample, quality_by_pos, jit, root):
    """一个样本的 24 帧缩略图接触表 (8 列 × 3 行), 标注清晰度/曝光/抖动。"""
    import cv2
    cols, tw, th, bar = 8, 160, 120, 24
    rows = max(1, (len(sample["frames"]) + cols - 1) // cols)
    img = np.full((rows * (th + bar), cols * tw, 3), 255, np.uint8)
    for k, f in enumerate(sample["frames"]):
        pos = int(f)  # idx == position (audit 已核)
        r, col = divmod(k, cols)
        im = cv2.imread(os.path.join(seq["dir"], "rgb", f"{f:06d}.png"), cv2.IMREAD_COLOR)
        if im is None:
            im = np.zeros((th, tw, 3), np.uint8)
        else:
            im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        y0 = r * (th + bar)
        img[y0:y0 + th, col * tw:(col + 1) * tw] = im
        q = quality_by_pos[pos]
        txt = f"{f}: s={q['sharpness']:.3g}" if q["sharpness"] is not None else f"{f}: noq"
        if not q["exposure_ok"]:
            txt += " EXP"
        if jit[pos]:
            txt += " JIT"
        cv2.putText(img, txt[:26], (col * tw + 3, y0 + th + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def cmd_select(args):
    params = tsel.SELECTION_V1
    diag = args.diag_dir or SELECTION_DIR
    os.makedirs(diag, exist_ok=True)
    seq_docs = []
    for name in tum_io.list_sequences(args.root):
        seq = tum_io.load_sequence(name, args.root)
        quality = tsel.score_quality(seq, params, args.workers)
        jit = tsel.jitter_flags(seq, params)
        res = tsel.build_samples(seq, params, quality, jit)
        n_segs = len(tsel.contiguous_segments(seq["ts"], params["gap_s"]))
        doc = dict(seq=name, category=tum_io.CATEGORY.get(name), is_static_ref=name in tum_io.STATIC_REF,
                   lib_sha256=tsel.lib_sha256(seq),
                   n_frames=seq["n"], n_segments=n_segs, n_pieces=len(res["samples"]) + len(res["dropped"]),
                   n_samples=len(res["samples"]),
                   n_samples_clean=sum(1 for s in res["samples"] if not s["notes"]),
                   n_dropped=len(res["dropped"]),
                   dropped=[d for d in res["dropped"]],
                   samples=res["samples"],
                   quality_summary=dict(
                       n_exposure_anomaly=int(sum(not q["exposure_ok"] for q in quality)),
                       n_quality_missing=int(sum(not q["quality_ok"] for q in quality)),
                       n_jitter=int(jit.sum()),
                       sharpness_p50=float(np.median([q["sharpness"] for q in quality
                                                      if q["sharpness"] is not None]))),
                   )
        seq_docs.append(doc)
        chosen_ts = [s["ts"][i] for s in res["samples"] for i in range(len(s["ts"]))]
        _plot_quality(os.path.join(diag, f"{name}_quality.png"), seq, quality, jit, chosen_ts)
        _plot_traj(os.path.join(diag, f"{name}_traj.png"), seq, res["samples"], res["dropped"])
        for s in res["samples"]:
            _contact_sheet(os.path.join(diag, f"contact_{s['sample_id']}.png"), seq, s, quality, jit, args.root)
        n_s = len(res["samples"])
        n_c = doc["n_samples_clean"]
        print(f"[{name}] 帧{seq['n']} 段{n_segs} 片段{doc['n_pieces']} → 样本 {n_s} (全净 {n_c}), "
              f"丢 {len(res['dropped'])}; exposure异常 {doc['quality_summary']['n_exposure_anomaly']}, "
              f"抖动帧 {doc['quality_summary']['n_jitter']}", flush=True)
    man = tsel.build_manifest(seq_docs, params, git_rev(), os.path.relpath(diag, REPO_ROOT))
    if args.out_manifest:
        _write_json_atomic(args.out_manifest, man)
    report = os.path.join(diag, "selection_report.json")
    _write_json_atomic(report, dict(manifest_digest=man["selection_digest"], params=params, sequences=seq_docs))
    md = os.path.join(diag, "report.md")
    with open(md, "w") as f:
        f.write("# TUM raw pose v1 选帧报告 (2026-11-04)\n\n")
        f.write(f"参数: `{json.dumps(params)}`\n\n")
        f.write("| 序列 | 类别 | 帧数 | 连续段 | 片段 | 冻结样本 | 全净样本 | 丢弃片段 | 抖动帧 |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for d in seq_docs:
            f.write(f"| {d['seq']} | {d['category']}{' (静态参照)' if d['is_static_ref'] else ''} "
                    f"| {d['n_frames']} | {d['n_segments']} | {d['n_pieces']} | {d['n_samples']} "
                    f"| {d['n_samples_clean']} | {d['n_dropped']} | {d['quality_summary']['n_jitter']} |\n")
        f.write("\n丢弃原因:\n\n")
        for d in seq_docs:
            for dr in d["dropped"]:
                f.write(f"- {d['seq']} seg{dr['segment']} p{dr['piece']} ({dr['span_s']:.1f}s): {dr['reason']}\n")
    print(f"[done] manifest={args.out_manifest} diag={diag} digest={man['selection_digest']}")


# ----------------------------------------------------------------- check

def _recompute_digest(man):
    return tsel.selection_digest(man["samples"], man["selection"])


def cmd_check(args):
    man = json.load(open(args.manifest))
    errs = []
    ids = [s["sample_id"] for s in man["samples"]]
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        errs.append(f"sample_id 不唯一: {dup}")
    digest = _recompute_digest(man)
    if digest != man.get("selection_digest"):
        errs.append(f"digest 不一致: recomputed {digest[:12]} != manifest {man.get('selection_digest')}")
    seqs = {}
    for name in tum_io.list_sequences(args.root):
        seqs[name] = tum_io.load_sequence(name, args.root)
    lib_want = {d["seq"]: d.get("lib_sha256") for d in man.get("sequences", [])}
    for name, seq in seqs.items():
        want = lib_want.get(name)
        if want and tsel.lib_sha256(seq) != want:
            errs.append(f"{name}: 帧库内容哈希与 manifest 不符 (frames.tsv/meta.json 已改变)")
    segments = {name: tsel.contiguous_segments(seqs[name]["ts"], man["selection"]["gap_s"]) for name in seqs}
    by_seq = {}
    for s in man["samples"]:
        by_seq.setdefault(s["seq"], []).append(s)
        if len(s["frames"]) != man["selection"]["n_frames"]:
            errs.append(f"{s['sample_id']}: {len(s['frames'])} 帧 != 24")
        if len(set(s["frames"])) != len(s["frames"]):
            errs.append(f"{s['sample_id']}: 帧不唯一")
        if not all(a < b for a, b in zip(s["ts"][:-1], s["ts"][1:])):
            errs.append(f"{s['sample_id']}: 时间不严格递增")
        seq = seqs[s["seq"]]
        # 样本全部帧必须落在同一连续段 (不跨 >gap_s 断档)
        pos = [int(f) for f in s["frames"]]
        segs_of = [si for si, (i0, i1) in enumerate(segments[s["seq"]]) if i0 <= pos[0] < i1]
        if len(segs_of) != 1 or not all(i0 <= p < i1 for p in pos for (i0, i1) in [segments[s["seq"]][segs_of[0]]]):
            errs.append(f"{s['sample_id']}: 跨断档")
        for p, f in zip(pos, s["frames"]):
            if not os.path.exists(os.path.join(seq["dir"], "rgb", f"{f:06d}.png")):
                errs.append(f"{s['sample_id']}: 缺文件 rgb/{f:06d}.png")
            if seq["ts"][p] != s["ts"][pos.index(p)]:
                errs.append(f"{s['sample_id']}: ts 与帧库不符")
    for name, ss in by_seq.items():
        allf = [f for s in ss for f in s["frames"]]
        if len(allf) != len(set(allf)):
            errs.append(f"{name}: 样本之间共享帧")
        t0s = sorted(s["t0"] for s in ss)
        for a, b in zip(t0s[:-1], t0s[1:]):
            if b < a:
                errs.append(f"{name}: 样本顺序/边界异常")
    n_ok = len(man["samples"])
    print(f"check: {n_ok} 样本, {len(errs)} 个问题, digest {man.get('selection_digest', '')[:12]}")
    for e in errs[:20]:
        print("  !", e)
    if errs:
        raise SystemExit(1)
    print("[ok]")


# ----------------------------------------------------------------- eval

def preprocess(rgbs, masks=None):
    """518 宽 crop (同 Bonn preprocess): BICUBIC, /255, [S,392,518,3] float32。
    masks (原始 640x480 二值) 用 nearest 缩放到同一网格 (用户 2026-11-05 的 mask 口径)。"""
    from PIL import Image
    h0, w0 = rgbs[0].shape[:2]
    new_w = 518
    new_h = round(h0 * (new_w / w0) / 14) * 14
    assert new_h <= 518
    ims = np.stack([np.asarray(Image.fromarray(r).resize((new_w, new_h), Image.Resampling.BICUBIC),
                               np.float32) / 255 for r in rgbs])
    if masks is None:
        return ims, None
    import cv2
    ms = np.stack([cv2.resize(m.astype(np.uint8), (new_w, new_h),
                              interpolation=cv2.INTER_NEAREST) > 0 for m in masks])
    return ims, ms


def apply_fill(ims, ms, fill_rgb):
    """masked 条件: 只改 mask 内的 RGB，mask 外像素逐位不变；raw/零 mask 时返回原数组。"""
    if fill_rgb is None or ms is None or not ms.any():
        return ims
    x = np.array(ims, copy=True)
    x[ms] = np.asarray(fill_rgb, dtype=x.dtype)
    return x


def run_model(model, passes_mask, ims, ms, fill_rgb, device, dtype):
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    x = apply_fill(ims, ms, fill_rgb)
    images = torch.from_numpy(x).permute(0, 3, 1, 2)[None].to(device)
    pm = None
    if passes_mask:
        if ms is not None and fill_rgb is not None:
            pm = torch.from_numpy(ms).float()[None, :, None].to(device)
        else:
            pm = torch.zeros(1, images.shape[1], 1, images.shape[3], images.shape[4],
                             device=images.device, dtype=torch.float32)
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
        pred = model(images=images, pixel_mask=pm, query_points=None)
    with torch.cuda.amp.autocast(dtype=torch.float64):
        extri, _ = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    return extri[0].double().cpu().numpy()


def _sample_identity(meta: dict, s: dict, digest: str) -> dict:
    return dict(benchmark="tum_pose_v1", protocol=tsel.PROTOCOL,
                ckpt=meta["ckpt"], ckpt_sha256=meta["ckpt_sha256"], ablation=meta["ablation"],
                config=meta["config"], overrides=list(meta["overrides"]),
                mode=meta["mode"], mask_digest=meta["mask_digest"], fill_rgb=meta["fill_rgb"],
                selection_digest=digest, manifest_sha256=meta["manifest_sha256"],
                code_sha256=meta["code_sha256"], dtype=meta["dtype"], git_rev=meta["git_rev"],
                n_frames=len(s["frames"]), frames=s["frames"], ts=s["ts"])


def _identity_match(rec_meta: dict, want: dict) -> bool:
    return all(rec_meta.get(k) == v for k, v in want.items())


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def aggregate_summary(per: dict) -> dict:
    """per = {sample_id: pose_metrics dict} → 汇总。

    两层口径并存, 不混用:
    - 片段池化 (各组直接对样本聚合): 保留作补充, fr2 片段数多会占更大权重。
    - 源序列等权 (`seq_equal`): 每源序列内先取中位, 再对序列取中位/均值 —— **主表口径**
      (用户计划: 源序列等权的总汇总; 片段数不等于独立采集序列数)。
    """
    def agg(keys):
        out = {}
        for m in ("ate_m", "rpe_t_m", "rpe_r_deg", "sim3_scale"):
            vals = [per[k][m] for k in keys if m in per[k] and np.isfinite(per[k][m])]
            if vals:
                out[m] = dict(mean=float(np.mean(vals)), median=float(_median(vals)), n=len(vals))
        mask_vals = [per[k]["mask"]["area_frac_mean"] for k in keys
                     if (per[k].get("mask") or {}).get("area_frac_mean") is not None]
        if mask_vals:
            out["mask_area_frac"] = dict(mean=float(np.mean(mask_vals)),
                                         median=float(_median(mask_vals)), n=len(mask_vals))
        out["n_degenerate"] = sum(bool(per[k].get("degenerate_flags")) for k in keys)
        return out
    groups = dict(all=list(per.keys()),
                  motion_main=[k for k in per if k.split("#")[0] not in tum_io.STATIC_REF],
                  static_ref=[k for k in per if k.split("#")[0] in tum_io.STATIC_REF])
    for cat in ("desk", "sitting", "walking"):
        groups[f"cat_{cat}"] = [k for k in per if tum_io.CATEGORY.get(k.split("#")[0]) == cat]
    summary = {g: agg(keys) for g, keys in groups.items()}
    for name in sorted({k.split("#")[0] for k in per}):
        summary[f"seq_{name}"] = agg([k for k in per if k.split("#")[0] == name])
    seq_equal = {}
    for g, keys in groups.items():
        by_seq = {}
        for k in keys:
            by_seq.setdefault(k.split("#")[0], []).append(k)
        rec = dict(n_seqs=len(by_seq))
        for m in ("ate_m", "rpe_t_m", "rpe_r_deg", "sim3_scale"):
            meds = []
            for ks in by_seq.values():
                vals = [per[k][m] for k in ks if m in per[k] and np.isfinite(per[k][m])]
                if vals:
                    meds.append(_median(vals))
            if meds:
                rec[m] = dict(median=float(_median(meds)), mean=float(np.mean(meds)), n_seqs=len(meds))
        mask_meds = []
        for ks in by_seq.values():
            vals = [per[k]["mask"]["area_frac_mean"] for k in ks
                    if (per[k].get("mask") or {}).get("area_frac_mean") is not None]
            if vals:
                mask_meds.append(_median(vals))
        if mask_meds:
            rec["mask_area_frac"] = dict(median=float(_median(mask_meds)),
                                         mean=float(np.mean(mask_meds)), n_seqs=len(mask_meds))
        seq_equal[g] = rec
    summary["seq_equal"] = seq_equal
    return summary


def summarize(results_dir: str) -> dict:
    """从 samples/*/metrics.json 重新生成汇总 (每样本 → 每序列 → 组 → 源序列等权)。"""
    per = {}
    for sid in sorted(os.listdir(os.path.join(results_dir, "samples"))):
        p = os.path.join(results_dir, "samples", sid, "metrics.json")
        if not os.path.exists(p):
            continue
        rec = json.load(open(p))
        per[sid] = dict(rec["pose"], mask=rec.get("mask"))
    return dict(per_sample=per, summary=aggregate_summary(per))


def cmd_eval(args):
    import torch
    from runner import load_for_eval
    man = json.load(open(args.manifest))
    digest = man["selection_digest"]
    if _recompute_digest(man) != digest:
        raise SystemExit("manifest digest 不一致, 拒绝评估")
    ids = [s["sample_id"] for s in man["samples"]]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"manifest sample_id 不唯一: {sorted({i for i in ids if ids.count(i) > 1})}")
    samples = man["samples"]
    if args.sample_ids:
        want = set(args.sample_ids)
        samples = [s for s in samples if s["sample_id"] in want]
    if args.max_samples:
        samples = samples[: args.max_samples]
    if not samples:
        raise SystemExit("没有要评估的样本")
    mode = args.mode
    if mode == "masked":
        if not args.mask_root or not args.mask_digest:
            raise SystemExit("masked 需要 --mask-root 与 --mask-digest")
        fill_rgb = [float(x) for x in args.fill_rgb]
    else:
        if args.mask_root or args.mask_digest:
            raise SystemExit("raw 模式不接受 --mask-root / --mask-digest")
        fill_rgb = None
    out_dir = args.out
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)
    device = args.device
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    dtype_name = "bf16" if dtype == torch.bfloat16 else "fp16"
    code_sha = file_sha256(os.path.abspath(__file__))
    manifest_sha = file_sha256(args.manifest)
    ckpt_sha = file_sha256(args.ckpt)
    meta = dict(benchmark="tum_pose_v1", protocol=tsel.PROTOCOL, ckpt=args.ckpt,
                ckpt_sha256=ckpt_sha, ablation=args.ablation, config=args.config,
                overrides=args.overrides, selection_digest=digest, manifest=args.manifest,
                manifest_sha256=manifest_sha, code_sha256=code_sha, dtype=dtype_name,
                git_rev=git_rev(), device=device,
                gpu=torch.cuda.get_device_name() if device.startswith("cuda") else "cpu",
                mode=mode, mask_root=(os.path.abspath(args.mask_root) if args.mask_root else None),
                mask_digest=args.mask_digest, fill_rgb=fill_rgb,
                n_samples_manifest=len(man["samples"]), n_samples_run=len(samples))
    if os.path.exists(os.path.join(out_dir, "run.json")):
        if not args.resume:
            raise SystemExit(f"{out_dir} 已存在; 使用 --resume 续跑或换输出路径")
        old_meta = json.load(open(os.path.join(out_dir, "run.json")))["meta"]
        for k in ("ckpt", "ckpt_sha256", "ablation", "config", "overrides", "selection_digest",
                  "manifest_sha256", "code_sha256", "dtype", "git_rev", "mode", "mask_digest",
                  "fill_rgb"):
            if old_meta.get(k) != meta[k]:
                raise SystemExit(f"拒绝续跑: meta.{k} 不一致 ({old_meta.get(k)!r} != {meta[k]!r})")
    seqs = {}
    seqs_verified = {}
    lib_want = {d["seq"]: d.get("lib_sha256") for d in man.get("sequences", [])}
    wrapped, _cfg, passes_mask = load_for_eval(args.ckpt, args.ablation, args.config, args.overrides, device)
    model = wrapped.model
    failures = []
    t0 = time.time()
    for n, s in enumerate(samples):
        sdir = os.path.join(out_dir, "samples", s["sample_id"])
        os.makedirs(sdir, exist_ok=True)
        mpath = os.path.join(sdir, "metrics.json")
        want = _sample_identity(meta, s, digest)
        if os.path.exists(mpath) and _identity_match(json.load(open(mpath)).get("meta", {}), want):
            continue
        try:
            if s["seq"] not in seqs:
                seqs[s["seq"]] = tum_io.load_sequence(s["seq"], args.root)
            seq = seqs[s["seq"]]
            if lib_want.get(s["seq"]) and not seqs_verified.get(s["seq"]):
                if tsel.lib_sha256(seq) != lib_want[s["seq"]]:
                    raise RuntimeError(f"{s['seq']}: 帧库内容哈希与 manifest 不符 (frames.tsv/meta.json 已改变)")
                seqs_verified[s["seq"]] = True
            assert np.array_equal(seq["idx"], np.arange(seq["n"])), f"{s['seq']}: idx != position"
            pos = [int(f) for f in s["frames"]]
            try:
                rgbs = [tum_io.read_rgb(seq, p) for p in pos]
            except OSError:
                time.sleep(3)  # sshfs 瞬时 I/O 错误: 重试一次再放弃
                rgbs = [tum_io.read_rgb(seq, p) for p in pos]
            masks = None
            if mode == "masked":
                import cv2
                masks = []
                for f in s["frames"]:
                    p = os.path.join(args.mask_root, s["seq"], f"{int(f):06d}.png")
                    if not os.path.exists(p):
                        raise FileNotFoundError(p)
                    m = cv2.imread(p, cv2.IMREAD_UNCHANGED)
                    if m is None or m.shape != (tum_io.H, tum_io.W):
                        raise ValueError(f"{p}: mask shape {None if m is None else m.shape} "
                                         f"!= {(tum_io.H, tum_io.W)}")
                    masks.append(m > 0)
            ims, ms = preprocess(rgbs, masks)
            t1 = time.time()
            extri = run_model(model, passes_mask, ims, ms, fill_rgb, device, dtype)
            dt = time.time() - t1
            T_gt = seq["T"][pos]
            pose = tm.pose_metrics(extri, T_gt)
            mask_info = dict(mode=mode,
                             area_frac_mean=float(np.mean([m.mean() for m in masks])) if masks else 0.0,
                             area_frac_max=float(np.max([m.mean() for m in masks])) if masks else 0.0,
                             n_frames_with_mask=int(sum(bool(m.any()) for m in masks)) if masks else 0)
            np.savez(os.path.join(sdir, "prediction.npz"), extri=extri,
                     frames=np.asarray(s["frames"]), ts=np.asarray(s["ts"]))
            _write_json_atomic(mpath, dict(meta=want, forward_s=round(dt, 2),
                                           sample=dict(seq=s["seq"], t0=s["t0"], t1=s["t1"],
                                                       category=tum_io.CATEGORY.get(s["seq"]),
                                                       is_static_ref=s["seq"] in tum_io.STATIC_REF),
                                           mask=mask_info, pose=pose))
            print(f"[{n + 1}/{len(samples)}] {s['sample_id']} ATE={pose['ate_m']:.4f} "
                  f"RPE_t={pose['rpe_t_m']:.4f} RPE_r={pose['rpe_r_deg']:.3f} "
                  f"scale={pose['sim3_scale']:.3f} mask={mask_info['area_frac_mean'] * 100:.1f}% "
                  f"{dt:.1f}s ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:
            failures.append(dict(sample_id=s["sample_id"], error=f"{type(e).__name__}: {e}",
                                 trace=traceback.format_exc()[-2000:]))
            print(f"[{n + 1}/{len(samples)}] {s['sample_id']} FAIL {e}", flush=True)
    run = dict(meta=meta, failures=failures, n_samples=len(samples),
               n_ok=sum(1 for s in samples
                        if os.path.exists(os.path.join(out_dir, "samples", s["sample_id"], "metrics.json"))))
    _write_json_atomic(os.path.join(out_dir, "run.json"), run)
    _write_json_atomic(os.path.join(out_dir, "failures.json"), failures)
    res = dict(meta=meta, summary=summarize(out_dir)["summary"],
               per_sample=summarize(out_dir)["per_sample"])
    _write_json_atomic(os.path.join(out_dir, "results.json"), res)
    print(f"[done] ok={run['n_ok']}/{len(samples)} fail={len(failures)} -> {out_dir}")


# ----------------------------------------------------------------- summarize / compare

def cmd_summarize(args):
    d = args.results_dir
    res = json.load(open(os.path.join(d, "results.json")))
    res["summary"] = summarize(d)["summary"]
    res["per_sample"] = summarize(d)["per_sample"]
    _write_json_atomic(os.path.join(d, "results.json"), res)
    for g, v in res["summary"].items():
        if "ate_m" in v:
            print(f"{g:32s} ate={v['ate_m']['median']:.4f} (n={v['ate_m']['n']}) "
                  f"rpe_t={v['rpe_t_m']['median']:.4f} rpe_r={v['rpe_r_deg']['median']:.3f}")
    print(f"[done] regenerated -> {d}/results.json")


TAGS = ["stock", "A0ft", "A1", "A2", "A5ab", "A3nb", "A3nbl05", "A2geo", "A5abgeo"]


def cmd_report_masked(args):
    """raw 与 masked 结果的唯一统计出口: 逐样本 Δ=masked−raw、源序列等权汇总、
    按源序列成组 bootstrap（与台账共用 paired_stats），并写每 arm 的 delta.json。"""
    tags = args.tags or TAGS
    report = dict(raw_dir=_rel(os.path.abspath(args.raw_dir)),
                  masked_dir=_rel(os.path.abspath(args.masked_dir)),
                  selection_digest=None, mask_digest=None,
                  deltas={}, masked_summary={}, cross_arm={}, coverage={}, pending=[])
    for tag in tags:
        rp = os.path.join(args.raw_dir, tag, "results.json")
        mp = os.path.join(args.masked_dir, tag, "results.json")
        if not (os.path.exists(rp) and os.path.exists(mp)):
            report["pending"].append(tag)
            continue
        raw, masked = json.load(open(rp)), json.load(open(mp))
        rmeta, mmeta = raw["meta"], masked["meta"]
        if rmeta["selection_digest"] != mmeta["selection_digest"]:
            raise SystemExit(f"{tag}: raw/masked selection_digest 不一致")
        if (rmeta["ckpt"], rmeta["ablation"]) != (mmeta["ckpt"], mmeta["ablation"]):
            raise SystemExit(f"{tag}: raw/masked checkpoint 不一致")
        if set(raw["per_sample"]) != set(masked["per_sample"]):
            raise SystemExit(f"{tag}: raw/masked 样本集合不一致")
        if mmeta.get("mode") != "masked" or not mmeta.get("mask_digest"):
            raise SystemExit(f"{tag}: masked 结果缺少 mode/mask_digest")
        report["selection_digest"] = rmeta["selection_digest"]
        report["mask_digest"] = mmeta["mask_digest"]
        keys = sorted(raw["per_sample"])
        seqs = sorted({k.split("#")[0] for k in keys})
        groups = {"overall": keys,
                  "motion_main": [k for k in keys if k.split("#")[0] not in tum_io.STATIC_REF],
                  "static_ref": [k for k in keys if k.split("#")[0] in tum_io.STATIC_REF]}
        for cat in ("desk", "sitting", "walking"):
            groups[f"cat_{cat}"] = [k for k in keys if tum_io.CATEGORY.get(k.split("#")[0]) == cat]
        metrics = ("ate_m", "rpe_t_m", "rpe_r_deg")
        per = {k: {m: masked["per_sample"][k][m] - raw["per_sample"][k][m] for m in metrics}
               for k in keys if all(m in raw["per_sample"][k] and m in masked["per_sample"][k] for m in metrics)}
        paired = {}
        for g, ks in groups.items():
            paired[g] = {}
            for m in metrics:
                ok = [k for k in ks if k in per and np.isfinite(per[k][m])]
                if not ok:
                    continue
                paired[g][m] = paired_stats({k: masked["per_sample"][k][m] for k in ok},
                                            {k: raw["per_sample"][k][m] for k in ok}, False,
                                            lambda k: k.split("#")[0])
        delta = dict(meta=dict(tag=tag, selection_digest=rmeta["selection_digest"],
                               mask_digest=mmeta["mask_digest"], ckpt=rmeta["ckpt"],
                               ablation=rmeta["ablation"], mode="masked_minus_raw",
                               fill_rgb=mmeta.get("fill_rgb")),
                     per_sample=per, summary=aggregate_summary(per), paired=paired,
                     n_samples=len(per), n_sequences=len(seqs))
        _write_json_atomic(os.path.join(args.masked_dir, tag, "delta.json"), delta)
        report["deltas"][tag] = dict(paired=paired, summary=delta["summary"],
                                     n_samples=delta["n_samples"], n_sequences=delta["n_sequences"])
        report["masked_summary"][tag] = aggregate_summary(masked["per_sample"])["seq_equal"]
    # masked 条件跨 arm（对 stock）
    stock = report["masked_summary"].get("stock")
    if stock:
        stock_res = json.load(open(os.path.join(args.masked_dir, "stock", "results.json")))
        for tag in tags:
            if tag == "stock" or tag not in report["masked_summary"]:
                continue
            res = json.load(open(os.path.join(args.masked_dir, tag, "results.json")))
            keys = sorted(set(stock_res["per_sample"]) & set(res["per_sample"]))
            rec = {}
            for m in ("ate_m", "rpe_t_m", "rpe_r_deg"):
                rec[m] = paired_stats({k: res["per_sample"][k][m] for k in keys},
                                      {k: stock_res["per_sample"][k][m] for k in keys}, False,
                                      lambda k: k.split("#")[0])
            report["cross_arm"][tag] = rec
    # mask 覆盖（与 arm 无关，同一份 mask）
    if args.mask_root:
        ms = json.load(open(os.path.join(args.mask_root, "mask_stats.json")))
        by_seq = {}
        for sid, rec in ms["samples"].items():
            by_seq.setdefault(rec["seq"], []).append(rec)
        cov = {}
        for seq, recs in by_seq.items():
            cov[seq] = dict(n_samples=len(recs),
                            mean_area_frac=float(np.mean([r["mean_area_frac"] for r in recs])),
                            mean_people_frac=float(np.mean([r["mean_people_frac"] for r in recs])),
                            mean_chair_frac=float(np.mean([r["mean_chair_frac"] for r in recs])),
                            n_frames_with_mask=int(sum(r["n_frames_with_mask"] for r in recs)))
        motion = [v["mean_area_frac"] for s, v in cov.items() if s not in tum_io.STATIC_REF]
        report["coverage"] = dict(sequences=cov, motion_main_mean=float(np.mean(motion)) if motion else None)
    _write_json_atomic(os.path.join(args.masked_dir, "report.json"), report)
    # 打印主表
    print("== masked 源序列等权 (motion_main)")
    for tag in tags:
        s = report["masked_summary"].get(tag)
        if not s:
            continue
        print(f"  {tag:8s} ate={s['motion_main']['ate_m']['median']:.4f} "
              f"rpe_t={s['motion_main']['rpe_t_m']['median']:.4f} "
              f"rpe_r={s['motion_main']['rpe_r_deg']['median']:.3f}")
    print("\n== Δ = masked − raw (motion_main, 按源序列成组 CI)")
    for tag, d in report["deltas"].items():
        p = d["paired"]["motion_main"]
        line = f"  {tag:8s}"
        for m in ("ate_m", "rpe_t_m", "rpe_r_deg"):
            if m in p:
                line += (f" {m}={p[m]['median_delta']:+.4f} "
                         f"[{p[m]['ci95'][0]:+.4f},{p[m]['ci95'][1]:+.4f}] better={p[m]['first_better']}/{p[m]['n']}")
        print(line)
    if report["coverage"].get("motion_main_mean") is not None:
        print(f"\n== mask 覆盖: motion_main 平均面积占比 {report['coverage']['motion_main_mean'] * 100:.1f}%")
    print(f"[done] -> {args.masked_dir}/report.json")


def cmd_compare(args):
    a, b = (json.load(open(p)) for p in (args.a, args.b))
    ma, mb = a["meta"], b["meta"]
    if ma["selection_digest"] != mb["selection_digest"]:
        raise SystemExit(f"拒绝配对: selection_digest 不一致 ({ma['selection_digest'][:12]} vs {mb['selection_digest'][:12]})")
    if set(a["per_sample"]) != set(b["per_sample"]):
        raise SystemExit(f"拒绝配对: 样本集合不一致 (缺 {sorted(set(a['per_sample']) ^ set(b['per_sample']))[:5]})")
    ca, cb = ma.get("mode", "raw"), mb.get("mode", "raw")
    if ca == cb:
        if ca == "masked" and ma.get("mask_digest") != mb.get("mask_digest"):
            raise SystemExit(f"拒绝配对: 同 mode 但 mask_digest 不一致 "
                             f"({str(ma.get('mask_digest'))[:12]} vs {str(mb.get('mask_digest'))[:12]})")
        relation = f"同 mode = {ca}"
    else:
        # raw↔masked 只允许同一 checkpoint/ablation（衡量完整排除处理的效果）
        if (ma["ckpt"], ma["ablation"]) != (mb["ckpt"], mb["ablation"]):
            raise SystemExit("拒绝配对: raw↔masked 必须是同一 checkpoint/ablation")
        if (ca == "masked" and not ma.get("mask_digest")) or (cb == "masked" and not mb.get("mask_digest")):
            raise SystemExit("拒绝配对: masked 结果缺少 mask_digest")
        relation = f"{ca} vs {cb}（同一 checkpoint/ablation）"
    print(f"A = {ma['ckpt']} ({ma['ablation']}) mode={ca} mask={str(ma.get('mask_digest'))[:12]}\n"
          f"B = {mb['ckpt']} ({mb['ablation']}) mode={cb} mask={str(mb.get('mask_digest'))[:12]}\n"
          f"relation: {relation}")
    print(f"paired samples: {len(a['per_sample'])}  (Δ = B − A; better = B 更优的样本数; "
          f"CI 按源序列成组重采样, 与台账同一实现)")
    keys = sorted(a["per_sample"])
    seqs = sorted({k.split("#")[0] for k in keys})
    groups = {"overall": keys}
    for g, seqset in (("motion_main", [s for s in seqs if s not in tum_io.STATIC_REF]),
                      ("static_ref", [s for s in seqs if s in tum_io.STATIC_REF])):
        groups[g] = [k for k in keys if k.split("#")[0] in seqset]
    for m in ("ate_m", "rpe_t_m", "rpe_r_deg"):
        print(f"\n== {m} (Δ = B − A, 负 = B 更好)")
        for g, ks in groups.items():
            ok = [k for k in ks if np.isfinite(a["per_sample"][k].get(m, np.nan))
                  and np.isfinite(b["per_sample"][k].get(m, np.nan))]
            if not ok:
                print(f"  {g:12s}: 无有效配对")
                continue
            va = np.array([a["per_sample"][k][m] for k in ok])
            vb = np.array([b["per_sample"][k][m] for k in ok])
            s = paired_stats({k: b["per_sample"][k][m] for k in ok},
                             {k: a["per_sample"][k][m] for k in ok}, False,
                             lambda k: k.split("#")[0])
            print(f"  {g:12s} n={s['n']:3d} A_med={np.median(va):.4f} B_med={np.median(vb):.4f} "
                  f"medianΔ={s['median_delta']:+.4f} [95%CI {s['ci95'][0]:+.4f},{s['ci95'][1]:+.4f}] "
                  f"better={s['first_better']}/{s['n']}")
        print("  per-seq medianΔ: " + " ".join(
            f"{s}={np.median([b['per_sample'][k][m]-a['per_sample'][k][m] for k in keys if k.startswith(s+'#')]):+.4f}"
            for s in seqs))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    au = sub.add_parser("audit")
    au.add_argument("--root", default=tum_io.DEFAULT_ROOT)
    au.add_argument("--out", default=None)
    se = sub.add_parser("select")
    se.add_argument("--root", default=tum_io.DEFAULT_ROOT)
    se.add_argument("--out-manifest", default=DEFAULT_MANIFEST)
    se.add_argument("--diag-dir", default=None)
    se.add_argument("--workers", type=int, default=16)
    ch = sub.add_parser("check")
    ch.add_argument("--root", default=tum_io.DEFAULT_ROOT)
    ch.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ev = sub.add_parser("eval")
    ev.add_argument("--root", default=tum_io.DEFAULT_ROOT)
    ev.add_argument("--ckpt", required=True)
    ev.add_argument("--ablation", required=True)
    ev.add_argument("--config", default="default")
    ev.add_argument("--overrides", nargs="*", default=[])
    ev.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ev.add_argument("--out", required=True)
    ev.add_argument("--device", default="cuda")
    ev.add_argument("--mode", choices=("raw", "masked"), default="raw")
    ev.add_argument("--mask-root", default=None, help="masked: <root>/<seq>/<idx>.png (0/1, 640x480)")
    ev.add_argument("--mask-digest", default=None, help="masked: mask_manifest.json 的 mask_digest")
    ev.add_argument("--fill-rgb", nargs=3, type=float, default=[0.485, 0.456, 0.406],
                    help="masked: mask 内填充色（ImageNet 均值，0-1 浮点）")
    ev.add_argument("--max-samples", type=int, default=None)
    ev.add_argument("--sample-ids", nargs="*", default=None)
    ev.add_argument("--resume", action="store_true")
    sm = sub.add_parser("summarize")
    sm.add_argument("results_dir")
    cm = sub.add_parser("compare")
    cm.add_argument("a")
    cm.add_argument("b")
    rm = sub.add_parser("report-masked")
    rm.add_argument("--raw-dir", required=True)
    rm.add_argument("--masked-dir", required=True)
    rm.add_argument("--mask-root", default=None)
    rm.add_argument("--tags", nargs="*", default=None)
    args = p.parse_args()
    if args.cmd == "audit":
        cmd_audit(args)
    elif args.cmd == "select":
        cmd_select(args)
    elif args.cmd == "check":
        cmd_check(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "summarize":
        cmd_summarize(args)
    elif args.cmd == "compare":
        cmd_compare(args)
    elif args.cmd == "report-masked":
        cmd_report_masked(args)


if __name__ == "__main__":
    main()
