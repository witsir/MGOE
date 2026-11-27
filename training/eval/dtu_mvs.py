"""DTU multi-view depth eval (评估方案 · 官方 STL + ObsMask, Acc/Comp/Overall mm)。

对齐 VGGT/DUSt3R/MASt3R 表的 DTU 点云口径("Ours Depth+Cam" 行, point head 已关见
ADR-0014):预测点云 vs STL 激光 GT, 按 DTUeval-python (jzhangbs) 的点集划分, 距离 cap 20mm,
报 Acc(ObsMask 内预测点→全部 STL) / Comp(Plane 上方 STL→bbox±patch 内预测点) / Overall(均值) mm。输入用 MVSNet 预处理 test set
(22 scan, 49 视图 1600×1200 + cams + pair.txt), GT 用官方 Points/stl + ObsMask/Plane。

与 ETH3D 的关键差异(ETH3D 因相机中心-only sim3 欠约束旋转搁置):
  1. DTU 相机是非共面弧形(cam-center span 三轴均 ~500-930mm)→ 相机中心 Umeyama sim3
     旋转有良好约束, 无 ETH3D 那种系统性偏转(harness 内打印 cam-align RMS 供核);
  2. 官方 ObsMask 限定 accuracy 的预测点、Plane 限定 completeness 的 GT, 无需 occlusion mesh。

流程: 49 视图(≤max_views)喂 VGGT → depth+pred cams → unproject 得 VGGT 系点云 →
预测相机中心 Umeyama sim3 对齐 GT 相机中心(cams `extrinsic` w2c, mm)→ 0.2mm 下采样 →
两个方向用不同点集(2026-10-27 修正, 此前把预测点按 ObsMask ∧ Plane 裁剪后与全部 STL 双向比较, 与参考实现不符):
  accuracy: bbox±60mm 内且 ObsMask 内(网格下标 round)的预测点 → 全部 STL;
  completeness: Plane 上方的 STL → bbox±60mm 内的全部预测点; 双向最近距 cap 20mm, workers=-1。

口径细节(our re-eval, 各臂同等): 距离 ≥20mm 视 outlier 剔除后求均值(de-facto python DTU
eval 惯例); pred 下采 0.2mm、STL 下采 0.2mm(官方 reducePts 同分辨率)。官方无同码数字时
以 stock Overall 落个位数 mm 为软锚; 臂间比较同 harness 同 seed。

用法 (从 training/, 单卡):
  python eval/dtu_mvs.py --ckpt vggt_ckpt/vggt_1b.pt --ablation A0_ft --seed 0 \
      --out logs/eval_core/dtu_A0stock.json          # 锚点 (22 scan)
  python eval/dtu_mvs.py --ckpt vggt_ckpt/vggt_1b.pt --ablation A0_ft --scenes 1 118  # 冒烟
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _EVAL_DIR)

from dtu_io import (  # noqa: E402
    EVAL_SCANS, above_plane, camera_center, in_bbox, in_obsmask, load_obsmask, load_stl,
    scan_images, voxel_downsample,
)
from runner import load_for_eval  # noqa: E402
import pred_cache  # noqa: E402
from view_tiers import nested_subset  # noqa: E402

from vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

_DATA_ROOT = os.environ.get("OCCAM_DATA_ROOT", os.path.expanduser("~/data/datasets/OCCAM"))
DEFAULT_TEST = f"{_DATA_ROOT}/dtu/test_scans"
DEFAULT_GT = f"{_DATA_ROOT}/dtu/SampleSet/MVS Data"


def umeyama(src, dst):
    """相似变换 sim3: dst ≈ s·R·src + t。"""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    cov = dc.T @ sc / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / ((sc**2).sum() / len(src))
    return s, R, mu_d - s * R @ mu_s


def truncated_chamfer(pred_acc, stl_all, stl_comp, pred_comp, max_dist):
    """DTUeval-python 口径, 两个方向的点集不同:
    accuracy     = ObsMask 观测区内的预测点 (pred_acc) → 全部 STL (stl_all);
    completeness = Plane 上方的 STL (stl_comp) → bbox 内的预测点 (pred_comp, 不按 ObsMask / Plane 裁剪)。
    两个方向都只平均 < max_dist 的最近距。distance_upper_bound 让远离的点提前剪枝 (不做 confidence 过滤时
    大量背景点使查询慢到每 scan 数十分钟), 超界返回 inf, 被同一过滤丢掉, 结果不变。"""
    d_ac, _ = cKDTree(stl_all).query(pred_acc, k=1, workers=-1, distance_upper_bound=max_dist)
    d_cp, _ = cKDTree(pred_comp).query(stl_comp, k=1, workers=-1, distance_upper_bound=max_dist)
    return float(d_ac[d_ac < max_dist].mean()), float(d_cp[d_cp < max_dist].mean())


def process_scan(model, scan, args, device, dtype):
    t = time.time()
    def _tick(msg):
        nonlocal t
        print(f"    [t+{time.time() - t:5.1f}s] {msg}", flush=True)
        t = time.time()

    imgs, cams = scan_images(args.test_dir, scan)
    if args.num_views:  # 帧数分档的嵌套抽样 (view_tiers, 4 ⊂ 10 ⊂ 24, 与臂无关)
        sel = nested_subset(len(imgs), args.num_views, args.view_seed, f"scan{scan}")
        imgs = [imgs[i] for i in sel]
        cams = [cams[i] for i in sel]
    elif len(imgs) > args.max_views:  # 旧协议: 均匀取 max_views (默认 49 = 全部)
        sel = np.linspace(0, len(imgs) - 1, args.max_views, dtype=int)
        imgs = [imgs[i] for i in sel]
        cams = [cams[i] for i in sel]
    gt_centers = np.stack([camera_center(c[0]) for c in cams], 0)
    if model is None:  # --stage metrics: 读 GPU 阶段落盘的预测
        extri, intri, depth, conf = pred_cache.load(args.pred_dir, f"scan{scan}")
    else:
        images = load_and_preprocess_images(imgs).to(device)
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
            pred = model(images)
        torch.cuda.synchronize()
        with torch.cuda.amp.autocast(dtype=torch.float64):
            extri, intri = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
        extri = extri[0].cpu().numpy()
        intri = intri[0].cpu().numpy()
        depth = pred["depth"][0].cpu().numpy()
        conf = pred["depth_conf"][0].cpu().numpy()
        if args.pred_dir:
            pred_cache.save(args.pred_dir, f"scan{scan}", extri, intri, depth, conf)
        if args.stage == "forward":
            _tick(f"forward {len(imgs)} views -> {args.pred_dir}")
            return {"n_views": len(imgs)}
    world = unproject_depth_map_to_point_map(depth, extri, intri)
    _tick(f"forward+unproject {len(imgs)} views")

    pred_centers = np.stack([-extri[i, :, :3].T @ extri[i, :, 3] for i in range(len(extri))], 0)
    s, R, tr = umeyama(pred_centers, gt_centers)
    aligned_c = (s * (R @ pred_centers.T)).T + tr
    cam_rms = float(np.sqrt(((aligned_c - gt_centers) ** 2).sum(1).mean()))

    d = depth.squeeze(-1)
    valid = np.isfinite(world).all(-1) & (d > 0)
    thr = np.percentile(conf[valid], args.conf_percentile) if valid.any() else 0.0
    valid &= conf >= thr

    om = load_obsmask(args.gt_dir, scan)
    stl = voxel_downsample(load_stl(args.gt_dir, scan), args.downsample)

    pts = world[valid]
    pts = (s * (R @ pts.T)).T + tr  # → DTU mm 系
    pts = voxel_downsample(pts, args.downsample)
    _tick(f"sim3(s={s:.4f}, cam-RMS={cam_rms:.2f}mm)+voxel -> pred {len(pts)}")

    pred_in = pts[in_bbox(pts, om)]  # completeness 的预测点集 (bbox ± patch)
    pred_obs = pred_in[in_obsmask(pred_in, om)]  # accuracy 的预测点集 (ObsMask 观测区)
    stl_above = stl[above_plane(stl, om)]  # completeness 的 GT 集 (Plane 上方)
    assert len(pred_obs) > 100, f"scan{scan}: ObsMask 内预测点过少 ({len(pred_obs)})"
    _tick(f"load+cull: pred(bbox)={len(pred_in)} pred(obs)={len(pred_obs)} stl={len(stl)} stl(above)={len(stl_above)}")

    md = args.max_dist
    acc, comp = truncated_chamfer(pred_obs, stl, stl_above, pred_in, md)
    pts = pred_obs
    _tick("chamfer")
    rec = {
        "n_views": len(imgs), "n_pred_in_mask": int(len(pts)), "n_stl": int(len(stl)),
        "sim3_scale": float(s), "cam_align_rms_mm": cam_rms,
        "acc_mm": acc, "comp_mm": comp, "overall_mm": (acc + comp) / 2,
    }
    return rec


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ckpt")
    p.add_argument("--ablation")
    p.add_argument("--config", default="default")
    p.add_argument("--overrides", nargs="*", default=[])
    p.add_argument("--test-dir", default=DEFAULT_TEST)
    p.add_argument("--gt-dir", default=DEFAULT_GT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scenes", nargs="*", type=int, default=None, help="只评指定 scan (冒烟/调试)")
    p.add_argument("--limit", type=int, default=None, help="只评前 N scan")
    p.add_argument("--max-views", type=int, default=49, help="旧协议: 每 scan 喂入视图上限; 给 --num-views 时不用")
    p.add_argument("--num-views", type=int, default=None, help="帧数分档 (4 / 10 / 24): 每 scan 嵌套抽 N 帧")
    p.add_argument("--view-seed", type=int, default=0, help="帧数分档的抽样 seed (各档共用, 保证嵌套)")
    p.add_argument("--conf-percentile", type=float, default=30.0)
    p.add_argument("--downsample", type=float, default=0.2, help="点云下采样 (mm, 官方 0.2)")
    p.add_argument("--max-dist", type=float, default=20.0, help="距离 outlier 剔除阈 (mm, 官方 20)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--occlusion-coverage", type=float, default=0.0,
                   help="确定性遮挡档 (0=clean, 复用已有 clean 结果; 0.1/0.3/0.5 为 stress 档)")
    p.add_argument("--occlusion-mode", default="random", choices=["random"],
                   help="遮挡形状协议: random=逐帧 rect/ellipse (既有档)")
    p.add_argument("--out", default=None)
    pred_cache.add_args(p)
    return p.parse_args()


def main():
    args = parse_args()
    pred_cache.check_args(args)
    device = args.device if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        else torch.float16
    )
    model = passes_mask = occlusion = None
    if args.stage == "metrics":
        meta = pred_cache.read_meta(args.pred_dir)
        args.ckpt, args.ablation, passes_mask, occlusion = meta["ckpt"], meta["ablation"], meta["passes_mask"], meta["occlusion"]
        assert (meta["max_views"], meta["seed"], meta.get("num_views"), meta.get("view_seed", 0)) == \
            (args.max_views, args.seed, args.num_views, args.view_seed), "前向与指标阶段的帧数 / seed 设置不一致"
    else:
        model, _cfg, passes_mask = load_for_eval(
            args.ckpt, args.ablation, args.config, args.overrides, device,
            coverage=args.occlusion_coverage, base_seed=args.seed,
            occlusion_mode=args.occlusion_mode,
        )
        occlusion = model.occlusion_meta()

    scans = args.scenes if args.scenes else (EVAL_SCANS[: args.limit] if args.limit else EVAL_SCANS)
    print(f"[dtu] {len(scans)} scans")
    per_scan, failed = {}, []
    for scan in scans:
        # paired 单元索引用 scan 编号本身 (全局稳定): 用 enumerate 序号的话, `--scenes 118`
        # 冒烟与全量跑会给同一 scan 派生不同 mask, 二者不可比。
        if model is not None:
            model.set_sample_idx(scan)
        try:
            rec = process_scan(model, scan, args, device, dtype)
        except Exception as e:
            print(f"[dtu] scan{scan} FAILED: {e}")
            failed.append(scan)
            continue
        per_scan[f"scan{scan}"] = rec
        if args.stage == "forward":
            continue
        print(
            f"[dtu] scan{scan:<4d} views={rec['n_views']} cam-RMS={rec['cam_align_rms_mm']:.2f}mm | "
            f"Acc={rec['acc_mm']:.4f} Comp={rec['comp_mm']:.4f} Overall={rec['overall_mm']:.4f} mm",
            flush=True,
        )
    assert per_scan, "没有任何 scan 产出结果"
    if args.stage == "forward":
        pred_cache.write_meta(args.pred_dir, args.out, benchmark="dtu_mvs", ckpt=args.ckpt, ablation=args.ablation,
                              passes_mask=passes_mask, occlusion=occlusion, seed=args.seed, max_views=args.max_views,
                              num_views=args.num_views, view_seed=args.view_seed,
                              units=sorted(per_scan), failed=failed)
        print(f"[dtu] forward done: {len(per_scan)} scans -> {args.pred_dir}")
        return
    keys = ("acc_mm", "comp_mm", "overall_mm")
    summary = {k: float(np.mean([r[k] for r in per_scan.values()])) for k in keys}
    summary["num_scans"] = len(per_scan)
    print("=" * 60)
    print(
        f"[dtu] {len(per_scan)} scans (mean) | Acc={summary['acc_mm']:.4f} "
        f"Comp={summary['comp_mm']:.4f} Overall={summary['overall_mm']:.4f} mm"
    )
    if args.out:
        out = {
            "benchmark": "dtu_mvs", "ckpt": args.ckpt, "ablation": args.ablation,
            "passes_mask": passes_mask, "seed": args.seed, "max_views": args.max_views,
            "num_views": args.num_views, "view_seed": args.view_seed,
            "conf_percentile": args.conf_percentile, "downsample": args.downsample,
            "max_dist": args.max_dist,
            "failed": failed, "pred_dir": args.pred_dir,
            "occlusion": occlusion,
            "summary": summary, "per_scan": per_scan,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f)
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
