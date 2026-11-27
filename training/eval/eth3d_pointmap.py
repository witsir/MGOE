"""ETH3D 训练集 13 scenes 的两套评估（官方 MVS + VGGT-style point map）。

本脚本不兼容旧的 depth+camera-center/orient sim3 / conf 30% / voxel / bbox 口径；
旧结果已归档到 output/static_eval/eth3d_legacy/。

两套指标独立保存，不能混称：
  1. VGGT-style point map（米，越低越好）：
     predicted point map 与 GT point map 用**同一像素位置**建立 correspondence，
     所有选中帧联合拟合一个 scene-level Umeyama Sim(3)（Issue #45 口径）；
     预测点按官方 image mask 过滤（mask != kEvalObs），再与官方 eval laser GT
     算 Chamfer Acc/Comp/Overall。不使用、也不允许使用 confidence 过滤、GT bbox
     裁剪、voxel downsampling、ICP 或 camera-center-only 对齐。
  2. ETH3D Official MVS（%，越高越好）：
     由官方 ETH3DMultiViewEvaluation 对同一对齐后的 reconstruction PLY 与官方
     eval scan_alignment.mlp 计算 Accuracy/Completeness/F1，六个 tolerance
     固定为 0.01/0.02/0.05/0.1/0.2/0.5 m，voxel_size=0.01，beam_start_radius=
     0.001125，beam_divergence_halfangle=0.011°。

帧数分档：{4,10,24,31}，view seed {0,1,2}，`view_tiers.nested_subset`（4⊂10⊂24⊂31，
与臂无关）。所有臂共享同一份 frame manifest、GT cache、mask 和评价参数。31 帧只覆盖
可用图像 ≥31 的 9 个 scene；恰好 31 张图的 scene 在三个 seed 下使用同一份 31 帧清单。

两阶段运行（与 DTU 相同，GPU 只做前向）：
  --stage forward --pred-dir D   前向并写 D/<scene>.npz 与 D/meta.json
  --stage metrics --pred-dir D    读 D 与 GT cache，算两套指标、导出 PLY、调官方 evaluator
  --stage all                     一次跑完（Gate D 单场景/stock 用）

用法（从 training/）：
  python eval/eth3d_pointmap.py --ckpt vggt_ckpt/vggt_1b.pt --ablation A0_ft \
      --num-views 10 --view-seed 0 --stage all \
      --evaluator /path/to/ETH3DMultiViewEvaluation \
      --out ../output/static_eval/eth3d_v2/n10_s0/stock.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _EVAL_DIR)

import eth3d_io as eio  # noqa: E402
import eth3d_official_eval as eoe  # noqa: E402
import pred_cache  # noqa: E402
from runner import load_for_eval  # noqa: E402
from view_tiers import nested_subset  # noqa: E402

from vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

SCENES = eio.SCENES
# 31 帧档只使用可用图像 >=31 的 scene；与 coverage 报告和 ledger 保持一致。
SCENES_N31 = ["courtyard", "delivery_area", "electro", "facade", "kicker",
              "playground", "relief", "relief_2", "terrains"]
SPLIT_13 = "ETH3D High-Resolution Multi-View Training Split (13 scenes)"
SPLIT_9 = "ETH3D High-Resolution Multi-View Training Split (9 scenes, n31 subset)"
TOLERANCES = eoe.TOLERANCES
TOL_INDEX_2CM = 1
OFFICIAL_VOXEL_SIZE = eoe.VOXEL_SIZE
BEAM_START_RADIUS_METERS = eoe.BEAM_START_RADIUS_METERS
BEAM_DIVERGENCE_HALFANGLE_DEG = eoe.BEAM_DIVERGENCE_HALFANGLE_DEG


def select_frames(scene, n_images, num_views, view_seed):
    return sorted(nested_subset(n_images, num_views, view_seed, scene))


def split_label(num_views):
    """31 帧是 9-scene 子集，不能沿用 13-scene 标签；per-scene 分片与 merge 必须一致。"""
    return SPLIT_9 if int(num_views) == 31 else SPLIT_13


def load_gt_scene(scene, frames, cache_root):
    """从 GT cache 读取选中帧，并复刻 VGGT 的 batch padding。

    VGGT `load_and_preprocess_images` 对每帧按 aspect resize/crop 到自己的 model grid；
    若 batch 内尺寸不同，再中心 padding 到最大 H/W（白边）。预测 depth/intri 在 padding
    后的共同网格上，因此 GT depth/mask 与 GT intrinsics 必须做同样的中心 padding。
    """
    cdir = os.path.join(cache_root, scene)
    meta_path = os.path.join(cdir, "cache_meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    missing = [n for n in frames if n not in meta["frame_meta"]]
    if missing:
        raise FileNotFoundError(f"{scene}: GT cache missing frames {missing[:5]}")
    entries = []
    for name in frames:
        fm = meta["frame_meta"][name]
        z = np.load(os.path.join(cdir, name + ".npz"))
        entries.append(dict(
            name=name, depth=z["depth"].astype(np.float32),
            mask_valid=z["mask_valid"].astype(bool), valid=z["valid"].astype(bool),
            geom=fm["geom"], intri=np.asarray(fm["model_intrinsics"], np.float64),
            extri=np.asarray(fm["extri"], np.float64), stats=fm["stats"],
        ))
    hmax = max(e["geom"]["model_h"] for e in entries)
    wmax = max(e["geom"]["model_w"] for e in entries)
    depths, mask_valids, valids, extris, intris, geoms, stats = [], [], [], [], [], [], []
    for e in entries:
        h, w = e["depth"].shape
        ph, pw = hmax - h, wmax - w
        pt, pl = ph // 2, pw // 2
        depths.append(np.pad(e["depth"], ((pt, ph - pt), (pl, pw - pl)),
                             constant_values=np.float32(np.inf)))
        mask_valids.append(np.pad(e["mask_valid"], ((pt, ph - pt), (pl, pw - pl)), constant_values=False))
        valids.append(np.pad(e["valid"], ((pt, ph - pt), (pl, pw - pl)), constant_values=False))
        intri = e["intri"].copy()
        intri[0, 2] += pl
        intri[1, 2] += pt
        intris.append(intri)
        extris.append(e["extri"])
        geoms.append(dict(e["geom"], pad_top=pt, pad_left=pl, common_h=hmax, common_w=wmax))
        stats.append(e["stats"])
    return dict(
        depth=np.stack(depths, 0)[..., None], mask_valid=np.stack(mask_valids, 0),
        valid=np.stack(valids, 0), extri=np.stack(extris, 0), intri=np.stack(intris, 0),
        geoms=geoms, stats=stats, model_grid=(hmax, wmax), meta=meta,
        eval_points_path=os.path.join(cdir, "eval_points.npy"),
    )


def write_ply(path, points):
    pts = np.asarray(points, np.float32)
    vertex = np.empty(len(pts), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    vertex["x"], vertex["y"], vertex["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(path)


def process_scene(model, scene, args, device, dtype):
    ud_dir = os.path.join(args.eth3d_dir, scene)
    ud_calib = os.path.join(ud_dir, "dslr_calibration_undistorted")
    ud_cams = eio.read_cameras(os.path.join(ud_calib, "cameras.txt"))
    ud_imgs = eio.read_images(os.path.join(ud_calib, "images.txt"))
    sel = select_frames(scene, len(ud_imgs), args.num_views, args.view_seed)
    frames = [ud_imgs[i] for i in sel]
    names = [os.path.basename(r["name"]) for r in frames]
    if getattr(args, "forward_frames", None) and scene in args.forward_frames:
        if args.forward_frames[scene] != names:
            raise ValueError(f"{scene}: metrics frame manifest differs from forward meta")
    paths = [os.path.join(ud_dir, "images", r["name"]) for r in frames]
    if model is not None:
        model.set_sample_idx(SCENES.index(scene))

    t = time.time()
    scene_t0 = t

    def _tick(msg):
        nonlocal t
        print(f"    [t+{time.time() - t:6.1f}s] {msg}", flush=True)
        t = time.time()

    if model is None:
        extri, intri, depth, conf = pred_cache.load(args.pred_dir, scene)
    else:
        images = load_and_preprocess_images(paths).to(device)
        _tick(f"load+preprocess {len(paths)} imgs -> {tuple(images.shape)}")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
            pred = model(images)
        torch.cuda.synchronize()
        _tick("forward")
        if torch.cuda.is_available():
            print(f"    [cuda] {scene}: peak_alloc={torch.cuda.max_memory_allocated()/2**30:.2f}GiB "
                  f"peak_reserved={torch.cuda.max_memory_reserved()/2**30:.2f}GiB", flush=True)
        with torch.cuda.amp.autocast(dtype=torch.float64):
            extri, intri = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
        extri = extri[0].cpu().numpy()
        intri = intri[0].cpu().numpy()
        depth = pred["depth"][0].cpu().numpy()
        conf = pred["depth_conf"][0].cpu().numpy()
        if args.pred_dir:
            pred_cache.save(args.pred_dir, scene, extri, intri, depth, conf)
            _tick("pred save")
        if args.stage == "forward":
            geoms = {}
            for r, p in zip(frames, paths):
                from PIL import Image
                with Image.open(p) as im:
                    w, h = im.size
                geoms[names[len(geoms)]] = eio.preprocess_geometry(w, h)
            return {"n_views": len(frames), "frames": names, "geoms": geoms}
    depth = np.asarray(depth)
    if depth.ndim == 4:
        depth = depth[..., 0]
    pred_valid = np.isfinite(depth) & (depth > 0)
    world = unproject_depth_map_to_point_map(depth[..., None], extri, intri)
    _tick("pred unproject")

    gt = load_gt_scene(scene, names, args.gt_cache)
    if gt["depth"].shape[1:3] != depth.shape[1:3]:
        raise ValueError(f"{scene}: pred {(depth.shape[1:3])} vs GT {gt['depth'].shape[1:3]} model grid")
    gt_world = unproject_depth_map_to_point_map(gt["depth"], gt["extri"], gt["intri"])
    _tick("GT point maps")

    corr = pred_valid & gt["valid"]
    if int(corr.sum()) < 100:
        raise ValueError(f"{scene}: too few pointmap correspondences ({int(corr.sum())})")
    s, R, t_sim = eio.umeyama(world[corr], gt_world[corr])
    aligned = (s * (R @ world.reshape(-1, 3).T)).T + t_sim
    aligned = aligned.reshape(world.shape)
    resid = np.linalg.norm(aligned[corr] - gt_world[corr], axis=1)
    _tick(f"pointmap umeyama s={s:.6f} n_corr={int(corr.sum())} resid_rms={np.sqrt((resid ** 2).mean()):.4f}m")

    keep = gt["mask_valid"] & pred_valid
    pred_pts = aligned[keep]
    if len(pred_pts) == 0:
        raise ValueError(f"{scene}: no predicted points after mask")
    gt_pts = np.load(gt["eval_points_path"]).astype(np.float64)
    if len(gt_pts) == 0:
        raise ValueError(f"{scene}: empty official eval GT point cloud")
    t_ch = time.time()
    tree_g = cKDTree(gt_pts)
    d_pg, _ = tree_g.query(pred_pts, k=1, workers=args.workers)
    tree_p = cKDTree(pred_pts)
    d_gp, _ = tree_p.query(gt_pts, k=1, workers=args.workers)
    acc, comp = float(d_pg.mean()), float(d_gp.mean())
    chamfer_s = time.time() - t_ch
    _tick(f"chamfer pred={len(pred_pts)} gt={len(gt_pts)} acc={acc:.4f}m comp={comp:.4f}m "
          f"({chamfer_s:.1f}s)")

    # Official evaluator on the same aligned, mask-filtered reconstruction.
    if args.skip_official:
        official = {"skipped": True}
        ply_sha = None
    else:
        ply_dir = args.ply_dir or os.path.join(os.path.dirname(os.path.abspath(args.out)), "ply_tmp")
        os.makedirs(ply_dir, exist_ok=True)
        ply_path = os.path.join(ply_dir, f"{scene}.ply")
        write_ply(ply_path, pred_pts)
        ply_sha = eio.sha256_file(ply_path)
        mlp = os.path.join(ud_dir, "dslr_scan_eval", "scan_alignment.mlp")
        # The cluster evaluator links against the eth3d_eval conda env (PCL/VTK/FLANN).
        # The metrics process runs under the vggt env, so give only the C++ subprocess
        # the evaluator lib dir; do not modify the parent process LD_LIBRARY_PATH.
        eval_lib = os.environ.get("OCCAM_ETH3D_EVAL_LIB", "")
        official_env = None
        if eval_lib:
            existing = os.environ.get("LD_LIBRARY_PATH", "")
            official_env = {"LD_LIBRARY_PATH": eval_lib + (":" + existing if existing else "")}
        official = eoe.run_official_evaluator(
            args.evaluator, ply_path, mlp, workers=args.workers,
            timeout=args.official_timeout, env=official_env,
        )
        official["evaluator_sha256"] = eio.sha256_file(args.evaluator)
        full_stdout, full_stderr = official["stdout"], official["stderr"]
        official["stdout"] = full_stdout[-args.official_log_chars:]
        official["stderr"] = full_stderr[-args.official_log_chars:]
        if args.official_log_dir:
            tag = args.official_log_tag or os.path.splitext(os.path.basename(args.out))[0]
            log_dir = os.path.join(args.official_log_dir, f"n{args.num_views}_s{args.view_seed}", tag)
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, f"{scene}.log")
            with open(log_path, "w") as f:
                f.write("COMMAND: " + " ".join(official["command"]) + "\n")
                f.write("RETURNCODE: %d\n" % official["returncode"])
                f.write("\n--- STDOUT ---\n" + full_stdout)
                f.write("\n--- STDERR ---\n" + full_stderr)
            official["log_path"] = log_path
        if official["returncode"] != 0:
            raise RuntimeError(f"official evaluator failed rc={official['returncode']}: {full_stderr[-2000:]}")
        if not args.keep_ply:
            os.remove(ply_path)
    _tick("official evaluator")

    rec = dict(
        n_views=len(frames), frames=names, actual_views=len(frames),
        available_images=int(len(ud_imgs)),
        model_grid=[int(depth.shape[2]), int(depth.shape[1])],
        frame_manifest_sha256=eio.digest_json(names),
        gt_cache_digest=gt["meta"].get("cache_digest"),
        gt_mask_stats=gt["stats"],
        umeyama=dict(scale=s, rotation=R.tolist(), translation=t_sim.tolist(),
                     n_correspondences=int(corr.sum()),
                     residual_rms_m=float(np.sqrt((resid ** 2).mean())),
                     residual_median_m=float(np.median(resid)),
                     corr_frac=float(corr.mean())),
        n_pred_points=int(len(pred_pts)), n_gt_points=int(len(gt_pts)),
        pred_ply_sha256=ply_sha,
        vggt=dict(acc_m=acc, comp_m=comp, overall_m=(acc + comp) / 2,
                  acc_median_m=float(np.median(d_pg)), comp_median_m=float(np.median(d_gp)),
                  chamfer_s=float(chamfer_s)),
        total_s=float(time.time() - scene_t0),
        official=official,
    )
    return rec


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt")
    p.add_argument("--ablation")
    p.add_argument("--config", default="default")
    p.add_argument("--overrides", nargs="*", default=[])
    p.add_argument("--eth3d-dir", default=eio.ETH3D_ROOT)
    p.add_argument("--official-root", default=eio.OFFICIAL_ROOT)
    p.add_argument("--gt-cache", default=os.environ.get("OCCAM_ETH3D_GT_CACHE",
                                                        os.path.join(eio.OFFICIAL_ROOT, "gt_cache")))
    p.add_argument("--evaluator", default=os.environ.get("OCCAM_ETH3D_EVALUATOR", ""))
    p.add_argument("--evaluator-build-info", default="")
    p.add_argument("--skip-official", action="store_true",
                   help="调试用：只算 VGGT-style Chamfer，不调用官方 evaluator（结果不得进台账）")
    p.add_argument("--official-timeout", type=float, default=1800.0)
    p.add_argument("--official-log-chars", type=int, default=20000)
    p.add_argument("--official-log-dir", default=os.environ.get("OCCAM_ETH3D_LOG_DIR", ""))
    p.add_argument("--official-log-tag", default="",
                   help="官方 evaluator 日志子目录名；per-scene 分片时传 checkpoint tag，避免不同 tag 的 scene 日志同名")
    p.add_argument("--ply-dir", default="")
    p.add_argument("--keep-ply", action="store_true")
    p.add_argument("--workers", type=int, default=-1)
    p.add_argument("--seed", type=int, default=0, help="遮挡 base seed；clean 下不参与")
    p.add_argument("--num-views", type=int, required=True, choices=[4, 10, 24, 31])
    p.add_argument("--view-seed", type=int, default=0, choices=[0, 1, 2])
    p.add_argument("--scenes", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--occlusion-coverage", type=float, default=0.0)
    p.add_argument("--occlusion-mode", default="random", choices=["random"])
    p.add_argument("--out", required=True)
    pred_cache.add_args(p)
    return p.parse_args()


def main():
    args = parse_args()
    eio.ETH3D_ROOT = args.eth3d_dir
    eio.OFFICIAL_ROOT = args.official_root
    pred_cache.check_args(args)
    device = args.device if torch.cuda.is_available() else "cpu"
    dtype = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
             else torch.float16)
    model = passes_mask = occlusion = None
    meta = None
    if args.stage == "metrics":
        meta = pred_cache.read_meta(args.pred_dir)
        args.ckpt, args.ablation = meta["ckpt"], meta["ablation"]
        passes_mask, occlusion = meta["passes_mask"], meta["occlusion"]
        args.forward_frames = meta.get("frames")
        if meta.get("num_views") != args.num_views or meta.get("view_seed") != args.view_seed:
            raise ValueError("metrics stage: num_views/view_seed differ from forward meta")
    else:
        _t_load = time.time()
        model, _cfg, passes_mask = load_for_eval(
            args.ckpt, args.ablation, args.config, args.overrides, device,
            coverage=args.occlusion_coverage, base_seed=args.seed, occlusion_mode=args.occlusion_mode,
        )
        print(f"[eth3d-v2] model load {time.time() - _t_load:.1f}s", flush=True)
        occlusion = model.occlusion_meta()

    default_scenes = SCENES_N31 if args.num_views == 31 else SCENES
    if args.limit:
        default_scenes = default_scenes[: args.limit]
    scenes = args.scenes or default_scenes
    if args.num_views == 31:
        bad = [s for s in scenes if s not in SCENES_N31]
        if bad:
            raise ValueError(f"31-frame tier requires the 9 scenes with >=31 images; got {bad}")
    print(f"[eth3d-v2] {len(scenes)} scenes, num_views={args.num_views}, view_seed={args.view_seed}, stage={args.stage}")
    per_scene, failed = {}, []
    manifest = {}
    for scene in scenes:
        try:
            rec = process_scene(model, scene, args, device, dtype)
        except Exception as exc:
            print(f"[eth3d-v2] {scene} FAILED: {exc}")
            failed.append({"scene": scene, "error": str(exc)})
            continue
        if args.stage == "forward":
            manifest[scene] = rec
            print(f"[eth3d-v2] {scene}: forward {rec['n_views']} views", flush=True)
            continue
        per_scene[scene] = rec
        print(f"[eth3d-v2] {scene}: pred={rec['n_pred_points']} gt={rec['n_gt_points']} "
              f"VGGT Acc={rec['vggt']['acc_m']:.4f} Comp={rec['vggt']['comp_m']:.4f} | "
              f"official F1@2cm={rec['official'].get('f1_pct', [None] * 6)[TOL_INDEX_2CM]}", flush=True)

    assert per_scene or args.stage == "forward", "no scene produced results"
    if args.stage == "forward":
        pred_cache.write_meta(
            args.pred_dir, args.out, benchmark="eth3d_pointmap_v2", ckpt=args.ckpt,
            ablation=args.ablation, passes_mask=passes_mask, occlusion=occlusion,
            seed=args.seed, num_views=args.num_views, view_seed=args.view_seed,
            units=sorted(manifest), frames={s: r["frames"] for s, r in manifest.items()},
            geoms={s: r["geoms"] for s, r in manifest.items()}, failed=failed,
        )
        print(f"[eth3d-v2] forward done: {len(manifest)} scenes -> {args.pred_dir}")
        return

    def macro(metric):
        vals = [r["vggt"][metric] for r in per_scene.values()]
        return float(np.mean(vals)) if vals else None

    summary = dict(
        num_scenes=len(per_scene), failed_scenes=[f["scene"] for f in failed],
        vggt=dict(acc_m=macro("acc_m"), comp_m=macro("comp_m"), overall_m=macro("overall_m")),
    )
    # Flat keys for eval_evidence._seed_mean (it indexes d['summary'][key]).
    for k in ("acc_m", "comp_m", "overall_m"):
        summary[f"vggt_{k}"] = summary["vggt"][k]
    official = {}
    for key in ("accuracy_pct", "completeness_pct", "f1_pct"):
        vals = [r["official"].get(key) for r in per_scene.values() if key in r["official"]]
        if vals:
            official[key] = np.mean(np.asarray(vals, np.float64), axis=0).tolist()
            for i, tol in enumerate(TOLERANCES):
                summary[f"official_{key}@{tol}"] = float(official[key][i])
    summary["official"] = official

    build_info = None
    if args.evaluator_build_info and os.path.exists(args.evaluator_build_info):
        build_info = json.load(open(args.evaluator_build_info))
    out = dict(
        benchmark="eth3d_v2",
        split=split_label(args.num_views),
        ckpt=args.ckpt, ablation=args.ablation, passes_mask=passes_mask,
        seed=args.seed, num_views=args.num_views, view_seed=args.view_seed,
        gt_cache=args.gt_cache, official_root=args.official_root,
        tolerances=list(TOLERANCES), voxel_size=OFFICIAL_VOXEL_SIZE,
        beam_start_radius_meters=BEAM_START_RADIUS_METERS,
        beam_divergence_halfangle_deg=BEAM_DIVERGENCE_HALFANGLE_DEG,
        evaluator=dict(path=os.path.abspath(args.evaluator) if args.evaluator else None,
                       sha256=eio.sha256_file(args.evaluator) if args.evaluator and os.path.exists(args.evaluator) else None,
                       build_info=build_info),
        failed=failed, summary=summary, per_scene=per_scene,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(dict(summary=summary, failed=[f["scene"] for f in failed]), indent=1, ensure_ascii=False))
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
