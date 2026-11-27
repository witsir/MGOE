"""ETH3D 官方 GT 覆盖检查、model-grid GT cache 构建与可视化验证。

GT 只使用 ETH3D 官方训练集发布物：
  - dslr_scan_eval/scan*.ply + scan_alignment.mlp（官方 eval laser GT）
  - *_dslr_depth.7z（官方渲染 depth，distorted 域，float32/inf）
  - masks_for_images/dslr_images/*.png（官方 image mask，2 = kEvalObs 排除）
  - dslr_calibration_undistorted / dslr_calibration_jpg（PINHOLE / THIN_PRISM_FISHEYE）

cache 内容（每个 scene）：
  gt_cache/<scene>/<image>.npz
      depth [Hm,Wm] float32（model input 网格，inf 无效）
      mask  [Hm,Wm] uint8
      valid [Hm,Wm] bool（mask != 2 且 depth 有限且映射在 distorted image 内）
      geom/intrinsics/source stats 写入 npz 的 meta 字符串
  gt_cache/<scene>/eval_points.npy
      官方 eval scans 经 scan_alignment.mlp 变换后的 global 点（float32）
  gt_cache/<scene>/cache_meta.json
      帧 manifest、每个源文件的大小/mtime/sha256、model 几何、映射版本、cache digest

用法（从 training/）：
  python eval/eth3d_gt.py coverage --out ../output/eth3d_v2/gt_coverage.json
  python eval/eth3d_gt.py build --out-root /storage/.../gt_cache
  python eval/eth3d_gt.py visual --scenes pipes courtyard --out-dir ../output/eth3d_v2/gt_check
  python eval/eth3d_gt.py check --cache-root ...
"""

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter

import numpy as np

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _EVAL_DIR)

import eth3d_io as eio  # noqa: E402
from view_tiers import TIERS_ETH3D, nested_subset  # noqa: E402

MAP_VERSION = "eth3d_ud_to_dist_v1_camermodel_d1bb0163"
TIERS = TIERS_ETH3D
SEEDS = (0, 1, 2)


def _depth_archive(scene):
    return os.path.join(eio.OFFICIAL_ROOT, "archives", f"{scene}_dslr_depth.7z")


def _jpg_archive(scene):
    return os.path.join(eio.OFFICIAL_ROOT, "archives", f"{scene}_dslr_jpg.7z")


def _extracted(scene, *parts):
    return os.path.join(eio.OFFICIAL_ROOT, "extracted", scene, *parts)


def _archive_names(path):
    """列出 7z 内容；优先 py7zr，缺失时回退到系统 7z。"""
    try:
        import py7zr
        with py7zr.SevenZipFile(path, "r") as z:
            return z.getnames()
    except ImportError:
        out = subprocess.check_output(["7z", "l", "-slt", path], text=True)
        return [line.split(" = ", 1)[1] for line in out.splitlines() if line.startswith("Path = ")]


def _extract_targets(archive, targets):
    try:
        import py7zr
        with py7zr.SevenZipFile(archive, "r") as z:
            z.extract(path=os.path.join(eio.OFFICIAL_ROOT, "extracted"), targets=targets)
    except ImportError:
        root = os.path.join(eio.OFFICIAL_ROOT, "extracted")
        os.makedirs(root, exist_ok=True)
        subprocess.run(["7z", "x", "-y", f"-o{root}", archive] + list(targets),
                       check=True, stdout=subprocess.DEVNULL)


def ensure_distorted_calibration(scene):
    """从 jpg archive 提取 dslr_calibration_jpg/*.txt（幂等）。"""
    out = _extracted(scene, "dslr_calibration_jpg")
    need = [os.path.join(out, n) for n in ("cameras.txt", "images.txt", "points3D.txt")]
    if all(os.path.exists(p) for p in need):
        return out
    arch = _jpg_archive(scene)
    names = _archive_names(arch)
    targets = [n for n in names if n.startswith(f"{scene}/dslr_calibration_jpg/") and n.endswith(".txt")]
    if len(targets) < 2:
        raise FileNotFoundError(f"{arch}: no dslr_calibration_jpg text files")
    _extract_targets(arch, targets)
    return out


def ensure_depth_files(scene, names=None):
    """从 depth archive 提取指定文件（默认全部）到 extracted/<scene>/ground_truth_depth/dslr_images。"""
    arch = _depth_archive(scene)
    all_names = _archive_names(arch)
    prefixes = f"{scene}/ground_truth_depth/dslr_images/"
    if names is None:
        targets = [n for n in all_names if n.startswith(prefixes) and not n.endswith("/")]
    else:
        wanted = set(names)
        targets = [n for n in all_names if n.startswith(prefixes) and os.path.basename(n) in wanted]
    missing = [n for n in targets if not os.path.exists(_extracted(scene, "ground_truth_depth", "dslr_images", os.path.basename(n)))]
    if missing:
        _extract_targets(arch, missing)
    return targets


def scene_coverage(scene, load_scans=True):
    ud_dir = os.path.join(eio.ETH3D_ROOT, scene)
    ud_calib = os.path.join(ud_dir, "dslr_calibration_undistorted")
    rec = {"scene": scene, "bad": []}
    try:
        ud_cams = eio.read_cameras(os.path.join(ud_calib, "cameras.txt"))
        ud_imgs = eio.read_images(os.path.join(ud_calib, "images.txt"))
    except Exception as exc:
        return {"scene": scene, "bad": [f"undistorted calibration: {exc}"]}
    sizes = Counter()
    missing_ud, missing_depth, missing_mask = [], [], []
    depth_names = set()
    for name in _archive_names(_depth_archive(scene)):
        if name.startswith(f"{scene}/ground_truth_depth/dslr_images/") and not name.endswith("/"):
            depth_names.add(os.path.basename(name))
    mask_dir = os.path.join(ud_dir, "masks_for_images", "dslr_images")
    for r in ud_imgs:
        fp = os.path.join(ud_dir, "images", r["name"])
        if not os.path.exists(fp):
            missing_ud.append(r["name"])
            continue
        from PIL import Image
        with Image.open(fp) as im:
            sizes[im.size] += 1
        stem = os.path.splitext(os.path.basename(r["name"]))[0]
        if os.path.basename(r["name"]) not in depth_names:
            missing_depth.append(r["name"])
        if not os.path.exists(os.path.join(mask_dir, stem + ".png")):
            missing_mask.append(r["name"])
    try:
        dist_dir = ensure_distorted_calibration(scene)
        d_cams = eio.read_cameras(os.path.join(dist_dir, "cameras.txt"))
        d_imgs = eio.read_images(os.path.join(dist_dir, "images.txt"))
    except Exception as exc:
        rec["bad"].append(f"distorted calibration: {exc}")
        d_cams, d_imgs = {}, []
    models_ud = Counter(c["model"] for c in ud_cams.values())
    models_d = Counter(c["model"] for c in d_cams.values())
    rec.update(
        undistorted=dict(n_images=len(ud_imgs), n_cameras=len(ud_cams), models=dict(models_ud),
                         image_sizes={f"{w}x{h}": n for (w, h), n in sorted(sizes.items())},
                         missing_images=missing_ud),
        distorted=dict(n_images=len(d_imgs), n_cameras=len(d_cams), models=dict(models_d),
                       depth_files=len(depth_names), missing_depth=missing_depth,
                       missing_mask=missing_mask),
        masks=dict(n_files=len(glob.glob(os.path.join(mask_dir, "*.png")))),
        archives=dict(jpg=_jpg_archive(scene), depth=_depth_archive(scene),
                      jpg_size=os.path.getsize(_jpg_archive(scene)) if os.path.exists(_jpg_archive(scene)) else None,
                      depth_size=os.path.getsize(_depth_archive(scene)) if os.path.exists(_depth_archive(scene)) else None),
    )
    if missing_ud:
        rec["bad"].append(f"{len(missing_ud)} undistorted images missing")
    if not depth_names:
        rec["bad"].append("no official depth files in archive")
    if len(sizes) > 1:
        # VGGT load_and_preprocess_images 会把不同尺寸按各自 aspect resize 后中心 padding
        # 到 batch 最大 H/W；GT cache 在 metrics 阶段做同样的 padding。记录而非判 bad。
        rec["mixed_image_sizes"] = {f"{w}x{h}": n for (w, h), n in sorted(sizes.items())}
    if models_ud and set(models_ud) != {"PINHOLE"}:
        rec["bad"].append(f"unexpected undistorted camera models: {dict(models_ud)}")
    if models_d and set(models_d) != {"THIN_PRISM_FISHEYE"}:
        rec["bad"].append(f"unexpected distorted camera models: {dict(models_d)}")
    if load_scans:
        try:
            pts, per_scan, mlp = eio.load_eval_scans(ud_dir)
            rec["eval_scans"] = dict(n_scans=len(per_scan), n_points=int(len(pts)), mlp=mlp,
                                     points_bbox_min=pts.min(0).tolist() if len(pts) else None,
                                     points_bbox_max=pts.max(0).tolist() if len(pts) else None,
                                     per_scan=per_scan)
            mlp_names = {i["file"] for i in per_scan}
            plys = {os.path.basename(p) for p in glob.glob(os.path.join(ud_dir, "dslr_scan_eval", "scan*.ply"))}
            if mlp_names != plys:
                rec["bad"].append(f"MLP scans {sorted(mlp_names)} != PLY files {sorted(plys)}")
        except Exception as exc:
            rec["bad"].append(f"eval scans: {exc}")
    return rec


def union_frames(scene, ud_imgs, tiers=TIERS, seeds=SEEDS):
    """所有 tier×seed 的选帧并集（ETH3D: n31 包含 n24/n10/n4 同 seed）。"""
    idx = set()
    n = len(ud_imgs)
    for seed in seeds:
        for tier in tiers:
            if tier >= n:
                idx.update(range(n))
            else:
                idx.update(nested_subset(n, tier, seed, scene))
    return sorted(idx)


def _frame_geometry(scene_dir, rec_u, rec_d=None):
    from PIL import Image
    with Image.open(os.path.join(scene_dir, "images", rec_u["name"])) as im:
        w, h = im.size
    geom = eio.preprocess_geometry(w, h)
    return w, h, geom


def _source_identity(path):
    st = os.stat(path)
    return dict(path=path, size=st.st_size, mtime_ns=st.st_mtime_ns)


def _load_existing_frames(out_dir):
    """读取已有 cache 的 frame_meta；map_version 不符时整份不复用。"""
    path = os.path.join(out_dir, "cache_meta.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return {}
    if meta.get("map_version") != MAP_VERSION:
        return {}
    return meta.get("frame_meta", {})


def _reusable_frame(out_dir, name, meta):
    """已有 npz 与 frame_meta 形状一致才复用；内容正确性由 check 阶段复核。"""
    if not meta or meta.get("map_version") != MAP_VERSION:
        return False
    path = os.path.join(out_dir, name + ".npz")
    if not os.path.exists(path):
        return False
    try:
        z = np.load(path)
        return z["depth"].shape == (meta["geom"]["model_h"], meta["geom"]["model_w"])
    except (OSError, ValueError, KeyError):
        return False


def build_scene(scene, cache_root, tiers=TIERS, seeds=SEEDS, visual=False, clean_extracted=False):
    ud_dir = os.path.join(eio.ETH3D_ROOT, scene)
    ud_calib = os.path.join(ud_dir, "dslr_calibration_undistorted")
    ud_cams = eio.read_cameras(os.path.join(ud_calib, "cameras.txt"))
    ud_imgs = eio.read_images(os.path.join(ud_calib, "images.txt"))
    dist_dir = ensure_distorted_calibration(scene)
    d_cams = eio.read_cameras(os.path.join(dist_dir, "cameras.txt"))
    d_imgs = {os.path.basename(r["name"]): r for r in eio.read_images(os.path.join(dist_dir, "images.txt"))}
    frames_idx = union_frames(scene, ud_imgs, tiers, seeds)
    frames = [ud_imgs[i] for i in frames_idx]
    out_dir = os.path.join(cache_root, scene)
    os.makedirs(out_dir, exist_ok=True)

    # 增量构建：已有帧只要 npz 与元数据形状一致就直接复用；只对缺失帧提取官方 depth。
    existing = _load_existing_frames(out_dir)
    frame_meta, to_build, reused = {}, [], 0
    for r in frames:
        name = os.path.basename(r["name"])
        em = existing.get(name)
        if _reusable_frame(out_dir, name, em):
            frame_meta[name] = em
            reused += 1
        else:
            to_build.append(r)
    if to_build:
        ensure_depth_files(scene, {os.path.basename(r["name"]) for r in to_build})

    failed = []
    for r in to_build:
        name = os.path.basename(r["name"])
        try:
            d_rec = d_imgs[name]
            cam_u, cam_d = ud_cams[r["cam_id"]], d_cams[d_rec["cam_id"]]
            w, h, geom = _frame_geometry(ud_dir, r)
            if (w, h) != (cam_u["W"], cam_u["H"]):
                raise ValueError(f"image {w}x{h} != camera {cam_u['W']}x{cam_u['H']}")
            sample = eio.gt_depth_mask_at_model(ud_dir, scene, name, cam_u, cam_d, geom)
            meta = dict(
                scene=scene, image=name, cam_u_id=r["cam_id"], cam_d_id=d_rec["cam_id"],
                image_size=[w, h], geom=geom, model_intrinsics=eio.model_intrinsics(cam_u, geom).tolist(),
                extri=eio.extri_from_record(r).tolist(), qvec=r["qvec"].tolist(), tvec=r["tvec"].tolist(),
                stats=sample["stats"], map_version=MAP_VERSION,
                depth_source=_source_identity(eio.official_depth_path(scene, name)),
                mask_source=(_source_identity(eio.image_mask_path(ud_dir, name))
                             if sample["stats"]["mask_available"] else None),
            )
            np.savez_compressed(
                os.path.join(out_dir, name + ".npz"),
                depth=sample["depth"], mask=sample["mask"], mask_valid=sample["mask_valid"],
                valid=sample["valid"], meta=np.array(json.dumps(meta, ensure_ascii=False)),
            )
            frame_meta[name] = meta
        except Exception as exc:
            failed.append({"image": name, "error": str(exc)})
    pts, per_scan, mlp = eio.load_eval_scans(ud_dir)
    np.save(os.path.join(out_dir, "eval_points.npy"), pts.astype(np.float32))
    meta = dict(
        scene=scene, map_version=MAP_VERSION,
        frames=sorted(frame_meta), frame_meta=frame_meta, failed=failed,
        tiers=list(tiers), seeds=list(seeds), n_reused=reused, n_built=len(to_build),
        eval_scans=dict(mlp=mlp, n_points=int(len(pts)), per_scan=per_scan),
    )
    meta["cache_digest"] = eio.digest_json({
        "map_version": MAP_VERSION,
        "frames": {k: {"depth": v["depth_source"], "mask": v["mask_source"],
                       "geom": v["geom"], "stats": v["stats"]} for k, v in frame_meta.items()},
        "eval_points": {"n": int(len(pts)), "mlp": mlp, "scans": per_scan},
    })
    with open(os.path.join(out_dir, "cache_meta.json"), "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    if clean_extracted:
        ddir = _extracted(scene, "ground_truth_depth", "dslr_images")
        for name in frame_meta:
            p = os.path.join(ddir, name)
            if os.path.exists(p):
                os.remove(p)
    return dict(scene=scene, n_frames=len(frame_meta), failed=failed,
                cache_digest=meta["cache_digest"], n_eval_points=int(len(pts)),
                n_reused=reused, n_built=len(to_build))


def visual_scene(scene, out_dir, n_frames=3):
    """保存 undistorted / mask / depth 的 model-grid 可视化。"""
    import cv2
    from PIL import Image
    ud_dir = os.path.join(eio.ETH3D_ROOT, scene)
    cache_dir = os.path.join(_default_cache_root(), scene)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(cache_dir, "cache_meta.json")) as f:
        meta = json.load(f)
    names = meta["frames"][:n_frames]
    for name in names:
        z = np.load(os.path.join(cache_dir, name + ".npz"))
        depth, mask, valid = z["depth"], z["mask"], z["valid"]
        img = np.asarray(Image.open(os.path.join(ud_dir, "images", "dslr_images_undistorted", name)).convert("RGB"))
        geom = meta["frame_meta"][name]["geom"]
        # resize image to model grid for display only (nearest, not used as GT)
        im = cv2.resize(img, (geom["model_w"], geom["model_h"]), interpolation=cv2.INTER_AREA)
        vis = im.copy()
        vis[~valid] = (0.35 * vis[~valid]).astype(np.uint8)
        d = np.where(np.isfinite(depth), depth, np.nan)
        dn = np.zeros_like(d)
        if np.isfinite(d).any():
            lo, hi = np.nanpercentile(d, 2), np.nanpercentile(d, 98)
            dn = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
        dm = cv2.applyColorMap((np.nan_to_num(dn) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        dm[~np.isfinite(depth)] = 0
        mm = cv2.applyColorMap((mask.astype(np.uint8) * 127), cv2.COLORMAP_BONE)
        out = np.concatenate([cv2.cvtColor(vis, cv2.COLOR_RGB2BGR), dm, mm], axis=1)
        cv2.imwrite(os.path.join(out_dir, f"{scene}_{name}.png"), out)
    return names


def _default_cache_root():
    return os.environ.get("OCCAM_ETH3D_GT_CACHE", os.path.join(eio.OFFICIAL_ROOT, "gt_cache"))


def cmd_coverage(args):
    per, bad = {}, []
    scenes = args.scenes or eio.SCENES
    for scene in scenes:
        rec = scene_coverage(scene, load_scans=not args.no_scans)
        per[scene] = rec
        bad.extend([f"{scene}: {b}" for b in rec.get("bad", [])])
        print(f"[{scene}] imgs={rec.get('undistorted', {}).get('n_images')} "
              f"scans={rec.get('eval_scans', {}).get('n_scans')} bad={rec.get('bad')}", flush=True)
    summary = dict(n_scenes=len(scenes), bad=bad,
                   total_images=sum(r.get("undistorted", {}).get("n_images", 0) for r in per.values()),
                   total_eval_points=sum(r.get("eval_scans", {}).get("n_points", 0) for r in per.values()),
                   map_version=MAP_VERSION, official_root=eio.OFFICIAL_ROOT)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(summary=summary, per_scene=per), f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 1 if bad and not args.allow_bad else 0


def cmd_build(args):
    root = args.cache_root
    scenes = args.scenes or eio.SCENES
    out = {}
    for scene in scenes:
        r = build_scene(scene, root, tuple(args.tiers), tuple(args.seeds),
                        clean_extracted=args.clean_extracted)
        out[scene] = r
        print(scene, r, flush=True)
    summary = dict(cache_root=root, scenes=out, map_version=MAP_VERSION,
                   cache_digest=eio.digest_json({s: r["cache_digest"] for s, r in out.items()}))
    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    return 0 if all(not r["failed"] for r in out.values()) else 1


def cmd_visual(args):
    names = {}
    for scene in args.scenes:
        names[scene] = visual_scene(scene, args.out_dir, args.frames)
    print(json.dumps(names, indent=1))
    return 0


def cmd_check(args):
    root = args.cache_root
    with open(os.path.join(root, "summary.json")) as f:
        summary = json.load(f)
    bad = []
    for scene, r in summary["scenes"].items():
        d = os.path.join(root, scene)
        meta = json.load(open(os.path.join(d, "cache_meta.json")))
        if meta["cache_digest"] != r["cache_digest"]:
            bad.append(f"{scene}: digest mismatch")
        for name in meta["frames"]:
            p = os.path.join(d, name + ".npz")
            if not os.path.exists(p):
                bad.append(f"{scene}: missing {p}")
            else:
                z = np.load(p)
                if z["depth"].shape != (meta["frame_meta"][name]["geom"]["model_h"],
                                        meta["frame_meta"][name]["geom"]["model_w"]):
                    bad.append(f"{scene}: shape mismatch {p}")
        if not os.path.exists(os.path.join(d, "eval_points.npy")):
            bad.append(f"{scene}: missing eval_points.npy")
    print(json.dumps(dict(ok=not bad, bad=bad), indent=1))
    return 1 if bad else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("coverage")
    c.add_argument("--scenes", nargs="*", default=None)
    c.add_argument("--out", default=os.path.join(os.path.dirname(_EVAL_DIR), "..", "output", "eth3d_v2", "gt_coverage.json"))
    c.add_argument("--no-scans", action="store_true")
    c.add_argument("--allow-bad", action="store_true")
    c.set_defaults(func=cmd_coverage)

    b = sub.add_parser("build")
    b.add_argument("--scenes", nargs="*", default=None)
    b.add_argument("--cache-root", default=_default_cache_root())
    b.add_argument("--tiers", nargs="*", type=int, default=list(TIERS))
    b.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    b.add_argument("--clean-extracted", action="store_true",
                   help="映射完成后删除 extracted depth 文件；archives 与 cache 保留")
    b.set_defaults(func=cmd_build)

    v = sub.add_parser("visual")
    v.add_argument("--scenes", nargs="*", default=["pipes", "courtyard"])
    v.add_argument("--out-dir", default=os.path.join(os.path.dirname(_EVAL_DIR), "..", "output", "eth3d_v2", "gt_check"))
    v.add_argument("--frames", type=int, default=3)
    v.set_defaults(func=cmd_visual)

    k = sub.add_parser("check")
    k.add_argument("--cache-root", default=_default_cache_root())
    k.set_defaults(func=cmd_check)

    args = p.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
