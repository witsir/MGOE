"""ETH3D High-Resolution Multi-View 官方数据读取与相机模型。

本模块只做数据读取、坐标变换与官方 GT 采样，不做任何近似 occlusion reasoning。
GT 来源（全部为 ETH3D 官方发布物，训练集 13 scenes）：
  - <data_root>/<scene>/dslr_scan_eval/scan*.ply + scan_alignment.mlp
    官方 eval laser GT（已剔除 outlier 与 ≤1 视图观测点）；MLP 的 MLMatrix44 是
    scan local → global 的 4x4 变换，必须逐个 scan 应用（旧实现只拼接 local 坐标）。
  - <official_root>/ground_truth_depth/dslr_images/<image>
    官方渲染 GT depth，float32、row-major、inf 表示无效；对应 original (distorted)
    图像，已考虑 occlusion mesh 与 image masks。
  - <data_root>/<scene>/masks_for_images/dslr_images/<stem>.png
    官方 image mask：0 = no mask（保留），1 = kObs（保留），2 = kEvalObs（排除）。
    旧实现把 mask != 0 当有效，与官方 GroundTruthCreator 的 mask != kEvalObs 不符。
  - <data_root>/<scene>/dslr_calibration_undistorted/{cameras,images}.txt
    模型输入所用的 undistorted PINHOLE 标定（corner-origin 像素约定）。
  - <official_root>/dslr_calibration_jpg/{cameras,images}.txt
    THIN_PRISM_FISHEYE 原始标定，用于把 undistorted pixel 精确映射回 distorted pixel。

相机模型来自 ETH3D/camera-model-implementations（commit d1bb0163）：
  θ = atan(r), x' = θ/r·x, y' = θ/r·y
  radial = k1 r'^2 + k2 r'^4 + k3 r'^6 + k4 r'^8
  dx = 2 p1 x'y' + p2 (r'^2 + 2x'^2) + sx1 r'^2
  dy = 2 p2 x'y' + p1 (r'^2 + 2y'^2) + sy1 r'^2
  u = fx (x'(1+radial)+dx) + cx
官方实现用「(0,0) = 左上像素中心」约定；benchmark 标定用「(0,0) = 左上角」，
转换方式是 cx,cy 各减 0.5。本模块内部统一用 benchmark 标定约定（corner-origin
连续坐标），在映射到像素数组下标时才做 0.5 转换，避免混淆。

VGGT 的 `depth_to_cam_coords_points` 用像素下标 u,v 直接乘除，等价于
「(0,0) = 左上像素中心」约定。因此给 GT point map 的 model-grid intrinsics
用 cx*sx - 0.5（crop 时再减 crop_top），与 pred intri 的 W/2, H/2 同一约定。
"""

import glob
import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from plyfile import PlyData

SCENES = [
    "courtyard", "delivery_area", "electro", "facade", "kicker", "meadow",
    "office", "pipes", "playground", "relief", "relief_2", "terrace", "terrains",
]
DATA_ROOT = os.environ.get("OCCAM_DATA_ROOT", os.path.expanduser("~/data/datasets/OCCAM"))
ETH3D_ROOT = os.path.join(DATA_ROOT, "eth3d")
OFFICIAL_ROOT = os.environ.get(
    "OCCAM_ETH3D_OFFICIAL_ROOT", os.path.join(DATA_ROOT, "eth3d_official")
)
TARGET_SIZE = 518
MODEL_STRIDE = 14
# 官方 camera-model-implementations 的 radius cutoff 上限；超过时标记不可投影。
FISHEYE_MAX_RADIUS = 7.0


# ---------------------------------------------------------------------------
# COLMAP calibration


def qvec2rotmat(q):
    """COLMAP Hamilton 四元数 (w,x,y,z) → 3×3 旋转 (world-to-cam)。"""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def read_cameras(path):
    """cameras.txt → {cam_id: dict(model, W, H, params)}；params 为原始参数顺序。"""
    cams = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            t = line.split()
            cams[int(t[0])] = dict(
                model=t[1], W=int(t[2]), H=int(t[3]), params=np.array(list(map(float, t[4:])), np.float64)
            )
    return cams


def read_images(path):
    """images.txt → [dict(name, qvec, tvec, cam_id)]；跳过每图第二行 POINTS2D。"""
    out = []
    with open(path) as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    for i in range(0, len(lines), 2):
        t = lines[i].split()
        if len(t) < 10:
            continue
        out.append(dict(
            name=t[9], qvec=np.array(list(map(float, t[1:5]))),
            tvec=np.array(list(map(float, t[5:8]))), cam_id=int(t[8]),
        ))
    return out


def camera_center(qvec, tvec):
    """相机中心 C = -Rᵀt（world 系）。"""
    R = qvec2rotmat(qvec)
    return -R.T @ np.asarray(tvec, np.float64)


def extri_from_record(rec):
    """COLMAP record → 3×4 [R|t] (world-to-camera, OpenCV 约定)。"""
    return np.concatenate([qvec2rotmat(rec["qvec"]), np.asarray(rec["tvec"], np.float64)[:, None]], 1)


# ---------------------------------------------------------------------------
# MeshLab project / laser scans


def parse_mlp(path):
    """读取 MeshLab project：返回 [{filename, label, M(4x4)}]，M 为 local→global。"""
    root = ET.parse(path).getroot()
    out = []
    for mesh in root.findall(".//MLMesh"):
        fn = mesh.attrib.get("filename")
        if not fn:
            raise ValueError(f"{path}: MLMesh without filename")
        node = mesh.find("MLMatrix44")
        if node is None or not node.text:
            raise ValueError(f"{path}: MLMesh {fn} without MLMatrix44")
        vals = [float(x) for x in node.text.split()]
        if len(vals) != 16:
            raise ValueError(f"{path}: MLMatrix44 for {fn} has {len(vals)} values")
        out.append(dict(filename=fn, label=mesh.attrib.get("label", ""), M=np.array(vals, np.float64).reshape(4, 4)))
    if not out:
        raise ValueError(f"{path}: no MLMesh entries")
    return out


def load_eval_scans(scene_dir):
    """加载官方 eval scans，并逐个应用 scan_alignment.mlp 的 local→global 变换。

    返回 (points[N,3] float64, per_scan, mlp_path)。MLP 不存在时直接报错，
    不使用「拼接 local 坐标」的旧近似。
    """
    scan_dir = os.path.join(scene_dir, "dslr_scan_eval")
    mlp_path = os.path.join(scan_dir, "scan_alignment.mlp")
    if not os.path.exists(mlp_path):
        raise FileNotFoundError(f"missing official scan_alignment.mlp: {mlp_path}")
    infos = parse_mlp(mlp_path)
    chunks, per_scan = [], []
    for info in infos:
        fp = info["filename"] if os.path.isabs(info["filename"]) else os.path.join(scan_dir, info["filename"])
        v = PlyData.read(fp)["vertex"]
        p = np.stack([np.asarray(v[k], np.float64) for k in ("x", "y", "z")], 1)
        M = info["M"]
        ph = np.concatenate([p, np.ones((len(p), 1), np.float64)], 1)
        pg = (M @ ph.T).T[:, :3]
        chunks.append(pg)
        per_scan.append(dict(
            file=os.path.basename(fp), label=info["label"], n_points=int(len(p)),
            M=M.tolist(), bbox_min=p.min(0).tolist() if len(p) else None,
            bbox_max=p.max(0).tolist() if len(p) else None,
        ))
    pts = np.concatenate(chunks, 0) if chunks else np.empty((0, 3), np.float64)
    return pts, per_scan, mlp_path


# ---------------------------------------------------------------------------
# Official depth / masks


def official_depth_path(scene, image_name):
    return os.path.join(OFFICIAL_ROOT, "extracted", scene, "ground_truth_depth", "dslr_images", image_name)


def read_official_depth(path, width, height):
    """官方 depth：float32 row-major，inf = 无效。"""
    a = np.fromfile(path, dtype=np.float32)
    if a.size != width * height:
        raise ValueError(f"{path}: {a.size} floats, expected {width}x{height}={width * height}")
    return a.reshape(height, width)


def image_mask_path(scene_dir, image_name):
    """官方 image mask 路径；<stem>.png 与 distorted image 同名。"""
    stem = os.path.splitext(os.path.basename(image_name))[0]
    return os.path.join(scene_dir, "masks_for_images", "dslr_images", stem + ".png")


def read_mask(path, width, height):
    """读取官方 mask；返回 uint8 [H,W]，缺失返回 None（调用方记录覆盖情况）。"""
    if not os.path.exists(path):
        return None
    m = np.asarray(Image.open(path))
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != (height, width):
        raise ValueError(f"{path}: mask {m.shape}, expected {(height, width)}")
    if m.dtype != np.uint8:
        m = m.astype(np.uint8)
    vals = np.unique(m)
    if not np.all(np.isin(vals, (0, 1, 2))):
        raise ValueError(f"{path}: unexpected mask values {vals}")
    return m


# ---------------------------------------------------------------------------
# Camera model and pixel grids


def thin_prism_fisheye(x, y, params):
    """官方 THIN_PRISM_FISHEYE 投影（normalized z=1 → distorted normalized）。

    params = [k1, k2, p1, p2, k3, k4, sx1, sy1]。
    x,y 可为 numpy array；返回 (x_d, y_d, in_cutoff)。
    """
    k1, k2, p1, p2, k3, k4, sx1, sy1 = np.asarray(params, np.float64)
    r = np.sqrt(x * x + y * y)
    theta = np.arctan2(r, 1.0)
    scale = np.where(r > 1e-12, theta / np.maximum(r, 1e-12), 1.0)
    xd, yd = scale * x, scale * y
    x2, y2, xy = xd * xd, yd * yd, xd * yd
    r2 = x2 + y2
    r4, r6, r8 = r2 * r2, r2 ** 3, r2 ** 4
    radial = k1 * r2 + k2 * r4 + k3 * r6 + k4 * r8
    dx = 2 * p1 * xy + p2 * (r2 + 2 * x2) + sx1 * r2
    dy = 2 * p2 * xy + p1 * (r2 + 2 * y2) + sy1 * r2
    return xd + radial * xd + dx, yd + radial * yd + dy, r <= FISHEYE_MAX_RADIUS


def project_undistorted_pixels(u_idx, v_idx, cam_u, cam_d):
    """undistorted 像素下标 → distorted 连续像素下标。

    输入/输出均为 benchmark 标定约定（像素中心在下标 +0.5）；输出是 camera-model
    像素下标坐标（像素中心在整数），可直接 round 后采样 distorted 数组。
    """
    if cam_u["model"] != "PINHOLE":
        raise ValueError(f"undistorted camera must be PINHOLE, got {cam_u['model']}")
    if cam_d["model"] != "THIN_PRISM_FISHEYE":
        raise ValueError(f"distorted camera must be THIN_PRISM_FISHEYE, got {cam_d['model']}")
    fx_u, fy_u, cx_u, cy_u = cam_u["params"][:4]
    fx_d, fy_d, cx_d, cy_d = cam_d["params"][:4]
    dist = cam_d["params"][4:12]
    # corner-origin continuous coordinates
    u = np.asarray(u_idx, np.float64) + 0.5
    v = np.asarray(v_idx, np.float64) + 0.5
    x = (u - cx_u) / fx_u
    y = (v - cy_u) / fy_u
    xd, yd, ok = thin_prism_fisheye(x, y, dist)
    # camera-model pixel indices: (0,0) at center of top-left pixel → subtract 0.5 from calibration
    return fx_d * xd + (cx_d - 0.5), fy_d * yd + (cy_d - 0.5), ok


def preprocess_geometry(orig_w, orig_h, target=TARGET_SIZE, stride=MODEL_STRIDE, mode="crop"):
    """复刻 VGGT `load_and_preprocess_images(mode="crop"|"pad")` 的几何。

    返回 dict: resized_w, resized_h, crop_top, model_w, model_h, sx, sy, mode。
    sx/sy 是 resized/original 的缩放；crop_top 是 resized 像素。
    """
    if mode == "pad":
        if orig_w >= orig_h:
            rw = target
            rh = int(round(orig_h * (rw / orig_w) / stride) * stride)
        else:
            rh = target
            rw = int(round(orig_w * (rh / orig_h) / stride) * stride)
        return dict(resized_w=rw, resized_h=rh, crop_top=0, model_w=rw, model_h=rh,
                    sx=rw / orig_w, sy=rh / orig_h, mode=mode)
    if mode != "crop":
        raise ValueError(mode)
    rw = target
    rh = int(round(orig_h * (rw / orig_w) / stride) * stride)
    crop_top = 0
    mh = rh
    if rh > target:
        crop_top = (rh - target) // 2
        mh = target
    return dict(resized_w=rw, resized_h=rh, crop_top=crop_top, model_w=rw, model_h=mh,
                sx=rw / orig_w, sy=rh / orig_h, mode=mode)


def model_intrinsics(cam_u, geom):
    """GT model-grid intrinsics（VGGT 约定：像素下标直接参与投影）。

    由 corner-origin 标定推得：u_resized_pixel_index = sx*(fx x/z + cx) - 0.5，
    crop 后再减 crop_top。
    """
    fx, fy, cx, cy = cam_u["params"][:4]
    return np.array([
        [fx * geom["sx"], 0.0, cx * geom["sx"] - 0.5],
        [0.0, fy * geom["sy"], cy * geom["sy"] - 0.5 - geom["crop_top"]],
        [0.0, 0.0, 1.0],
    ], np.float64)


def model_pixels_to_distorted(geom, cam_u, cam_d):
    """model-grid 全部像素下标 → distorted 连续像素下标 + 有效布尔。"""
    u, v = np.meshgrid(np.arange(geom["model_w"], dtype=np.float64),
                       np.arange(geom["model_h"], dtype=np.float64))
    # model pixel index → original undistorted pixel index
    u_o = (u + 0.5) / geom["sx"] - 0.5
    v_o = (v + 0.5 + geom["crop_top"]) / geom["sy"] - 0.5
    xd, yd, ok = project_undistorted_pixels(u_o, v_o, cam_u, cam_d)
    return xd, yd, ok


def sample_nearest(arr, x, y, fill):
    """最近邻采样；x,y 为连续像素下标（中心在整数），越界填 fill。"""
    h, w = arr.shape
    xi = np.floor(x + 0.5).astype(np.int64)
    yi = np.floor(y + 0.5).astype(np.int64)
    inb = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    out = np.full(x.shape, fill, dtype=arr.dtype)
    out[inb] = arr[yi[inb], xi[inb]]
    return out, inb


def gt_depth_mask_at_model(scene_dir, scene, image_name, cam_u, cam_d, geom):
    """官方 depth + mask 映射到 model grid。

    返回 dict(depth float32 [Hm,Wm], mask uint8, valid bool, stats)。
    valid = (mask != 2) & depth finite & 映射在 distorted image 内。
    """
    depth = read_official_depth(official_depth_path(scene, image_name), cam_d["W"], cam_d["H"])
    xd, yd, ok = model_pixels_to_distorted(geom, cam_u, cam_d)
    depth_m, inb = sample_nearest(depth, xd, yd, np.float32(np.inf))
    mask_path = image_mask_path(scene_dir, image_name)
    mask = read_mask(mask_path, cam_d["W"], cam_d["H"])
    if mask is None:
        mask_m = np.zeros(depth_m.shape, np.uint8)
    else:
        mask_m, _ = sample_nearest(mask, xd, yd, np.uint8(2))
    mask_valid = ok & inb & (mask_m != 2)
    valid = mask_valid & np.isfinite(depth_m)
    stats = dict(
        mask_available=mask is not None,
        mask_valid_frac=float(mask_valid.mean()),
        depth_valid_frac=float(np.isfinite(depth_m).mean()),
        joint_valid_frac=float(valid.mean()),
        oob_frac=float((~inb).mean()),
        cutoff_fail_frac=float((~ok).mean()),
    )
    return dict(depth=depth_m, mask=mask_m, mask_valid=mask_valid, valid=valid, stats=stats)


# ---------------------------------------------------------------------------
# Cache identity


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def umeyama(src, dst):
    """Sim(3): dst ≈ s·R·src + t；标准 Umeyama（含反射修正）。"""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    cov = dc.T @ sc / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (sc ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s)
    t = mu_d - s * R @ mu_s
    return s, R, t


def frame_manifest(scene, images, num_views, view_seed):
    """与训练/评估统一的嵌套选帧（scene 为 key，保证 4⊂10⊂24 且与臂无关）。"""
    from view_tiers import nested_subset
    if num_views is None or num_views >= len(images):
        return list(range(len(images)))
    return nested_subset(len(images), num_views, view_seed, scene)


def preprocess_meta(geom):
    return {k: geom[k] for k in ("resized_w", "resized_h", "crop_top", "model_w", "model_h", "sx", "sy", "mode")}
