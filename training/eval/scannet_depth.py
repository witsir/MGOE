"""ScanNet 室内 multi-view depth eval (评估方案 · zero-shot, test split only)。

口径出处 (官方无脚本, DUSt3R/rmvd 生态亦无下载好的 tuple 清单 —— 数据侧 ScanNet
provenance README 明记「每场景取哪些帧 / 每 sample 几视图尚未 pin, 参照系 rmvd/DUSt3R
用 640×480、keyview+前3后4 源视图」)。故按 RE10K 同款「self-built + our re-evaluation」
范式自建 (评估方案 已授权论文表标 our re-eval), 选帧几何参照 DUSt3R:

  - 每 scene 丢非有限 pose 帧 (ScanNet 跟踪丢失帧 -inf 标记), 逐 scene 独立 RNG
    (SeedSequence([seed, crc32(scene)]), 各臂 paired 可比) 取 K 个 clip;
  - 每 clip = N=8 视图 (keyview + 前 3 后 4), 帧间 stride=S 保基线/重叠, 整段喂 VGGT;
  - depth 指标只评 keyview (multi-view depth 语义: 给 N context 估 reference view 深度),
    **per-image median-scale 对齐** (median(gt)/median(pred) on keyview valid px, 即 rmvd
    默认对齐口径) 后算 AbsRel 与 δ<1.25, 全 keyview 求均值。

帧数分档 (--clip-mode nested, 静态评测 4 / 10 / 24 档): keyview 锚点仍按上面的 RNG 逐 scene 抽取 (各档共用);
候选上下文是 keyview 前后 stride 间隔的 pool_size−1 帧 (默认 24 档: 前 12 后 11, 约 460 帧跨度), N 帧档取
keyview + 候选的嵌套排列前 N−1 帧 (view_tiers, 4 ⊂ 10 ⊂ 24), 按时间排序后整段喂入; 锚点要求整个候选窗口在界内,
所以 nested 与旧 8 帧 clip (legacy) 的 keyview 集合不同, 两者不连成一条曲线。

分辨率: ScanNet 640×480 经 load_and_preprocess (mode=crop) → 518×392 (宽 518, 高 392<518
不裁剪, 纯 aspect-ratio resize); pred depth F.interpolate 回 480×640 与 GT 逐像素比。
color 相机 (fx1170@1296) 与 depth 相机 (fx570@640) 归一化内参近乎一致 (both ~59° FoV,
principal 居中), colorToDepthExtrinsics 偏移 ~4cm/2° 忽略 (各臂同等, 记为 our re-eval 口径)。

锚点判据: 官方无同码数字。ScanNet 室内在 VGGT 舒适区, stock 期望 AbsRel < ~0.08 /
δ<1.25 > ~0.90 (软锚, 落此区间即视为管线正确); 臂间比较用同 harness 同 seed, 绝对口径
偏差不影响结论。

用法 (从 training/, 单卡):
  python eval/scannet_depth.py --ckpt vggt_ckpt/vggt_1b.pt --ablation A0_ft --seed 0 \
      --out logs/eval_core/scannet_A0stock.json                 # 锚点 (全 100 scene)
  python eval/scannet_depth.py --ckpt vggt_ckpt/vggt_1b.pt --ablation A0_ft --seed 0 \
      --limit 5                                                  # 冒烟
"""

import argparse
import json
import os
import sys
import tempfile
import zlib

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _EVAL_DIR)
sys.path.insert(0, os.path.join(_EVAL_DIR, "vendor"))

from runner import load_for_eval  # noqa: E402  (先于 vendor: 负责 repo sys.path)
from vendor.scannet_sensordata import SensorData  # noqa: E402
from view_tiers import nested_subset  # noqa: E402

from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402

_DATA_ROOT = os.environ.get("OCCAM_DATA_ROOT", os.path.expanduser("~/data/datasets/OCCAM"))
DEFAULT_SCANNET_DIR = f"{_DATA_ROOT}/scannet/scans_test"


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ckpt", required=True)
    p.add_argument("--ablation", required=True)
    p.add_argument("--config", default="default")
    p.add_argument("--overrides", nargs="*", default=[])
    p.add_argument("--scannet-dir", default=DEFAULT_SCANNET_DIR)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="只评前 N scene (冒烟)")
    p.add_argument("--clips-per-scene", type=int, default=8, help="每 scene 采样 clip 数")
    p.add_argument("--num-views", type=int, default=8, help="每 clip 视图数 (legacy: keyview+前3后4; nested: 帧数档 N)")
    p.add_argument("--clip-mode", choices=["legacy", "nested"], default="legacy",
                   help="legacy: 旧 8 帧连续 clip; nested: 帧数分档的嵌套 clip (见文件说明)")
    p.add_argument("--pool-size", type=int, default=24, help="nested: 最高档帧数 (候选上下文 = pool_size − 1 帧)")
    p.add_argument("--view-seed", type=int, default=0, help="nested: 上下文嵌套抽样的 seed")
    p.add_argument("--keyview-idx", type=int, default=3, help="keyview 在 clip 内局部索引")
    p.add_argument("--stride", type=int, default=20, help="clip 内帧间隔 (保基线/重叠)")
    p.add_argument("--max-depth", type=float, default=10.0, help="GT 有效深度上限 (米)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    return p.parse_args()


def sample_clips(seed, scene, finite_ids, n_clips, n_views, key_idx, stride):
    """逐 scene 独立 RNG 采 clip; 每 clip 是 finite_ids 上以 anchor 为 keyview、
    stride 间隔的 n_views 连续帧 (确保整窗 pose 有限)。返回 [(global_frame_ids, key_local), ...]。"""
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(scene.encode())]))
    span = stride * (n_views - 1)
    if len(finite_ids) <= span:
        return []
    # anchor(keyview)在 finite_ids 中的可行位置: 保证前 key_idx*stride、后 (n_views-1-key_idx)*stride 都在界内
    lo = key_idx * stride
    hi = len(finite_ids) - 1 - (n_views - 1 - key_idx) * stride
    if hi <= lo:
        return []
    anchors = rng.choice(np.arange(lo, hi), size=min(n_clips, hi - lo), replace=False)
    clips = []
    for a in sorted(anchors):
        local = [a + (v - key_idx) * stride for v in range(n_views)]
        clips.append(([int(finite_ids[i]) for i in local], key_idx))
    return clips


def sample_nested_clips(seed, view_seed, scene, finite_ids, n_clips, num_views, pool_size, stride):
    """帧数分档的嵌套 clip: keyview 锚点只由 (seed, scene) 与候选窗口决定 (各档相同), 候选上下文是前
    (pool_size−1)//2+1 个、后 (pool_size−1)//2 个 stride 间隔帧; N 帧档取 keyview + 候选嵌套排列的前 N−1 帧。"""
    assert 2 <= num_views <= pool_size, f"num_views {num_views} 须在 [2, pool_size={pool_size}]"
    n_ctx = pool_size - 1
    before, after = n_ctx - n_ctx // 2, n_ctx // 2
    offsets = [k for k in range(-before, after + 1) if k != 0]  # 以 stride 为单位
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(scene.encode())]))
    lo, hi = before * stride, len(finite_ids) - 1 - after * stride
    if hi <= lo:
        return []
    anchors = rng.choice(np.arange(lo, hi), size=min(n_clips, hi - lo), replace=False)
    clips = []
    for a in sorted(anchors):
        ctx = [offsets[i] for i in nested_subset(len(offsets), num_views - 1, view_seed, f"{scene}/{int(a)}")]
        local = sorted([0] + ctx)
        clips.append(([int(finite_ids[a + k * stride]) for k in local], local.index(0)))
    return clips


def eval_clip(model, sd, frame_ids, key_local, device, dtype, tmp_dir, max_depth):
    """一个 clip: 写 jpg → 预处理 → forward → keyview per-image median-align → (absrel, delta, n)。"""
    paths = []
    for j, fi in enumerate(frame_ids):
        rgb = sd.color(fi)
        path = os.path.join(tmp_dir, f"{j:03d}.jpg")
        cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        paths.append(path)
    images = load_and_preprocess_images(paths).to(device)  # [S,3,Hp,Wp]

    with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
        predictions = model(images)
    pred = predictions["depth"][0, key_local].squeeze(-1).float()  # [Hp,Wp]

    gt = torch.from_numpy(sd.depth(frame_ids[key_local])).to(device)  # [480,640] 米
    pred_up = F.interpolate(
        pred[None, None], size=tuple(gt.shape), mode="bilinear", align_corners=False
    )[0, 0]

    valid = (gt > 0) & (gt <= max_depth) & torch.isfinite(pred_up) & (pred_up > 0)
    if valid.sum() < 100:
        return None
    g, pr = gt[valid], pred_up[valid]
    scale = torch.median(g) / torch.median(pr).clamp(min=1e-6)
    pr = pr * scale
    absrel = (torch.abs(pr - g) / g).mean().item()
    ratio = torch.maximum(pr / g, g / pr)
    delta = (ratio < 1.25).float().mean().item()
    return absrel, delta, int(valid.sum().item())


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        else torch.float16
    )
    model, _cfg, passes_mask = load_for_eval(
        args.ckpt, args.ablation, args.config, args.overrides, device
    )

    scenes = sorted(
        d for d in os.listdir(args.scannet_dir)
        if os.path.exists(os.path.join(args.scannet_dir, d, f"{d}.sens"))
    )
    if args.limit:
        scenes = scenes[: args.limit]
    print(f"[scannet] {len(scenes)} scenes")

    per_scene = {}
    all_absrel, all_delta = [], []
    n_clips_done = 0
    with tempfile.TemporaryDirectory() as tmp_dir:
        for k, scene in enumerate(scenes):
            path = os.path.join(args.scannet_dir, scene, f"{scene}.sens")
            sd = SensorData(path)
            finite_ids = [i for i in range(len(sd)) if np.isfinite(sd.pose(i)).all()]
            if args.clip_mode == "nested":
                clips = sample_nested_clips(args.seed, args.view_seed, scene, finite_ids, args.clips_per_scene,
                                            args.num_views, args.pool_size, args.stride)
            else:
                clips = sample_clips(
                    args.seed, scene, finite_ids, args.clips_per_scene,
                    args.num_views, args.keyview_idx, args.stride,
                )
            s_absrel, s_delta = [], []
            for frame_ids, key_local in clips:
                r = eval_clip(
                    model, sd, frame_ids, key_local, device, dtype, tmp_dir, args.max_depth
                )
                if r is None:
                    continue
                absrel, delta, _ = r
                s_absrel.append(absrel)
                s_delta.append(delta)
                all_absrel.append(absrel)
                all_delta.append(delta)
                n_clips_done += 1
            sd.close()
            per_scene[scene] = {"absrel": s_absrel, "delta_1.25": s_delta, "n_clips": len(s_absrel)}
            if (k + 1) % 10 == 0 and all_absrel:
                print(
                    f"[scannet] {k + 1}/{len(scenes)} scenes | {n_clips_done} clips | "
                    f"running AbsRel={np.mean(all_absrel):.4f} δ<1.25={np.mean(all_delta):.4f}",
                    flush=True,
                )

    assert all_absrel, "没有任何 clip 产出结果 — 检查 --scannet-dir / 采样参数"
    summary = {
        "AbsRel": float(np.mean(all_absrel)),
        "delta_1.25": float(np.mean(all_delta)),
        "num_clips": n_clips_done,
        "num_scenes": len(scenes),
    }
    print("=" * 60)
    print(
        f"[scannet] {len(scenes)} scenes, {n_clips_done} clips | "
        f"AbsRel={summary['AbsRel']:.4f}  δ<1.25={summary['delta_1.25']:.4f}"
    )
    if args.out:
        out = {
            "benchmark": "scannet_depth",
            "ckpt": args.ckpt,
            "ablation": args.ablation,
            "passes_mask": passes_mask,
            "seed": args.seed,
            "clips_per_scene": args.clips_per_scene,
            "num_views": args.num_views,
            "keyview_idx": args.keyview_idx,
            "clip_mode": args.clip_mode,
            "pool_size": args.pool_size,
            "view_seed": args.view_seed,
            "stride": args.stride,
            "max_depth": args.max_depth,
            "summary": summary,
            "per_scene": per_scene,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f)
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
