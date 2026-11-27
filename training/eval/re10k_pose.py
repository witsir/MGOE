"""RE10K camera pose eval (评估方案 零样本哨兵 · test split only)。

官方口径出处 (VGGT evaluation 分支无 re10k 脚本, 至今未放出; 口径按作者在
facebookresearch/vggt#45 的答复自建):
  - split = PoseDiffusion `re10k_test_1800.txt` (实际 1832 条, 已 vendor 至
    eval/vendor/re10k_test_1800.txt); YouTube 失效导致数据源不齐属正常 (#45),
    结果 JSON 记录实际评估条数;
  - 每序列随机采 10 帧 ("randomly sampled independently for every sequence"),
    预处理与 Co3D 相同 (load_and_preprocess_images 518 crop);
  - metrics 100% 复用 vendor/test_co3d.py: se3_to_relative_pose_error
    (N×(N-1) 全 pair · closed_form_inverse_se3) + calculate_auc_np。
    GT 与预测同为 w2c (camera-from-world, OpenCV), 无 pt3d 转换。

与 co3d_pose.py 的两处刻意差异 (无官方 main() 可镜像, 按更稳的口径自定):
  1. 帧采样 RNG 逐序列独立派生 (SeedSequence([seed, crc32(seq)])), 不消耗全局
     RNG 序 —— 个别序列缺失/损坏不影响其余序列的采样, 各臂 paired 可比;
  2. 无类别维度, AUC 在全体 pair 上直接汇总 (同时落每序列误差数组供复算)。

数据: torch chunk 版 (pixelSplat 格式, 640×360 JPEG + cameras[N,18]);
cameras = 归一化内参 4 + 畸变 2 + w2c 3×4 位姿 12, 与官方 RealEstate10K txt
逐行一致 (覆盖检查已逐帧比对, 见 logs/eval_core/re10k_coverage_check.json)。

锚点判据: 官方无同码数字; 社区复现 (vggt#45, 同 metric 同随机采样) stock
AUC@30 ≈ 0.74, 论文表 85.3 不可复现属已知 gap。以 0.74±3 为软锚, 臂间比较
用同 harness 同 seed, 绝对口径偏差不影响结论。

用法 (从 training/, 单卡):
  python eval/re10k_pose.py --ckpt vggt_ckpt/vggt_1b.pt --ablation A0_ft \
      --seed 0 --out logs/eval_core/re10k_A0stock.json          # 锚点 (全量 ~1800 条)
  python eval/re10k_pose.py --ckpt vggt_ckpt/vggt_1b.pt --ablation A0_ft \
      --seed 0 --limit 50                                        # 冒烟
"""

import argparse
import io
import json
import os
import sys
import tempfile
import zlib
from collections import defaultdict

import numpy as np
import torch

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _EVAL_DIR)
sys.path.insert(0, os.path.join(_EVAL_DIR, "vendor"))

from runner import load_for_eval  # noqa: E402  (先于 vendor import: 负责 repo sys.path)
from vendor.test_co3d import (  # noqa: E402
    calculate_auc_np,
    se3_to_relative_pose_error,
    set_random_seeds,
)

from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

_DATA_ROOT = os.environ.get("OCCAM_DATA_ROOT", os.path.expanduser("~/data/datasets/OCCAM"))
DEFAULT_RE10K_DIR = f"{_DATA_ROOT}/re10k/torch/test"
DEFAULT_SPLIT = os.path.join(_EVAL_DIR, "vendor", "re10k_test_1800.txt")


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--ckpt", required=True, help="checkpoint 路径 (相对 training/ 或绝对)"
    )
    p.add_argument(
        "--ablation", required=True, help="ablation config 名 (A0_ft/A1/A2/A3/...)"
    )
    p.add_argument("--config", default="default", help="hydra 主 config")
    p.add_argument(
        "--overrides", nargs="*", default=[], help="额外 hydra dotlist override"
    )
    p.add_argument(
        "--re10k-dir",
        default=DEFAULT_RE10K_DIR,
        help="torch chunk 版 test split 目录 (含 index.json)",
    )
    p.add_argument(
        "--split-file",
        default=DEFAULT_SPLIT,
        help="序列名清单 (默认 vendor 的 PoseDiffusion re10k_test_1800.txt)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--limit", type=int, default=None, help="只评前 N 条 (排序后取前缀, 冒烟用)"
    )
    p.add_argument("--num-frames", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--occlusion-coverage", type=float, default=0.0,
                   help="确定性遮挡档 (0=clean, 复用已有 clean 结果; 0.1/0.3/0.5 为 stress 档)")
    p.add_argument("--out", default=None, help="结果 JSON 输出路径")
    return p.parse_args()


def sample_frame_ids(seed, seq_name, n_total, num_frames):
    """逐序列独立 RNG (与遍历顺序/其他序列存在性解耦, 各臂同 seed 同采样)。"""
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, zlib.crc32(seq_name.encode())])
    )
    return rng.choice(n_total, num_frames, replace=False)


def process_sequence(model, record, ids, device, dtype, tmp_dir):
    """单序列: 解 JPEG → 官方预处理 → forward → vendor 相对位姿误差。"""
    image_paths = []
    for j, i in enumerate(ids):
        path = os.path.join(tmp_dir, f"{j:03d}.jpg")
        with open(path, "wb") as f:
            f.write(record["images"][i].numpy().tobytes())
        image_paths.append(path)

    # cameras[i] = [fx fy cx cy k1 k2 | w2c 3x4 row-major] (与官方 txt 一致)
    gt_extri = record["cameras"].numpy()[ids, 6:].reshape(-1, 3, 4).astype(np.float64)

    images = load_and_preprocess_images(image_paths).to(device)

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype):
            predictions = model(images)
    with torch.cuda.amp.autocast(dtype=torch.float64):
        extrinsic, _ = pose_encoding_to_extri_intri(
            predictions["pose_enc"], images.shape[-2:]
        )
        pred_extrinsic = extrinsic[0]

        gt_extrinsic = torch.from_numpy(gt_extri).to(device)
        add_row = torch.tensor([0, 0, 0, 1], device=device).expand(
            pred_extrinsic.size(0), 1, 4
        )
        pred_se3 = torch.cat((pred_extrinsic, add_row), dim=1)
        gt_se3 = torch.cat((gt_extrinsic, add_row), dim=1)

        rel_rangle_deg, rel_tangle_deg = se3_to_relative_pose_error(
            pred_se3, gt_se3, len(ids)
        )
    return rel_rangle_deg.cpu().numpy(), rel_tangle_deg.cpu().numpy()


def main():
    args = parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        else torch.float16
    )

    model, _cfg, passes_mask = load_for_eval(
        args.ckpt, args.ablation, args.config, args.overrides, device,
        coverage=args.occlusion_coverage, base_seed=args.seed,
    )

    set_random_seeds(args.seed)  # 帧采样另有逐序列 RNG; 这里只为 torch 侧确定性

    with open(args.split_file) as f:
        split = sorted(l.strip() for l in f if l.strip())
    with open(os.path.join(args.re10k_dir, "index.json")) as f:
        index = json.load(f)

    available = [s for s in split if s in index]
    missing = [s for s in split if s not in index]
    print(
        f"[re10k] split={len(split)} available={len(available)} "
        f"missing={len(missing)} (YouTube 失效属正常, 见 vggt#45)"
    )
    if args.limit:
        available = available[: args.limit]

    # 按 chunk 分组装载 (每 chunk ~106MB, 只读一次); 序列内评估顺序与采样无关
    by_chunk = defaultdict(list)
    for s in available:
        by_chunk[index[s]].append(s)

    per_sequence = {}
    skipped = []
    rError, tError = [], []
    n_done = 0
    with tempfile.TemporaryDirectory() as tmp_dir:
        for chunk in sorted(by_chunk):
            data = torch.load(
                os.path.join(args.re10k_dir, chunk), weights_only=False
            )
            recs = {r["key"]: r for r in data}
            for seq in sorted(by_chunk[chunk]):
                record = recs.get(seq)
                if record is None or len(record["images"]) < args.num_frames:
                    skipped.append(seq)
                    continue
                ids = sample_frame_ids(
                    args.seed, seq, len(record["images"]), args.num_frames
                )
                # paired 单元索引由序列名派生 (同 sample_frame_ids 的 crc32 惯例): 遍历顺序按
                # chunk 分组、且有 skip 路径, 用遍历序号会让各臂/各子集跑拿到错位的 mask。
                model.set_sample_idx(zlib.crc32(seq.encode()) % (2**31))
                try:
                    seq_r, seq_t = process_sequence(
                        model, record, ids, device, dtype, tmp_dir
                    )
                except Exception as e:  # 单序列失败不拖垮全局, 记录后继续
                    print(f"[re10k] {seq} FAILED: {e}")
                    skipped.append(seq)
                    continue
                rError.extend(seq_r)
                tError.extend(seq_t)
                per_sequence[seq] = {
                    "rError": seq_r.tolist(),
                    "tError": seq_t.tolist(),
                }
                n_done += 1
                if n_done % 50 == 0:
                    r_np, t_np = np.array(rError), np.array(tError)
                    print(
                        f"[re10k] {n_done}/{len(available)} seqs | "
                        f"running AUC@30={calculate_auc_np(r_np, t_np, 30)[0]:.4f}",
                        flush=True,
                    )

    assert rError, "没有任何序列产出结果 — 检查 --re10k-dir / --split-file"
    rError, tError = np.array(rError), np.array(tError)
    summary = {
        f"Auc_{t}": float(calculate_auc_np(rError, tError, t)[0])
        for t in (30, 15, 5, 3)
    }
    print("=" * 60)
    print(
        f"[re10k] {n_done} sequences ({len(rError)} pairs), skipped={len(skipped)}"
    )
    print(
        f"AUC: {summary['Auc_30']:.4f} (AUC@30), {summary['Auc_15']:.4f} (AUC@15), "
        f"{summary['Auc_5']:.4f} (AUC@5), {summary['Auc_3']:.4f} (AUC@3)"
    )

    if args.out:
        out = {
            "benchmark": "re10k_pose",
            "ckpt": args.ckpt,
            "ablation": args.ablation,
            "passes_mask": passes_mask,
            "seed": args.seed,
            "num_frames": args.num_frames,
            "limit": args.limit,
            "split_total": len(split),
            "missing_from_index": len(missing),
            "num_evaluated": n_done,
            "skipped": skipped,
            "occlusion": model.occlusion_meta(),
            "summary": summary,
            "per_sequence": per_sequence,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f)
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
