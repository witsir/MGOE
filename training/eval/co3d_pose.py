"""Co3Dv2 camera pose eval (评估方案 核心指标 · 逐格对齐 VGGT 原表)。

评估逻辑 100% 复用 vendor/test_co3d.py (官方 evaluation 分支, commit 4b8be14):
metrics (RRA/RTA/AUC · N×(N-1) 全 pair · closed_form_inverse_se3)、pt3d→OpenCV 转换、
每序列随机采 10 帧、518 center-crop 全部走官方函数。本文件只做三件事:
  1. 模型加载换成 OCCAM 的 hydra ablation 路径 (runner.load_for_eval, clean 口径见 runner docstring);
  2. 主循环逐行镜像 vendor main() —— **RNG 消耗顺序不可加不可减** (set_random_seeds 后
     每类先 random.sample (fast_eval) 再逐序列 np.random.choice), 否则同 seed 采样漂移,
     与官方锚点数字失去可比性;
  3. 结果落 JSON (含逐 pair 误差数组 —— 各臂同 seed 同采样, 支持 paired 比较)。

锚点判据 (先 stock 后 OCCAM, 不过锚不跑臂):
  stock vggt_1b.pt + --fast-eval --seed 0 → AUC@30≈89.98 / AUC@15≈83.89 (官方 README 同码同参数字);
  full eval → Mean AUC@30≈89.5 (官方复现) / 88.2 (论文表, 实现差异略低)。

用法 (从 training/ 目录, 单卡):
  python eval/co3d_pose.py --ckpt vggt_ckpt/vggt_1b.pt --ablation A0_ft \
      --fast-eval --seed 0 --out logs/eval_core/co3d_A0stock_fast.json   # 锚点
  python eval/co3d_pose.py --ckpt logs/A3_p2/ckpts/checkpoint_final_ep10.pt \
      --ablation A3 --seed 0 --out logs/eval_core/co3d_A3_p2.json
"""

import argparse
import gzip
import json
import os
import random
import sys

import numpy as np
import torch

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _EVAL_DIR)
sys.path.insert(0, os.path.join(_EVAL_DIR, "vendor"))

from runner import load_for_eval  # noqa: E402  (先于 vendor import: 负责 repo sys.path)
from vendor.test_co3d import (  # noqa: E402
    calculate_auc_np,
    process_sequence,
    set_random_seeds,
)

# 与 vendor/test_co3d.py main() 内联列表逐字一致 (41 类, 勿改动顺序 — 影响 RNG 消耗序)
SEEN_CATEGORIES = [
    "apple",
    "backpack",
    "banana",
    "baseballbat",
    "baseballglove",
    "bench",
    "bicycle",
    "bottle",
    "bowl",
    "broccoli",
    "cake",
    "car",
    "carrot",
    "cellphone",
    "chair",
    "cup",
    "donut",
    "hairdryer",
    "handbag",
    "hydrant",
    "keyboard",
    "laptop",
    "microwave",
    "motorcycle",
    "mouse",
    "orange",
    "parkingmeter",
    "pizza",
    "plant",
    "stopsign",
    "teddybear",
    "toaster",
    "toilet",
    "toybus",
    "toyplane",
    "toytrain",
    "toytruck",
    "tv",
    "umbrella",
    "vase",
    "wineglass",
]

# 默认数据根与 SIST cluster 配置共用 OCCAM_DATA_ROOT。
# Evaluation annotations use PyTorch3D R/T, distinct from training annotations.
_DATA_ROOT = os.environ.get("OCCAM_DATA_ROOT", os.path.expanduser("~/data/datasets/OCCAM"))
DEFAULT_CO3D_DIR = f"{_DATA_ROOT}/co3d/co3d_orin"
DEFAULT_ANNO_DIR = f"{_DATA_ROOT}/co3d/co3d_anno_eval"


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
    p.add_argument("--co3d-dir", default=DEFAULT_CO3D_DIR)
    p.add_argument(
        "--co3d-anno-dir",
        default=DEFAULT_ANNO_DIR,
        help="preprocess_co3d.py 产物目录 (R/T PyTorch3D 约定; 勿指向 HF 训练标注 co3d_anno)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--fast-eval", action="store_true", help="每类最多 10 序列 (锚点/冒烟)"
    )
    p.add_argument("--debug", action="store_true", help="只跑 parkingmeter 一类")
    p.add_argument("--min-num-images", type=int, default=50)
    p.add_argument("--num-frames", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None, help="结果 JSON 输出路径")
    return p.parse_args()


def main():
    args = parse_args()

    # 防呆: HF 训练标注 (filepath/extri/intri, 已转 OpenCV) 与 eval 标注 (R/T, pt3d) 不可混用
    probe = os.path.join(args.co3d_anno_dir, "apple_test.jgz")
    if os.path.exists(probe):
        with gzip.open(probe, "r") as f:
            first_seq = next(iter(json.loads(f.read()).values()))
        assert "R" in first_seq[0] and "T" in first_seq[0], (
            f"{args.co3d_anno_dir} 不是 preprocess_co3d.py 产物 (缺 R/T 键, 疑似 HF 训练标注) — "
            "vendor 代码会做 pt3d→OpenCV 转换, 喂已转换的标注会二次转换出错"
        )

    device = args.device if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        else torch.float16
    )

    model, _cfg, passes_mask = load_for_eval(
        args.ckpt, args.ablation, args.config, args.overrides, device
    )

    set_random_seeds(args.seed)

    categories = ["parkingmeter"] if args.debug else SEEN_CATEGORIES
    per_category_results = {}

    for category in categories:
        annotation_file = os.path.join(args.co3d_anno_dir, f"{category}_test.jgz")
        try:
            with gzip.open(annotation_file, "r") as fin:
                annotation = json.loads(fin.read())
        except FileNotFoundError:
            print(f"Annotation file not found for {category}, skipping")
            continue

        rError, tError = [], []
        seq_names = sorted(list(annotation.keys()))
        if args.fast_eval and len(seq_names) >= 10:
            seq_names = random.sample(seq_names, 10)  # 与 vendor 同一次 RNG 消耗
        seq_names = sorted(seq_names)
        print(f"[{category}] {len(seq_names)} sequences")

        for seq_name in seq_names:
            seq_rError, seq_tError = process_sequence(
                model,
                seq_name,
                annotation[seq_name],
                category,
                args.co3d_dir,
                args.min_num_images,
                args.num_frames,
                False,
                device,
                dtype,
            )
            if seq_rError is not None and seq_tError is not None:
                rError.extend(seq_rError)
                tError.extend(seq_tError)

        if not rError:
            print(f"No valid sequences found for {category}, skipping")
            continue

        rError, tError = np.array(rError), np.array(tError)
        per_category_results[category] = {
            "Auc_30": calculate_auc_np(rError, tError, 30)[0],
            "Auc_15": calculate_auc_np(rError, tError, 15)[0],
            "Auc_5": calculate_auc_np(rError, tError, 5)[0],
            "Auc_3": calculate_auc_np(rError, tError, 3)[0],
            "rError": rError.tolist(),
            "tError": tError.tolist(),
        }
        means = {
            k: float(np.mean([c[k] for c in per_category_results.values()]))
            for k in ("Auc_30", "Auc_15", "Auc_5", "Auc_3")
        }
        print(
            f"[{category}] AUC@30={per_category_results[category]['Auc_30']:.4f} | "
            f"running mean AUC@30={means['Auc_30']:.4f} "
            f"({len(per_category_results)} categories)"
        )

    assert per_category_results, (
        "没有任何类别产出结果 — 检查 --co3d-anno-dir / --co3d-dir"
    )
    summary = {
        k: float(np.mean([c[k] for c in per_category_results.values()]))
        for k in ("Auc_30", "Auc_15", "Auc_5", "Auc_3")
    }
    print("=" * 60)
    print(
        f"Mean AUC: {summary['Auc_30']:.4f} (AUC@30), {summary['Auc_15']:.4f} (AUC@15), "
        f"{summary['Auc_5']:.4f} (AUC@5), {summary['Auc_3']:.4f} (AUC@3)"
    )

    if args.out:
        out = {
            "benchmark": "co3d_pose",
            "ckpt": args.ckpt,
            "ablation": args.ablation,
            "passes_mask": passes_mask,
            "seed": args.seed,
            "fast_eval": args.fast_eval,
            "num_frames": args.num_frames,
            "min_num_images": args.min_num_images,
            "summary": summary,
            "per_category": per_category_results,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f)
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
