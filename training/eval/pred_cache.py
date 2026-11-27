"""点云 benchmark (DTU / ETH3D) 的两阶段运行: GPU 只做前向并落盘预测, 指标在 CPU 节点从落盘预测算。

这两个 benchmark 的耗时几乎全在 CPU (体素化、cKDTree chamfer; ETH3D 前向约占 2%), 整段放在 GPU 作业里会让卡长时间空闲,
被集群按低利用率回收 (2026-10-23 作业 1046514)。落盘的是前向的原始输出 (相机 extri/intri、depth、depth_conf),
与 confidence 过滤等后处理参数无关, 同一份预测可以算多种后处理口径; 读回逐位相同, 指标与一次跑完相同。

  --stage forward --pred-dir D   (GPU) 前向并写 D/<单元>.npz 与 D/meta.json, 不算指标
  --stage metrics --pred-dir D   (CPU) 不加载模型, 从 D 读预测算指标; ckpt / ablation 取自 meta.json
  --stage all                    一次跑完 (默认; 给 --pred-dir 时顺带落盘)
"""
import json
import os

import numpy as np

STAGES = ("all", "forward", "metrics")
KEYS = ("extri", "intri", "depth", "conf")


def add_args(p):
    p.add_argument("--stage", choices=STAGES, default="all", help="forward: 只前向并落盘; metrics: 从落盘预测算指标")
    p.add_argument("--pred-dir", default=None, help="前向预测的落盘目录 (forward / metrics 阶段必填)")


def check_args(args):
    if args.stage != "all":
        assert args.pred_dir, f"--stage {args.stage} 需要 --pred-dir"
    if args.stage != "metrics":
        assert args.ckpt and args.ablation, "--ckpt 与 --ablation 必填 (--stage metrics 时取自 meta.json)"


def save(pred_dir, unit, extri, intri, depth, conf):
    os.makedirs(pred_dir, exist_ok=True)
    path = os.path.join(pred_dir, f"{unit}.npz")
    np.savez(path + ".tmp.npz", extri=extri, intri=intri, depth=depth, conf=conf)
    os.replace(path + ".tmp.npz", path)


def load(pred_dir, unit):
    z = np.load(os.path.join(pred_dir, f"{unit}.npz"))
    return tuple(z[k] for k in KEYS)


def write_meta(pred_dir, out, **meta):
    """meta.json 写在全部单元之后, 作为前向阶段完成的标记; out 非空时另写一份 (供队列检查)。"""
    for path in [os.path.join(pred_dir, "meta.json")] + ([out] if out else []):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(path + ".tmp", path)


def read_meta(pred_dir):
    with open(os.path.join(pred_dir, "meta.json")) as f:
        return json.load(f)
