"""核心 benchmark harness 的共享层 (评估方案)。

职责只有两件:
  1. sys.path bootstrap + 复用 eval.loading 的 ckpt/ablation 加载 (build_cfg/build_model,
     含 NEW_MODULE_PREFIXES 白名单) —— 单一来源, 不复制。
  2. CleanForwardModel: 把 OCCAM 模型包成 vendor 官方 eval 脚本期望的 `model(images)` 调用形状。

clean 输入口径 (与 eval_stress cov=0.0 档一致, 勿改):
  A2+ (use_mask_encoder 或 use_attn_bias 任一开) 喂**全零 pixel_mask** —— FiLM/β 仍走一遍,
  这是模型训练时见过的 "clean = mask 全 0" 语义; 传 None 会整体跳过 MaskEncoder, 是另一条
  计算路径, 与 stress eval 的 clean 档不可比。A0/A1 无信号通道, 传 None。

遮挡档 (coverage > 0, 外部 benchmark 的 stress 轴):
  同一个 wrapper 顺带承担确定性遮挡注入 —— 6 个 benchmark 的 vendor 脚本统一以 `model(images)`
  调用, 这里是唯一入口, 故不必逐脚本改前向。GT 侧完全不动: 遮挡只加在输入像素上, 而 DTU/ETH3D
  的 GT 是激光点云、ScanNet 是 GT depth、RE10K/Co3D 是相机位姿, 均不依赖输入像素
  (与 几何监督方案 的 occlusion_mask ⊥ 几何 GT 有效性同源)。
  此档下 A2+ 喂**真实 occ mask**, A0/A1 仍传 None (消融设计 公平输入), 与 eval_stress 同口径。

  **sample_idx 必须由调用方显式 set_sample_idx() 指定, 不用内部自增计数器**: (a) forward 粒度
  与 paired 单元粒度不一定一致 (ScanNet 每 scene 8 次 forward, 单元却是 clip); (b) 各 harness
  都有 try/except skip 路径, 某臂一旦跳过一个单元, 自增计数器就与其他臂错开一位, 使后续所有
  单元的 mask 静默错配、paired 比较全部作废。显式索引下, 某臂 skip 不影响其余单元的对齐。
  索引应取**全局稳定编号** (DTU 用 scan 号, ETH3D 用 SCENES 中的位置), 而非局部 enumerate 序号,
  否则 `--scenes` 子集冒烟与全量跑会拿到不同 mask。
"""

import os
import sys

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.dirname(_EVAL_DIR)
REPO_ROOT = os.path.dirname(TRAINING_DIR)
for p in (REPO_ROOT, TRAINING_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: I001

from eval.loading import build_cfg as _stress_build_cfg
from eval.loading import build_model  #(strict=False + 新模块白名单硬校验)
from eval_utils.occlusion_injector import inject_deterministic_occlusion

# coverage>0 时的遮挡形状协议: random = 逐帧独立 rect/ellipse (eval_stress 三档口径)
OCCLUSION_INJECTORS = {
    "random": inject_deterministic_occlusion,
}


def build_cfg(ablation, config="default", overrides=()):
    """hydra compose, 与 eval_stress 同路 (config_dir 由 loading.py 定位到 training/config)。"""

    class _Args:
        pass

    a = _Args()
    a.config = config
    a.ablation = ablation
    a.overrides = list(overrides)
    return _stress_build_cfg(a)


class CleanForwardModel(torch.nn.Module):
    """vendor eval 脚本以 `model(images)` 调用; 这里按臂别注入 pixel_mask。

    coverage=0.0 (默认) 时是纯 clean 口径, 与加遮挡档之前逐比特一致: 不碰 images, 不调 injector。
    coverage>0 时对本次 forward 的整条序列注入确定性遮挡, 详见模块 docstring。
    """

    def __init__(self, model, passes_mask, coverage=0.0, base_seed=0,
                 occlusion_mode="random"):
        super().__init__()
        self.model = model
        self.passes_mask = passes_mask
        self.coverage = float(coverage)
        self.base_seed = int(base_seed)
        if occlusion_mode not in OCCLUSION_INJECTORS:
            raise ValueError(f"未知 occlusion_mode: {occlusion_mode!r}")
        self.occlusion_mode = occlusion_mode
        self._sample_idx = None
        # 跨臂自检: 同 coverage 下各臂应逐位相同 (eval_stress 六臂同档 checksum 一致即靠此)
        self.mask_checksum = 0
        self.n_occluded_calls = 0
        # 本次 forward 注入的 occ mask [S,H,W] bool (clean 档为 None)。下游逐像素诊断
        # 可直接读取，免得重新生成 mask。
        self.last_occ = None

    def set_sample_idx(self, idx):
        """指定本次 forward 所属 paired 单元的**全局稳定**索引 (遮挡档必调)。"""
        self._sample_idx = int(idx)

    def forward(self, images):
        if images.dim() == 4:  # [S,3,H,W] -> [B,S,3,H,W], 与 vggt.forward 内部一致
            images = images.unsqueeze(0)
        B, S, _, H, W = images.shape

        occ = None
        self.last_occ = None  # 先清空: 宁可下游拿 None, 也不能让上一次的 mask 串味
        if self.coverage > 0.0:
            assert self._sample_idx is not None, (
                "coverage>0 但调用方从未 set_sample_idx(): 所有单元会拿到同一张 mask 图案, "
                "臂间虽仍'可比'但科学上错误。请在单元循环开头显式设索引。"
            )
            assert B == 1, f"遮挡档只支持逐单元 B=1 前向, 收到 B={B}"
            # injector 走 numpy/CPU 生成 mask; images 在 GPU 上, 故在 CPU 完成注入再搬回,
            # 使数值与 eval_stress 的 CPU 路径逐比特同源 (mean-fill 只是替换, 无精度问题)。
            occluded, occ = OCCLUSION_INJECTORS[self.occlusion_mode](
                images[0].detach().float().cpu(),
                self.coverage,
                sample_idx=self._sample_idx,
                base_seed=self.base_seed,
            )
            images = occluded.unsqueeze(0).to(device=images.device, dtype=images.dtype)
            self.mask_checksum += int(occ.sum().item())
            self.n_occluded_calls += 1
            self.last_occ = occ

        pixel_mask = None
        if self.passes_mask:
            if occ is None:
                pixel_mask = torch.zeros(
                    B, S, 1, H, W, device=images.device, dtype=torch.float32
                )
            else:
                pixel_mask = (
                    occ.unsqueeze(0).unsqueeze(2).float().to(images.device)
                )  # [S,H,W] -> [B,S,1,H,W]
        return self.model(images=images, pixel_mask=pixel_mask, query_points=None)

    def occlusion_meta(self):
        """写进结果 JSON 的遮挡自检信息。"""
        return {
            "coverage": self.coverage,
            "base_seed": self.base_seed,
            "mode": self.occlusion_mode,
            "mask_checksum": self.mask_checksum,
            "n_occluded_calls": self.n_occluded_calls,
        }


def load_for_eval(
    ckpt,
    ablation,
    config="default",
    overrides=(),
    device="cuda",
    coverage=0.0,
    base_seed=0,
    occlusion_mode="random",
):
    """返回 (wrapped_model, cfg, passes_mask); wrapped_model 可直接交给 vendor 脚本。

    返回值保持 3-tuple、CleanForwardModel.model 属性保持原名: inference/predictor.py 依赖
    `wrapped.model` 取裸模型 (它自己喂真实 mask, 不走本 wrapper 的 forward), 勿改这两处形状。
    coverage/base_seed 为新增可选项, 默认 0.0 即原 clean 行为。
    """
    cfg = build_cfg(ablation, config, overrides)
    passes_mask = bool(cfg.model.use_mask_encoder) or bool(cfg.model.use_attn_bias)
    model = build_model(cfg, ckpt, device)
    if coverage > 0.0:
        mask_desc = "真实 occ mask" if passes_mask else "None (无信号通道臂)"
        print(
            f"[runner] ablation={ablation} 遮挡档 coverage={coverage} mode={occlusion_mode} "
            f"base_seed={base_seed} -> pixel_mask={mask_desc}"
        )
    else:
        print(
            f"[runner] ablation={ablation} use_mask_encoder={cfg.model.use_mask_encoder} "
            f"use_attn_bias={cfg.model.use_attn_bias} -> clean 输入 pixel_mask="
            f"{'全零' if passes_mask else 'None'}"
        )
    wrapped = CleanForwardModel(model, passes_mask, coverage=coverage, base_seed=base_seed,
                                occlusion_mode=occlusion_mode)
    return wrapped.eval(), cfg, passes_mask
