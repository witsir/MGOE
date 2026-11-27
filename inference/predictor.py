"""OccamPredictor: 臂加载 + (ckpt, ablation) 一致性硬校验 + 前馈。

臂加载的**唯一来源**是 training/eval/runner.py:load_for_eval (内含 eval.loading.build_model
的 NEW_MODULE_PREFIXES 白名单)。这里只取它返回的裸 model: runner 的 CleanForwardModel 强制
喂全零 pixel_mask (那是 clean 档的 eval 口径), 而 demo 要喂真实遮挡 mask, 所以包装层用不上,
但**加载路径必须复用**, 不在这里重写一份 instantiate + load_state_dict。

为什么 ckpt 与 ablation 必须成对传入 (而不是二者之一):
  - 只传 ckpt 不够。state_dict 的 key 能反推出 mask_encoder / occ_bias / completion_head /
    covis_head 在不在, 但 **mask_encoder_mode (film vs additive) 反推不出来** —— 两种模式
    共享同一份参数, 只在注入方式上分叉 (见 ADR-0003)。A2 与 A5-additive 从 ckpt 无法区分。
  - 只传 ablation 不校验也不行。「A0ft 的 ckpt + --ablation A3」这种误配下, 新模块权重根本
    不在 ckpt 里, 而 build_model 的白名单会把这类 missing 当正常放过 (它本来是为「ckpt 里
    只有预训练权重、新模块从头训」这个合法场景设计的) ⇒ MaskEncoder / CompletionHead 静默
    保持随机初始化, 跑出来的点云毫无意义, 而且**不报错**。
  assert_arm_matches_ckpt 就是堵后一个洞。

不支持 --ckpt random: 加载走 eval.loading.build_model, 它没有 random 分支
（旧 completion transfer 脚本已删除）。为了不改 training/eval 侧
代码, 这里不补。要冒烟就用真 ckpt。
"""

import torch

import inference._paths  # noqa: F401  (sys.path bootstrap, 必须先于 training 侧 import)
from runner import load_for_eval

# cfg 开关 -> state_dict 里应当出现的 key 片段。
# 用「子串包含」而非前缀匹配: mask_encoder / occ_bias 挂在 aggregator 下
# (aggregator.mask_encoder.*, aggregator.occ_bias_beta), completion/covis 挂在顶层。
_ARM_PROBES = (
    ("use_mask_encoder", "mask_encoder."),
    ("use_attn_bias", "occ_bias_beta"),
    ("enable_completion", "completion_head."),
    ("enable_covis_head", "covis_head."),
)

# fp16 已禁用 (用户 2026-11-03 明确 "永不使用 fp16"): 只允许 bf16 或 off (fp32)。
# 保留 fp16 映射只为让误传时能显式报错, 不参与运行。
_AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
_ALLOWED_AMP = ("bf16", "off")


def _ckpt_state_keys(ckpt_path: str) -> set:
    """只取 key, 不搬 12G 张量。

    mmap=True 让张量惰性映射 (ckpt 是 zipfile 序列化的, torch>=1.6 默认), 所以读 key 近乎免费。
    个别老格式不支持 mmap, 回退到普通 load。
    """
    try:
        obj = torch.load(ckpt_path, map_location="cpu", mmap=True)
    except (RuntimeError, ValueError):
        obj = torch.load(ckpt_path, map_location="cpu")
    state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    return set(state.keys())


def assert_arm_matches_ckpt(cfg, ckpt_path: str) -> dict:
    """交叉校验 cfg 声明的臂与 ckpt 实际包含的权重。

    cfg 开 而 ckpt 无  -> AssertionError (静默随机初始化, 必须 fail-fast)
    ckpt 有 而 cfg 关  -> warn (合法: 如 A6 的 ckpt 按 A3 配置跑, covis head 不参与几何前馈)
    """
    keys = _ckpt_state_keys(ckpt_path)
    missing, extra = [], []
    for flag, probe in _ARM_PROBES:
        declared = bool(cfg.model.get(flag, False))
        present = any(probe in k for k in keys)
        if declared and not present:
            missing.append((flag, probe))
        elif present and not declared:
            extra.append((flag, probe))
    assert not missing, (
        "ckpt 与 ablation 不匹配: cfg 声明了 "
        + ", ".join(f"{f}=True (需要 '{p}*' 权重)" for f, p in missing)
        + f", 但 {ckpt_path} 里没有这些权重 ⇒ 该模块会保持随机初始化。"
        " 请把 --ablation 改成与这个 ckpt 实际训练时一致的臂。"
    )
    for flag, probe in extra:
        print(f"[arm] warn: ckpt 含 '{probe}*' 权重但 cfg {flag}=False, 这部分权重被丢弃 "
              "(若这是有意的降级评估则可忽略)")
    return {"n_ckpt_keys": len(keys), "extra_modules": [f for f, _ in extra]}


class OccamPredictor:
    """一个臂的推理句柄。构造 = 校验 + 加载; __call__ = 前馈。"""

    def __init__(
        self,
        ckpt: str,
        ablation: str,
        config: str = "default",
        overrides=(),
        device: str = "cuda",
        amp: str = "bf16",
    ):
        if amp not in _ALLOWED_AMP:
            raise SystemExit(f"amp={amp!r} 不被允许: fp16 已禁用 (2026-11-03), 只用 bf16/off")
        self.ckpt = ckpt
        self.ablation = ablation
        self.device = device
        self.amp = amp

        # 先校验再加载: 校验只读 key (秒级), 加载要搬 12G, 别让误配跑完两分钟才报错。
        from runner import build_cfg

        cfg = build_cfg(ablation, config, overrides)
        self.ckpt_info = assert_arm_matches_ckpt(cfg, ckpt)

        wrapped, self.cfg, self.passes_mask = load_for_eval(
            ckpt, ablation, config=config, overrides=overrides, device=device
        )
        self.model = wrapped.model  # 丢掉 CleanForwardModel: 它强制全零 mask, demo 要喂真 mask

    @property
    def arm_flags(self) -> dict:
        m = self.cfg.model
        return {
            "use_mask_encoder": bool(m.get("use_mask_encoder", False)),
            "mask_encoder_mode": str(m.get("mask_encoder_mode", "")),
            "use_attn_bias": bool(m.get("use_attn_bias", False)),
            "enable_completion": bool(m.get("enable_completion", False)),
            "enable_covis_head": bool(m.get("enable_covis_head", False)),
            "passes_mask": self.passes_mask,
        }

    @torch.no_grad()
    def __call__(self, images: torch.Tensor, occ_mask: torch.Tensor) -> dict:
        """images [S,3,H,W] (已 mean-fill), occ_mask [S,H,W] bool -> preds dict (B=1)。

        pixel_mask 的传法与 eval 侧一致: 有信号通道的臂 (use_mask_encoder 或 use_attn_bias)
        传 [B,S,1,H,W] float; A0/A1 无通道, 传 None (aggregator 会整体跳过 MaskEncoder 与 β)。
        """
        images = images.unsqueeze(0).to(self.device)  # [1,S,3,H,W]
        pixel_mask = None
        if self.passes_mask:
            pixel_mask = occ_mask.unsqueeze(0).unsqueeze(2).float().to(self.device)
        ctx = torch.autocast(
            device_type="cuda" if "cuda" in self.device else "cpu",
            dtype=_AMP_DTYPES.get(self.amp),
            enabled=(self.amp != "off"),
        )
        with ctx:
            return self.model(images=images, pixel_mask=pixel_mask, query_points=None)
