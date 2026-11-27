"""Shared checkpoint loading and Hydra composition for evaluation."""
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

# missing-key 白名单: strict=False 加载时, 只允许 OCCAM 新模块缺失 (照 tests/smoke_load_a2.py)
NEW_MODULE_PREFIXES = (
    "mask_encoder",
    "aggregator.mask_encoder",
    "aggregator.occ_bias",
    "completion_head",
    "covis_head",
)


def build_cfg(args):
    with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parents[1] / "config")):
        cfg = compose(
            config_name=args.config,
            overrides=[f"ablation={args.ablation}"] + list(args.overrides),
        )
    return cfg


def drop_legacy_completion_head(state, model):
    """Checkpoints from before 2026-10-15 carry the gated CompletionHead (5 output channels:
    delta / gate / confidence); the current head predicts 3. The head feeds no geometry output, so
    for evaluation its weights are dropped as a whole (missing keys stay within NEW_MODULE_PREFIXES)."""
    own = model.state_dict()
    legacy = [k for k in state if k.startswith("completion_head.") and k in own and state[k].shape != own[k].shape]
    if not legacy:
        return state
    print(f"[load] legacy CompletionHead in checkpoint ({legacy[0]} {tuple(state[legacy[0]].shape)}): "
          f"completion_head weights dropped, comp_rgb of this model is untrained")
    return {k: v for k, v in state.items() if not k.startswith("completion_head.")}


def build_model(cfg, ckpt_path, device):
    model = instantiate(cfg.model, _recursive_=False)
    with open(ckpt_path, "rb") as f:
        checkpoint = torch.load(f, map_location="cpu")
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    state = drop_legacy_completion_head(state, model)
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if not k.startswith(NEW_MODULE_PREFIXES)]
    assert not bad, f"预训练/head 权重缺失, 加载对不齐: {bad}"
    print(f"[load] ckpt keys={len(state)} missing={len(missing)} (仅新模块) "
          f"unexpected={len(unexpected)} (仅关掉的 head)")
    return model.to(device).eval()
