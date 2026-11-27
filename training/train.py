# Copyright (c) 2026 Anonymous Authors.
# Licensed under the MIT License.

import argparse
import os
import socket
from hydra import initialize, compose
from omegaconf import DictConfig, OmegaConf, open_dict
from trainer import Trainer


def _find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _prepare_dry_run(cfg: DictConfig) -> DictConfig:
    """dry_run: 单进程 CPU + gloo, 不占 GPU。日志/模型摘要改写到 logs/_dryrun/
    下避免污染真实实验目录; 但 checkpoint.save_dir 保持指向真实实验目录 (先于
    log_dir 改写解析掉惰性插值), 这样 full-resume/warm-start 的判定与真跑一致。

    tensorboard_writer 置 None (instantiate(None) -> None): 预检不进训练循环,
    tb_writer 的所有 .log() 调用点都碰不到, 但只要 writer 被实例化就会在
    logs/_dryrun/<exp>/tensorboard/ 落一个空 event 文件 —— TensorBoard 按
    "含 event 文件的目录" 枚举 run, 这些预检目录就会混进 run 列表。
    """
    # torchrun 之外单进程运行所需的 rendezvous env (已在 torchrun 下则沿用)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(_find_free_port()))
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")

    real_save_dir = str(cfg.checkpoint.save_dir)
    with open_dict(cfg):
        cfg.dry_run = True
        cfg.device = "cpu"
        cfg.distributed.backend = "gloo"
        cfg.logging.log_dir = f"logs/_dryrun/{cfg.exp_name}"
        cfg.logging.tensorboard_writer = None
        cfg.checkpoint.save_dir = real_save_dir
    return cfg


def main():
    # All output paths (logs/${exp_name}/...) are relative to the process cwd.
    # This training must run from the training/ dir (where train.py lives), else
    # outputs silently land elsewhere. Fail fast instead of scattering artifacts.
    expected_cwd = os.path.dirname(os.path.realpath(__file__))
    if os.path.realpath(os.getcwd()) != expected_cwd:
        raise SystemExit(
            f"train.py must be launched from {expected_cwd} "
            f"(current cwd is {os.getcwd()}); all output paths are relative to it."
        )

    parser = argparse.ArgumentParser(
        description="Train model with configurable YAML file"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="default",
        help="Name of the config file (without .yaml extension, default: default)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the full startup path (config / model / freeze / datasets / "
        "optimizer / checkpoint paths / DDP wrap / grad-clip coverage) on CPU in a "
        "single process, then exit. Run this BEFORE launching a real training "
        "job to catch startup-time bugs without burning a GPU allocation.",
    )
    # Everything else is forwarded to Hydra as dotlist overrides, e.g.
    #   python train.py ablation=A3 phase=phase1 exp_name=A3_p1
    args, overrides = parser.parse_known_args()

    # Verified dataset copies on faster storage (train_utils/data_roots.py) before the config resolves paths.
    from train_utils.data_roots import apply_fast_data_roots
    fast = apply_fast_data_roots()
    if fast:
        print(f"[data] datasets read from fast copies: {fast}", flush=True)

    with initialize(version_base=None, config_path="config"):
        cfg = compose(config_name=args.config, overrides=overrides)

    if args.dry_run:
        cfg = _prepare_dry_run(cfg)

    trainer = Trainer(**cfg)
    if args.dry_run:
        # Trainer.__init__ 走完 = 全部启动期组件与校验通过 (含 grad-clip 覆盖检查)
        print("DRY_RUN_OK: startup path validated; safe to submit.")
        return
    trainer.run()


if __name__ == "__main__":
    main()
