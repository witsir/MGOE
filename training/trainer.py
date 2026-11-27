# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Portions of this file have been modified by the OCCAM project author.


import os

# --- Environment Variable Setup for Performance and Debugging ---
# Helps with memory fragmentation in PyTorch's memory allocator.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# Specifies the threading layer for MKL, can prevent hangs in some environments.
os.environ["MKL_THREADING_LAYER"] = "GNU"
# Provides full Hydra stack traces on error for easier debugging.
os.environ["HYDRA_FULL_ERROR"] = "1"
# Enables asynchronous error handling for NCCL, which can prevent hangs.
# (Renamed from NCCL_ASYNC_ERROR_HANDLING, deprecated in newer PyTorch.)
os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"


import contextlib
import gc
import json
import logging
import math
import time
from datetime import timedelta
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision
from hydra.utils import instantiate
from omegaconf import DictConfig

from loss import compute_val_metrics
from train_utils.checkpoint import DDPCheckpointSaver
from train_utils.distributed import get_machine_local_and_dist_rank
from train_utils.freeze import apply_freeze
from train_utils.general import *
from train_utils.logging import setup_logging
from train_utils.normalization import normalize_camera_extrinsics_and_points_batch
from train_utils.optimizer import construct_optimizers


def numbered_checkpoint_name(epoch: int, save_freq: int) -> Optional[str]:
    """Numbered snapshot name for the just-finished zero-based ``epoch``, or None.

    The suffix and the ``save_freq`` interval count *completed* epochs
    (``epoch + 1``): save_freq=2 over 10 epochs gives checkpoint_2 ... checkpoint_10.
    The stored ``prev_epoch`` stays zero-based (resume continues at prev_epoch + 1).
    Numbered files written before this change used the zero-based epoch, i.e.
    their suffix is one less than the completed epochs.
    """
    completed = int(epoch) + 1
    if save_freq > 0 and completed % save_freq == 0:
        return f"checkpoint_{completed}"
    return None


class Trainer:
    """
    A generic trainer for DDP training. This should naturally support multi-node training.

    This class orchestrates the entire training and validation process, including:
    - Setting up the distributed environment (DDP).
    - Initializing the model, optimizers, loss functions, and data loaders.
    - Handling checkpointing for resuming training.
    - Executing the main training and validation loops.
    - Logging metrics and visualizations to TensorBoard.
    """

    EPSILON = 1e-8
    # Consecutive non-finite-loss iterations tolerated before crashing. A single
    # bad batch is skipped silently (step dropped); a streak means real
    # divergence, where continuing (or blindly restarting from the checkpoint,
    # which replays the same per-epoch seed) only burns quota.
    MAX_NONFINITE_STREAK = 10

    def __init__(
        self,
        *,
        data: DictConfig,
        model: DictConfig,
        logging: DictConfig,
        checkpoint: DictConfig,
        max_epochs: int,
        mode: str = "train",
        device: str = "cuda",
        seed_value: int = 123,
        val_epoch_freq: int = 1,
        distributed: Optional[DictConfig] = None,
        cuda: Optional[DictConfig] = None,
        limit_train_batches: Optional[int] = None,
        limit_val_batches: Optional[int] = None,
        optim: Optional[DictConfig] = None,
        loss: Optional[DictConfig] = None,
        env_variables: Optional[DictConfig] = None,
        accum_steps: int = 1,
        dry_run: bool = False,
        **kwargs,
    ):
        """
        Initializes the Trainer.

        Args:
            data: Hydra config for datasets and dataloaders.
            model: Hydra config for the model.
            logging: Hydra config for logging (TensorBoard, log frequencies).
            checkpoint: Hydra config for checkpointing.
            max_epochs: Total number of epochs to train.
            mode: "train" for training and validation, "val" for validation only.
            device: "cuda" or "cpu".
            seed_value: A random seed for reproducibility.
            val_epoch_freq: Frequency (in epochs) to run validation.
            distributed: Hydra config for DDP settings.
            cuda: Hydra config for CUDA-specific settings (e.g., cuDNN).
            limit_train_batches: Limit the number of training batches per epoch (for debugging).
            limit_val_batches: Limit the number of validation batches per epoch (for debugging).
            optim: Hydra config for optimizers and schedulers.
            loss: Hydra config for the loss function.
            env_variables: Dictionary of environment variables to set.
            accum_steps: Number of steps to accumulate gradients before an optimizer step.
            dry_run: Validate the whole startup path (components / freeze / datasets /
                optimizers / checkpoint paths / DDP wrap / grad-clip coverage) without
                loading checkpoint weights; the caller (train.py --dry-run) then exits
                instead of calling run(). Designed to run single-process on CPU.
        """
        self._setup_env_variables(env_variables)
        self._setup_timers()

        # Store Hydra configurations
        self.data_conf = data
        self.model_conf = model
        self.loss_conf = loss
        self.logging_conf = logging
        self.checkpoint_conf = checkpoint
        self.optim_conf = optim

        # Store hyperparameters
        self.accum_steps = accum_steps
        self.max_epochs = max_epochs
        self.mode = mode
        self.val_epoch_freq = val_epoch_freq
        self.limit_train_batches = limit_train_batches
        self.limit_val_batches = limit_val_batches
        self.seed_value = seed_value
        self.dry_run = dry_run

        # 'where' tracks training progress from 0.0 to 1.0 for schedulers
        self.where = 0.0
        # Consecutive non-finite-loss counter (see MAX_NONFINITE_STREAK).
        self._nonfinite_streak = 0

        self._setup_device(device)
        self._setup_torch_dist_and_backend(cuda, distributed)

        # Setup logging directory and configure logger
        safe_makedirs(self.logging_conf.log_dir)
        setup_logging(
            __name__,
            output_dir=self.logging_conf.log_dir,
            rank=self.rank,
            log_level_primary=self.logging_conf.log_level_primary,
            log_level_secondary=self.logging_conf.log_level_secondary,
            all_ranks=self.logging_conf.all_ranks,
        )
        set_seeds(seed_value, self.max_epochs, self.distributed_rank)

        assert is_dist_avail_and_initialized(), (
            "Torch distributed needs to be initialized before calling the trainer."
        )

        # Instantiate components (model, loss, etc.)
        self._setup_components()
        self._setup_dataloaders()

        # Move model to the correct device
        self.model.to(self.device)
        self.time_elapsed_meter = DurationMeter("Time Elapsed", self.device, ":.4f")

        # Construct optimizers (after moving model to device)
        if self.mode != "val":
            self.optims = construct_optimizers(self.model, self.optim_conf)

        # Load checkpoint. Precedence (see docs/specs/training-system.md §7):
        #   1. A checkpoint.pt already present in this exp's save_dir => a
        #      preempted run of THIS phase. Full-resume (model + optimizer +
        #      scaler + epoch + steps) so re-running the identical command
        #      continues exactly where it stopped.
        #   2. Otherwise the configured resume_checkpoint_path => warm-start a
        #      fresh phase from an upstream ckpt (model weights only, epoch=0);
        #      the upstream optimizer state is intentionally NOT loaded (param
        #      groups differ across phases, so it is both incompatible and
        #      undesirable).
        local_ckpt = get_resume_checkpoint(self.checkpoint_conf.save_dir)
        if self.dry_run:
            self._validate_checkpoint_paths(local_ckpt)
        elif local_ckpt is not None:
            self._load_resuming_checkpoint(local_ckpt, resume_train_state=True)
        elif self.checkpoint_conf.resume_checkpoint_path is not None:
            self._load_resuming_checkpoint(
                self.checkpoint_conf.resume_checkpoint_path, resume_train_state=False
            )

        # Wrap the model with DDP
        self._setup_ddp_distributed_training(distributed, device)

        # Barrier to ensure all processes are synchronized before starting
        dist.barrier()

        if self.dry_run:
            self._finish_dry_run()

    def _finish_dry_run(self):
        """补上 train_epoch 开头才会执行的最后一道启动期硬校验 (grad-clip 覆盖
        检查, 见 gradient_clip.setup_clipping); 之后 train.py 直接退出, 不进训练
        循环。DRY_RUN_OK 是给人 / 脚本 grep 的成功标记。
        (独立方法而非内联在 __init__: 那里 `logging` 形参遮蔽了 logging 模块。)"""
        self.gradient_clipper.setup_clipping(self.model)
        logging.info("DRY_RUN_OK: all startup-time components validated.")

    def _validate_checkpoint_paths(self, local_ckpt: Optional[str]):
        """dry_run 专用: 只校验 checkpoint 路径存在性并报告将走哪条 resume 路径,
        不做实际加载 (warm-start 权重 ~4.7GB, 登录节点上加载又慢又没必要 --
        strict=False 下 key mismatch 本来也不会 crash)。路径缺失立即抛错,
        这正是 dry_run 要在拿到 GPU 之前拦下的错误类型 (如 phase2 的
        resume_checkpoint_path 忘了覆盖 PLACEHOLDER)。"""
        if local_ckpt is not None:
            logging.info(f"[dry_run] would FULL-RESUME from {local_ckpt}")
            return
        resume_path = self.checkpoint_conf.resume_checkpoint_path
        if resume_path is None:
            logging.info("[dry_run] no checkpoint configured; would train from scratch")
            return
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(
                f"[dry_run] checkpoint.resume_checkpoint_path does not exist: "
                f"{resume_path} (cwd: {os.getcwd()})"
            )
        logging.info(f"[dry_run] would WARM-START from {resume_path}")

    def _setup_timers(self):
        """Initializes timers for tracking total elapsed time."""
        self.start_time = time.time()
        self.ckpt_time_elapsed = 0

    def _setup_env_variables(self, env_variables_conf: Optional[DictConfig]) -> None:
        """Sets environment variables from the configuration."""
        if env_variables_conf:
            for variable_name, value in env_variables_conf.items():
                os.environ[variable_name] = value
        logging.info(
            f"Environment:\n{json.dumps(dict(os.environ), sort_keys=True, indent=2)}"
        )

    def _setup_torch_dist_and_backend(
        self, cuda_conf: DictConfig, distributed_conf: DictConfig
    ) -> None:
        """Initializes the distributed process group and configures PyTorch backends."""
        if torch.cuda.is_available():
            # Configure CUDA backend settings for performance
            torch.backends.cudnn.deterministic = cuda_conf.cudnn_deterministic
            torch.backends.cudnn.benchmark = cuda_conf.cudnn_benchmark
            torch.backends.cuda.matmul.allow_tf32 = cuda_conf.allow_tf32
            torch.backends.cudnn.allow_tf32 = cuda_conf.allow_tf32

        # Initialize the DDP process group
        dist.init_process_group(
            backend=distributed_conf.backend,
            timeout=timedelta(minutes=distributed_conf.timeout_mins),
        )
        self.rank = dist.get_rank()

    def _load_resuming_checkpoint(self, ckpt_path: str, resume_train_state: bool):
        """Loads a checkpoint from the given path.

        Two modes (chosen by the caller in ``_setup_components``):

        - ``resume_train_state=True`` (auto-detected ``checkpoint.pt`` in this
          exp's ``save_dir``): a preempted run of THIS phase. Restore the full
          training state (model + optimizer + scaler + epoch + steps) so the run
          continues where it stopped.
        - ``resume_train_state=False`` (explicit ``resume_checkpoint_path``):
          warm-start a NEW phase from an upstream ckpt. Load model weights only
          and start a fresh schedule (``epoch=0``). Optimizer state is
          deliberately not loaded: param groups differ across phases (the frozen
          set changes), so the upstream optimizer state is incompatible.
        """
        mode = "full-resume" if resume_train_state else "warm-start"
        logging.info(f"Loading checkpoint ({mode}) from {ckpt_path} (rank {self.rank})")

        if not resume_train_state:
            # warm-start 输入 (vggt_1b.pt / 上游 phase ckpt) 是不可变文件:
            # stage 到节点本地 (OCCAM_STAGE_DIR, 由启动脚本按需导出) 后 mmap
            # 加载 -- 同节点 N 个 rank 共享 page cache, 物理上只读一遍, 且消掉每
            # rank ~5GB 的一次性堆峰值; 队列内各臂/重跑直接命中已 stage 副本。
            # 滚动 checkpoint.pt (full-resume) 不走这条路: 它每 epoch 被覆盖、
            # 含 optimizer state (mmap MAP_SHARED 下在 CPU 训练时有别名写回
            # 风险), 且刚由本节点写出, page cache 本来就是热的。
            ckpt_path = maybe_stage_to_local_disk(ckpt_path)
            try:
                checkpoint = torch.load(ckpt_path, map_location="cpu", mmap=True)
            except (RuntimeError, ValueError) as e:
                # 旧式 (非 zipfile) 序列化不支持 mmap; 回退普通加载
                logging.warning(f"mmap load failed ({e}); falling back to regular load")
                checkpoint = torch.load(ckpt_path, map_location="cpu")
        else:
            with open(ckpt_path, "rb") as f:
                checkpoint = torch.load(f, map_location="cpu")

        # Load model state (always)
        model_state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
        missing, unexpected = self.model.load_state_dict(
            model_state_dict, strict=self.checkpoint_conf.strict
        )
        if self.rank == 0:
            logging.info(
                f"Model state loaded. Missing keys: {missing or 'None'}. Unexpected keys: {unexpected or 'None'}."
            )

        if not resume_train_state:
            # Warm-start: model weights only; keep the fresh epoch/steps/optimizer
            # set up in _setup_components.
            return

        # --- full resume of a preempted run ---
        # Load optimizer state (self.optims is a list of OptimizerWrapper).
        if "optimizer" in checkpoint and getattr(self, "optims", None):
            logging.info(f"Loading optimizer state dict (rank {self.rank})")
            self.optims[0].optimizer.load_state_dict(checkpoint["optimizer"])

        # Load training progress. save_checkpoint stores the last *completed*
        # epoch as "prev_epoch", so resume at the next one.
        if "prev_epoch" in checkpoint:
            self.epoch = int(checkpoint["prev_epoch"]) + 1
        elif "epoch" in checkpoint:  # backward compat with older checkpoints
            self.epoch = int(checkpoint["epoch"])
        self.steps = (
            checkpoint["steps"] if "steps" in checkpoint else {"train": 0, "val": 0}
        )
        self.ckpt_time_elapsed = checkpoint.get("time_elapsed", 0)

        # Load AMP scaler state if available
        if self.optim_conf.amp.enabled and "scaler" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler"])

    def _setup_device(self, device: str):
        """Sets up the device for training (CPU or CUDA)."""
        self.local_rank, self.distributed_rank = get_machine_local_and_dist_rank()
        if device == "cuda":
            self.device = torch.device("cuda", self.local_rank)
            torch.cuda.set_device(self.local_rank)
        elif device == "cpu":
            self.device = torch.device("cpu")
        else:
            raise ValueError(f"Unsupported device: {device}")

    def _setup_components(self):
        """Initializes all core training components using Hydra configs."""
        logging.info("Setting up components: Model, Loss, Logger, etc.")
        self.epoch = 0
        self.steps = {"train": 0, "val": 0}

        # Instantiate components from configs
        self.tb_writer = instantiate(
            self.logging_conf.tensorboard_writer, _recursive_=False
        )
        self.model = instantiate(self.model_conf, _recursive_=False)
        self.loss = instantiate(self.loss_conf, _recursive_=False)
        self.gradient_clipper = instantiate(self.optim_conf.gradient_clip)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.optim_conf.amp.enabled)

        # Freeze (per-phase backbone) + force-train override (new modules/heads always trainable).
        # Param-glob based so it handles bare Parameters (camera_token/occ_bias_beta) and never
        # freezes new modules even if a phase over-broadly names the aggregator.
        # See ADR-0008 / docs/specs/training-system.md §6.
        frozen_patterns = list(
            getattr(self.optim_conf, "frozen_module_names", []) or []
        )
        trainable_param_names = list(
            getattr(self.optim_conf, "trainable_param_names", []) or []
        )
        if frozen_patterns or trainable_param_names:
            logging.info(
                f"[Freeze] frozen={frozen_patterns} force_train={trainable_param_names} "
                f"on rank {self.distributed_rank}"
            )
            self.model = apply_freeze(
                self.model,
                frozen_patterns=frozen_patterns,
                trainable_param_names=trainable_param_names,
            )

        # Log model summary on rank 0
        if self.rank == 0:
            model_summary_path = os.path.join(self.logging_conf.log_dir, "model.txt")
            model_summary(self.model, log_file=model_summary_path)
            logging.info(f"Model summary saved to {model_summary_path}")

        logging.info("Successfully initialized training components.")

    def _setup_dataloaders(self):
        """Initializes train and validation datasets and dataloaders."""
        self.train_dataset = None
        self.val_dataset = None

        if self.mode in ["train", "val"]:
            self.val_dataset = instantiate(
                self.data_conf.get("val", None), _recursive_=False
            )
            if self.val_dataset is not None:
                self.val_dataset.seed = self.seed_value

        if self.mode in ["train"]:
            self.train_dataset = instantiate(self.data_conf.train, _recursive_=False)
            self.train_dataset.seed = self.seed_value

    def _setup_ddp_distributed_training(
        self, distributed_conf: DictConfig, device: str
    ):
        """Wraps the model with DistributedDataParallel (DDP)."""
        assert isinstance(self.model, torch.nn.Module)

        ddp_options = dict(
            find_unused_parameters=distributed_conf.find_unused_parameters,
            gradient_as_bucket_view=distributed_conf.gradient_as_bucket_view,
            bucket_cap_mb=distributed_conf.bucket_cap_mb,
            broadcast_buffers=distributed_conf.broadcast_buffers,
        )

        self.model = nn.parallel.DistributedDataParallel(
            self.model,
            device_ids=[self.local_rank] if device == "cuda" else [],
            **ddp_options,
        )

    def save_checkpoint(self, epoch: int, checkpoint_names: Optional[List[str]] = None):
        """
        Saves a training checkpoint.

        Args:
            epoch: The zero-based epoch that just finished (stored as "prev_epoch").
            checkpoint_names: A list of names for the checkpoint file (e.g., "checkpoint_latest").
                              If None, saves "checkpoint" every epoch plus
                              "checkpoint_{epoch + 1}" on frequency (see numbered_checkpoint_name).
        """
        checkpoint_folder = self.checkpoint_conf.save_dir
        safe_makedirs(checkpoint_folder)
        if checkpoint_names is None:
            checkpoint_names = ["checkpoint"]
            numbered = numbered_checkpoint_name(epoch, self.checkpoint_conf.save_freq)
            if numbered is not None:
                checkpoint_names.append(numbered)

        checkpoint_content = {
            "prev_epoch": epoch,
            "steps": self.steps,
            "time_elapsed": self.time_elapsed_meter.val,
            "optimizer": [optim.optimizer.state_dict() for optim in self.optims],
        }

        if len(self.optims) == 1:
            checkpoint_content["optimizer"] = checkpoint_content["optimizer"][0]
        if self.optim_conf.amp.enabled:
            checkpoint_content["scaler"] = self.scaler.state_dict()

        # Save the checkpoint for DDP only
        saver = DDPCheckpointSaver(
            checkpoint_folder,
            checkpoint_names=checkpoint_names,
            rank=self.distributed_rank,
            epoch=epoch,
        )

        if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
            model = self.model.module

        saver.save_checkpoint(
            model=model,
            ema_models=None,
            skip_saving_parameters=[],
            **checkpoint_content,
        )

    def _log_epoch_aggregates(
        self, phase: str, loss_meters: Dict[str, "AverageMeter"], tag: Optional[str] = None
    ) -> Dict[str, float]:
        """Writes per-epoch meter averages to TensorBoard as Epoch/{phase}/{key}.

        The per-step Values/{phase}/* scalars are single-batch samples (noisy,
        especially for val); the epoch mean is the signal ablation comparisons
        and convergence checks actually need. x-axis is the epoch index.

        Meters are rank-local, so sums/counts are all-reduced across ranks first
        (each rank samples different batches; without this, ranks != 0 compute
        for nothing since tb_writer is a no-op there). Every rank must reach
        this call — the key list comes from config, so the collective is
        symmetric even when some rank skipped a loss (count 0).

        With a tag (validation: "<dataset>/<clean|occluded>") the curve is Epoch/{phase}/{tag}/{key};
        the clean pass omits occlusion-supervision keys (val_pass_keys).
        Returns the cross-rank epoch means (identical on every rank).
        """
        keys = val_pass_keys(self._get_scalar_log_keys(phase), tag)
        stats = torch.zeros(len(keys), 2, dtype=torch.float64, device=self.device)
        for i, key in enumerate(keys):
            meter = loss_meters.get(f"Loss/{phase}_{key}")
            if meter is not None:
                stats[i, 0] = meter.sum
                stats[i, 1] = meter.count
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats)
        prefix = f"Epoch/{phase}/{tag}" if tag else f"Epoch/{phase}"
        means = {}
        for i, key in enumerate(keys):
            total, count = stats[i].tolist()
            if count > 0:
                means[key] = total / count
                self.tb_writer.log(f"{prefix}/{key}", means[key], self.epoch)
        return means

    def _get_scalar_log_keys(self, phase: str) -> List[str]:
        """Retrieves keys for scalar values to be logged for a given phase."""
        if self.logging_conf.scalar_keys_to_log:
            return self.logging_conf.scalar_keys_to_log[phase].keys_to_log
        return []

    def run(self):
        """Main entry point to start the training or validation process."""
        assert self.mode in ["train", "val"], f"Invalid mode: {self.mode}"
        if self.mode == "train":
            self.run_train()
            # Optionally run a final validation after all training is done
            self.run_val()
        elif self.mode == "val":
            self.run_val()
        else:
            raise ValueError(f"Invalid mode: {self.mode}")

    def run_train(self):
        """Runs the main training loop over all epochs."""
        while self.epoch < self.max_epochs:
            set_seeds(
                self.seed_value + self.epoch * 100,
                self.max_epochs,
                self.distributed_rank,
            )

            dataloader = self.train_dataset.get_loader(
                epoch=int(self.epoch + self.distributed_rank)
            )
            self.train_epoch(dataloader)

            # Save checkpoint after each training epoch
            self.save_checkpoint(self.epoch)

            # Clean up memory
            del dataloader
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            # Run validation at the specified frequency
            # Skips validation after the last training epoch, as it can be run separately.
            if (
                self.epoch % self.val_epoch_freq == 0
                and self.epoch < self.max_epochs - 1
            ):
                self.run_val()

            self.epoch += 1

        self.epoch -= 1

    def run_val(self):
        """Runs a full validation epoch if a validation dataset is available."""
        if not self.val_dataset:
            logging.info("No validation dataset configured. Skipping validation.")
            return

        composed = self.val_dataset.dataset
        names = [type(d).__name__.replace("Dataset", "").lower() for d in composed.base_dataset.datasets]
        per_mode = {}
        for mode in ("clean", "occluded"):
            composed.val_occlusion = mode == "occluded"
            for i, name in enumerate(names):
                composed.base_dataset.only_dataset = i
                # Fixed validation samples: the same seeds for every pass, epoch and checkpoint
                # (training reseeds at the start of each epoch, so this does not disturb it).
                # Clean and occluded passes therefore see the same sequences and frames.
                set_seeds(self.seed_value, self.max_epochs, self.distributed_rank)
                dataloader = self.val_dataset.get_loader(epoch=int(self.distributed_rank))
                means = self.val_epoch(dataloader, tag=f"{name}/{mode}")
                for key, value in means.items():
                    per_mode.setdefault(mode, {}).setdefault(key, []).append(value)
                del dataloader
                gc.collect()
        composed.base_dataset.only_dataset = None
        composed.val_occlusion = False
        # Dataset-balanced summary: unweighted mean of the per-dataset means.
        for mode, metrics in per_mode.items():
            for key, values in metrics.items():
                self.tb_writer.log(f"Epoch/val/{mode}/{key}", float(np.mean(values)), self.epoch)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def val_epoch(self, val_loader, tag: Optional[str] = None) -> Dict[str, float]:
        """One validation pass; limit_val_batches batches per rank. Returns the epoch means."""
        batch_time = AverageMeter("Batch Time", self.device, ":.4f")
        data_time = AverageMeter("Data Time", self.device, ":.4f")
        mem = AverageMeter("Mem (GB)", self.device, ":.4f")
        data_times = []
        phase = "val"

        loss_names = self._get_scalar_log_keys(phase)
        loss_names = [f"Loss/{phase}_{name}" for name in loss_names]
        loss_meters = {
            name: AverageMeter(name, self.device, ":.4f") for name in loss_names
        }

        progress = ProgressMeter(
            num_batches=len(val_loader),
            meters=[
                batch_time,
                data_time,
                mem,
                self.time_elapsed_meter,
                *loss_meters.values(),
            ],
            real_meters={},
            prefix="Val Epoch: [{}] {}".format(self.epoch, tag or ""),
        )

        self.model.eval()
        end = time.time()

        iters_per_epoch = len(val_loader)
        limit_val_batches = (
            iters_per_epoch
            if self.limit_val_batches is None
            else self.limit_val_batches
        )

        for data_iter, batch in enumerate(val_loader):
            if data_iter >= limit_val_batches:
                break

            # measure data loading time
            data_time.update(time.time() - end)
            data_times.append(data_time.val)

            with torch.cuda.amp.autocast(enabled=False):
                batch = self._process_batch(batch)
            batch = copy_data_to_device(batch, self.device, non_blocking=True)

            amp_type = self.optim_conf.amp.amp_dtype
            assert amp_type in ["bfloat16", "float16"], f"Invalid Amp type: {amp_type}"
            if amp_type == "bfloat16":
                amp_type = torch.bfloat16
            else:
                amp_type = torch.float16

            # compute output
            with torch.no_grad():
                with torch.cuda.amp.autocast(
                    enabled=self.optim_conf.amp.enabled,
                    dtype=amp_type,
                ):
                    self._step(batch, self.model, phase, loss_meters)

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            self.time_elapsed_meter.update(
                time.time() - self.start_time + self.ckpt_time_elapsed
            )

            if torch.cuda.is_available():
                mem.update(torch.cuda.max_memory_allocated() // 1e9)

            if data_iter % self.logging_conf.log_freq == 0:
                progress.display(data_iter)

        return self._log_epoch_aggregates(phase, loss_meters, tag)

    def train_epoch(self, train_loader):
        batch_time = AverageMeter("Batch Time", self.device, ":.4f")
        data_time = AverageMeter("Data Time", self.device, ":.4f")
        mem = AverageMeter("Mem (GB)", self.device, ":.4f")
        data_times = []
        phase = "train"

        loss_names = self._get_scalar_log_keys(phase)
        loss_names = [f"Loss/{phase}_{name}" for name in loss_names]
        loss_meters = {
            name: AverageMeter(name, self.device, ":.4f") for name in loss_names
        }

        for config in self.gradient_clipper.configs:
            param_names = ",".join(config["module_names"])
            loss_meters[f"Grad/{param_names}"] = AverageMeter(
                f"Grad/{param_names}", self.device, ":.4f"
            )

        progress = ProgressMeter(
            num_batches=len(train_loader),
            meters=[
                batch_time,
                data_time,
                mem,
                self.time_elapsed_meter,
                *loss_meters.values(),
            ],
            real_meters={},
            prefix="Train Epoch: [{}]".format(self.epoch),
        )

        self.model.train()
        end = time.time()

        iters_per_epoch = len(train_loader)
        limit_train_batches = (
            iters_per_epoch
            if self.limit_train_batches is None
            else self.limit_train_batches
        )

        if self.gradient_clipper is not None:
            # setup gradient clipping at the beginning of training
            self.gradient_clipper.setup_clipping(self.model)

        for data_iter, batch in enumerate(train_loader):
            if data_iter >= limit_train_batches:
                break

            # measure data loading time
            data_time.update(time.time() - end)
            data_times.append(data_time.val)

            with torch.cuda.amp.autocast(enabled=False):
                batch = self._process_batch(batch)

            batch = copy_data_to_device(batch, self.device, non_blocking=True)

            accum_steps = self.accum_steps

            if accum_steps == 1:
                chunked_batches = [batch]
            else:
                chunked_batches = chunk_batch_for_accum_steps(batch, accum_steps)

            if not self._run_steps_on_batch_chunks(chunked_batches, phase, loss_meters):
                # Non-finite loss: drop the iteration entirely -- no scheduler /
                # clip / optimizer step; stale grads are cleared by the zero_grad
                # at the head of the next iteration. A streak crashes with a
                # grep-able marker so the in-job retry layer and the patrol
                # agent both refuse to auto-restart (a resume replays the same
                # per-epoch seed and diverges identically).
                self._nonfinite_streak += 1
                logging.error(
                    f"Non-finite streak {self._nonfinite_streak}/"
                    f"{self.MAX_NONFINITE_STREAK} at epoch {self.epoch}."
                )
                if self._nonfinite_streak >= self.MAX_NONFINITE_STREAK:
                    raise FloatingPointError(
                        f"NON_FINITE_LOSS_STREAK: {self._nonfinite_streak} consecutive "
                        f"non-finite losses at epoch {self.epoch}; diverged, do NOT "
                        f"auto-restart."
                    )
                end = time.time()
                continue
            self._nonfinite_streak = 0

            # compute gradient and do SGD step
            assert data_iter <= limit_train_batches  # allow for off by one errors
            exact_epoch = self.epoch + float(data_iter) / limit_train_batches
            self.where = float(exact_epoch) / self.max_epochs

            assert self.where <= 1 + self.EPSILON
            if self.where < 1.0:
                for optim in self.optims:
                    optim.step_schedulers(self.where)
            else:
                logging.warning(
                    f"Skipping scheduler update since the training is at the end, i.e, {self.where} of [0,1]."
                )

            # Log schedulers
            if self.steps[phase] % self.logging_conf.log_freq == 0:
                for i, optim in enumerate(self.optims):
                    for j, param_group in enumerate(optim.optimizer.param_groups):
                        for option in optim.schedulers[j]:
                            optim_prefix = (
                                f"{i}_"
                                if len(self.optims) > 1
                                else (
                                    "" + f"{j}_"
                                    if len(optim.optimizer.param_groups) > 1
                                    else ""
                                )
                            )
                            self.tb_writer.log(
                                os.path.join("Optim", f"{optim_prefix}", option),
                                param_group[option],
                                self.steps[phase],
                            )
                self.tb_writer.log(
                    os.path.join("Optim", "where"),
                    self.where,
                    self.steps[phase],
                )

            # Clipping gradients and detecting diverging gradients
            if self.gradient_clipper is not None:
                for optim in self.optims:
                    self.scaler.unscale_(optim.optimizer)

                grad_norm_dict = self.gradient_clipper(model=self.model)

                for key, grad_norm in grad_norm_dict.items():
                    loss_meters[f"Grad/{key}"].update(grad_norm)

            # Optimizer step
            for optim in self.optims:
                self.scaler.step(optim.optimizer)
            self.scaler.update()

            # Measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()
            self.time_elapsed_meter.update(
                time.time() - self.start_time + self.ckpt_time_elapsed
            )
            mem.update(torch.cuda.max_memory_allocated() // 1e9)

            if data_iter % self.logging_conf.log_freq == 0:
                progress.display(data_iter)

        self._log_epoch_aggregates(phase, loss_meters)
        self._log_epoch_grad_norms(loss_meters)
        self._log_attn_bias_beta()
        return True

    def _log_epoch_grad_norms(self, loss_meters: Dict[str, "AverageMeter"]) -> None:
        """Epoch mean of the pre-clip gradient norm per clipping group, as Epoch/train/grad_norm/<group>.
        Same cross-rank reduction as _log_epoch_aggregates (key list is identical on every rank)."""
        keys = sorted(k for k in loss_meters if k.startswith("Grad/"))
        if not keys:
            return
        stats = torch.tensor([[loss_meters[k].sum, loss_meters[k].count] for k in keys],
                             dtype=torch.float64, device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats)
        for k, (total, count) in zip(keys, stats.tolist()):
            if count > 0:
                self.tb_writer.log(f"Epoch/train/grad_norm/{k[len('Grad/'):]}", total / count, self.epoch)

    def _log_attn_bias_beta(self) -> None:
        """Attention-bias strength at the end of the epoch (arms with use_attn_bias): max / mean of the
        clamped beta per attention type and the max suppression 1-exp(-beta) of an occluded key."""
        model = self.model.module if isinstance(self.model, nn.parallel.DistributedDataParallel) else self.model
        beta = getattr(getattr(model, "aggregator", None), "occ_bias_beta", None)
        if beta is None or self.rank != 0:
            return
        b = beta.detach().float().clamp(min=0)
        parts = {"frame": b[0], "global": b[1]} if b.dim() == 3 else {"all": b}
        for name, v in parts.items():
            self.tb_writer.log(f"Epoch/train/beta/{name}_max", v.max().item(), self.epoch)
            self.tb_writer.log(f"Epoch/train/beta/{name}_mean", v.mean().item(), self.epoch)
            self.tb_writer.log(f"Epoch/train/beta/{name}_suppression_max", 1 - math.exp(-v.max().item()), self.epoch)

    def _run_steps_on_batch_chunks(
        self,
        chunked_batches: List[Any],
        phase: str,
        loss_meters: Dict[str, AverageMeter],
    ):
        """
        Run the forward / backward as many times as there are chunks in the batch,
        accumulating the gradients on each backward.

        Returns False when a non-finite loss is hit: the remaining chunks are
        abandoned and the caller must drop the whole optimizer step (any grads
        already accumulated are cleared by the zero_grad at the head of the
        next call). Returns True on a fully finite pass.
        """

        for optim in self.optims:
            optim.zero_grad(set_to_none=True)

        accum_steps = len(chunked_batches)

        amp_type = self.optim_conf.amp.amp_dtype
        assert amp_type in ["bfloat16", "float16"], f"Invalid Amp type: {amp_type}"
        if amp_type == "bfloat16":
            amp_type = torch.bfloat16
        else:
            amp_type = torch.float16

        for i, chunked_batch in enumerate(chunked_batches):
            ddp_context = (
                self.model.no_sync()
                if i < accum_steps - 1
                else contextlib.nullcontext()
            )

            with ddp_context:
                with torch.cuda.amp.autocast(
                    enabled=self.optim_conf.amp.enabled,
                    dtype=amp_type,
                ):
                    loss_dict = self._step(
                        chunked_batch, self.model, phase, loss_meters
                    )

                loss = loss_dict["loss_objective"]

                # _step already recorded this scalar, and every sibling loss, into
                # loss_meters. This check drives control flow only.
                if not math.isfinite(loss.item()):
                    logging.error(
                        f"Non-finite loss {loss.item()} at {phase} step "
                        f"{self.steps[phase]}; dropping this optimizer step."
                    )
                    return False

                # Not in-place: loss aliases the tensor inside loss_dict.
                loss = loss / accum_steps
                self.scaler.scale(loss).backward()

        return True

    def _apply_batch_repetition(self, batch: Mapping) -> Mapping:
        """
        Applies a data augmentation by concatenating the original batch with a
        flipped version of itself.
        """
        tensor_keys = [
            "images",
            "depths",
            "extrinsics",
            "intrinsics",
            "cam_points",
            "world_points",
            "point_masks",
            "clean_images",
            "occlusion_mask",  # NEW —— 沿 dim=1(帧维) 随 images 一起 flip
            "recovery_mask",  # 帧集合不变, 支持关系对帧序对称, flip 后仍有效
            "rgb_target_valid",  # 逐帧, 随帧维一起 flip
            "tracks",
            "track_vis_mask",  # track GT: 帧维(dim=1)反转 = 时序反转, 像素坐标值不变
        ]
        string_keys = ["seq_name"]

        for key in tensor_keys:
            if key in batch:
                original_tensor = batch[key]
                batch[key] = torch.concatenate(
                    [original_tensor, torch.flip(original_tensor, dims=[1])], dim=0
                )
        if "support_views" in batch:  # G-pure 来源位掩码: 帧序反转后, 来源帧编号 t 也要改成 S-1-t
            sv = batch["support_views"]
            S = sv.shape[1]
            flipped = torch.flip(sv, dims=[1])
            remapped = torch.zeros_like(flipped)
            for t in range(S):
                remapped |= ((flipped >> t) & 1) << (S - 1 - t)
            batch["support_views"] = torch.concatenate([sv, remapped], dim=0)

        for key in string_keys:
            if key in batch:
                batch[key] = batch[key] * 2

        return batch

    def _process_batch(self, batch: Mapping):
        if self.data_conf.train.common_config.repeat_batch:
            batch = self._apply_batch_repetition(batch)

        # Normalize camera extrinsics and points. The function returns new tensors.
        (
            normalized_extrinsics,
            normalized_cam_points,
            normalized_world_points,
            normalized_depths,
        ) = normalize_camera_extrinsics_and_points_batch(
            extrinsics=batch["extrinsics"],
            cam_points=batch["cam_points"],
            world_points=batch["world_points"],
            depths=batch["depths"],
            point_masks=batch["point_masks"],
        )

        # Replace the original values in the batch with the normalized ones.
        batch["extrinsics"] = normalized_extrinsics
        batch["cam_points"] = normalized_cam_points
        batch["world_points"] = normalized_world_points
        batch["depths"] = normalized_depths

        return batch

    def _step(self, batch, model: nn.Module, phase: str, loss_meters: dict):
        """
        Performs a single forward pass, computes loss, and logs results.

        Returns:
            A dictionary containing the computed losses.
        """
        # Forward pass
        pixel_mask = (
            batch["occlusion_mask"].unsqueeze(2).float()
        )  # [B,S,H,W] -> [B,S,1,H,W]
        # Query points for tracking: GT track coords in the (post-flip) first/query frame.
        query_points = batch["tracks"][:, 0] if "tracks" in batch else None  # [B,N,2]
        y_hat = model(
            images=batch["images"], pixel_mask=pixel_mask, query_points=query_points
        )

        # Loss computation
        loss_dict = self.loss(y_hat, batch)
        if phase == "val":
            loss_dict.update(compute_val_metrics(y_hat, batch))

        # Combine all data for logging
        log_data = {**y_hat, **loss_dict, **batch}

        self._update_and_log_scalars(log_data, phase, self.steps[phase], loss_meters)
        self._log_tb_visuals(log_data, phase, self.steps[phase])

        self.steps[phase] += 1
        return loss_dict

    def _update_and_log_scalars(
        self, data: Mapping, phase: str, step: int, loss_meters: dict
    ):
        """Updates average meters and logs scalar values to TensorBoard.

        Non-finite scalars are dropped from both the meter and TensorBoard.
        AverageMeter accumulates into a running sum, so one NaN would pin the
        epoch average at NaN for every remaining batch of the epoch. A batch
        whose loss is non-finite also contributes no optimizer step (see
        _run_steps_on_batch_chunks), so excluding it from the average is the
        consistent choice. Divergence is still caught there, not here.
        """
        keys_to_log = self._get_scalar_log_keys(phase)
        batch_size = data["extrinsics"].shape[0]
        dropped = []

        for key in keys_to_log:
            if key in data:
                value = data[key].item() if torch.is_tensor(data[key]) else data[key]
                if not math.isfinite(value):
                    dropped.append(key)
                    continue
                loss_meters[f"Loss/{phase}_{key}"].update(value, batch_size)
                # Per-step curves for train only: validation runs 2 passes x every dataset per
                # epoch, so one per-step series would interleave them (epoch means are per pass).
                if step % self.logging_conf.log_freq == 0 and self.rank == 0 and phase == "train":
                    self.tb_writer.log(f"Values/{phase}/{key}", value, step)

        if dropped:
            logging.warning(
                f"Non-finite scalars dropped at {phase} step {step}: {dropped}"
            )

    def _log_tb_visuals(self, batch: Mapping, phase: str, step: int) -> None:
        """Logs image or video visualizations to TensorBoard."""
        if not (
            self.logging_conf.log_visuals
            and (phase in self.logging_conf.log_visual_frequency)
            and self.logging_conf.log_visual_frequency[phase] > 0
            and (step % self.logging_conf.log_visual_frequency[phase] == 0)
            and (self.logging_conf.visuals_keys_to_log is not None)
        ):
            return

        if phase in self.logging_conf.visuals_keys_to_log:
            keys_to_log = self.logging_conf.visuals_keys_to_log[phase]["keys_to_log"]
            assert len(keys_to_log) > 0, "Need to include some visual keys to log"
            modality = self.logging_conf.visuals_keys_to_log[phase]["modality"]
            assert modality in [
                "image",
                "video",
            ], "Currently only support video or image logging"

            name = f"Visuals/{phase}"

            visuals_to_log = torchvision.utils.make_grid(
                [
                    torchvision.utils.make_grid(
                        batch[key][
                            0
                        ],  # Ensure batch[key][0] is tensor and has at least 3 dimensions
                        nrow=self.logging_conf.visuals_per_batch_to_log,
                    )
                    for key in keys_to_log
                    if key in batch and batch[key][0].dim() >= 3
                ],
                nrow=1,
            ).clamp(-1, 1)

            visuals_to_log = visuals_to_log.cpu()
            if visuals_to_log.dtype == torch.bfloat16:
                visuals_to_log = visuals_to_log.to(torch.float16)
            visuals_to_log = visuals_to_log.numpy()

            self.tb_writer.log_visuals(
                name, visuals_to_log, step, self.logging_conf.video_logging_fps
            )


# Validation keys that only mean something when the input is occluded (completion / covisibility
# supervision on recovery_mask); the clean pass has no synthetic occlusion.
OCCLUSION_ONLY_VAL_KEYS = frozenset({
    "loss_reg_comp", "comp_pixel_ratio", "loss_covis", "covis_pos_ratio", "metric_depth_absrel_recovery",
    "loss_photo_comp", "photo_oob_frac", "photo_masked_frac",
})


def val_pass_keys(keys, tag: Optional[str]):
    """Keys logged for one validation pass: the clean pass drops OCCLUSION_ONLY_VAL_KEYS."""
    if tag and tag.endswith("/clean"):
        return [k for k in keys if k not in OCCLUSION_ONLY_VAL_KEYS]
    return list(keys)


def chunk_batch_for_accum_steps(batch: Mapping, accum_steps: int) -> List[Mapping]:
    """Splits a batch into smaller chunks for gradient accumulation.

    When batch size B < accum_steps, splitting yields empty chunks; an empty
    batch reaching SDPA aborts with `CUDA error: invalid configuration argument`.
    Drop them — the consumer derives the accum divisor and no_sync boundary from
    len() of the returned list, so fewer chunks stays consistent.
    """
    if accum_steps == 1:
        return [batch]
    chunks = [get_chunk_from_data(batch, i, accum_steps) for i in range(accum_steps)]
    return [c for c in chunks if c["images"].shape[0] > 0]


def is_sequence_of_primitives(data: Any) -> bool:
    """Checks if data is a sequence of primitive types (str, int, float, bool)."""
    return (
        isinstance(data, Sequence)
        and not isinstance(data, str)
        and len(data) > 0
        and isinstance(data[0], (str, int, float, bool))
    )


def get_chunk_from_data(data: Any, chunk_id: int, num_chunks: int) -> Any:
    """
    Recursively splits tensors and sequences within a data structure into chunks.

    Args:
        data: The data structure to split (e.g., a dictionary of tensors).
        chunk_id: The index of the chunk to retrieve.
        num_chunks: The total number of chunks to split the data into.

    Returns:
        A chunk of the original data structure.
    """
    if isinstance(data, torch.Tensor) or is_sequence_of_primitives(data):
        # either a tensor or a list of primitive objects
        # ceil/floor split so the remainder is distributed instead of dropped
        # (len // num_chunks scaling silently discarded trailing samples)
        start = len(data) * chunk_id // num_chunks
        end = len(data) * (chunk_id + 1) // num_chunks
        return data[start:end]
    elif isinstance(data, Mapping):
        return {
            key: get_chunk_from_data(value, chunk_id, num_chunks)
            for key, value in data.items()
        }
    elif isinstance(data, str):
        # NOTE: this is a hack to support string keys in the batch
        return data
    elif isinstance(data, Sequence):
        return [get_chunk_from_data(value, chunk_id, num_chunks) for value in data]
    else:
        return data
