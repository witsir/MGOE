# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import gc
import logging
import os
from typing import Callable, Optional

from hydra.utils import instantiate
from omegaconf import DictConfig
import random
import numpy as np
from torch.utils.data import (
    DataLoader,
    Dataset,
    DistributedSampler,
    IterableDataset,
    Sampler,
)
from abc import ABC, abstractmethod

from .worker_fn import get_worker_init_fn


def _private_writable_gib(pid="self"):
    """Size of the private writable mappings of a process: what a fork charges again under strict overcommit."""
    tot, cur = 0, False
    with open(f"/proc/{pid}/smaps") as f:
        for line in f:
            p = line.split()
            if len(p) >= 5 and "-" in p[0] and len(p[1]) == 4:
                cur = p[1][1] == "w" and p[1][3] == "p"
            elif cur and p[0] == "Size:":
                tot += int(p[1])
    return tot / 2**20


def commit_capped_workers(requested, local_world=None, safety=0.7, reserve_gib=40.0):
    """Cap DataLoader workers on strict-overcommit nodes (vm.overcommit_memory=2).

    Every forked worker is charged the parent's private writable memory again; when Committed_AS reaches
    CommitLimit, forks fail (ENOMEM) and tmpfs page faults SIGBUS (2026-10-16/18 crashes). Allow at most what fits
    in safety * (CommitLimit - Committed_AS - reserve) shared by the ranks of this node. Returns (workers, info).
    """
    if requested <= 0:
        return requested, None
    try:
        with open("/proc/sys/vm/overcommit_memory") as f:
            if f.read().strip() != "2":
                return requested, None
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                mem[k] = int(v.split()[0]) / 2**20
        per_worker = max(_private_writable_gib(), 1.0)
    except (OSError, ValueError, KeyError):
        return requested, None
    local_world = local_world or int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    headroom = mem["CommitLimit"] - mem["Committed_AS"] - reserve_gib
    allowed = int(safety * headroom / (per_worker * local_world))
    workers = max(1, min(requested, allowed))
    info = dict(requested=requested, workers=workers, per_worker_gib=round(per_worker, 2), local_world=local_world,
                commit_limit_gib=round(mem["CommitLimit"], 1), committed_gib=round(mem["Committed_AS"], 1))
    return workers, info


# 叫这个名字有点误导人, 叫 DynamicLoaderBuilder 可能更好, 因为它不是一个Dataset, 而是一个构建DataLoader的类
class DynamicTorchDataset(ABC):
    def __init__(
        self,
        dataset: DictConfig,
        common_config: DictConfig,
        num_workers: int,
        shuffle: bool,
        pin_memory: bool,
        drop_last: bool = True,
        collate_fn: Optional[Callable] = None,
        worker_init_fn: Optional[Callable] = None,
        persistent_workers: bool = False,
        seed: int = 42,
        max_img_per_gpu: int = 24,
        multiprocessing_context: Optional[str] = None,
    ) -> None:
        self.dataset_config = dataset
        self.common_config = common_config
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.worker_init_fn = worker_init_fn
        self.persistent_workers = persistent_workers
        self.seed = seed
        self.max_img_per_gpu = max_img_per_gpu
        # None = platform default (fork). "forkserver" workers do not inherit the trainer process's private
        # memory, which under strict overcommit (vm.overcommit_memory=2) is charged again for every forked worker.
        self.multiprocessing_context = multiprocessing_context

        # Instantiate the dataset
        self.dataset = instantiate(
            dataset, common_config=common_config, _recursive_=False
        )

        # Extract aspect ratio and image number ranges from the configuration
        self.aspect_ratio_range = common_config.augs.aspects  # e.g., [0.5, 1.0]
        self.image_num_range = common_config.img_nums  # e.g., [2, 24]

        # Validate the aspect ratio and image number ranges
        if (
            len(self.aspect_ratio_range) != 2
            or self.aspect_ratio_range[0] > self.aspect_ratio_range[1]
        ):
            raise ValueError(
                f"aspect_ratio_range must be [min, max] with min <= max, got {self.aspect_ratio_range}"
            )
        if (
            len(self.image_num_range) != 2
            or self.image_num_range[0] < 1
            or self.image_num_range[0] > self.image_num_range[1]
        ):
            raise ValueError(
                f"image_num_range must be [min, max] with 1 <= min <= max, got {self.image_num_range}"
            )

        # Create samplers
        self.sampler = DynamicDistributedSampler(
            self.dataset, seed=seed, shuffle=shuffle
        )
        self.batch_sampler = DynamicBatchSampler(
            self.sampler,
            self.aspect_ratio_range,
            self.image_num_range,
            seed=seed,
            max_img_per_gpu=max_img_per_gpu,
        )

    def get_loader(self, epoch):
        print("Building dynamic dataloader with epoch:", epoch)

        # Set the epoch for the sampler
        self.sampler.set_epoch(epoch)
        if hasattr(self.dataset, "epoch"):
            self.dataset.epoch = epoch
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

        # Workers fork the trainer process: on strict-overcommit nodes keep their total commit within the limit.
        gc.collect()
        num_workers, info = commit_capped_workers(self.num_workers)
        if info is not None and num_workers < self.num_workers:
            logging.warning(f"[data] DataLoader workers capped by commit headroom: {info}")

        # Create and return the dataloader
        return DataLoader(
            self.dataset,
            num_workers=num_workers,
            pin_memory=self.pin_memory,
            batch_sampler=self.batch_sampler,
            collate_fn=self.collate_fn,
            persistent_workers=self.persistent_workers,
            multiprocessing_context=self.multiprocessing_context if num_workers > 0 else None,
            worker_init_fn=get_worker_init_fn(
                seed=self.seed,
                num_workers=num_workers,
                epoch=epoch,
                worker_init_fn=self.worker_init_fn,
            ),
        )


class DynamicBatchSampler(Sampler):
    """
    A custom batch sampler that dynamically adjusts batch size, aspect ratio, and image number
    for each sample. Batches within a sample share the same aspect ratio and image number.
    """

    def __init__(
        self,
        sampler,
        aspect_ratio_range,
        image_num_range,
        epoch=0,
        seed=42,
        max_img_per_gpu=24,
    ):
        """
        Initializes the dynamic batch sampler.

        Args:
            sampler: Instance of DynamicDistributedSampler.
            aspect_ratio_range: List containing [min_aspect_ratio, max_aspect_ratio].
            image_num_range: List containing [min_images, max_images] per sample.
            epoch: Current epoch number.
            seed: Random seed for reproducibility.
            max_img_per_gpu: Maximum number of images to fit in GPU memory.
        """
        self.sampler = sampler
        self.aspect_ratio_range = aspect_ratio_range
        self.image_num_range = image_num_range
        self.rng = random.Random()

        # Uniformly sample from the range of possible image numbers
        # For any image number, the weight is 1.0 (uniform sampling). You can set any different weights here.
        self.image_num_weights = {
            num_images: 1.0
            for num_images in range(image_num_range[0], image_num_range[1] + 1)
        }

        # Possible image numbers, e.g., [2, 3, 4, ..., 24]
        self.possible_nums = np.array(
            [
                n
                for n in self.image_num_weights.keys()
                if self.image_num_range[0] <= n <= self.image_num_range[1]
            ]
        )

        # Normalize weights for sampling
        weights = [self.image_num_weights[n] for n in self.possible_nums]
        self.normalized_weights = np.array(weights) / sum(weights)

        # Maximum image number per GPU
        self.max_img_per_gpu = max_img_per_gpu

        # Set the epoch for the sampler
        self.set_epoch(epoch + seed)

    def set_epoch(self, epoch):
        """
        Sets the epoch for this sampler, affecting the random sequence.

        Args:
            epoch: The epoch number.
        """
        self.sampler.set_epoch(epoch)
        self.epoch = epoch
        self.rng.seed(epoch * 100)

    def __iter__(self):
        """
        Yields batches of samples with synchronized dynamic parameters.

        Returns:
            Iterator yielding batches of indices with associated parameters.
        """
        sampler_iterator = iter(self.sampler)

        while True:
            try:
                # Sample random image number and aspect ratio
                random_image_num = int(
                    np.random.choice(self.possible_nums, p=self.normalized_weights)
                )
                # img_nums 上限可能超过 max_img_per_gpu (小显存卡); 不 clamp 的话下面
                # batch_size = max(1, budget // S) 会放行 S > budget 的单序列巨型 batch
                random_image_num = min(random_image_num, self.max_img_per_gpu)
                random_aspect_ratio = round(
                    self.rng.uniform(
                        self.aspect_ratio_range[0], self.aspect_ratio_range[1]
                    ),
                    2,
                )

                # Update sampler parameters
                self.sampler.update_parameters(
                    aspect_ratio=random_aspect_ratio, image_num=random_image_num
                )

                # Calculate batch size based on max images per GPU and current image number
                batch_size = self.max_img_per_gpu / random_image_num
                batch_size = np.floor(batch_size).astype(int)
                batch_size = max(1, batch_size)  # Ensure batch size is at least 1

                # Collect samples for the current batch
                current_batch = []
                for _ in range(batch_size):
                    try:
                        item = next(
                            sampler_iterator
                        )  # item is (idx, aspect_ratio, image_num)
                        current_batch.append(item)
                    except StopIteration:
                        break  # No more samples

                if not current_batch:
                    break  # No more data to yield

                yield current_batch

            except StopIteration:
                break  # End of sampler's iterator

    def __len__(self):
        # Return a large dummy length
        return 1000000


class DynamicDistributedSampler(DistributedSampler):
    """
    Extends PyTorch's DistributedSampler to include dynamic aspect_ratio and image_num
    parameters, which can be passed into the dataset's __getitem__ method.
    """

    def __init__(
        self,
        dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
    ):
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
        self.aspect_ratio = None
        self.image_num = None

    def __iter__(self):
        """
        Yields a sequence of (index, image_num, aspect_ratio).
        Relies on the parent class's logic for shuffling/distributing
        the indices across replicas, then attaches extra parameters.
        """
        indices_iter = super().__iter__()

        for idx in indices_iter:
            yield (
                idx,
                self.image_num,
                self.aspect_ratio,
            )

    def update_parameters(self, aspect_ratio, image_num):
        """
        Updates dynamic parameters for each new epoch or iteration.

        Args:
            aspect_ratio: The aspect ratio to set.
            image_num: The number of images to set.
        """
        self.aspect_ratio = aspect_ratio
        self.image_num = image_num
