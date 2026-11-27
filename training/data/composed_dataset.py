# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from abc import ABC

from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig
import torch
import random
import numpy as np
from torch.utils.data import Dataset
from torch.utils.data import ConcatDataset
import bisect
import hashlib
import logging
from .dataset_util import *
from .track_util import *
from .augmentation import get_image_augmentation, OcclusionAugmentor, fill_occluded


# Redraws (same dataset, new random sequence) after a failed base-dataset sample; training only.
MAX_SAMPLE_RETRIES = 5
PER_FRAME_KEYS = ("images", "depths", "extrinsics", "intrinsics", "cam_points", "world_points", "point_masks")


def check_batch(batch, num_frames):
    """Reject incomplete / misaligned base-dataset samples before they reach collation.

    Every per-frame field has num_frames entries in the same frame order, frame ids are
    distinct (a repeated frame would act as its own "other input view" in recovery_mask),
    and all frames share one image shape that depth / points / masks match.
    """
    ids = np.asarray(batch["ids"]).tolist()
    if len(ids) != num_frames or len(set(ids)) != num_frames:
        raise ValueError(f"ids {ids}: expected {num_frames} distinct frames")
    for key in PER_FRAME_KEYS:
        if batch.get(key) is None or len(batch[key]) != num_frames:
            raise ValueError(f"'{key}' has {len(batch.get(key) or [])} frames, expected {num_frames}")
    hw = batch["images"][0].shape[:2]
    for i in range(num_frames):
        if batch["images"][i].shape[:2] != hw or batch["depths"][i].shape != hw \
                or batch["point_masks"][i].shape != hw or batch["world_points"][i].shape != (*hw, 3):
            raise ValueError(f"frame {i}: shapes differ from {hw}")
        for key in ("dynamic_masks", "rgb_target_valid"):
            if batch.get(key) is not None and (len(batch[key]) != num_frames or batch[key][i].shape != hw):
                raise ValueError(f"frame {i}: {key} misaligned")


class ComposedDataset(Dataset, ABC):
    """
    Composes multiple base datasets and applies common configurations.

    This dataset provides a flexible way to combine multiple base datasets while
    applying shared augmentations, track generation, and other processing steps.
    It handles image normalization, tensor conversion, and other preparations
    needed for training computer vision models with sequences of images.
    """

    def __init__(self, dataset_configs: ListConfig, common_config: DictConfig, **kwargs):
        """
        Initializes the ComposedDataset.

        Args:
            dataset_configs (dict): List of Hydra configurations for base datasets.
            common_config (dict): Shared configurations (augs, tracks, mode, etc.).
            **kwargs: Additional arguments (unused).
        """
        base_dataset_list = []

        # Instantiate each base dataset with common configuration
        for baseset_dict in dataset_configs:
            baseset = instantiate(baseset_dict, common_conf=common_config)
            base_dataset_list.append(baseset)

        # Use custom concatenation class that supports tuple indexing
        self.base_dataset = TupleConcatDataset(base_dataset_list, common_config)

        # --- Augmentation Settings ---
        # Controls whether to apply identical color jittering across all frames in a sequence
        self.cojitter = common_config.augs.cojitter
        # Probability of frame-specific jitter when cojitter is on (0.0 = always shared across views)
        self.cojitter_ratio = common_config.augs.cojitter_ratio
        # Photometric augmentations (color jitter, grayscale, gaussian blur); None when all are off
        self.image_aug = get_image_augmentation(
            color_jitter=common_config.augs.color_jitter,
            gray_scale=common_config.augs.gray_scale,
            gau_blur=common_config.augs.gau_blur,
        )

        self.occlusion_aug = None
        occ_conf = getattr(common_config.augs, "occlusion", None)
        # Validation builds the augmentor whenever the block is present: the occluded validation
        # pass (val_occlusion) measures every arm on the same masks, independent of whether that
        # arm trains with occlusion.
        if occ_conf is not None and (getattr(occ_conf, "enabled", False) or not common_config.training):
            self.occlusion_aug = OcclusionAugmentor(occ_conf)
        # G-pure: 每个合格像素的来源帧 (GT 固定), 在原始自洽几何下与 recovery_mask 一起算
        self.support_views = bool(getattr(occ_conf, "support_views", False)) if occ_conf is not None else False
        # Set by the trainer between validation passes: False = clean inputs, True = deterministic
        # occlusion seeded by the sample itself (see _val_occlusion_seed).
        self.val_occlusion = False

        # --- Optional Fixed Settings (useful for debugging) ---
        # Force each sequence to have exactly this many images (if > 0)
        self.fixed_num_images = common_config.fix_img_num
        # Force a specific aspect ratio for all images
        self.fixed_aspect_ratio = common_config.fix_aspect_ratio

        # --- Track Settings ---
        # Whether to include point tracks in the output
        self.load_track = common_config.load_track
        # Number of point tracks to include per sequence
        self.track_num = common_config.track_num

        # --- Mode Settings ---
        # Whether the dataset is being used for training (affects augmentations)
        self.training = common_config.training
        self.common_config = common_config

        self.total_samples = len(self.base_dataset)

    def __len__(self):
        """Returns the total number of sequences in the dataset."""
        return self.total_samples

    def __getitem__(self, idx_tuple):
        """
        Retrieves a data sample (sequence) from the dataset.

        Loads raw data, converts to PyTorch tensors, applies augmentations,
        and prepares tracks if enabled.

        Args:
            idx_tuple (tuple): a tuple of (seq_idx, num_images, aspect_ratio)

        Returns:
            dict: A dictionary containing the sequence data (images, poses, tracks, etc.).
        """
        # If fixed settings are provided, override the tuple values
        if self.fixed_num_images > 0:
            seq_idx = idx_tuple[0] if isinstance(idx_tuple, tuple) else idx_tuple
            idx_tuple = (seq_idx, self.fixed_num_images, self.fixed_aspect_ratio)

        # Retrieve the raw data batch from the appropriate base dataset
        batch = self.base_dataset[idx_tuple]
        seq_name = batch["seq_name"]

        # --- Data Conversion and Preparation ---
        # Convert numpy arrays to tensors
        images = torch.from_numpy(
            np.stack(batch["images"]).astype(np.float32)
        ).contiguous()
        # Normalize images from [0, 255] to [0, 1]
        images = images.permute(0, 3, 1, 2).to(torch.get_default_dtype()).div(255)

        # Convert other data to tensors with appropriate types
        depths = torch.from_numpy(np.stack(batch["depths"]).astype(np.float32))
        extrinsics = torch.from_numpy(np.stack(batch["extrinsics"]).astype(np.float32))
        intrinsics = torch.from_numpy(np.stack(batch["intrinsics"]).astype(np.float32))
        cam_points = torch.from_numpy(np.stack(batch["cam_points"]).astype(np.float32))
        world_points = torch.from_numpy(
            np.stack(batch["world_points"]).astype(np.float32)
        )
        point_masks = torch.from_numpy(
            np.stack(batch["point_masks"])
        )  # Mask indicating valid depths / world points / cam points per frame
        ids = torch.from_numpy(
            batch["ids"]
        )  # Frame indices sampled from the original sequence

        # --- Apply Color Augmentation (training mode only; off by default) ---
        if self.training and self.image_aug is not None:
            if self.cojitter and random.random() >= self.cojitter_ratio:
                # Apply the same color jittering transformation to all frames
                images = self.image_aug(images)
            else:
                # Apply different color jittering to each frame individually
                for aug_img_idx in range(len(images)):
                    images[aug_img_idx] = self.image_aug(images[aug_img_idx])

        # --- Occlusion Augmentation (NEW) ---
        S, _, H, W = images.shape
        # D = region the dataset says must be excluded (KITTI-360 moving objects; depth GT under
        # it is the static background). It is part of the final mask M in EVERY branch and mean-
        # filled like any occlusion, so the raw foreground RGB never reaches the model input.
        dyn = batch.get("dynamic_masks")
        dyn = torch.from_numpy(np.stack(dyn)).bool() if dyn is not None else None
        # rgb_target_valid: the target-view RGB shows the surface the geometry GT describes
        # (False under D: the RGB there is the car, not the background). completion uses
        # recovery_mask ∧ rgb_target_valid; recovery_mask itself stays geometric.
        rgb_valid = batch.get("rgb_target_valid")
        rgb_valid = torch.from_numpy(np.stack(rgb_valid)).bool() if rgb_valid is not None \
            else torch.ones(S, H, W, dtype=torch.bool)
        clean_images = images.clone() if dyn is not None else images  # C*: occlusion 前的快照
        # Datasets without a safe occlusion-recovery target (VKITTI, see vkitti.py) opt out.
        occlude = self.training or self.val_occlusion
        if occlude and self.occlusion_aug is not None and batch.get("allow_occlusion", True):
            clean_images = images.clone()  # C*: photometric aug(若开启)后、occlusion 前的快照
            # mean-fill M → occluded input; 几何在归一化前的原始自洽坐标下判定输入共视
            args = (images, depths, extrinsics, intrinsics, world_points, point_masks)
            if self.training:
                images, occ_mask, recovery_mask = self.occlusion_aug(*args, base_occ=dyn)
            else:
                images, occ_mask, recovery_mask = _with_isolated_rng(
                    _val_occlusion_seed(seq_name, batch["ids"]),
                    lambda: self.occlusion_aug(*args, base_occ=dyn))
        else:
            # no synthetic occlusion (disabled / validation): still exclude D; no recovery labels
            occ_mask = dyn.clone() if dyn is not None else torch.zeros(S, H, W, dtype=torch.bool)
            images = fill_occluded(images, occ_mask, getattr(self.occlusion_aug, "mean", None))
            recovery_mask = torch.zeros(S, H, W, dtype=torch.bool)

        # --- Prepare Final Sample Dictionary ---
        sample = {
            "seq_name": seq_name,
            "ids": ids,
            "images": images,  # occluded(eval 时 == 原图)
            "clean_images": clean_images,  # NEW: CompletionHead 的 C*
            "occlusion_mask": occ_mask,  # NEW: 唯一遮挡信息源, [S,H,W] bool
            "recovery_mask": recovery_mask,  # 跨视图恢复监督合格像素 occ ∧ GT 有效 ∧ 输入共视
            "rgb_target_valid": rgb_valid,  # 目标视角 RGB 是几何 GT 那个表面 (completion 用)
            "depths": depths,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_masks,
        }

        if self.support_views:
            from .occlusion.recovery import support_views
            z_tol = float(getattr(self.occlusion_aug, "z_tol", 0.05)) if self.occlusion_aug is not None else 0.05
            # int32 位掩码只能表示 31 个来源帧; 超出时直接报错, 不静默丢来源 (当前 max_img_per_gpu = 24)
            assert S <= 31, f"support_views 以 int32 存储, 最多 31 帧, 当前 {S}"
            sample["support_views"] = support_views(
                world_points, extrinsics, intrinsics, depths, point_masks.bool() & ~occ_mask & rgb_valid,
                recovery_mask & rgb_valid, z_tol=z_tol).int()  # [S,H,W] 位掩码 (S ≤ 31)

        # --- Track Processing (if enabled) ---
        if self.load_track:
            if batch.get("tracks") is not None:  # 多数 base dataset (vkitti/co3d) 不带 tracks 键 → on-the-fly 合成
                # Use pre-computed tracks from the dataset
                tracks = torch.from_numpy(np.stack(batch["tracks"]).astype(np.float32))
                track_vis_mask = torch.from_numpy(
                    np.stack(batch["track_masks"]).astype(bool)
                )

                # Sample a subset of tracks randomly
                valid_indices = torch.where(track_vis_mask[0])[0]
                if len(valid_indices) >= self.track_num:
                    # If we have enough tracks, sample without replacement
                    sampled_indices = valid_indices[torch.randperm(len(valid_indices))][
                        : self.track_num
                    ]
                else:
                    # If not enough tracks, sample with replacement (allow duplicates)
                    sampled_indices = valid_indices[
                        torch.randint(
                            0,
                            len(valid_indices),
                            (self.track_num,),
                            dtype=torch.int64,
                            device=valid_indices.device,
                        )
                    ]

                # Extract the sampled tracks and their masks
                tracks = tracks[:, sampled_indices, :]
                track_vis_mask = track_vis_mask[:, sampled_indices]
                track_positive_mask = torch.ones(track_vis_mask.shape[1]).bool()

            else:
                # Generate tracks on-the-fly using depth information
                # This creates synthetic tracks based on the 3D information available
                tracks, track_vis_mask, track_positive_mask = build_tracks_by_depth(
                    extrinsics,
                    intrinsics,
                    world_points,
                    depths,
                    point_masks,
                    images,
                    target_track_num=self.track_num,
                    seq_name=seq_name,
                )

            # Add track information to the sample dictionary
            sample["tracks"] = tracks
            sample["track_vis_mask"] = track_vis_mask
            sample["track_positive_mask"] = track_positive_mask

        return sample


def _val_occlusion_seed(seq_name, ids) -> int:
    """Validation masks depend only on the sample (sequence + frames), so every arm, checkpoint and
    pass sees the same occlusion for the same validation sample."""
    key = f"{seq_name}|{','.join(str(int(i)) for i in np.asarray(ids).tolist())}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


def _with_isolated_rng(seed, fn):
    """Run fn under a fixed seed and restore the python / numpy / torch RNG states afterwards, so the
    occluded validation pass draws exactly the same base samples as the clean pass."""
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        return fn()
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])


class TupleConcatDataset(ConcatDataset):
    """
    A custom ConcatDataset that supports indexing with a tuple.

    Standard PyTorch ConcatDataset only accepts an integer index. This class extends
    that functionality to allow passing a tuple like (sample_idx, num_images, aspect_ratio),
    where the first element is used to determine which sample to fetch, and the full
    tuple is passed down to the selected dataset's __getitem__ method.

    It also supports an option to randomly sample across all datasets, ignoring the
    provided index. This is useful during training when shuffling the entire dataset
    might cause memory issues due to duplicating dictionaries. If doing this, you can
    set pytorch's dataloader shuffle to False.
    """

    def __init__(self, datasets, common_config):
        """
        Initialize the TupleConcatDataset.

        Args:
            datasets (iterable): An iterable of PyTorch Dataset objects to concatenate.
            common_config (dict): Common configuration dict, used to check for random sampling.
        """
        super().__init__(datasets)
        # If True, ignores the input index and samples randomly across all datasets
        # This provides an alternative to dataloader shuffling for large datasets
        self.inside_random = common_config.inside_random
        self.training = common_config.training
        # Validation per dataset: when set, every sample comes from datasets[only_dataset]
        # (the sequence inside it is still drawn as usual).
        self.only_dataset = None

    def __getitem__(self, idx):
        # Validation: draw the sequence (inside_random) and its frames under a seed fixed by the sampler's
        # index tuple, so the validation set does not depend on the number of workers, which worker gets
        # which batch, or what that worker drew before.
        if self.training or not isinstance(idx, tuple):
            return self._getitem(idx)
        key = "val|{}|{}|{}|{}".format(self.only_dataset, int(idx[0]), int(idx[1]), float(idx[2]))
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
        return _with_isolated_rng(seed, lambda: self._getitem(idx))

    def _getitem(self, idx):
        """
        Retrieves an item using either an integer index or a tuple index.

        Args:
            idx (int or tuple): The index. If tuple, the first element is the sequence
                               index across the concatenated datasets, and the rest are
                               passed down. If int, it's treated as the sequence index.

        Returns:
            The item returned by the underlying dataset's __getitem__ method.

        Raises:
            ValueError: If the index is out of range or the tuple doesn't have exactly 3 elements.
        """
        idx_tuple = None
        if isinstance(idx, tuple):
            idx_tuple = idx
            idx = idx_tuple[0]  # Extract the sequence index

        # Override index with random value if inside_random is enabled
        if self.inside_random:
            total_len = self.cumulative_sizes[-1]
            idx = random.randint(0, total_len - 1)

        # Handle negative indices
        if idx < 0:
            if -idx > len(self):
                raise ValueError(
                    "absolute value of index should not exceed dataset length"
                )
            idx = len(self) + idx

        # Find which dataset the index belongs to
        if self.only_dataset is not None:
            dataset_idx = self.only_dataset
            sample_idx = idx % len(self.datasets[dataset_idx])
        else:
            dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
            if dataset_idx == 0:
                sample_idx = idx
            else:
                sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]

        # Create the tuple to pass to the underlying dataset
        if len(idx_tuple) == 3:
            idx_tuple = (sample_idx,) + idx_tuple[1:]
        else:
            raise ValueError("Tuple index must have exactly three elements")

        return self._get_checked(self.datasets[dataset_idx], idx_tuple)

    def _get_checked(self, dataset, idx_tuple):
        """
        Fetch a complete, consistent sample. A bad sample (unreadable file, wrong shape,
        too few distinct frames, ...) is redrawn from the SAME dataset with a new random
        sequence index (dataset mix unchanged; reproducible under the worker seed), at most
        MAX_SAMPLE_RETRIES times in training. Validation never replaces a sample. When the
        retries run out the error is raised with all reasons, so systematic failures stop
        training (torchrun then tears down all ranks) instead of looping.
        """
        seq_idx, num_frames, aspect = idx_tuple
        name = type(dataset).__name__
        retries = MAX_SAMPLE_RETRIES if self.training else 0
        errors = []
        for attempt in range(retries + 1):
            try:
                batch = dataset[(seq_idx, num_frames, aspect)]
                check_batch(batch, num_frames)
                return batch
            except MemoryError:
                raise
            except Exception as e:
                errors.append(f"{type(e).__name__}: {e}")
                logging.warning(f"[data] {name} seq_idx={seq_idx} S={num_frames} attempt {attempt + 1}: {errors[-1]}")
                seq_idx = random.randrange(len(dataset))
        raise RuntimeError(f"{name}: {len(errors)} failed attempts for S={num_frames}: " + " | ".join(errors))
