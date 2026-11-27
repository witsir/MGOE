# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
from PIL import Image, ImageFile

from torch.utils.data import Dataset
from .dataset_util import *

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True


class BaseDataset(Dataset):
    """
    Base dataset class for VGGT and VGGSfM training.

    This abstract class handles common operations like image resizing,
    augmentation, and coordinate transformations. Concrete dataset
    implementations should inherit from this class.

    Attributes:
        img_size: Target image size (typically the width)
        patch_size: Size of patches for vit
        augs.scales: Scale range for data augmentation [min, max]
        rescale: Whether to rescale images
        rescale_aug: Whether to apply augmentation during rescaling
        landscape_check: Whether to handle landscape vs portrait orientation
    """

    def __init__(
        self,
        common_conf,
    ):
        """
        Initialize the base dataset with common configuration.

        Args:
            common_conf: Configuration object with the following properties, shared by all datasets:
                - img_size: Default is 518
                - patch_size: Default is 14
                - augs.scales: Default is [0.8, 1.2]
                - rescale: Default is True
                - rescale_aug: Default is True
                - landscape_check: Default is True
        """
        super().__init__()
        self.img_size = common_conf.img_size
        self.patch_size = common_conf.patch_size
        self.aug_scale = common_conf.augs.scales
        self.rescale = common_conf.rescale
        self.rescale_aug = common_conf.rescale_aug
        self.landscape_check = common_conf.landscape_check

    def __len__(self):
        return self.len_train

    def __getitem__(self, idx_N):
        """
        Get an item from the dataset.

        Args:
            idx_N: Tuple containing (seq_index, img_per_seq, aspect_ratio)

        Returns:
            Dataset item as returned by get_data()
        """
        seq_index, img_per_seq, aspect_ratio = idx_N
        return self.get_data(
            seq_index=seq_index, img_per_seq=img_per_seq, aspect_ratio=aspect_ratio
        )

    def get_data(self, seq_index=None, seq_name=None, ids=None, aspect_ratio=1.0):
        """
        Abstract method to retrieve data for a given sequence.

        Args:
            seq_index (int, optional): Index of the sequence
            seq_name (str, optional): Name of the sequence
            ids (list, optional): List of frame IDs
            aspect_ratio (float, optional): Target aspect ratio.

        Returns:
            Dataset-specific data

        Raises:
            NotImplementedError: This method must be implemented by subclasses
        """
        raise NotImplementedError(
            "This is an abstract method and should be implemented in the subclass, i.e., each dataset should implement its own get_data method."
        )

    def get_target_shape(self, aspect_ratio):
        """
        Calculate the target shape based on the given aspect ratio.

        Args:
            aspect_ratio: Target aspect ratio

        Returns:
            numpy.ndarray: Target image shape [height, width]
        """
        short_size = int(self.img_size * aspect_ratio)
        small_size = self.patch_size

        # ensure the input shape is friendly to vision transformer
        if short_size % small_size != 0:
            short_size = (short_size // small_size) * small_size

        image_shape = np.array([short_size, self.img_size])
        return image_shape

    def process_one_image(
        self,
        image,
        depth_map,
        extri_opencv,
        intri_opencv,
        target_image_shape,
        track=None,
        filepath=None,
        safe_bound=4,
    ):
        """
        Process a single image and its associated data.

        Pipeline (geometry stays consistent at every step):
          1. Training only: crop each side around the principal point to a random
             fraction sampled in `scales` and capped at 1.0 (scale augmentation).
          2. Optionally swap the target to portrait (landscape_check).
          3. Resize to slightly larger than the target (resize_image_depth_and_intrinsic).
          4. Crop exactly to the target shape around the principal point.
          5. Optionally rotate by 90 degrees, then back-project depth to 3D points.

        Inputs are not modified: crops return views and every later step builds new arrays.

        Args:
            image (numpy.ndarray): (H, W, 3) image
            depth_map (numpy.ndarray): (H, W) depth map
            extri_opencv (numpy.ndarray): 3x4 camera-from-world extrinsic (OpenCV)
            intri_opencv (numpy.ndarray): 3x3 intrinsic (OpenCV)
            target_image_shape (numpy.ndarray): target (height, width)
            track (numpy.ndarray, optional): (N, 2) pixel coordinates. Defaults to None.
            filepath (str, optional): file path for warnings. Defaults to None.
            safe_bound (int, optional): resize margin in pixels. Defaults to 4.

        Returns:
            tuple: (
                image (numpy.ndarray): Processed image,
                depth_map (numpy.ndarray): Processed depth map,
                extri_opencv (numpy.ndarray): Updated extrinsic matrix,
                intri_opencv (numpy.ndarray): Updated intrinsic matrix,
                world_coords_points (numpy.ndarray): 3D points in world coordinates,
                cam_coords_points (numpy.ndarray): 3D points in camera coordinates,
                point_mask (numpy.ndarray): Boolean mask of valid points,
                track (numpy.ndarray, optional): Updated tracking information
            )
        """
        extri_opencv = np.copy(extri_opencv)
        if track is not None:
            track = np.copy(track)  # the crops shift it in place

        # 1. Random scale augmentation (upstream VGGT): sample per axis in
        # [scales[0], scales[1]] and cap at 1.0, since scale > 1.0 would need padding.
        original_size = np.array(image.shape[:2])
        if self.training and self.aug_scale:
            random_h_scale, random_w_scale = np.random.uniform(
                self.aug_scale[0], self.aug_scale[1], 2
            )
            random_h_scale = min(random_h_scale, 1.0)
            random_w_scale = min(random_w_scale, 1.0)
            aug_size = original_size * np.array([random_h_scale, random_w_scale])
            aug_size = aug_size.astype(np.int32)
        else:
            aug_size = original_size

        image, depth_map, intri_opencv, track = crop_image_depth_and_intrinsic_by_pp(
            image, depth_map, intri_opencv, aug_size, track=track, filepath=filepath
        )

        # 2. Tall images may be trained as portrait (rotated back in step 5)
        target_shape = target_image_shape
        rotate_to_portrait = False
        if self.landscape_check:
            h, w = image.shape[:2]
            if (
                h > 1.25 * w
                and target_image_shape[0] != target_image_shape[1]
                and np.random.rand() > 0.5
            ):
                target_shape = np.array([target_image_shape[1], target_image_shape[0]])
                rotate_to_portrait = True

        # 3-4. Resize to a bit larger than the target, then crop exactly to it
        if self.rescale:
            image, depth_map, intri_opencv, track = resize_image_depth_and_intrinsic(
                image,
                depth_map,
                intri_opencv,
                target_shape,
                track=track,
                safe_bound=safe_bound,
                rescale_aug=self.rescale_aug,
            )
        image, depth_map, intri_opencv, track = crop_image_depth_and_intrinsic_by_pp(
            image,
            depth_map,
            intri_opencv,
            target_shape,
            track=track,
            filepath=filepath,
            strict=True,
        )

        # 5. Rotate back to landscape geometry if step 2 swapped the target
        if rotate_to_portrait:
            clockwise = np.random.rand() > 0.5
            image, depth_map, extri_opencv, intri_opencv, track = rotate_90_degrees(
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                clockwise=clockwise,
                track=track,
            )

        world_coords_points, cam_coords_points, point_mask = (
            depth_to_world_coords_points(depth_map, extri_opencv, intri_opencv)
        )

        return (
            image,
            depth_map,
            extri_opencv,
            intri_opencv,
            world_coords_points,
            cam_coords_points,
            point_mask,
            track,
        )

    @staticmethod
    def check_explicit_ids(ids, full_seq_num):
        """Caller-given frame ids are used as-is (never resampled); reject invalid requests."""
        ids = np.asarray(ids, dtype=np.int64)
        if len(set(ids.tolist())) != len(ids):
            raise ValueError(f"duplicate frame ids requested: {ids.tolist()}")
        if ids.min() < 0 or ids.max() >= full_seq_num:
            raise ValueError(f"frame ids out of range [0, {full_seq_num}): {ids.tolist()}")
        return ids

    def get_nearby_ids(self, ids, full_seq_num, expand_ratio=None, expand_range=None):
        """
        Sample a set of IDs from a sequence close to a given start index.
        For pose-similarity-based sampling, see get_pose_nearby_ids.

        You can specify the range either as a ratio of the number of input IDs
        or as a fixed integer window.


        Args:
            ids (list): Initial list of IDs. The first element is used as the anchor.
            full_seq_num (int): Total number of items in the full sequence.
            expand_ratio (float, optional): Factor by which the number of IDs expands
                around the start index. Default is 2.0 if neither expand_ratio nor
                expand_range is provided.
            expand_range (int, optional): Fixed number of items to expand around the
                start index. If provided, expand_ratio is ignored.

        Returns:
            numpy.ndarray: Array of sampled IDs, with the first element being the
                original start index.

        Examples:
            # Using expand_ratio (default behavior)
            # If ids=[100,101,102] and full_seq_num=200, with expand_ratio=2.0,
            # expand_range = int(3 * 2.0) = 6, so IDs sampled from [94...106] (if boundaries allow).

            # Using expand_range directly
            # If ids=[100,101,102] and full_seq_num=200, with expand_range=10,
            # IDs are sampled from [90...110] (if boundaries allow).

        Raises:
            ValueError: If no IDs are provided, or the sequence has fewer than len(ids) frames.

        OCCAM: frames are distinct (no replacement, anchor never redrawn); duplicates would let a
        frame's own copy count as "another input view" in recovery_mask. If the window holds
        fewer than len(ids) - 1 other frames it is doubled until it does.
        """
        if len(ids) == 0:
            raise ValueError("No IDs provided.")
        if full_seq_num < len(ids):
            raise ValueError(f"sequence has {full_seq_num} frames, {len(ids)} distinct requested")

        if expand_range is None and expand_ratio is None:
            expand_ratio = 2.0  # Default behavior

        total_ids = len(ids)
        start_idx = ids[0]

        # Determine the actual expand_range
        if expand_range is None:
            # Use ratio to determine range
            expand_range = int(total_ids * expand_ratio)

        expand_range = max(expand_range, 1)
        while True:
            low_bound = max(0, start_idx - expand_range)
            high_bound = min(full_seq_num, start_idx + expand_range)
            valid_range = np.arange(low_bound, high_bound)
            valid_range = valid_range[valid_range != start_idx]
            if len(valid_range) >= total_ids - 1:
                break
            expand_range *= 2

        # Sample 'total_ids - 1' distinct items besides the start_idx
        sampled_ids = np.random.choice(valid_range, size=(total_ids - 1), replace=False)

        # Insert the start_idx at the beginning
        result_ids = np.insert(sampled_ids, 0, start_idx)

        return result_ids

    def get_pose_nearby_ids(
        self, ids, extrinsics, pose_expand_ratio=4, k_min=24
    ):
        """
        Sample IDs from the frames closest to an anchor in camera-pose space.

        Pose-similarity counterpart of get_nearby_ids, for sequences where
        index adjacency does not imply viewpoint adjacency (e.g. orbit videos
        revisiting the same viewpoint across loops, or unordered collections).
        Distance follows the formula described by the VGGT authors
        (facebookresearch/vggt issue #82): normalized rotation angle plus
        translation difference, dist = arccos((tr(R_a^T R_b) - 1) / 2) / pi
        + ||t_a - t_b||, with translations pre-scaled by the mean ||t|| of
        the sequence. Computed on the fly, O(N) per call.

        The translation term uses camera-from-world t, not camera centers.
        The adaptive K below is a local choice for short sequences, not an
        exact reproduction of the checkpoint's training sampler. K is capped
        at the sequence length, so large view sets lose the nearby constraint.
        Other views are distinct and never repeat the anchor (OCCAM).
        Pose proximity does not establish pixelwise visibility; OCCAM's new
        data recipe needs that check separately (see training/data/README.md).

        Args:
            ids (list): Initial list of IDs. The first element is used as the anchor.
            extrinsics (np.ndarray): (N, 3, 4) or (N, 4, 4) camera-from-world
                extrinsics for the full sequence, indexed by ID.
            pose_expand_ratio (int): The valid range keeps the
                max(len(ids) * pose_expand_ratio, k_min) frames nearest to the
                anchor (anchor included).
            k_min (int): Lower bound of the valid range size, so that small
                len(ids) still leaves enough frames to sample from.

        Returns:
            numpy.ndarray: Array of sampled IDs, with the first element being
                the anchor.

        Raises:
            ValueError: If no IDs are provided.
        """
        if len(ids) == 0:
            raise ValueError("No IDs provided.")
        if len(extrinsics) < len(ids):
            raise ValueError(f"sequence has {len(extrinsics)} frames, {len(ids)} distinct requested")

        total_ids = len(ids)
        anchor_idx = ids[0]

        R = np.asarray(extrinsics, dtype=np.float64)[:, :3, :3]
        t = np.asarray(extrinsics, dtype=np.float64)[:, :3, 3]

        avg_scale = np.mean(np.linalg.norm(t, axis=1))
        if avg_scale > 0:
            t = t / avg_scale

        # anchor-to-all rotation angle, normalized to [0, 1]
        trace_vals = np.einsum("ij,nij->n", R[anchor_idx], R)
        val = np.clip((trace_vals - 1.0) / 2.0, -1.0, 1.0)
        rot_diff = np.degrees(np.arccos(val)) / 180.0

        trans_diff = np.linalg.norm(t - t[anchor_idx], axis=1)
        dists = rot_diff + trans_diff

        k = min(max(total_ids * pose_expand_ratio, k_min), len(dists))
        valid_range = np.argsort(dists)[:k]
        valid_range = valid_range[valid_range != anchor_idx]  # k >= total_ids, so enough remain

        sampled_ids = np.random.choice(valid_range, size=(total_ids - 1), replace=False)

        result_ids = np.insert(sampled_ids, 0, anchor_idx)

        return result_ids
