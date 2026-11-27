# BlendedMVS (low-res v1.0.0, 113 scenes / 17819 views, MVSNet layout).
# Format facts (verified over the full set, see
# ~/data/datasets/vggt_dev/scripts/blendedmvs/README.md):
#   - images / depths are 768x576; *_cam.txt extrinsic is world->cam (= this
#     repo's camera-from-world convention, no inversion) and intrinsic is
#     full-resolution; .pfm is little-endian bottom-up; valid mask = depth > 0.
#   - the release ships no official split list -> deterministic scene-level
#     holdout hardcoded below (VAL_SCENES).

import os
import os.path as osp
import logging
import random
import glob

import numpy as np

from data.dataset_util import *
from data.base_dataset import BaseDataset

# Deterministic val holdout: 7 evenly-spaced PIDs from the sorted scene list
# (small scenes with < 24 views excluded). Frozen; do not recompute.
VAL_SCENES = [
    "57f8d9bbe73f6760f10e916a",
    "59f363a8b45be22330016cad",
    "5a6400933d809f1d8200af15",
    "5af02e904c8216544b4ab5a2",
    "5b6eff8b67b396324c5b2672",
    "5be3a5fb8cfdd56947f6b67c",
    "5bfe5ae0fe0ea555e6a969ca",
]


class BlendedMVSDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        BlendedMVS_DIR: str = None,
        min_num_images: int = 24,
        len_train: int = 25000,
        len_test: int = 2500,
    ):
        """
        Initialize the BlendedMVSDataset.

        Args:
            common_conf: Configuration object with common settings.
            split (str): Dataset split, either 'train' or 'test'.
            BlendedMVS_DIR (str): Path to the BlendedMVS root (the directory
                containing the <PID> scene folders).
            min_num_images (int): Minimum number of views per scene.
            len_train (int): Length of the training dataset.
            len_test (int): Length of the test dataset.
        """
        if BlendedMVS_DIR is None:
            raise ValueError("BlendedMVS_DIR must be specified.")

        super().__init__(common_conf=common_conf)

        self.debug = common_conf.debug
        self.training = common_conf.training
        self.inside_random = common_conf.inside_random

        self.BlendedMVS_DIR = BlendedMVS_DIR
        self.min_num_images = min_num_images

        if split == "train":
            self.len_train = len_train
        elif split == "test":
            self.len_train = len_test
        else:
            raise ValueError(f"Invalid split: {split}")

        logging.info(f"BlendedMVS_DIR is {self.BlendedMVS_DIR}")

        all_scenes = sorted(
            osp.basename(p)
            for p in glob.glob(osp.join(self.BlendedMVS_DIR, "*"))
            if osp.isdir(p)
        )
        if split == "train":
            scenes = [s for s in all_scenes if s not in VAL_SCENES]
        else:
            scenes = [s for s in all_scenes if s in VAL_SCENES]

        sequence_list = []
        for scene in scenes:
            num_views = len(
                glob.glob(osp.join(self.BlendedMVS_DIR, scene, "cams", "*_cam.txt"))
            )
            if num_views >= self.min_num_images:
                sequence_list.append(scene)

        self.sequence_list = sequence_list
        self.sequence_list_len = len(self.sequence_list)

        status = "Training" if self.training else "Testing"
        logging.info(f"{status}: BlendedMVS Real Data size: {self.sequence_list_len}")
        logging.info(f"{status}: BlendedMVS Data dataset length: {len(self)}")

    def _read_pair_file(self, scene_dir):
        """
        Parse cams/pair.txt: first line is the view count N, then per view two
        lines -- ref_id, and "n src_id score src_id score ...".

        Returns:
            dict: ref_id -> list of src_ids (descending covisibility score).
        """
        with open(osp.join(scene_dir, "cams", "pair.txt")) as f:
            tokens = f.read().split()
        num_views = int(tokens[0])
        pos = 1
        pair = {}
        for _ in range(num_views):
            ref_id = int(tokens[pos])
            num_src = int(tokens[pos + 1])
            pos += 2
            pair[ref_id] = [int(tokens[pos + 2 * k]) for k in range(num_src)]
            pos += 2 * num_src
        return pair

    def _read_cam_file(self, cam_path):
        """
        Parse a *_cam.txt: 4x4 world->cam extrinsic, full-resolution 3x3
        intrinsic, and a final "depth_min depth_interval num_depth depth_max"
        line.

        Returns:
            tuple: (extri_opencv (3, 4), intri_opencv (3, 3), depth_max (float))
        """
        with open(cam_path) as f:
            tokens = f.read().split()
        ext_pos = tokens.index("extrinsic") + 1
        int_pos = tokens.index("intrinsic") + 1
        extri_opencv = np.array(
            tokens[ext_pos : ext_pos + 16], dtype=np.float64
        ).reshape(4, 4)[:3]
        intri_opencv = np.array(
            tokens[int_pos : int_pos + 9], dtype=np.float64
        ).reshape(3, 3)
        depth_max = float(tokens[-1])
        return extri_opencv, intri_opencv, depth_max

    def _sample_ids_by_pair(self, pair, img_per_seq):
        """
        Sample a covisible view set: random reference view, then expand through
        the pair.txt graph (each hop draws from the top-scored src lists in
        random order) so every added view is a top-covisibility neighbor of an
        already selected one. Falls back to other (random) scene views if the
        connected component is too small; never duplicates a view.
        """
        view_ids = list(pair.keys())
        ref_id = random.choice(view_ids)

        selected = [ref_id]
        seen = {ref_id}
        frontier = [ref_id]
        while frontier and len(selected) < img_per_seq:
            cur = frontier.pop(0)
            srcs = [s for s in pair.get(cur, []) if s not in seen and s in pair]
            random.shuffle(srcs)
            for src in srcs:
                seen.add(src)
                selected.append(src)
                frontier.append(src)
                if len(selected) == img_per_seq:
                    break

        if len(selected) < img_per_seq:
            remaining = [v for v in view_ids if v not in seen]
            random.shuffle(remaining)
            selected.extend(remaining[: img_per_seq - len(selected)])

        if len(selected) < img_per_seq:
            raise ValueError(f"scene has {len(view_ids)} views, {img_per_seq} distinct requested")

        return np.array(selected)

    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = None,
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0,
    ) -> dict:
        """
        Retrieve data for a specific sequence.

        Args:
            seq_index (int): Index of the sequence to retrieve.
            img_per_seq (int): Number of images per sequence.
            seq_name (str): Name of the sequence (scene PID).
            ids (list): Specific view IDs to retrieve.
            aspect_ratio (float): Aspect ratio for image processing.

        Returns:
            dict: A batch of data including images, depths, and other metadata.
        """
        if self.inside_random:
            seq_index = random.randint(0, self.sequence_list_len - 1)
        if seq_name is None:  # sampler idx spans len(self)=len_train≫实际场景数
            seq_name = self.sequence_list[seq_index % self.sequence_list_len]

        scene_dir = osp.join(self.BlendedMVS_DIR, seq_name)
        pair = self._read_pair_file(scene_dir)

        if ids is None:
            ids = self._sample_ids_by_pair(pair, img_per_seq)
        else:
            ids = np.asarray(ids, dtype=np.int64)
            if len(set(ids.tolist())) != len(ids) or not set(ids.tolist()) <= set(pair):
                raise ValueError(f"invalid explicit view ids for {seq_name}: {ids.tolist()}")

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        depths = []
        cam_points = []
        world_points = []
        point_masks = []
        extrinsics = []
        intrinsics = []
        original_sizes = []

        for view_id in ids:
            image_filepath = osp.join(scene_dir, "blended_images", f"{view_id:08d}.jpg")
            depth_filepath = osp.join(
                scene_dir, "rendered_depth_maps", f"{view_id:08d}.pfm"
            )
            cam_filepath = osp.join(scene_dir, "cams", f"{view_id:08d}_cam.txt")

            image = read_image_cv2(image_filepath)
            depth_map = read_pfm(depth_filepath)

            extri_opencv, intri_opencv, depth_max = self._read_cam_file(cam_filepath)

            # No-op on the low-res v1.0.0 set (verified: nothing above
            # depth_max), but guards the dirtier +/++ subsets.
            depth_map = threshold_depth_map(
                depth_map,
                max_percentile=-1,
                min_percentile=-1,
                max_depth=depth_max,
            )

            assert image.shape[:2] == depth_map.shape, (
                f"Image and depth shape mismatch: {image.shape[:2]} vs {depth_map.shape}"
            )

            original_size = np.array(image.shape[:2])

            (
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                world_coords_points,
                cam_coords_points,
                point_mask,
                _,
            ) = self.process_one_image(
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                target_image_shape,
                filepath=image_filepath,
            )

            if (image.shape[:2] != target_image_shape).any():
                # never drop a frame (images would desync from ids); ComposedDataset retries
                raise ValueError(
                    f"Wrong shape for {seq_name}: expected {target_image_shape}, got {image.shape[:2]}"
                )

            images.append(image)
            depths.append(depth_map)
            extrinsics.append(extri_opencv)
            intrinsics.append(intri_opencv)
            cam_points.append(cam_coords_points)
            world_points.append(world_coords_points)
            point_masks.append(point_mask)
            original_sizes.append(original_size)

        set_name = "blendedmvs"
        batch = {
            "seq_name": set_name + "_" + seq_name,
            "ids": np.asarray(ids),
            "frame_num": len(extrinsics),
            "images": images,
            "depths": depths,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_masks,
            "original_sizes": original_sizes,
        }
        return batch
