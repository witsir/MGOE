# KITTI-360 (rectified image_00, 1408x376, ~10 Hz driving sequences).
# Depth GT and moving-object masks come from the preprocessing
# preprocess_datasets_scripts/kitti360/render_static_depth.py (data root), see
# docs/datesets/2026-10-07-kitti360.md: depth = z-buffer splat render of the window's STATIC
# accumulated cloud (uint16 png, metres * 256, 0 = invalid). Under a moving car / person the
# depth is the static background, not the object; such pixels are in the dynamic mask.
# Dynamic masks D are returned as "dynamic_masks": ComposedDataset puts them into the final
# occlusion mask M (mean-filled like any occlusion), so they are never input support and are
# recovery targets only where another input frame actually sees the background.
# "rgb_target_valid" = not D: under D the RGB is the car, not the background, so those pixels
# are excluded from RGB completion (recovery_mask keeps its geometric meaning).
# Outside D the depth is valid only where the rendered category equals the 2D label (see the
# preprocessing), which is also what makes a pixel usable as cross-view support.
# Poses: data_poses/<seq>/cam0_to_world.txt (rectified cam0 -> world); K = P_rect_00[:, :3].
# Split: official data_3d_semantics train / val windows; a sample stays inside one window.

import csv
import json
import logging
import os.path as osp
import random
from collections import defaultdict

import cv2
import numpy as np

from data.dataset_util import *
from data.base_dataset import BaseDataset

# Preprocessing version this loader expects (render_static_depth.py VERSION); outputs of other
# versions are refused so old and new GT are never mixed.
DERIVED_VERSION = "static_depth_r6_v3"


class KITTI360Dataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        KITTI360_DIR: str = None,
        DERIVED_DIR: str = None,
        min_num_images: int = 24,
        len_train: int = 20000,
        len_test: int = 2000,
        expand_ratio: int = 8,
    ):
        """
        Args:
            common_conf: Configuration object with common settings.
            split (str): 'train' or 'test' (= official val windows).
            KITTI360_DIR (str): KITTI-360 root (data_2d_raw, data_poses, calibration).
            DERIVED_DIR (str): Output of render_static_depth.py (index.tsv, <seq>/image_00/{depth,dynamic}).
            min_num_images (int): Minimum frames per window.
            len_train / len_test (int): Dataset length.
            expand_ratio (int): Nearby-sampling range factor (frames are distinct, see BaseDataset).
        """
        if KITTI360_DIR is None or DERIVED_DIR is None:
            raise ValueError("KITTI360_DIR and DERIVED_DIR must be specified.")
        super().__init__(common_conf=common_conf)
        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.inside_random = common_conf.inside_random
        self.KITTI360_DIR, self.DERIVED_DIR = KITTI360_DIR, DERIVED_DIR
        self.expand_ratio = expand_ratio
        if split == "train":
            self.len_train, want = len_train, "train"
        elif split == "test":
            self.len_train, want = len_test, "val"
        else:
            raise ValueError(f"Invalid split: {split}")

        manifest = osp.join(DERIVED_DIR, "manifest.json")
        version = json.load(open(manifest)).get("version") if osp.exists(manifest) else None
        if version != DERIVED_VERSION:
            raise ValueError(f"{DERIVED_DIR}: preprocessing version {version}, loader expects {DERIVED_VERSION}")

        windows = defaultdict(list)
        with open(osp.join(DERIVED_DIR, "index.tsv")) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row["split"] == want:
                    windows[(row["seq"], row["window"])].append(int(row["frame"]))
        self.sequence_list = sorted(k for k, v in windows.items() if len(v) >= min_num_images)
        self.frames = {k: sorted(windows[k]) for k in self.sequence_list}
        self.sequence_list_len = len(self.sequence_list)

        for line in open(osp.join(KITTI360_DIR, "calibration", "perspective.txt")):
            if line.startswith("P_rect_00:"):
                self.K = np.array(line.split()[1:], dtype=np.float64).reshape(3, 4)[:, :3]
        self.cam2world = {}
        for seq in {s for s, _ in self.sequence_list}:
            cam = np.loadtxt(osp.join(KITTI360_DIR, "data_poses", seq, "cam0_to_world.txt"))
            self.cam2world[seq] = {int(r[0]): r[1:].reshape(4, 4) for r in cam}

        status = "Training" if self.training else "Testing"
        logging.info(f"{status}: KITTI-360 windows: {self.sequence_list_len}, frames: {sum(map(len, self.frames.values()))}")

    def get_data(self, seq_index=None, img_per_seq=None, seq_name=None, ids=None, aspect_ratio=1.0):
        """
        Args:
            seq_index (int): Window index (ignored with inside_random).
            img_per_seq (int): Number of distinct frames.
            seq_name (tuple): Optional (seq, window) to force a window.
            ids (list): Optional positions within that window's frame list (used as given).
            aspect_ratio (float): Aspect ratio for image processing.
        """
        if self.inside_random:
            seq_index = random.randint(0, self.sequence_list_len - 1)
        if seq_name is None:
            seq_name = self.sequence_list[seq_index % self.sequence_list_len]
        seq, _ = seq_name
        frames = self.frames[tuple(seq_name)]

        if ids is None:
            ids = np.random.choice(len(frames), img_per_seq, replace=False)
            if self.get_nearby:
                ids = self.get_nearby_ids(ids, len(frames), expand_ratio=self.expand_ratio)
        else:
            ids = self.check_explicit_ids(ids, len(frames))

        target_image_shape = self.get_target_shape(aspect_ratio)
        out = defaultdict(list)
        for i in ids:
            f = frames[i]
            image = read_image_cv2(osp.join(self.KITTI360_DIR, "data_2d_raw", seq, "image_00", "data_rect", f"{f:010d}.png"))
            depth_map = cv2.imread(osp.join(self.DERIVED_DIR, seq, "image_00", "depth", f"{f:010d}.png"), cv2.IMREAD_UNCHANGED)
            dyn = cv2.imread(osp.join(self.DERIVED_DIR, seq, "image_00", "dynamic", f"{f:010d}.png"), cv2.IMREAD_UNCHANGED)
            if image is None or depth_map is None or dyn is None:
                raise IOError(f"missing KITTI-360 file for {seq} frame {f}")
            depth_map = depth_map.astype(np.float32) / 256.0
            extri = np.linalg.inv(self.cam2world[seq][f])[:3, :]
            original_size = np.array(image.shape[:2])

            # Same crop / resize for the dynamic mask: second pass with the mask in the depth slot
            # (nearest resampling) from the same RNG state; leave the RNG as after the first pass.
            state = np.random.get_state()
            (image_p, depth_p, extri_p, intri_p, world_p, cam_p, mask_p, _) = self.process_one_image(
                image, depth_map, extri, self.K, target_image_shape, filepath=f"{seq}/{f}")
            after = np.random.get_state()
            np.random.set_state(state)
            dyn_p = self.process_one_image(image, dyn.astype(np.float32), extri, self.K, target_image_shape)[1] > 0.5
            np.random.set_state(after)

            if (image_p.shape[:2] != target_image_shape).any():
                raise ValueError(f"Wrong shape for {seq}/{f}: expected {target_image_shape}, got {image_p.shape[:2]}")
            for k, v in (("images", image_p), ("depths", depth_p), ("extrinsics", extri_p), ("intrinsics", intri_p),
                         ("cam_points", cam_p), ("world_points", world_p), ("point_masks", mask_p),
                         ("dynamic_masks", dyn_p), ("rgb_target_valid", ~dyn_p), ("original_sizes", original_size)):
                out[k].append(v)

        return {
            "seq_name": f"kitti360_{seq}_{seq_name[1]}",
            "ids": np.asarray([frames[i] for i in ids]),
            "frame_num": len(out["images"]),
            **out,
        }
