# HyperSim (Apple, synthetic indoor, 457 scenes / 74619 released images).
# Format facts (verified on the downloaded subset, see
# ~/data/datasets/vggt_dev/scripts/hypersim/README.md):
#   - images are 1024x768 tonemapped JPEGs; frame index comes from the official
#     split csv (metadata_images_split_scene_v1.csv), which only lists
#     included_in_public_release images (the excluded ones are not in the
#     release at all). Scene-level split: our "train" = partition train, our
#     "test" = partition val; partition test is left untouched (zero-shot
#     eval headroom).
#   - depth_meters HDF5 is float16 distance-along-the-ray in meters (NOT
#     planar depth) -> converted to z-depth here via the per-pixel ray norm.
#   - camera_keyframe_orientations.hdf5 is R (cam->world) with camera axes
#     +x right / +y up / +z toward viewer (OpenGL); positions are in asset
#     units (settings_units_info_meters_scale converts to meters). Both are
#     converted to this repo's camera-from-world OpenCV convention below.
#   - intrinsics come from the per-scene OpenGL projection matrix M_proj
#     (metadata_camera_parameters.csv): fx = M00*W/2, fy = M11*H/2,
#     cx = W*(1-M02)/2, cy = H*(1+M12)/2. Scenes with a tilted image plane
#     (|M01| or |M10| > 0, 10 scenes) are not pinhole-representable and are
#     dropped at init; principal-point-shift scenes (22) are kept --
#     crop_image_depth_and_intrinsic_by_pp recenters them.

import csv
import os.path as osp
import logging
import random
from collections import defaultdict

import h5py
import numpy as np

from data.dataset_util import *
from data.base_dataset import BaseDataset

SPLIT_CSV = "metadata_images_split_scene_v1.csv"
CAMERA_CSV = "metadata_camera_parameters.csv"

# Sequences excluded on top of the official split csv. Frozen; do not recompute.
# First block: per-frame camera pose jitter in the released trajectories
# (community reports: apple/ml-hypersim#22 / #39), found by screening all 755
# pinhole sequences with cross-frame reprojection consistency and cutting at
# q25 rel-z-err > 0.01 (clean mass p99 ~ 0.004; screen script + full csv:
# ~/data/datasets/vggt_dev/scripts/hypersim/screen_pose_q25.py).
# Second block: broken renders from apple/ml-hypersim#22 (poses screen clean,
# images are garbage).
BAD_SEQUENCES = frozenset([
    "ai_009_005/cam_00",  # q25=0.052 med=0.252
    "ai_015_010/cam_00",  # q25=0.028 med=0.052
    "ai_017_007/cam_01",  # q25=0.093 med=0.159
    "ai_017_009/cam_00",  # q25=0.046 med=0.120
    "ai_017_009/cam_02",  # q25=0.033 med=0.167
    "ai_017_009/cam_03",  # q25=0.010 med=0.037
    "ai_019_006/cam_01",  # q25=0.015 med=0.028
    "ai_019_007/cam_00",  # q25=0.037 med=0.097
    "ai_026_006/cam_00",  # q25=0.033 med=0.073
    "ai_026_013/cam_01",  # q25=0.010 med=0.082
    "ai_026_013/cam_03",  # q25=0.057 med=0.199
    "ai_031_001/cam_00",  # q25=0.010 med=0.194
    "ai_031_010/cam_00",  # q25=0.014 med=0.041
    "ai_037_003/cam_00",  # q25=0.119 med=0.232
    "ai_038_002/cam_00",  # q25=0.045 med=0.146
    "ai_039_004/cam_00",  # q25=0.017 med=0.032
    "ai_039_004/cam_01",  # q25=0.011 med=0.031
    "ai_041_008/cam_00",  # q25=0.021 med=0.078
    "ai_043_009/cam_01",  # q25=0.020 med=0.252
    "ai_047_001/cam_00",  # q25=0.028 med=0.115
    "ai_048_003/cam_01",  # q25=0.235 med=0.988
    "ai_048_006/cam_01",  # q25=0.011 med=0.013
    "ai_048_008/cam_01",  # q25=0.011 med=0.047
    "ai_050_001/cam_02",  # q25=0.012 med=0.054
    "ai_050_003/cam_01",  # q25=0.030 med=0.080
    "ai_050_003/cam_03",  # q25=0.042 med=0.231
    "ai_050_003/cam_04",  # q25=0.019 med=0.044
    "ai_051_004/cam_03",  # q25=0.021 med=0.082
    "ai_052_002/cam_01",  # q25=0.012 med=0.121
    "ai_004_009/cam_01",  # broken renders (missing lighting/textures)
    "ai_038_007/cam_00",  # broken renders (missing textures)
])

# OpenGL camera axes (+x right, +y up, +z toward viewer) -> OpenCV
# (+x right, +y down, +z forward).
_GL_TO_CV = np.diag([1.0, -1.0, -1.0])


class HyperSimDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        HyperSim_DIR: str = None,
        min_num_images: int = 24,
        len_train: int = 20000,
        len_test: int = 2000,
        expand_ratio: int = 8,
        depth_max: float = 100.0,
    ):
        """
        Initialize the HyperSimDataset.

        Args:
            common_conf: Configuration object with common settings.
            split (str): Dataset split, either 'train' or 'test'.
            HyperSim_DIR (str): Path to the HyperSim root (the directory
                containing the ai_XXX_XXX scene folders and the two
                metadata csv files).
            min_num_images (int): Minimum number of images per (scene, cam)
                sequence.
            len_train (int): Length of the training dataset.
            len_test (int): Length of the test dataset.
            expand_ratio (int): Range expansion factor for nearby sampling.
            depth_max (float): Depth values above this are zeroed (invalid).
        """
        if HyperSim_DIR is None:
            raise ValueError("HyperSim_DIR must be specified.")

        super().__init__(common_conf=common_conf)

        self.debug = common_conf.debug
        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.inside_random = common_conf.inside_random

        self.HyperSim_DIR = HyperSim_DIR
        self.min_num_images = min_num_images
        self.expand_ratio = expand_ratio
        self.depth_max = depth_max

        if split == "train":
            self.len_train = len_train
            partition = "train"
        elif split == "test":
            self.len_train = len_test
            partition = "val"
        else:
            raise ValueError(f"Invalid split: {split}")

        logging.info(f"HyperSim_DIR is {self.HyperSim_DIR}")

        # Per-scene pinhole intrinsics + meters scale from the camera csv;
        # tilted-image-plane scenes are dropped here.
        self.scene_params = self._load_camera_params(
            osp.join(HyperSim_DIR, CAMERA_CSV)
        )

        # (scene, cam) -> sorted released frame ids, from the official split csv.
        seq_frames = defaultdict(list)
        with open(osp.join(HyperSim_DIR, SPLIT_CSV)) as f:
            for row in csv.DictReader(f):
                if (
                    row["included_in_public_release"] == "True"
                    and row["split_partition_name"] == partition
                    and row["scene_name"] in self.scene_params
                ):
                    seq_frames[(row["scene_name"], row["camera_name"])].append(
                        int(row["frame_id"])
                    )

        sequence_list = []
        self.seq_frames = {}
        for (scene, cam), frames in sorted(seq_frames.items()):
            seq_name = f"{scene}/{cam}"
            if len(frames) >= self.min_num_images and seq_name not in BAD_SEQUENCES:
                sequence_list.append(seq_name)
                self.seq_frames[seq_name] = sorted(frames)

        self.sequence_list = sequence_list
        self.sequence_list_len = len(self.sequence_list)

        status = "Training" if self.training else "Testing"
        logging.info(f"{status}: HyperSim Real Data size: {self.sequence_list_len}")
        logging.info(f"{status}: HyperSim Data dataset length: {len(self)}")

    @staticmethod
    def _load_camera_params(csv_path):
        """
        Parse metadata_camera_parameters.csv into per-scene pinhole params.

        Returns:
            dict: scene_name -> (intri_opencv (3, 3), meters_per_asset_unit).
                  Scenes whose projection matrix has a tilted image plane
                  (nonzero M_proj_01 / M_proj_10) are omitted.
        """
        params = {}
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                width = float(row["settings_output_img_width"])
                height = float(row["settings_output_img_height"])
                m00 = float(row["M_proj_00"])
                m11 = float(row["M_proj_11"])
                m01 = float(row["M_proj_01"])
                m10 = float(row["M_proj_10"])
                m02 = float(row["M_proj_02"])
                m12 = float(row["M_proj_12"])
                if abs(m01) > 1e-6 or abs(m10) > 1e-6 or m00 <= 0 or m11 <= 0:
                    continue
                intri_opencv = np.array(
                    [
                        [m00 * width / 2.0, 0.0, width * (1.0 - m02) / 2.0],
                        [0.0, m11 * height / 2.0, height * (1.0 + m12) / 2.0],
                        [0.0, 0.0, 1.0],
                    ]
                )
                meters_scale = float(row["settings_units_info_meters_scale"])
                params[row["scene_name"]] = (intri_opencv, meters_scale)
        return params

    def _load_camera_trajectory(self, scene, cam, meters_scale):
        """
        Read the per-(scene, cam) keyframe trajectory HDF5s.

        Returns:
            dict: frame_id -> extri_opencv (3, 4), camera-from-world in meters.
        """
        cam_dir = osp.join(self.HyperSim_DIR, scene, "_detail", cam)
        with h5py.File(osp.join(cam_dir, "camera_keyframe_positions.hdf5")) as f:
            positions = f["dataset"][:].astype(np.float64) * meters_scale
        with h5py.File(osp.join(cam_dir, "camera_keyframe_orientations.hdf5")) as f:
            orientations = f["dataset"][:].astype(np.float64)
        with h5py.File(osp.join(cam_dir, "camera_keyframe_frame_indices.hdf5")) as f:
            frame_indices = f["dataset"][:].astype(np.int64)

        extrinsics = {}
        for row, frame_id in enumerate(frame_indices):
            R = _GL_TO_CV @ orientations[row].T  # world -> cam(OpenCV)
            t = -R @ positions[row]
            extrinsics[int(frame_id)] = np.concatenate([R, t[:, None]], axis=1)
        return extrinsics

    @staticmethod
    def _ray_norm_grid(height, width, intri_opencv):
        """
        Per-pixel norm of the camera ray ((u-cu)/fu, (v-cv)/fv, 1), using the
        same integer-pixel-center convention as depth_to_cam_coords_points.
        Dividing distance-along-the-ray by this grid gives planar z-depth.
        """
        fu, fv = intri_opencv[0, 0], intri_opencv[1, 1]
        cu, cv = intri_opencv[0, 2], intri_opencv[1, 2]
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        return np.sqrt(((u - cu) / fu) ** 2 + ((v - cv) / fv) ** 2 + 1.0)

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
            seq_name (str): Name of the sequence ("<scene>/<cam>").
            ids (list): Specific positional indices into the frame list.
            aspect_ratio (float): Aspect ratio for image processing.

        Returns:
            dict: A batch of data including images, depths, and other metadata.
        """
        if self.inside_random:
            seq_index = random.randint(0, self.sequence_list_len - 1)
        if seq_name is None:  # sampler idx spans len(self)=len_train≫实际序列数
            seq_name = self.sequence_list[seq_index % self.sequence_list_len]

        scene, cam = seq_name.split("/")
        frames = self.seq_frames[seq_name]
        intri_scene, meters_scale = self.scene_params[scene]
        extrinsics_by_frame = self._load_camera_trajectory(scene, cam, meters_scale)

        if ids is None:
            ids = np.random.choice(len(frames), img_per_seq, replace=False)
            if self.get_nearby:
                ids = self.get_nearby_ids(
                    ids, len(frames), expand_ratio=self.expand_ratio
                )
        else:
            ids = self.check_explicit_ids(ids, len(frames))

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        depths = []
        cam_points = []
        world_points = []
        point_masks = []
        extrinsics = []
        intrinsics = []
        original_sizes = []

        ray_norm_grid = None
        frame_ids = [frames[i] for i in ids]

        for frame_id in frame_ids:
            image_filepath = osp.join(
                self.HyperSim_DIR,
                scene,
                "images",
                f"scene_{cam}_final_preview",
                f"frame.{frame_id:04d}.tonemap.jpg",
            )
            depth_filepath = osp.join(
                self.HyperSim_DIR,
                scene,
                "images",
                f"scene_{cam}_geometry_hdf5",
                f"frame.{frame_id:04d}.depth_meters.hdf5",
            )

            image = read_image_cv2(image_filepath)
            with h5py.File(depth_filepath) as f:
                dist_map = f["dataset"][:].astype(np.float32)
            dist_map = np.nan_to_num(dist_map, nan=0.0, posinf=0.0, neginf=0.0)

            if ray_norm_grid is None:  # K is per-scene, so one grid per call
                ray_norm_grid = self._ray_norm_grid(
                    *dist_map.shape, intri_scene
                )
            depth_map = dist_map / ray_norm_grid
            depth_map = threshold_depth_map(
                depth_map,
                max_percentile=-1,
                min_percentile=-1,
                max_depth=self.depth_max,
            )

            assert image.shape[:2] == depth_map.shape, (
                f"Image and depth shape mismatch: {image.shape[:2]} vs {depth_map.shape}"
            )

            original_size = np.array(image.shape[:2])
            extri_opencv = extrinsics_by_frame[frame_id]
            intri_opencv = intri_scene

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

        set_name = "hypersim"
        batch = {
            "seq_name": set_name + "_" + seq_name,
            "ids": np.asarray(frame_ids),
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
