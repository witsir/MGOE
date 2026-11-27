# ScanNet++ v2 iPhone (real indoor; laser-mesh-rendered depth).
# Frames, cameras and depth come from the preprocessing
# preprocess_datasets_scripts/scannetpp/render_iphone_depth.py (data root), see
# docs/datesets/2026-10-03-ca1m-scannetpp.md:
#   - only COLMAP-registered iPhone frames (the frames the official toolbox renders), with
#     COLMAP poses (world-to-camera, OpenCV, laser-mesh frame);
#   - RGB undistorted (COLMAP OPENCV model) to one pinhole K per scene and stored at 640x480;
#   - depth = ray casting of scans/mesh_aligned_0.05.ply per output pixel, uint16 mm, 0 = invalid
#     (no hit, out of [0.05, 20] m, anonymised pixels).
# Split: official nvs_sem_train ('train') / nvs_sem_val ('test'); a sample stays in one scene.
# Frame selection: distinct frames by time (select_frames of the CA-1M loader); COLMAP frames
# are irregularly spaced in the 60 fps video (~2-6 per second).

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
from data.datasets.ca1m import select_frames

# Preprocessing version this loader expects (render_iphone_depth.py VERSION); outputs of other
# versions are refused so old and new GT are never mixed.
DERIVED_VERSION = "iphone_mesh_640_v1"


class ScanNetppDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        DERIVED_DIR: str = None,
        len_train: int = 20000,
        len_test: int = 2000,
        min_valid_frac: float = 0.0,
        window_s: float = 1.0,
        max_span_s: float = 12.0,
        min_gap_s: float = 0.3,
        max_tries: int = 20,
        LIDAR_CHECK_DIR: str = None,
        max_scene_disagree: float = 0.3,
        max_frame_disagree: float = 0.3,
    ):
        """
        Args:
            common_conf: Configuration object with common settings.
            split (str): 'train' (nvs_sem_train) or 'test' (nvs_sem_val).
            DERIVED_DIR (str): Output of render_iphone_depth.py (index.tsv, manifest.json, <scene>/...).
            len_train / len_test (int): Dataset length.
            min_valid_frac (float): Frames with a smaller valid-depth fraction are not used.
            window_s, max_span_s, min_gap_s (float): Frame selection (see ca1m.select_frames).
            max_tries (int): Scene/anchor redraws before giving up on a request.
            LIDAR_CHECK_DIR (str): Optional output of preprocess_datasets_scripts/scannetpp/
                lidar_consistency.py (frames.tsv, scenes.tsv). Mesh depth that disagrees with the
                synchronous iPhone LiDAR shows a surface the RGB does not (registration offset, scene
                changed after the scan); such scenes / frames are not used: scenes whose median
                per-frame disagreement > max_scene_disagree, frames with disagreement >
                max_frame_disagree or without a LiDAR comparison.
            max_scene_disagree, max_frame_disagree (float): thresholds (candidates, 2026-10-12).
        """
        if DERIVED_DIR is None:
            raise ValueError("DERIVED_DIR must be specified.")
        super().__init__(common_conf=common_conf)
        self.training = common_conf.training
        self.inside_random = common_conf.inside_random
        self.DERIVED_DIR = DERIVED_DIR
        self.window_s, self.max_span_s, self.min_gap_s, self.max_tries = window_s, max_span_s, min_gap_s, max_tries
        if split == "train":
            self.len_train, want = len_train, "nvs_sem_train"
        elif split == "test":
            self.len_train, want = len_test, "nvs_sem_val"
        else:
            raise ValueError(f"Invalid split: {split}")

        manifest = osp.join(DERIVED_DIR, "manifest.json")
        version = json.load(open(manifest)).get("version") if osp.exists(manifest) else None
        if version != DERIVED_VERSION:
            raise ValueError(f"{DERIVED_DIR}: preprocessing version {version}, loader expects {DERIVED_VERSION}")

        dis, bad_scenes = None, set()
        if LIDAR_CHECK_DIR is not None:
            with open(osp.join(LIDAR_CHECK_DIR, "scenes.tsv")) as f:
                bad_scenes = {r["scene"] for r in csv.DictReader(f, delimiter="\t")
                              if r["disagree_med"] == "" or float(r["disagree_med"]) > max_scene_disagree}
            dis = {}
            with open(osp.join(LIDAR_CHECK_DIR, "frames.tsv")) as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    if r["disagree"]:
                        dis[(r["scene"], r["frame"])] = float(r["disagree"])
        self.lidar_dropped = dict(scenes=0, frames=0)

        valid = defaultdict(dict)
        with open(osp.join(DERIVED_DIR, "index.tsv")) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row["split"] == want:
                    valid[row["scene"]][row["frame"]] = float(row["valid_frac"])
        self.scenes = []
        for scene in sorted(valid):
            if scene in bad_scenes:
                self.lidar_dropped["scenes"] += 1
                continue
            cam = dict(np.load(osp.join(DERIVED_DIR, scene, "cameras.npz")))
            usable = np.array([valid[scene].get(n, 0.0) for n in cam["names"]]) > min_valid_frac
            if dis is not None:
                ok = np.array([dis.get((scene, str(n)), np.inf) <= max_frame_disagree for n in cam["names"]])
                self.lidar_dropped["frames"] += int((usable & ~ok).sum())
                usable &= ok
            eligible = np.flatnonzero(usable)
            if len(eligible) < 2:
                continue
            self.scenes.append(dict(scene=scene, names=cam["names"], K=cam["K"], w2c=cam["w2c"],
                                    ts_s=cam["timestamp"] - cam["timestamp"][0], eligible=eligible))
        self.n_eligible = np.array([len(s["eligible"]) for s in self.scenes])
        self.sequence_list_len = len(self.scenes)

        status = "Training" if self.training else "Testing"
        logging.info(f"{status}: ScanNet++ scenes: {self.sequence_list_len}, frames: {int(self.n_eligible.sum())}")
        if dis is not None:
            logging.info(f"{status}: ScanNet++ LiDAR check dropped {self.lidar_dropped['scenes']} scenes, "
                         f"{self.lidar_dropped['frames']} frames (thresholds {max_scene_disagree} / {max_frame_disagree})")

    def _choose(self, seq_index, img_per_seq):
        """Scene (uniform among those with >= img_per_seq usable frames) and frame ids; sets self.last_selection."""
        ok = np.flatnonzero(self.n_eligible >= img_per_seq)
        if len(ok) == 0:
            raise RuntimeError(f"ScanNet++: no scene has {img_per_seq} usable frames")
        for attempt in range(self.max_tries):
            if self.inside_random or attempt > 0:
                s = self.scenes[ok[random.randrange(len(ok))]]
            else:
                s = self.scenes[ok[seq_index % len(ok)]]
            anchor = int(np.random.choice(s["eligible"]))
            ids = select_frames(s["ts_s"], s["eligible"], img_per_seq, anchor, self.window_s,
                                self.max_span_s, min_gap_s=self.min_gap_s)
            if ids is not None:
                ts = s["ts_s"]
                n_window = int(np.sum(np.abs(ts[s["eligible"]] - ts[anchor]) <= self.window_s / 2)) - 1
                order = ids[np.argsort(ts[ids])]
                R = s["w2c"][order, :, :3]
                centres = -np.einsum("nji,nj->ni", R, s["w2c"][order, :, 3])
                cosang = (np.einsum("nij,nij->n", R[:-1], R[1:]) - 1) / 2
                self.last_selection = {
                    "video_id": s["scene"],
                    "tries": attempt + 1,
                    "window_frames": n_window,
                    "expanded": n_window < img_per_seq - 1,
                    "span_s": round(float(ts[ids].max() - ts[ids].min()), 3),
                    "adj_gap_s_median": round(float(np.median(np.diff(ts[order]))), 3),
                    "adj_baseline_m_median": round(float(np.median(np.linalg.norm(np.diff(centres, axis=0), axis=1))), 4),
                    "adj_rot_deg_median": round(float(np.median(np.degrees(np.arccos(np.clip(cosang, -1, 1))))), 3),
                }
                return s, ids
        raise RuntimeError(f"ScanNet++: no {img_per_seq} distinct frames within {self.max_span_s}s after {self.max_tries} tries")

    def get_data(self, seq_index=None, img_per_seq=None, seq_name=None, ids=None, aspect_ratio=1.0):
        """
        Args:
            seq_index (int): Index used to pick the scene when inside_random is off.
            img_per_seq (int): Number of distinct frames.
            seq_name (str): Optional scene id to force a scene (with ids).
            ids (list): Optional frame positions within that scene's frame list (used as given).
            aspect_ratio (float): Aspect ratio for image processing.
        """
        if seq_name is not None:
            s = next(x for x in self.scenes if x["scene"] == seq_name)
            ids = self.check_explicit_ids(ids, len(s["names"]))
            self.last_selection = None
        else:
            s, ids = self._choose(seq_index, img_per_seq)

        target_image_shape = self.get_target_shape(aspect_ratio)
        out = defaultdict(list)
        for i in ids:
            name = s["names"][i]
            image = read_image_cv2(osp.join(self.DERIVED_DIR, s["scene"], "rgb", f"{name}.jpg"))
            depth_mm = cv2.imread(osp.join(self.DERIVED_DIR, s["scene"], "depth", f"{name}.png"), cv2.IMREAD_UNCHANGED)
            if image is None or depth_mm is None:
                raise IOError(f"missing ScanNet++ file for {s['scene']} {name}")
            depth_map = depth_mm.astype(np.float32) / 1000.0
            original_size = np.array(image.shape[:2])
            (image, depth_map, extri, intri, world_p, cam_p, mask_p, _) = self.process_one_image(
                image, depth_map, s["w2c"][i].astype(np.float64), s["K"].copy(), target_image_shape,
                filepath=f"{s['scene']}/{name}")
            if (image.shape[:2] != target_image_shape).any():
                raise RuntimeError(f"Wrong shape for {s['scene']}/{name}: expected {target_image_shape}, got {image.shape[:2]}")
            for k, v in (("images", image), ("depths", depth_map), ("extrinsics", extri), ("intrinsics", intri),
                         ("cam_points", cam_p), ("world_points", world_p), ("point_masks", mask_p),
                         ("original_sizes", original_size)):
                out[k].append(v)

        return {
            "seq_name": "scannetpp_" + s["scene"],
            "ids": np.asarray(ids),
            "frame_num": len(out["images"]),
            **out,
        }
