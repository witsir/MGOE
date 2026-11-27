# CA-1M (Apple, real indoor; laser-registered poses + laser-rendered depth).
# Format facts (verified on the local copy, see the data-root notes in
# preprocess_datasets_scripts/ca1m/README.md and docs/datesets/2026-10-03-ca1m-scannetpp.md):
#   - One uncompressed WebDataset tar per capture; frames are ~10 Hz (timestamps in ns)
#     with occasional time gaps. The tars are read in place: build_frame_meta.py stores,
#     per capture, the byte ranges of every .wide/image.png and .gt/depth.png plus
#     timestamps, poses and intrinsics in <CA1M_DIR>/meta/<video_id>.npz.
#   - RGB is 2x the GT depth resolution (1024x768 vs 512x384; portrait and landscape
#     frames both occur, also within one capture). .gt/image/K (varies per frame) is the
#     intrinsic consistent with the GT; .gt/depth/K is exactly half of it. Depth is
#     nearest-upsampled 2x onto the RGB grid so both share .gt/image/K. Official K is
#     halved exactly (no 0.5-pixel-centre shift), so the two grids may disagree by
#     <= 0.25 depth pixel; to be quantified, not corrected here.
#   - .gt/depth.png is uint16 millimetres, 0 = invalid. .gt/RT.json is camera-to-world
#     with an OpenCV camera, in the laser-scanner world frame (offsets of ~hundreds of m).
# Frame selection (OCCAM): distinct frames only. Duplicates would let a frame's own copy
# count as "another input view" in recovery_mask. Frames come from a time window around
# a random anchor; if it holds too few frames, the frames nearest in time are used,
# bounded by max_span_s; captures that cannot serve S frames are skipped. Optionally any
# two frames are kept >= min_gap_s - 0.05 s apart (see MIN_GAP_TOL_S). Check-config
# candidates (2026-10-08): min_gap_s 0.3, max_span_s 12; control: 0 / 3 (training evidence pending).

import csv
import logging
import os.path as osp
import random

import cv2
import numpy as np

from data.dataset_util import *
from data.base_dataset import BaseDataset


# Min-gap semantics: a frame is accepted only if |t_i - t_j| >= min_gap_s - MIN_GAP_TOL_S
# for every frame already picked, so picked frames are guaranteed >= min_gap_s - 0.05 s apart
# in real time. Frame times step ~0.09996 s (k steps are slightly less than k * 0.1 s); with the
# half-frame tolerance, min_gap_s = 0.3 means "at least 3 frame steps" on the regular cadence
# (threshold 0.25 s: 3 steps = 0.2999 s pass, 2 steps = 0.1999 s do not). Across a time gap in
# the capture fewer index steps can pass, because the real time between them is larger.
MIN_GAP_TOL_S = 0.05


def select_frames(ts_s, eligible, num, anchor, window_s, max_span_s, rng=np.random, min_gap_s=0.0):
    """
    Pick `num` distinct frame indices: the anchor first, then the others.

    With min_gap_s > 0, every two picked frames are at least min_gap_s apart in time
    (up to MIN_GAP_TOL_S):
    frames inside the window are tried in random order, then the remaining frames
    nearest in time to the anchor; the span cap still applies.

    Args:
        ts_s (np.ndarray): (N,) frame times in seconds.
        eligible (np.ndarray): sorted indices of usable frames (contains anchor).
        num (int): number of frames to return.
        anchor (int): anchor frame index.
        window_s (float): candidate window length centred on the anchor.
        max_span_s (float): maximum time span of the returned frames.
        rng: numpy random module / Generator with `choice` and `permutation`.
        min_gap_s (float): minimum time between any two picked frames (0 = no constraint).

    Returns:
        np.ndarray of `num` distinct indices (anchor first), or None if impossible.
    """
    if len(eligible) < num:
        return None
    dist = np.abs(ts_s[eligible] - ts_s[anchor])
    others = eligible[(dist <= window_s / 2) & (eligible != anchor)]
    if min_gap_s > 0:
        chosen = [anchor]
        nearest_first = eligible[np.argsort(dist, kind="stable")]
        for cand in (rng.permutation(others), nearest_first):
            for i in cand:
                if len(chosen) == num:
                    break
                if all(abs(ts_s[i] - ts_s[j]) >= min_gap_s - MIN_GAP_TOL_S for j in chosen):
                    chosen.append(int(i))
        if len(chosen) < num:
            return None
        chosen = np.asarray(chosen)
        if ts_s[chosen].max() - ts_s[chosen].min() > max_span_s:
            return None
        return np.concatenate([[anchor], rng.permutation(chosen[1:])]).astype(np.int64)
    if len(others) >= num - 1:
        picked = rng.choice(others, num - 1, replace=False)
    else:
        nearest = eligible[np.argsort(dist, kind="stable")[:num]]
        span = ts_s[nearest].max() - ts_s[nearest].min()
        if span > max_span_s:
            return None
        picked = rng.permutation(nearest[nearest != anchor])
    return np.concatenate([[anchor], picked]).astype(np.int64)


class CA1MDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        CA1M_DIR: str = None,
        CAPTURE_LIST: str = None,
        len_train: int = 20000,
        len_test: int = 2000,
        window_s: float = 1.0,
        max_span_s: float = 3.0,
        min_gap_s: float = 0.0,
        max_tries: int = 20,
        LIDAR_CHECK_DIR: str = None,
        max_scene_disagree: float = 0.3,
        max_frame_disagree: float = 0.3,
    ):
        """
        Initialize the CA1MDataset.

        Args:
            common_conf: Configuration object with common settings.
            split (str): 'train' or 'test' (only sets the dataset length; the captures
                come from CAPTURE_LIST).
            CA1M_DIR (str): Root with {train,val}/ca1m-<split>-<id>.tar and meta/<id>.npz.
            CAPTURE_LIST (str): tsv with columns split, video_id (e.g. a scene-level subset).
            len_train (int): Length of the training dataset.
            len_test (int): Length of the test dataset.
            window_s (float): Candidate window around the anchor, seconds (to be validated).
            max_span_s (float): Max time span when the window has too few frames (to be validated).
            min_gap_s (float): Minimum time between any two picked frames; 0 = consecutive
                frames allowed (to be validated).
            max_tries (int): Capture/anchor redraws before giving up on a request.
            LIDAR_CHECK_DIR (str): Optional output of preprocess_datasets_scripts/ca1m/
                check_lidar_consistency.py (<video_id>.tsv per capture, scenes.tsv). GT depth that
                disagrees with the synchronous device LiDAR shows a surface the RGB does not (failed
                registration, scene changed after the scan); such scenes / frames are not used:
                scenes whose median per-frame disagreement > max_scene_disagree, frames with
                disagreement > max_frame_disagree or without a LiDAR comparison.
            max_scene_disagree, max_frame_disagree (float): thresholds (candidates, 2026-10-12).
        """
        if CA1M_DIR is None or CAPTURE_LIST is None:
            raise ValueError("CA1M_DIR and CAPTURE_LIST must be specified.")
        super().__init__(common_conf=common_conf)

        self.training = common_conf.training
        self.inside_random = common_conf.inside_random
        self.CA1M_DIR = CA1M_DIR
        self.window_s = window_s
        self.max_span_s = max_span_s
        self.min_gap_s = min_gap_s
        self.max_tries = max_tries
        bad_scenes = set()
        if LIDAR_CHECK_DIR is not None:
            with open(osp.join(LIDAR_CHECK_DIR, "scenes.tsv")) as f:
                bad_scenes = {r["scene_id"] for r in csv.DictReader(f, delimiter="\t")
                              if r.get("disagree_med") in ("", None) or float(r["disagree_med"]) > max_scene_disagree}
        self.lidar_dropped = dict(captures=0, frames=0)
        if split == "train":
            self.len_train = len_train
        elif split == "test":
            self.len_train = len_test
        else:
            raise ValueError(f"Invalid split: {split}")

        self.captures = []
        with open(CAPTURE_LIST) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if LIDAR_CHECK_DIR is not None and row["scene_id"] in bad_scenes:
                    self.lidar_dropped["captures"] += 1
                    continue
                meta = dict(np.load(osp.join(CA1M_DIR, "meta", f"{row['video_id']}.npz")))
                usable = meta["valid_frac"] > 0
                if LIDAR_CHECK_DIR is not None:
                    with open(osp.join(LIDAR_CHECK_DIR, f"{row['video_id']}.tsv")) as f:
                        dis = {int(r["frame"]): float(r["disagree"]) for r in csv.DictReader(f, delimiter="\t") if r["disagree"]}
                    ok = np.array([dis.get(int(t), np.inf) <= max_frame_disagree for t in meta["ts_ns"]])
                    self.lidar_dropped["frames"] += int((usable & ~ok).sum())
                    usable &= ok
                eligible = np.flatnonzero(usable)
                if len(eligible) < 2:
                    continue
                meta["ts_s"] = (meta["ts_ns"] - meta["ts_ns"][0]) * 1e-9
                meta["eligible"] = eligible
                meta["tar"] = osp.join(CA1M_DIR, row["split"], f"ca1m-{row['split']}-{row['video_id']}.tar")
                meta["video_id"] = row["video_id"]
                self.captures.append(meta)
        self.n_eligible = np.array([len(c["eligible"]) for c in self.captures])
        self.sequence_list_len = len(self.captures)

        status = "Training" if self.training else "Testing"
        logging.info(f"{status}: CA-1M captures: {self.sequence_list_len} (from {CAPTURE_LIST})")
        if LIDAR_CHECK_DIR is not None:
            logging.info(f"{status}: CA-1M LiDAR check dropped {self.lidar_dropped['captures']} captures of bad scenes, "
                         f"{self.lidar_dropped['frames']} frames (thresholds {max_scene_disagree} / {max_frame_disagree})")
        logging.info(f"{status}: CA-1M dataset length: {len(self)}")

    def _choose(self, seq_index, img_per_seq):
        """
        Capture (uniform among those with >= img_per_seq usable frames) and frame ids.

        Also sets self.last_selection (for offline checks): tries, whether the time window
        had to be expanded to the nearest frames, and the actual time span of the frames.
        """
        ok = np.flatnonzero(self.n_eligible >= img_per_seq)
        if len(ok) == 0:
            raise RuntimeError(f"CA-1M: no capture has {img_per_seq} usable frames")
        for attempt in range(self.max_tries):
            if self.inside_random or attempt > 0:
                c = self.captures[ok[random.randrange(len(ok))]]
            else:
                c = self.captures[ok[seq_index % len(ok)]]
            anchor = int(np.random.choice(c["eligible"]))
            ids = select_frames(c["ts_s"], c["eligible"], img_per_seq, anchor, self.window_s,
                                self.max_span_s, min_gap_s=self.min_gap_s)
            if ids is not None:
                ts = c["ts_s"]
                n_window = int(np.sum(np.abs(ts[c["eligible"]] - ts[anchor]) <= self.window_s / 2)) - 1
                # View diversity between time-adjacent picked frames (camera baseline, rotation)
                order = ids[np.argsort(ts[ids])]
                P = c["cam2world"][order]
                base = np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1)
                cosang = (np.einsum("nij,nij->n", P[:-1, :3, :3], P[1:, :3, :3]) - 1) / 2
                rot = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
                self.last_selection = {
                    "video_id": c["video_id"],
                    "tries": attempt + 1,
                    "window_frames": n_window,
                    "expanded": n_window < img_per_seq - 1,
                    "span_s": round(float(ts[ids].max() - ts[ids].min()), 3),
                    "adj_gap_s_median": round(float(np.median(np.diff(ts[order]))), 3),
                    "adj_baseline_m_median": round(float(np.median(base)), 4),
                    "adj_rot_deg_median": round(float(np.median(rot)), 3),
                }
                return c, ids
        raise RuntimeError(
            f"CA-1M: no {img_per_seq} distinct frames within {self.max_span_s}s after {self.max_tries} tries"
        )

    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = None,
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0,
    ) -> dict:
        """
        Retrieve data for one sample.

        Args:
            seq_index (int): Index used to pick the capture when inside_random is off.
            img_per_seq (int): Number of distinct frames.
            seq_name (str): Optional video_id to force a capture (debugging).
            ids (list): Optional frame indices within that capture (debugging).
            aspect_ratio (float): Aspect ratio for image processing.

        Returns:
            dict: A batch of data including images, depths, and other metadata.
        """
        if seq_name is not None:
            c = next(x for x in self.captures if x["video_id"] == seq_name)
            ids = np.asarray(ids, dtype=np.int64)
            self.last_selection = None
        else:
            c, ids = self._choose(seq_index, img_per_seq)
        # Per-frame orientation of the original RGB (offline checks split crops/yield by it).
        self.last_frame_labels = [
            "portrait" if c["img_hw"][i][0] > c["img_hw"][i][1] else "landscape" for i in ids
        ]

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        depths = []
        cam_points = []
        world_points = []
        point_masks = []
        extrinsics = []
        intrinsics = []
        original_sizes = []

        with open(c["tar"], "rb") as f:
            for i in ids:
                f.seek(c["img_off"][i])
                image = cv2.imdecode(np.frombuffer(f.read(c["img_len"][i]), np.uint8), cv2.IMREAD_COLOR)
                image = np.ascontiguousarray(image[:, :, ::-1])  # BGR -> RGB
                f.seek(c["dep_off"][i])
                depth_mm = cv2.imdecode(np.frombuffer(f.read(c["dep_len"][i]), np.uint8), cv2.IMREAD_UNCHANGED)
                depth_map = np.repeat(np.repeat(depth_mm.astype(np.float32) / 1000.0, 2, axis=0), 2, axis=1)

                assert image.shape[:2] == depth_map.shape, (
                    f"Image and depth shape mismatch: {image.shape[:2]} vs {depth_map.shape}"
                )

                original_size = np.array(image.shape[:2])
                extri_opencv = np.linalg.inv(c["cam2world"][i])[:3, :]
                intri_opencv = c["K_img"][i]
                filepath = f"{c['tar']}@{c['ts_ns'][i]}"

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
                    filepath=filepath,
                )

                # Strict cropping pads to the target, so this should never trigger; fail loudly
                # rather than drop the frame and desync images from `ids`.
                if (image.shape[:2] != target_image_shape).any():
                    raise RuntimeError(
                        f"Wrong shape for {filepath}: expected {target_image_shape}, got {image.shape[:2]}"
                    )

                images.append(image)
                depths.append(depth_map)
                extrinsics.append(extri_opencv)
                intrinsics.append(intri_opencv)
                cam_points.append(cam_coords_points)
                world_points.append(world_coords_points)
                point_masks.append(point_mask)
                original_sizes.append(original_size)

        batch = {
            "seq_name": "ca1m_" + c["video_id"],
            "ids": ids,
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
