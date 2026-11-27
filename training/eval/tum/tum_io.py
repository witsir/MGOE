"""TUM RGB-D Dynamic Objects: frames_v1 帧库读取 (帧库由数据根
preprocess_datasets_scripts/tum_rgbd/extract_frames.py 于 2026-11-04 生成)。

帧库每序列:
  rgb/<idx>.png   原始 640x480 RGB (freiburg3 官方已去畸变; freiburg2 按官方建议不去畸变,
                  直接使用公布的 pinhole 内参, 畸变系数只在 meta.json 记录供参考)
  depth/<idx>.png 16UC1 (/5000 = 米); raw pose 评估不读取
  frames.tsv      idx, stamp, depth_stamp, depth_dt_ms, gt_dt_ms, T00..T33
  meta.json       K [fx,fy,cx,cy], dist, depth_scale, 关联参数

坐标约定: frames.tsv 的 T = camera-to-world (TUM groundtruth.txt 原始位姿, 彩色相机光心在世界系),
不做任何坐标转换。模型输出 extri = camera-from-world, 转换在 metrics.py。
TUM 不使用 Bonn 的 T_ROS / T_M / SIGMA (Bonn 的 GT 标定尺度修正只属于 Bonn)。
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np

DEFAULT_ROOT = os.environ.get(
    "OCCAM_TUM_ROOT",
    os.path.join(os.environ.get("OCCAM_DATA_ROOT", os.path.expanduser("~/data/datasets/OCCAM")),
                 "tum_rgbd", "derived", "frames_v1"))
H, W = 480, 640
DEPTH_SCALE = 1.0 / 5000.0

# 源序列分组 (2026-11-04 用户计划): 运动相机 7 序列为主表, sitting_static / walking_static
# 为相机近静止参照 (仍含动态人物); 另按 desk / sitting / walking 分组展示。
CATEGORY = {
    "rgbd_dataset_freiburg2_desk_with_person": "desk",
    "rgbd_dataset_freiburg3_sitting_static": "sitting",
    "rgbd_dataset_freiburg3_sitting_xyz": "sitting",
    "rgbd_dataset_freiburg3_sitting_halfsphere": "sitting",
    "rgbd_dataset_freiburg3_sitting_rpy": "sitting",
    "rgbd_dataset_freiburg3_walking_static": "walking",
    "rgbd_dataset_freiburg3_walking_xyz": "walking",
    "rgbd_dataset_freiburg3_walking_halfsphere": "walking",
    "rgbd_dataset_freiburg3_walking_rpy": "walking",
}
STATIC_REF = {"rgbd_dataset_freiburg3_sitting_static", "rgbd_dataset_freiburg3_walking_static"}


def list_sequences(root: str = DEFAULT_ROOT) -> list:
    return sorted(d for d in os.listdir(root)
                  if d.startswith("rgbd_dataset_freiburg") and os.path.isdir(os.path.join(root, d)))


def load_sequence(name: str, root: str = DEFAULT_ROOT) -> dict:
    """读帧库一整个序列。返回 idx (int64 [N]), ts (float64 [N], 秒), T ([N,4,4] camera-to-world),
    meta, dir; 帧按 stamp 升序 (extract_frames.py 保证)。"""
    d = os.path.join(root, name)
    meta = json.load(open(os.path.join(d, "meta.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "frames.tsv")), delimiter="\t"))
    idx = np.array([int(r["idx"]) for r in rows], np.int64)
    ts = np.array([float(r["stamp"]) for r in rows], np.float64)
    T = np.array([[float(r[f"T{i}{j}"]) for i in range(4) for j in range(4)]
                  for r in rows], np.float64).reshape(-1, 4, 4)
    return dict(name=name, meta=meta, idx=idx, ts=ts, T=T, n=len(rows), dir=d)


def read_rgb(seq: dict, i: int) -> np.ndarray:
    """uint8 RGB [H,W,3] (BGR→RGB), 不去畸变 (同帧库口径)。"""
    import cv2
    path = os.path.join(seq["dir"], "rgb", f"{int(seq['idx'][i]):06d}.png")
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
