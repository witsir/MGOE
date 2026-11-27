"""Bonn RGB-D Dynamic: 序列读取、帧关联、GT 位姿与去畸变。

坐标约定 (2026-10-07 逐帧渲染验证, 见 docs/specs/dynamic-benchmark.md):
  T_gt<-cam_i = T_ros · T_i · T_ros · T_m
  T_i 为 groundtruth.txt 第 i 行 (tx ty tz qx qy qz qw), T_ros 为官方 ROS 节点 bug 的轴置换
  (自逆), T_m 为 marker→传感器标定。T_m 的旋转块带约 1.059 的均匀尺度: 传感器深度单位 × σ
  = GT 点云的米。去掉该尺度后静态区偏差从 −5..+1 cm 变为 −10..−17 cm, 故必须保留。

RGB 有畸变、depth 已配准到 RGB; 这里把 RGB / depth 统一去畸变到同一针孔网格 (K 不变,
边界外像素记为无效)。depth 单位: 原始 uint16 / 5000 = 传感器米。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# 数据根; 计算节点无法挂 sshfs 时可用 OCCAM_BONN_ROOT 指向 /public 上的副本
DEFAULT_ROOT = os.environ.get("OCCAM_BONN_ROOT", os.path.join(os.environ.get("OCCAM_DATA_ROOT", os.path.expanduser("~/data/datasets/OCCAM")), "bonn"))
H, W = 480, 640
K = np.array([[542.822841, 0.0, 315.593520], [0.0, 542.576870, 237.756098], [0.0, 0.0, 1.0]])
DIST = np.array([0.039903, -0.099343, -0.000730, -0.000144, 0.0])
DEPTH_SCALE = 1.0 / 5000.0
T_ROS = np.array([[-1.0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
T_M = np.array([[1.0157, 0.1828, -0.2389, 0.0113], [0.0009, -0.8431, -0.6413, -0.0098],
                [-0.3009, 0.6147, -0.8085, 0.0111], [0, 0, 0, 1.0]])
SIGMA = float(np.cbrt(np.linalg.det(T_M[:3, :3])))  # 传感器单位 → GT 米 (≈1.059)
STATIC_SEQUENCES = ("rgbd_bonn_static", "rgbd_bonn_static_close_far")
ASSOC_TOL = 0.02  # 秒; rgb / gt 与 depth 时间戳的最大偏差


@dataclass
class Frame:
    ts: float  # depth 时间戳 (帧锚)
    rgb: str
    depth: str
    T_gt_cam: np.ndarray  # 4x4 相似变换: 传感器坐标 → GT 点云坐标

    @property
    def center(self) -> np.ndarray:
        return self.T_gt_cam[:3, 3]

    @property
    def rotation(self) -> np.ndarray:
        return self.T_gt_cam[:3, :3] / SIGMA


@dataclass
class Sequence:
    name: str
    frames: List[Frame] = field(default_factory=list)
    n_depth_listed: int = 0
    n_depth_missing: int = 0
    n_unassociated: int = 0

    @property
    def is_static(self) -> bool:
        return self.name in STATIC_SEQUENCES


def list_sequences(root: str = DEFAULT_ROOT) -> List[str]:
    return sorted(d for d in os.listdir(root)
                  if d.startswith("rgbd_bonn_") and os.path.isdir(os.path.join(root, d)))


def _read_list(path):
    with open(path) as f:
        return [line.split() for line in f if line.strip() and not line.startswith("#")]


def gt_pose_to_T(row) -> np.ndarray:
    """groundtruth.txt 一行 → 传感器坐标到 GT 点云坐标的 4x4 相似变换。"""
    t = np.asarray(row[1:4], dtype=np.float64)
    q = np.asarray(row[4:8], dtype=np.float64)  # qx qy qz qw
    T_i = np.eye(4)
    T_i[:3, :3] = Rotation.from_quat(q).as_matrix()
    T_i[:3, 3] = t
    return T_ROS @ T_i @ T_ROS @ T_M


def load_sequence(name: str, root: str = DEFAULT_ROOT, tol: float = ASSOC_TOL) -> Sequence:
    """以实际存在的 depth 为锚, 就近关联 rgb 与 GT 位姿; 任一超出 tol 的帧丢弃。"""
    d = os.path.join(root, name)
    rgb = _read_list(os.path.join(d, "rgb.txt"))
    gt = _read_list(os.path.join(d, "groundtruth.txt"))
    depth = _read_list(os.path.join(d, "depth.txt"))
    rgb_t = np.array([float(r[0]) for r in rgb])
    gt_t = np.array([float(r[0]) for r in gt])

    seq = Sequence(name, n_depth_listed=len(depth))
    for ts_s, rel in depth:
        path = os.path.join(d, rel)
        if not os.path.exists(path):
            seq.n_depth_missing += 1
            continue
        ts = float(ts_s)
        i = int(np.argmin(np.abs(rgb_t - ts)))
        j = int(np.argmin(np.abs(gt_t - ts)))
        if abs(rgb_t[i] - ts) > tol or abs(gt_t[j] - ts) > tol:
            seq.n_unassociated += 1
            continue
        seq.frames.append(Frame(ts, os.path.join(d, rgb[i][1]), path, gt_pose_to_T(gt[j])))
    return seq


_MAPS = None


def _undistort_maps():
    global _MAPS
    if _MAPS is None:
        mx, my = cv2.initUndistortRectifyMap(K, DIST, None, K, (W, H), cv2.CV_32FC1)
        inb = cv2.remap(np.ones((H, W), np.uint8), mx, my, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        _MAPS = (mx, my, inb)
    return _MAPS


_DMAPS = None


def _distort_maps():
    """去畸变网格 → 原始网格的采样坐标 (原始像素在去畸变网格中的位置), 供 cv2.remap。"""
    global _DMAPS
    if _DMAPS is None:
        uv = np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1).reshape(-1, 1, 2).astype(np.float64)
        und = cv2.undistortPointsIter(uv, K, DIST, None, K, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-6))
        und = und.reshape(H, W, 2).astype(np.float32)
        _DMAPS = (und[..., 0], und[..., 1])
    return _DMAPS


def undistort_labels(img: np.ndarray) -> np.ndarray:
    """原始网格上的标签图 → 去畸变网格 (nearest, 越界为 0)。"""
    mx, my, _ = _undistort_maps()
    return cv2.remap(img, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def distort_labels(img: np.ndarray) -> np.ndarray:
    """去畸变网格上的标签图 → 原始网格 (nearest, 越界为 0)。"""
    ux, uy = _distort_maps()
    return cv2.remap(img, ux, uy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def read_rgb(frame: Frame) -> np.ndarray:
    """去畸变 RGB, uint8 [H,W,3]。"""
    mx, my, _ = _undistort_maps()
    img = cv2.cvtColor(cv2.imread(frame.rgb, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def read_depth(frame: Frame) -> np.ndarray:
    """去畸变 depth (传感器米), float32 [H,W], 无效 = 0 (nearest 重采样, 不插值)。"""
    mx, my, _ = _undistort_maps()
    d = cv2.imread(frame.depth, cv2.IMREAD_UNCHANGED).astype(np.float32) * DEPTH_SCALE
    return cv2.remap(d, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def valid_region() -> np.ndarray:
    """去畸变后仍落在原图内的像素。"""
    return _undistort_maps()[2]
