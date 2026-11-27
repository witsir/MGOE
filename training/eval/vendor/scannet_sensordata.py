"""最小 ScanNet `.sens` (SensorData v4) 读取器。

改编自官方 ScanNet repo `SensReader/python/SensorData.py`
(github.com/ScanNet/ScanNet, Apache-2.0)，OCCAM-PATCH: 只保留 eval 需要的解码路径
(逐帧 depth zlib_ushort + color jpeg + cameraToWorld pose + intrinsicDepth)，
去掉导出 png/相机轨迹等无关功能，改为惰性逐帧迭代 (整段 .sens 465MB，不全载内存)。

格式 (小端):
  uint32  version(=4)
  uint64  strlen; char[strlen] sensorName
  float[16]×4  intrinsicColor / extrinsicColor / intrinsicDepth / extrinsicDepth
  uint32  colorCompressionType (0 raw / 1 png / 2 jpeg)
  uint32  depthCompressionType (0 raw_ushort / 1 zlib_ushort / ...)
  uint32  colorWidth, colorHeight, depthWidth, depthHeight
  float   depthShift  (raw uint16 / depthShift -> 米; 通常 1000)
  uint64  numFrames
  逐帧: float[16] cameraToWorld; uint64 timestampColor, timestampDepth,
        colorSizeBytes, depthSizeBytes; bytes colorData; bytes depthData
"""

import struct
import zlib

import cv2
import numpy as np

COMPRESSION_TYPE_COLOR = {0: "raw", 1: "png", 2: "jpeg"}
COMPRESSION_TYPE_DEPTH = {0: "raw_ushort", 1: "zlib_ushort", 2: "occi_ushort"}


class SensorData:
    """惰性读取器: 打开保留文件句柄, 头部立即解析, 帧偏移建索引后按需 seek 解码。"""

    def __init__(self, filename):
        self._f = open(filename, "rb")
        f = self._f
        version = struct.unpack("I", f.read(4))[0]
        assert version == 4, f"{filename}: 不支持的 .sens 版本 {version}"
        strlen = struct.unpack("Q", f.read(8))[0]
        self.sensor_name = f.read(strlen).decode("utf-8", "replace")
        self.intrinsic_color = np.asarray(
            struct.unpack("f" * 16, f.read(64)), np.float32
        ).reshape(4, 4)
        struct.unpack("f" * 16, f.read(64))  # extrinsic_color (未用)
        self.intrinsic_depth = np.asarray(
            struct.unpack("f" * 16, f.read(64)), np.float32
        ).reshape(4, 4)
        struct.unpack("f" * 16, f.read(64))  # extrinsic_depth (未用)
        self.color_compression = COMPRESSION_TYPE_COLOR[struct.unpack("i", f.read(4))[0]]
        self.depth_compression = COMPRESSION_TYPE_DEPTH[struct.unpack("i", f.read(4))[0]]
        self.color_width, self.color_height, self.depth_width, self.depth_height = (
            struct.unpack("I" * 4, f.read(16))
        )
        self.depth_shift = struct.unpack("f", f.read(4))[0]
        self.num_frames = struct.unpack("Q", f.read(8))[0]

        # 逐帧建索引 (pose + color/depth 数据段偏移), 不读像素
        self._frames = []  # (cam2world[4,4], color_off, color_sz, depth_off, depth_sz)
        for _ in range(self.num_frames):
            cam2world = np.asarray(
                struct.unpack("f" * 16, f.read(64)), np.float32
            ).reshape(4, 4)
            f.read(16)  # timestampColor + timestampDepth (uint64×2)
            color_sz, depth_sz = struct.unpack("QQ", f.read(16))
            color_off = f.tell()
            f.seek(color_sz, 1)
            depth_off = f.tell()
            f.seek(depth_sz, 1)
            self._frames.append((cam2world, color_off, color_sz, depth_off, depth_sz))

    def __len__(self):
        return self.num_frames

    def pose(self, i):
        """cameraToWorld [4,4] (无效帧官方以全 -inf 标记, 调用方须查有限性)。"""
        return self._frames[i][0]

    def depth(self, i):
        """depth [H,W] float32, 单位米 (raw uint16 / depth_shift)。"""
        _, _, _, off, sz = self._frames[i]
        self._f.seek(off)
        raw = self._f.read(sz)
        assert self.depth_compression == "zlib_ushort", (
            f"未实现的 depth 压缩 {self.depth_compression}"
        )
        buf = zlib.decompress(raw)
        d = np.frombuffer(buf, np.uint16).reshape(self.depth_height, self.depth_width)
        return d.astype(np.float32) / self.depth_shift

    def color(self, i):
        """color [H,W,3] uint8 RGB。"""
        _, off, sz, _, _ = self._frames[i]
        self._f.seek(off)
        raw = self._f.read(sz)
        assert self.color_compression in ("jpeg", "png"), (
            f"未实现的 color 压缩 {self.color_compression}"
        )
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
