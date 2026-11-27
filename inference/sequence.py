"""输入侧: 双目录读帧/mask -> 518 crop 几何 -> mask dilation -> mean-fill。

底层原语是 (images_dir, masks_dir) 两个路径, 文件名排序后**逐位配对** —— 不依赖
"把 /images/ 换成 /masks/、把 .jpg 换成 .png" 那种后缀替换, 所以 DAVIS / Co3D /
SAM 输出 / 自己拍的序列都能直接喂, 不需要建软链。

crop 几何复刻 vggt.utils.load_fn.load_and_preprocess_images(mode="crop"):
width=518 -> 高度按比例缩放并对齐 14 的倍数 -> 若高 > 518 则中心裁剪。图 BICUBIC,
mask 最近邻。与 历史 completion transfer 实现 的 --qual-seqs 通路同一口径。

两条容易搞反的纪律:
  1. **dilation 在原分辨率做, 之后才 nearest 缩放。** 反过来 (先 nearest 缩再膨胀)
     会把最近邻缩放产生的锯齿边缘一起放大, 膨胀出来的环带形状受采样网格支配。
  2. mean-fill 用 MEAN_FILL_DEFAULT (从 training/eval_utils 导入, 不在这里重抄常量) ——
     训练时模型学的是「ImageNet 均值灰块 + mask ⇒ 忽略并另寻证据」, 把真实像素留在图里
     会让 MaskEncoder 和 attention-bias 同时收到矛盾信号。这条路径不能绕。
"""

import glob
import os
from dataclasses import dataclass, field
from typing import Optional, Sequence as Seq

import cv2
import numpy as np
import torch
from PIL import Image

import inference._paths  # noqa: F401  (sys.path bootstrap, 必须先于 training 侧 import)
from eval_utils.occlusion_injector import MEAN_FILL_DEFAULT
from inference.frame_selection import (  # noqa: F401  (TRAINED_MAX_FRAMES re-export)
    TRAINED_MAX_FRAMES,
    select_frames,
    validate_explicit_frames,
)

TARGET_WIDTH = 518
PATCH_ALIGN = 14

# 遮挡区填充预设。**只有 mean 是训练时见过的**(default_dataset.yaml
# augs.occlusion.mean_fill = ImageNet 均值, 且训练路径只有这一种填充)。black / white 是
# Issue #47 的探针 —— 用来看模型会不会把填充块当成一个黑/白实体重建出来; 对 OCCAM 各臂
# 它们是分布外输入, 对 A0-stock (从未见过任何填充) 三者同等分布外, 所以三向对比是公平的。
FILL_PRESETS = {
    "mean": MEAN_FILL_DEFAULT,
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
}

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
_MASK_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

@dataclass
class LoadedSequence:
    """一条序列的模型输入侧全部内容 (已 crop / dilate / mean-fill)。"""

    name: str
    images: torch.Tensor  # [S,3,H,W] float32 [0,1], clean (未填充)
    masked_images: torch.Tensor  # [S,3,H,W] float32 [0,1], 遮挡区已 mean-fill
    occ_mask: torch.Tensor  # [S,H,W] bool, 膨胀后的遮挡 mask
    image_paths: list = field(default_factory=list)
    mask_paths: list = field(default_factory=list)
    frame_idx: list = field(default_factory=list)  # 在源文件列表中的下标
    src_hw: tuple = (0, 0)  # 原始分辨率 (h, w), dilate_px 是在这个尺度上的
    dilate_px: int = 0
    fill_rgb: tuple = MEAN_FILL_DEFAULT  # 实际用于填充遮挡区的 RGB, [0,1]
    # 未膨胀的标注 mask, 与 occ_mask 同分辨率/同 crop。dilate_px=0 时二者相等;
    # DAVIS 可视化用它区分「原始物体投影」与「膨胀环带」。
    orig_mask: Optional[torch.Tensor] = None

    @property
    def coverage_per_frame(self) -> list:
        return [float(m.float().mean()) for m in self.occ_mask]


def _list_files(d: str, exts: Seq[str]) -> list:
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*"))):
        if os.path.splitext(f)[1].lower() in exts:
            out.append(f)
    return out


def read_mask(path: str, mask_ids=None) -> np.ndarray:
    """读单张 mask -> bool [h,w]。

    用 PIL 读而不是 cv2: palette (P 模式) PNG 在 PIL 下 np.array 拿到的是**调色板下标**,
    而 cv2.imread 会先应用调色板再转灰度 —— DAVIS-2017 的实例 1 对应深红 (128,0,0),
    转灰度约 38, `> 128` 会把整张 mask 判成空且不报错。

    (实测: 本仓库这份 DAVIS 是 2016 单物体标注, mode='L' 取值 {0,255}, 两条路径等价;
     但 `!= 0` + palette 下标是严格更宽的口径, 对 2017 多实例标注也对。)
    """
    with Image.open(path) as im:
        a = np.array(im)
    if a.ndim == 3:  # RGB/RGBA 标注: 任一通道非零即前景
        a = a[..., :3].any(axis=-1).astype(np.uint8)
    if mask_ids is not None:
        return np.isin(a, np.asarray(list(mask_ids)))
    return a != 0


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def dilate_mask(mask: np.ndarray, px: int) -> np.ndarray:
    """原分辨率二值 mask 膨胀 (px=0 原样返回)。公开给 DAVIS manifest 复用同一结构元素。"""
    return _dilate(mask, px)


def _crop_geometry(w: int, h: int) -> tuple:
    """(nw, nh, y0): 目标宽高与中心裁剪的起始行 (y0=0 表示无需裁剪)。"""
    nw = TARGET_WIDTH
    nh = round(h * (nw / w) / PATCH_ALIGN) * PATCH_ALIGN
    nh = max(PATCH_ALIGN, nh)
    y0 = (nh - TARGET_WIDTH) // 2 if nh > TARGET_WIDTH else 0
    return nw, nh, y0


def crop_geometry(w: int, h: int) -> tuple:
    """公开 crop 几何, 供 manifest 记录 (与 load_sequence 同一实现)。"""
    return _crop_geometry(w, h)


def load_sequence(
    name: str,
    images_dir: str,
    masks_dir: str,
    num_frames: int = 16,
    frame_range=None,
    dilate_px: int = 5,
    mask_ids=None,
    mean_fill: Optional[Seq[float]] = None,
    frame_ids: Optional[Seq[int]] = None,
) -> LoadedSequence:
    """读一条序列并做好全部输入侧处理。images_dir/masks_dir 排序后逐位配对。

    frame_ids 给定时**精确使用这些源文件下标**, 不再调用 select_frames 重新采样。
    DAVIS 冻结 manifest 靠这条路径保证四个条件消费同一帧清单。
    """
    images_dir = os.path.expanduser(str(images_dir).rstrip("/"))
    masks_dir = os.path.expanduser(str(masks_dir).rstrip("/"))
    img_files = _list_files(images_dir, _IMAGE_EXTS)
    mask_files = _list_files(masks_dir, _MASK_EXTS)
    assert img_files, f"{images_dir} 里没有图"
    assert mask_files, f"{masks_dir} 里没有 mask"
    assert len(img_files) == len(mask_files), (
        f"{name}: 图 {len(img_files)} 张与 mask {len(mask_files)} 张数量不等, 无法逐位配对 "
        f"({images_dir} vs {masks_dir})"
    )

    if frame_ids is not None:
        idxs = validate_explicit_frames(frame_ids, len(img_files), name)
        print(f"[seq] {name}: 使用显式帧清单 {idxs}")
    else:
        idxs = select_frames(len(img_files), num_frames, frame_range)
    fill_rgb = tuple(MEAN_FILL_DEFAULT if mean_fill is None else mean_fill)
    fill = torch.tensor(fill_rgb, dtype=torch.float32).view(1, 3, 1, 1)

    imgs, masks, orig_masks, sel_img, sel_mask, src_hw = [], [], [], [], [], None
    for i in idxs:
        ip, mp = img_files[i], mask_files[i]
        with Image.open(ip) as im:
            im = im.convert("RGB")
            w, h = im.size
            assert src_hw is None or src_hw == (h, w), (
                f"{name}: 帧尺寸不一致 ({src_hw} vs {(h, w)}, {ip})。整条序列必须同分辨率, "
                "否则 crop 几何逐帧不同、无法 stack 成一个 batch"
            )
            nw, nh, y0 = _crop_geometry(w, h)
            arr = np.array(im.resize((nw, nh), Image.Resampling.BICUBIC))
        t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0

        m0 = read_mask(mp, mask_ids)
        assert m0.shape[:2] == (h, w), (
            f"{name} 帧 {i}: mask 尺寸 {m0.shape[:2]} 与图 {(h, w)} 不一致 ({mp})"
        )
        m = _dilate(m0, dilate_px)  # 纪律: 原分辨率膨胀, 之后才缩放
        m = cv2.resize(m.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        m0 = cv2.resize(m0.astype(np.uint8), (nw, nh),
                        interpolation=cv2.INTER_NEAREST) > 0

        if y0 > 0:
            t = t[:, y0:y0 + TARGET_WIDTH, :]
            m = m[y0:y0 + TARGET_WIDTH, :]
            m0 = m0[y0:y0 + TARGET_WIDTH, :]
        imgs.append(t)
        masks.append(torch.from_numpy(m))
        orig_masks.append(torch.from_numpy(m0))
        sel_img.append(ip)
        sel_mask.append(mp)
        src_hw = (h, w)

    images = torch.stack(imgs)  # [S,3,H,W]
    occ = torch.stack(masks)  # [S,H,W]
    orig = torch.stack(orig_masks)  # [S,H,W]
    masked = torch.where(occ.unsqueeze(1), fill, images)
    return LoadedSequence(
        name=name,
        images=images,
        masked_images=masked,
        occ_mask=occ,
        orig_mask=orig,
        image_paths=sel_img,
        mask_paths=sel_mask,
        frame_idx=idxs,
        src_hw=src_hw,
        dilate_px=dilate_px,
        fill_rgb=fill_rgb,
    )
