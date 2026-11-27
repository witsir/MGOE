"""只读 RGB 的 raw 序列加载: 不读 mask、不填充。

从 `sequence.load_sequence` 拆出, 避免把 raw 推理选项混进 DAVIS 冻结 manifest 所依赖的
预处理文件哈希; crop / bicubic / patch 对齐仍复用 sequence 的同一实现。
"""

import os
from typing import Optional, Sequence as Seq

import numpy as np
import torch
from PIL import Image

from inference import sequence


def load_raw_sequence(
    name: str,
    images_dir: str,
    num_frames: int = 16,
    frame_range=None,
    frame_ids: Optional[Seq[int]] = None,
) -> sequence.LoadedSequence:
    """-> LoadedSequence, occ_mask/orig_mask 全 False, masked_images == images。"""
    images_dir = os.path.expanduser(str(images_dir).rstrip("/"))
    img_files = sequence._list_files(images_dir, sequence._IMAGE_EXTS)
    assert img_files, f"{images_dir} 里没有图"
    if frame_ids is not None:
        idxs = sequence.validate_explicit_frames(frame_ids, len(img_files), name)
    else:
        idxs = sequence.select_frames(len(img_files), num_frames, frame_range)

    imgs, sel_img, src_hw = [], [], None
    for i in idxs:
        ip = img_files[i]
        with Image.open(ip) as im:
            im = im.convert("RGB")
            w, h = im.size
            assert src_hw is None or src_hw == (h, w), (
                f"{name}: 帧尺寸不一致 ({src_hw} vs {(h, w)}, {ip})。整条序列必须同分辨率")
            nw, nh, y0 = sequence._crop_geometry(w, h)
            arr = np.array(im.resize((nw, nh), Image.Resampling.BICUBIC))
        t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        if y0 > 0:
            t = t[:, y0:y0 + sequence.TARGET_WIDTH, :]
        imgs.append(t)
        sel_img.append(ip)
        src_hw = (h, w)

    images = torch.stack(imgs)
    empty = torch.zeros(
        (images.shape[0], images.shape[-2], images.shape[-1]), dtype=torch.bool)
    return sequence.LoadedSequence(
        name=name,
        images=images,
        masked_images=images,
        occ_mask=empty,
        orig_mask=empty.clone(),
        image_paths=sel_img,
        mask_paths=[],
        frame_idx=idxs,
        src_hw=src_hw,
        dilate_px=0,
        fill_rgb=(0.0, 0.0, 0.0),
    )
