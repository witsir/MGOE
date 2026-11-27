"""跨视图恢复监督的合格像素判定 (输入共视) 与几何引导的整组遮挡生成。

合格像素 (recovery_mask) = 被合成遮挡 ∧ point_masks 有效 ∧ 输入共视:
其 GT 3D 点投到至少一个其他帧 t 时满足
  1. z > eps                      2. uv 在图像内 (nearest 取整)
  3. 对称 z-buffer |z - D_t(uv)| <= z_tol * D_t(uv)
  4. point_masks(t, uv)           5. not occ(t, uv)  —— 支持像素未被最终输入 mask 排除
计算在 loader 端、原始自洽坐标下进行 (depth / pose / world_points 由同一组相机反投影得到),
强制 fp32 + nearest。z-test 为相对容差, 对 trainer 中的相似变换归一化不变,
故与归一化后计算等价 (见 ADR-0006, tests/test_recovery_mask.py)。

生成策略见 OcclusionAugmentor: 尽量把遮挡放在候选区 C_s 上, 不保证每个遮挡像素都合格。
"""

from __future__ import annotations

from typing import Iterable

import torch

EPS = 1e-6
# 候选区 C_s 只用于引导图元中心, 在步长网格上近似计算以控制 loader 开销;
# 最终 recovery_mask 在全分辨率上逐像素精确计算。
CANDIDATE_STRIDE = 4


@torch.no_grad()
def visible_in_other_frames(
    s: int,
    ys: torch.Tensor,
    xs: torch.Tensor,
    world_points: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    depths: torch.Tensor,
    support_ok: torch.Tensor,
    z_tol: float = 0.05,
) -> torch.Tensor:
    """帧 s 的像素 (ys, xs) 的 GT 点是否在至少一个其他帧中被有效观测。

    Args:
        world_points: [S,H,W,3]; extrinsics: [S,3,4] camera-from-world (OpenCV);
        intrinsics: [S,3,3]; depths: [S,H,W] 与 world_points 同尺度;
        support_ok: [S,H,W] bool, 可作为支持观测的像素 (条件 4 ∧ 5)。
    Returns:
        [N] bool。
    """
    S, H, W = depths.shape
    X = world_points[s, ys, xs].float()  # [N,3]
    found = torch.zeros(X.shape[0], dtype=torch.bool)
    for t in range(S):
        if t == s:
            continue
        rem = (~found).nonzero(as_tuple=True)[0]
        if rem.numel() == 0:
            break
        R = extrinsics[t, :, :3].float()
        tr = extrinsics[t, :, 3].float()
        x_cam = X[rem] @ R.T + tr  # [M,3]
        z = x_cam[:, 2]
        uv = x_cam @ intrinsics[t].float().T
        u = uv[:, 0] / z.clamp(min=EPS)
        v = uv[:, 1] / z.clamp(min=EPS)
        inb = (z > EPS) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        # nearest: depth 不可 bilinear (跨深度断层会插出假值)
        ui = u.round().long().clamp(0, W - 1)
        vi = v.round().long().clamp(0, H - 1)
        d_t = depths[t].float()[vi, ui]
        z_ok = (z - d_t).abs() <= z_tol * d_t.clamp(min=EPS)
        found[rem] = inb & support_ok[t][vi, ui] & z_ok
    return found


@torch.no_grad()
def support_pixels(
    s: int,
    ys: torch.Tensor,
    xs: torch.Tensor,
    world_points: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    depths: torch.Tensor,
    valid: torch.Tensor,
    z_tol: float = 0.05,
) -> torch.Tensor:
    """[S,H,W] bool: pixels of the other frames that observe the GT points of frame s at (ys, xs),
    same projection / nearest / symmetric z-buffer test as visible_in_other_frames, with `valid`
    (point_masks) as the only support condition. Frame s itself is all False."""
    S, H, W = depths.shape
    X = world_points[s, ys, xs].float()
    out = torch.zeros(S, H, W, dtype=torch.bool)
    for t in range(S):
        if t == s:
            continue
        R = extrinsics[t, :, :3].float()
        tr = extrinsics[t, :, 3].float()
        x_cam = X @ R.T + tr
        z = x_cam[:, 2]
        uv = x_cam @ intrinsics[t].float().T
        u = uv[:, 0] / z.clamp(min=EPS)
        v = uv[:, 1] / z.clamp(min=EPS)
        inb = (z > EPS) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ui = u.round().long().clamp(0, W - 1)
        vi = v.round().long().clamp(0, H - 1)
        d_t = depths[t].float()[vi, ui]
        ok = inb & valid[t][vi, ui] & ((z - d_t).abs() <= z_tol * d_t.clamp(min=EPS))
        out[t, vi[ok], ui[ok]] = True
    return out


@torch.no_grad()
def support_views(
    world_points: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    depths: torch.Tensor,
    support_ok: torch.Tensor,
    pixels: torch.Tensor,
    z_tol: float = 0.05,
) -> torch.Tensor:
    """[S,H,W] int64 位掩码: pixels 中每个像素的 GT 点被哪些其他帧有效观测 (bit t), 其余像素为 0。

    与 visible_in_other_frames 同一套判据 (z > eps, 图内, nearest, 对称 z-buffer, support_ok(t, uv)),
    但逐帧全部检查、不在找到第一帧后停止; 并且按双线性采样的覆盖范围判定: 投影点四个相邻像素 (floor / floor+1)
    都须满足 support_ok 与对称 z-buffer, 否则插值会混入被遮挡像素或跨深度断层的其他表面颜色。
    几何对应补全 (G-pure) 用它固定每个像素的来源视角:
    来源集合只由 GT 决定, 预测几何只决定在来源帧的哪里采样, 模型无法通过改变来源或权重逃避损失。
    support_ok 通常取 point_masks ∧ ¬occ ∧ rgb_target_valid (来源像素有效、未被输入 mask 遮挡、RGB 是该表面)。
    """
    S, H, W = depths.shape
    assert S <= 63, "位掩码最多 63 帧"
    out = torch.zeros(S, H, W, dtype=torch.int64)
    for s in range(S):
        ys, xs = pixels[s].nonzero(as_tuple=True)
        if ys.numel() == 0:
            continue
        X = world_points[s, ys, xs].float()
        bits = torch.zeros(ys.numel(), dtype=torch.int64)
        for t in range(S):
            if t == s:
                continue
            x_cam = X @ extrinsics[t, :, :3].float().T + extrinsics[t, :, 3].float()
            z = x_cam[:, 2]
            uv = x_cam @ intrinsics[t].float().T
            u = uv[:, 0] / z.clamp(min=EPS)
            v = uv[:, 1] / z.clamp(min=EPS)
            ok = (z > EPS) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)  # 插值四邻域都在图内
            x0 = u.floor().long().clamp(0, W - 1)
            y0 = v.floor().long().clamp(0, H - 1)
            for vi in (y0, (y0 + 1).clamp(max=H - 1)):
                for ui in (x0, (x0 + 1).clamp(max=W - 1)):
                    d_t = depths[t].float()[vi, ui]
                    ok &= support_ok[t][vi, ui] & ((z - d_t).abs() <= z_tol * d_t.clamp(min=EPS))
            bits |= ok.long() << t
        out[s, ys, xs] = bits
    return out


@torch.no_grad()
def compute_candidate_masks(
    world_points: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    depths: torch.Tensor,
    point_masks: torch.Tensor,
    frames: Iterable[int],
    z_tol: float = 0.05,
    stride: int = CANDIDATE_STRIDE,
) -> torch.Tensor:
    """候选区 C_s: GT 有效, 且不考虑合成遮挡时在至少一个其他帧中可见。

    只对 frames 中的帧计算, 其余帧为 False。在步长网格上判定后按块展开,
    再与全分辨率 point_masks 取交。返回 [S,H,W] bool。
    """
    S, H, W = depths.shape
    cand = torch.zeros(S, H, W, dtype=torch.bool)
    grid = torch.zeros(H, W, dtype=torch.bool)
    grid[::stride, ::stride] = True
    for s in frames:
        ys, xs = (point_masks[s] & grid).nonzero(as_tuple=True)
        if ys.numel() == 0:
            continue
        found = visible_in_other_frames(
            s, ys, xs, world_points, extrinsics, intrinsics, depths, point_masks, z_tol
        )
        coarse = torch.zeros((H + stride - 1) // stride, (W + stride - 1) // stride, dtype=torch.bool)
        coarse[ys[found] // stride, xs[found] // stride] = True
        dense = coarse.repeat_interleave(stride, 0).repeat_interleave(stride, 1)[:H, :W]
        cand[s] = dense & point_masks[s]
    return cand


@torch.no_grad()
def compute_recovery_mask(
    world_points: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    depths: torch.Tensor,
    point_masks: torch.Tensor,
    occlusion_mask: torch.Tensor,
    z_tol: float = 0.05,
) -> torch.Tensor:
    """跨视图恢复监督的合格像素 occ ∧ point_masks ∧ 输入共视, [S,H,W] bool。"""
    S, H, W = depths.shape
    occ = occlusion_mask.bool()
    valid = point_masks.bool()
    support_ok = valid & ~occ
    rec = torch.zeros(S, H, W, dtype=torch.bool)
    for s in range(S):
        ys, xs = (occ[s] & valid[s]).nonzero(as_tuple=True)
        if ys.numel() == 0:
            continue
        found = visible_in_other_frames(
            s, ys, xs, world_points, extrinsics, intrinsics, depths, support_ok, z_tol
        )
        rec[s, ys[found], xs[found]] = True
    return rec
