# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Portions of this file have been modified by the OCCAM project author.


import torch
import torch.nn.functional as F

from dataclasses import dataclass
from vggt.utils.pose_enc import extri_intri_to_pose_encoding
from train_utils.general import check_and_fix_inf_nan
from math import ceil, floor


@dataclass(eq=False)
class MultitaskLoss(torch.nn.Module):
    """
    Multi-task loss module that combines different loss types for VGGT.

    Supports:
    - Camera loss
    - Depth loss
    - Point loss
    - Tracking loss (not cleaned yet, dirty code is at the bottom of this file)
    """

    def __init__(
        self,
        camera=None,
        depth=None,
        point=None,
        track=None,
        completion=None,
        covis=None,
        geo_completion=None,
        **kwargs,
    ):
        super().__init__()
        # Loss configuration dictionaries for each task
        self.camera = camera
        self.depth = depth
        self.point = point
        self.track = track
        self.completion = completion
        self.covis = covis
        self.geo_completion = geo_completion

    def forward(self, predictions, batch) -> torch.Tensor:
        """
        Compute the total multi-task loss.

        Args:
            predictions: Dict containing model predictions for different tasks
            batch: Dict containing ground truth data and masks

        Returns:
            Dict containing individual losses and total objective
        """
        total_loss = 0
        loss_dict = {}

        # Camera pose loss - if pose encodings are predicted
        if "pose_enc_list" in predictions:
            camera_loss_dict = compute_camera_loss(predictions, batch, **self.camera)
            camera_loss = camera_loss_dict["loss_camera"] * self.camera["weight"]
            total_loss = total_loss + camera_loss
            loss_dict.update(camera_loss_dict)

        # Depth estimation loss - if depth maps are predicted
        if "depth" in predictions:
            depth_loss_dict = compute_depth_loss(predictions, batch, **self.depth)
            depth_loss = (
                depth_loss_dict["loss_conf_depth"]
                + depth_loss_dict["loss_reg_depth"]
                + depth_loss_dict["loss_grad_depth"]
            )
            depth_loss = depth_loss * self.depth["weight"]
            total_loss = total_loss + depth_loss
            loss_dict.update(depth_loss_dict)

        # 3D point reconstruction loss - if world points are predicted
        if "world_points" in predictions:
            point_loss_dict = compute_point_loss(predictions, batch, **self.point)
            point_loss = (
                point_loss_dict["loss_conf_point"]
                + point_loss_dict["loss_reg_point"]
                + point_loss_dict["loss_grad_point"]
            )
            point_loss = point_loss * self.point["weight"]
            total_loss = total_loss + point_loss
            loss_dict.update(point_loss_dict)

        # 「一份 recovery_mask 多个消费者」(ADR-0006): 合格像素由 loader 在生成遮挡时算好,
        # completion 用它筛选监督像素, A6 用它作正负标签, 不在 loss 中重算。
        completion_on = "comp_rgb" in predictions and self.completion is not None
        covis_on = "covis_logits" in predictions and self.covis is not None

        # Completion loss - if completion RGB and confidence are predicted
        if completion_on:
            comp_loss_dict = compute_completion_loss(predictions, batch, **self.completion)
            comp_loss = comp_loss_dict["loss_reg_comp"] * self.completion["weight"]
            total_loss = total_loss + comp_loss
            loss_dict.update(comp_loss_dict)

        # Covisibility classification loss (A6) - per-pixel co-observed / not
        if covis_on:
            covis_loss_dict = compute_covis_loss(predictions, batch, **self.covis)
            covis_loss = covis_loss_dict["loss_covis"] * self.covis["weight"]
            total_loss = total_loss + covis_loss
            loss_dict.update(covis_loss_dict)

        # G-pure: 𝒜 上的重投影光度损失 (预测 depth + 预测相机, 来源帧由 loader 的 support_views 固定)
        if self.geo_completion is not None:
            # 启用后缺输入直接报错, 不静默退化成只训练原损失
            missing = [k for k in ("support_views",) if k not in batch] + [k for k in ("pose_enc", "depth") if k not in predictions]
            if missing:
                raise KeyError(f"loss.geo_completion 已启用, 但缺少 {missing} (support_views 需 geo_completion: true)")
            geo_dict = compute_geometric_completion_loss(predictions, batch, **self.geo_completion)
            total_loss = total_loss + geo_dict["loss_photo_comp"] * self.geo_completion["weight"]
            loss_dict.update(geo_dict)

        # Tracking loss - confidence-free L1 track loss + visibility/confidence BCE (VGGT Eq. track)
        if "track_list" in predictions and self.track is not None:
            track_loss_dict = compute_track_loss(predictions, batch, **self.track)
            track_loss = (
                track_loss_dict["loss_track"]
                + self.track.get("vis_weight", 1.0) * track_loss_dict["loss_vis"]
                + self.track.get("conf_weight", 1.0)
                * track_loss_dict["loss_conf_track"]
            )
            track_loss = track_loss * self.track["weight"]
            total_loss = total_loss + track_loss
            loss_dict.update(track_loss_dict)

        # Name matches logging.scalar_keys_to_log so that the trainer's
        # _update_and_log_scalars picks it up like any other loss.
        loss_dict["loss_objective"] = total_loss

        return loss_dict


def compute_camera_loss(
    pred_dict,  # predictions dict, contains pose encodings
    batch_data,  # ground truth and mask batch dict
    loss_type="l1",  # "l1" or "l2" loss
    gamma=0.6,  # temporal decay weight for multi-stage training
    pose_encoding_type="absT_quaR_FoV",
    weight_trans=1.0,  # weight for translation loss
    weight_rot=1.0,  # weight for rotation loss
    weight_focal=0.5,  # weight for focal length loss
    **kwargs,
):
    # List of predicted pose encodings per stage
    pred_pose_encodings = pred_dict["pose_enc_list"]
    # Binary mask for valid points per frame (B, N, H, W)
    point_masks = batch_data["point_masks"]
    # Sequence-level validity (B,): enough valid GT points over all frames for the scene-scale normalization
    # (which averages over every frame; frame 0 only fixes the origin), and finite pose GT on every frame.
    # Number of prediction stages
    n_stages = len(pred_pose_encodings)

    # Get ground truth camera extrinsics and intrinsics
    gt_extrinsics = batch_data["extrinsics"]
    gt_intrinsics = batch_data["intrinsics"]
    image_hw = batch_data["images"].shape[-2:]

    # Encode ground truth pose to match predicted encoding format
    gt_pose_encoding = extri_intri_to_pose_encoding(
        gt_extrinsics, gt_intrinsics, image_hw, pose_encoding_type=pose_encoding_type
    )
    finite = lambda x: torch.isfinite(x).flatten(1).all(dim=1)  # noqa: E731  (encoding alone can hide NaN GT)
    valid_frame_mask = ((point_masks.flatten(1).sum(dim=1) > 100) & finite(gt_extrinsics) & finite(gt_intrinsics)
                        & finite(gt_pose_encoding))

    # Initialize loss accumulators for translation, rotation, focal length
    total_loss_T = total_loss_R = total_loss_FL = 0

    # Compute loss for each prediction stage with temporal weighting
    for stage_idx in range(n_stages):
        # Later stages get higher weight (gamma^0 = 1.0 for final stage)
        stage_weight = gamma ** (n_stages - stage_idx - 1)
        pred_pose_stage = pred_pose_encodings[stage_idx]

        if valid_frame_mask.sum() == 0:
            # If no valid frames, set losses to zero to avoid gradient issues
            loss_T_stage = (pred_pose_stage * 0).mean()
            loss_R_stage = (pred_pose_stage * 0).mean()
            loss_FL_stage = (pred_pose_stage * 0).mean()
        else:
            # Only consider valid frames for loss computation
            loss_T_stage, loss_R_stage, loss_FL_stage = camera_loss_single(
                pred_pose_stage[valid_frame_mask].clone(),
                gt_pose_encoding[valid_frame_mask].clone(),
                loss_type=loss_type,
            )
        # Accumulate weighted losses across stages
        total_loss_T += loss_T_stage * stage_weight
        total_loss_R += loss_R_stage * stage_weight
        total_loss_FL += loss_FL_stage * stage_weight

    # Average over all stages
    avg_loss_T = total_loss_T / n_stages
    avg_loss_R = total_loss_R / n_stages
    avg_loss_FL = total_loss_FL / n_stages

    # Compute total weighted camera loss
    total_camera_loss = (
        avg_loss_T * weight_trans + avg_loss_R * weight_rot + avg_loss_FL * weight_focal
    )

    # Return loss dictionary with individual components
    return {
        "loss_camera": total_camera_loss,
        "loss_T": avg_loss_T,
        "loss_R": avg_loss_R,
        "loss_FL": avg_loss_FL,
    }


def camera_loss_single(pred_pose_enc, gt_pose_enc, loss_type="l1"):
    """
    Computes translation, rotation, and focal loss for a batch of pose encodings.

    Args:
        pred_pose_enc: (N, D) predicted pose encoding
        gt_pose_enc: (N, D) ground truth pose encoding
        loss_type: "l1" (abs error) or "l2" (euclidean error)
    Returns:
        loss_T: translation loss (mean)
        loss_R: rotation loss (mean)
        loss_FL: focal length/intrinsics loss (mean)

    NOTE: The paper uses smooth l1 loss, but we found l1 loss is more stable than smooth l1 and l2 loss.
        So here we use l1 loss.
    """
    if loss_type == "l1":
        # Translation: first 3 dims; Rotation: next 4 (quaternion); Focal/Intrinsics: last dims
        loss_T = (pred_pose_enc[..., :3] - gt_pose_enc[..., :3]).abs()
        loss_R = (pred_pose_enc[..., 3:7] - gt_pose_enc[..., 3:7]).abs()
        loss_FL = (pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:]).abs()
    elif loss_type == "l2":
        # L2 norm for each component
        loss_T = (pred_pose_enc[..., :3] - gt_pose_enc[..., :3]).norm(
            dim=-1, keepdim=True
        )
        loss_R = (pred_pose_enc[..., 3:7] - gt_pose_enc[..., 3:7]).norm(dim=-1)
        loss_FL = (pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:]).norm(dim=-1)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    # Check/fix numerical issues (nan/inf) for each loss component
    loss_T = check_and_fix_inf_nan(loss_T, "loss_T")
    loss_R = check_and_fix_inf_nan(loss_R, "loss_R")
    loss_FL = check_and_fix_inf_nan(loss_FL, "loss_FL")

    # Clamp outlier translation loss to prevent instability, then average
    loss_T = loss_T.clamp(max=100).mean()
    loss_R = loss_R.mean()
    loss_FL = loss_FL.mean()

    return loss_T, loss_R, loss_FL


def compute_point_loss(
    predictions,
    batch,
    gamma=1.0,
    alpha=0.2,
    gradient_loss_fn="",
    valid_range=-1,
    **kwargs,
):
    """
    Compute point loss.

    Args:
        predictions: Dict containing 'world_points' and 'world_points_conf'
        batch: Dict containing ground truth 'world_points' and 'point_masks'
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
        gradient_loss_fn: Type of gradient loss to apply
        valid_range: Quantile range for outlier filtering
    """
    pred_points = predictions["world_points"]
    pred_points_conf = predictions["world_points_conf"]
    gt_points = batch["world_points"]
    gt_points_mask = batch["point_masks"]

    gt_points = check_and_fix_inf_nan(gt_points, "gt_points")

    if gt_points_mask.sum() < 100:
        # If there are less than 100 valid points, skip this batch
        dummy_loss = (0.0 * pred_points).mean()
        loss_dict = {
            f"loss_conf_point": dummy_loss,
            f"loss_reg_point": dummy_loss,
            f"loss_grad_point": dummy_loss,
        }
        return loss_dict

    # Compute confidence-weighted regression loss with optional gradient loss
    loss_conf, loss_grad, loss_reg = regression_loss(
        pred_points,
        gt_points,
        gt_points_mask,
        conf=pred_points_conf,
        gradient_loss_fn=gradient_loss_fn,
        gamma=gamma,
        alpha=alpha,
        valid_range=valid_range,
    )

    loss_dict = {
        f"loss_conf_point": loss_conf,
        f"loss_reg_point": loss_reg,
        f"loss_grad_point": loss_grad,
    }

    return loss_dict


def compute_depth_loss(
    predictions,
    batch,
    gamma=1.0,
    alpha=0.2,
    gradient_loss_fn="",
    valid_range=-1,
    **kwargs,
):
    """
    Compute depth loss.

    Args:
        predictions: Dict containing 'depth' and 'depth_conf'
        batch: Dict containing ground truth 'depths' and 'point_masks'
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
        gradient_loss_fn: Type of gradient loss to apply
        valid_range: Quantile range for outlier filtering
    """
    pred_depth = predictions["depth"]
    pred_depth_conf = predictions["depth_conf"]

    gt_depth = batch["depths"]
    gt_depth = check_and_fix_inf_nan(gt_depth, "gt_depth")
    gt_depth = gt_depth[..., None]  # (B, H, W, 1)
    gt_depth_mask = batch[
        "point_masks"
    ].clone()  # 3D points derived from depth map, so we use the same mask

    if gt_depth_mask.sum() < 100:
        # If there are less than 100 valid points, skip this batch
        dummy_loss = (0.0 * pred_depth).mean()
        loss_dict = {
            f"loss_conf_depth": dummy_loss,
            f"loss_reg_depth": dummy_loss,
            f"loss_grad_depth": dummy_loss,
        }
        return loss_dict

    # NOTE: we put conf inside regression_loss so that we can also apply conf loss to the gradient loss in a multi-scale manner
    # this is hacky, but very easier to implement
    # Occluded GT-valid pixels skip the outlier quantile: their large errors come from being occluded,
    # not from label noise, and they are what OCCAM has to learn to recover (still clamped at hard_max).
    occ = batch.get("occlusion_mask")
    loss_conf, loss_grad, loss_reg = regression_loss(
        pred_depth,
        gt_depth,
        gt_depth_mask,
        conf=pred_depth_conf,
        gradient_loss_fn=gradient_loss_fn,
        gamma=gamma,
        alpha=alpha,
        valid_range=valid_range,
        no_quantile_mask=occ.bool() if occ is not None else None,
    )

    loss_dict = {
        f"loss_conf_depth": loss_conf,
        f"loss_reg_depth": loss_reg,
        f"loss_grad_depth": loss_grad,
    }

    return loss_dict


def compute_val_metrics(predictions, batch):
    """Arm-independent validation metrics (not part of any objective).

    Depth AbsRel in the normalized scene frame shared by every arm (prediction vs the normalized
    GT depth, no per-sample alignment), split into: all GT-valid pixels, visible ones (outside the
    input mask) and occluded-recoverable ones (recovery_mask). The loss terms are arm-specific
    (completion / covis enter loss_objective), so these keys are what arms are compared on.
    A region with no pixels in the batch yields NaN, which the trainer drops from the meters.
    """
    pred = predictions["depth"][..., 0].float()
    gt = batch["depths"].float()
    valid = batch["point_masks"] & (gt > 0)
    occ = batch["occlusion_mask"]
    rel = (pred - gt).abs() / gt.clamp(min=1e-6)

    def mean_over(mask):
        n = mask.sum()
        return rel[mask].sum() / n if n > 0 else torch.tensor(float("nan"), device=rel.device)

    out = {
        "metric_depth_absrel": mean_over(valid),
        "metric_depth_absrel_visible": mean_over(valid & ~occ),
        "metric_depth_absrel_recovery": mean_over(valid & batch["recovery_mask"]),
    }
    return out


def compute_completion_loss(
    predictions,
    batch,
    min_pixels=100,
    **kwargs,
):
    """Auxiliary RGB completion: mean per-pixel RGB error (L2 over channels) on 𝒜 = recovery_mask ∧
    rgb_target_valid, i.e. occluded pixels whose surface another actual input view sees. Plain
    regression, no confidence weighting: hard pixels (the ones a single view cannot guess) keep
    their full weight. Fewer than min_pixels in 𝒜 gives a graph-connected zero."""
    pred_rgb = predictions["comp_rgb"]
    occ = batch["occlusion_mask"].bool()
    comp_mask = batch["recovery_mask"].bool()
    if "rgb_target_valid" in batch:
        comp_mask = comp_mask & batch["rgb_target_valid"].bool()

    # .item() 每 step 强制一次 GPU sync; 量级可忽略, 换取即时的管线健康度监控。
    # 只在同混合同采样下看相对变化: 绝对值由数据集 GT 密度主导 (跨数据集 0.09-0.86),
    # 且对 z_tol 不敏感, 不可用作其校准刻度 —— 实测表见 Completion 监督方案。
    pixel_ratio = comp_mask.sum().item() / max(occ.sum().item(), 1)
    if occ.sum() < min_pixels or comp_mask.sum() < min_pixels:
        return {"loss_reg_comp": (0.0 * pred_rgb).mean(), "comp_pixel_ratio": pixel_ratio if occ.any() else 0.0}

    gt_rgb = check_and_fix_inf_nan(batch["clean_images"].permute(0, 1, 3, 4, 2), "gt_clean_rgb")
    err = torch.norm(gt_rgb[comp_mask] - pred_rgb[comp_mask], dim=-1)
    return {"loss_reg_comp": check_and_fix_inf_nan(err, "loss_reg_comp").mean(), "comp_pixel_ratio": pixel_ratio}


def geometric_completion(depth, extrinsics, intrinsics, images, target, region, support, occlusion_mask=None):
    """几何对应补全 (G-pure) 的单样本核心: 用给定几何把 region 像素投到固定的来源帧并采样颜色。

    depth [S,H,W]; extrinsics [S,3,4] camera-from-world; intrinsics [S,3,3]; images [S,3,H,W] 输入图 (来源颜色);
    target [S,3,H,W] 遮挡前原图 C*; region [S,H,W] bool (𝒜); support [S,H,W] int64 来源位掩码 (support_views, GT 固定)。
    像素坐标以整数为像素中心 (与 unproject_depth_map_to_point_map、recovery_mask 一致), grid_sample 用 align_corners=True。
    来源集合与权重只由 support 决定: 投影越界 (border 采样) 或插值四邻域碰到来源帧的遮挡区 (混入填充色) 都保留在损失里, 只计数。
    Returns dict: err [N] 每像素对各来源 L1 (RGB 均值) 的平均; color [N,3] 各来源采样颜色的平均 (评估用);
    s / ys / xs 像素位置; n_pairs; n_oob (越界或在相机后方); n_masked (图内且插值四邻域含来源帧 occlusion_mask 像素)。
    """
    S, _, H, W = images.shape
    dev = depth.device
    errs, cols, ss, yss, xss = [], [], [], [], []
    n_pairs = n_oob = n_masked = 0
    for s in range(S):
        sel = region[s] & (support[s] != 0)
        ys, xs = sel.nonzero(as_tuple=True)
        if ys.numel() == 0:
            continue
        d = depth[s, ys, xs]
        pix = torch.stack([xs.to(d.dtype), ys.to(d.dtype), torch.ones_like(d)], -1)  # [N,3]
        cam = (pix @ torch.linalg.inv(intrinsics[s]).T) * d[:, None]
        X = (cam - extrinsics[s, :, 3]) @ extrinsics[s, :, :3]  # R^T (x_cam - t), 按行向量写
        bits = support[s, ys, xs]
        tgt = target[s][:, ys, xs].T  # [N,3]
        err_sum = torch.zeros_like(d)
        col_sum = torch.zeros_like(tgt)
        cnt = torch.zeros_like(d)
        for t in range(S):
            use = ((bits >> t) & 1).bool()
            if t == s or not use.any():
                continue
            x_cam = X[use] @ extrinsics[t, :, :3].T + extrinsics[t, :, 3]
            z = x_cam[:, 2]
            uv = x_cam @ intrinsics[t].T
            u = uv[:, 0] / z.clamp(min=1e-6)
            v = uv[:, 1] / z.clamp(min=1e-6)
            grid = torch.stack([u / (W - 1) * 2 - 1, v / (H - 1) * 2 - 1], -1)[None, None]  # [1,1,M,2]
            c = F.grid_sample(images[t][None].to(grid.dtype), grid, mode="bilinear", padding_mode="border",
                              align_corners=True)[0, :, 0].T  # [M,3]
            e = (c - tgt[use]).abs().mean(-1)
            err_sum = err_sum.index_add(0, use.nonzero(as_tuple=True)[0], e)
            col_sum = col_sum.index_add(0, use.nonzero(as_tuple=True)[0], c)
            cnt = cnt + use.to(cnt.dtype)
            with torch.no_grad():
                oob = (z <= 1e-6) | (u < 0) | (u > W - 1) | (v < 0) | (v > H - 1)
                n_pairs += int(use.sum()); n_oob += int(oob.sum())
                if occlusion_mask is not None:
                    x0 = u.floor().long().clamp(0, W - 1); y0 = v.floor().long().clamp(0, H - 1)
                    x1 = (x0 + 1).clamp(max=W - 1); y1 = (y0 + 1).clamp(max=H - 1)
                    om = occlusion_mask[t].bool()
                    hit = om[y0, x0] | om[y0, x1] | om[y1, x0] | om[y1, x1]
                    n_masked += int((hit & ~oob).sum())
        errs.append(err_sum / cnt); cols.append(col_sum / cnt[:, None])
        ss.append(torch.full_like(ys, s)); yss.append(ys); xss.append(xs)
    if not errs:
        z = depth.new_zeros(0)
        return dict(err=z, color=depth.new_zeros(0, 3), s=z.long(), ys=z.long(), xs=z.long(), n_pairs=0, n_oob=0, n_masked=0)
    return dict(err=torch.cat(errs), color=torch.cat(cols), s=torch.cat(ss), ys=torch.cat(yss), xs=torch.cat(xss),
                n_pairs=n_pairs, n_oob=n_oob, n_masked=n_masked)


def compute_geometric_completion_loss(predictions, batch, min_pixels=100, **kwargs):
    """G-pure: 𝒜 (recovery_mask ∧ rgb_target_valid) 上的重投影光度损失, 用预测 depth 与预测相机 (pose_enc 解码),
    来源帧由 batch["support_views"] (GT 固定) 给出; 无新增可学习参数。梯度回到 depth 与 pose_enc。
    几何在 fp32 下计算。少于 min_pixels 个有来源的像素时返回与图相连的 0。"""
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    images = batch["images"]
    B, S, _, H, W = images.shape
    region = batch["recovery_mask"].bool()
    if "rgb_target_valid" in batch:
        region = region & batch["rgb_target_valid"].bool()
    with torch.autocast(device_type=images.device.type, enabled=False):
        extri, intri = pose_encoding_to_extri_intri(predictions["pose_enc"].float(), (H, W))
        depth = predictions["depth"][..., 0].float()
        errs, n_pairs, n_oob, n_masked = [], 0, 0, 0
        for b in range(B):
            r = geometric_completion(depth[b], extri[b], intri[b], images[b].float(), batch["clean_images"][b].float(),
                                     region[b], batch["support_views"][b], batch["occlusion_mask"][b])
            errs.append(r["err"]); n_pairs += r["n_pairs"]; n_oob += r["n_oob"]; n_masked += r["n_masked"]
        err = torch.cat(errs)
    diag = {"photo_pixels": float(err.numel()), "photo_oob_frac": n_oob / max(n_pairs, 1),
            "photo_masked_frac": n_masked / max(n_pairs, 1)}
    if err.numel() < min_pixels:
        return {"loss_photo_comp": 0.0 * (depth.sum() + predictions["pose_enc"].sum()), **diag}
    return {"loss_photo_comp": check_and_fix_inf_nan(err, "loss_photo_comp").mean(), **diag}


def compute_covis_loss(
    predictions,
    batch,
    min_pixels=100,
    weight=0.05,  # λ (unused here, applied by MultitaskLoss); accepted to swallow config
    **kwargs,
):
    """Per-pixel covisibility classification loss (A6).

    The supervision target is the *same* `recovery_mask` that serves as the set-𝒜
    filter inside the completion loss (computed once by the loader while generating the
    occlusion) — no pseudo-GT, no external detector.

    Supervision domain = occluded & GT-valid pixels (`occ & point_masks`): positives are
    `recovery_mask` (input-covisible), negatives are the remaining occluded GT-valid
    pixels. This is precisely the region OCCAM's occlusion reasoning targets.

    Target: covisible(1) / not(0); softmax cross-entropy over `covis_logits`
    [B,S,H,W,num_classes]. For num_classes=2 this is BCE-equivalent.
    """
    logits = predictions["covis_logits"]  # [B,S,H,W,K]
    occ = batch["occlusion_mask"].bool()

    def _dummy():
        # graph-connected zero: keep covis_head params from being flagged unused by DDP
        return {
            "loss_covis": (0.0 * logits).mean(),
            "covis_pos_ratio": 0.0,
            "covis_acc": 0.0,
        }

    mask = occ & batch["point_masks"].bool()
    if mask.sum() < min_pixels:
        return _dummy()

    logits_sel = logits[mask]  # [N, K]
    target_sel = batch["recovery_mask"].bool()[mask].long()  # [N], 0/1
    loss_covis = F.cross_entropy(logits_sel, target_sel)
    loss_covis = check_and_fix_inf_nan(loss_covis, "loss_covis", hard_max=None)

    return {
        "loss_covis": loss_covis,
        "covis_pos_ratio": target_sel.float().mean().item(),  # 诊断: 遮挡有效区中 covisible 占比
        # 诊断: head 是否退化成常数预测 (全 positive 时 acc ≈ covis_pos_ratio)
        "covis_acc": (logits_sel.argmax(-1) == target_sel).float().mean().item(),
    }


def regression_loss(
    pred,
    gt,
    mask,
    conf=None,
    gradient_loss_fn="",
    gamma=1.0,
    alpha=0.2,
    valid_range=-1,
    no_quantile_mask=None,
):
    """
    Core regression loss function with confidence weighting and optional gradient loss.

    Computes:
    1. gamma * ||pred - gt||^2 * conf - alpha * log(conf)
    2. Optional gradient loss

    Args:
        pred: (B, S, H, W, C) predicted values
        gt: (B, S, H, W, C) ground truth values
        mask: (B, S, H, W) valid pixel mask
        conf: (B, S, H, W) confidence weights (optional)
        gradient_loss_fn: Type of gradient loss ("normal", "grad", etc.)
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
        valid_range: Quantile range for outlier filtering

    Returns:
        loss_conf: Confidence-weighted loss
        loss_grad: Gradient loss (0 if not specified)
        loss_reg: Regular L2 loss
    """
    bb, ss, hh, ww, nc = pred.shape

    # Elements exempt from the quantile filter (still clamped at hard_max), aligned with pred[mask]
    exempt = no_quantile_mask[mask] if no_quantile_mask is not None else None

    # Compute L2 distance between predicted and ground truth points
    loss_reg = torch.norm(gt[mask] - pred[mask], dim=-1)
    loss_reg = check_and_fix_inf_nan(loss_reg, "loss_reg")

    # Confidence-weighted loss: gamma * loss * conf - alpha * log(conf)
    # This encourages the model to be confident on easy examples and less confident on hard ones
    loss_conf = gamma * loss_reg * conf[mask] - alpha * torch.log(conf[mask])
    loss_conf = check_and_fix_inf_nan(loss_conf, "loss_conf")

    # Initialize gradient loss
    loss_grad = 0

    # Prepare confidence for gradient loss if needed
    if "conf" in gradient_loss_fn:
        to_feed_conf = conf.reshape(bb * ss, hh, ww)
    else:
        to_feed_conf = None

    # Compute gradient loss if specified for spatial smoothness
    if "normal" in gradient_loss_fn:
        # Surface normal-based gradient loss
        loss_grad = gradient_loss_multi_scale_wrapper(
            pred.reshape(bb * ss, hh, ww, nc),
            gt.reshape(bb * ss, hh, ww, nc),
            mask.reshape(bb * ss, hh, ww),
            gradient_loss_fn=normal_loss,
            scales=3,
            conf=to_feed_conf,
        )
    elif "grad" in gradient_loss_fn:
        # Standard gradient-based loss
        loss_grad = gradient_loss_multi_scale_wrapper(
            pred.reshape(bb * ss, hh, ww, nc),
            gt.reshape(bb * ss, hh, ww, nc),
            mask.reshape(bb * ss, hh, ww),
            gradient_loss_fn=gradient_loss,
            conf=to_feed_conf,
        )

    # Process confidence-weighted loss
    if loss_conf.numel() > 0:
        # Filter out outliers using quantile-based thresholding
        if valid_range > 0:
            loss_conf = filter_by_quantile(loss_conf, valid_range, exempt=exempt)

        loss_conf = check_and_fix_inf_nan(loss_conf, f"loss_conf_depth")
        loss_conf = loss_conf.mean()
    else:
        loss_conf = (0.0 * pred).mean()

    # Process regular regression loss
    if loss_reg.numel() > 0:
        # Filter out outliers using quantile-based thresholding
        if valid_range > 0:
            loss_reg = filter_by_quantile(loss_reg, valid_range, exempt=exempt)

        loss_reg = check_and_fix_inf_nan(loss_reg, f"loss_reg_depth")
        loss_reg = loss_reg.mean()
    else:
        loss_reg = (0.0 * pred).mean()

    return loss_conf, loss_grad, loss_reg


def gradient_loss_multi_scale_wrapper(
    prediction, target, mask, scales=4, gradient_loss_fn=None, conf=None
):
    """
    Multi-scale gradient loss wrapper. Applies gradient loss at multiple scales by subsampling the input.
    This helps capture both fine and coarse spatial structures.

    Args:
        prediction: (B, H, W, C) predicted values
        target: (B, H, W, C) ground truth values
        mask: (B, H, W) valid pixel mask
        scales: Number of scales to use
        gradient_loss_fn: Gradient loss function to apply
        conf: (B, H, W) confidence weights (optional)
    """
    total = 0
    for scale in range(scales):
        step = pow(2, scale)  # Subsample by 2^scale

        total += gradient_loss_fn(
            prediction[:, ::step, ::step],
            target[:, ::step, ::step],
            mask[:, ::step, ::step],
            conf=conf[:, ::step, ::step] if conf is not None else None,
        )

    total = total / scales
    return total


def normal_loss(
    prediction, target, mask, cos_eps=1e-8, conf=None, gamma=1.0, alpha=0.2
):
    """
    Surface normal-based loss for geometric consistency.

    Computes surface normals from 3D point maps using cross products of neighboring points,
    then measures the angle between predicted and ground truth normals.

    Args:
        prediction: (B, H, W, 3) predicted 3D coordinates/points
        target: (B, H, W, 3) ground-truth 3D coordinates/points
        mask: (B, H, W) valid pixel mask
        cos_eps: Epsilon for numerical stability in cosine computation
        conf: (B, H, W) confidence weights (optional)
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
    """
    # Convert point maps to surface normals using cross products
    pred_normals, pred_valids = point_map_to_normal(prediction, mask, eps=cos_eps)
    gt_normals, gt_valids = point_map_to_normal(target, mask, eps=cos_eps)

    # Only consider regions where both predicted and GT normals are valid
    all_valid = pred_valids & gt_valids  # shape: (4, B, H, W)

    # Early return if not enough valid points
    divisor = torch.sum(all_valid)
    if divisor < 10:
        return 0

    # Extract valid normals
    pred_normals = pred_normals[all_valid].clone()
    gt_normals = gt_normals[all_valid].clone()

    # Compute cosine similarity between corresponding normals
    dot = torch.sum(pred_normals * gt_normals, dim=-1)

    # Clamp dot product to [-1, 1] for numerical stability
    dot = torch.clamp(dot, -1 + cos_eps, 1 - cos_eps)

    # Compute loss as 1 - cos(theta), instead of arccos(dot) for numerical stability
    loss = 1 - dot

    # Return mean loss if we have enough valid points
    if loss.numel() < 10:
        return 0
    else:
        loss = check_and_fix_inf_nan(loss, "normal_loss")

        if conf is not None:
            # Apply confidence weighting
            conf = conf[None, ...].expand(4, -1, -1, -1)
            conf = conf[all_valid].clone()

            loss = gamma * loss * conf - alpha * torch.log(conf)
            return loss.mean()
        else:
            return loss.mean()


def gradient_loss(prediction, target, mask, conf=None, gamma=1.0, alpha=0.2):
    """
    Gradient-based loss. Computes the L1 difference between adjacent pixels in x and y directions.

    Args:
        prediction: (B, H, W, C) predicted values
        target: (B, H, W, C) ground truth values
        mask: (B, H, W) valid pixel mask
        conf: (B, H, W) confidence weights (optional)
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
    """
    # Expand mask to match prediction channels
    mask = mask[..., None].expand(-1, -1, -1, prediction.shape[-1])
    M = torch.sum(mask, (1, 2, 3))

    # Compute difference between prediction and target
    diff = prediction - target
    diff = torch.mul(mask, diff)

    # Compute gradients in x direction (horizontal)
    grad_x = torch.abs(diff[:, :, 1:] - diff[:, :, :-1])
    mask_x = torch.mul(mask[:, :, 1:], mask[:, :, :-1])
    grad_x = torch.mul(mask_x, grad_x)

    # Compute gradients in y direction (vertical)
    grad_y = torch.abs(diff[:, 1:, :] - diff[:, :-1, :])
    mask_y = torch.mul(mask[:, 1:, :], mask[:, :-1, :])
    grad_y = torch.mul(mask_y, grad_y)

    # Clamp gradients to prevent outliers
    grad_x = grad_x.clamp(max=100)
    grad_y = grad_y.clamp(max=100)

    # Apply confidence weighting if provided
    if conf is not None:
        conf = conf[..., None].expand(-1, -1, -1, prediction.shape[-1])
        conf_x = conf[:, :, 1:]
        conf_y = conf[:, 1:, :]

        grad_x = gamma * grad_x * conf_x - alpha * torch.log(conf_x)
        grad_y = gamma * grad_y * conf_y - alpha * torch.log(conf_y)

    # Sum gradients and normalize by number of valid pixels
    grad_loss = torch.sum(grad_x, (1, 2, 3)) + torch.sum(grad_y, (1, 2, 3))
    divisor = torch.sum(M)

    if divisor == 0:
        return 0
    else:
        grad_loss = torch.sum(grad_loss) / divisor

    return grad_loss


def point_map_to_normal(point_map, mask, eps=1e-6):
    """
    Convert 3D point map to surface normal vectors using cross products.

    Computes normals by taking cross products of neighboring point differences.
    Uses 4 different cross-product directions for robustness.

    Args:
        point_map: (B, H, W, 3) 3D points laid out in a 2D grid
        mask: (B, H, W) valid pixels (bool)
        eps: Epsilon for numerical stability in normalization

    Returns:
        normals: (4, B, H, W, 3) normal vectors for each of the 4 cross-product directions
        valids: (4, B, H, W) corresponding valid masks
    """
    with torch.cuda.amp.autocast(enabled=False):
        # Pad inputs to avoid boundary issues
        padded_mask = F.pad(mask, (1, 1, 1, 1), mode="constant", value=0)
        pts = F.pad(
            point_map.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="constant", value=0
        ).permute(0, 2, 3, 1)

        # Get neighboring points for each pixel
        center = pts[:, 1:-1, 1:-1, :]  # B,H,W,3
        up = pts[:, :-2, 1:-1, :]
        left = pts[:, 1:-1, :-2, :]
        down = pts[:, 2:, 1:-1, :]
        right = pts[:, 1:-1, 2:, :]

        # Compute direction vectors from center to neighbors
        up_dir = up - center
        left_dir = left - center
        down_dir = down - center
        right_dir = right - center

        # Compute four cross products for different normal directions
        n1 = torch.cross(up_dir, left_dir, dim=-1)  # up x left
        n2 = torch.cross(left_dir, down_dir, dim=-1)  # left x down
        n3 = torch.cross(down_dir, right_dir, dim=-1)  # down x right
        n4 = torch.cross(right_dir, up_dir, dim=-1)  # right x up

        # Validity masks - require both direction pixels to be valid
        v1 = (
            padded_mask[:, :-2, 1:-1]
            & padded_mask[:, 1:-1, 1:-1]
            & padded_mask[:, 1:-1, :-2]
        )
        v2 = (
            padded_mask[:, 1:-1, :-2]
            & padded_mask[:, 1:-1, 1:-1]
            & padded_mask[:, 2:, 1:-1]
        )
        v3 = (
            padded_mask[:, 2:, 1:-1]
            & padded_mask[:, 1:-1, 1:-1]
            & padded_mask[:, 1:-1, 2:]
        )
        v4 = (
            padded_mask[:, 1:-1, 2:]
            & padded_mask[:, 1:-1, 1:-1]
            & padded_mask[:, :-2, 1:-1]
        )

        # Stack normals and validity masks
        normals = torch.stack([n1, n2, n3, n4], dim=0)  # shape [4, B, H, W, 3]
        valids = torch.stack([v1, v2, v3, v4], dim=0)  # shape [4, B, H, W]

        # Normalize normal vectors
        normals = F.normalize(normals, p=2, dim=-1, eps=eps)

    return normals, valids


def filter_by_quantile(loss_tensor, valid_range, min_elements=1000, hard_max=100, exempt=None):
    """
    Filter loss tensor by keeping only values below a certain quantile threshold.

    This helps remove outliers that could destabilize training.

    Args:
        loss_tensor: Tensor containing loss values
        valid_range: Float between 0 and 1 indicating the quantile threshold
        min_elements: Minimum number of elements required to apply filtering
        hard_max: Maximum allowed value for any individual loss
        exempt: optional bool tensor aligned with loss_tensor; these elements are always kept (still clamped
            at hard_max). The threshold is computed over all elements as before, so the non-exempt elements that
            survive are exactly those of the original filter.

    Returns:
        Filtered and clamped loss tensor
    """
    if exempt is not None and exempt.any() and loss_tensor.numel() > min_elements:
        loss_tensor = loss_tensor.clamp(max=hard_max)
        quantile_thresh = min(torch_quantile(loss_tensor.detach(), valid_range), hard_max)
        quantile_mask = loss_tensor < quantile_thresh
        if quantile_mask.sum() > min_elements:
            return loss_tensor[quantile_mask | exempt]
        return loss_tensor
    if loss_tensor.numel() <= min_elements:
        # Too few elements, just return as-is
        return loss_tensor

    # Randomly sample if tensor is too large to avoid memory issues
    if loss_tensor.numel() > 100000000:
        # Flatten and randomly select 1M elements
        indices = torch.randperm(loss_tensor.numel(), device=loss_tensor.device)[
            :1_000_000
        ]
        loss_tensor = loss_tensor.view(-1)[indices]

    # First clamp individual values to prevent extreme outliers
    loss_tensor = loss_tensor.clamp(max=hard_max)

    # Compute quantile threshold
    quantile_thresh = torch_quantile(loss_tensor.detach(), valid_range)
    quantile_thresh = min(quantile_thresh, hard_max)

    # Apply quantile filtering if enough elements remain
    quantile_mask = loss_tensor < quantile_thresh
    if quantile_mask.sum() > min_elements:
        return loss_tensor[quantile_mask]
    return loss_tensor


def torch_quantile(
    input,
    q,
    dim=None,
    keepdim: bool = False,
    *,
    interpolation: str = "nearest",
    out: torch.Tensor = None,
) -> torch.Tensor:
    """Better torch.quantile for one SCALAR quantile.

    Using torch.kthvalue. Better than torch.quantile because:
        - No 2**24 input size limit (pytorch/issues/67592),
        - Much faster, at least on big input sizes.

    Arguments:
        input (torch.Tensor): See torch.quantile.
        q (float): See torch.quantile. Supports only scalar input
            currently.
        dim (int | None): See torch.quantile.
        keepdim (bool): See torch.quantile. Supports only False
            currently.
        interpolation: {"nearest", "lower", "higher"}
            See torch.quantile.
        out (torch.Tensor | None): See torch.quantile. Supports only
            None currently.
    """
    # https://github.com/pytorch/pytorch/issues/64947
    # Sanitization: q
    try:
        q = float(q)
        assert 0 <= q <= 1
    except Exception:
        raise ValueError(f"Only scalar input 0<=q<=1 is currently supported (got {q})!")

    # Handle dim=None case
    if dim_was_none := dim is None:
        dim = 0
        input = input.reshape((-1,) + (1,) * (input.ndim - 1))

    # Set interpolation method
    if interpolation == "nearest":
        inter = round
    elif interpolation == "lower":
        inter = floor
    elif interpolation == "higher":
        inter = ceil
    else:
        raise ValueError(
            "Supported interpolations currently are {'nearest', 'lower', 'higher'} "
            f"(got '{interpolation}')!"
        )

    # Validate out parameter
    if out is not None:
        raise ValueError(f"Only None value is currently supported for out (got {out})!")

    # Compute k-th value
    k = inter(q * (input.shape[dim] - 1)) + 1
    out = torch.kthvalue(input, k, dim, keepdim=True, out=out)[0]

    # Handle keepdim and dim=None cases
    if keepdim:
        return out
    if dim_was_none:
        return out.squeeze()
    else:
        return out.squeeze(dim)

    return out


#
# Tracking loss (VGGT, sec. Training Losses).
#
# Paper formula (3_method.tex:201-213):
#     L_track = sum_{j=1}^{M} sum_{i=1}^{N} || y_{j,i} - y_hat_{j,i} ||
# where the outer sum runs over all GT query points y_j in the query image I_q
# (training always uses q=1, i.e. the first frame) and the inner sum over all frames i.
# Additionally a visibility loss (binary cross-entropy) is applied following CoTracker2,
# and L_track is down-weighted by lambda=0.05 in the multi-task objective.
#
# Paper-vs-Code (see knowledge base §12): the paper writes a single-layer L1 sum, while
# CoTracker2's actual implementation weights the refinement iterations by gamma=0.8
# (sequence_loss below). We keep the iteration weighting to match CoTracker2. The
# confidence BCE (within-3px target) is not in the paper; it is an optional extension
# kept here, gated on whether the track head returns confidence scores.
#
# NOTE: the track head returns visibility/confidence *after sigmoid* (apply_sigmoid=True
# in BaseTrackerPredictor.forward), so we use F.binary_cross_entropy on probabilities,
# NOT binary_cross_entropy_with_logits.
#


def compute_track_loss(
    predictions,
    batch,
    weight=0.05,
    gamma=0.8,
    vis_weight=1.0,
    conf_weight=1.0,
    conf_thresh=3.0,
    **kwargs,
):
    """Compute the tracking loss (coordinate L1 + visibility BCE + optional confidence BCE).

    Args:
        predictions: dict with
            - "track_list": list[iters] of predicted coords, each (B, S, N, 2)
            - "vis":  (B, S, N) visibility probabilities (post-sigmoid)
            - "conf": (B, S, N) confidence probabilities (post-sigmoid) or None
        batch: dict with
            - "tracks":         (B, S, N, 2) GT track coordinates
            - "track_vis_mask": (B, S, N) bool, GT visibility per frame
        weight: lambda (unused here, applied by MultitaskLoss); accepted to swallow config.
        gamma: temporal decay across refinement iterations (CoTracker2).
        vis_weight / conf_weight: relative weights (applied by MultitaskLoss); accepted here.
        conf_thresh: pixel threshold defining the confidence BCE target.
    """
    coord_preds = predictions["track_list"]  # list of (B, S, N, 2)
    vis_scores = predictions["vis"]  # (B, S, N), post-sigmoid
    conf_scores = predictions.get("conf", None)  # (B, S, N) or None

    gt_tracks = batch["tracks"]  # (B, S, N, 2)
    gt_track_vis_mask = batch["track_vis_mask"]  # (B, S, N) bool

    # Align N with the number of query points actually tracked.
    n_query = coord_preds[-1].shape[2]
    gt_tracks = gt_tracks[:, :, :n_query]
    gt_tracks = check_and_fix_inf_nan(gt_tracks, "gt_tracks", hard_max=None)
    gt_track_vis_mask = gt_track_vis_mask[:, :, :n_query].bool()

    # valids: only keep tracks visible in the query frame (q=0). Broadcast over frames.
    query_visible = gt_track_vis_mask[:, 0:1, :]  # (B, 1, N)
    valids = query_visible.expand_as(gt_track_vis_mask)  # (B, S, N) bool

    if not valids.any():
        # No valid correspondences -> omit track loss (paper), but keep graph-connected
        # zeros so DDP does not complain about unused parameters.
        dummy_coord = coord_preds[0].mean() * 0.0
        dummy_vis = vis_scores.mean() * 0.0
        dummy_conf = conf_scores.mean() * 0.0 if conf_scores is not None else dummy_vis
        return {
            "loss_track": dummy_coord,
            "loss_vis": dummy_vis,
            "loss_conf_track": dummy_conf,
        }

    # Coordinate loss: L1 over (iterations x frames x query points), masked by valids & vis.
    loss_track = sequence_loss(
        coord_preds, gt_tracks, vis=gt_track_vis_mask, valids=valids, gamma=gamma
    )

    # Visibility loss: BCE on post-sigmoid probabilities over query-visible tracks.
    # BCE-on-probabilities is unsafe to autocast (PyTorch blocks it); force fp32 + autocast off.
    with torch.cuda.amp.autocast(enabled=False):
        vis_prob = vis_scores[valids].float().clamp(1e-6, 1 - 1e-6)
        loss_vis = F.binary_cross_entropy(vis_prob, gt_track_vis_mask[valids].float())
    loss_vis = check_and_fix_inf_nan(loss_vis, "loss_vis", hard_max=None)

    # Confidence loss (optional): target = predicted coord within conf_thresh px of GT.
    if conf_scores is not None:
        gt_conf = (gt_tracks - coord_preds[-1]).norm(
            dim=-1
        ) < conf_thresh  # (B, S, N) bool
        with torch.cuda.amp.autocast(enabled=False):
            conf_prob = conf_scores[valids].float().clamp(1e-6, 1 - 1e-6)
            loss_conf_track = F.binary_cross_entropy(conf_prob, gt_conf[valids].float())
        loss_conf_track = check_and_fix_inf_nan(
            loss_conf_track, "loss_conf_track", hard_max=None
        )
    else:
        loss_conf_track = vis_scores.mean() * 0.0

    return {
        "loss_track": loss_track,
        "loss_vis": loss_vis,
        "loss_conf_track": loss_conf_track,
    }


def reduce_masked_mean(x, mask, dim=None, keepdim=False):
    """Mean of x over entries selected/weighted by mask, safe against empty masks."""
    for a, b in zip(x.size(), mask.size()):
        assert a == b
    prod = x * mask

    if dim is None:
        numer = torch.sum(prod)
        denom = torch.sum(mask)
    else:
        numer = torch.sum(prod, dim=dim, keepdim=keepdim)
        denom = torch.sum(mask, dim=dim, keepdim=keepdim)

    mean = numer / denom.clamp(min=1)
    mean = torch.where(denom > 0, mean, torch.zeros_like(mean))
    return mean


def sequence_loss(
    flow_preds,
    flow_gt,
    vis,
    valids,
    gamma=0.8,
    vis_aware=False,
    vis_aware_w=0.1,
    **kwargs,
):
    """L1 coordinate loss over a sequence of refinement predictions.

    Args:
        flow_preds: list[n_predictions] of (B, S, N, 2) predicted coords per iteration.
        flow_gt:    (B, S, N, 2) GT coords.
        vis:        (B, S, N) bool GT visibility per frame.
        valids:     (B, S, N) bool, tracks visible in the query frame.
        gamma:      temporal decay; iteration i gets weight gamma**(n-i-1).
    Returns:
        scalar flow loss.
    """
    B, S, N, D = flow_gt.shape
    assert D == 2
    n_predictions = len(flow_preds)
    flow_loss = 0.0

    # Only frames where the track is both query-visible and visible-in-frame are supervised.
    combined_mask = torch.logical_and(valids, vis)
    num_valid_points = combined_mask.sum()

    for i in range(n_predictions):
        i_weight = gamma ** (n_predictions - i - 1)
        flow_pred = flow_preds[i]

        i_loss = (flow_pred - flow_gt).abs()  # (B, S, N, 2)
        i_loss = check_and_fix_inf_nan(i_loss, f"i_loss_iter_{i}", hard_max=None)
        i_loss = torch.mean(i_loss, dim=3)  # (B, S, N)

        if vis_aware:
            weighted_mask = combined_mask.float() * (1.0 + vis_aware_w)
            flow_loss += i_weight * reduce_masked_mean(i_loss, weighted_mask)
        else:
            if num_valid_points > 2:
                flow_loss += i_weight * i_loss[combined_mask].mean()
            else:
                # graph-connected zero, keeps grads when too few valid points
                flow_loss += 0.0 * i_loss.mean()

    if n_predictions > 0:
        flow_loss = flow_loss / n_predictions

    return flow_loss
