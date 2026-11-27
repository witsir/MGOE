# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Portions of this file have been modified by the OCCAM project author.


import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from vggt.heads.completion_head import CompletionHead
from vggt.heads.covis_head import CovisibilityHead
from vggt.models.aggregator import Aggregator
from vggt.heads.camera_head import CameraHead
from vggt.heads.dpt_head import DPTHead
from vggt.heads.track_head import TrackHead


class VGGT(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        enable_camera=True,
        enable_point=True,
        enable_depth=True,
        # OCCAM 全部 Phase/Ablation 不启用 track head（与 training/config/default.yaml 一致,
        # 依据与后手方案见上一轮评估协议，文档已删除，见 Git 历史）;上游 VGGT 默认为 True,
        # 加载原版全量权重(含 track head)时需显式传 enable_track=True。
        enable_track=False,
        enable_completion=False,
        enable_covis_head=False,
        covis_num_classes=2,
        use_mask_encoder=False,
        mask_encoder_mode="film",
        use_attn_bias=False,
        attn_bias_shape="per_layer_head",
        checkpoint_heads=False,
    ):
        super().__init__()

        self.aggregator = Aggregator(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            use_mask_encoder=use_mask_encoder,
            mask_encoder_mode=mask_encoder_mode,
            use_attn_bias=use_attn_bias,
            attn_bias_shape=attn_bias_shape,
        )

        self.camera_head = CameraHead(dim_in=2 * embed_dim) if enable_camera else None
        self.point_head = (
            DPTHead(
                dim_in=2 * embed_dim,
                output_dim=4,
                activation="inv_log",
                conf_activation="expp1",
            )
            if enable_point
            else None
        )
        self.depth_head = (
            DPTHead(
                dim_in=2 * embed_dim,
                output_dim=2,
                activation="exp",
                conf_activation="expp1",
            )
            if enable_depth
            else None
        )
        self.track_head = (
            TrackHead(dim_in=2 * embed_dim, patch_size=patch_size)
            if enable_track
            else None
        )
        self.completion_head = (
            CompletionHead(dim_in=2 * embed_dim, patch_size=patch_size)
            if enable_completion
            else None
        )
        self.covis_head = (
            CovisibilityHead(
                dim_in=2 * embed_dim,
                patch_size=patch_size,
                num_classes=covis_num_classes,
            )
            if enable_covis_head
            else None
        )
        # Training-only memory saver for every DPT trunk (depth / point / completion / covis):
        # chunks of ~8 images are recomputed in backward instead of kept. Numerically unchanged.
        for m in self.modules():
            if isinstance(m, DPTHead):
                m.checkpoint_chunks = checkpoint_heads

    def forward(
        self, images: torch.Tensor, query_points: torch.Tensor = None, pixel_mask=None
    ) -> dict:
        """
        Forward pass of the VGGT model.

        Args:
            images (torch.Tensor): Input images with shape [S, 3, H, W] or [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width
            query_points (torch.Tensor, optional): Query points for tracking, in pixel coordinates.
                Shape: [N, 2] or [B, N, 2], where N is the number of query points.
                Default: None

        Returns:
            dict: A dictionary containing the following predictions:
                - pose_enc (torch.Tensor): Camera pose encoding with shape [B, S, 9] (from the last iteration)
                - depth (torch.Tensor): Predicted depth maps with shape [B, S, H, W, 1]
                - depth_conf (torch.Tensor): Confidence scores for depth predictions with shape [B, S, H, W]
                - world_points (torch.Tensor): 3D world coordinates for each pixel with shape [B, S, H, W, 3]
                - world_points_conf (torch.Tensor): Confidence scores for world points with shape [B, S, H, W]
                - images (torch.Tensor): Original input images, preserved for visualization

                If query_points is provided, also includes:
                - track (torch.Tensor): Point tracks with shape [B, S, N, 2] (from the last iteration), in pixel coordinates
                - vis (torch.Tensor): Visibility scores for tracked points with shape [B, S, N]
                - conf (torch.Tensor): Confidence scores for tracked points with shape [B, S, N]
        """
        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        if query_points is not None and len(query_points.shape) == 2:
            query_points = query_points.unsqueeze(0)

        aggregated_tokens_list, patch_start_idx = self.aggregator(
            images, pixel_mask=pixel_mask
        )

        predictions = {}

        with torch.cuda.amp.autocast(enabled=False):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list)
                predictions["pose_enc"] = pose_enc_list[
                    -1
                ]  # pose encoding of the last iteration
                predictions["pose_enc_list"] = pose_enc_list

            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list,
                    images=images,
                    patch_start_idx=patch_start_idx,
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.point_head is not None:
                pts3d, pts3d_conf = self.point_head(
                    aggregated_tokens_list,
                    images=images,
                    patch_start_idx=patch_start_idx,
                )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf

            if self.completion_head is not None:
                predictions["comp_rgb"] = self.completion_head(  # [B,S,H,W,3], M 外 = 输入
                    aggregated_tokens_list,
                    images=images,
                    patch_start_idx=patch_start_idx,
                    pixel_mask=pixel_mask,
                )

            if self.covis_head is not None:
                covis_logits = self.covis_head(
                    aggregated_tokens_list,
                    images=images,
                    patch_start_idx=patch_start_idx,
                )
                predictions["covis_logits"] = covis_logits  # [B,S,H,W,num_classes]

        if self.track_head is not None and query_points is not None:
            track_list, vis, conf = self.track_head(
                aggregated_tokens_list,
                images=images,
                patch_start_idx=patch_start_idx,
                query_points=query_points,
            )
            predictions["track"] = track_list[-1]  # track of the last iteration
            predictions["track_list"] = (
                track_list  # full list[iters] of [B,S,N,2], for sequence_loss
            )
            predictions["vis"] = vis
            predictions["conf"] = conf

        if not self.training:
            predictions["images"] = (
                images  # store the images for visualization during inference
            )

        return predictions
