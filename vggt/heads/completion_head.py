# Copyright (c) 2026 Anonymous Authors.
# Licensed under the MIT License.


import torch
import torch.nn as nn
from .dpt_head import DPTHead


class CompletionHead(nn.Module):
    """Auxiliary RGB completion head, composited by the known occlusion mask.

    The DPT trunk predicts a 3-channel residual over the (mean-filled) input:
        comp_rgb = input_rgb + M * delta_rgb
    so pixels outside the input mask M are the input unchanged, and inside M the head predicts the
    colour directly (the input there is the constant mean fill). No learned gate and no confidence:
    the region to modify is given by M at training and inference, and the auxiliary loss is a plain
    regression on the recoverable pixels (see docs/specs/completion-supervision.md).
    """

    def __init__(self, dim_in: int = 2048, patch_size: int = 14, features: int = 256):
        super().__init__()
        self.dpt = DPTHead(
            dim_in=dim_in,
            patch_size=patch_size,
            output_dim=3,
            activation="linear",
            conf_activation=None,
            features=features,
            pos_embed=True,
            feature_only=False,
        )

    def forward(self, aggregated_tokens_list, images, patch_start_idx, pixel_mask=None, frames_chunk_size: int = 8):
        """images: [B,S,3,H,W] model input (mean-filled inside M); pixel_mask: [B,S,1,H,W] or None.

        Returns comp_rgb [B,S,H,W,3] (not clamped during training; clamp for export)."""
        delta_rgb = self.dpt(
            aggregated_tokens_list,
            images=images,
            patch_start_idx=patch_start_idx,
            frames_chunk_size=frames_chunk_size,
        )
        input_rgb = images.permute(0, 1, 3, 4, 2)  # [B,S,H,W,3]
        if pixel_mask is None:
            return input_rgb.clone()  # nothing marked as occluded: identity
        m = pixel_mask.to(delta_rgb.dtype).permute(0, 1, 3, 4, 2)  # [B,S,H,W,1]
        return input_rgb + m * delta_rgb
