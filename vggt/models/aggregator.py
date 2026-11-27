# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Portions of this file have been modified by the OCCAM project author.


import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Optional, Tuple, Union, List, Dict, Any

from vggt.layers import PatchEmbed
from vggt.layers.block import Block
from vggt.layers.rope import RotaryPositionEmbedding2D, PositionGetter
from vggt.layers.vision_transformer import vit_small, vit_base, vit_large, vit_giant2
from vggt.layers.mask_encoder import MaskEncoder

logger = logging.getLogger(__name__)

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


class Aggregator(nn.Module):
    """
    The Aggregator applies alternating-attention over input frames,
    as described in VGGT: Visual Geometry Grounded Transformer.

    Remember to set model.train() to enable gradient checkpointing to reduce memory usage.

    Args:
        img_size (int): Image size in pixels.
        patch_size (int): Size of each patch for PatchEmbed.
        embed_dim (int): Dimension of the token embeddings.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        mlp_ratio (float): Ratio of MLP hidden dim to embedding dim.
        num_register_tokens (int): Number of register tokens.
        block_fn (nn.Module): The block type used for attention (Block by default).
        qkv_bias (bool): Whether to include bias in QKV projections.
        proj_bias (bool): Whether to include bias in the output projection.
        ffn_bias (bool): Whether to include bias in MLP layers.
        patch_embed (str): Type of patch embed. e.g., "conv" or "dinov2_vitl14_reg".
        aa_order (list[str]): The order of alternating attention, e.g. ["frame", "global"].
        aa_block_size (int): How many blocks to group under each attention type before switching. If not necessary, set to 1.
        qk_norm (bool): Whether to apply QK normalization.
        rope_freq (int): Base frequency for rotary embedding. -1 to disable.
        init_values (float): Init scale for layer scale.
    """

    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        num_register_tokens=4,
        block_fn=Block,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        patch_embed="dinov2_vitl14_reg",
        aa_order=["frame", "global"],
        aa_block_size=1,
        qk_norm=True,
        rope_freq=100,
        init_values=0.01,
        use_mask_encoder: bool = False,
        mask_encoder_mode: str = "film",
        use_attn_bias: bool = False,
        attn_bias_shape: str = "per_layer_head",
    ):
        super().__init__()

        self.__build_patch_embed__(
            patch_embed, img_size, patch_size, num_register_tokens, embed_dim=embed_dim
        )

        # Initialize rotary position embedding if frequency > 0
        self.rope = (
            RotaryPositionEmbedding2D(frequency=rope_freq) if rope_freq > 0 else None
        )
        self.position_getter = PositionGetter() if self.rope is not None else None

        self.frame_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.global_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.mask_encoder = (
            MaskEncoder(
                embed_dim=embed_dim, patch_size=patch_size, mode=mask_encoder_mode
            )
            if use_mask_encoder
            else None
        )

        # ── Attention-bias (A5-attnbias): occlusion-aware key suppression ──
        # score S' = S + B,  B_ij = -β·m_j  (只压 key 列 j,不压 query 行 i)。
        # β 定义在 aggregator 层级(**非** block/attention 子模块内),随 `pos` 一样透传进
        # SDPA 的 attn_mask,天然绕开 P1 的 frame_blocks*/global_blocks* 冻结陷阱。见 ADR-0007。
        self.attn_bias_shape = attn_bias_shape
        if use_attn_bias:
            if attn_bias_shape == "scalar":
                beta_shape = (1,)  # 全 layer/head 共享一个 β
            elif attn_bias_shape == "per_head":
                beta_shape = (num_heads,)  # 跨 layer 共享,per-head
            elif attn_bias_shape == "per_layer_head":
                beta_shape = (2, depth, num_heads)  # dim0: 0=frame, 1=global
            else:
                raise ValueError(f"Unknown attn_bias_shape: {attn_bias_shape}")
            # 零初始化 => β=0 => B 恒 0 => 精确 no-op(P1 起点不扰动冻结 backbone,
            # 与 MaskEncoder 零初始化同哲学)。前向用 β.clamp(min=0) 强制 β≥0;
            # clamp 在 0 处仍回传梯度,故可从零起步学习(relu 在 0 处梯度为 0,不可用)。
            self.occ_bias_beta = nn.Parameter(torch.zeros(*beta_shape))
        else:
            self.occ_bias_beta = None

        self.depth = depth
        self.aa_order = aa_order
        self.patch_size = patch_size
        self.aa_block_size = aa_block_size

        # Validate that depth is divisible by aa_block_size
        if self.depth % self.aa_block_size != 0:
            raise ValueError(
                f"depth ({depth}) must be divisible by aa_block_size ({aa_block_size})"
            )

        self.aa_block_num = self.depth // self.aa_block_size

        # Note: We have two camera tokens, one for the first frame and one for the rest
        # The same applies for register tokens
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(
            torch.randn(1, 2, num_register_tokens, embed_dim)
        )

        # The patch tokens start after the camera and register tokens
        self.patch_start_idx = 1 + num_register_tokens

        # Initialize parameters with small values
        nn.init.normal_(self.camera_token, std=1e-6)
        nn.init.normal_(self.register_token, std=1e-6)

        # Register normalization constants as buffers
        for name, value in (
            ("_resnet_mean", _RESNET_MEAN),
            ("_resnet_std", _RESNET_STD),
        ):
            self.register_buffer(
                name, torch.FloatTensor(value).view(1, 1, 3, 1, 1), persistent=False
            )

        self.use_reentrant = False  # hardcoded to False

    def __build_patch_embed__(
        self,
        patch_embed,
        img_size,
        patch_size,
        num_register_tokens,
        interpolate_antialias=True,
        interpolate_offset=0.0,
        init_values=1.0,
        embed_dim=1024,
    ):
        """
        Build the patch embed layer. If 'conv', we use a
        simple PatchEmbed conv layer. Otherwise, we use a vision transformer.
        """

        if "conv" in patch_embed:
            self.patch_embed = PatchEmbed(
                img_size=img_size,
                patch_size=patch_size,
                in_chans=3,
                embed_dim=embed_dim,
            )
        else:
            vit_models = {
                "dinov2_vitl14_reg": vit_large,
                "dinov2_vitb14_reg": vit_base,
                "dinov2_vits14_reg": vit_small,
                "dinov2_vitg2_reg": vit_giant2,
            }

            self.patch_embed = vit_models[patch_embed](
                img_size=img_size,
                patch_size=patch_size,
                num_register_tokens=num_register_tokens,
                interpolate_antialias=interpolate_antialias,
                interpolate_offset=interpolate_offset,
                init_values=init_values,
            )

            # Disable gradient updates for mask token
            if hasattr(self.patch_embed, "mask_token"):
                self.patch_embed.mask_token.requires_grad_(False)

    def forward(
        self, images: torch.Tensor, pixel_mask: torch.Tensor = None
    ) -> Tuple[List[torch.Tensor], int]:
        """
        Args:
            images (torch.Tensor): Input images with shape [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width

            pixel_mask (torch.Tensor, optional): Binary mask for pixels with shape [B, S, 1, H, W], where 1 indicates masked pixels.
                This is used for the MaskEncoder if enabled. Should be in the same range as images

        Returns:
            (list[torch.Tensor], int):
                The list of outputs from the attention blocks,
                and the patch_start_idx indicating where patch tokens begin.
        """
        B, S, C_in, H, W = images.shape

        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")

        # Normalize images and reshape for patch embed
        images = (images - self._resnet_mean) / self._resnet_std

        # Reshape to [B*S, C, H, W] for patch embedding
        images = images.view(B * S, C_in, H, W)
        if pixel_mask is not None:
            pixel_mask = pixel_mask.view(B * S, 1, H, W)  # 与 images 同样展平

        patch_tokens = self.patch_embed(images)

        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]

        # ── MaskEncoder 注入:DINOv2 之后、cat special tokens 之前 ──
        if self.mask_encoder is not None and pixel_mask is not None:
            patch_tokens = self.mask_encoder(pixel_mask, patch_tokens)

        # ── Attention-bias:per-key 软遮挡占比 m_j(与 MaskEncoder Conv2d(k=14,s=14) 同口径)──
        # avg_pool2d(mask, patch_size) = 每个 patch 内被遮挡像素的软占比 ∈ [0,1](非硬二值,
        # 避免引入额外混淆变量)。special tokens(camera/register)的 m=0(不压制)。
        # 强制 fp32(mask 本已 fp32,防 autocast 下静默降精度),flatten 顺序与 patch_embed 一致。
        attn_m_frame = None
        attn_m_global = None
        if self.occ_bias_beta is not None and pixel_mask is not None:
            m_patch = F.avg_pool2d(
                pixel_mask.float(),
                kernel_size=self.patch_size,
                stride=self.patch_size,
            ).flatten(1)  # [B*S, K]
            m_frame = torch.cat(
                [m_patch.new_zeros(m_patch.shape[0], self.patch_start_idx), m_patch],
                dim=1,
            )  # [B*S, P]
            P_tok = m_frame.shape[1]
            attn_m_frame = m_frame  # frame attention 布局 [B*S, P]
            attn_m_global = m_frame.view(B, S, P_tok).reshape(
                B, S * P_tok
            )  # global attention 布局 [B, S*P]

        _, P, C = patch_tokens.shape

        # Expand camera and register tokens to match batch size and sequence length
        camera_token = slice_expand_and_flatten(self.camera_token, B, S)
        register_token = slice_expand_and_flatten(self.register_token, B, S)

        # Concatenate special tokens with patch tokens
        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)

        pos = None
        if self.rope is not None:
            pos = self.position_getter(
                B * S, H // self.patch_size, W // self.patch_size, device=images.device
            )

        if self.patch_start_idx > 0:
            # do not use position embedding for special tokens (camera and register tokens)
            # so set pos to 0 for the special tokens
            pos = pos + 1
            pos_special = (
                torch.zeros(B * S, self.patch_start_idx, 2)
                .to(images.device)
                .to(pos.dtype)
            )
            pos = torch.cat([pos_special, pos], dim=1)

        # update P because we added special tokens
        _, P, C = tokens.shape

        frame_idx = 0
        global_idx = 0
        output_list = []

        for _ in range(self.aa_block_num):
            for attn_type in self.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_intermediates = (
                        self._process_frame_attention(
                            tokens, B, S, P, C, frame_idx, pos=pos, m=attn_m_frame
                        )
                    )
                elif attn_type == "global":
                    tokens, global_idx, global_intermediates = (
                        self._process_global_attention(
                            tokens, B, S, P, C, global_idx, pos=pos, m=attn_m_global
                        )
                    )
                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")

            for i in range(len(frame_intermediates)):
                # concat frame and global intermediates, [B x S x P x 2C]
                concat_inter = torch.cat(
                    [frame_intermediates[i], global_intermediates[i]], dim=-1
                )
                output_list.append(concat_inter)

        del concat_inter
        del frame_intermediates
        del global_intermediates
        return output_list, self.patch_start_idx

    def _process_frame_attention(self, tokens, B, S, P, C, frame_idx, pos=None, m=None):
        """
        Process frame attention blocks. We keep tokens in shape (B*S, P, C).

        m (torch.Tensor, optional): per-key soft occlusion ratio [B*S, P] for the
            attention-bias variant (A5-attnbias). None => no bias.
        """
        # If needed, reshape tokens or positions:
        if tokens.shape != (B * S, P, C):
            tokens = tokens.view(B, S, P, C).view(B * S, P, C)

        if pos is not None and pos.shape != (B * S, P, 2):
            pos = pos.view(B, S, P, 2).view(B * S, P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            attn_bias = self._build_attn_bias("frame", frame_idx, m)
            if self.training:
                tokens = checkpoint(
                    self.frame_blocks[frame_idx],
                    tokens,
                    pos,
                    attn_bias,
                    use_reentrant=self.use_reentrant,
                )
            else:
                tokens = self.frame_blocks[frame_idx](
                    tokens, pos=pos, attn_bias=attn_bias
                )
            frame_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, frame_idx, intermediates

    def _process_global_attention(
        self, tokens, B, S, P, C, global_idx, pos=None, m=None
    ):
        """
        Process global attention blocks. We keep tokens in shape (B, S*P, C).

        m (torch.Tensor, optional): per-key soft occlusion ratio [B, S*P] for the
            attention-bias variant (A5-attnbias). None => no bias.
        """
        if tokens.shape != (B, S * P, C):
            tokens = tokens.view(B, S, P, C).view(B, S * P, C)

        if pos is not None and pos.shape != (B, S * P, 2):
            pos = pos.view(B, S, P, 2).view(B, S * P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            attn_bias = self._build_attn_bias("global", global_idx, m)
            if self.training:
                tokens = checkpoint(
                    self.global_blocks[global_idx],
                    tokens,
                    pos,
                    attn_bias,
                    use_reentrant=self.use_reentrant,
                )
            else:
                tokens = self.global_blocks[global_idx](
                    tokens, pos=pos, attn_bias=attn_bias
                )
            global_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, global_idx, intermediates

    def _build_attn_bias(self, attn_type, layer_idx, m):
        """构造 attention score 的加性遮挡偏置 B_ij = -β·m_j(**只压 key 列 j**,不压 query 行 i)。

        Args:
            attn_type (str): "frame" | "global"(per_layer_head 时用于选 β 的 dim0)。
            layer_idx (int): 当前 block 在该 attn_type 下的层号(per_layer_head 时选 β)。
            m (torch.Tensor | None): per-key 软遮挡占比 [N, P](N=B*S 或 B)。

        Returns:
            torch.Tensor | None: [N, Hsel, 1, P](Hsel∈{1, num_heads}),经 SDPA 广播到
            [N, num_heads, P, P];None 表示无偏置(与 stock 注意力逐位一致)。
        """
        if self.occ_bias_beta is None or m is None:
            return None
        if self.attn_bias_shape == "per_layer_head":
            t = 0 if attn_type == "frame" else 1
            beta = self.occ_bias_beta[t, layer_idx]  # [num_heads]
        else:  # "scalar" [1] 或 "per_head" [num_heads]
            beta = self.occ_bias_beta
        beta = beta.clamp(min=0)  # β≥0(clamp 在 0 处仍回传梯度,可从零起步学习)
        # m: [N, P] -> [N, 1, 1, P];beta: [Hsel] -> [1, Hsel, 1, 1]
        return -beta.view(1, -1, 1, 1) * m[:, None, None, :]


def slice_expand_and_flatten(token_tensor, B, S):
    """
    Processes specialized tokens with shape (1, 2, X, C) for multi-frame processing:
    1) Uses the first position (index=0) for the first frame only
    2) Uses the second position (index=1) for all remaining frames (S-1 frames)
    3) Expands both to match batch size B
    4) Concatenates to form (B, S, X, C) where each sequence has 1 first-position token
       followed by (S-1) second-position tokens
    5) Flattens to (B*S, X, C) for processing

    Returns:
        torch.Tensor: Processed tokens with shape (B*S, X, C)
    """

    # Slice out the "query" tokens => shape (1, 1, ...)
    query = token_tensor[:, 0:1, ...].expand(B, 1, *token_tensor.shape[2:])
    # Slice out the "other" tokens => shape (1, S-1, ...)
    others = token_tensor[:, 1:, ...].expand(B, S - 1, *token_tensor.shape[2:])
    # Concatenate => shape (B, S, ...)
    combined = torch.cat([query, others], dim=1)

    # Finally flatten => shape (B*S, ...)
    combined = combined.view(B * S, *combined.shape[2:])
    return combined
