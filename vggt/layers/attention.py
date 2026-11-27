# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.
# Portions of this file have been modified by the OCCAM project author.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        qk_norm: bool = False,
        fused_attn: bool = True,  # use F.scaled_dot_product_attention or not
        rope=None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = fused_attn

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope

    def forward(self, x: Tensor, pos=None, attn_bias=None) -> Tensor:
        # attn_bias (optional): additive bias on the attention score, broadcastable to
        # [B, num_heads, N, N] (A5-attnbias, occlusion-aware key suppression; see ADR-0007).
        # None => identical to stock VGGT attention (fast path preserved).
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)

        if self.fused_attn and attn_bias is not None and attn_bias.shape[-2] == 1:
            # Key-only bias B_ij = b_j (ADR-0007): fold it into the dot product so SDPA keeps the
            # flash / memory-efficient kernels. A float attn_mask (with grad, for the learnable β)
            # rules out flash and gets padded / materialized as a full [N, H, P, P] tensor, i.e.
            # O(P²) memory for global attention over S*P tokens.
            x = _key_bias_sdpa(q, k, v, attn_bias, self.scale, self.attn_drop.p if self.training else 0.0)
        elif self.fused_attn:
            x = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_bias.to(q.dtype) if attn_bias is not None else None,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            if attn_bias is not None:
                attn = attn + attn_bias.to(attn.dtype)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def _key_bias_sdpa(q: Tensor, k: Tensor, v: Tensor, key_bias: Tensor, scale: float, dropout_p: float) -> Tensor:
    """softmax(scale·q·kᵀ + b) v for a bias b that depends only on the key, b: [N|1, H|1, 1, P].

    Appends one channel (1 to q, b/scale to k) so that scale·q'·k'ᵀ = scale·q·kᵀ + b exactly, and
    zero-pads q, k, v to a multiple of 8 channels (flash alignment; zeros add nothing to q·kᵀ and
    are sliced off the output). Gradients reach b through k.
    """
    B, H, P, d = q.shape
    pad = (-(d + 1)) % 8
    kb = (key_bias / scale).to(k.dtype).expand(B, H, 1, P).transpose(-2, -1)  # [B, H, P, 1]
    zeros = q.new_zeros(B, H, P, pad)
    q2 = torch.cat([q, torch.ones_like(kb), zeros], dim=-1)
    k2 = torch.cat([k, kb, zeros], dim=-1)
    v2 = torch.cat([v, v.new_zeros(B, H, P, 1 + pad)], dim=-1)
    out = F.scaled_dot_product_attention(q2, k2, v2, dropout_p=dropout_p, scale=scale)
    return out[..., :d]
