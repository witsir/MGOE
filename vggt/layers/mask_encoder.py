# Copyright (c) 2026 Anonymous Authors.
# Licensed under the MIT License.


import torch
import torch.nn as nn


class MaskEncoder(nn.Module):
    """Fuse a single-channel is_occluded mask into DINOv2 patch tokens.

    Modes:
      - "film":     tokens' = (1 + dgamma(mask)) * tokens + beta(mask)   [mainline]
      - "additive": tokens' = tokens + f(mask)                           [A5 contrast]

    bias=False + zero-init weights =>
      mask == 0  =>  exact no-op, permanently (not just at init).
    """

    def __init__(self, embed_dim: int = 1024, patch_size: int = 14, mode: str = "film"):
        super().__init__()
        assert mode in ("film", "additive"), f"Unknown MaskEncoder mode: {mode}"
        self.mode = mode

        def make_proj():
            conv = nn.Conv2d(
                1, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False
            )
            nn.init.zeros_(conv.weight)
            return conv

        if mode == "film":
            self.gamma_proj = make_proj()  # dgamma
            self.beta_proj = make_proj()  # beta
        else:
            self.proj = make_proj()

    @staticmethod
    def _tokens(conv, pixel_mask):
        # [N,1,H,W] -> [N,C,H/14,W/14] -> [N,K,C]; flatten 顺序与 PatchEmbed 一致
        return conv(pixel_mask).flatten(2).transpose(1, 2)

    def forward(
        self, pixel_mask: torch.Tensor, patch_tokens: torch.Tensor
    ) -> torch.Tensor:
        # pixel_mask: [N,1,H,W]   patch_tokens: [N,K,C]   (N = B*S)
        if self.mode == "film":
            dgamma = self._tokens(self.gamma_proj, pixel_mask)
            beta = self._tokens(self.beta_proj, pixel_mask)
            return (1.0 + dgamma) * patch_tokens + beta
        return patch_tokens + self._tokens(self.proj, pixel_mask)
