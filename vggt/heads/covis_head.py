# Copyright (c) 2026 Anonymous Authors.
# Licensed under the MIT License.


import torch
import torch.nn as nn
from .dpt_head import DPTHead


class CovisibilityHead(nn.Module):
    """Per-pixel covisibility classification head (A6 auxiliary task).

    For each pixel, predicts whether its content is *co-observed* in at least one
    other frame (Alligat0R, NeurIPS 2025 / CroCo→ZeroCo line). The GT is the very
    same covisibility used as the set-𝒜 filter inside the completion loss
    (`recovery_mask`, computed by the loader) — "one covisibility, two consumers".

    Structurally this is just another DPT auxiliary head (like CompletionHead): it
    reads the shared `aggregated_tokens_list`, parameters are NOT shared. As an
    auxiliary task its gradient flows back through the shared backbone, pushing it to
    explicitly encode cross-frame visibility / occlusion structure.

    Output: per-pixel class logits `[B,S,H,W,num_classes]`.
        num_classes=2 (default): covisible / not — softmax-CE == BCE.
        num_classes=3 (Alligat0R): covisible / occluded / outside-FOV — needs the covis
            computation extended to emit 3-way labels (current shared covis is binary),
            so only wire this up together with that extension.

    NOTE (loss semantics): the output is a *discrete visibility class*, unrelated to
    CompletionHead's aleatoric confidence (σ≥1) or the track head's vis/conf. Do not
    conflate them in code or writing.
    """

    def __init__(
        self,
        dim_in: int = 2048,
        patch_size: int = 14,
        num_classes: int = 2,
        features: int = 256,
    ):
        super().__init__()
        self.num_classes = num_classes
        # DPT trunk emits `num_classes` logits. `activation="linear"` leaves the
        # `num_classes` prediction channels as raw logits; the DPT conf slot (last
        # channel, output_dim = num_classes + 1) is unused for a classifier and dropped.
        self.dpt = DPTHead(
            dim_in=dim_in,
            patch_size=patch_size,
            output_dim=num_classes + 1,
            activation="linear",
            conf_activation="sigmoid",  # conf slot unused; kept cheap/bounded
            features=features,
            pos_embed=True,
        )

    def forward(
        self,
        aggregated_tokens_list,
        images,
        patch_start_idx,
        frames_chunk_size: int = 8,
    ):
        # logits: [B,S,H,W,num_classes]   (the trailing DPT conf channel is discarded)
        logits, _ = self.dpt(
            aggregated_tokens_list,
            images=images,
            patch_start_idx=patch_start_idx,
            frames_chunk_size=frames_chunk_size,
        )
        return logits
