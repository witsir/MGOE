# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Portions of this file have been modified by the OCCAM project author.


import logging
import os
from typing import Any, Dict, List

import torch
import torch.nn as nn

from wcmatch import fnmatch


# ------------------------------------------------------------
# Glob‑matching flags (behave like the Unix shell)
# ------------------------------------------------------------
GLOB_FLAGS = (
    fnmatch.CASE  # case‑sensitive
    | fnmatch.DOTMATCH  # '*' also matches '.'
    | fnmatch.EXTMATCH  # extended patterns like *(foo|bar)
    | fnmatch.SPLIT  # "pat1|pat2" works out‑of‑the‑box
)


class DDPCheckpointSaver:
    def __init__(
        self,
        checkpoint_folder: str,
        checkpoint_names: List[str],
        rank: int,
        epoch: int,
    ):
        super().__init__()
        self.checkpoint_folder = checkpoint_folder
        self.checkpoint_names = checkpoint_names
        self.worker_id = rank
        self.epoch = epoch

    def save_checkpoint(
        self,
        model: nn.Module,
        **kwargs: Any,
    ) -> None:
        checkpoint = dict(**kwargs)
        checkpoint["model"] = model.state_dict()

        if self.worker_id == 0:
            for ckpt_name in self.checkpoint_names:
                checkpoint_path = os.path.join(
                    self.checkpoint_folder, f"{ckpt_name}.pt"
                )
                logging.info(
                    f"Saving checkpoint at epoch {self.epoch} to {checkpoint_path}"
                )
                robust_torch_save(checkpoint, checkpoint_path)


def robust_torch_save(checkpoint: Dict[str, Any], checkpoint_path: str) -> None:
    """Preemption-safe torch.save: write-to-temp, fsync, atomic rename.

    A same-directory rename is atomic, so at every instant checkpoint_path is
    either the complete old checkpoint or the complete new one -- a job killed
    mid-save can always be resumed from it. (The previous .bak scheme left a
    truncated checkpoint_path if the kill landed during the write, and its
    leftover .bak asserted on the next save.)
    """
    tmp_path = checkpoint_path + ".tmp"
    with open(tmp_path, "wb") as f:
        torch.save(checkpoint, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, checkpoint_path)
