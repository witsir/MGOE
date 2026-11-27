# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Portions of this file have been modified by the OCCAM project author.


from wcmatch import fnmatch
from functools import wraps
from typing import List, Optional

import torch.nn as nn

# ------------------------------------------------------------
# Glob‑matching flags (behave like the Unix shell)
# ------------------------------------------------------------
GLOB_FLAGS = (
    fnmatch.CASE  # case‑sensitive
    | fnmatch.DOTMATCH  # '*' also matches '.'
    | fnmatch.EXTMATCH  # extended patterns like *(foo|bar)
    | fnmatch.SPLIT  # "pat1|pat2" works out‑of‑the‑box
)

# Param-name families that must never leave apply_freeze frozen: OCCAM's new modules
# plus every prediction head (ADR-0008「冻结纪律」). Deliberately hardcoded and
# independent of the config's ``trainable_param_names`` — that list is the *mechanism*
# (force-train override), this is the *verification*. If an experiment config overrides
# the force-train list away, or a module rename breaks its globs, apply_freeze raises at
# setup instead of silently training with dead new modules.
ALWAYS_TRAINABLE_PATTERNS = [
    "*mask_encoder*",
    "*occ_bias*",
    "*completion_head*",
    "*covis_head*",
    "*_head*",
]


def apply_freeze(
    model: nn.Module,
    frozen_patterns: Optional[List[str]] = None,
    trainable_param_names: Optional[List[str]] = None,
) -> nn.Module:
    """Set ``requires_grad`` per phase via *parameter-name* globs.

    This docstring is the source of truth for the implementation semantics; the
    normative mental model and freeze traps live in docs/specs/training-system.md §6,
    the decision rationale in ADR-0008.

    Three passes plus a final hard check, evaluated in order:

    1. **freeze**   — params matching any ``frozen_patterns`` glob → ``requires_grad=False``.
    2. **force-train** — params matching any ``trainable_param_names`` glob → ``requires_grad=True``
       (overrides step 1; this is the anti-"冻结陷阱" safety net that keeps MaskEncoder /
       ``occ_bias_beta`` / CompletionHead / CovisibilityHead / all heads trainable even if a
       phase over-broadly names ``*aggregator*``).
    3. **structural freeze** — params that were *already* frozen at model construction time
       (e.g. DINOv2 ``patch_embed.mask_token``, which is unused in VGGT's forward) are re-frozen
       last, so a phase with an empty ``frozen_patterns`` (P2b) can't accidentally un-freeze them
       and trip DDP's ``find_unused_parameters=False``.
    4. **hard check** — after all passes, any still-frozen param matching
       ``ALWAYS_TRAINABLE_PATTERNS`` (new OCCAM modules + all heads, hardcoded above) raises
       ``ValueError``. This is what lets the CLAUDE.md rule stay a one-liner: a config that
       freezes new modules fails fast at setup instead of silently wasting a training run.

    Unlike :func:`freeze_modules` this operates on **parameter names** (so it can freeze bare
    ``nn.Parameter`` like ``aggregator.camera_token``) and **never raises on unmatched patterns**
    (so a single ablation-agnostic ``trainable_param_names`` list is safe across ablations where
    some new modules are absent). It intentionally does *not* reset every param to ``True`` first;
    a freshly constructed model already has the right baseline (all trainable except the
    structurally-frozen params captured in step 3), and phases only *add* freezes on top.
    
    Note: backbone blocks use ``drop_path=0`` and no dropout/BatchNorm, so param-level freezing is
    sufficient — no eval-mode locking is needed to make the frozen backbone deterministic.

    Note: The official VGGT implementation and released training recipe use no dropout 
    or stochastic depth (drop_path=0)
    """
    frozen_patterns = frozen_patterns or []
    trainable_param_names = trainable_param_names or []

    structurally_frozen = {
        n for n, p in model.named_parameters() if not p.requires_grad
    }

    for n, p in model.named_parameters():
        if any(fnmatch.fnmatch(n, pat, flags=GLOB_FLAGS) for pat in frozen_patterns):
            p.requires_grad = False

    for n, p in model.named_parameters():  # force-train override wins over freeze
        if any(
            fnmatch.fnmatch(n, pat, flags=GLOB_FLAGS) for pat in trainable_param_names
        ):
            p.requires_grad = True

    for n, p in model.named_parameters():  # structural freeze wins over everything
        if n in structurally_frozen:
            p.requires_grad = False

    offenders = [
        n
        for n, p in model.named_parameters()
        if not p.requires_grad
        and any(
            fnmatch.fnmatch(n, pat, flags=GLOB_FLAGS)
            for pat in ALWAYS_TRAINABLE_PATTERNS
        )
    ]
    if offenders:
        raise ValueError(
            "apply_freeze left new-module/head params frozen — check this phase's "
            "frozen_module_names / trainable_param_names (ADR-0008): "
            f"{offenders}"
        )

    return model


def freeze_modules(
    model: nn.Module, patterns: List[str], recursive: bool = True
) -> nn.Module:
    """Freeze (stop training) parts of *model* whose *name* matches *patterns*.

    Parameters
    ----------
    model : nn.Module
        The complete model you are working with.
    patterns : list[str]
        Glob patterns to match sub‑module names.  Example: ``["encoder.*", "cls_head"]``
    recursive : bool, default = True
        • ``True``  → also freeze every child of a matched module.
        • ``False`` → freeze only the matched module itself.

    Returns
    -------
    nn.Module
        The same model object, now with some parts frozen.

    Example
    -------
    >>> freeze_modules(model, ["encoder.*", "decoder.layer1"], recursive=True)
    """
    matched: set[str] = set()

    for name, mod in model.named_modules():
        # does *name* match ANY user pattern?
        if any(fnmatch.fnmatch(name, p, flags=GLOB_FLAGS) for p in patterns):
            matched.add(name)
            _freeze(mod, recursive)

    _check_every_pattern_used(matched, patterns)
    return model


# ------------------------------------------------------------
# helpers
# ------------------------------------------------------------


def _freeze(mod: nn.Module, recursive: bool) -> None:
    """Put *mod* in eval mode and lock its parameters."""

    if recursive:
        mod.eval()  # affects the whole subtree
    else:
        mod.training = False  # only this exact module

    original_train = mod.train

    @wraps(original_train)
    def locked_train(mode: bool = True):
        if recursive:
            return original_train(False)  # ignore user's *mode*
        out = original_train(mode)  # children follow user's choice
        out.training = False  # but this module stays frozen
        return out

    mod.train = locked_train  # type: ignore[attr-defined]

    param_iter = (
        mod.parameters()  # default recurse=True
        if recursive
        else mod.parameters(recurse=False)
    )
    for p in param_iter:
        p.requires_grad = False


def _check_every_pattern_used(matched_names: set[str], patterns: List[str]):
    unused = [
        p
        for p in patterns
        if not any(fnmatch.fnmatch(n, p, flags=GLOB_FLAGS) for n in matched_names)
    ]
    if unused:
        raise ValueError(f"These patterns matched nothing: {unused}")
