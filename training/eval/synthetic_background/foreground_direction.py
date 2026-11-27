"""Pure helpers for foreground-direction error on the frozen target region.

The metric asks whether a prediction places the target surface clearly in front
of the GT surface that was occluded by the target occluder (the balloon in v2,
the person/box target mask in v1):

    D_hat < D - tau(D)   -> foreground-direction error
    D_hat > D + tau(D)   -> background-direction error
    |D_hat - D| <= tau   -> within tolerance

``tau(D) = max(0.10 m, 0.05 D)``.  The evaluation mask is fixed from GT and the
target occluder masks, independently of any model prediction.
"""
from __future__ import annotations

import hashlib

import numpy as np

METRIC_VERSION = "foreground_direction_v1"
TAU_ABS_M = 0.10
TAU_REL = 0.05


def tolerance(gt):
    gt = np.asarray(gt, np.float64)
    return np.maximum(TAU_ABS_M, TAU_REL * gt)


def mask_digest(mask):
    mask = np.asarray(mask, bool)
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def evaluation_masks(target_region, balloon, exclusion, gt, occluded_gt,
                     object_region=None):
    """Return the fixed common/object evaluation masks and selection counts.

    All inputs are target-frame arrays.  ``balloon`` is the binary rendered
    category-2 mask (not class values) and ``exclusion`` is the actual input
    exclusion mask.  The mask does not depend on any prediction.
    """
    target_region = np.asarray(target_region, bool)
    balloon = np.asarray(balloon, bool)
    exclusion = np.asarray(exclusion, bool)
    gt = np.asarray(gt, np.float64)
    occluded_gt = np.asarray(occluded_gt, np.float64)
    if not (target_region.shape == balloon.shape == exclusion.shape ==
            gt.shape == occluded_gt.shape):
        raise ValueError("target, balloon, exclusion and depth arrays must align")
    tau = tolerance(gt)
    finite = (np.isfinite(gt) & np.isfinite(occluded_gt) &
              (gt > 0) & (occluded_gt > 0))
    margin = gt - occluded_gt
    covered = target_region & balloon & exclusion
    before_margin = covered & finite
    common = before_margin & (margin > tau)
    info = dict(
        n_target=int(target_region.sum()),
        n_balloon_target=int((target_region & balloon).sum()),
        n_exclusion_target=int((target_region & exclusion).sum()),
        n_covered=int(covered.sum()),
        n_valid_depth=int(before_margin.sum()),
        n_margin_pass=int(common.sum()),
        n_common=int(common.sum()),
        common_digest=mask_digest(common),
        retention_common=float(common.sum() / max(1, target_region.sum())),
        balloon_not_in_exclusion=int((balloon & ~exclusion).sum()),
        tau_min_m=float(tau[target_region].min()) if target_region.any() else None,
        tau_max_m=float(tau[target_region].max()) if target_region.any() else None,
        margin_min_m=float(margin[target_region].min()) if target_region.any() else None,
        margin_max_m=float(margin[target_region].max()) if target_region.any() else None,
    )
    object_mask = None
    if object_region is not None:
        object_region = np.asarray(object_region, bool)
        if object_region.shape != common.shape:
            raise ValueError("object_region must align with target_region")
        object_mask = common & object_region
        info.update(n_object=int(object_mask.sum()),
                    object_digest=mask_digest(object_mask),
                    retention_object=float(object_mask.sum() /
                                           max(1, int(object_region.sum()))))
    return common, object_mask, info


def evaluation_masks_v1(target_region, target_mask, gt, object_region=None):
    """v1 foreground mask: target region behind the person/box target mask.

    v1 has no physical balloon and no occluded-depth array.  ``target_mask`` is
    ``supported/masks/000.png`` on the shared target frame.  The evaluation mask
    is fixed from GT and that mask; no prediction participates.
    """
    target_region = np.asarray(target_region, bool)
    target_mask = np.asarray(target_mask, bool)
    gt = np.asarray(gt, np.float64)
    if not (target_region.shape == target_mask.shape == gt.shape):
        raise ValueError("target_region, target_mask and gt must align")
    valid = np.isfinite(gt) & (gt > 0)
    common = target_region & target_mask & valid
    tau = tolerance(gt)
    info = dict(
        n_target=int(target_region.sum()),
        n_mask_target=int(target_mask.sum()),
        n_common=int(common.sum()),
        common_digest=mask_digest(common),
        retention_common=float(common.sum() / max(1, target_region.sum())),
        tau_min_m=float(tau[target_region].min()) if target_region.any() else None,
        tau_max_m=float(tau[target_region].max()) if target_region.any() else None,
        target_not_in_mask=int((target_region & ~target_mask).sum()),
    )
    object_mask = None
    if object_region is not None:
        object_region = np.asarray(object_region, bool)
        if object_region.shape != common.shape:
            raise ValueError("object_region must align with target_region")
        object_mask = common & object_region
        info.update(n_object=int(object_mask.sum()),
                    object_digest=mask_digest(object_mask),
                    retention_object=float(object_mask.sum() /
                                           max(1, int(object_region.sum()))))
    return common, object_mask, info


def direction_metrics(gt, prediction, evaluation_mask, tau=None):
    """Compute direction rates on a fixed mask.

    Invalid predictions are never dropped from the denominator for ranking:
    the row is marked ``invalid_predictions`` and numeric rates are None.
    """
    gt = np.asarray(gt, np.float64)
    prediction = np.asarray(prediction, np.float64)
    evaluation_mask = np.asarray(evaluation_mask, bool)
    if gt.shape != prediction.shape or gt.shape != evaluation_mask.shape:
        raise ValueError("gt, prediction and evaluation mask must align")
    n_pixels = int(evaluation_mask.sum())
    if n_pixels == 0:
        return dict(status="empty", n_pixels=0, n_valid_predictions=0,
                    valid_prediction_rate=None,
                    foreground_direction_error_rate=None,
                    background_direction_error_rate=None,
                    within_tolerance_rate=None, absrel=None)
    if tau is None:
        tau = tolerance(gt)
    tau = np.asarray(tau, np.float64)
    g = gt[evaluation_mask]
    p = prediction[evaluation_mask]
    t = tau[evaluation_mask]
    valid = np.isfinite(p) & (p > 0)
    n_valid = int(valid.sum())
    rate = float(n_valid / n_pixels)
    if n_valid != n_pixels:
        return dict(status="invalid_predictions", n_pixels=n_pixels,
                    n_valid_predictions=n_valid, valid_prediction_rate=rate,
                    foreground_direction_error_rate=None,
                    background_direction_error_rate=None,
                    within_tolerance_rate=None, absrel=None)
    diff = p - g
    return dict(
        status="ok",
        n_pixels=n_pixels,
        n_valid_predictions=n_valid,
        valid_prediction_rate=1.0,
        foreground_direction_error_rate=float((diff < -t).mean()),
        background_direction_error_rate=float((diff > t).mean()),
        within_tolerance_rate=float((np.abs(diff) <= t).mean()),
        absrel=float((np.abs(diff) / np.maximum(g, 1e-8)).mean()),
    )
