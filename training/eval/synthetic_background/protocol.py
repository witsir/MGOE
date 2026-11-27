"""NumPy-only contracts for the controlled static-background diagnostic."""
import numpy as np

FILL = np.array([0.485, 0.456, 0.406], dtype=np.float32)
CONDITIONS = ("supported", "unsupported", "sham")
GEOMETRIES = ("empty", "object", "object_large")


def dilate_mask(mask, radius=2):
    """Fixed pixel margin for RGB antialiasing outside hard segmentation edges."""
    if radius < 0:
        raise ValueError('Negative mask margin')
    pad = [(0, 0)] * (mask.ndim-2) + [(radius, radius)] * 2
    padded = np.pad(mask.astype(bool), pad)
    h, w = mask.shape[-2:]
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(2*radius+1):
        for dx in range(2*radius+1):
            out |= padded[..., dy:dy+h, dx:dx+w]
    return out


def rectangle(mask, margin=4):
    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError("Target surface is absent from a camera")
    h, w = mask.shape
    y0, y1 = max(0, ys.min()-margin), min(h, ys.max()+margin+1)
    x0, x1 = max(0, xs.min()-margin), min(w, xs.max()+margin+1)
    out = np.zeros_like(mask, dtype=bool)
    out[y0:y1, x0:x1] = True
    return out


def sham_block(evidence, blocked, count, max_scale=1.6):
    """`count` pixels in one compact block near the evidence, disjoint from it and from `blocked`.

    The block has the aspect of the evidence's bounding box scaled to `count` pixels and is
    placed at the nearest of eight offsets, removing unrelated content of similar image
    position rather than an empty corner.
    """
    ys, xs = np.where(evidence)
    cy, cx = (ys.min()+ys.max())/2, (xs.min()+xs.max())/2
    bh, bw = ys.max()-ys.min()+1, xs.max()-xs.min()+1
    shrink = np.sqrt(count/(bh*bw))
    hh, hw = max(bh*shrink/2, 2), max(bw*shrink/2, 2)
    h, w = evidence.shape
    yy, xx = np.indices((h, w))
    free = np.flatnonzero(~(evidence | blocked))
    candidates = []
    for k in (1, 2, 3):
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            y, x = cy + dy*(k*(bh/2+hh) + 8), cx + dx*(k*(bw/2+hw) + 8)
            if 0 <= y < h and 0 <= x < w:
                candidates.append((np.hypot(2*(y-cy), x-cx), y, x))  # prefer the same rows
    for _, y, x in sorted(candidates):
        key = np.maximum(np.abs(yy-y)/hh, np.abs(xx-x)/hw).ravel()[free]
        nearest = np.argsort(key, kind='stable')[:count]
        if len(nearest) == count and key[nearest[-1]] <= max_scale:
            out = np.zeros_like(evidence)
            out.flat[free[nearest]] = True
            return out
    raise ValueError(f'No compact disjoint sham block near the evidence (centre {cy:.0f},{cx:.0f}; '
                     f'{count} px; occluder {blocked.mean():.2f} of image)')


def condition_masks(evidence, motion):
    """[V,H,W]; view 0 is the target and is identically masked in every condition.

    Sources keep their own occluder mask; unsupported additionally hides the
    evidence region, sham hides the same number of unrelated pixels.
    """
    target = evidence[0] | motion[0]
    supported = motion.copy()
    unsupported = motion | evidence
    sham = motion.copy()
    for v in range(1, len(evidence)):
        count = int((evidence[v] & ~motion[v]).sum())
        if count:
            sham[v] |= sham_block(evidence[v], motion[v], count)
    for m in (supported, unsupported, sham):
        m[0] = target
    return dict(supported=supported, unsupported=unsupported, sham=sham)


def apply_mask(rgb, mask):
    out = rgb.copy()
    out[mask] = np.rint(FILL * 255).astype(np.uint8)
    return out


def observed_from_sources(depth, extrinsics, K, source_masks, tolerance=0.01):
    """GT view-0 pixels visible in at least one unmasked source, with z-buffer check.

    Four bilinear neighbours must have consistent positive Z and be unmasked.
    Coordinates use OpenCV w2c, depths are camera Z in metres.
    """
    v, h, w = depth.shape
    yy, xx = np.indices((h, w))
    rays = np.stack([xx, yy, np.ones_like(xx)], -1) @ np.linalg.inv(K).T
    cam = rays * depth[0, ..., None]
    R, t = extrinsics[0, :3, :3], extrinsics[0, :3, 3]
    world = (cam-t) @ R
    visible = np.zeros((h, w), bool)
    for j in range(1, v):
        p = world @ extrinsics[j, :3, :3].T + extrinsics[j, :3, 3]
        q = p @ K.T
        uv = q[..., :2] / np.maximum(q[..., 2:], 1e-8)
        finite = np.isfinite(uv).all(-1) & np.isfinite(depth[0]) & (depth[0] > 0) & (p[..., 2] > 0)
        uv = np.nan_to_num(uv, nan=-2, posinf=-2, neginf=-2)
        x0, y0 = np.floor(uv[..., 0]).astype(int), np.floor(uv[..., 1]).astype(int)
        ok = finite & (x0 >= 0) & (y0 >= 0) & (x0+1 < w) & (y0+1 < h)
        for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
            x, y = (x0+dx).clip(0, w-1), (y0+dy).clip(0, h-1)
            z = depth[j, y, x]
            ok &= np.isfinite(z) & (z > 0) & (~source_masks[j, y, x])
            ok &= np.abs(z-p[..., 2]) <= tolerance * np.maximum(p[..., 2], 1e-6)
        visible |= ok
    return visible


def masks_cover_all_frames(object_mask, exclusion_mask, margin=2):
    """True only if every frame's dilated object mask is covered.

    A mixed list such as [0, 12, 0] must fail; using min() on per-frame leak
    counts would incorrectly accept it.  This helper is used by the v2
    generator and its CPU regression test.
    """
    object_mask = np.asarray(object_mask, bool)
    exclusion_mask = np.asarray(exclusion_mask, bool)
    if object_mask.shape != exclusion_mask.shape:
        raise ValueError("object and exclusion masks must have the same shape")
    return not np.logical_and(dilate_mask(object_mask, margin), ~exclusion_mask).any()


def observed_from_sources_points(depth, extrinsics, K, source_masks, points,
                                 tolerance=0.01):
    """Visibility of selected target pixels in at least one unmasked source.

    Same geometry-aware test as `observed_from_sources`, restricted to the
    integer target pixels in `points=(ys, xs)`.  Used by the balloon v2
    persisted validator and target-region construction to avoid projecting
    every 518x518 pixel.
    """
    depth = np.asarray(depth, np.float32)
    extrinsics = np.asarray(extrinsics, np.float64)
    source_masks = np.asarray(source_masks, bool)
    ys, xs = (np.asarray(points[0], int), np.asarray(points[1], int))
    v, h, w = depth.shape
    z0 = depth[0, ys, xs]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    cam = np.stack([(xs - cx) / fx * z0, (ys - cy) / fy * z0, z0], 1)
    R0, t0 = extrinsics[0, :3, :3], extrinsics[0, :3, 3]
    world = (cam - t0) @ R0
    visible = np.zeros(len(xs), bool)
    finite0 = np.isfinite(z0) & (z0 > 0)
    for j in range(1, v):
        R, t = extrinsics[j, :3, :3], extrinsics[j, :3, 3]
        p = world @ R.T + t
        q = p @ np.asarray(K, np.float64).T
        zc = p[:, 2]
        uv = q[:, :2] / np.maximum(q[:, 2:3], 1e-8)
        finite = np.isfinite(uv).all(1) & finite0 & (zc > 0)
        uv = np.nan_to_num(uv, nan=-2, posinf=-2, neginf=-2)
        x0, y0 = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
        ok = finite & (x0 >= 0) & (y0 >= 0) & (x0 + 1 < w) & (y0 + 1 < h)
        for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
            x, y = (x0 + dx).clip(0, w - 1), (y0 + dy).clip(0, h - 1)
            z = depth[j, y, x]
            ok &= np.isfinite(z) & (z > 0) & (~source_masks[j, y, x])
            ok &= np.abs(z - zc) <= tolerance * np.maximum(zc, 1e-6)
        visible |= ok
    return visible


def score_depth(prediction, gt, region, control, scale=None):
    """Do not discard invalid predictions. Fit one scale on visible target control.

    Supplying a scale allows a supported-condition anchor sensitivity check.
    """
    if prediction.shape != gt.shape or not region.any() or control.sum() < 100:
        raise ValueError("Shape mismatch or insufficient evaluation/control pixels")
    required = region | control
    if not (np.isfinite(prediction[required]) & (prediction[required] > 0)).all():
        raise ValueError("Non-finite/nonpositive prediction on scored or scale-fit pixels")
    if scale is None:
        scale = float(np.median(gt[control] / prediction[control]))
    err = np.abs(prediction*scale-gt) / np.maximum(gt, 1e-8)
    return dict(absrel=float(err[region].mean()), control_absrel=float(err[control].mean()),
                scale=scale, n_pixels=int(region.sum()))
