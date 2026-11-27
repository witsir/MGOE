"""NumPy-only geometry for the synthetic-background v2 balloon protocol.

The balloon is a single physical sphere (plus a small neck) rendered by Blender.
This module only computes camera geometry, the fixed-radius coverage trajectory
and the projected-area estimate used to initialise the sham distance.  It does
not import Blender and can be tested on a CPU node.

Camera convention follows the suite: OpenCV world-to-camera extrinsics and
camera-Z depth in metres.
"""
from __future__ import annotations

import math

import numpy as np

BALLOON_CATEGORY = 2
MASK_MARGIN_PX = 2
SHAM_AREA_TOL = 0.01
BALLOON_D_MIN_M = 0.45       # keep the balloon away from the camera
BALLOON_R_MAX_M = 0.20       # physical body radius cap
COVERAGE_MARGIN_PX = 4       # angular safety margin around the projected object
RADIUS_SAFETY = 1.08         # fixed-radius safety over the visible object extent
SHAM_OFFSET_GAP_PX = 64      # clearance includes the balloon neck and elongated masks


def camera_center(extrinsic):
    """OpenCV world-to-camera 4x4 -> camera centre in world coordinates."""
    E = np.asarray(extrinsic, np.float64)
    return -E[:3, :3].T @ E[:3, 3]


def world_ray(extrinsic, K, u, v):
    """Unit world-space direction of the ray through integer pixel (u, v)."""
    E = np.asarray(extrinsic, np.float64)
    K = np.asarray(K, np.float64)
    d_cam = np.array([(u - K[0, 2]) / K[0, 0],
                      (v - K[1, 2]) / K[1, 1], 1.0], np.float64)
    d_cam /= np.linalg.norm(d_cam)
    d_world = E[:3, :3].T @ d_cam
    return d_world / np.linalg.norm(d_world)


def project_point(extrinsic, K, point):
    """World point -> (u, v, camera-Z)."""
    E = np.asarray(extrinsic, np.float64)
    K = np.asarray(K, np.float64)
    p = E[:3, :3] @ np.asarray(point, np.float64) + E[:3, 3]
    if p[2] <= 0:
        raise ValueError("point is behind the camera")
    uv = K @ p
    return float(uv[0] / uv[2]), float(uv[1] / uv[2]), float(p[2])


def pixel_angle(K, u, v):
    """Angle between the optical axis and the ray through (u, v)."""
    K = np.asarray(K, np.float64)
    d = np.array([(u - K[0, 2]) / K[0, 0],
                  (v - K[1, 2]) / K[1, 1], 1.0], np.float64)
    d /= np.linalg.norm(d)
    return float(np.arccos(np.clip(d[2], -1.0, 1.0)))


def object_extent(depth, extrinsic, K, mask, margin_px=COVERAGE_MARGIN_PX):
    """Visible object mask -> angular extent around its pixel centroid.

    depth is camera-Z metres [H,W]; mask selects visible object pixels.  The
    angular radius is measured from the centroid ray to every visible object
    pixel, so a single sphere can be sized to cover the actual visible surface.
    """
    K = np.asarray(K, np.float64)
    depth = np.asarray(depth, np.float64)
    mask = np.asarray(mask, bool)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    z = depth[ys, xs]
    good = np.isfinite(z) & (z > 0)
    if good.sum() < 3:
        return None
    ys, xs, z = ys[good], xs[good], z[good]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    u0, v0 = float(xs.mean()), float(ys.mean())
    d = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d0 = np.array([(u0 - cx) / fx, (v0 - cy) / fy, 1.0], np.float64)
    d0 /= np.linalg.norm(d0)
    cosang = np.clip(d @ d0, -1.0, 1.0)
    theta = float(np.arccos(cosang).max())
    p_cam = np.stack([(xs - cx) / fx * z, (ys - cy) / fy * z, z], 1)
    dist = np.linalg.norm(p_cam, axis=1)
    f_eff = math.sqrt(fx * fy)
    margin_rad = float(margin_px) / f_eff
    return dict(u=u0, v=v0, theta=theta, theta_margin=theta + margin_rad,
                d_min=float(dist.min()), d_med=float(np.median(dist)),
                area=int(good.sum()), margin_rad=margin_rad, f_eff=f_eff)


def choose_radius(extents, d_min=BALLOON_D_MIN_M, r_max=BALLOON_R_MAX_M,
                  safety=RADIUS_SAFETY):
    """Pick one physical body radius and per-frame distances.

    R is the smallest radius such that every frame's balloon sits at least
    d_min from its camera.  D_i = R / sin(theta_i) makes the sphere cover the
    visible object with the fixed radius.  The object must stay in front:
    D_i must remain well below the closest visible object distance.
    """
    usable = [e for e in extents if e is not None]
    if not usable:
        raise ValueError("no visible object extent")
    lower = [d_min * math.sin(e["theta_margin"]) for e in usable]
    upper = [0.8 * e["d_min"] * math.sin(e["theta_margin"]) for e in usable]
    R = max(lower) * safety
    if R <= 0:
        raise ValueError("degenerate balloon radius")
    if R > r_max:
        raise ValueError(f"balloon radius {R:.3f} m exceeds cap {r_max:.3f} m")
    if R >= min(upper):
        raise ValueError(
            f"fixed radius {R:.3f} m cannot stay in front in all frames "
            f"(tightest upper bound {min(upper):.3f} m)")
    return float(R), lower, upper


def balloon_positions(extrinsics, K, extents, R):
    """World positions and distances for the unsupported trajectory.

    extents[i] is None when the object is not visible; the caller must fill
    such frames by interpolation before rendering.  The returned lists use
    None at those indices.
    """
    positions, distances, alphas = [], [], []
    for E, e in zip(extrinsics, extents):
        if e is None:
            positions.append(None); distances.append(None); alphas.append(None)
            continue
        D = R / math.sin(e["theta_margin"])
        C = camera_center(E)
        p = C + D * world_ray(E, K, e["u"], e["v"])
        positions.append(p)
        distances.append(float(D))
        alphas.append(float(D / e["d_med"]))
    return positions, distances, alphas


def fill_missing_positions(positions):
    """Linear interpolation for frames without a visible object."""
    n = len(positions)
    known = [i for i, p in enumerate(positions) if p is not None]
    if not known:
        raise ValueError("no frame has a visible object")
    out = [None] * n
    for i in range(n):
        if positions[i] is not None:
            out[i] = np.asarray(positions[i], np.float64)
            continue
        lo = max((j for j in known if j < i), default=None)
        hi = min((j for j in known if j > i), default=None)
        if lo is None:
            out[i] = np.asarray(positions[hi], np.float64)
        elif hi is None:
            out[i] = np.asarray(positions[lo], np.float64)
        else:
            t = (i - lo) / (hi - lo)
            out[i] = (1 - t) * np.asarray(positions[lo], np.float64) + \
                     t * np.asarray(positions[hi], np.float64)
    return out


def estimate_sham_distance(R, D_unsupported, alpha_unsupported, alpha_sham):
    """Distance giving the same projected-area estimate at the sham angle.

    For a small sphere the image area is proportional to the sphere's solid
    angle divided by cos^3(angle from the optical axis).  This is only an
    initial value; the Blender-side search refines it with rendered masks.
    """
    if D_unsupported <= R:
        raise ValueError("unsupported balloon distance is inside the sphere")
    omega_u = 2 * math.pi * (1 - math.sqrt(max(0.0, 1 - (R / D_unsupported) ** 2)))
    omega_s = omega_u * (math.cos(alpha_sham) / math.cos(alpha_unsupported)) ** 3
    omega_s = min(max(omega_s, 1e-12), 2 * math.pi * (1 - 1e-9))
    s = 1 - omega_s / (2 * math.pi)
    denom = 1 - s * s
    if denom <= 0:
        raise ValueError("invalid sham solid angle")
    return float(R / math.sqrt(denom))


def offset_centers(u0, v0, r_obj_px, r_ball_px, shape, gap_px=SHAM_OFFSET_GAP_PX,
                   n_dirs=24):
    """Candidate sham pixel centres, all at the same clearance distance.

    The candidate is at least r_obj_px + r_ball_px + gap away from the
    unsupported centre, so the balloon disk is disjoint from the object's
    enclosing circle.  Only candidates fully inside the image are returned.
    """
    h, w = shape
    dist = r_obj_px + r_ball_px + gap_px
    out = []
    for k in range(n_dirs):
        a = 2 * math.pi * k / n_dirs
        u = u0 + dist * math.cos(a)
        v = v0 + dist * math.sin(a)
        if u - r_ball_px - 2 < 0 or u + r_ball_px + 2 > w - 1:
            continue
        if v - r_ball_px - 2 < 0 or v + r_ball_px + 2 > h - 1:
            continue
        out.append((float(u), float(v), float(a)))
    return out


def position_at_pixel(extrinsic, K, u, v, distance):
    """World point at Euclidean distance `distance` along pixel (u, v)'s ray."""
    C = camera_center(extrinsic)
    return C + float(distance) * world_ray(extrinsic, K, u, v)


def angular_distance(K, u0, v0, u1, v1):
    """Exact angle between two pixel rays."""
    K = np.asarray(K, np.float64)
    def ray(u, v):
        d = np.array([(u - K[0, 2]) / K[0, 0],
                      (v - K[1, 2]) / K[1, 1], 1.0], np.float64)
        return d / np.linalg.norm(d)
    return float(np.arccos(np.clip(ray(u0, v0) @ ray(u1, v1), -1.0, 1.0)))


def mask_iou(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def mask_contains(outer, inner):
    outer = np.asarray(outer, bool); inner = np.asarray(inner, bool)
    return not np.logical_and(inner, ~outer).any()


def max_frame_step(positions):
    """Largest consecutive 3-D step, for a quick smoothness report."""
    p = np.asarray([x for x in positions if x is not None], np.float64)
    if len(p) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).max())
