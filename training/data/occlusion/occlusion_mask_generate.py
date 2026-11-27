"""
Final Optimized Real-time frame-level occlusion mask generator.

Key Features:
  1. Per-pixel Uniformity: Uses precise AABB (dx, dy) to expand sampling bounds,
     ensuring perfect uniform spatial distribution (no hot-center/cold-edge).
  2. High Efficiency: Retains O(N) circumscribed-radius collision detection for ultra-fast placement.
  3. Deficit Compensation: Compensates for area lost due to edge-clipping.
  4. Optional Guided Placement: given `candidate_mask`, primitive centers are sampled
     uniformly from candidate pixels (shapes may extend outside it); an empty or
     missing candidate mask falls back to the uniform placement above, with the
     random-number sequence unchanged (deterministic eval injection relies on this).
  5. Optional Initial Mask D (e.g. a dataset's moving foreground that must be excluded):
     the sampled coverage is the target for the FINAL mask D ∪ P; primitives P only get the
     remaining budget, measured as new (non-overlapping) area; if D already meets the
     target no primitive is added. D is always part of the returned mask. Without D the
     path and random-number sequence are unchanged.

Dependencies: numpy, opencv-python
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

# ═══════════════════════════════  Config  ═══════════════════════════════

COVERAGE_OPTIONS: List[float] = [
    0.02,
    0.03,
    0.05,
    0.08,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
]
DEFAULT_MAX_PRIMITIVES = 4  # aligned with training config (default_dataset.yaml augs.occlusion.max_primitives)
ASPECT_RATIO_RANGE = (0.3, 1.0)
PLACEMENT_ATTEMPTS = 64
MIN_GAP_PX = 2.0
MIN_DIM_PX = 3.0


# ═══════════════════════════  Primitive  ═══════════════════════════════


@dataclass
class Primitive:
    kind: str
    cx: float
    cy: float
    w: float
    h: float
    angle: float
    r: float

    def render(self, H: int, W: int) -> np.ndarray:
        mask = np.zeros((H, W), dtype=np.uint8)
        if self.kind == "rect":
            box = cv2.boxPoints(((self.cx, self.cy), (self.w, self.h), self.angle))
            cv2.fillPoly(mask, [box.astype(np.intp)], 255)
        else:
            axes = (max(1, int(round(self.w / 2))), max(1, int(round(self.h / 2))))
            cv2.ellipse(
                mask,
                (int(round(self.cx)), int(round(self.cy))),
                axes,
                self.angle,
                0,
                360,
                255,
                -1,
            )
        return mask


# ═══════════════════════════  Generator Math ══════════════════════════


def _make_shape(area: float, aspect_ratio_range: Tuple[float, float]):
    """Create shape params for a given area budget."""
    kind = random.choice(["rect", "ellipse"])
    ratio = random.uniform(*aspect_ratio_range)
    angle = random.uniform(0, 360)

    if kind == "rect":
        w = np.sqrt(area / ratio)
        h = ratio * w
    else:
        w = np.sqrt(4.0 * area / (np.pi * ratio))
        h = ratio * w

    w = max(w, MIN_DIM_PX)
    h = max(h, MIN_DIM_PX)
    r = np.hypot(w, h) / 2.0
    return kind, w, h, angle, r


def _get_tight_extents(
    kind: str, w: float, h: float, angle_deg: float
) -> Tuple[float, float]:
    """
    计算图形旋转后的紧凑包围盒 (AABB) 的半宽 (dx) 和半高 (dy)。
    """
    theta = math.radians(angle_deg)
    cos_t = abs(math.cos(theta))
    sin_t = abs(math.sin(theta))

    if kind == "rect":
        dx = 0.5 * (w * cos_t + h * sin_t)
        dy = 0.5 * (w * sin_t + h * cos_t)
    else:
        dx = 0.5 * math.sqrt((w * cos_t) ** 2 + (h * sin_t) ** 2)
        dy = 0.5 * math.sqrt((w * sin_t) ** 2 + (h * cos_t) ** 2)

    return dx, dy


def _try_place_uniform(
    r: float,
    dx: float,
    dy: float,
    placed: List[Tuple[float, float, float]],
    H: int,
    W: int,
    min_gap: float,
) -> Optional[Tuple[float, float]]:
    """
    为了保证空间分布的绝对均匀性，中心点必须允许向外溢出 dx 和 dy 的距离。
    """
    lo_x, hi_x = -dx / 6, W + dx / 6
    lo_y, hi_y = -dy / 6, H + dy / 6

    for _ in range(PLACEMENT_ATTEMPTS):
        cx = random.uniform(lo_x, hi_x)
        cy = random.uniform(lo_y, hi_y)

        # 极速外接圆碰撞检测
        if all(np.hypot(cx - px, cy - py) >= r + pr + min_gap for px, py, pr in placed):
            return cx, cy

    return None


def _try_place_guided(
    r: float,
    placed: List[Tuple[float, float, float]],
    min_gap: float,
    cand_ys: np.ndarray,
    cand_xs: np.ndarray,
) -> Optional[Tuple[float, float]]:
    """中心从候选像素中均匀采样 (像素内均匀抖动), 碰撞检测与均匀放置相同。"""
    n = len(cand_ys)
    for _ in range(PLACEMENT_ATTEMPTS):
        i = random.randrange(n)
        cx = cand_xs[i] + random.random()
        cy = cand_ys[i] + random.random()

        if all(np.hypot(cx - px, cy - py) >= r + pr + min_gap for px, py, pr in placed):
            return cx, cy

    return None


def render_primitives(primitives: List[Primitive], H: int, W: int) -> np.ndarray:
    """把一组图元渲染成 uint8 mask (0/255)。"""
    mask = np.zeros((H, W), dtype=np.uint8)
    for p in primitives:
        mask |= p.render(H, W)
    return mask


# ═══════════════════════════  Main Generator ══════════════════════════


def _build_occlusion_mask(
    H: int,
    W: int,
    coverage_options: Optional[List[float]],
    max_primitives: int,
    aspect_ratio_range: Tuple[float, float],
    min_gap: float,
    seed: Optional[int],
    candidate_mask: Optional[np.ndarray] = None,
    initial_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, List[Primitive]]:
    """
    核心生成逻辑：放置图元并渲染出 mask。

    返回 (mask, target_cov, primitives)。actual_cov 不在此计算，
    交由需要评估指标的调用方按需计算，以避免轻量路径的额外开销。
    candidate_mask 非空时图元中心从其像素中采样，否则全图均匀放置。
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    if coverage_options is None:
        coverage_options = COVERAGE_OPTIONS

    cand = None
    if candidate_mask is not None:
        cand_ys, cand_xs = np.nonzero(candidate_mask)
        if len(cand_ys) > 0:
            cand = (cand_ys, cand_xs)

    def place(r, dx, dy, placed):
        if cand is None:
            return _try_place_uniform(r, dx, dy, placed, H, W, min_gap)
        return _try_place_guided(r, placed, min_gap, *cand)

    total_px = H * W

    # ── 1  Target coverage & count (target = final mask incl. the initial mask)
    target_cov = random.choice(coverage_options)
    target_area = target_cov * total_px
    init = None if initial_mask is None else (np.asarray(initial_mask) > 0)
    init_area = 0 if init is None else int(np.count_nonzero(init))
    budget = target_area - init_area  # new area the primitives should add
    if init is not None and budget <= MIN_DIM_PX**2:
        return init.astype(np.uint8) * 255, target_cov, []
    n = random.randint(1, max_primitives)

    # ── 2  Area budget per primitive (Dirichlet)
    weights = np.random.dirichlet(np.ones(n))
    areas = weights * budget

    # ── 3  Generate shapes, sort large → small
    shapes = [_make_shape(a, aspect_ratio_range) for a in areas]
    shapes.sort(key=lambda s: s[4], reverse=True)

    # ── 4  Sequential placement with uniform boundary expansion
    placed: List[Tuple[float, float, float]] = []
    primitives: List[Primitive] = []

    for kind, w, h, angle, r in shapes:
        dx, dy = _get_tight_extents(kind, w, h, angle)

        pos = place(r, dx, dy, placed)
        if pos is None:
            continue

        cx, cy = pos
        placed.append((cx, cy, r))
        primitives.append(Primitive(kind, cx, cy, w, h, angle, r))

    # ── 5  Render current mask (union with the initial mask; overlap counted once)
    mask = render_primitives(primitives, H, W)
    if init is not None:
        mask[init] = 255

    # ── 6  One-round Deficit Compensation
    # 弥补因为图形出界 (为了保证均匀性) 和 放置失败 导致的面积亏空
    actual_area = np.count_nonzero(mask) - init_area
    deficit = budget - actual_area

    if deficit > MIN_DIM_PX**2:
        kind, w, h, angle, r = _make_shape(deficit, aspect_ratio_range)
        dx, dy = _get_tight_extents(kind, w, h, angle)

        pos = place(r, dx, dy, placed)
        if pos is not None:
            cx, cy = pos
            placed.append((cx, cy, r))
            comp = Primitive(kind, cx, cy, w, h, angle, r)
            primitives.append(comp)
            mask |= comp.render(H, W)

    return mask, target_cov, primitives


def generate_occlusion_mask(
    H: int,
    W: int,
    coverage_options: Optional[List[float]] = None,
    max_primitives: int = DEFAULT_MAX_PRIMITIVES,
    aspect_ratio_range: Tuple[float, float] = ASPECT_RATIO_RANGE,
    min_gap: float = MIN_GAP_PX,
    seed: Optional[int] = None,
    candidate_mask: Optional[np.ndarray] = None,
    initial_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """轻量版本：只返回 mask (np.ndarray)，不计算评估指标。"""
    mask, _, _ = _build_occlusion_mask(
        H,
        W,
        coverage_options,
        max_primitives,
        aspect_ratio_range,
        min_gap,
        seed,
        candidate_mask,
        initial_mask,
    )
    return mask


def generate_occlusion_mask_with_metric(
    H: int,
    W: int,
    coverage_options: Optional[List[float]] = None,
    max_primitives: int = DEFAULT_MAX_PRIMITIVES,
    aspect_ratio_range: Tuple[float, float] = ASPECT_RATIO_RANGE,
    min_gap: float = MIN_GAP_PX,
    seed: Optional[int] = None,
    candidate_mask: Optional[np.ndarray] = None,
    initial_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, float, List[Primitive]]:
    """评估版本：返回 (mask, target_cov, actual_cov, primitives)。

    initial_mask 非空时 mask = initial ∪ primitives, actual_cov 按并集计算, primitives 只含新增图元。
    """
    mask, target_cov, primitives = _build_occlusion_mask(
        H,
        W,
        coverage_options,
        max_primitives,
        aspect_ratio_range,
        min_gap,
        seed,
        candidate_mask,
        initial_mask,
    )
    actual_cov = float(np.count_nonzero(mask)) / (H * W)
    return mask, target_cov, actual_cov, primitives


# ═══════════════════════════  Demo / CLI  ═════════════════════════════

if __name__ == "__main__":
    import argparse
    import time

    def main() -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--height", type=int, default=518)
        parser.add_argument("--width", type=int, default=518)
        parser.add_argument("--seed", type=int, default=42)
        args = parser.parse_args()

        print(f"Generating 1 mask on {args.height}×{args.width} (seed={args.seed}) …\n")

        t0 = time.perf_counter()
        mask, tc, ac, prims = generate_occlusion_mask_with_metric(
            args.height, args.width, seed=args.seed
        )
        elapsed = time.perf_counter() - t0

        print(
            f"  target={tc:.0%}  actual={ac:.1%}  "
            f"placed={len(prims)}  "
            + " ".join(f"{p.kind[0]}({p.w:.0f}×{p.h:.0f})" for p in prims)
        )
        print(
            f"\n1 mask in {elapsed * 1000:.1f} ms  ({elapsed * 1000:.2f} ms / mask)\n"
        )

        rgb = np.zeros((args.height, args.width, 3), np.uint8)
        rgb[mask > 0] = (40, 40, 180)
        clrs = [(0, 200, 0), (200, 200, 0), (200, 0, 200), (0, 200, 200)]

        for j, p in enumerate(prims):
            cl = clrs[j % 4]
            if p.kind == "rect":
                box = cv2.boxPoints(((p.cx, p.cy), (p.w, p.h), p.angle))
                cv2.polylines(rgb, [box.astype(np.intp)], True, cl, 1)
            else:
                axes = (max(1, int(round(p.w / 2))), max(1, int(round(p.h / 2))))
                cv2.ellipse(rgb, (int(p.cx), int(p.cy)), axes, p.angle, 0, 360, cl, 1)

        label = f"t={tc:.0%} a={ac:.1%} n={len(prims)}"
        cv2.putText(
            rgb,
            label,
            (6, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.imwrite("occlusion_montage.png", rgb)
        print("Montage → occlusion_montage.png")

    main()
