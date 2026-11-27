"""Persisted-data validation for the synthetic-background v2 balloon suite.

Reloads PNG inputs, exclusion masks, GT depth and rendered occluded depth from
disk.  No Blender or GPU is used.  A suite receives manifest.json only after
this validator passes (build_suite_balloon.py renames a failed manifest).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from protocol import dilate_mask, observed_from_sources_points
from balloon import camera_center

GEOMETRIES = ("empty", "object", "object_large")
CONDITIONS = ("clean", "supported", "unsupported", "sham")
SHAM_AREA_TOL = 0.01


def _load_images(folder):
    files = sorted((folder / "images").glob("*.png"))
    if not files:
        raise ValueError(f"no images in {folder}")
    return np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])


def _load_masks(folder):
    files = sorted((folder / "masks").glob("*.png"))
    if not files:
        raise ValueError(f"no masks in {folder}")
    return np.stack([np.asarray(Image.open(f)) > 0 for f in files])


def _span(extrinsics):
    centres = np.stack([camera_center(e) for e in extrinsics])
    return float(np.linalg.norm(centres[:, None] - centres[None], axis=-1).max())


def validate_balloon(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("version", 0) < 6:
        raise ValueError("not a v2 balloon manifest")
    order = list(manifest["inference_frame_order"])
    assert sorted(order) == list(range(len(order)))
    assert order[0] == manifest["chronological_target_frame"]
    cases = sorted({row["case"] for row in manifest["rows"]})
    blocks = sorted({str(Path(c).parent) for c in cases})
    reports = []
    for block in blocks:
        region_ref = control_ref = None
        target_image_ref = None
        unsupported_ref = None
        for name in GEOMETRIES:
            case = root / block / name
            with np.load(case / "gt.npz") as z:
                depth = np.asarray(z["depth"], np.float32)
                K = np.asarray(z["K"], np.float64)
                E = np.asarray(z["extrinsics"], np.float64)
                region = np.asarray(z["target_region"], bool)
                control = np.asarray(z["control_region"], bool)
                obj_region = np.asarray(z["object_region"], bool)
                obj = np.asarray(z["object_mask"], bool)
                occ = {c: np.asarray(z[f"occluded_depth_{c}"], np.float32)
                       for c in ("supported", "unsupported", "sham")}
            v = len(order)
            assert depth.shape == (v, 518, 518), (case, depth.shape)
            assert obj.shape == depth.shape
            assert np.isfinite(depth).all() and (depth > .2).all() and (depth < 20).all()
            assert region.any() and control.sum() >= 100
            if region_ref is None:
                region_ref, control_ref = region, control
            else:
                np.testing.assert_array_equal(region, region_ref)
                np.testing.assert_array_equal(control, control_ref)
            images = {c: _load_images(case / c) for c in CONDITIONS}
            masks = {c: _load_masks(case / c) for c in CONDITIONS}
            for c in CONDITIONS:
                assert images[c].shape[0] == v and masks[c].shape[0] == v
                assert images[c].shape[1:] == (518, 518, 3)
                assert masks[c].shape[1:] == (518, 518)
            assert not masks["clean"].any()
            for c in ("supported", "unsupported", "sham"):
                # The target frame is shared across every condition.
                np.testing.assert_array_equal(images[c][0], images["supported"][0])
                np.testing.assert_array_equal(masks[c][0], masks["supported"][0])
                # The source frames must be exactly the same mask across geometry.
                if name != GEOMETRIES[0]:
                    ref_case = root / block / GEOMETRIES[0]
                    ref_masks = _load_masks(ref_case / c)
                    np.testing.assert_array_equal(masks[c], ref_masks)
            if target_image_ref is None:
                target_image_ref = images["supported"][0].copy()
            else:
                np.testing.assert_array_equal(images["supported"][0], target_image_ref)
            if unsupported_ref is None:
                unsupported_ref = images["unsupported"].copy()
            else:
                np.testing.assert_array_equal(images["unsupported"], unsupported_ref)
            # Clean and occluded depth are valid.
            for c, arr in occ.items():
                assert arr.shape == depth.shape
                assert np.isfinite(arr).all() and (arr > .05).all() and (arr < 20).all()
            if name in ("object", "object_large"):
                assert obj_region.any()
                np.testing.assert_array_equal(obj[0], obj_region)
                visible = 0
                for i in range(1, v):
                    if (obj[i] & ~masks["supported"][i]).any():
                        visible += 1
                    assert not (dilate_mask(obj[i], 2) & ~masks["unsupported"][i]).any(), \
                        f"{case}: object leaks around balloon in unsupported frame {i}"
                    assert not (dilate_mask(obj[i], 2) & masks["sham"][i]).any(), \
                        f"{case}: sham balloon overlaps object frame {i}"
                assert visible >= 6, f"{case}: only {visible} source frames expose the object"
                # Physical Z-buffer order: the balloon is in front of the object
                # in unsupported, and the object is at its clean depth in the
                # other two conditions.
                assert (occ["unsupported"][obj] < depth[obj] - 1e-4).all(), \
                    f"{case}: unsupported depth does not occlude object"
                source = np.zeros_like(obj, bool)
                source[1:] = obj[1:]
                for c in ("supported", "sham"):
                    err = np.abs(occ[c][source] - depth[source])
                    assert err.max(initial=0.0) <= 1e-3, \
                        f"{case}/{c}: object depth displaced ({err.max():.4f})"
                assert not (dilate_mask(obj_region, 2) & ~masks["unsupported"][0]).any(), \
                    f"{case}: target balloon does not cover object"
            else:
                assert not obj.any() and not obj_region.any()
            # Sham matches unsupported occlusion area in every frame.
            for i in range(v):
                au = int(masks["unsupported"][i].sum())
                ash = int(masks["sham"][i].sum())
                assert au > 0
                assert abs(ash - au) / au <= SHAM_AREA_TOL, \
                    f"{case}: sham area mismatch frame {i}: {ash} vs {au}"
            # The common region is recoverable in supported/sham and not in
            # unsupported for the actual object geometries.
            pts = np.where(region)
            for c in ("supported", "sham"):
                seen = observed_from_sources_points(depth, E, K, masks[c], pts)
                assert seen.all(), f"{case}/{c}: target region not fully recoverable"
            if name in ("object", "object_large"):
                # The common region is the union of both object geometries; a
                # geometry's own object surface is its object_region subset.
                # Background-only pixels in the union are not object evidence.
                opt = np.where(region & obj_region)
                seen = observed_from_sources_points(depth, E, K, masks["unsupported"], opt)
                assert not seen.any(), f"{case}: object surface remains observable in unsupported"
            span = _span(E)
            assert span > .5, f"{case}: camera does not move"
            reports.append(dict(case=f"{block}/{name}", frames=v,
                                target_pixels=int(region.sum()),
                                control_pixels=int(control.sum()),
                                object_visible_source_frames=int(
                                    sum((obj[i] & ~masks["supported"][i]).any()
                                        for i in range(1, v))),
                                sham_area_max_rel_diff=float(max(
                                    abs(int(masks["sham"][i].sum()) -
                                        int(masks["unsupported"][i].sum())) /
                                    max(1, int(masks["unsupported"][i].sum()))
                                    for i in range(v))),
                                camera_span_m=span))
    return dict(passed=True, version=6, n_cases=len(reports), rows=reports)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, required=True)
    a = p.parse_args()
    result = validate_balloon(a.suite)
    (a.suite / "persisted_validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
