"""Persisted validation for the v2 source-clean supported condition.

The physical balloon checks are inherited from ``validate_balloon``.  This
validator additionally proves that the derivation changed only the supported
source frames:

* supported target image/mask/occluded depth are byte-identical to the parent;
* supported source RGB equals the clean source RGB;
* supported source masks are empty and source occluded depth is clean GT depth;
* clean / unsupported / sham inputs and all GT geometry/scoring regions are
  unchanged from the parent;
* the frozen target/control region is still observable in the new supported
  source views.

Old v6 suites are deliberately not sent through this validator.
"""
from __future__ import annotations

import filecmp
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from protocol import observed_from_sources_points
from validate_balloon import validate_balloon

TARGET_INDEX = 0


def _images(folder):
    files = sorted((Path(folder) / "images").glob("*.png"))
    if not files:
        raise ValueError(f"no images in {folder}")
    return np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])


def _masks(folder):
    files = sorted((Path(folder) / "masks").glob("*.png"))
    if not files:
        raise ValueError(f"no masks in {folder}")
    return np.stack([np.asarray(Image.open(f)) > 0 for f in files])


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _same_file(a, b):
    return filecmp.cmp(a, b, shallow=False)


def _same_tree(a, b):
    a, b = Path(a), Path(b)
    files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    other = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    if files != other:
        raise AssertionError(f"tree file lists differ: {a} vs {b}")
    for rel in files:
        if not _same_file(a / rel, b / rel):
            raise AssertionError(f"file changed: {a / rel}")
    return len(files)


def _check_gt(new_case, parent_case):
    with np.load(new_case / "gt.npz") as z:
        new = {k: np.asarray(z[k]) for k in z.files}
    with np.load(parent_case / "gt.npz") as z:
        old = {k: np.asarray(z[k]) for k in z.files}
    if new.keys() != old.keys():
        raise AssertionError(f"{new_case}: gt.npz keys differ from parent")
    for key in ("depth", "K", "extrinsics", "target_region", "control_region",
                "object_region", "object_mask", "balloon_radius_m",
                "inference_frame_order"):
        np.testing.assert_array_equal(new[key], old[key],
                                      err_msg=f"{new_case}: {key} changed")
    np.testing.assert_array_equal(new["occluded_depth_supported"][TARGET_INDEX],
                                  old["occluded_depth_supported"][TARGET_INDEX],
                                  err_msg=f"{new_case}: target occluded depth changed")
    if new["occluded_depth_supported"].shape != old["occluded_depth_supported"].shape:
        raise AssertionError(f"{new_case}: supported depth shape changed")
    np.testing.assert_array_equal(new["occluded_depth_supported"][1:],
                                  new["depth"][1:],
                                  err_msg=f"{new_case}: source occluded depth is not clean depth")
    for key in ("occluded_depth_unsupported", "occluded_depth_sham"):
        np.testing.assert_array_equal(new[key], old[key],
                                      err_msg=f"{new_case}: {key} changed")
    return new


def _check_case(new_case, parent_case):
    new_case, parent_case = Path(new_case), Path(parent_case)
    new_images = _images(new_case / "supported")
    new_masks = _masks(new_case / "supported")
    clean_images = _images(new_case / "clean")
    clean_masks = _masks(new_case / "clean")
    old_images = _images(parent_case / "supported")
    old_masks = _masks(parent_case / "supported")
    n = len(new_images)
    if not (len(new_masks) == len(clean_images) == len(clean_masks) ==
            len(old_images) == len(old_masks) == n):
        raise AssertionError(f"{new_case}: inconsistent frame counts")
    if clean_masks.any():
        raise AssertionError(f"{new_case}: clean masks are not empty")
    np.testing.assert_array_equal(new_images[TARGET_INDEX], old_images[TARGET_INDEX],
                                  err_msg=f"{new_case}: supported target RGB changed")
    np.testing.assert_array_equal(new_masks[TARGET_INDEX], old_masks[TARGET_INDEX],
                                  err_msg=f"{new_case}: supported target mask changed")
    np.testing.assert_array_equal(new_images[1:], clean_images[1:],
                                  err_msg=f"{new_case}: supported sources are not clean RGB")
    if new_masks[1:].any():
        raise AssertionError(f"{new_case}: supported source masks are not empty")
    # Raw inputs follow the same rule.
    np.testing.assert_array_equal(_images(new_case / "raw" / "supported")[1:],
                                  _images(new_case / "raw" / "clean")[1:],
                                  err_msg=f"{new_case}: raw supported sources are not clean raw")
    raw_seg = np.stack([np.asarray(Image.open(p)) > 0 for p in sorted(
        (new_case / "raw" / "supported" / "segmentation").glob("*.png"))])
    if raw_seg[1:].any():
        raise AssertionError(f"{new_case}: raw supported source segmentation is not empty")
    if not _same_file(new_case / "raw" / "supported" / "images" / "000.png",
                      parent_case / "raw" / "supported" / "images" / "000.png"):
        raise AssertionError(f"{new_case}: raw supported target changed")
    if not _same_file(new_case / "raw" / "supported" / "segmentation" / "000.png",
                      parent_case / "raw" / "supported" / "segmentation" / "000.png"):
        raise AssertionError(f"{new_case}: raw supported target segmentation changed")

    gt = _check_gt(new_case, parent_case)
    pts = np.where(gt["target_region"])
    seen = observed_from_sources_points(gt["depth"], gt["extrinsics"], gt["K"],
                                        new_masks, pts)
    if not seen.all():
        raise AssertionError(f"{new_case}: frozen target region not observable in supported")
    return dict(case=str(new_case.relative_to(new_case.parents[1])),
                frames=n,
                target_pixels=int(gt["target_region"].sum()),
                target_mask_pixels=int(new_masks[TARGET_INDEX].sum()),
                frozen_region_observable=True)


def validate_source_clean(root, parent_root=None):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("version") != 7:
        raise ValueError(f"not a source-clean v7 manifest: version={manifest.get('version')}")
    if manifest.get("protocol") != "synthetic_background_balloon_v2_source_clean":
        raise ValueError(f"unexpected protocol: {manifest.get('protocol')}")
    parent = Path(parent_root or manifest["parent_suite"]).resolve()
    parent_manifest_sha = _sha256(parent / "manifest.json")
    if parent_manifest_sha != manifest.get("parent_manifest_sha256"):
        raise AssertionError("parent manifest digest does not match")
    parent_manifest = json.loads((parent / "manifest.json").read_text())
    if parent_manifest.get("version") != 6:
        raise AssertionError("parent is not v2 version 6")
    order = list(manifest["inference_frame_order"])
    if order != list(parent_manifest["inference_frame_order"]):
        raise AssertionError("inference frame order changed from parent")

    # Physical checks: three-geometry identity, per-frame coverage, sham area,
    # target coverage, Z-buffer, source visibility against GT depth.
    inherited = validate_balloon(root)

    reports = []
    cases = sorted({row["case"] for row in manifest["rows"]})
    for case in cases:
        new_case, parent_case = root / case, parent / case
        # Files that must be byte-identical to the parent.
        for rel in ("clean", "unsupported", "sham",
                    "raw/clean", "raw/unsupported", "raw/sham"):
            _same_tree(new_case / rel, parent_case / rel)
        if not _same_file(new_case / "target_region.png", parent_case / "target_region.png"):
            raise AssertionError(f"{case}: target_region.png changed")
        reports.append(_check_case(new_case, parent_case))
    return dict(
        passed=True,
        version=7,
        protocol=manifest["protocol"],
        parent_suite=str(parent),
        parent_manifest_sha256=parent_manifest_sha,
        n_cases=len(reports),
        target_region_inherited=True,
        inherited_physical_validation=dict(
            passed=inherited.get("passed"),
            n_cases=inherited.get("n_cases"),
            sham_area_max_rel_diff_max=max(
                (r["sham_area_max_rel_diff"] for r in inherited.get("rows", [])),
                default=None),
        ),
        rows=reports,
    )


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, required=True)
    p.add_argument("--parent", type=Path, default=None)
    a = p.parse_args()
    result = validate_source_clean(a.suite, a.parent)
    (a.suite / "persisted_validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
