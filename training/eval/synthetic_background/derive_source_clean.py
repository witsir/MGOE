"""Derive the source-clean supported condition from a rendered v2 suite.

This is a deterministic data transformation, not a re-render.  For every case:

* the supported target frame (index 0) is unchanged;
* every supported source frame uses the corresponding v1 clean RGB, with an
  all-zero exclusion mask and clean GT depth in ``occluded_depth_supported``;
* clean / unsupported / sham inputs, GT geometry, cameras, object masks and the
  already-corrected union target/control regions are copied unchanged.

The output suite has its own manifest and protocol identity.  It records the
parent suite/manifest digest and deliberately keeps the parent scoring region
instead of re-running the source-visibility filter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from protocol import GEOMETRIES  # noqa: E402

CONDITIONS = ("clean", "supported", "unsupported", "sham")
NEW_VERSION = 7
NEW_PROTOCOL = "synthetic_background_balloon_v2_source_clean"
TARGET_INDEX = 0
SOURCE_FILES = ("derive_source_clean.py", "protocol.py", "validate_source_clean.py")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _save_mask(path, mask):
    Image.fromarray((np.asarray(mask, bool).astype(np.uint8) * 255)).save(path)


def _check_order(manifest):
    order = list(manifest["inference_frame_order"])
    if sorted(order) != list(range(len(order))):
        raise ValueError("inference frame order is not a permutation")
    if order[0] != manifest["chronological_target_frame"]:
        raise ValueError("target frame is not first in inference order")
    return order


def _preview_row(case, order):
    clean = _images(case / "clean")
    supported = _images(case / "supported")
    unsupported = _images(case / "unsupported")
    sham = _images(case / "sham")
    with np.load(case / "gt.npz") as z:
        object_mask = np.asarray(z["object_mask"], bool)
    # Pick the source view that exposes the most object pixels.  The same
    # source index is used for all conditions so the columns are comparable.
    counts = [int(object_mask[i].sum()) for i in range(1, len(order))]
    best = 1 + int(np.argmax(counts)) if counts else 1
    return (
        ("clean target", clean[0]),
        ("supported target", supported[0]),
        ("supported source", supported[best]),
        ("unsupported source", unsupported[best]),
        ("sham source", sham[best]),
    )


def make_preview(case, order):
    """Preview with the new supported source; never copy the parent preview."""
    columns = _preview_row(case, order)
    tile = 224
    gallery = Image.new("RGB", (tile * len(columns), tile + 24), "white")
    draw = ImageDraw.Draw(gallery)
    for j, (label, rgb) in enumerate(columns):
        gallery.paste(Image.fromarray(rgb).resize((tile, tile)), (j * tile, 24))
        draw.text((j * tile + 4, 5), f"{case.name} | {label}", fill="black")
    gallery.save(case / "preview.png")


def make_block_preview(block, order):
    """Regenerate the block-level gallery (the parent one is stale)."""
    rows = [_preview_row(block / geom, order) for geom in GEOMETRIES]
    tile = 224
    gallery = Image.new("RGB", (tile * len(rows[0]), (tile + 24) * len(rows)), "white")
    draw = ImageDraw.Draw(gallery)
    for i, row in enumerate(rows):
        for j, (label, rgb) in enumerate(row):
            gallery.paste(Image.fromarray(rgb).resize((tile, tile)),
                          (j * tile, i * (tile + 24) + 24))
            draw.text((j * tile + 4, i * (tile + 24) + 5),
                      f"{GEOMETRIES[i]} | {label}", fill="black")
    gallery.save(block / "preview.png")


def regenerate_previews(root, order):
    root = Path(root)
    for block in sorted({str(Path(r["case"]).parent) for r in
                         json.loads((root / "manifest.json").read_text())["rows"]}):
        for geom in GEOMETRIES:
            make_preview(root / block / geom, order)
        make_block_preview(root / block, order)


def derive_case(case, order):
    case = Path(case)
    clean_images = _images(case / "clean")
    clean_masks = _masks(case / "clean")
    supported_images = _images(case / "supported")
    supported_masks = _masks(case / "supported")
    if not (len(clean_images) == len(clean_masks) == len(supported_images) ==
            len(supported_masks) == len(order)):
        raise ValueError(f"{case}: inconsistent frame counts")
    if clean_masks.any():
        raise ValueError(f"{case}: clean masks are not empty")
    if not supported_masks[TARGET_INDEX].any():
        raise ValueError(f"{case}: supported target has no balloon mask")

    target_image = supported_images[TARGET_INDEX].copy()
    target_mask = supported_masks[TARGET_INDEX].copy()
    for i in range(len(order)):
        if i == TARGET_INDEX:
            continue
        Image.fromarray(clean_images[i]).save(
            case / "supported" / "images" / f"{i:03d}.png")
        _save_mask(case / "supported" / "masks" / f"{i:03d}.png",
                   np.zeros_like(clean_masks[i]))
        Image.fromarray(clean_images[i]).save(
            case / "raw" / "supported" / "images" / f"{i:03d}.png")
        _save_mask(case / "raw" / "supported" / "segmentation" / f"{i:03d}.png",
                   np.zeros_like(clean_masks[i]))

    with np.load(case / "gt.npz") as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}
    old_occ = arrays["occluded_depth_supported"].copy()
    occ = old_occ.copy()
    occ[TARGET_INDEX] = old_occ[TARGET_INDEX]
    occ[1:] = arrays["depth"][1:]
    arrays["occluded_depth_supported"] = occ
    np.savez_compressed(case / "gt.npz", **arrays)
    make_preview(case, order)

    # Local invariants; the full disk validator repeats them for every case.
    new_images = _images(case / "supported")
    new_masks = _masks(case / "supported")
    if not np.array_equal(new_images[TARGET_INDEX], target_image):
        raise ValueError(f"{case}: target image changed")
    if not np.array_equal(new_masks[TARGET_INDEX], target_mask):
        raise ValueError(f"{case}: target mask changed")
    if not np.array_equal(new_images[1:], clean_images[1:]):
        raise ValueError(f"{case}: supported sources differ from clean")
    if new_masks[1:].any():
        raise ValueError(f"{case}: supported sources still have masks")
    if not np.array_equal(occ[TARGET_INDEX], old_occ[TARGET_INDEX]):
        raise ValueError(f"{case}: target occluded depth changed")
    if not np.array_equal(occ[1:], arrays["depth"][1:]):
        raise ValueError(f"{case}: source occluded depth is not clean depth")
    return dict(case=str(case.relative_to(case.parents[1])),
                frames=len(order), target_mask_pixels=int(target_mask.sum()))


def derive_suite(parent, out, overwrite=False):
    parent = Path(parent).resolve()
    out = Path(out).resolve()
    parent_manifest = json.loads((parent / "manifest.json").read_text())
    if parent_manifest.get("version") != 6:
        raise ValueError(f"parent must be v2 version 6, got {parent_manifest.get('version')}")
    if parent_manifest.get("protocol") != "synthetic_background_balloon_v2":
        raise ValueError(f"unexpected parent protocol: {parent_manifest.get('protocol')}")
    order = _check_order(parent_manifest)
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} exists; pass --overwrite to replace it")
        marker = out / "manifest.json"
        if not marker.exists() or json.loads(marker.read_text()).get("protocol") != NEW_PROTOCOL:
            raise ValueError(f"refusing to overwrite non-source-clean directory {out}")
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(parent, out)
    parent_manifest_sha = sha256(parent / "manifest.json")

    cases = sorted({row["case"] for row in parent_manifest["rows"]})
    rows = [derive_case(out / case, order) for case in cases]
    regenerate_previews(out, order)
    blocks = sorted({str(Path(case).parent) for case in cases})
    for block in blocks:
        path = out / block / "validation.json"
        info = json.loads(path.read_text())
        info["source_clean"] = dict(
            protocol=NEW_PROTOCOL,
            parent_suite=str(parent),
            parent_manifest_sha256=parent_manifest_sha,
            supported="target frame unchanged; source frames use v1 clean RGB, "
                      "zero exclusion masks and clean GT depth",
            scoring_region="inherited unchanged from parent",
        )
        path.write_text(json.dumps(info, indent=2))

    manifest = dict(parent_manifest)
    manifest.update(
        version=NEW_VERSION,
        protocol=NEW_PROTOCOL,
        parent_suite=str(parent),
        parent_protocol=parent_manifest.get("protocol"),
        parent_manifest_sha256=parent_manifest_sha,
        parent_source_sha256=parent_manifest.get("source_sha256"),
        source_sha256={name: sha256(HERE / name) for name in SOURCE_FILES
                       if (HERE / name).exists()},
        derivation=dict(
            script="derive_source_clean.py",
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            parent_suite=str(parent),
            parent_manifest_sha256=parent_manifest_sha,
            file_mode="copy (unchanged files byte-identical to parent)",
            re_rendered=False,
            re_inferred=False,
            re_filtered_target_region=False,
        ),
        conditions={**parent_manifest["conditions"],
                    "supported": "target frame unchanged (balloon-occluded); "
                                 "source frames use the v1 clean RGB with all-zero "
                                 "exclusion masks and clean GT depth (no balloon in source)"},
        occluded_depth="target frame rendered with the balloon; supported source "
                       "frames use clean GT depth; unsupported/sham source frames "
                       "use rendered balloon depth",
        target_region_inherited_from_parent=True,
        scoring_region=("inherited unchanged from the corrected union-region v2: "
                        "target-frame object|object_large union filtered by "
                        "supported+sham source visibility"),
        condition_semantics=dict(
            clean="no balloon in target or source",
            supported="target balloon-occluded; source clean, zero masks",
            unsupported="target and source balloon-occluded; no source object surface",
            sham="target balloon-occluded; source balloon at an area-matched unrelated region",
        ),
        validation=dict(file="persisted_validation.json", passed=None),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    from validate_source_clean import validate_source_clean
    report = validate_source_clean(out, parent)
    (out / "persisted_validation.json").write_text(json.dumps(report, indent=2))
    manifest["validation"] = dict(
        file="persisted_validation.json", passed=True,
        n_cases=report["n_cases"],
        sha256=sha256(out / "persisted_validation.json"),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(out=str(out), version=NEW_VERSION, protocol=NEW_PROTOCOL,
                          cases=len(rows), blocks=len(blocks),
                          parent_manifest_sha256=parent_manifest_sha), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parent", type=Path, default=None,
                   help="existing indoor_balloon_v2 suite (version 6)")
    p.add_argument("--out", type=Path, required=True,
                   help="new source-clean suite directory")
    p.add_argument("--overwrite", action="store_true",
                   help="replace an existing source-clean suite")
    p.add_argument("--previews-only", action="store_true",
                   help="only regenerate per-case and block previews")
    a = p.parse_args()
    if a.previews_only:
        manifest = json.loads((a.out / "manifest.json").read_text())
        regenerate_previews(a.out, _check_order(manifest))
        print(f"previews regenerated in {a.out}")
        return
    if a.parent is None:
        raise SystemExit("--parent is required unless --previews-only is used")
    derive_suite(a.parent, a.out, a.overwrite)


if __name__ == "__main__":
    main()
