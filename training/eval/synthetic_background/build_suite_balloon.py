"""Build and validate the synthetic-background v2 balloon suite.

One fresh Blender process per block (the BlenderProc persistent-data rule).
A suite receives manifest.json only after persisted validation passes.

  python build_suite_balloon.py --assets ASSETS --reference indoor_furnished_v1 \
      --out indoor_balloon_v2 --blender BLENDER_DIR --seeds 0 1 ... \
      --resolution 518 --samples 64 --frames 13 --jobs 4 --threads 5
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from validate import validate  # dispatches to validate_balloon for version >= 6

SOURCES = ("generate_balloon.py", "balloon.py", "protocol.py", "build_suite_balloon.py",
           "validate.py", "validate_balloon.py", "layout.py", "scene.py", "catalog.py",
           "audit_render.py")
GEOMETRIES = ("empty", "object", "object_large")


def render(block, args):
    seed, texture, baseline = block
    name = f"seed{seed:03d}_{texture}_{baseline}"
    log = args.out / "logs" / f"{name}.log"
    cmd = ["blenderproc", "run", "--custom-blender-path", str(args.blender),
           str(HERE / "generate_balloon.py"),
           "--assets", str(args.assets), "--reference", str(args.reference),
           "--out", str(args.out), "--block", str(seed), texture, baseline,
           "--resolution", str(args.resolution), "--samples", str(args.samples),
           "--frames", str(args.frames), "--device", args.device,
           "--threads", str(args.threads)]
    with open(log, "w") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    done = code == 0 and (args.out / name / "rows.json").exists()
    audits = audit_block(args.out / name, args) if done else {}
    ok = done and all(a["changed_fraction"] < 1e-3 for a in audits.values())
    if audits:
        (args.out / name / "audit.json").write_text(json.dumps(audits, indent=2))
    print(f"{name}: {'ok' if ok else f'FAILED (exit {code}, audit {audits}, see {log})'}",
          flush=True)
    return name, ok, audits


def audit_block(block, args):
    """A fresh Blender process hides category 2 and re-renders frame 0."""
    out = {}
    for geom in GEOMETRIES:
        blend = block / f"{geom}.blend"
        saved_path = block / geom / "clean" / "images" / "001.png"
        if not blend.exists() or not saved_path.exists():
            out[geom] = dict(changed_fraction=1.0, error="missing blend or clean frame")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            frame = Path(tmp) / "frame.png"
            subprocess.run([str(args.blender / "blender"), "--background", str(blend),
                            "--python", str(HERE / "audit_render.py"), "--", str(frame)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            again = np.asarray(Image.open(frame).convert("RGB"), np.int16)
        saved = np.asarray(Image.open(saved_path).convert("RGB"), np.int16)
        changed = np.abs(again - saved).max(-1) > 8
        out[geom] = dict(frame="clean/001.png", changed_fraction=float(changed.mean()),
                         mean_abs_diff=float(np.abs(again - saved).mean()))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blender", type=Path, required=True, help="Blender 4.2.1 directory")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--textures", nargs="+", choices=["textured", "low"],
                   default=["textured", "low"])
    p.add_argument("--baselines", nargs="+", choices=["narrow", "wide"],
                   default=["narrow", "wide"])
    p.add_argument("--resolution", type=int, default=518)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--frames", type=int, default=13)
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--threads", type=int, default=5)
    args = p.parse_args()
    if args.resolution != 518 or args.frames != 13:
        raise SystemExit("v2 reuses 518x518, 13-frame v1 references")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "logs").mkdir()
    blocks = [(s, t, b) for s in args.seeds for t in args.textures for b in args.baselines]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda block: render(block, args), blocks))
    failed = [name for name, ok, _ in results if not ok]
    if failed:
        sys.exit(f"{len(failed)} block(s) failed, no manifest written: {failed}")
    hashes = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
              for name in SOURCES}
    rows, audits, block_meta = [], {}, {}
    for name, _, audit in results:
        info = json.loads((args.out / name / "rows.json").read_text())
        if info["source_sha256"] != hashes:
            sys.exit(f"{name} was rendered by different source files")
        rows += info["rows"]
        audits[name] = audit
        block_meta[name] = json.loads((args.out / name / "validation.json").read_text())
    ref_manifest = json.loads((args.reference / "manifest.json").read_text())
    radii = [m["balloon_radius_m"] for m in block_meta.values()]
    orders = {tuple(m["inference_frame_order"]) for m in block_meta.values()}
    if len(orders) != 1:
        sys.exit(f"mixed inference frame orders: {orders}")
    order = list(next(iter(orders)))
    manifest = dict(
        version=6, protocol="synthetic_background_balloon_v2",
        role="mechanism_diagnostic_not_training", target_view=0,
        depth="camera_z_metres", extrinsics="OpenCV_camera_from_world",
        chronological_target_frame=order[0], inference_frame_order=order,
        pixel_centres="integer",
        lighting="fixed_area_lights_direct_only_object_and_balloon_shadows_disabled",
        blender=next(iter(block_meta.values()))["blender"],
        blenderproc="2.8.0", process_per_block=True,
        reference_suite=str(args.reference),
        reference_manifest_sha256=hashlib.sha256(
            (args.reference / "manifest.json").read_bytes()).hexdigest(),
        reference_layout="v1 validation.json layout reused verbatim",
        generation={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        rows=rows, source_sha256=hashes,
        asset_sources=ref_manifest.get("asset_sources", {}),
        carrier=dict(removed=True,
                     note="v2 has no CesiumMan or carried box; one procedural balloon only"),
        balloon=dict(
            category_id=2, body_radius_m=[float(min(radii)), float(max(radii))],
            geometry="joined UV sphere + small neck; opaque Principled BSDF",
            mask_source="rendered class segmentation (category 2), dilated by 2 px",
            mask_margin_pixels=2,
            shadows=False, indirect_diffuse=False, indirect_glossy=False,
            fixed_radius_per_sequence=True,
            trajectory="unsupported follows the object-mask centroid ray at D=R/sin(theta); "
                       "supported/sham are offset physical trajectories",
            collision_checked=True, z_buffer_checked=True),
        conditions=dict(
            clean="v1 static background, no balloon",
            supported="balloon covers the target frame, offset in source frames; "
                      "actual target object observations remain",
            unsupported="same balloon covers the target in every frame; "
                         "no target object surface is observable in any source",
            sham="target frame identical; balloon at an unrelated background region "
                 "with the same rendered exclusion-mask area (<=1%)"),
        target_region="union of the object and object_large target-frame masks "
                      "(the two do not always nest), filtered by "
                      "supported+sham source visibility for all three geometries",
        pixel_composition="object variants reuse the empty render outside the "
                          "dilated object projection; all conditions/geometries "
                          "share the target-frame render; exclusion masks are "
                          "mean-filled",
        occluded_depth="rendered depth with the actual balloon, per condition",
        sham_area_tolerance=0.01,
        audit=audits,
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    try:
        report = validate(args.out)
    except Exception:
        (args.out / "manifest.json").rename(args.out / "manifest.failed.json")
        raise
    (args.out / "persisted_validation.json").write_text(json.dumps(report, indent=2))
    links = "\n".join(
        f'<h2>{f.parent.name}</h2><img width="1344" src="{f.relative_to(args.out)}">'
        for f in sorted(args.out.glob("*/preview.png")))
    for f in sorted(args.out.glob("*/*/sequence.gif")):
        links += (f'<p><a href="{f.relative_to(args.out)}">'
                  f'{f.parent.parent.name} / {f.parent.name}: chronological preview</a> '
                  f'<a href="{(f.parent / "contact_sheet.jpg").relative_to(args.out)}">contact sheet</a></p>')
    (args.out / "index.html").write_text(
        '<meta charset="utf-8"><title>OCCAM balloon v2</title><h1>Synthetic background v2: '
        'single-balloon physical occlusion</h1><p>Each row: clean target, raw target with '
        'the actual balloon, model input target, then one source frame under supported / '
        'unsupported / sham. The balloon is the only synthetic foreground occluder.</p>' + links)
    print(f"VALIDATED: {len(rows)} cases/conditions -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
