"""Export the frozen Bonn v2 / TUM v1 inputs for external pose baselines.

The export is intentionally lossless and order-preserving:

- Bonn RGB is the already-undistorted frame from ``bonn_io.read_rgb`` (the same pixels
  OCCAM uses); the original distorted PNG is never exposed to a baseline.
- TUM RGB is copied byte-for-byte from ``frames_v1`` (``tum_io.read_rgb`` only performs
  BGR->RGB; copying the PNG preserves the same pixels).
- Images are named ``000000.png`` ... in manifest order.  The original frame id,
  timestamp and signed adjacent delta are kept in ``input.json``; GT is written to a
  separate ``gt.npz`` and never enters a method process.

Run on a compute node with the Bonn mirror / job-private TUM sshfs root:
  python training/eval/baselines/export_inputs.py --datasets bonn,tum \
      --bonn-root /path/to/OCCAM/bonn \
      --tum-root /path/to/OCCAM/tum_rgbd/derived/frames_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (REPO, SHARED_ROOT, canonical_json, content_hash, digest_json,
                    load_bonn_cache, read_json, sanitize_id, sha256_file,
                    write_json_atomic)

BONN_MANIFEST = os.path.join(REPO, "training", "eval", "bonn", "windows_v2.json")
TUM_MANIFEST = os.path.join(REPO, "training", "eval", "tum", "manifest_v1.json")


def _write_png(path: str, rgb: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(path, format="PNG")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tum_imports():
    sys.path.insert(0, os.path.join(REPO, "training", "eval", "tum"))
    import tum_io  # noqa: WPS433
    import selection as tum_selection  # noqa: WPS433
    return tum_io, tum_selection


def _bonn_imports():
    sys.path.insert(0, os.path.join(REPO, "training", "eval", "bonn"))
    import bonn_io  # noqa: WPS433
    return bonn_io


def _bonn_records(root: str, tiers: list[str], limit: int | None) -> tuple[list[dict], dict]:
    bonn_io = _bonn_imports()

    man = read_json(BONN_MANIFEST)
    man_sha = sha256_file(BONN_MANIFEST)
    records = []
    selected = []
    for v in man["videos"]:
        for tier in tiers:
            t = v["tiers"][tier]
            if not t.get("available"):
                continue
            if limit is not None and len(selected) >= limit:
                break
            selected.append((v, tier, t))
        if limit is not None and len(selected) >= limit:
            break
    for v, tier, t in selected:
        cache_path = os.path.join(REPO, v["cache"]["path"])
        cache = load_bonn_cache(cache_path, v["cache"]["hash"])
        pos = [int(p) for p in t["positions"]]
        frames = [int(x) for x in t["frames"]]
        ts = [float(x) for x in t["ts"]]
        rgbs = [str(x) for x in t["rgb"]]
        if [int(cache["frames"][p]) for p in pos] != frames:
            raise ValueError(f"{v['seq']} n{tier}: cache frames != manifest")
        if [str(cache["rgb"][p]) for p in pos] != rgbs:
            raise ValueError(f"{v['seq']} n{tier}: cache rgb != manifest")
        T = np.asarray(cache["T_gt_cam"])[pos]
        if not np.isfinite(T).all():
            raise ValueError(f"{v['seq']} n{tier}: non-finite GT")
        sample_id = f"bonn/{tier}/{v['seq']}"
        sid = sanitize_id(sample_id)
        sdir = os.path.join("samples", sid)
        frame_docs = []
        for i, (fid, stamp, rel, p) in enumerate(zip(frames, ts, rgbs, pos)):
            fr = bonn_io.Frame(stamp, os.path.join(root, rel), "", T[i])
            rgb = bonn_io.read_rgb(fr)
            name = f"{i:06d}.png"
            _write_png(os.path.join(sdir, "images", name), rgb)
            img_path = os.path.join(sdir, "images", name)
            frame_docs.append(dict(input_index=i, frame_id=fid, timestamp=stamp,
                                   rgb=os.path.join("images", name),
                                   sha256=sha256_file(img_path)))
        gt_path = os.path.join(sdir, "gt.npz")
        os.makedirs(os.path.dirname(gt_path), exist_ok=True)
        np.savez_compressed(gt_path, T_gt_cam=T.astype(np.float64),
                            frame_ids=np.asarray(frames, np.int64),
                            timestamps=np.asarray(ts, np.float64),
                            dataset=np.array("bonn"), seq=np.array(v["seq"]),
                            tier=np.array(int(tier)), is_static_ref=np.array(v["group"] == "static"))
        source = dict(
            dataset="bonn", protocol=man.get("protocol"), tier=int(tier),
            selection_digest=man.get("selection_digest"), mask_version=man.get("mask_version"),
            manifest="training/eval/bonn/windows_v2.json", manifest_sha256=man_sha,
            cache_key=v["cache"]["key"], cache_hash=v["cache"]["hash"],
            cache_path=v["cache"]["path"], group=v["group"], is_static_ref=v["group"] == "static",
            seq=v["seq"], gt_source="frozen v2 cache T_gt_cam",
            undistorted=True,
        )
        input_doc = dict(version="pose_baselines_input_v1", sample_id=sample_id, dataset="bonn",
                         tier=int(tier), seq=v["seq"], group=v["group"],
                         is_static_ref=v["group"] == "static", n_frames=len(frames),
                         frames=frame_docs, adjacent_dt_s=np.diff(np.asarray(ts)).tolist(),
                         source=source)
        write_json_atomic(os.path.join(sdir, "input.json"), input_doc)
        rec = dict(sample_id=sample_id, sid=sid, dataset="bonn", tier=int(tier),
                   seq=v["seq"], group=v["group"], n_frames=len(frames),
                   frames=frames, timestamps=ts, rgb_sha256=[d["sha256"] for d in frame_docs],
                   gt_sha256=sha256_file(gt_path), source=source,
                   input_dir=sdir)
        records.append(rec)
    meta = dict(dataset="bonn", manifest="training/eval/bonn/windows_v2.json",
                manifest_sha256=man_sha, protocol=man.get("protocol"),
                selection_digest=man.get("selection_digest"), mask_version=man.get("mask_version"))
    return records, meta


def _tum_records(root: str, tiers: list[str], limit: int | None) -> tuple[list[dict], dict]:
    tum_io, tum_selection = _tum_imports()
    man = read_json(TUM_MANIFEST)
    man_sha = sha256_file(TUM_MANIFEST)
    seq_docs = {d["seq"]: d for d in man.get("sequences", [])}
    records = []
    samples = man["samples"]
    if limit is not None:
        samples = samples[:limit]
    seqs = {}
    for s in samples:
        if s["seq"] not in seqs:
            seq = tum_io.load_sequence(s["seq"], root)
            want = seq_docs.get(s["seq"], {}).get("lib_sha256")
            got = tum_selection.lib_sha256(seq)
            if want and got != want:
                raise ValueError(f"{s['seq']}: frames_v1 lib hash {got} != manifest {want}")
            if not np.array_equal(seq["idx"], np.arange(seq["n"])):
                raise ValueError(f"{s['seq']}: frames.tsv idx is not 0..N-1")
            seqs[s["seq"]] = seq
        seq = seqs[s["seq"]]
        pos = [int(f) for f in s["frames"]]
        ts = [float(x) for x in s["ts"]]
        if len(pos) != man["selection"]["n_frames"]:
            raise ValueError(f"{s['sample_id']}: n_frames != manifest selection")
        if len(set(pos)) != len(pos):
            raise ValueError(f"{s['sample_id']}: duplicate frame ids")
        dt_manifest = np.asarray(s.get("adjacent_dt", np.diff(ts)), dtype=np.float64)
        if dt_manifest.shape != (len(ts) - 1,) or np.max(np.abs(np.diff(ts) - dt_manifest)) > 2e-3:
            raise ValueError(f"{s['sample_id']}: timestamps differ from manifest adjacent_dt")
        T = seq["T"][pos]
        if not np.isfinite(T).all():
            raise ValueError(f"{s['sample_id']}: non-finite GT")
        sample_id = f"tum/{s['sample_id']}"
        sid = sanitize_id(sample_id)
        sdir = os.path.join("samples", sid)
        frame_docs = []
        for i, (fid, stamp, rel) in enumerate(zip(pos, ts, s["rgb"])):
            src = os.path.join(seq["dir"], rel)
            if not os.path.exists(src):
                raise FileNotFoundError(src)
            name = f"{i:06d}.png"
            dst = os.path.join(sdir, "images", name)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            frame_docs.append(dict(input_index=i, frame_id=fid, timestamp=stamp,
                                   rgb=os.path.join("images", name),
                                   sha256=sha256_file(dst)))
        gt_path = os.path.join(sdir, "gt.npz")
        os.makedirs(os.path.dirname(gt_path), exist_ok=True)
        is_static = s["seq"] in tum_io.STATIC_REF
        np.savez_compressed(gt_path, T_gt_cam=T.astype(np.float64),
                            frame_ids=np.asarray(pos, np.int64),
                            timestamps=np.asarray(ts, np.float64),
                            dataset=np.array("tum"), seq=np.array(s["seq"]),
                            tier=np.array(24), is_static_ref=np.array(is_static))
        source = dict(
            dataset="tum", protocol=man.get("protocol"), tier=24,
            selection_digest=man.get("selection_digest"),
            manifest="training/eval/tum/manifest_v1.json", manifest_sha256=man_sha,
            frames_library=man.get("frames_library"), seq_lib_sha256=seq_docs.get(s["seq"], {}).get("lib_sha256"),
            group="static" if is_static else "dynamic", is_static_ref=is_static,
            seq=s["seq"], category=tum_io.CATEGORY.get(s["seq"]),
            gt_source="frames_v1 frames.tsv T (camera-to-world)",
            undistorted="official frames_v1",
        )
        input_doc = dict(version="pose_baselines_input_v1", sample_id=sample_id, dataset="tum",
                         tier=24, seq=s["seq"], group=source["group"],
                         is_static_ref=is_static, n_frames=len(pos), frames=frame_docs,
                         adjacent_dt_s=np.diff(np.asarray(ts)).tolist(), source=source)
        write_json_atomic(os.path.join(sdir, "input.json"), input_doc)
        rec = dict(sample_id=sample_id, sid=sid, dataset="tum", tier=24,
                   seq=s["seq"], group=source["group"], n_frames=len(pos),
                   frames=pos, timestamps=ts,
                   rgb_sha256=[d["sha256"] for d in frame_docs],
                   gt_sha256=sha256_file(gt_path), source=source, input_dir=sdir)
        records.append(rec)
    meta = dict(dataset="tum", manifest="training/eval/tum/manifest_v1.json",
                manifest_sha256=man_sha, protocol=man.get("protocol"),
                selection_digest=man.get("selection_digest"),
                frames_library=man.get("frames_library"))
    return records, meta


def _check_sample(rec: dict, base: str) -> list[str]:
    errs = []
    sdir = os.path.join(base, rec["input_dir"])
    inp = read_json(os.path.join(sdir, "input.json"))
    if any("T_gt_cam" in f for f in inp["frames"]) or "gt" in inp:
        errs.append(f"{rec['sample_id']}: GT leaked into input.json")
    if len(inp["frames"]) != rec["n_frames"]:
        errs.append(f"{rec['sample_id']}: frame count mismatch")
    for d, want in zip(inp["frames"], rec["rgb_sha256"]):
        p = os.path.join(sdir, d["rgb"])
        if not os.path.exists(p):
            errs.append(f"{rec['sample_id']}: missing {p}")
        elif sha256_file(p) != want:
            errs.append(f"{rec['sample_id']}: sha mismatch {p}")
    gp = os.path.join(sdir, "gt.npz")
    if not os.path.exists(gp):
        errs.append(f"{rec['sample_id']}: missing gt.npz")
    elif sha256_file(gp) != rec["gt_sha256"]:
        errs.append(f"{rec['sample_id']}: gt hash mismatch")
    else:
        z = np.load(gp)
        if z["T_gt_cam"].shape != (rec["n_frames"], 4, 4):
            errs.append(f"{rec['sample_id']}: GT shape")
        if not np.array_equal(z["frame_ids"], np.asarray(rec["frames"])):
            errs.append(f"{rec['sample_id']}: GT frame order")
    return errs


def cmd_export(args) -> dict:
    out_abs = os.path.abspath(args.out)
    staging = os.path.join(out_abs, "_staging")
    if os.path.exists(staging):
        if not args.overwrite:
            raise SystemExit(f"{staging} exists; use --overwrite")
        shutil.rmtree(staging)
    os.makedirs(staging, exist_ok=True)
    os.chdir(staging)
    records = []
    metas = {}
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    tiers = [x.strip() for x in args.tiers.split(",") if x.strip()]
    for ds in datasets:
        if ds == "bonn":
            if not args.bonn_root:
                raise SystemExit("--bonn-root required for bonn")
            recs, meta = _bonn_records(args.bonn_root, tiers, args.limit)
        elif ds == "tum":
            if not args.tum_root:
                raise SystemExit("--tum-root required for tum")
            recs, meta = _tum_records(args.tum_root, ["24"], args.limit)
        else:
            raise SystemExit(f"unknown dataset {ds}")
        records.extend(recs)
        metas[ds] = meta
    # `input_dir` is an export convenience, not input content: exclude it from the
    # content digest so the same pixels/order produce the same digest at another root.
    digest_samples = [{k: v for k, v in r.items() if k != "input_dir"} for r in records]
    payload = dict(version="pose_baselines_input_v1", datasets=datasets, tiers=tiers,
                   sources=metas, samples=digest_samples)
    digest = digest_json(payload)
    payload["input_digest"] = digest
    manifest = dict(payload, n_samples=len(records),
                    counts={ds: sum(r["dataset"] == ds for r in records) for ds in datasets})
    manifest["samples"] = records
    write_json_atomic(os.path.join(staging, "input_manifest.json"), manifest)
    with open(os.path.join(staging, "input_digest.txt"), "w") as f:
        f.write(digest + "\n")
    target = os.path.join(out_abs, digest)
    os.chdir(out_abs)
    if os.path.exists(target) and os.path.isdir(os.path.join(target, "samples")):
        shutil.rmtree(staging)
        print(f"[export] existing {target}")
    else:
        if os.path.exists(target):
            shutil.rmtree(target)
        os.replace(staging, target)
        print(f"[export] {len(records)} samples -> {target}")
    return manifest


def cmd_check(args) -> int:
    path = os.path.join(args.out, args.digest)
    man = read_json(os.path.join(path, "input_manifest.json"))
    if man["input_digest"] != args.digest:
        print(f"[check] digest mismatch in manifest")
        return 1
    errs = []
    for rec in man["samples"]:
        errs.extend(_check_sample(rec, path))
    print(f"[check] samples={len(man['samples'])} errors={len(errs)}")
    for e in errs[:20]:
        print("  " + e)
    return 1 if errs else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--out", default=SHARED_ROOT)
    ex.add_argument("--datasets", default="bonn,tum")
    ex.add_argument("--tiers", default="10,16,24")
    ex.add_argument("--bonn-root", default=os.environ.get("OCCAM_BONN_ROOT"))
    ex.add_argument("--tum-root", default=os.environ.get("OCCAM_TUM_ROOT"))
    ex.add_argument("--limit", type=int, default=None)
    ex.add_argument("--overwrite", action="store_true")
    ck = sub.add_parser("check")
    ck.add_argument("--out", default=SHARED_ROOT)
    ck.add_argument("--digest", required=True)
    args = ap.parse_args()
    if args.cmd == "export":
        cmd_export(args)
        return 0
    return cmd_check(args)


if __name__ == "__main__":
    raise SystemExit(main())
