"""Build the MGOE object-mask pose supplement to the external pose ledger.

The external raw ledger answers a same-input question: external methods and OCCAM
arms both see raw RGB.  This supplement answers a different, explicitly labelled
question: what does the paper main method (MGOE/FiLM, A2) score when it consumes the
object-mask condition on the same frozen 24-view samples?  It does not run inference,
re-score predictions, or modify the raw ledger rows.

Sources:
  Bonn: output/bonn/v2/results/n24/A2.json, modes.masked.pose (full 24 frames;
        modes.masked.pose_fixed10 is deliberately not used).
  TUM:  output/tum/masked_pose/v1/48fcf0ca39c2/f57c2ca286c5/A2/
        (same checkpoint and windows as output/tum/raw_pose/v1/.../A2).

The script verifies frame/sample identity against the shared external input manifest,
checks that the A2 raw modes exactly match the existing raw ledger rows, and checks
that the TUM masked per-sample results match their metrics.json.  Any mismatch aborts
the build instead of silently shrinking the common set.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "training" / "eval"))
sys.path.insert(0, str(REPO / "training" / "eval" / "tum"))

from cluster_stats import paired_stats  # noqa: E402
import tum_io  # noqa: E402
from common import SHARED_ROOT, read_json, sha256_file, write_json_atomic  # noqa: E402

BONN_RESULT = REPO / "output" / "bonn" / "v2" / "results" / "n24" / "A2.json"
BONN_MANIFEST = REPO / "training" / "eval" / "bonn" / "windows_v2.json"
TUM_MASK_ROOT = (REPO / "output" / "tum" / "masked_pose" / "v1" /
                 "48fcf0ca39c2" / "f57c2ca286c5")
TUM_RAW_RESULT = (REPO / "output" / "tum" / "raw_pose" / "v1" /
                  "48fcf0ca39c2" / "A2" / "results.json")
TUM_MANIFEST = REPO / "training" / "eval" / "tum" / "manifest_v1.json"
RAW_LEDGER = REPO / "docs" / "evaluation" / "pose-baselines-evidence.json"
RAW_MD = REPO / "docs" / "evaluation" / "external-raw-pose-results.md"
OUT_JSON = REPO / "docs" / "evaluation" / "pose-baselines-masked-evidence.json"
OUT_MD = REPO / "docs" / "evaluation" / "external-object-mask-pose-results.md"
OUT_DETAILS = REPO / "docs" / "evaluation" / "external-object-mask-pose-details.md"
RAW_MARK_BEGIN = "<!-- external-object-mask:begin -->"
RAW_MARK_END = "<!-- external-object-mask:end -->"

METRICS = ("ate_m", "rpe_t_m", "rpe_r_deg")
FILL_RGB = [0.485, 0.456, 0.406]
TOL = 1e-12
EXT_ORDER = ("more_fa", "easi3r_dust3r", "monst3r_go")
EXT_MODE = {"more_fa": "前馈", "easi3r_dust3r": "GO", "monst3r_go": "GO"}


def _median(xs):
    xs = [float(x) for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else None


def _mean(xs):
    xs = [float(x) for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else None


def _summary(per, units, prefix):
    out = {}
    for m in METRICS:
        vals = [per[u][prefix][m] for u in units if u in per]
        out[m] = dict(median=_median(vals), mean=_mean(vals), n=len(vals))
    return out


def _seq_equal(per, units, prefix):
    by_seq = defaultdict(list)
    for u in units:
        by_seq[u.split("#")[0]].append(per[u][prefix])
    out = {}
    for m in METRICS:
        meds = []
        for rows in by_seq.values():
            med = _median([r[m] for r in rows])
            if med is not None:
                meds.append(med)
        out[m] = dict(median=_median(meds), mean=_mean(meds),
                      n_seqs=len(meds), n_units=len(units))
    return out


def _same_pose(a, b):
    return all(abs(float(a[m]) - float(b[m])) <= TOL for m in METRICS)


def _check(ok, failures, message):
    if not ok:
        failures.append(message)


def _git_file_sha256(rev, path):
    """SHA256 of a file at a git revision, or None if it cannot be read."""
    try:
        blob = subprocess.check_output(
            ["git", "-C", str(REPO), "show", f"{rev}:{path}"],
            stderr=subprocess.DEVNULL)
    except Exception:
        return None
    return hashlib.sha256(blob).hexdigest()


def load_bonn():
    doc = read_json(BONN_RESULT)
    meta = doc["meta"]
    per = {}
    raw_only = []
    for seq, v in doc["per_video"].items():
        modes = v["modes"]
        if int(v["n_frames"]) != 24:
            raise ValueError(f"{seq}: expected 24 frames, got {v['n_frames']}")
        if "masked" not in modes:
            # The two static references were only run in raw mode.  They are outside
            # the object-mask supplement (the requested Bonn population is the 20
            # dynamic videos); record them instead of silently dropping them.
            if v["group"] != "static" or "raw" not in modes:
                raise ValueError(f"{seq}: masked mode missing for a dynamic video")
            raw_only.append(seq)
            continue
        masked, raw = modes["masked"], modes["raw"]
        if masked["fixed10"]["n_frames"] != 10:
            raise ValueError(f"{seq}: fixed10 is not the 10-frame subset")
        per[seq] = dict(seq=seq, group=v["group"], frames=list(v["frames"]),
                        n_frames=int(v["n_frames"]), pose=masked["pose"],
                        raw_pose=raw["pose"], cache_key=v.get("cache_key"),
                        cache_hash=v.get("cache_hash"))
    return doc, meta, per, sorted(raw_only)


def load_tum():
    run = read_json(TUM_MASK_ROOT / "A2" / "run.json")
    results = read_json(TUM_MASK_ROOT / "A2" / "results.json")
    raw = read_json(TUM_RAW_RESULT)["per_sample"]
    per = {}
    for sid, pose in results["per_sample"].items():
        metrics = read_json(TUM_MASK_ROOT / "A2" / "samples" / sid / "metrics.json")
        meta = metrics["meta"]
        per[sid] = dict(
            sample_id=sid, seq=meta.get("seq", sid.split("#")[0]),
            group="static" if sid.split("#")[0] in tum_io.STATIC_REF else "dynamic",
            frames=list(meta["frames"]), timestamps=list(meta["ts"]),
            n_frames=int(meta["n_frames"]), pose=pose, raw_pose=raw[sid],
            mask=metrics.get("mask"))
    return run, results, per


def load_shared(ledger):
    path = Path(SHARED_ROOT) / ledger["input_digest"] / "input_manifest.json"
    doc = read_json(path)
    bonn = {s["seq"]: s for s in doc["samples"]
            if s["dataset"] == "bonn" and s["tier"] == 24}
    tum = {s["sample_id"][4:]: s for s in doc["samples"]
           if s["dataset"] == "tum" and s["tier"] == 24}
    return path, doc, bonn, tum


def check_identity(ledger, bonn_doc, bonn_meta, bonn_per, bonn_raw_only, tum_run,
                   tum_res, tum_per, shared_path, shared_doc, shared_bonn, shared_tum,
                   verify_checkpoint=False):
    failures = []
    checks = {}

    # Checkpoint: the Bonn JSON records a path but not a content hash; the TUM run
    # records the SHA256.  Require the same resolved path and carry the recorded hash.
    tum_meta = tum_run["meta"]
    bonn_ckpt = Path(bonn_meta["ckpt"]).resolve()
    tum_ckpt = (REPO / tum_meta["ckpt"]).resolve()
    ckpt_ok = bonn_ckpt == tum_ckpt
    _check(ckpt_ok, failures, "Bonn/TUM checkpoint paths differ")
    ckpt_file_sha = sha256_file(str(bonn_ckpt)) if verify_checkpoint else None
    if verify_checkpoint:
        _check(ckpt_file_sha == tum_meta["ckpt_sha256"], failures,
               "checkpoint SHA256 does not match the TUM run record")
    checks["checkpoint"] = dict(
        path=str(bonn_ckpt), sha256=tum_meta["ckpt_sha256"],
        sha256_source="output/tum/masked_pose/.../A2/run.json",
        sha256_verified_against_file=bool(verify_checkpoint),
        sha256_file=ckpt_file_sha,
        bonn_path_matches_tum=ckpt_ok)

    # Bonn identity: sample list, frame order, tier/cache hash, and meta contract.
    win = read_json(BONN_MANIFEST)
    win_by = {v["seq"]: v for v in win["videos"]}
    bonn_frame_bad = []
    bonn_ts_bad = []
    bonn_cache_bad = []
    for seq, rec in bonn_per.items():
        s = shared_bonn.get(seq)
        w = win_by.get(seq)
        if s is None:
            bonn_frame_bad.append(f"{seq}: missing shared sample")
            continue
        if rec["frames"] != s["frames"]:
            bonn_frame_bad.append(f"{seq}: shared frames differ")
        if w is None:
            bonn_cache_bad.append(f"{seq}: missing windows entry")
            continue
        tier = w["tiers"]["24"]
        if not tier.get("available", False):
            bonn_cache_bad.append(f"{seq}: tier 24 unavailable")
        if rec["frames"] != tier["frames"]:
            bonn_cache_bad.append(f"{seq}: windows frames differ")
        if tier["ts"] != s["timestamps"]:
            bonn_ts_bad.append(f"{seq}: windows/shared timestamps differ")
        if rec["cache_hash"] != tier["cache_hash"]:
            bonn_cache_bad.append(f"{seq}: cache hash differs")
    _check(not bonn_frame_bad, failures, f"Bonn shared-frame mismatches: {bonn_frame_bad[:3]}")
    _check(not bonn_ts_bad, failures, f"Bonn timestamp mismatches: {bonn_ts_bad[:3]}")
    _check(not bonn_cache_bad, failures, f"Bonn windows/cache mismatches: {bonn_cache_bad[:3]}")
    _check(len(bonn_per) == 20, failures,
           f"Bonn object-mask population is {len(bonn_per)}, expected 20 dynamic videos")
    _check(len(bonn_per) + len(bonn_raw_only) == bonn_meta["n_videos"], failures,
           "Bonn masked plus raw-only videos do not cover the 22-video manifest")

    bonn_eval_sha = sha256_file(str(REPO / "training" / "eval" / "bonn" / "metrics.py"))
    bonn_eval_rev_sha = _git_file_sha256(bonn_meta.get("git_rev"),
                                         "training/eval/bonn/metrics.py")
    _check(bonn_eval_rev_sha == bonn_eval_sha, failures,
           "Bonn evaluator differs between the run revision and the current tree")
    tum_eval_sha = sha256_file(str(REPO / "training" / "eval" / "tum" / "metrics.py"))
    tum_eval_rev_sha = _git_file_sha256(tum_meta["git_rev"],
                                        "training/eval/tum/metrics.py")
    _check(tum_eval_rev_sha == tum_eval_sha, failures,
           "TUM evaluator differs between the run revision and the current tree")

    checks["bonn"] = dict(
        source=str(BONN_RESULT.relative_to(REPO)),
        source_sha256=sha256_file(str(BONN_RESULT)),
        protocol=bonn_meta["protocol"], manifest=str(bonn_meta["manifest"]),
        manifest_sha256=bonn_meta["manifest_sha256"],
        selection_digest=bonn_meta["selection_digest"],
        mask_version=bonn_meta["mask_version"], tier=bonn_meta["tier"],
        ablation=bonn_meta["ablation"], git_rev=bonn_meta.get("git_rev"),
        evaluator_sha256=bonn_eval_sha,
        evaluator_sha256_at_run_rev=bonn_eval_rev_sha,
        evaluator_matches_current=bonn_eval_rev_sha == bonn_eval_sha,
        n_videos=bonn_meta["n_videos"],
        n_masked=len(bonn_per), n_raw_only=len(bonn_raw_only),
        raw_only_videos=bonn_raw_only,
        frames_match_shared_manifest=not bonn_frame_bad,
        timestamps_match_shared_manifest=not bonn_ts_bad,
        cache_hash_match_windows=not bonn_cache_bad,
        pose_field="modes.masked.pose (full 24 frames)",
        fixed10_field_used=False,
        n_frames_all_24=all(r["n_frames"] == 24 for r in bonn_per.values()),
        n_dynamic=sum(r["group"] == "dynamic" for r in bonn_per.values()),
        n_static=sum(r["group"] == "static" for r in bonn_per.values()))

    # TUM identity: 30 samples, frames/timestamps against shared manifest and the
    # frozen TUM manifest; run metadata; empty failures.
    tman = read_json(TUM_MANIFEST)
    tman_by = {s["sample_id"]: s for s in tman["samples"]}
    tum_frame_bad = []
    for sid, rec in tum_per.items():
        s = shared_tum.get(sid)
        t = tman_by.get(sid)
        if s is None:
            tum_frame_bad.append(f"{sid}: missing shared sample")
            continue
        if rec["frames"] != s["frames"] or rec["timestamps"] != s["timestamps"]:
            tum_frame_bad.append(f"{sid}: shared frames/timestamps differ")
        if t is not None and (rec["frames"] != t["frames"] or rec["timestamps"] != t["ts"]):
            tum_frame_bad.append(f"{sid}: TUM manifest frames/timestamps differ")
    _check(not tum_frame_bad, failures, f"TUM frame/ts mismatches: {tum_frame_bad[:3]}")
    _check(tum_run.get("n_ok") == 30 and not tum_run.get("failures"),
           failures, "TUM masked run is not 30/30 with an empty failures list")
    checks["tum"] = dict(
        run=str((TUM_MASK_ROOT / "A2" / "run.json").relative_to(REPO)),
        run_sha256=sha256_file(str(TUM_MASK_ROOT / "A2" / "run.json")),
        results=str((TUM_MASK_ROOT / "A2" / "results.json").relative_to(REPO)),
        results_sha256=sha256_file(str(TUM_MASK_ROOT / "A2" / "results.json")),
        protocol=tum_meta["protocol"], benchmark=tum_meta["benchmark"],
        manifest=str(tum_meta["manifest"]), manifest_sha256=tum_meta["manifest_sha256"],
        selection_digest=tum_meta["selection_digest"],
        mask_digest=tum_meta["mask_digest"], mode=tum_meta["mode"],
        fill_rgb=tum_meta["fill_rgb"], ablation=tum_meta["ablation"],
        ckpt_sha256=tum_meta["ckpt_sha256"], code_sha256=tum_meta["code_sha256"],
        git_rev=tum_meta["git_rev"],
        evaluator_sha256=tum_eval_sha,
        evaluator_sha256_at_run_rev=tum_eval_rev_sha,
        evaluator_matches_current=tum_eval_rev_sha == tum_eval_sha,
        n_samples=len(tum_per), n_ok=tum_run.get("n_ok"),
        n_failures=len(tum_run.get("failures") or []),
        frames_match_shared_manifest=not tum_frame_bad,
        n_motion=sum(r["group"] == "dynamic" for r in tum_per.values()),
        n_static=sum(r["group"] == "static" for r in tum_per.values()))

    # Raw rows: A2 raw in these files must be exactly the rows already in the raw
    # ledger; this is the strongest check that the supplement shares the scoring path.
    raw_bonn = ledger["results"]["bonn_n24"]["occam"]["A2"]["per"]
    raw_tum = ledger["results"]["tum_n24"]["occam"]["A2"]["per"]
    bonn_raw_bad = [seq for seq, rec in bonn_per.items()
                    if seq not in raw_bonn or not _same_pose(rec["raw_pose"], raw_bonn[seq]["pose"])]
    tum_raw_bad = [sid for sid, rec in tum_per.items()
                   if sid not in raw_tum or not _same_pose(rec["raw_pose"], raw_tum[sid]["pose"])]
    _check(not bonn_raw_bad, failures, f"Bonn A2 raw rows differ from ledger: {bonn_raw_bad[:3]}")
    _check(not tum_raw_bad, failures, f"TUM A2 raw rows differ from ledger: {tum_raw_bad[:3]}")
    checks["raw_rows"] = dict(
        bonn_matches_ledger_occam_A2=not bonn_raw_bad, n_bonn=len(bonn_per),
        tum_matches_ledger_occam_A2=not tum_raw_bad, n_tum=len(tum_per),
        tolerance=TOL)

    # TUM masked results must equal their per-sample metrics.json.
    tum_metric_bad = []
    for sid, rec in tum_per.items():
        m = read_json(TUM_MASK_ROOT / "A2" / "samples" / sid / "metrics.json")["pose"]
        if not _same_pose(rec["pose"], m):
            tum_metric_bad.append(sid)
    _check(not tum_metric_bad, failures,
           f"TUM masked results differ from metrics.json: {tum_metric_bad[:3]}")
    checks["tum_masked_metrics"] = dict(
        results_match_per_sample_metrics=not tum_metric_bad, n=len(tum_per))

    checks["shared_input_manifest"] = dict(
        path=str(shared_path), sha256=sha256_file(str(shared_path)),
        input_digest=shared_doc["input_digest"], n_samples=shared_doc["n_samples"],
        bonn_n24=len(shared_bonn), tum_n24=len(shared_tum))
    checks["failures"] = failures
    checks["passed"] = not failures
    if failures:
        raise ValueError("identity checks failed:\n  " + "\n  ".join(failures))
    return checks


def build_external(ledger, dataset, units):
    key = "bonn_n24" if dataset == "bonn" else "tum_n24"
    out = {}
    for method, rec in ledger["results"][key]["methods"].items():
        per = {}
        for sid, p in rec.get("per", {}).items():
            unit = p["seq"] if dataset == "bonn" else sid[4:]
            if unit in units:
                per[unit] = p["pose"]
        out[method] = dict(label=rec["label"], mode=EXT_MODE.get(method, "—"),
                           n=len(per), per=per)
    return out


def _ordered_methods(methods):
    return [methods[m] for m in EXT_ORDER if m in methods] + \
           [v for k, v in methods.items() if k not in EXT_ORDER]


def paired(a, b, cluster=None):
    return paired_stats(a, b, higher_better=False, cluster=cluster)


def build(ledger, bonn_doc, bonn_meta, bonn_per, bonn_raw_only, tum_run, tum_meta,
          tum_res, tum_per, checks, raw_ledger_path):
    bonn_units = sorted(bonn_per)
    tum_units = sorted(tum_per)
    bonn_dyn = [u for u in bonn_units if bonn_per[u]["group"] == "dynamic"]
    tum_motion = [u for u in tum_units if tum_per[u]["group"] == "dynamic"]
    tum_static = [u for u in tum_units if tum_per[u]["group"] == "static"]

    # The raw ledger common set is the contract.  Bonn's object-mask condition was
    # run on the 20 dynamic videos; the two static references are raw-only and are
    # reported as such rather than silently dropped or treated as missing.
    raw_common_bonn = ledger["results"]["bonn_n24"]["common_units"]
    raw_common_tum = ledger["results"]["tum_n24"]["common_units"]
    raw_bonn_dyn = [u for u in raw_common_bonn
                    if ledger["results"]["bonn_n24"]["occam"]["A2"]["per"][u]["group"]
                    == "dynamic"]
    coverage = {
        "bonn": dict(expected=len(raw_bonn_dyn), present=len(bonn_per),
                     missing=sorted(set(raw_bonn_dyn) - set(bonn_per)),
                     extra=sorted(set(bonn_per) - set(raw_bonn_dyn)),
                     complete=set(bonn_per) == set(raw_bonn_dyn),
                     raw_common_units=len(raw_common_bonn),
                     raw_only_videos=bonn_raw_only),
        "tum": dict(expected=len(raw_common_tum), present=len(tum_per),
                    missing=sorted(set(raw_common_tum) - set(tum_per)),
                    extra=sorted(set(tum_per) - set(raw_common_tum)),
                    complete=set(tum_per) == set(raw_common_tum)),
    }
    if not coverage["bonn"]["complete"] or not coverage["tum"]["complete"]:
        raise ValueError(f"common-set coverage is incomplete: {coverage}")

    # Per-sample rows and masked-raw deltas.
    bonn_rows = {}
    for u in bonn_units:
        rec = bonn_per[u]
        d = {m: rec["pose"][m] - rec["raw_pose"][m] for m in METRICS}
        bonn_rows[u] = dict(seq=u, group=rec["group"], frames=rec["frames"],
                            n_frames=rec["n_frames"], pose=rec["pose"],
                            raw_pose=rec["raw_pose"], masked_minus_raw=d)
    tum_rows = {}
    for u in tum_units:
        rec = tum_per[u]
        d = {m: rec["pose"][m] - rec["raw_pose"][m] for m in METRICS}
        tum_rows[u] = dict(sample_id=u, seq=rec["seq"], group=rec["group"],
                           frames=rec["frames"], timestamps=rec["timestamps"],
                           n_frames=rec["n_frames"], pose=rec["pose"],
                           raw_pose=rec["raw_pose"], mask=rec["mask"],
                           masked_minus_raw=d)

    bonn_paired_raw = {}
    for m in METRICS:
        bonn_paired_raw[m] = paired(
            {u: bonn_rows[u]["pose"][m] for u in bonn_dyn},
            {u: bonn_rows[u]["raw_pose"][m] for u in bonn_dyn})
    tum_paired_raw = {}
    for m in METRICS:
        tum_paired_raw[m] = paired(
            {u: tum_rows[u]["pose"][m] for u in tum_motion},
            {u: tum_rows[u]["raw_pose"][m] for u in tum_motion},
            cluster=lambda k: k.split("#")[0])

    # External raw comparison on the same common units.  Bonn pairs by video; TUM
    # first takes source-sequence medians and then pairs the 7 sequence units, matching
    # the external raw page's convention.
    ext_bonn = build_external(ledger, "bonn", set(bonn_dyn))
    ext_tum = build_external(ledger, "tum", set(tum_motion))
    for method, rec in ext_bonn.items():
        if rec["n"] != len(bonn_dyn):
            raise ValueError(f"external {method} covers {rec['n']}/{len(bonn_dyn)} Bonn units")
    for method, rec in ext_tum.items():
        if rec["n"] != len(tum_motion):
            raise ValueError(f"external {method} covers {rec['n']}/{len(tum_motion)} TUM units")
    ext_bonn_rows = {}
    for method, rec in ext_bonn.items():
        ext_bonn_rows[method] = dict(
            label=rec["label"], mode=rec["mode"], n=rec["n"],
            summary={m: dict(median=_median([rec["per"][u][m] for u in bonn_dyn]),
                             n=sum(u in rec["per"] for u in bonn_dyn))
                     for m in METRICS},
            paired_masked_minus_external={
                m: paired({u: bonn_per[u]["pose"][m] for u in bonn_dyn},
                          {u: rec["per"][u][m] for u in bonn_dyn})
                for m in METRICS})
    ext_tum_rows = {}
    for method, rec in ext_tum.items():
        by_seq_a2 = defaultdict(list)
        by_seq_ext = defaultdict(list)
        for u in tum_motion:
            seq = u.split("#")[0]
            by_seq_a2[seq].append(tum_per[u]["pose"])
            by_seq_ext[seq].append(rec["per"][u])
        a2_seq = {seq: {m: _median([p[m] for p in rows]) for m in METRICS}
                  for seq, rows in by_seq_a2.items()}
        ext_seq = {seq: {m: _median([p[m] for p in rows]) for m in METRICS}
                   for seq, rows in by_seq_ext.items()}
        ext_tum_rows[method] = dict(
            label=rec["label"], mode=rec["mode"], n_seqs=len(ext_seq),
            n_units=len(tum_motion),
            summary={m: dict(median=_median([p[m] for p in ext_seq.values()]),
                             n_seqs=len(ext_seq)) for m in METRICS},
            paired_masked_minus_external={
                m: paired({s: a2_seq[s][m] for s in a2_seq},
                          {s: ext_seq[s][m] for s in ext_seq})
                for m in METRICS})

    designations = read_json(REPO / "output" / "bonn" / "sam3_video" /
                             "designations.json")["sequences"]
    per_video_classes = {
        seq: sorted({(o.get("prompt") or o.get("source"))
                     for o in designations.get(seq, {}).values()
                     if o.get("excluded")})
        for seq in bonn_dyn}

    return dict(
        version="pose_baselines_object_mask_v1",
        generated_at=_dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        scope=("MGOE/FiLM (A2) object-mask condition on the frozen 24-view external "
               "pose protocol; supplement to the raw ledger, not a replacement"),
        raw_ledger=dict(
            path=str(raw_ledger_path.relative_to(REPO)),
            sha256=sha256_file(str(raw_ledger_path)),
            version=ledger["version"], run_id=ledger["run_id"],
            input_digest=ledger["input_digest"]),
        condition=dict(
            name="masked", label="MGOE/FiLM (A2), object mask + mean fill",
            fill_rgb=FILL_RGB,
            raw_reference=dict(
                name="raw",
                label="original RGB + all-zero pixel_mask for mask-consuming arms",
                fill_rgb=None),
            attribution_note=("For mask-consuming A2, masked-raw changes both the RGB "
                              "fill and the mask channel; it cannot be attributed to "
                              "either alone.")),
        identity=checks,
        coverage=coverage,
        mask_input={
            "bonn": dict(
                mode="masked", mask_version=bonn_meta["mask_version"],
                mask_source=("published mask_v2: SAM3 video tracking plus sequence-level "
                             "designations; M_dyn is the union of excluded objects"),
                object_classes=("20 dynamic videos: 36 person tracks, 4 balloon tracks, "
                                "12 task-confirmed target-box tracks"),
                per_video_classes=per_video_classes,
                dilation_px=5, box_variant_used=False, fill_rgb=FILL_RGB,
                raw_condition=("original RGB; mask-consuming arms receive an all-zero "
                               "pixel_mask"),
                gt_use=("GT poses and sensor depth are used offline as foreground "
                        "candidate evidence and for sequence-level designation; the "
                        "published mask is SAM3, not a GT mask, and GT is not passed "
                        "to the model"),
                resolution=("native 640x480; mask nearest-resized to the 518-wide "
                            "evaluation grid"),
                consumes_mask=True),
            "tum": dict(
                mode="masked", mask_version="v1", mask_digest=tum_meta["mask_digest"],
                mask_source=("SAM3 video predictor with prompts people/chair; "
                             "human-confirmed designations"),
                object_classes=("39 people trajectories excluded; 26 small people "
                                "candidates kept; 0 chair trajectories excluded "
                                "(78 chair tracks kept as static candidates)"),
                dilation_px=0, box_variant_used=False, fill_rgb=tum_meta["fill_rgb"],
                raw_condition=("original RGB; mask-consuming arms receive an all-zero "
                               "pixel_mask"),
                gt_use=("GT poses and sensor depth are used offline only for chair "
                        "motion evidence; people designation uses SAM3 prompt, "
                        "confidence and area; no GT mask is passed to the model"),
                resolution=("native 640x480; mask nearest-resized to the 518-wide "
                            "evaluation grid"),
                consumes_mask=True)},
        results={
            "bonn_n24": dict(
                dataset="bonn", tier=24, protocol=bonn_meta["protocol"],
                source=str(BONN_RESULT.relative_to(REPO)),
                source_sha256=sha256_file(str(BONN_RESULT)),
                expected_units=len(raw_bonn_dyn), common_units=bonn_units,
                n_dynamic=len(bonn_dyn), n_static=0,
                n_static_raw_only=len(bonn_raw_only),
                raw_only_videos=bonn_raw_only,
                per_sample=bonn_rows,
                summary=dict(dynamic=_summary(bonn_rows, bonn_dyn, "pose")),
                raw_summary=dict(dynamic=_summary(bonn_rows, bonn_dyn, "raw_pose")),
                paired_masked_minus_raw=bonn_paired_raw,
                external_raw=dict(condition_mismatch=True, methods=ext_bonn_rows)),
            "tum_n24": dict(
                dataset="tum", tier=24, protocol=tum_meta["protocol"],
                mask_protocol="tum_masked_pose_v1",
                source=str((TUM_MASK_ROOT / "A2" / "results.json").relative_to(REPO)),
                source_sha256=sha256_file(str(TUM_MASK_ROOT / "A2" / "results.json")),
                expected_units=len(raw_common_tum), common_units=tum_units,
                n_motion=len(tum_motion), n_static=len(tum_static),
                n_motion_seqs=len({u.split("#")[0] for u in tum_motion}),
                n_static_seqs=len({u.split("#")[0] for u in tum_static}),
                per_sample=tum_rows,
                summary=dict(motion_main=_seq_equal(tum_rows, tum_motion, "pose"),
                             static_ref=_seq_equal(tum_rows, tum_static, "pose")),
                raw_summary=dict(
                    motion_main=_seq_equal(tum_rows, tum_motion, "raw_pose"),
                    static_ref=_seq_equal(tum_rows, tum_static, "raw_pose")),
                paired_masked_minus_raw=tum_paired_raw,
                external_raw=dict(condition_mismatch=True, methods=ext_tum_rows)),
        })


def _fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def _fmt_delta(x, nd=5):
    if x is None:
        return "—"
    if x != 0 and abs(x) < 10 ** (-nd):
        return f"{x:+.1e}"
    return f"{x:+.{nd}f}"


def _fmt_ci(st, nd=5):
    lo, hi = st["ci95"]
    return f"[{_fmt_delta(lo, nd)}, {_fmt_delta(hi, nd)}]"


def _row(label, condition, mode, n, summary):
    vals = {m: summary[m]["median"] for m in METRICS}
    return (f"| {label} | {condition} | {mode} | {n} | "
            f"{_fmt(vals['ate_m'], 4)} | {_fmt(vals['rpe_t_m'], 4)} | "
            f"{_fmt(vals['rpe_r_deg'], 3)} |")


def _absolute_table(result, kind):
    if kind == "bonn":
        a2 = result["summary"]["dynamic"]
        a2_raw = result["raw_summary"]["dynamic"]
        rows = [
            _row("MGOE/FiLM (A2)", "raw RGB + zero mask", "前馈", 20, a2_raw),
            _row("MGOE/FiLM (A2)", "mean fill + object mask", "前馈", 20, a2),
        ]
        for rec in _ordered_methods(result["external_raw"]["methods"]):
            rows.append(_row(rec["label"], "raw RGB, no mask", rec["mode"],
                             rec["n"], rec["summary"]))
        n_note = "20 个动态视频"
    else:
        a2 = result["summary"]["motion_main"]
        a2_raw = result["raw_summary"]["motion_main"]
        rows = [
            _row("MGOE/FiLM (A2)", "raw RGB + zero mask", "前馈", "7 序列/26 窗口", a2_raw),
            _row("MGOE/FiLM (A2)", "mean fill + object mask", "前馈", "7 序列/26 窗口", a2),
        ]
        for rec in _ordered_methods(result["external_raw"]["methods"]):
            rows.append(_row(rec["label"], "raw RGB, no mask", rec["mode"],
                             f"{rec['n_seqs']} 序列/{rec['n_units']} 窗口",
                             rec["summary"]))
        n_note = "7 个运动源序列、26 个运动窗口"
    return ("| 方法 | 输入条件 | 推理 | 视频/窗口 | ATE (m) ↓ | RPE_t (m) ↓ | RPE_r (°) ↓ |\n"
            "|---|---|---|---:|---:|---:|---:|\n" + "\n".join(rows) +
            f"\n\n计数：{n_note}。不同输入条件之间不加粗、不排名。")


def _paired_raw_table(result, kind):
    rows = []
    for m in METRICS:
        st = result["paired_masked_minus_raw"][m]
        rows.append(f"| {m} | {_fmt_delta(st['median_delta'])} | {_fmt_ci(st)} | "
                    f"{st['n']} | {st['first_better']}/{st['second_better']} |")
    if kind == "tum":
        unit = "26 个窗口（7 个源序列整簇重采样）"
        note = ("TUM 的配对中位按窗口计算，CI 按源序列整簇重采样；"
                "它与主表的源序列等权中位不是同一个统计量。")
    else:
        unit = "20 个动态视频"
        note = "Bonn 的逐视频配对中位与主表的中位差不是同一个统计量。"
    return ("| metric | Δ 中位 (masked − raw) | 95% CI | n | masked 更好/raw 更好 |\n"
            "|---|---:|---|---:|---:|\n" + "\n".join(rows) +
            f"\n\n单位：{unit}；负值表示 masked 误差更低。{note}")


def _paired_external_table(result, kind):
    rows = []
    for rec in _ordered_methods(result["external_raw"]["methods"]):
        for m in METRICS:
            st = rec["paired_masked_minus_external"][m]
            rows.append(f"| {rec['label']} | {m} | {_fmt_delta(st['median_delta'])} | "
                        f"{_fmt_ci(st)} | {st['n']} | "
                        f"{st['first_better']}/{st['second_better']} |")
    unit = ("20 个动态视频" if kind == "bonn"
            else "7 个源序列（序列内先取中位）")
    return ("| 外部方法 | metric | Δ 中位 (A2 object-mask − 外部 raw) | 95% CI | n | A2 更好/外部更好 |\n"
            "|---|---|---:|---|---:|---:|\n" + "\n".join(rows) +
            f"\n\n单位：{unit}；负值表示 A2 更低。"
            "这是不同输入条件的端点比较，不是同输入的方法效应。")


def render_primary(ev):
    b = ev["results"]["bonn_n24"]
    t = ev["results"]["tum_n24"]
    bd = b["summary"]["dynamic"]
    tm = t["summary"]["motion_main"]
    br = b["paired_masked_minus_raw"]
    tr = t["paired_masked_minus_raw"]
    lines = [
        "# MGOE/FiLM (A2) object-mask pose 补充（外部 pose 协议）",
        "",
        "本页补充 MGOE/FiLM（A2）在冻结 24-view 外部 pose 协议下的 object-mask 条件结果。"
        "它不是[外部 raw pose 结果](external-raw-pose-results.md)的替代：raw 行仍按原样保留，"
        "同输入条件的方法比较仍以 raw 表为准。本页不新增推理或重新评分。",
        "",
        "机读台账：[pose-baselines-masked-evidence.json](pose-baselines-masked-evidence.json)；"
        "逐样本与身份明细：[补充明细](external-object-mask-pose-details.md)。"
        "生成脚本：[masked_ledger.py](../../training/eval/baselines/masked_ledger.py)。",
        "",
        "## 交付回答",
        "",
        f"- **已补齐**：Bonn n24 的 A2 object-mask 结果 {b['n_dynamic']} 个动态视频；"
        f"TUM n24 的 A2 object-mask 结果 {t['n_motion']} 个运动窗口"
        f"（{t['n_motion_seqs']} 源序列）+ {t['n_static']} 个静态参照窗口。"
        "两套均补齐 ATE、RPE_t、RPE_r；Bonn 直接读取 A2.json 的 `modes.masked.pose`，"
        "TUM 结果与逐样本 `metrics.json` 一致。",
        f"- **仍缺失**：Bonn 的 {b['n_static_raw_only']} 个静态参照只有 raw，未运行 "
        "object-mask；若补齐，需要一次很小的额外推理（2 个视频 × 24 帧，单卡预计数分钟），"
        "未在本任务授权内执行，且不影响 20 个动态视频的主表。本次未入账其他 8 个 arm 的 "
        "object-mask 行、Bonn n10/n16 的 object-mask 行，也没有让外部方法消费 object mask；"
        "其他 arm 与 n10/n16 的分数已在原始 JSON 中，可无新推理扩展。A2 的 20 个动态视频"
        "没有缺失预测或分数。",
        "- **可比性**：评分范围相同（同一批 24 帧样本、同一 evaluator、同一汇总口径），"
        "但输入条件不同：外部方法是 raw RGB、无 mask；A2 是 mean-filled RGB + object mask。"
        "因此可以并排报告端点成绩，不能把它解释为同输入条件下的方法优劣；同输入比较请看 raw 表。",
        "",
        "## 共同评估集合",
        "",
        "| 数据集 | 外部 raw 共同集合 | A2 object-mask | 主表人口 | 帧/样本 |",
        "|---|---:|---:|---|---:|",
        f"| Bonn n24 | {ev['coverage']['bonn']['raw_common_units']}（20 动态 + 2 静态） | "
        f"{ev['coverage']['bonn']['present']}（20 动态） | 20 动态 | 24 |",
        f"| TUM n24 | {ev['coverage']['tum']['expected']}（26 运动 + 4 静态） | "
        f"{ev['coverage']['tum']['present']}（26 运动 + 4 静态） | {t['n_motion']} 运动 + "
        f"{t['n_static']} 静态 | 24 |",
        "",
        "Bonn 的 2 个静态参照只有 raw，未运行 object-mask，因此不进入本页主表；"
        "它们在 raw 台账中的行保持原样。A2 object-mask 与外部 raw 的 20 个动态视频共同"
        "集合逐样本一致，缺失/多余均为空；没有静默缩减。TUM 的 30/30 样本完整。",
        "",
        "## 输入条件",
        "",
        "| 项目 | Bonn | TUM |",
        "|---|---|---|",
        "| raw 参照 | 原始 RGB；消费 mask 的 arm 传全零 `pixel_mask` | 同左 |",
        "| masked RGB | `M_dyn` 内填 ImageNet mean | people mask 内填 ImageNet mean |",
        "| mask 来源 | 发布 `mask_v2`：SAM3 视频跟踪 + 序列级认定 | SAM3 `people`/`chair` 跟踪 + 人工确认 |",
        "| 对象类别 | 20 个动态视频：36 条 person、4 条 balloon、12 条目标 box 轨迹 | 排除 39 条 people 轨迹；0 条 chair；保留 26 条极小人物候选 |",
        "| 膨胀 | 5 px | 0 px |",
        "| box mask | 未使用 | 未使用 |",
        "| GT 使用 | GT pose/depth 仅离线用于前景证据与认定；发布 mask 是 SAM3，不是 GT mask | GT pose/depth 仅离线用于 chair 运动证据；people 由 SAM3 提示/置信度/面积认定；无 GT mask 进入模型 |",
        "| 分辨率 | 640×480；mask nearest 缩放到 518 宽 | 同左 |",
        "",
        "A2 消费 mask。对 A2 而言，masked−raw 同时改变 RGB 填充和 mask 通道，不能单独归因于其中一项。",
        "",
        "## Bonn n24 动态组",
        "",
        _absolute_table(b, "bonn"),
        "",
        "## TUM n24 motion main",
        "",
        _absolute_table(t, "tum"),
        "",
        "## 配对变化",
        "",
        "### masked − raw（同 checkpoint、同样本）",
        "",
        "Bonn：",
        "",
        _paired_raw_table(b, "bonn"),
        "",
        "TUM：",
        "",
        _paired_raw_table(t, "tum"),
        "",
        f"Bonn 的 ATE 主表中位数从 {_fmt(b['raw_summary']['dynamic']['ate_m']['median'])} "
        f"降到 {_fmt(bd['ate_m']['median'])} m，但逐视频配对中位仅 "
        f"{_fmt_delta(br['ate_m']['median_delta'])} m {_fmt_ci(br['ate_m'])}，CI 跨 0；"
        f"TUM 的 ATE 主表中位数从 {_fmt(t['raw_summary']['motion_main']['ate_m']['median'])} "
        f"升到 {_fmt(tm['ate_m']['median'])} m，配对中位 "
        f"{_fmt_delta(tr['ate_m']['median_delta'])} m，CI 跨 0（下界 "
        f"{_fmt_delta(tr['ate_m']['ci95'][0])}）；RPE_t/RPE_r 的主表中位数虽略低，"
        "配对中位却略高且 CI 跨 0。"
        "不能把主表中位数变化写成稳定的 pose 改善或退化。",
        "",
        "### A2 object-mask − 外部 raw",
        "",
        "Bonn：",
        "",
        _paired_external_table(b, "bonn"),
        "",
        "TUM：",
        "",
        _paired_external_table(t, "tum"),
        "",
        "Bonn 的动态组配对 CI 均低于 0；TUM 对 MoRe-FA 的 ATE/RPE_t 配对 CI 跨 0，"
        "RPE_r 低于 0，对 Easi3R/MonST3R 的三项指标均低于 0。"
        "这些差值混合了输入条件（mask/填色）、方法实现和推理方式，不能单独归因于 MGOE 的模型结构。",
        "",
        "## 身份与验证",
        "",
        "| 检查 | Bonn | TUM |",
        "|---|---|---|",
        f"| checkpoint SHA256 | `{ev['identity']['checkpoint']['sha256'][:16]}…`"
        f"（TUM run.json 记录；Bonn 路径相同；"
        f"{'文件重算通过' if ev['identity']['checkpoint']['sha256_verified_against_file'] else '本次未重算文件'}） | 同左 |",
        f"| code rev | `{ev['identity']['bonn']['git_rev'][:12]}…` | `{ev['identity']['tum']['git_rev'][:12]}…` |",
        f"| evaluator SHA256 | `{ev['identity']['bonn']['evaluator_sha256'][:16]}…` | `{ev['identity']['tum']['evaluator_sha256'][:16]}…` |",
        f"| selection digest | `{ev['identity']['bonn']['selection_digest'][:16]}…` | `{ev['identity']['tum']['selection_digest'][:16]}…` |",
        f"| 样本 | {ev['identity']['bonn']['n_videos']} 视频清单；{ev['identity']['bonn']['n_masked']} 个动态视频有 object-mask，"
        f"{ev['identity']['bonn']['n_raw_only']} 个静态参照仅 raw；帧/时间戳与共享 manifest 一致 | "
        f"{ev['identity']['tum']['n_samples']} 样本；帧/时间戳与共享 manifest 一致 |",
        f"| A2 raw 行 | 与 raw 台账 `occam.A2` 逐样本一致 | 与 raw 台账 `occam.A2` 逐样本一致 |",
        f"| masked 结果 | `modes.masked.pose`，完整 24 帧；未使用 `pose_fixed10` | {ev['identity']['tum']['n_ok']}/30 完成，failures=0；与逐样本 `metrics.json` 一致 |",
        f"| failures | 无 | {ev['identity']['tum']['n_failures']} |",
        "",
        "Bonn 与 TUM 的 code rev 不同；两份 evaluator 文件在各自运行 rev 与当前仓库的 "
        "SHA256 一致，评分公式未变。完整哈希、逐样本行和检查结果见"
        "[机读台账](pose-baselines-masked-evidence.json) 与"
        "[补充明细](external-object-mask-pose-details.md)。",
        "",
        "## 解释边界",
        "",
        "- 这是端点条件比较，不是同输入的方法比较。A2 额外获得 object mask 和 mean-filled RGB；"
        "外部方法只看到 raw RGB，且 Easi3R/MonST3R 还包含各自官方 GO。外部方法不接收 "
        "GT mask/pose/depth，内部动态 mask/attention 只来自本样本输入。",
        "- Bonn mask 来自 SAM3 + GT 离线证据/认定，TUM people mask 来自 SAM3 提示；两者都不是"
        "模型在线预测的 mask，也不能称为纯感知 mask。",
        "- TUM 只排除了人物，chair 分支为空；残余动态仍存在。Bonn 的 mask 包含人物、气球和目标箱子，"
        "不同视频排除的对象不同。",
        "- 本页只入账 A2（论文主方法/FiLM）；其他 arm 的 object-mask 结果存在于原始 JSON，"
        "但不在本页范围内。",
        "- 评分沿用原 evaluator 的 Sim(3) ATE 与相邻实际输入帧 RPE；Bonn 与 TUM 的 GT 尺度/"
        "标定不同，不跨数据集合成总分。",
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


def render_raw_block(ev):
    """Compact supplement embedded in the external raw results page.

    The raw table block is generated by ledger.py and stays untouched; this block
    only adds the object-mask condition under its own marker pair.
    """
    b = ev["results"]["bonn_n24"]
    t = ev["results"]["tum_n24"]
    return "\n\n".join([
        "## MGOE/FiLM (A2) object-mask 补充",
        "A2 在同一批 24-view 样本上的 object-mask 条件已单独入账；"
        "上表 raw 行保持不变，仍是同输入条件的比较。完整配对、mask 条件与逐样本见"
        "[object-mask 结果](external-object-mask-pose-results.md)。",
        "### Bonn n24 动态组",
        _absolute_table(b, "bonn"),
        "### TUM n24 motion main",
        _absolute_table(t, "tum"),
    ])


def update_raw_page(ev):
    text = RAW_MD.read_text()
    if text.count(RAW_MARK_BEGIN) != 1 or text.count(RAW_MARK_END) != 1:
        raise ValueError(f"{RAW_MD}: missing or duplicate object-mask markers")
    if text.index(RAW_MARK_BEGIN) >= text.index(RAW_MARK_END):
        raise ValueError(f"{RAW_MD}: object-mask markers are out of order")
    head, tail = text.split(RAW_MARK_BEGIN)
    _, rest = tail.split(RAW_MARK_END)
    RAW_MD.write_text(head + RAW_MARK_BEGIN + "\n\n" + render_raw_block(ev) +
                      "\n\n" + RAW_MARK_END + rest)


def render_details(ev):
    b = ev["results"]["bonn_n24"]
    t = ev["results"]["tum_n24"]
    lines = [
        "# MGOE object-mask pose 补充明细",
        "",
        "主结果与解释见 [object-mask 结果](external-object-mask-pose-results.md)。"
        "本页由 [masked_ledger.py](../../training/eval/baselines/masked_ledger.py) 生成，"
        "保存逐样本分数、来源哈希与身份检查。",
        "",
        f"协议：`{ev['version']}`；原始 raw 台账：`{ev['raw_ledger']['run_id']}`，"
        f"input digest `{ev['raw_ledger']['input_digest']}`。",
        "",
        "## Bonn n24 逐视频",
        "",
        "| 视频 | group | n | masked ATE | masked RPE_t | masked RPE_r | raw ATE | Δ ATE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for u in sorted(b["per_sample"]):
        r = b["per_sample"][u]
        lines.append(
            f"| {u} | {r['group']} | {r['n_frames']} | {_fmt(r['pose']['ate_m'], 4)} | "
            f"{_fmt(r['pose']['rpe_t_m'], 4)} | {_fmt(r['pose']['rpe_r_deg'], 3)} | "
            f"{_fmt(r['raw_pose']['ate_m'], 4)} | "
            f"{_fmt_delta(r['masked_minus_raw']['ate_m'], 5)} |")
    lines += [
        "",
        "## TUM n24 逐样本",
        "",
        "| 样本 | group | n | mask area | masked ATE | masked RPE_t | masked RPE_r | raw ATE | Δ ATE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for u in sorted(t["per_sample"]):
        r = t["per_sample"][u]
        area = (r.get("mask") or {}).get("area_frac_mean")
        lines.append(
            f"| {u} | {r['group']} | {r['n_frames']} | {_fmt(area, 4)} | "
            f"{_fmt(r['pose']['ate_m'], 4)} | {_fmt(r['pose']['rpe_t_m'], 4)} | "
            f"{_fmt(r['pose']['rpe_r_deg'], 3)} | {_fmt(r['raw_pose']['ate_m'], 4)} | "
            f"{_fmt_delta(r['masked_minus_raw']['ate_m'], 5)} |")
    lines += [
        "",
        "## TUM 源序列内中位",
        "",
        "| 源序列 | group | n 窗口 | ATE | RPE_t | RPE_r |",
        "|---|---|---:|---:|---:|---:|",
    ]
    by_seq = defaultdict(list)
    for u in sorted(t["per_sample"]):
        by_seq[t["per_sample"][u]["seq"]].append(t["per_sample"][u])
    for seq in sorted(by_seq):
        rows = by_seq[seq]
        vals = {m: _median([r["pose"][m] for r in rows]) for m in METRICS}
        group = rows[0]["group"]
        lines.append(f"| {seq} | {group} | {len(rows)} | {_fmt(vals['ate_m'], 4)} | "
                     f"{_fmt(vals['rpe_t_m'], 4)} | {_fmt(vals['rpe_r_deg'], 3)} |")
    lines += [
        "",
        "## 来源与身份",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| Bonn 结果 | `{ev['identity']['bonn']['source']}` |",
        f"| Bonn SHA256 | `{ev['identity']['bonn']['source_sha256']}` |",
        f"| Bonn manifest SHA256 | `{ev['identity']['bonn']['manifest_sha256']}` |",
        f"| Bonn selection digest | `{ev['identity']['bonn']['selection_digest']}` |",
        f"| TUM masked run | `{ev['identity']['tum']['run']}` |",
        f"| TUM masked results | `{ev['identity']['tum']['results']}` |",
        f"| TUM results SHA256 | `{ev['identity']['tum']['results_sha256']}` |",
        f"| TUM manifest SHA256 | `{ev['identity']['tum']['manifest_sha256']}` |",
        f"| TUM selection digest | `{ev['identity']['tum']['selection_digest']}` |",
        f"| TUM mask digest | `{ev['identity']['tum']['mask_digest']}` |",
        f"| TUM fill RGB | `{ev['identity']['tum']['fill_rgb']}` |",
        f"| checkpoint SHA256 | `{ev['identity']['checkpoint']['sha256']}` |",
        f"| checkpoint 来源 | {ev['identity']['checkpoint']['sha256_source']}；"
        f"Bonn 路径与 TUM 相同={ev['identity']['checkpoint']['bonn_path_matches_tum']} |",
        f"| 共享输入 manifest | `{ev['identity']['shared_input_manifest']['path']}` |",
        f"| 共享输入 SHA256 | `{ev['identity']['shared_input_manifest']['sha256']}` |",
        "",
        "身份检查全部通过；A2 raw 行与 raw 台账逐样本一致，TUM masked 行与逐样本 `metrics.json` 一致。",
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="build in memory and verify, but do not write outputs")
    ap.add_argument("--verify-checkpoint", action="store_true",
                    help="re-hash the checkpoint (use a compute node for the 11 GB file)")
    args = ap.parse_args()
    ledger = read_json(RAW_LEDGER)
    bonn_doc, bonn_meta, bonn_per, bonn_raw_only = load_bonn()
    tum_run, tum_res, tum_per = load_tum()
    shared_path, shared_doc, shared_bonn, shared_tum = load_shared(ledger)
    checks = check_identity(ledger, bonn_doc, bonn_meta, bonn_per, bonn_raw_only,
                            tum_run, tum_res, tum_per, shared_path, shared_doc,
                            shared_bonn, shared_tum,
                            verify_checkpoint=args.verify_checkpoint)
    ev = build(ledger, bonn_doc, bonn_meta, bonn_per, bonn_raw_only, tum_run,
               tum_run["meta"], tum_res, tum_per, checks, RAW_LEDGER)
    if args.check:
        print(f"[check] ok: Bonn {ev['results']['bonn_n24']['n_dynamic']} dynamic "
              f"({ev['results']['bonn_n24']['n_static_raw_only']} static raw-only); "
              f"TUM {ev['results']['tum_n24']['n_motion']} motion + "
              f"{ev['results']['tum_n24']['n_static']} static")
        return 0
    write_json_atomic(str(OUT_JSON), ev)
    OUT_MD.write_text(render_primary(ev))
    OUT_DETAILS.write_text(render_details(ev))
    update_raw_page(ev)
    print(f"[ledger] {OUT_JSON}")
    print(f"[ledger] {OUT_MD}")
    print(f"[ledger] {OUT_DETAILS}")
    print(f"[ledger] {RAW_MD} (object-mask block)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
