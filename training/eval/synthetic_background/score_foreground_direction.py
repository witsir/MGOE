"""Score foreground-direction errors on the frozen target region.

This is additive CPU scoring: it never modifies the suite, predictions or the
existing ``scores_*.json``.  It recomputes each case/condition's control-region
scale with ``protocol.score_depth`` and checks it against the existing score
file, then evaluates direction errors on a GT-only fixed mask.

Usage:
  python score_foreground_direction.py --suite SUITE --predictions PRED \
      --scores EXISTING_SCORES --out OUTPUT_DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from foreground_direction import (METRIC_VERSION, TAU_ABS_M, TAU_REL,
                                  direction_metrics, evaluation_masks,
                                  evaluation_masks_v1, tolerance)
from protocol import score_depth

CONDITIONS = ("clean", "supported", "unsupported", "sham")
OCCLUDED = ("supported", "unsupported", "sham")
DEFAULT_ARMS = ("stock", "A0ft", "A1", "A2", "A5ab", "A3nb", "A3nbl05",
                "A2geo", "A5abgeo")
EXPECTED_PASSES_MASK = {"stock": False, "A0ft": False, "A1": False,
                        "A2": True, "A5ab": True, "A3nb": True,
                        "A3nbl05": True, "A2geo": True, "A5abgeo": True}
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_identity():
    try:
        head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", str(REPO), "status", "--porcelain"],
            text=True, stderr=subprocess.DEVNULL).strip())
        return dict(head=head, dirty=dirty)
    except Exception:
        return dict(head=None, dirty=None)


def load_mask(path):
    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.ndim == 3:
        mask = mask.any(axis=-1)
    return mask > 0


def target_prediction(path):
    with np.load(path) as z:
        depth = np.asarray(z["depth"])
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 3 or depth.shape[0] < 1:
        raise ValueError(f"{path}: expected [V,H,W] depth")
    return depth[0]


def score_failure_rows(case, condition, info, error, old_scale):
    """Keep every applicable region visible when a scale fit fails."""
    rows = []
    for region_name, mask, digest_key in (
            ("common", info["common"], "common_digest"),
            ("object", info["object"], "object_digest")):
        if region_name == "object" and not info["object_geometry"]:
            continue
        if mask is None:
            continue
        rows.append(dict(
            case=case, condition=condition, region=region_name,
            status="scale_failed", error=str(error),
            n_pixels=int(mask.sum()), n_valid_predictions=None,
            valid_prediction_rate=None,
            foreground_direction_error_rate=None,
            background_direction_error_rate=None,
            within_tolerance_rate=None, absrel=None,
            region_digest=info["info"][digest_key],
            scale=None, scale_existing=old_scale, scale_match=False,
            fixed_supported_scale=None))
    return rows


def check_run(arm, suite, run_path, source_clean, manifest_sha, n_all, n_supported):
    run = json.loads(run_path.read_text())
    info = dict(arm=arm, run_json=str(run_path), suite=run.get("suite"),
                manifest_sha_recorded=run.get("suite_manifest_sha256"),
                dtype=run.get("dtype"), passes_mask=run.get("passes_mask"))
    suite_name = Path(suite).name
    if run.get("suite") and Path(run["suite"]).name != suite_name:
        raise ValueError(f"{arm}: run suite {run['suite']} != {suite_name}")
    if run.get("suite_manifest_sha256") and run["suite_manifest_sha256"] != manifest_sha:
        raise ValueError(f"{arm}: run manifest digest does not match suite")
    if run.get("dtype") != "torch.bfloat16":
        raise ValueError(f"{arm}: unexpected dtype {run.get('dtype')}")
    if run.get("passes_mask") != EXPECTED_PASSES_MASK[arm]:
        raise ValueError(f"{arm}: passes_mask {run.get('passes_mask')} != "
                         f"{EXPECTED_PASSES_MASK[arm]}")
    if source_clean:
        if run.get("conditions") != ["supported"] or run.get("rows") != n_supported:
            raise ValueError(f"{arm}: source-clean run conditions/rows mismatch")
    elif run.get("rows") != n_all:
        raise ValueError(f"{arm}: run rows {run.get('rows')} != {n_all}")
    if source_clean:
        if "suite_manifest_sha256" not in run:
            raise ValueError(f"{arm}: source-clean run lacks manifest digest")
        ident = run_path.parent / "identity_posthoc.json"
        if not ident.exists():
            raise FileNotFoundError(ident)
        identity = json.loads(ident.read_text())
        if identity.get("identity_scope") != "posthoc":
            raise ValueError(f"{arm}: identity is not marked posthoc")
        info["identity_posthoc"] = str(ident)
        info["identity_scope"] = identity["identity_scope"]
        info["ckpt_sha256_posthoc"] = identity.get("ckpt", {}).get("sha256")
    return info


def check_reuse(arm, pred_root, cases):
    arm_dir = Path(pred_root) / arm
    reuse_path = arm_dir / "reuse.json"
    if not reuse_path.exists():
        raise FileNotFoundError(reuse_path)
    reuse = json.loads(reuse_path.read_text())
    counts = reuse.get("counts", {})
    for cond in ("clean", "unsupported", "sham"):
        if counts.get(cond) != len(cases):
            raise ValueError(f"{arm}: reuse count {cond}={counts.get(cond)} != {len(cases)}")
    missing = []
    for case in cases:
        for cond in ("clean", "unsupported", "sham"):
            path = arm_dir / case / f"{cond}.npz"
            if not path.is_symlink() or not path.exists():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError(f"{arm}: {len(missing)} missing/non-symlink reused files")
    files = reuse.get("files", [])
    sample = files[:3]
    for rec in sample:
        if sha256_file(rec["source"]) != rec["sha256"]:
            raise ValueError(f"{arm}: reuse digest mismatch for {rec['source']}")
    return dict(reuse_json=str(reuse_path), counts=counts,
                symlinks_checked=len(cases) * 3,
                sample_sha256_checked=len(sample))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True,
                   help="existing scores_<arm>.json directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    a = p.parse_args()
    suite = a.suite.resolve()
    pred_root = a.predictions.resolve()
    out = a.out.resolve()
    manifest_path = suite / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_sha = sha256_file(manifest_path)
    source_clean = "source_clean" in manifest.get("protocol", "")
    is_v1 = manifest.get("version", 5) < 6
    order = list(manifest["inference_frame_order"])
    if order[0] != manifest["chronological_target_frame"]:
        raise ValueError("target frame is not inference index 0")
    cases = sorted({row["case"] for row in manifest["rows"]})
    out.mkdir(parents=True, exist_ok=True)

    case_info = {}
    for case in cases:
        case_dir = suite / case
        with np.load(case_dir / "gt.npz") as z:
            depth = np.asarray(z["depth"], np.float32)
            target_region = np.asarray(z["target_region"], bool)
            control = np.asarray(z["control_region"], bool)
            object_region = np.asarray(z["object_region"], bool)
        g = depth[0]
        if is_v1:
            # v1 has no physical balloon/occluded-depth arrays.  The target
            # frame mask is the person+box occluder; T is behind it.
            target_mask = load_mask(case_dir / "supported" / "masks" / "000.png")
            for cond in OCCLUDED:
                if not np.array_equal(load_mask(case_dir / cond / "masks" / "000.png"),
                                      target_mask):
                    raise ValueError(f"{case}: target mask differs for {cond}")
            common, object_mask, info = evaluation_masks_v1(
                target_region, target_mask, g, object_region)
        else:
            with np.load(case_dir / "gt.npz") as z:
                occluded = np.stack([np.asarray(z[f"occluded_depth_{c}"], np.float32)[0]
                                     for c in OCCLUDED])
            if not np.array_equal(occluded[0], occluded[1]) or not np.array_equal(
                    occluded[0], occluded[2]):
                raise ValueError(f"{case}: occluded target depth differs across conditions")
            occ = occluded[0]
            balloon = load_mask(case_dir / "raw" / "supported" / "segmentation" / "000.png")
            exclusion = load_mask(case_dir / "supported" / "masks" / "000.png")
            for cond in OCCLUDED:
                if not np.array_equal(load_mask(case_dir / "raw" / cond /
                                                "segmentation" / "000.png"), balloon):
                    raise ValueError(f"{case}: target segmentation differs for {cond}")
                if not np.array_equal(load_mask(case_dir / cond / "masks" / "000.png"),
                                      exclusion):
                    raise ValueError(f"{case}: target exclusion mask differs for {cond}")
            common, object_mask, info = evaluation_masks(
                target_region, balloon, exclusion, g, occ, object_region)
        tau = tolerance(g)
        case_info[case] = dict(
            depth=g, control=control, target_region=target_region,
            object_region=object_region, common=common,
            object=object_mask if Path(case).name != "empty" else None,
            info=info, tau=tau,
            object_geometry=(Path(case).name != "empty"),
        )

    validation = dict(
        metric_version=METRIC_VERSION,
        suite=str(suite), predictions=str(pred_root),
        existing_scores=str(a.scores.resolve()),
        suite_manifest_sha256=manifest_sha,
        suite_protocol=manifest.get("protocol"), suite_version=manifest.get("version"),
        target_index=0, n_cases=len(cases),
        threshold=dict(absolute_m=TAU_ABS_M, relative=TAU_REL,
                       formula="max(0.10 m, 0.05 * D)"),
        cases={}, arms={}, checks={}, failures=[],
    )
    arms = list(a.arms)
    for arm in arms:
        run_path = pred_root / arm / "run.json"
        if not run_path.exists():
            raise FileNotFoundError(run_path)
        validation["arms"][arm] = check_run(
            arm, suite, run_path, source_clean, manifest_sha,
            len(manifest["rows"]),
            sum(1 for r in manifest["rows"] if r["condition"] == "supported"))
        if source_clean:
            validation["arms"][arm].update(check_reuse(arm, pred_root, cases))

    scale_max_diff = {arm: {c: 0.0 for c in CONDITIONS} for arm in arms}
    for arm in arms:
        existing = json.loads((a.scores / f"scores_{arm}.json").read_text())
        existing_by_case = {row["case"]: row for row in existing["rows"]}
        if set(existing_by_case) != set(cases):
            raise ValueError(f"{arm}: existing score cases differ from suite")
        rows = []
        for case in cases:
            info = case_info[case]
            scales = {}
            preds = {}
            for cond in CONDITIONS:
                pred_path = pred_root / arm / case / f"{cond}.npz"
                if not pred_path.exists():
                    raise FileNotFoundError(pred_path)
                pred = target_prediction(pred_path)
                preds[cond] = pred
                old_scale = existing_by_case[case]["scores"][cond].get("scale")
                try:
                    score = score_depth(pred, info["depth"], info["target_region"],
                                        info["control"])
                except Exception as exc:  # invalid prediction: keep failure visible
                    rows.extend(score_failure_rows(case, cond, info, exc,
                                                   old_scale))
                    continue
                diff = abs(score["scale"] - old_scale) if old_scale is not None else None
                if diff is not None:
                    scale_max_diff[arm][cond] = max(scale_max_diff[arm][cond], diff)
                    if diff > 1e-6:
                        raise ValueError(f"{arm}/{case}/{cond}: scale differs from "
                                         f"existing scores ({score['scale']} vs {old_scale})")
                scales[cond] = score["scale"]
            # Supported scale is the only fixed-scale anchor.
            anchor = scales.get("supported")
            for cond in CONDITIONS:
                if cond not in preds or cond not in scales:
                    continue
                pred = preds[cond]
                scale = scales[cond]
                calibrated = pred * scale
                for region_name, mask in (("common", info["common"]),
                                           ("object", info["object"])):
                    if region_name == "object" and not info["object_geometry"]:
                        continue
                    if mask is None:
                        continue
                    main = direction_metrics(info["depth"], calibrated, mask, info["tau"])
                    fixed = (direction_metrics(info["depth"], pred * anchor,
                                               mask, info["tau"])
                             if anchor is not None else None)
                    rows.append(dict(
                        case=case, condition=cond, region=region_name,
                        region_digest=info["info"]["common_digest" if region_name == "common"
                                                   else "object_digest"],
                        scale=scale,
                        scale_existing=existing_by_case[case]["scores"][cond].get("scale"),
                        scale_match=True,
                        **main,
                        fixed_supported_scale=fixed,
                    ))
        payload = dict(
            protocol=METRIC_VERSION, arm=arm, suite=str(suite),
            predictions=str(pred_root), suite_manifest_sha256=manifest_sha,
            suite_protocol=manifest.get("protocol"), target_index=0,
            threshold=dict(absolute_m=TAU_ABS_M, relative=TAU_REL,
                           formula="max(0.10 m, 0.05 * D)"),
            rows=rows,
        )
        (out / f"scores_{arm}.json").write_text(json.dumps(payload, indent=2))

    # Per-case selection records, including empty flags.
    for case in cases:
        info = case_info[case]
        rec = dict(case=case, **info["info"],
                   empty_common=bool(info["common"].sum() == 0),
                   empty_object=(None if info["object"] is None
                                 else bool(info["object"].sum() == 0)))
        validation["cases"][case] = rec
    checks = dict(
        common_equals_target_cases=sum(
            1 for c in cases if case_info[c]["info"]["n_common"] ==
            case_info[c]["info"]["n_target"]),
        empty_common_cases=[c for c in cases if case_info[c]["common"].sum() == 0],
        empty_object_cases=[c for c in cases
                            if case_info[c]["object"] is not None and
                            case_info[c]["object"].sum() == 0],
        scale_max_abs_diff=scale_max_diff,
        source_clean=source_clean,
        protocol_family=("v1" if is_v1 else "v2"),
    )
    if is_v1:
        checks["target_mask_consistent"] = True
        checks["target_not_in_mask_cases"] = sum(
            1 for c in cases if case_info[c]["info"]["target_not_in_mask"] > 0)
    else:
        checks["target_segmentation_mask_depth_consistent"] = True
    validation["checks"] = checks
    evaluation_region = (
        "E_common = target_region & supported/masks/000.png & valid(D); "
        "E_object = E_common & object_region"
        if is_v1 else
        "E_common = target_region & balloon & input_exclusion & "
        "valid(D,D_occ) & (D-D_occ > tau); "
        "E_object = E_common & object_region")
    protocol = dict(
        metric_version=METRIC_VERSION,
        threshold=dict(absolute_m=TAU_ABS_M, relative=TAU_REL,
                       formula="max(0.10 m, 0.05 * D)"),
        evaluation_region=evaluation_region,
        protocol_family=("v1" if is_v1 else "v2"),
        scale_method="per-case/per-condition median(GT/pred) on original control_region",
        fixed_scale="supported condition scale of the same case/arm",
        invalid_policy=("empty/invalid predictions are marked; invalid rows and "
                        "empty regions never receive zero error or a shrunken denominator"),
        aggregation=("case-equal mean; seed-cluster paired bootstrap, 2000 reps, "
                     "fixed RNG seed; no pixel-level independence"),
        suite=str(suite), predictions=str(pred_root),
        existing_scores=str(a.scores.resolve()),
        suite_manifest_sha256=manifest_sha,
        suite_protocol=manifest.get("protocol"), suite_version=manifest.get("version"),
        target_index=0, arms=arms, conditions=list(CONDITIONS),
        script_sha256={name: sha256_file(HERE / name)
                       for name in ("score_foreground_direction.py",
                                    "foreground_direction.py", "protocol.py")},
        repo_git=git_identity(),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    (out / "validation.json").write_text(json.dumps(validation, indent=2))
    print(json.dumps(dict(out=str(out), arms=len(arms), cases=len(cases),
                          common_equals_target=validation["checks"][
                              "common_equals_target_cases"],
                          empty_common=len(validation["checks"]["empty_common_cases"]),
                          empty_object=len(validation["checks"]["empty_object_cases"])),
                     indent=2))


if __name__ == "__main__":
    main()
