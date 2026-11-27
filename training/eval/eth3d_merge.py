"""Merge per-scene ETH3D v2 metric JSONs into one task JSON.

The full ETH3D v2 run splits metrics by scene so that a slow scene cannot make the
13-scene task time out.  Each per-scene JSON is produced by
``eth3d_pointmap.py --stage metrics --scenes <scene>``.  This module combines the
13 scene records and recomputes exactly the same summary fields as the 13-scene
run, so the ledger and the check schema are unchanged.

Usage (from training/):
  python eval/eth3d_merge.py \
      --inputs ../output/static_eval/eth3d_v2/n10_s0/stock/courtyard.json ... \
      --out ../output/static_eval/eth3d_v2/n10_s0/stock.json
"""

import argparse
import json
import os

import numpy as np

try:
    from eth3d_official_eval import TOLERANCES
except ImportError:  # when imported as training.eval.eth3d_merge
    from .eth3d_official_eval import TOLERANCES

_META_KEYS = (
    "benchmark", "split", "ckpt", "ablation", "passes_mask", "seed",
    "num_views", "view_seed", "gt_cache", "official_root", "tolerances",
    "voxel_size", "beam_start_radius_meters", "beam_divergence_halfangle_deg",
)
SCENES_13 = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow",
             "office", "pipes", "playground", "relief", "relief_2", "terrace", "terrains"]
SCENES_N31 = ["courtyard", "delivery_area", "electro", "facade", "kicker",
              "playground", "relief", "relief_2", "terrains"]


def _load(paths):
    parts = []
    for path in paths:
        with open(path) as f:
            parts.append(json.load(f))
    if not parts:
        raise ValueError("no inputs")
    first = parts[0]
    for path, part in zip(paths, parts):
        if part.get("benchmark") != "eth3d_v2":
            raise ValueError(f"{path}: benchmark {part.get('benchmark')!r} != 'eth3d_v2'")
        for key in _META_KEYS:
            if part.get(key) != first.get(key):
                raise ValueError(f"{path}: metadata {key} differs: {part.get(key)!r} != {first.get(key)!r}")
        if part.get("failed"):
            raise ValueError(f"{path}: failed scenes {part['failed']}")
        if len(part.get("per_scene", {})) != 1:
            raise ValueError(f"{path}: expected exactly one per_scene record")
    return first, parts


def merge_parts(parts, paths=None):
    """Combine already-parsed per-scene task JSONs and recompute the summary."""
    if not parts:
        raise ValueError("no inputs")
    first = parts[0]
    for i, part in enumerate(parts):
        where = paths[i] if paths else f"input[{i}]"
        if part.get("benchmark") != "eth3d_v2":
            raise ValueError(f"{where}: benchmark {part.get('benchmark')!r} != 'eth3d_v2'")
        for key in _META_KEYS:
            if part.get(key) != first.get(key):
                raise ValueError(f"{where}: metadata {key} differs: {part.get(key)!r} != {first.get(key)!r}")
        if part.get("failed"):
            raise ValueError(f"{where}: failed scenes {part['failed']}")
        if len(part.get("per_scene", {})) != 1:
            raise ValueError(f"{where}: expected exactly one per_scene record")
    per_scene = {}
    for part in parts:
        per_scene.update(part["per_scene"])
    if len(per_scene) != len(parts):
        raise ValueError(f"duplicate scene records: {len(per_scene)} scenes from {len(parts)} inputs")

    def macro(metric):
        vals = [r["vggt"][metric] for r in per_scene.values()]
        return float(np.mean(vals)) if vals else None

    summary = dict(
        num_scenes=len(per_scene), failed_scenes=[],
        vggt=dict(acc_m=macro("acc_m"), comp_m=macro("comp_m"), overall_m=macro("overall_m")),
    )
    for key in ("acc_m", "comp_m", "overall_m"):
        summary[f"vggt_{key}"] = summary["vggt"][key]
    official = {}
    for key in ("accuracy_pct", "completeness_pct", "f1_pct"):
        vals = [r["official"].get(key) for r in per_scene.values() if key in r["official"]]
        if len(vals) != len(per_scene):
            missing = [s for s, r in per_scene.items() if key not in r["official"]]
            raise ValueError(f"official {key} missing for scenes {missing}")
        official[key] = np.mean(np.asarray(vals, np.float64), axis=0).tolist()
        for i, tol in enumerate(TOLERANCES):
            summary[f"official_{key}@{tol}"] = float(official[key][i])
    summary["official"] = official

    out = dict(first)
    out["failed"] = []
    out["summary"] = summary
    out["per_scene"] = per_scene
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--expect-scenes", nargs="*", default=None,
                   help="要求恰好包含这些 scene（默认 13 个 ETH3D training scenes）")
    args = p.parse_args()
    first, parts = _load(args.inputs)
    out = merge_parts(parts, args.inputs)
    expected = args.expect_scenes
    if expected is None:
        expected = SCENES_N31 if first.get("num_views") == 31 else SCENES_13
    if sorted(out["per_scene"]) != sorted(expected):
        missing = sorted(set(expected) - set(out["per_scene"]))
        extra = sorted(set(out["per_scene"]) - set(expected))
        raise ValueError(f"scene set mismatch; missing={missing} extra={extra}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(dict(out=args.out, num_scenes=out["summary"]["num_scenes"],
                          vggt=out["summary"]["vggt"],
                          failed=out["failed"]), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
