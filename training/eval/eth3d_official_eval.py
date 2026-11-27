"""ETH3D 官方 Multi-View Evaluation 的调用封装。

官方程序：ETH3D/multi-view-evaluation（commit 0daa4f4d），输入
  --reconstruction_ply_path      对齐后的 reconstruction PLY
  --ground_truth_mlp_path        官方 eval scan_alignment.mlp（含多 scan 变换）
固定参数（与官方 README / 论文口径一致，显式记录）：
  tolerances = 0.01,0.02,0.05,0.1,0.2,0.5 m
  voxel_size = 0.01 m
  beam_start_radius_meters = 0.001125 m
  beam_divergence_halfangle_deg = 0.011
官方输出为 [0,1] 的 Completeness / Accuracy / F1；本模块同时保存 fraction 与
百分比（×100），但绝不把官方百分比与 VGGT-style Chamfer 距离混在同一列。

单 scene CLI（Gate C 直接用 C++ 与 wrapper 对照）：
  python eval/eth3d_official_eval.py \
      --evaluator /path/ETH3DMultiViewEvaluation \
      --reconstruction-ply rec.ply \
      --ground-truth-mlp /path/scan_alignment.mlp \
      --out result.json --log run.log
"""

import argparse
import json
import os
import subprocess
import time

import numpy as np

TOLERANCES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
VOXEL_SIZE = 0.01
BEAM_START_RADIUS_METERS = 0.001125
BEAM_DIVERGENCE_HALFANGLE_DEG = 0.011


def parse_stdout(stdout):
    out = {}
    for line in stdout.splitlines():
        line = line.strip()
        for key in ("Tolerances", "Completenesses", "Accuracies", "F1-scores"):
            if line.startswith(key + ":"):
                vals = [float(x) for x in line.split(":", 1)[1].split()]
                if len(vals) != len(TOLERANCES):
                    raise ValueError(f"official evaluator {key} has {len(vals)} values: {line}")
                out[key.lower()] = vals
    missing = {"tolerances", "completenesses", "accuracies", "f1-scores"} - set(out)
    if missing:
        raise ValueError(f"official evaluator output missing {missing}")
    if not np.allclose(out["tolerances"], TOLERANCES):
        raise ValueError(f"official evaluator tolerances {out['tolerances']} != {TOLERANCES}")
    return out


def run_official_evaluator(evaluator, reconstruction_ply, ground_truth_mlp,
                           workers=-1, timeout=1800.0, env=None):
    """调用官方 C++ evaluator；返回 dict（含 raw fractions、百分比、命令、stdout/stderr）。"""
    if not evaluator or not os.path.exists(evaluator):
        raise FileNotFoundError(f"official evaluator not found: {evaluator}")
    if not os.path.exists(reconstruction_ply):
        raise FileNotFoundError(reconstruction_ply)
    if not os.path.exists(ground_truth_mlp):
        raise FileNotFoundError(ground_truth_mlp)
    cmd = [
        os.path.abspath(evaluator),
        "--reconstruction_ply_path", os.path.abspath(reconstruction_ply),
        "--ground_truth_mlp_path", os.path.abspath(ground_truth_mlp),
        "--tolerances", ",".join(str(x) for x in TOLERANCES),
        "--voxel_size", str(VOXEL_SIZE),
        "--beam_start_radius_meters", str(BEAM_START_RADIUS_METERS),
        "--beam_divergence_halfangle_deg", str(BEAM_DIVERGENCE_HALFANGLE_DEG),
    ]
    e = os.environ.copy()
    if env:
        e.update({k: str(v) for k, v in env.items()})
    if workers and workers > 0:
        e["OMP_NUM_THREADS"] = str(workers)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=e, timeout=timeout)
    rec = dict(
        command=cmd, returncode=proc.returncode, elapsed_s=time.time() - t0,
        stdout=proc.stdout, stderr=proc.stderr,
        tolerances=list(TOLERANCES), voxel_size=VOXEL_SIZE,
        beam_start_radius_meters=BEAM_START_RADIUS_METERS,
        beam_divergence_halfangle_deg=BEAM_DIVERGENCE_HALFANGLE_DEG,
        evaluator=cmd[0],
    )
    if proc.returncode == 0:
        parsed = parse_stdout(proc.stdout)
        acc = np.asarray(parsed["accuracies"], np.float64)
        comp = np.asarray(parsed["completenesses"], np.float64)
        f1 = np.asarray(parsed["f1-scores"], np.float64)
        f1_recalc = np.where(acc + comp > 0, 2 * acc * comp / np.maximum(acc + comp, 1e-12), 0.0)
        rec.update(
            accuracy=acc.tolist(), completeness=comp.tolist(), f1=f1.tolist(),
            accuracy_pct=(100 * acc).tolist(), completeness_pct=(100 * comp).tolist(),
            f1_pct=(100 * f1).tolist(),
            f1_recalc=(f1_recalc.tolist()),
            f1_recalc_max_abs_diff=float(np.max(np.abs(f1 - f1_recalc))),
        )
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--evaluator", default=os.environ.get("OCCAM_ETH3D_EVALUATOR", ""))
    p.add_argument("--reconstruction-ply", required=True)
    p.add_argument("--ground-truth-mlp", required=True)
    p.add_argument("--workers", type=int, default=-1)
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--out", default="")
    p.add_argument("--log", default="")
    args = p.parse_args()
    rec = run_official_evaluator(
        args.evaluator, args.reconstruction_ply, args.ground_truth_mlp,
        workers=args.workers, timeout=args.timeout,
    )
    if args.log:
        os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
        with open(args.log, "w") as f:
            f.write("COMMAND: " + " ".join(rec["command"]) + "\n")
            f.write("RETURNCODE: %d\n" % rec["returncode"])
            f.write("\n--- STDOUT ---\n" + rec["stdout"])
            f.write("\n--- STDERR ---\n" + rec["stderr"])
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(rec, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: rec.get(k) for k in ("returncode", "elapsed_s", "accuracy_pct",
                                              "completeness_pct", "f1_pct", "f1_recalc_max_abs_diff")},
                     indent=1, ensure_ascii=False))
    return 0 if rec["returncode"] == 0 else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
