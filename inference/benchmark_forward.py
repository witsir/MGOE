#!/usr/bin/env python
"""Minimal inference-cost benchmark for VGGT and the MGOE/FiLM arm.

Scope (deliberately narrow, matching the supplement TODO):
  * one 24-view sample, batch size one, evaluation image size 518x392 (Bonn);
  * model forward only: no checkpoint loading, preprocessing, host-device
    transfer, or post-hoc RGB fusion inside the timed region;
  * eval/no-grad, bf16 autocast, 10 warm-up passes, 50 timed passes, each
    timed pass followed by ``torch.cuda.synchronize()``;
  * peak allocated GPU memory over the timed passes;
  * a separate untimed forward after the peak measurement checks output shapes
    and finiteness, so validation allocations do not enter the reported peak.

Run one arm per process so the two models never share an allocator:

  python inference/benchmark_forward.py run --arm stock --out stock.json
  python inference/benchmark_forward.py run --arm film  --out film.json
  python inference/benchmark_forward.py merge --stock stock.json \
      --film film.json --out inference_cost.json

Checkpoint paths may be absolute; the worktree does not carry the ignored
``training/logs`` or ``training/vggt_ckpt`` directories.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from inference.predictor import OccamPredictor  # noqa: E402

SCHEMA = "occam_forward_benchmark_v1"
DEFAULT_STOCK_CKPT = REPO_ROOT / "training/vggt_ckpt/vggt_1b.pt"
DEFAULT_FILM_CKPT = REPO_ROOT / "training/logs/r1_A2_p2/ckpts/checkpoint.pt"


def _sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _gpu_info() -> dict:
    props = torch.cuda.get_device_properties(0)
    info = {
        "name": torch.cuda.get_device_name(0),
        "total_memory_gib": props.total_memory / 2**30,
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
    }
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        info["nvidia_smi"] = out
    except (OSError, subprocess.CalledProcessError):
        pass
    return info


def _environment() -> dict:
    env = {
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_node": os.environ.get("SLURMD_NODENAME"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": _gpu_info(),
    }
    return env


def _make_input(frames: int, height: int, width: int, seed: int, device: str):
    """Fixed synthetic input with the evaluation shape; content does not affect cost."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    images_cpu = torch.rand((1, frames, 3, height, width), generator=gen, dtype=torch.float32)
    digest = hashlib.sha256(images_cpu.numpy().tobytes()).hexdigest()
    images = images_cpu.to(device=device, non_blocking=False)
    del images_cpu
    return images, digest


def _run_forward(model, images, pixel_mask, amp: str):
    enabled = amp == "bf16"
    dtype = torch.bfloat16 if enabled else torch.float32
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=enabled):
            return model(images=images, pixel_mask=pixel_mask, query_points=None)


def _stats(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean_s": statistics.fmean(values),
        "median_s": statistics.median(values),
        "std_s": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min_s": min(values),
        "max_s": max(values),
        "p90_s": sorted(values)[max(0, int(round(0.9 * len(values))) - 1)],
    }


def run_one(args) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; submit this on a GPU allocation")
    if args.amp not in ("bf16", "off"):
        raise SystemExit("only bf16 or off is allowed (fp16 is disabled)")

    arm = args.arm
    if arm == "stock":
        ckpt = Path(args.stock_ckpt)
        ablation = "A0_ft"
    elif arm == "film":
        ckpt = Path(args.film_ckpt)
        ablation = "A2"
    else:
        raise SystemExit(f"unknown arm: {arm}")
    if not ckpt.is_file():
        raise SystemExit(f"checkpoint not found: {ckpt}")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False

    predictor = OccamPredictor(
        ckpt=str(ckpt),
        ablation=ablation,
        config="default",
        device="cuda",
        amp=args.amp,
    )
    model = predictor.model
    model.eval()

    images, input_sha256 = _make_input(
        args.frames, args.height, args.width, args.seed, device="cuda"
    )
    pixel_mask = None
    if predictor.passes_mask:
        # Clean-input eval semantics: the FiLM arm still runs its mask encoder on zeros.
        pixel_mask = torch.zeros(
            (1, args.frames, 1, args.height, args.width),
            device="cuda",
            dtype=torch.float32,
        )

    for _ in range(args.warmup):
        out = _run_forward(model, images, pixel_mask, args.amp)
        del out
    torch.cuda.synchronize()
    gc.collect()

    torch.cuda.reset_peak_memory_stats()
    times: list[float] = []
    for _ in range(args.iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = _run_forward(model, images, pixel_mask, args.amp)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        # Drop the previous output before the next forward so the peak does not
        # include two consecutive outputs.
        del out

    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30

    # Validity is checked in a separate untimed forward after the peak is read,
    # so this allocation cannot enter the reported peak.
    out = _run_forward(model, images, pixel_mask, args.amp)
    depth = out["depth"]
    depth_conf = out["depth_conf"]
    pose_enc = out["pose_enc"]
    finite = bool(
        torch.isfinite(depth).all()
        and torch.isfinite(depth_conf).all()
        and torch.isfinite(pose_enc).all()
    )
    del out

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    record = {
        "schema": SCHEMA,
        "created_at": _now(),
        "environment": _environment(),
        "config": {
            "arm": arm,
            "ablation": ablation,
            "checkpoint": str(ckpt.resolve()),
            "checkpoint_bytes": ckpt.stat().st_size,
            "checkpoint_mtime_utc": datetime.fromtimestamp(
                ckpt.stat().st_mtime, tz=timezone.utc
            ).isoformat(timespec="seconds"),
            "checkpoint_sha256": _sha256(ckpt),
            "frames": args.frames,
            "height": args.height,
            "width": args.width,
            "batch_size": 1,
            "image_shape": list(images.shape),
            "input": "deterministic uniform [0,1), fixed across passes",
            "input_sha256": input_sha256,
            "seed": args.seed,
            "pixel_mask": "zeros" if pixel_mask is not None else None,
            "amp": args.amp,
            "warmup": args.warmup,
            "timed_passes": args.iters,
            "cuda_synchronize": True,
            "grad": False,
            "output_validation": "separate untimed forward after peak measurement",
            "timing_scope": (
                "model forward only; excludes checkpoint loading, preprocessing, "
                "host-device transfer, and post-hoc RGB fusion"
            ),
        },
        "model": {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "arm_flags": predictor.arm_flags,
        },
        "result": {
            "times_s": times,
            "stats": _stats(times),
            "peak_allocated_gib": peak_alloc,
            "peak_reserved_gib": peak_reserved,
            "output_shapes": {
                "depth": list(depth.shape),
                "depth_conf": list(depth_conf.shape),
                "pose_enc": list(pose_enc.shape),
            },
            "outputs_finite": finite,
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(record, f, indent=2, sort_keys=False)
        f.write("\n")
    print(
        f"[{arm}] mean={record['result']['stats']['mean_s']:.4f}s "
        f"median={record['result']['stats']['median_s']:.4f}s "
        f"peak={peak_alloc:.2f}GiB -> {out_path}"
    )


def _check_compatible(a: dict, b: dict) -> None:
    keys = ("frames", "height", "width", "batch_size", "amp", "warmup", "timed_passes")
    for key in keys:
        if a["config"][key] != b["config"][key]:
            raise SystemExit(f"incompatible runs: {key} differs")
    for key in ("name", "total_memory_gib"):
        if a["environment"]["gpu"][key] != b["environment"]["gpu"][key]:
            raise SystemExit(f"incompatible runs: GPU {key} differs")
    for key in ("torch", "cuda"):
        if a["environment"][key] != b["environment"][key]:
            raise SystemExit(f"incompatible runs: {key} differs")
    for key in ("image_shape", "input_sha256", "seed"):
        if a["config"][key] != b["config"][key]:
            raise SystemExit(f"incompatible runs: {key} differs")


def merge(args) -> None:
    stock = json.loads(Path(args.stock).read_text())
    film = json.loads(Path(args.film).read_text())
    if stock["config"]["arm"] != "stock" or film["config"]["arm"] != "film":
        raise SystemExit("expected one stock record and one film record")
    _check_compatible(stock, film)

    combined = {
        "schema": SCHEMA + "_combined",
        "created_at": _now(),
        "environment": stock["environment"],
        "config": {
            k: v
            for k, v in stock["config"].items()
            if k
            not in (
                "arm",
                "ablation",
                "checkpoint",
                "checkpoint_bytes",
                "checkpoint_mtime_utc",
                "checkpoint_sha256",
                "pixel_mask",
            )
        },
        "arms": [stock, film],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(combined, f, indent=2, sort_keys=False)
        f.write("\n")
    for rec in (stock, film):
        s = rec["result"]["stats"]
        print(
            f"{rec['config']['arm']:5s} mean={s['mean_s']:.4f}s "
            f"median={s['median_s']:.4f}s peak={rec['result']['peak_allocated_gib']:.2f}GiB"
        )
    print(f"combined -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="benchmark one arm in a fresh process")
    run.add_argument("--arm", choices=("stock", "film"), required=True)
    run.add_argument("--stock-ckpt", default=str(DEFAULT_STOCK_CKPT))
    run.add_argument("--film-ckpt", default=str(DEFAULT_FILM_CKPT))
    run.add_argument("--frames", type=int, default=24)
    run.add_argument("--height", type=int, default=392)
    run.add_argument("--width", type=int, default=518)
    run.add_argument("--amp", choices=("bf16", "off"), default="bf16")
    run.add_argument("--warmup", type=int, default=10)
    run.add_argument("--iters", type=int, default=50)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--out", required=True)
    run.set_defaults(func=run_one)

    mg = sub.add_parser("merge", help="validate and combine two raw records")
    mg.add_argument("--stock", required=True)
    mg.add_argument("--film", required=True)
    mg.add_argument("--out", required=True)
    mg.set_defaults(func=merge)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
