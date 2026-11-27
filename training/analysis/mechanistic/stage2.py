"""Stage 2: attention, token representation and residual-stream analysis.

One arm is loaded per process; the same frozen Bonn v2 sample is used for every
arm.  The analysis hooks are attached only around the forward pass and are
removed afterwards; they do not modify the model or its outputs.

Example smoke:
  python training/analysis/mechanistic/stage2.py --arm A2 --limit 1 --out-dir ...
Full n10 dynamic set:
  python training/analysis/mechanistic/stage2.py --arm A2 --all --out-dir ...
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(REPO / "training"), str(REPO / "training" / "eval"),
                str(REPO / "training" / "eval" / "bonn"), str(HERE)]

import bonn_io
import bonn_dynamic as bd
import v2_results as bres
import windows as bw
from common import (BONN_CACHE, BONN_MANIFEST, OUT_ROOT, RUN_DIR, ckpt_path, ensure_out,
                    read_json, stage2_samples, write_json)
from capture import (PATCH_START, SampleContext, attach_attention, attach_features,
                     attach_modulation, close_handles)
from runner import load_for_eval


def _sha256_bytes(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    return x


def _resize_bool(a, h, w):
    import cv2
    return cv2.resize(a.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0


def build_sample(v: dict, tier: int, root: Path) -> tuple[SampleContext, np.ndarray, np.ndarray, dict]:
    t = v["tiers"][str(tier)]
    cache_path = Path(v["cache"]["path"])
    if not cache_path.is_absolute():
        cache_path = REPO / cache_path
    cache = bw.load_window_cache(cache_path, v["cache"]["hash"])
    cf = [int(x) for x in cache["frames"]]
    pos = [cf.index(int(f)) for f in t["frames"]]
    c = bd.tier_cache(cache, pos)
    frames = [bonn_io.Frame(ts, str(Path(root) / str(rgb)), "", T)
              for ts, rgb, T in zip(c["ts"], c["rgb"], c["T_gt_cam"])]
    rgbs = [bonn_io.read_rgb(f) for f in frames]
    ims, ms = bd.preprocess(rgbs, c["M_dyn"])
    S, H, W, _ = ims.shape
    Hp, Wp = H // 14, W // 14
    P = PATCH_START + Hp * Wp
    mt = torch.from_numpy(ms.astype(np.float32))[:, None]
    m_patch = F.avg_pool2d(mt, kernel_size=14, stride=14).flatten(1).numpy()
    vis = np.stack([_resize_bool(c["V_vis"][i] & ~c["M_dyn"][i], H, W) for i in range(S)])
    vis_patch = F.avg_pool2d(torch.from_numpy(vis.astype(np.float32))[:, None],
                             kernel_size=14, stride=14).flatten(1).numpy() > 0.5
    ctx = SampleContext(seq=v["seq"], arm="", tier=tier, S=S, H=H, W=W, patch=14,
                        Hp=Hp, Wp=Wp, P=P, m_patch=m_patch, visible_patch=vis_patch,
                        rgb_paths=[str(rgb) for rgb in c["rgb"]],
                        frame_ids=[int(x) for x in t["frames"]])
    return ctx, ims, ms, c


@torch.no_grad()
def run_model(model, passes_mask, ims, ms, fill, device, dtype):
    x = np.array(ims, copy=True)
    if fill is not None:
        x[ms] = np.asarray(fill, dtype=x.dtype)
    images = torch.from_numpy(x).permute(0, 3, 1, 2)[None].to(device)
    pm = None
    if passes_mask:
        pm_np = ms if fill is not None else np.zeros_like(ms)
        pm = torch.from_numpy(pm_np.astype(np.float32))[None, :, None].to(device)
    with torch.cuda.amp.autocast(dtype=dtype):
        pred = model(images=images, pixel_mask=pm, query_points=None)
    return pred, images, pm


def _pred_fingerprint(pred):
    z = pred.get("depth")
    p = pred.get("pose_enc")
    return dict(depth_shape=list(z.shape) if z is not None else None,
                pose_shape=list(p.shape) if p is not None else None,
                depth_sha256=_sha256_bytes(z.float().cpu().numpy()) if z is not None else None,
                pose_sha256=_sha256_bytes(p.float().cpu().numpy()) if p is not None else None)


def _npz_save(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})


def _modulation_payload(m, prefix):
    """Split ModulationCapture result into JSON-safe stats and arrays."""
    import json
    stats = {}
    arrays = {}
    for k, v in m.items():
        if k == "selected_meta":
            stats[k] = [[str(x[0]), int(x[1])] for x in v]
        elif k.startswith("channel_") or k.startswith("selected_"):
            arrays[k] = v
        elif isinstance(v, dict):
            stats[k] = v
        elif isinstance(v, (int, float, str)) or v is None:
            stats[k] = v
        else:
            stats[k] = json.loads(json.dumps(v, default=float))
    return stats, arrays


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("A1", "A2", "A5", "A2b"))
    ap.add_argument("--tier", type=int, default=10)
    ap.add_argument("--all", action="store_true", help="all dynamic videos at this tier")
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default=str(OUT_ROOT))
    ap.add_argument("--root", default=bonn_io.DEFAULT_ROOT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp16"))
    ap.add_argument("--query-n", type=int, default=512)
    ap.add_argument("--selected-n", type=int, default=8)
    ap.add_argument("--check-noop", action="store_true", help="verify zero-mask no-op on the first sample")
    ap.add_argument("--run-id", default="formal_v1", help="logical run identity; smoke and formal runs must differ")
    args = ap.parse_args()
    if args.dtype != "bf16" or not torch.cuda.is_bf16_supported():
        raise SystemExit("use bf16 on A40/L20; fp16 is not supported for this analysis")
    out = ensure_out(args.out_dir)
    manifest = read_json(BONN_MANIFEST)
    vids = stage2_samples(manifest, args.tier)
    if args.samples:
        wanted = set(args.samples)
        vids = [v for v in vids if v["seq"] in wanted]
    if args.limit:
        vids = vids[:args.limit]
    if not vids:
        raise SystemExit("no samples selected")
    arm = args.arm
    ckpt = str(ckpt_path(arm, "p2"))
    ablation = {"A1": "A1", "A2": "A2", "A5": "A5_attnbias", "A2b": "A2b"}[arm]
    wrapped, cfg, passes_mask = load_for_eval(ckpt, ablation, device=args.device)
    model = wrapped.model.eval()
    dtype = torch.bfloat16
    run_meta = dict(
        arm=arm, ablation=ablation, ckpt=ckpt, tier=args.tier, run_id=args.run_id,
        n_samples=len(vids), samples=[v["seq"] for v in vids],
        passes_mask=passes_mask, dtype="bf16", device=args.device,
        query_n=args.query_n, selected_n=args.selected_n,
        config={k: cfg.model.get(k) for k in ("use_mask_encoder", "mask_encoder_mode",
                                              "use_attn_bias", "attn_bias_shape")},
        status="running", n_completed=0,
        start_time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    run_path = out / "stage2" / "runs" / f"{arm}_n{args.tier}_{args.run_id}.json"
    write_json(run_path, run_meta)
    t0 = time.time()
    for i, v in enumerate(vids):
        ctx, ims, ms, c = build_sample(v, args.tier, Path(args.root))
        ctx.arm = arm
        ctx.query_n = args.query_n
        ctx.selected_n = args.selected_n
        # Masked condition: mean-fill plus the real exclusion mask.
        att, ha = attach_attention(model, ctx)
        feat = attach_features(model, ctx)
        hf = feat._handles
        mod = attach_modulation(model, ctx)
        hm = mod._handles
        try:
            pred, _, _ = run_model(model, passes_mask, ims, ms, bd.MEAN_FILL, args.device, dtype)
        finally:
            close_handles(ha); close_handles(hf); close_handles(hm)
        att_stats = att.stats()
        att_sel = {}
        for typ, recs in att.selected.items():
            for key, rec in recs.items():
                att_sel[f"{typ}/{key}/index"] = rec["index"]
                att_sel[f"{typ}/{key}/prob"] = rec["prob"]
        _npz_save(out / "stage2" / "attention" / arm / f"{v['seq']}.npz", **att_sel)
        write_json(out / "stage2" / "attention" / arm / f"{v['seq']}.json", _jsonable(dict(
            seq=v["seq"], arm=arm, tier=args.tier, ctx=dict(
                S=ctx.S, H=ctx.H, W=ctx.W, Hp=ctx.Hp, Wp=ctx.Wp, P=ctx.P,
                frame_ids=ctx.frame_ids, rgb_paths=ctx.rgb_paths),
            attention=att_stats, selected={k: {kk: vv for kk, vv in v.items()
                                                if kk != "prob" and kk != "index"}
                                           for k, v in att.selected.items()},
            raw_pred=_pred_fingerprint(pred))))
        # Features: masked and clean runs.
        fstats_m, fsel_m = feat.stats, dict(feat.selected)
        feat.close()
        feat_clean = attach_features(model, ctx)
        hf2 = feat_clean._handles
        try:
            pred_clean, _, _ = run_model(model, passes_mask, ims, ms, None, args.device, dtype)
        finally:
            close_handles(hf2)
        fstats_c, fsel_c = feat_clean.stats, dict(feat_clean.selected)
        feat_clean.close()
        _npz_save(out / "stage2" / "features" / arm / f"{v['seq']}_masked.npz",
                  **{f"sel/{k}": vv for k, vv in fsel_m.items() if not k.endswith("/meta")})
        _npz_save(out / "stage2" / "features" / arm / f"{v['seq']}_clean.npz",
                  **{f"sel/{k}": vv for k, vv in fsel_c.items() if not k.endswith("/meta")})
        write_json(out / "stage2" / "features" / arm / f"{v['seq']}.json", _jsonable(dict(
            seq=v["seq"], arm=arm, tier=args.tier,
            masked=fstats_m, clean=fstats_c,
            pred_masked=_pred_fingerprint(pred), pred_clean=_pred_fingerprint(pred_clean),
            selected_meta={k: [[str(x[0]), int(x[1])] for x in vv]
                           for k, vv in fsel_m.items() if k.endswith("/meta")})))
        if mod.result is not None:
            stats, arrays = _modulation_payload(mod.result, "film")
            _npz_save(out / "stage1" / "film" / "modulation" / arm / f"{v['seq']}.npz", **arrays)
            write_json(out / "stage1" / "film" / "modulation" / arm / f"{v['seq']}.json",
                       dict(seq=v["seq"], arm=arm, tier=args.tier, **stats))
        elif arm in ("A2", "A2b"):
            raise RuntimeError(f"{arm}: modulation capture was not populated")
        if args.check_noop and i == 0:
            # Same clean inputs, mask-aware arm: zero mask must equal omitted mask.
            # Keep only the CPU depth from the first run; retaining both full prediction
            # dictionaries in GPU memory pushes the 24G analysis job over the limit.
            del pred, pred_clean
            torch.cuda.empty_cache()
            p0, _, _ = run_model(model, passes_mask, ims, ms, None, args.device, dtype)
            d0 = p0["depth"].float().cpu()
            del p0
            torch.cuda.empty_cache()
            x = np.array(ims, copy=True)
            images = torch.from_numpy(x).permute(0, 3, 1, 2)[None].to(args.device)
            pm = torch.zeros((1, ctx.S, 1, ctx.H, ctx.W), device=args.device)
            with torch.cuda.amp.autocast(dtype=dtype):
                p1 = model(images=images, pixel_mask=pm, query_points=None)
            diff = float((d0 - p1["depth"].float().cpu()).abs().max())
            del d0, p1, images, pm
            torch.cuda.empty_cache()
            write_json(out / "stage2" / "checks" / f"{arm}_zero_mask_noop.json",
                       dict(max_abs_depth_diff=diff, passes_mask=passes_mask,
                            note="A1/A5 have no mask encoder; A2/A2b zero-mask FiLM is a no-op"))
        print(f"[{arm} {i + 1}/{len(vids)}] {v['seq']} n={ctx.S} "
              f"attn_layers={len(att_stats)} elapsed={time.time() - t0:.0f}s", flush=True)
        if "pred" in locals():
            del pred
        if "pred_clean" in locals():
            del pred_clean
        del ims, ms, c, ctx
        torch.cuda.empty_cache()
    run_meta.update(status="complete", n_completed=len(vids),
                    completed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    write_json(run_path, run_meta)
    print(f"[done] {arm} {len(vids)} samples -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
