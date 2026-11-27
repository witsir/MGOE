"""Exact GT-support labels for selected attention queries.

For a query patch, take its static depth D_s, back-project it with the GT camera,
project it into every other input frame, and mark the 14x14 patch around a
visible, unmasked, depth-consistent projection as supporting.  This is stricter
than the cache's R mask (which is defined on the target frame only).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(REPO / "training"), str(REPO / "training" / "eval"),
                str(REPO / "training" / "eval" / "bonn"), str(HERE)]

import bonn_io
import bonn_dynamic as bd
import gt as bgt
import windows as bw
from common import BONN_MANIFEST, OUT_ROOT, ensure_out, read_json, write_json
from capture import PATCH_START


def _patch_center(p, Hp, Wp, H, W, S):
    # p is a patch index in the preprocessed [H,W] grid; cache depth is the
    # original Bonn [480,640] grid.  Map the patch centre back before reading D_s.
    r, c = divmod(int(p), Wp)
    x = (c * 14 + 7) * (bonn_io.W / W)
    y = (r * 14 + 7) * (bonn_io.H / H)
    return int(round(x)), int(round(y))


def _projection_patch(u, v, ctx_meta):
    """Original Bonn pixel -> preprocessed 14x14 patch coordinates."""
    pc = int(u * ctx_meta["W"] / bonn_io.W // 14)
    pr = int(v * ctx_meta["H"] / bonn_io.H // 14)
    return pc, pr


def support_keys(c, frame, patch, ctx_meta):
    S, H, W = c["D_s"].shape
    Hp, Wp = ctx_meta["Hp"], ctx_meta["Wp"]
    P = ctx_meta["P"]
    x, y = _patch_center(patch, Hp, Wp, ctx_meta["H"], ctx_meta["W"], S)
    # Use the nearest valid static point inside the patch if the center is invalid.
    if not (0 <= y < H and 0 <= x < W and c["D_s"][frame, y, x] > 0):
        best = None
        for yy in range(max(0, y - 7), min(H, y + 7)):
            for xx in range(max(0, x - 7), min(W, x + 7)):
                if c["D_s"][frame, yy, xx] > 0:
                    best = (yy, xx); break
            if best:
                break
        if best is None:
            return np.zeros((S, P), dtype=bool)
        y, x = best
    z = float(c["D_s"][frame, y, x])
    K = bonn_io.K
    X = np.array([(x - K[0, 2]) / K[0, 0] * z, (y - K[1, 2]) / K[1, 1] * z, z])
    T0 = c["T_gt_cam"][frame]
    Xw = T0[:3, :3] @ X + T0[:3, 3]
    out = np.zeros((S, P), dtype=bool)
    for j in range(S):
        if j == frame:
            continue
        Tj = np.linalg.inv(c["T_gt_cam"][j])
        Pj = Tj[:3, :3] @ Xw + Tj[:3, 3]
        zj = Pj[2]
        if zj <= 0:
            continue
        u = int(round(K[0, 0] * Pj[0] / zj + K[0, 2]))
        v = int(round(K[1, 1] * Pj[1] / zj + K[1, 2]))
        if not (0 <= u < W and 0 <= v < H):
            continue
        ds = float(c["D_s"][j, v, u])
        if ds <= 0 or not c["V_vis"][j, v, u] or c["M_dyn"][j, v, u]:
            continue
        if abs(zj - ds) > float(bgt.tau(ds)):
            continue
        # Projection is in the original Bonn pixel grid; convert to the
        # preprocessed patch grid before indexing tokens.
        pc, pr = _projection_patch(u, v, ctx_meta)
        if 0 <= pr < Hp and 0 <= pc < Wp:
            out[j, PATCH_START + pr * Wp + pc] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, default=10)
    ap.add_argument("--in-dir", default=str(OUT_ROOT))
    ap.add_argument("--out-dir", default=str(OUT_ROOT.with_name(OUT_ROOT.name + "_repaired")))
    ap.add_argument("--root", default=bonn_io.DEFAULT_ROOT)
    args = ap.parse_args()
    out = ensure_out(args.out_dir)
    in_root = Path(args.in_dir)
    man = read_json(BONN_MANIFEST)
    by_seq = {v["seq"]: v for v in man["videos"]}
    for arm_dir in sorted((in_root / "stage2" / "attention").glob("*")):
        arm = arm_dir.name
        for jp in sorted(arm_dir.glob("*.json")):
            doc = read_json(jp)
            if int(doc.get("tier", -1)) != int(args.tier):
                continue
            seq = doc["seq"]
            v = by_seq[seq]
            t = v["tiers"][str(args.tier)]
            cache = bw.load_window_cache(REPO / v["cache"]["path"], v["cache"]["hash"])
            pos = [int(cache["frames"].tolist().index(f)) for f in t["frames"]]
            c = bd.tier_cache(cache, pos)
            ctx = doc["ctx"]
            npz_path = arm_dir / (seq + ".npz")
            z = np.load(npz_path) if npz_path.exists() else None
            rec = {}
            for typ in ("frame", "global"):
                for key, meta in doc.get("selected", {}).get(typ, {}).items():
                    q = meta.get("query", {})
                    patches = q.get("patch", [])
                    frames = q.get("frame", [])
                    sk = [support_keys(c, frames[i], patches[i], ctx) for i in range(len(patches))]
                    if z is None or f"{typ}/{key}/index" not in z:
                        continue
                    idx = z[f"{typ}/{key}/index"]
                    prob = z[f"{typ}/{key}/prob"]
                    # Saved as [B=1, Q, k]; support is per selected query.
                    if idx.ndim == 3:
                        idx, prob = idx[0], prob[0]
                    rates, mass = [], []
                    for i in range(idx.shape[0]):
                        sm = sk[i].reshape(-1)
                        kk = idx[i].astype(int)
                        hit = sm[kk]
                        rates.append(float(hit.mean()) if hit.size else None)
                        mass.append(float(prob[i][hit].sum()))
                    rec[f"{typ}/{key}"] = dict(
                        n_queries=len(rates),
                        topk_support_rate=float(np.mean([x for x in rates if x is not None])) if rates else None,
                        topk_support_mass=float(np.mean(mass)) if mass else None,
                        per_query_rate=rates,
                        per_query_mass=mass,
                    )
            write_json(out / "stage2" / "attention_support" / arm / (seq + ".json"), rec)
    print(f"[support] {out / 'stage2' / 'attention_support'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
