"""Exploratory head- and token-level clustering for Stage 2.

Heads/tokens are not independent experimental units; these are descriptive
clusters checked against the input mask, not semantic segmentation claims.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(REPO / "training"), str(HERE)]

from common import OUT_ROOT, ensure_out, read_json, write_json

ARMS = ("A1", "A2", "A5", "A2b")
ATT_METRICS = (("masked_key_mass", "masked"), ("masked_key_mass", "visible"),
               ("visible_key_mass", "masked"), ("cross_visible_mass", "masked"),
               ("attention_entropy", "masked"), ("max_prob", "masked"))


def _mean_field(doc, typ, metric, cat, layer):
    x = doc.get("attention", {}).get(typ, {}).get(metric, {}).get(cat, {}).get(str(layer), {})
    return np.asarray(x.get("mean", []), dtype=np.float64)


def block_features(arm, in_root):
    """24 global-attention blocks x (6 metrics x 16 heads); not 768 heads."""
    files = sorted((in_root / "stage2" / "attention" / arm).glob("*.json"))
    if not files:
        return None, []
    mats, seqs = [], []
    for f in files:
        d = read_json(f)
        rows = []
        for layer in range(24):
            vals = []
            for metric, cat in ATT_METRICS:
                v = _mean_field(d, "global", metric, cat, layer)
                vals.extend(v.tolist() if v.size else [np.nan] * 16)
            rows.append(vals)
        mats.append(np.asarray(rows, dtype=np.float64))
        seqs.append(d["seq"])
    M = np.nanmean(np.stack(mats), axis=0)  # [24, 96]
    return M, seqs


def _kmeans(x, k, seed=0):
    from scipy.cluster.vq import kmeans2
    x = np.asarray(x, dtype=np.float64)
    # Some frame-attention masked-key cells are undefined when no 14x14 patch is
    # fully masked.  Drop all-NaN columns, then fill remaining gaps with 0.
    if np.isnan(x).any():
        keep = ~np.isnan(x).all(0)
        x = x[:, keep]
        x = np.nan_to_num(x, nan=0.0)
    x = (x - x.mean(0)) / (x.std(0) + 1e-9)
    cent, lab = kmeans2(x, k, minit="++", seed=seed, iter=50)
    return x, cent, lab


def _ari(a, b):
    from scipy.special import comb
    a = np.asarray(a); b = np.asarray(b)
    n = len(a)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    tab = np.zeros((ai.max() + 1, bi.max() + 1), int)
    np.add.at(tab, (ai, bi), 1)
    sum_comb = comb(tab, 2).sum()
    row = comb(tab.sum(1), 2).sum()
    col = comb(tab.sum(0), 2).sum()
    total = comb(n, 2)
    exp = row * col / total if total else 0
    mx = 0.5 * (row + col)
    return float((sum_comb - exp) / (mx - exp)) if mx != exp else 0.0


def _nmi(a, b):
    a = np.asarray(a); b = np.asarray(b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    tab = np.zeros((ai.max() + 1, bi.max() + 1), float)
    np.add.at(tab, (ai, bi), 1)
    p = tab / tab.sum()
    pa, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    mi = np.sum(p[nz] * np.log(p[nz] / (pa @ pb)[nz]))
    ha = -np.sum(pa[pa > 0] * np.log(pa[pa > 0]))
    hb = -np.sum(pb[pb > 0] * np.log(pb[pb > 0]))
    return float(mi / (0.5 * (ha + hb))) if ha + hb > 0 else 0.0


def token_clusters(arm, in_root, layer=23):
    files = sorted((in_root / "stage2" / "features" / arm).glob("*_masked.npz"))
    if not files:
        return None
    vecs, labels, seqs = [], [], []
    n_each = 4
    for f in files:
        z = np.load(f)
        key = f"sel/block/global/L{layer}"
        if key not in z:
            continue
        x = z[key].astype(np.float64)  # [12,C], categories masked/visible/partial
        if x.shape[0] != 3 * n_each:
            continue
        vecs.append(x)
        labels.extend(["masked"] * n_each + ["visible"] * n_each + ["partial"] * n_each)
        seqs.extend([f.name.removesuffix("_masked.npz")] * x.shape[0])
    if not vecs:
        return None
    X = np.concatenate(vecs, 0)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    # PCA to 12 dimensions with numpy SVD.
    U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    P = (X - X.mean(0)) @ Vt[:12].T
    _, cent, lab = _kmeans(P, 4, seed=0)
    return dict(n=len(labels), n_features=X.shape[1],
                explained_variance=float((S[:12] ** 2).sum() / (S ** 2).sum()),
                ari=_ari(lab, labels), nmi=_nmi(lab, labels),
                cluster_counts=np.bincount(lab, minlength=4).tolist(),
                label_counts={k: labels.count(k) for k in ("masked", "visible", "partial")},
                centroids=cent.tolist(), labels=lab.tolist(), seqs=seqs,
                category=labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default=str(OUT_ROOT))
    ap.add_argument("--out-dir", default=str(OUT_ROOT.with_name(OUT_ROOT.name + "_repaired")))
    args = ap.parse_args()
    out = ensure_out(args.out_dir)
    in_root = Path(args.in_dir)
    block = {}
    for arm in ARMS:
        M, seqs = block_features(arm, in_root)
        if M is None:
            continue
        x, cent, lab = _kmeans(M, 4, seed=0)
        block[arm] = dict(n_samples=len(seqs), n_units=int(M.shape[0]),
                          unit="global_layer", cluster_counts=np.bincount(lab, minlength=4).tolist(),
                          labels=lab.tolist(), centroids=cent.tolist(),
                          feature_order=[f"global/{m}/{c}" for m, c in ATT_METRICS])
    write_json(out / "stage2" / "clustering" / "block.json", block)
    tok = {arm: token_clusters(arm, in_root) for arm in ARMS}
    write_json(out / "stage2" / "clustering" / "token.json", tok)
    print(f"[cluster] {out / 'stage2' / 'clustering'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
