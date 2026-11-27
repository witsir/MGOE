"""Stage 1: learned parameters, FiLM weights, and P1->P2 trajectories.

Run on a CPU node after the checkpoint audit.  No model forward is required here;
the actual FiLM modulation statistics are produced by ``stage2.py`` under
``stage1/film/modulation`` so that the same fixed inputs are used for all arms.

Example:
  python training/analysis/mechanistic/stage1.py --out-dir output/mechanistic_analysis/a2_a5_v1
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(HERE))

from common import (ABLATION, ARM_LABEL, ARMS, OUT_ROOT, PHASES, RUN_DIR, ckpt_path,
                    config_path, ensure_out, sha256_file, write_csv, write_json)
from vggt.layers.attention import _key_bias_sdpa

THRESHOLDS = (1e-4, 1e-3, 1e-2)
M_GRID = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], dtype=np.float64)


def _float(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _stats(x, q=(0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0), prefix=""):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {prefix + "n": 0}
    out = {
        prefix + "n": int(x.size),
        prefix + "mean": _float(np.mean(x)),
        prefix + "std": _float(np.std(x)),
        prefix + "min": _float(np.min(x)),
        prefix + "max": _float(np.max(x)),
        prefix + "median": _float(np.median(x)),
        prefix + "l2": _float(np.linalg.norm(x)),
        prefix + "frac_abs_gt_1e-6": _float(np.mean(np.abs(x) > 1e-6)),
    }
    for p in q:
        out[prefix + f"q{int(round(p * 100)):02d}"] = _float(np.quantile(x, p))
    return out


def _gini(x):
    x = np.sort(np.abs(np.asarray(x, dtype=np.float64).reshape(-1)))
    if x.size == 0 or x.sum() == 0:
        return 0.0
    n = x.size
    return _float((2.0 * np.sum((np.arange(1, n + 1)) * x) / (n * x.sum())) - (n + 1.0) / n)


def _top(flat, shape, k=15):
    names = []
    flat = np.asarray(flat, dtype=np.float64).reshape(-1)
    order = np.argsort(-flat, kind="stable")[:k]
    L, H = shape[1], shape[2]
    for idx in order:
        i = int(idx)
        t, rem = divmod(i, L * H)
        layer, head = divmod(rem, H)
        names.append(dict(type=("frame", "global")[t], layer=layer, head=head,
                          value=_float(flat[i]), index=i))
    return names


def load_config(arm: str, phase: str) -> dict:
    """Compose the effective Hydra config without instantiating any module."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    cfg_dir = REPO / "training" / "config"
    with initialize_config_dir(version_base=None, config_dir=str(cfg_dir)):
        cfg = compose(config_name="default",
                      overrides=[f"ablation={ABLATION[arm]}", f"phase=phase{phase[-1]}"])
    d = OmegaConf.to_container(cfg, resolve=True)
    model = d.get("model", {})
    return dict(
        phase=d.get("phase_name"),
        max_epochs=d.get("max_epochs"),
        use_mask_encoder=bool(model.get("use_mask_encoder", False)),
        mask_encoder_mode=model.get("mask_encoder_mode", "film"),
        use_attn_bias=bool(model.get("use_attn_bias", False)),
        attn_bias_shape=model.get("attn_bias_shape"),
        enable_completion=bool(model.get("enable_completion", False)),
        enable_covis_head=bool(model.get("enable_covis_head", False)),
        img_size=d.get("img_size"),
        patch_size=d.get("patch_size"),
        ablation_leaf=str(config_path(arm, phase)),
    )


def load_ckpt(path: Path):
    try:
        ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        mode = "mmap"
    except Exception:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        mode = "regular"
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    return ckpt, state, mode


def audit_checkpoint(arm: str, phase: str, compute_hash: bool = True) -> tuple[dict, dict]:
    path = ckpt_path(arm, phase)
    if not path.exists():
        raise FileNotFoundError(path)
    ckpt, state, load_mode = load_ckpt(path)
    has_mask = any(k.startswith("aggregator.mask_encoder.") for k in state)
    has_beta = "aggregator.occ_bias_beta" in state
    expected_mask = arm in ("A2", "A2b")
    expected_beta = arm in ("A5", "A2b")
    if has_mask != expected_mask or has_beta != expected_beta:
        raise RuntimeError(
            f"{arm}/{phase}: checkpoint/config mechanism mismatch "
            f"(mask={has_mask}, beta={has_beta}; expected {expected_mask}/{expected_beta})")
    relevant = {}
    for key in ("aggregator.occ_bias_beta",
                "aggregator.mask_encoder.gamma_proj.weight",
                "aggregator.mask_encoder.beta_proj.weight"):
        if key in state:
            relevant[key] = [int(x) for x in state[key].shape]
    audit = dict(
        arm=arm, phase=phase, label=ARM_LABEL[arm], path=str(path),
        size_bytes=path.stat().st_size, sha256=sha256_file(path) if compute_hash else None,
        load_mode=load_mode, state_keys=len(state), has_mask_encoder=has_mask,
        has_attn_bias=has_beta, parameter_shapes=relevant,
        prev_epoch=int(ckpt.get("prev_epoch")) if isinstance(ckpt, dict) and ckpt.get("prev_epoch") is not None else None,
        epoch=int(ckpt.get("epoch")) if isinstance(ckpt, dict) and ckpt.get("epoch") is not None else None,
        completed_epochs=(int(ckpt["prev_epoch"]) + 1) if isinstance(ckpt, dict) and ckpt.get("prev_epoch") is not None else None,
        steps=ckpt.get("steps") if isinstance(ckpt, dict) else None,
        config=load_config(arm, phase),
    )
    # Free optimizer state and the state-dict mapping before the next checkpoint.
    del state, ckpt
    return audit, {}


def beta_analysis(arm: str, phase: str, raw: np.ndarray) -> dict:
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (2, 24, 16):
        raise ValueError(f"{arm}/{phase}: unexpected beta shape {raw.shape}")
    eff = np.maximum(raw, 0.0)
    out = dict(arm=arm, phase=phase, shape=list(raw.shape), raw_stats=_stats(raw),
               effective_stats=_stats(eff), gini=_gini(eff),
               negative_fraction=_float(np.mean(raw < 0.0)),
               thresholds={str(t): dict(
                   active_fraction=_float(np.mean(eff > t)),
                   n_active=int(np.sum(eff > t)),
                   n_total=int(eff.size)) for t in THRESHOLDS})
    for t, name in enumerate(("frame", "global")):
        a = eff[t]
        out[name] = dict(
            stats=_stats(a),
            layer_mean=[_float(x) for x in a.mean(1)],
            layer_median=[_float(x) for x in np.median(a, 1)],
            layer_max=[_float(x) for x in a.max(1)],
            head_mean=[_float(x) for x in a.mean(0)],
            head_median=[_float(x) for x in np.median(a, 0)],
            head_max=[_float(x) for x in a.max(0)],
            active_heads=[_float(x) for x in np.mean(a > 1e-3, axis=0)],
            active_layers=[_float(x) for x in np.mean(a > 1e-3, axis=1)],
        )
    out["top_effective"] = _top(eff, eff.shape)
    out["top_raw"] = _top(raw, raw.shape)
    out["frame_global_corr"] = _float(np.corrcoef(eff[0].reshape(-1), eff[1].reshape(-1))[0, 1])
    # Effective score shift and unnormalised weight decay over a fixed occupancy grid.
    out["m_grid"] = [float(x) for x in M_GRID]
    out["delta_score_by_m"] = {
        str(float(m)): _stats(-eff * m) for m in M_GRID}
    out["weight_decay_by_m"] = {
        str(float(m)): _stats(1.0 - np.exp(-eff * m)) for m in M_GRID}
    # Concentration: share of total effective magnitude held by the top 1/5/10%.
    flat = np.sort(eff.reshape(-1))[::-1]
    total = float(flat.sum())
    out["concentration"] = {
        f"top{int(round(p * 100))}pct_share": _float(flat[:max(1, int(round(p * flat.size)))].sum() / total)
        if total > 0 else None for p in (0.01, 0.05, 0.10, 0.25)}
    return out


def film_analysis(arm: str, phase: str, gamma: np.ndarray, beta: np.ndarray) -> dict:
    """Weight-space statistics for the two 1x1-equivalent 14x14 FiLM projections."""
    g = np.asarray(gamma, dtype=np.float64)  # [C,1,14,14]
    b = np.asarray(beta, dtype=np.float64)
    if g.shape != b.shape or g.ndim != 4:
        raise ValueError(f"{arm}/{phase}: FiLM shapes {g.shape} vs {b.shape}")
    C = g.shape[0]
    g2 = g.reshape(C, -1)
    b2 = b.reshape(C, -1)
    gn = np.linalg.norm(g2, axis=1)
    bn = np.linalg.norm(b2, axis=1)
    g_unit = g2 / np.maximum(gn[:, None], 1e-12)
    b_unit = b2 / np.maximum(bn[:, None], 1e-12)
    gram = g_unit @ g_unit.T
    # Effective rank from the singular spectrum of the channel x spatial matrix.
    sg = np.linalg.svd(g2, compute_uv=False)
    sb = np.linalg.svd(b2, compute_uv=False)
    p = sg / max(sg.sum(), 1e-12)
    out = dict(
        arm=arm, phase=phase, shape=list(g.shape),
        gamma=_stats(g2), beta=_stats(b2),
        channel_gamma_l1=_stats(np.linalg.norm(g2, axis=1, ord=1)),
        channel_gamma_l2=_stats(gn),
        channel_beta_l1=_stats(np.linalg.norm(b2, axis=1, ord=1)),
        channel_beta_l2=_stats(bn),
        gamma_beta_corr=_float(np.corrcoef(gn, bn)[0, 1]),
        gamma_beta_cosine=_stats(np.sum(g_unit * b_unit, axis=1)),
        channel_similarity=dict(
            mean_offdiag=_float((gram.sum() - np.trace(gram)) / max(C * (C - 1), 1)),
            median_offdiag=_float(np.median(gram[~np.eye(C, dtype=bool)])),
            min_offdiag=_float(np.min(gram[~np.eye(C, dtype=bool)])),
            max_offdiag=_float(np.max(gram[~np.eye(C, dtype=bool)])),
        ),
        effective_rank_gamma=_float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-300))))),
        effective_rank_beta=_float(np.exp(-np.sum((sb / max(sb.sum(), 1e-12)) *
                                                   np.log(np.maximum(sb / max(sb.sum(), 1e-12), 1e-300))))),
        spatial=dict(
            gamma_mean_map=[float(x) for x in g2.mean(0)],
            gamma_energy_map=[float(x) for x in (g2 ** 2).mean(0)],
            beta_mean_map=[float(x) for x in b2.mean(0)],
            beta_energy_map=[float(x) for x in (b2 ** 2).mean(0)],
        ),
    )
    # Pairwise channel similarity: keep the full matrix in NPZ, summary in JSON.
    return out, dict(gamma=g2.astype(np.float32), beta=b2.astype(np.float32),
                     gram=gram.astype(np.float32), channel_gamma_l2=gn.astype(np.float32),
                     channel_beta_l2=bn.astype(np.float32), singular_gamma=sg.astype(np.float32),
                     singular_beta=sb.astype(np.float32))


def parse_tfevents(path: Path) -> dict:
    """Read scalar summaries without TensorFlow.

    The training environment ships TensorBoard's protobuf definitions but not the
    event loader, so this implements the TFRecord framing directly.
    """
    from tensorboard.compat.proto import event_pb2

    def records(f):
        while True:
            head = f.read(8)
            if not head:
                break
            if len(head) != 8:
                raise ValueError(f"truncated TFRecord header: {path}")
            n = struct.unpack("<Q", head)[0]
            f.read(4)  # length CRC
            data = f.read(n)
            if len(data) != n:
                raise ValueError(f"truncated TFRecord payload: {path}")
            f.read(4)  # payload CRC
            yield data

    series = {}
    with open(path, "rb") as f:
        for data in records(f):
            ev = event_pb2.Event()
            ev.ParseFromString(data)
            for v in ev.summary.value:
                if v.HasField("simple_value"):
                    val = float(v.simple_value)
                elif v.tensor.float_val:
                    val = float(v.tensor.float_val[0])
                else:
                    continue
                series.setdefault(v.tag, []).append(dict(step=int(ev.step),
                                                         wall_time=float(ev.wall_time),
                                                         value=val))
    return series


def parse_all_events(arm: str, phase: str) -> dict:
    files = sorted(glob.glob(str(REPO / "training" / "logs" / f"r1_{RUN_DIR[arm]}_{phase}" /
                                 "tensorboard" / "events*")))
    out = {}
    for path in files:
        out[os.path.basename(path)] = parse_tfevents(Path(path))
    return out


def save_heatmap(path: Path, arr: np.ndarray, title: str, vmin=None, vmax=None, cmap="viridis"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    im = ax.imshow(arr, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xlabel("head")
    ax.set_ylabel("layer")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="effective β")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_curve(path: Path, curves: dict, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for label, pts in curves.items():
        if not pts:
            continue
        ax.plot([p["step"] for p in pts], [p["value"] for p in pts], marker="o", ms=3, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("value")
    ax.set_title(title)
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_ROOT))
    ap.add_argument("--skip-hash", action="store_true", help="debug only; omit checkpoint SHA-256")
    args = ap.parse_args()
    out = ensure_out(args.out_dir)
    (out / "stage1" / "beta").mkdir(parents=True, exist_ok=True)
    (out / "stage1" / "film").mkdir(parents=True, exist_ok=True)
    (out / "stage1" / "trajectories").mkdir(parents=True, exist_ok=True)

    audits = {}
    summaries = {}
    beta = {}
    film = {}
    for arm in ARMS:
        audits[arm] = {}
        for phase in PHASES:
            a, _ = audit_checkpoint(arm, phase, compute_hash=not args.skip_hash)
            audits[arm][phase] = a
            ckpt, state, _ = load_ckpt(ckpt_path(arm, phase))
            if arm in ("A5", "A2b"):
                raw = state["aggregator.occ_bias_beta"].float().cpu().numpy()
                beta[f"{arm}_{phase}"] = beta_analysis(arm, phase, raw)
                np.savez_compressed(out / "stage1" / "beta" / f"{arm}_{phase}.npz",
                                    raw=raw.astype(np.float32),
                                    effective=np.maximum(raw, 0).astype(np.float32))
                write_json(out / "stage1" / "beta" / f"{arm}_{phase}.json",
                           beta[f"{arm}_{phase}"])
            if arm in ("A2", "A2b"):
                g = state["aggregator.mask_encoder.gamma_proj.weight"].float().cpu().numpy()
                b = state["aggregator.mask_encoder.beta_proj.weight"].float().cpu().numpy()
                stats, arrays = film_analysis(arm, phase, g, b)
                film[f"{arm}_{phase}"] = stats
                np.savez_compressed(out / "stage1" / "film" / f"{arm}_{phase}.npz", **arrays)
                write_json(out / "stage1" / "film" / f"{arm}_{phase}.json", stats)
            del state, ckpt

    # Heatmaps and cross-arm comparisons.
    for key in beta:
        arm, phase = key.rsplit("_", 1)
        arr = np.load(out / "stage1" / "beta" / f"{key}.npz")["effective"]
        for t, name in enumerate(("frame", "global")):
            save_heatmap(out / "stage1" / "beta" / f"{key}_{name}.png", arr[t],
                         f"{arm} {phase}: effective β — {name} attention",
                         vmin=0, vmax=float(arr.max()) or 1e-6)
    if "A5_p2" in beta and "A2b_p2" in beta:
        a = np.load(out / "stage1" / "beta" / "A5_p2.npz")["effective"]
        b = np.load(out / "stage1" / "beta" / "A2b_p2.npz")["effective"]
        diff = b - a
        dmax = float(np.abs(diff).max()) or 1e-6
        for t, name in enumerate(("frame", "global")):
            save_heatmap(out / "stage1" / "beta" / f"A2b_minus_A5_p2_{name}.png", diff[t],
                         f"A2b − A5, {name} attention (P2)", vmin=-dmax, vmax=dmax, cmap="coolwarm")
        write_json(out / "stage1" / "beta" / "A2b_vs_A5_p2.json", dict(
            raw_delta=_stats(b - a), effective_delta=_stats(b - a),
            abs_effective_delta=_stats(np.abs(b - a)),
            per_type={name: dict(
                a5_mean=_float(a[t].mean()), a2b_mean=_float(b[t].mean()),
                delta_mean=_float((b[t] - a[t]).mean()),
                a2b_lower_fraction=_float(np.mean(b[t] < a[t])),
                corr=_float(np.corrcoef(a[t].reshape(-1), b[t].reshape(-1))[0, 1]))
                for t, name in enumerate(("frame", "global"))},
            shape=list(a.shape)))
    # Endpoint trajectories for parameters.
    traj = {}
    for arm in ("A2", "A5", "A2b"):
        pts = []
        for phase in PHASES:
            if arm in ("A5", "A2b") and f"{arm}_{phase}" in beta:
                e = np.maximum(np.load(out / "stage1" / "beta" / f"{arm}_{phase}.npz")["effective"], 0)
                pts.append(dict(phase=phase, kind="beta", mean=_float(e.mean()),
                                max=_float(e.max()), l2=_float(np.linalg.norm(e)),
                                frame_mean=_float(e[0].mean()), global_mean=_float(e[1].mean())))
            if arm in ("A2", "A2b") and f"{arm}_{phase}" in film:
                z = np.load(out / "stage1" / "film" / f"{arm}_{phase}.npz")
                pts.append(dict(phase=phase, kind="film", gamma_l2=_float(np.linalg.norm(z["gamma"])),
                                beta_l2=_float(np.linalg.norm(z["beta"])),
                                gamma_channel_mean=_float(z["channel_gamma_l2"].mean()),
                                beta_channel_mean=_float(z["channel_beta_l2"].mean())))
        traj[arm] = pts
    write_json(out / "stage1" / "trajectories" / "endpoints.json", traj)

    # β curves from TensorBoard (P2 only; P1 runs predate beta scalar logging).
    curves = {}
    for arm in ("A5", "A2b"):
        ev = parse_all_events(arm, "p2")
        curves[arm] = {}
        for fname, series in ev.items():
            for tag, pts in series.items():
                if tag.startswith("Epoch/train/beta/"):
                    curves[arm][tag] = pts
    write_json(out / "stage1" / "trajectories" / "beta_tensorboard_p2.json", curves)
    save_curve(out / "stage1" / "trajectories" / "beta_tensorboard_p2.png",
               {f"{arm}/{tag.rsplit('/', 1)[-1]}": pts
                for arm, tags in curves.items() for tag, pts in tags.items()
                if tag.endswith(("_mean", "_max"))},
               "β scalars logged during P2")

    # FiLM visualizations.
    for key, s in film.items():
        z = np.load(out / "stage1" / "film" / f"{key}.npz")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        axes[0].hist(z["channel_gamma_l2"], bins=50, alpha=.7, label="gamma")
        axes[0].hist(z["channel_beta_l2"], bins=50, alpha=.7, label="beta")
        axes[0].set_title(f"{key}: channel L2")
        axes[0].set_xlabel("L2")
        axes[0].legend()
        im = axes[1].imshow(z["gram"], cmap="coolwarm", vmin=-1, vmax=1)
        axes[1].set_title("gamma channel cosine")
        fig.colorbar(im, ax=axes[1])
        fig.savefig(out / "stage1" / "film" / f"{key}_channels.png", dpi=150)
        plt.close(fig)
        for name in ("gamma", "beta"):
            fig, ax = plt.subplots(figsize=(4.5, 4), constrained_layout=True)
            im = ax.imshow(z[name].reshape(1024, 14, 14).mean(0), cmap="viridis")
            ax.set_title(f"{key}: mean {name} 14x14")
            fig.colorbar(im, ax=ax)
            fig.savefig(out / "stage1" / "film" / f"{key}_{name}_spatial.png", dpi=150)
            plt.close(fig)

    summary = dict(version="a2_a5_v1", stage=1, arms=list(ARMS),
                   checkpoint_audit=audits, beta=beta, film=film,
                   endpoints=traj, beta_tensorboard_p2=curves,
                   limitations=[
                       "P2 intermediate checkpoints (epochs 4/8/12/16) are not on disk; only P1/P2 final endpoints are available.",
                       "P1 TensorBoard files do not contain Epoch/train/beta scalars; P1 beta trajectory is unavailable.",
                       "Stage 1 weight statistics are not evidence about actual attention; see stage2.",
                   ])
    write_json(out / "stage1" / "summary.json", summary)
    write_json(out / "manifest.json", dict(
        version="a2_a5_v1", stage1_output=str(out / "stage1"),
        arms=list(ARMS),
        checkpoint_paths={a: {p: str(ckpt_path(a, p)) for p in PHASES} for a in ARMS},
        created_by="training/analysis/mechanistic/stage1.py",
    ))
    print(f"[stage1] wrote {out / 'stage1'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
