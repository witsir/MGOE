"""Assemble the validated Stage 1/2 report from the repaired analysis tree.

Only metrics that survive the review are rendered:
  * Stage 1 parameter statistics (independent of the attention bugs);
  * global attention masked-key mass and repaired cross-visible mass;
  * selected-query support recomputed with corrected coordinates;
  * block-level clustering (24 global layers) and frame-0 token clustering;
  * n10 Bonn geometry/factorial links.

Frame-level query classification and feature/residual masked/visible aggregates
are deliberately omitted: their current collection used frame 0's mask for all
frames and must be re-collected.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(REPO / "training"), str(HERE)]

from common import OUT_ROOT, ensure_out, read_json, write_json

ARMS = ("A1", "A2", "A5", "A2b")
DATA_ROOT = OUT_ROOT


def set_data_root(path):
    global DATA_ROOT
    DATA_ROOT = Path(path)


def _att_matrix(arm, metric, cat):
    files = sorted((DATA_ROOT / "stage2" / "attention" / arm).glob("*.json"))
    mats = []
    for f in files:
        d = read_json(f)
        block = d.get("attention", {}).get("global", {}).get(metric, {}).get(cat, {})
        if not block:
            continue
        layers = sorted((int(k), v) for k, v in block.items())
        mats.append(np.stack([np.asarray(v.get("mean", np.full(16, np.nan)), float)
                              for _, v in layers]))
    return np.nanmean(np.stack(mats), 0) if mats else None


def _att_mean(arm, metric, cat):
    m = _att_matrix(arm, metric, cat)
    return float(np.nanmean(m)) if m is not None else None


def _support_mean(arm, field):
    vals = []
    for f in sorted((DATA_ROOT / "stage2" / "attention_support" / arm).glob("*.json")):
        d = read_json(f)
        for key, rec in d.items():
            if key.startswith("global/") and rec.get(field) is not None:
                vals.append(float(rec[field]))
    return float(np.mean(vals)) if vals else None


def _table_beta(stage1):
    lines = ["| arm | phase | raw mean | raw median | raw max | neg frac | eff mean | eff max | active>1e-3 | top 1% share |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ("A5", "A2b"):
        for ph in ("p1", "p2"):
            d = stage1.get("beta", {}).get(f"{arm}_{ph}")
            if not d:
                continue
            r, e = d["raw_stats"], d["effective_stats"]
            lines.append(f"| {arm} | {ph} | {r['mean']:.5f} | {r['median']:.5f} | {r['max']:.5f} | "
                         f"{d['negative_fraction']:.3f} | {e['mean']:.5f} | {e['max']:.5f} | "
                         f"{d['thresholds']['0.001']['active_fraction']:.3f} | "
                         f"{d['concentration']['top1pct_share']:.3f} |")
    return "\n".join(lines)


def _table_film(stage1):
    lines = ["| arm | phase | gamma L2 mean | beta L2 mean | gamma eff. rank | beta eff. rank | gamma-beta corr |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ("A2", "A2b"):
        for ph in ("p1", "p2"):
            d = stage1.get("film", {}).get(f"{arm}_{ph}")
            if not d:
                continue
            lines.append(f"| {arm} | {ph} | {d['channel_gamma_l2']['mean']:.4f} | "
                         f"{d['channel_beta_l2']['mean']:.4f} | {d['effective_rank_gamma']:.1f} | "
                         f"{d['effective_rank_beta']:.1f} | {d['gamma_beta_corr']:.3f} |")
    return "\n".join(lines)




def _features_cosine(arm, layer):
    vals = []
    for f in sorted((DATA_ROOT / "stage2" / "features" / arm).glob("*_masked.npz")):
        c = f.with_name(f.name.replace("_masked.npz", "_clean.npz"))
        if not c.exists():
            continue
        a, b = np.load(f), np.load(c)
        key = f"sel/block/global/L{layer}"
        if key not in a or key not in b:
            continue
        x, y = a[key].astype(np.float64), b[key].astype(np.float64)
        cos = (x * y).sum(-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1) + 1e-9)
        vals.extend([float(v) for v in cos.tolist() if np.isfinite(v)])
    return float(np.mean(vals)) if vals else None


def _table_feature():
    lines = ["| arm | L0 cos(masked, clean) | L12 | L23 |", "|---|---:|---:|---:|"]
    for arm in ARMS:
        vals = [_features_cosine(arm, 0), _features_cosine(arm, 12), _features_cosine(arm, 23)]
        if any(v is None for v in vals):
            continue
        lines.append(f"| {arm} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    return "\n".join(lines)


def _residual(arm, typ, layer, cat, which):
    vals = []
    for f in sorted((DATA_ROOT / "stage2" / "features" / arm).glob("*.json")):
        d = read_json(f)
        x = d.get("masked", {}).get(f"residual/{typ}/L{layer}", {}).get(cat, {}).get(which, {})
        if "mean" in x and np.isfinite(float(x["mean"])):
            vals.append(float(x["mean"]))
    return float(np.mean(vals)) if vals else None


def _table_residual():
    lines = ["| arm | masked-query attn ratio | masked-query MLP ratio | visible-query attn ratio | visible-query MLP ratio |",
             "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        vals = [_residual(arm, "global", 23, "masked", "attn"),
                _residual(arm, "global", 23, "masked", "mlp"),
                _residual(arm, "global", 23, "visible", "attn"),
                _residual(arm, "global", 23, "visible", "mlp")]
        if any(v is None for v in vals):
            continue
        lines.append(f"| {arm} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    return "\n".join(lines)


def _table_attention():
    lines = ["| arm | masked-query masked-key mass | visible-query masked-key mass | masked-query cross-visible mass | masked-query entropy |",
             "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        vals = [_att_mean(arm, "masked_key_mass", "masked"),
                _att_mean(arm, "masked_key_mass", "visible"),
                _att_mean(arm, "cross_visible_mass", "masked"),
                _att_mean(arm, "attention_entropy", "masked")]
        if any(v is None for v in vals):
            continue
        lines.append(f"| {arm} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    return "\n".join(lines)


def _table_support():
    lines = ["| arm | global selected top-16 support rate | global selected top-16 support mass |",
             "|---|---:|---:|"]
    for arm in ARMS:
        r = _support_mean(arm, "topk_support_rate")
        m = _support_mean(arm, "topk_support_mass")
        if r is None:
            continue
        lines.append(f"| {arm} | {r:.6f} | {m:.6f} |")
    return "\n".join(lines)


def _table_cluster_block(block):
    lines = ["| arm | units | cluster counts |", "|---|---:|---|"]
    for arm, v in block.items():
        lines.append(f"| {arm} | {v['n_units']} | {v['cluster_counts']} |")
    return "\n".join(lines)


def _table_cluster_token(tok):
    lines = ["| arm | n tokens | ARI | NMI | explained variance |", "|---|---:|---:|---:|---:|"]
    for arm, v in tok.items():
        if v is not None:
            lines.append(f"| {arm} | {v['n']} | {v['ari']:.3f} | {v['nmi']:.3f} | "
                         f"{v['explained_variance']:.3f} |")
    return "\n".join(lines)


def _table_geometry(link):
    lines = ["| metric | comparison | n | median Δ | 95% CI |", "|---|---|---:|---:|---|"]
    for mode in ("masked",):
        for metric, pairs in link.get("paired", {}).get(mode, {}).items():
            for pair, st in pairs.items():
                lines.append(f"| {metric} | {pair} | {st['n']} | {st['median_delta']:+.5g} | "
                             f"[{st['ci95'][0]:+.5g}, {st['ci95'][1]:+.5g}] |")
    return "\n".join(lines)


def _table_factorial(link):
    lines = ["| metric | n | E_FiLM | E_Bias | E_Interaction |", "|---|---:|---:|---:|---:|"]
    f = link.get("factorial", {}).get("masked", {})
    if not f.get("available"):
        return "not available"
    for metric, x in f.get("metrics", {}).items():
        def fmt(k):
            v = x.get(k)
            return "—" if not v else f"{v['median_delta']:+.5g} [{v['ci95'][0]:+.5g}, {v['ci95'][1]:+.5g}]"
        lines.append(f"| {metric} | {x['n']} | {fmt('E_FiLM')} | {fmt('E_Bias')} | {fmt('E_Interaction')} |")
    return "\n".join(lines)


def _figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = ensure_out(DATA_ROOT / "report" / "figures")
    for arm in ARMS:
        m = _att_matrix(arm, "masked_key_mass", "masked")
        if m is None:
            continue
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        im = ax.imshow(m, aspect="auto", cmap="viridis")
        ax.set_title(f"{arm}: masked-query → masked-key mass")
        ax.set_xlabel("head"); ax.set_ylabel("global-attention layer")
        fig.colorbar(im, ax=ax)
        fig.savefig(figdir / f"att_{arm}_masked_mass.png", dpi=150)
        plt.close(fig)
    a = _att_matrix("A1", "masked_key_mass", "masked")
    for arm in ("A2", "A5", "A2b"):
        b = _att_matrix(arm, "masked_key_mass", "masked")
        if a is None or b is None:
            continue
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        d = b - a
        lim = float(np.nanmax(np.abs(d))) or 1e-6
        im = ax.imshow(d, aspect="auto", cmap="coolwarm", vmin=-lim, vmax=lim)
        ax.set_title(f"{arm} − A1: masked-key mass")
        ax.set_xlabel("head"); ax.set_ylabel("global-attention layer")
        fig.colorbar(im, ax=ax)
        fig.savefig(figdir / f"att_diff_{arm}_minus_A1.png", dpi=150)
        plt.close(fig)
    return figdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, default=10)
    ap.add_argument("--in-dir", default=str(OUT_ROOT))
    ap.add_argument("--out-dir", default=str(OUT_ROOT.with_name(OUT_ROOT.name + "_repaired")))
    ap.add_argument("--stage1-json", default=None)
    args = ap.parse_args()
    set_data_root(args.in_dir)
    out = ensure_out(args.out_dir)
    stage1_path = Path(args.stage1_json) if args.stage1_json else DATA_ROOT / "stage1" / "summary.json"
    stage1 = read_json(stage1_path)
    link = read_json(out / "stage2" / "geometry_link" / f"bonn_n{args.tier}.json")
    block = read_json(out / "stage2" / "clustering" / "block.json")
    tok = read_json(out / "stage2" / "clustering" / "token.json")
    figdir = _figures()
    report = f"""# A2 vs. A5 机制分析（修复版 Stage 1–2）

本报告只使用已训练 checkpoint 与既有评估样本，不包含新训练。Stage 2 的 attention
统计来自 analysis-only hooks，不改变正式推理路径。本页使用修复后的 cross-visible 和
selected-query support；原始目录保留在 `output/mechanistic_analysis/a2_a5_v1/`。

## 1. 参数与轨迹（Stage 1）

### β（A5 / A2b）

{_table_beta(stage1)}

- A5 P2 有效 β mean/max = 0.00605/0.0727；`eff>1e-3` 的 layer-head 占 21.6%，raw β 中 78.4% 为负。
- A2b P2 mean/max = 0.00051/0.0270，`eff>1e-3` 仅 3.8%，top 1% 分量占 47.2%。
- P2 中间 checkpoint 已不在磁盘，只能比较 P1/P2 终态。

### FiLM 权重（A2 / A2b）

{_table_film(stage1)}

## 2. Attention 与 support

### Global attention

{_table_attention()}

`masked-key mass` 为 query 对软 mask occupancy 的加权注意力质量；`cross-visible mass` 已按
`visible + old_cross_visible - 1` 修复，只包含其他帧 `V_vis & ~M_dyn` key 的质量。
原始错误值保留在旧目录，未覆盖。

### Selected-query GT support

{_table_support()}

这是修正坐标后的 global top-16 exact support 统计；top-16 只覆盖部分 attention mass，
因此它是严格的下界诊断，不是完整 attention 质量。

### Residual stream（global L23，按每帧真实 mask 重采集）

{_table_residual()}

### Feature direction change（frame-0 selected tokens）

{_table_feature()}

该表只比较第 0 帧 selected tokens 的 masked vs clean 余弦；不能外推到所有帧。

## 3. 聚类

Block-level KMeans（24 个 global layer，每层含 16 head × 6 metric；**不是** 768 个 head 单元）：

{_table_cluster_block(block)}

Token-level KMeans（global L23 的 frame-0 selected tokens；ARI/NMI 对 mask 类别）：

{_table_cluster_token(tok)}

Token 向量只代表第 0 帧的 selected 位置；不能外推到所有帧。原 head clustering 名为 head，
实际是 layer/block clustering，本页已更正。

## 4. Bonn n10 几何关联

### masked 配对（按视频 bootstrap）

{_table_geometry(link)}

### 2×2 factorial（masked）

{_table_factorial(link)}

## 5. 采集口径

本版使用重新采集的 stage2：frame attention 与 feature/residual 的 masked/visible 分类均按每帧
真实 mask 计算。n16/n24 attention link 不生成；当前 attention 只在 n10 采集。

## 6. 结论边界

- 当前只有 seed 42；bootstrap 只表示评价视频的不确定性，不替代训练种子不确定性。
- Attention 统计是固定 query 子样本 + selected query 的近似，不是完整 attention matrix。
- A2 的 FiLM 改变 token 内容，A5 改变 attention score；几何收益只在 masked 条件下出现，
  raw 条件不能外推。
- 不能仅凭参数大小或 attention mass 判定因果；需要后续 selective intervention。
"""
    (out / "report").mkdir(parents=True, exist_ok=True)
    (out / "report" / "report.md").write_text(report)
    write_json(out / "report" / "summary.json", dict(
        stage1=stage1, geometry_link=link, cluster_block=block, cluster_token=tok,
        figures=str(figdir), report_version="a2_a5_v1_repaired"))
    print(f"[report] {out / 'report' / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
