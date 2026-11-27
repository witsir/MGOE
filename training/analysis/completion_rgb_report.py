"""CPU-only summary of frozen CompletionHead RGB crossover results.

No inference, checkpoint loading or changes to the original evaluation metric.
Run from the repository root; paths are explicit and outputs are deterministic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = {"A3nb": 0.05, "A3nbl015": 0.15, "A3nbl05": 0.5, "A3nbl15": 1.5}
PLAN_FIELDS = ("dataset", "seq", "ids", "frame", "K1", "K2", "removed_B1", "removed_B2",
               "support", "imbalance", "stats_B1", "stats_B2", "target_px", "ring_px")
BEGIN, END = "<!-- completion-rgb:begin -->", "<!-- completion-rgb:end -->"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(row):
    return json.dumps([row[k] for k in ("dataset", "seq", "ids", "frame", "target_px")], separators=(",", ":"))


def index_rows(doc):
    rows = {key(r): r for r in doc["rows"]}
    if len(rows) != len(doc["rows"]):
        raise ValueError("duplicate sample identity")
    return rows


def paired_inputs(docs):
    indexed = {a: index_rows(d) for a, d in docs.items()}
    base = indexed["A3nb"]
    for a, rows in indexed.items():
        if docs[a]["protocol"] != docs["A3nb"]["protocol"] or set(rows) != set(base):
            raise ValueError(f"{a}: protocol or sample set mismatch")
        for k, r in rows.items():
            if any(r[f] != base[k][f] for f in PLAN_FIELDS):
                raise ValueError(f"{a}: intervention mismatch for {k}")
    return indexed, list(base)


def rgb(row):
    a = (row["rgb_T1_A"] + row["rgb_T2_A"]) / 2
    supported = (row["rgb_T1_B2"] + row["rgb_T2_B1"]) / 2
    unsupported = (row["rgb_T1_B1"] + row["rgb_T2_B2"]) / 2
    # Same operation order as cross_view_reliance.interaction.
    interaction = ((row["rgb_T1_B1"] - row["rgb_T1_B2"]) +
                   (row["rgb_T2_B2"] - row["rgb_T2_B1"])) / 2
    return np.array([a, supported, unsupported, interaction])


def stats(values, datasets):
    """Original dataset-balanced mean and stratified sample bootstrap (10000, seed 0)."""
    values, datasets = np.asarray(values), np.asarray(datasets)
    if not np.isfinite(values).all():
        raise ValueError("non-finite RGB result; no silent sample exclusion")
    rng = np.random.default_rng(0)
    groups = [values[datasets == d] for d in np.unique(datasets)]
    if any(len(g) < 2 for g in groups):
        raise ValueError("at least two samples per dataset required")
    boot = np.mean([g[rng.integers(0, len(g), (10000, len(g)))].mean(1) for g in groups], axis=0)
    return dict(n=len(values), mean=float(np.mean([g.mean() for g in groups])),
                ci95=np.percentile(boot, [2.5, 97.5]).tolist())


def build(results, manifests, config):
    docs = {a: json.loads((results / f"{a}.json").read_text()) for a in ARMS}
    indexed, keys = paired_inputs(docs)
    datasets = [indexed['A3nb'][k]['dataset'] for k in keys]
    arrays = {a: np.stack([rgb(rows[k]) for k in keys]) for a, rows in indexed.items()}
    evidence = dict(schema="completion_rgb_existing_v1", generated_by="training/analysis/completion_rgb_report.py",
                    protocol=docs['A3nb']['protocol'], sample_count=len(keys),
                    plan_digest=hashlib.sha256(json.dumps([[indexed['A3nb'][k][f] for f in PLAN_FIELDS] for k in keys],
                                                        sort_keys=True).encode()).hexdigest(),
                    bootstrap=dict(unit="sample within dataset", replicates=10000, seed=0,
                                   aggregation="dataset-equal mean", multiple_comparison_correction=False),
                    evaluator=dict(path="training/eval/cross_view_reliance.py",
                                   sha256=sha("training/eval/cross_view_reliance.py"),
                                   rgb_target_valid_filter=False),
                    gallery=dict(status="not_available_for_four_arm_crossover", new_inference=False),
                    sources={}, scopes={})
    for a, weight in ARMS.items():
        d = docs[a]
        if d['ablation'] != 'A3_noBias' or not d['passes_mask'] or d['dry_run']:
            raise ValueError(f'{a}: unexpected arm metadata')
        manifest_path = manifests / f'{a}.json'
        manifest = json.loads(manifest_path.read_text())
        tasks = [t for t in manifest['tasks'] if t['name'] == f'r1_{a}_p2']
        if len(tasks) != 1:
            raise ValueError(f'{a}: P2 training task missing')
        command = tasks[0]['command']
        explicit = [x.split('=', 1)[1] for x in command if x.startswith('loss.completion.weight=')]
        # A3nb uses the checked-in A3_noBias default; larger lambda runs override it.
        import yaml
        default = yaml.safe_load(config.read_text())['loss']['completion']['weight']
        actual = float(explicit[0]) if explicit else float(default)
        if actual != weight or 'ablation=A3_noBias' not in command:
            raise ValueError(f'{a}: unexpected training weight/config')
        expected_ckpt = Path(f'training/logs/r1_{a}_p2/ckpts/checkpoint.pt')
        if not str(d['ckpt']).endswith(str(expected_ckpt)) or not expected_ckpt.exists():
            raise ValueError(f'{a}: checkpoint path missing or inconsistent')
        evidence['sources'][a] = dict(weight=weight, result=str(results / f'{a}.json'),
                                     result_sha256=sha(results / f'{a}.json'), checkpoint=str(expected_ckpt),
                                     checkpoint_bytes=expected_ckpt.stat().st_size,
                                     checkpoint_binding="path only in historical result; no run-time weight digest",
                                     manifest=str(manifest_path), manifest_sha256=sha(manifest_path),
                                     command=command, config=str(config), config_sha256=sha(config))
        original = d['summary']['all']['interaction']['I_rgb']
        # Preserve original row order to verify the old RNG/bootstrap results exactly.
        check = stats([rgb(r)[3] for r in d['rows']], [r['dataset'] for r in d['rows']])
        assert np.isclose(check['mean'], original['dataset_balanced_mean'], atol=1e-14)
        assert np.allclose(check['ci95'], original['dataset_balanced_ci95'], atol=1e-14)
    scopes = ['all'] + sorted(set(datasets)) + ['excluding_kitti360_sensitivity']
    for scope in scopes:
        keep = np.array([scope == 'all' or (d != 'kitti360' if scope == 'excluding_kitti360_sensitivity' else d == scope)
                         for d in datasets])
        st = np.array(datasets)[keep]
        units = {d: dict(samples=int(sum(st == d)), sequences=len({indexed['A3nb'][k]['seq'] for k, take in zip(keys, keep)
                                                                       if take and indexed['A3nb'][k]['dataset'] == d}))
                 for d in sorted(set(st))}
        names = ['A', 'supported', 'unsupported', 'I_rgb']
        arms = {a: {n: stats(arr[keep, i], st) for i, n in enumerate(names)} for a, arr in arrays.items()}
        paired = {a: {n: stats((arr - arrays['A3nb'])[keep, i], st) for i, n in enumerate(names)}
                  for a, arr in arrays.items() if a != 'A3nb'}
        evidence['scopes'][scope] = dict(units=units, arms=arms, paired_vs_lambda005=paired)
    return evidence


def tables(e):
    def val(s): return f"{s['mean']:.6f} [{s['ci95'][0]:.6f}, {s['ci95'][1]:.6f}]"
    lines = ['所有数值为数据集等权均值；方括号为 95% 样本分层 bootstrap CI。', '',
             '| λ | A RGB-L2 | supported RGB-L2 | unsupported RGB-L2 | I_rgb [95% CI] |',
             '|---|---:|---:|---:|---|']
    minima = {m: min(d[m]['mean'] for d in e['scopes']['all']['arms'].values())
              for m in ['A', 'supported', 'unsupported']}
    for a, w in ARMS.items():
        d = e['scopes']['all']['arms'][a]
        cells = []
        for metric in minima:
            value = d[metric]['mean']
            cell = f"{value:.6f}"
            cells.append(f"**{cell}**" if value == minima[metric] else cell)
        lines.append(f"| {w} | " + ' | '.join(cells) + f" | {val(d['I_rgb'])} |")
    lines += ['', '相对 λ=0.05 的同样本配对差（当前 λ − 0.05；误差差为负表示更低）：', '',
              '| λ | Δ supported [95% CI] | Δ unsupported [95% CI] | Δ I_rgb [95% CI] |',
              '|---|---|---|---|']
    for a, w in list(ARMS.items())[1:]:
        d = e['scopes']['all']['paired_vs_lambda005'][a]
        lines.append(f"| {w} | {val(d['supported'])} | {val(d['unsupported'])} | {val(d['I_rgb'])} |")
    lines += ['', '分数据集 I_rgb（40 样本/数据集；重复序列计数用于提示统计依赖）：', '',
              '| dataset | 不同 seq 字符串数 | λ=0.05 | λ=0.15 | λ=0.5 | λ=1.5 |',
              '|---|---:|---|---|---|---|']
    for s, d in e['scopes'].items():
        if s in ['all', 'excluding_kitti360_sensitivity']: continue
        lines.append(f"| {s} | {d['units'][s]['sequences']} | " + ' | '.join(val(d['arms'][a]['I_rgb']) for a in ARMS) + ' |')
    lines += ['', '附加敏感性汇总：排除 KITTI-360 后的 160 样本、四数据集等权；不替代冻结主表。', '',
              '| λ | I_rgb [95% CI] | Δ I_rgb vs 0.05 [95% CI] |', '|---|---|---|']
    d = e['scopes']['excluding_kitti360_sensitivity']
    for a,w in ARMS.items():
        delta = '—' if a=='A3nb' else val(d['paired_vs_lambda005'][a]['I_rgb'])
        lines.append(f"| {w} | {val(d['arms'][a]['I_rgb'])} | {delta} |")
    return '\n'.join(lines)


def figure(e, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.hashsalt'] = 'completion-rgb-existing-v1'
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    x = np.arange(len(ARMS))
    for metric in ['supported', 'unsupported']:
        ds = [e['scopes']['all']['arms'][a][metric] for a in ARMS]
        y = np.array([d['mean'] for d in ds]); ci = np.array([d['ci95'] for d in ds]).T
        axes[0].errorbar(x,y,yerr=np.abs(ci-y),marker='o',capsize=3,label=metric)
    axes[0].set_ylabel('Mean pixel RGB Euclidean error'); axes[0].legend()
    ds = [e['scopes']['all']['arms'][a]['I_rgb'] for a in ARMS]
    y = np.array([d['mean'] for d in ds]);ci = np.array([d['ci95'] for d in ds]).T
    axes[1].errorbar(x,y,yerr=np.abs(ci-y),marker='o',capsize=3,color='black')
    axes[1].axhline(0,color='grey',lw=1); axes[1].set_ylabel('I_rgb (unsupported - supported)')
    for ax in axes:
        ax.set_xticks(x,list(ARMS.values()));ax.set_xlabel('Completion loss weight (categorical spacing)')
    fig.suptitle('Frozen crossover: 200 samples / 5 datasets; sample-bootstrap 95% CI')
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,metadata={'Date':None});plt.close(fig)
    if path.suffix == '.svg':
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,default=Path('output/cross_view_reliance/results_v2'))
    ap.add_argument('--manifests',type=Path,default=Path('output/train_round1'))
    ap.add_argument('--config',type=Path,default=Path('training/config/ablation/A3_noBias.yaml'))
    ap.add_argument('--evidence',type=Path,default=Path('docs/evaluation/completion-rgb-evidence.json'))
    ap.add_argument('--figure',type=Path,default=Path('docs/evaluation/assets/completion-rgb-diagnostic.svg'))
    ap.add_argument('--doc',type=Path,default=Path('docs/evaluation/completion-rgb-diagnostic.md'))
    args=ap.parse_args();e=build(args.results,args.manifests,args.config)
    doc=args.doc.read_text()
    if doc.count(BEGIN)!=1 or doc.count(END)!=1 or doc.index(BEGIN)>doc.index(END):
        raise ValueError('expected exactly one ordered generated block')
    args.evidence.parent.mkdir(parents=True,exist_ok=True)
    args.evidence.write_text(json.dumps(e,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    figure(e,args.figure)
    args.doc.write_text(doc.split(BEGIN)[0]+BEGIN+'\n\n'+tables(e)+'\n\n'+END+doc.split(END)[1])
    print('Verified four matching 200-sample runs; wrote evidence, figure and tables.')


if __name__=='__main__': main()
