"""Summarize --region object scores, preserving the original-region comparison."""
import argparse
import json
from pathlib import Path

CONDITIONS = ('clean', 'supported', 'unsupported', 'sham')
LABELS = dict(stock='stock VGGT', A0ft='A0-ft', A1='A1', A2='A2', A5ab='A5-attnbias',
              A3nb='A3-noBias', A3nbl05='A3-noBias-λ0.5', A2geo='A2-geo', A5abgeo='A5-attnbias-geo')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores', type=Path, required=True)
    p.add_argument('--original', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    records = {}
    for tag in LABELS:
        current = json.loads((args.scores/f'scores_{tag}.json').read_text())
        original = json.loads((args.original/f'scores_{tag}.json').read_text())
        assert current['evaluation_region'].startswith('target_region & object_region;')
        old = {r['case']: r for r in original['rows']}
        assert len(current['rows']) == 64
        for row in current['rows']:
            assert Path(row['case']).name in ('object', 'object_large')
            for condition in CONDITIONS:
                assert row['scores'][condition]['scale'] == old[row['case']]['scores'][condition]['scale']
        cases = {r['case'] for r in current['rows']}
        assert len(cases) == 64
        if records:
            reference = next(iter(records.values()))[0]
            assert [(r['case'], r['scores']['supported']['n_pixels']) for r in current['rows']] == [
                (r['case'], r['scores']['supported']['n_pixels']) for r in reference['rows']]
        records[tag] = current, original
    lines = ['# 合成背景诊断：仅物体表面 AbsRel', '',
             '仅保留 object / object_large，评分区域为 `target_region & object_region`。',
             '尺度与原评分完全一致；每条件先计算案例级 AbsRel，再对案例等权平均。',
             '所有 arm 使用相同案例及像素数；不包含 empty，不计算依赖 empty 的深度变化指标。',
             '普通物体与放大物体使用各自投影；两者的像素集合不要求相同。',
             '本表为描述性均值，不代表统计显著性，也不能据此归因合成/真实训练分布。', '']
    for geometry, n in [('object', 32), ('object_large', 32), ('all', 64)]:
        lines += [f'## {geometry}（{n} 案例）', '',
                  '| 臂 | clean AbsRel | supported AbsRel | unsupported AbsRel | sham AbsRel |',
                  '|---|---|---|---|---|']
        for tag, (current, _) in records.items():
            summary = current['geometry_summary'][geometry]
            assert summary['n'] == n
            lines.append('| ' + LABELS[tag] + ' | ' + ' | '.join(f'{summary["absrel"][c]:.4f}' for c in CONDITIONS) + ' |')
        lines.append('')
    lines += ['## supported：拆分统计口径变化', '',
              '| 臂 | 原 96 案例共同区域 | 排除 empty，64 案例共同区域 | 64 案例仅物体表面 |',
              '|---|---|---|---|']
    for tag, (current, original) in records.items():
        rows = original['rows']
        objects = [r for r in rows if not r['case'].endswith('/empty')]
        means = [sum(r['scores']['supported']['absrel'] for r in subset)/len(subset) for subset in (rows, objects)]
        means.append(current['geometry_summary']['all']['absrel']['supported'])
        lines.append('| ' + LABELS[tag] + ' | ' + ' | '.join(f'{v:.4f}' for v in means) + ' |')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text('\n'.join(lines) + '\n')
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
