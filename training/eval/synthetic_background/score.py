"""Score cached depth predictions, without loading any model or using a GPU.

python score.py --suite SUITE --predictions PRED --out scores.json
PRED/<case>/<condition>.npz must contain depth [V,H,W] (or [V,H,W,1]).
No resizing, independent pose alignment, or per-region scale fitting is allowed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from protocol import CONDITIONS, GEOMETRIES, score_depth


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--region', choices=('common', 'object'), default='common',
                   help='common (default): original target region and all geometries; '
                        'object: target_region & object_region, excluding empty')
    a = p.parse_args()
    manifest = json.loads((a.suite/'manifest.json').read_text())
    rows = []
    aligned = {}; ground_truth = {}
    for case in sorted({r['case'] for r in manifest['rows']}):
        if a.region == 'object' and Path(case).name == 'empty':
            continue
        with np.load(a.suite/case/'gt.npz') as z:
            n_views=len(z['depth'])
            gt, region, control = z['depth'][0], z['target_region'], z['control_region']
            if a.region == 'object':
                region = region.astype(bool) & z['object_region'].astype(bool)
                if not region.any():
                    raise ValueError(f'{case}: empty object scoring region')
        scores = {}
        conditions = list(CONDITIONS) + (['clean'] if manifest['version'] >= 2 else [])
        aligned[case] = {}
        ground_truth[case] = (gt, region)
        for c in conditions:
            with np.load(a.predictions/case/f'{c}.npz') as z:
                depth = z['depth']
            if depth.ndim == 4 and depth.shape[-1] == 1:
                depth = depth[..., 0]
            if depth.shape != (n_views, *gt.shape):
                raise ValueError(f'{case}/{c}: expected {n_views} native-resolution depth maps')
            scores[c] = score_depth(depth[0], gt, region, control)
            aligned[case][c] = depth[0] * scores[c]['scale']
            scores[c]['supported_scale_absrel'] = score_depth(depth[0], gt, region, control,
                scale=scores['supported']['scale'])['absrel']
        rows.append(dict(case=case, scores=scores,
            support_effect=scores['unsupported']['absrel']-scores['supported']['absrel'],
            sham_adjusted_effect=scores['unsupported']['absrel']-scores['sham']['absrel']))
    responses = []
    if manifest['version'] >= 2 and a.region == 'common':
        for block in sorted({str(Path(k).parent) for k in aligned}):
            base = block+'/'+GEOMETRIES[0]
            for variant in GEOMETRIES[1:]:
                case = block+'/'+variant
                g0,m0=ground_truth[base]; g1,m1=ground_truth[case]
                delta=g1-g0; mask=m0&m1&(np.abs(delta)>.1)
                if not mask.any(): raise ValueError('No meaningful GT geometry change')
                for c in aligned[case]:
                    dp=aligned[case][c]-aligned[base][c]
                    responses.append(dict(block=block,variant=variant,condition=c,n=int(mask.sum()),
                        delta_mae_m=float(np.abs(dp[mask]-delta[mask]).mean()),
                        delta_relative_error=float(np.mean(np.abs(dp[mask]-delta[mask])/np.abs(delta[mask]))),
                        direction_accuracy=float(np.mean(dp[mask]*delta[mask]>0))))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(suite=str(a.suite), predictions=str(a.predictions), rows=rows, geometry_response=responses,
        note='Positive support effect measures sensitivity, not a performance ranking; report absolute errors too.')
    if a.region == 'object':
        result['evaluation_region'] = 'target_region & object_region; empty excluded; original control scale'
        result['geometry_summary'] = {
            geometry: dict(n=len(selected), absrel={
                c: float(np.mean([r['scores'][c]['absrel'] for r in selected]))
                for c in conditions})
            for geometry in ('object', 'object_large', 'all')
            if (selected := [r for r in rows if geometry == 'all' or Path(r['case']).name == geometry])
        }
    a.out.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
