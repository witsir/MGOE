"""Check persisted paired inputs, frame ordering and GT support without Blender/GPU."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from protocol import GEOMETRIES, observed_from_sources


def validate(root):
    manifest=json.loads((root/'manifest.json').read_text())
    if (manifest.get('version') == 7 and
            manifest.get('protocol') == 'synthetic_background_balloon_v2_source_clean'):
        from validate_source_clean import validate_source_clean
        return validate_source_clean(root)
    if manifest.get('version', 5) >= 6:
        from validate_balloon import validate_balloon
        return validate_balloon(root)
    order=manifest['inference_frame_order']
    assert sorted(order)==list(range(len(order)))
    assert order[0]==manifest['chronological_target_frame']
    reports=[]
    for block in sorted({str(Path(row['case']).parent) for row in manifest['rows']}):
        reference=None
        controls=None
        for name in GEOMETRIES:
            case=root/block/name
            with np.load(case/'gt.npz') as data:
                depth,K,E,R,C,evidence=[data[k] for k in ('depth','K','extrinsics','target_region','control_region','evidence_mask')]
            assert len(depth)==len(order) and np.isfinite(depth).all()
            assert (depth>.2).all() and (depth<20).all()
            if controls is None: controls=depth[0][C]
            else: np.testing.assert_array_equal(controls,depth[0][C])
            conditions={}
            masks={}
            for condition in ('supported','unsupported','sham','clean'):
                folder=case/condition
                conditions[condition]=np.stack([np.asarray(Image.open(p)) for p in sorted((folder/'images').glob('*.png'))])
                masks[condition]=np.stack([np.asarray(Image.open(p))>0 for p in sorted((folder/'masks').glob('*.png'))])
                assert len(conditions[condition])==len(order)
                if condition=='clean':
                    assert not masks[condition].any()
                    continue
                seen=observed_from_sources(depth,E,K,masks[condition])
                assert (not seen[R].any()) if condition=='unsupported' else seen[R].all()
            for condition in ('unsupported','sham'):
                np.testing.assert_array_equal(conditions[condition][0],conditions['supported'][0])
            np.testing.assert_array_equal(masks['unsupported'][1:].sum((1,2)),masks['sham'][1:].sum((1,2)))
            # Sham removes only unrelated pixels; supported keeps only the occluder mask.
            assert not (masks['sham'][1:]&evidence[1:]&~masks['supported'][1:]).any()
            assert not (masks['unsupported'][1:]&~(evidence[1:]|masks['supported'][1:])).any()
            if reference is None: reference=conditions['unsupported']
            else: np.testing.assert_array_equal(reference,conditions['unsupported'])
            # Recorded chronological sequence must actually move both camera and foreground.
            centres=-(E[:,:3,:3].transpose(0,2,1)@E[:,:3,3,None])[...,0]
            span=float(np.linalg.norm(centres[:,None]-centres[None],axis=-1).max())
            assert span>.5
            assert any(not np.array_equal(masks['supported'][0],m) for m in masks['supported'][1:])
            reports.append(dict(case=block+'/'+name,frames=len(depth),target_pixels=int(R.sum()),
                                camera_span_m=span))
    return dict(passed=True,rows=reports)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,required=True)
    args=parser.parse_args()
    result=validate(args.suite)
    (args.suite/'persisted_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
