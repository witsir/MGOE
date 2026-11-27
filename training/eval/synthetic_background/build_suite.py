"""Render a suite with one fresh Blender process per block, then assemble and validate it.

python build_suite.py --assets ASSETS --out SUITE --blender BLENDER_DIR --jobs 4 --threads 5
(run inside the BlenderProc uv environment so `blenderproc` is on PATH).
A suite gets manifest.json only after every block rendered and validate.py passed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from validate import validate

SOURCES = ("generate.py", "carrier.py", "protocol.py", "build_suite.py", "validate.py",
           "layout.py", "scene.py", "catalog.py", "audit_render.py")


def render(block, args):
    seed, texture, baseline = block
    name = f'seed{seed:03d}_{texture}_{baseline}'
    log = args.out/'logs'/f'{name}.log'
    cmd = ['blenderproc', 'run', '--custom-blender-path', str(args.blender), str(HERE/'generate.py'),
           '--assets', str(args.assets), '--out', str(args.out), '--block', str(seed), texture, baseline,
           '--resolution', str(args.resolution), '--samples', str(args.samples), '--frames', str(args.frames),
           '--device', args.device, '--threads', str(args.threads)]
    with open(log, 'w') as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    done = code == 0 and (args.out/name/'rows.json').exists()
    audit = audit_block(args.out/name, args) if done else None
    ok = done and audit['changed_fraction'] < 1e-3
    if audit is not None:
        (args.out/name/'audit.json').write_text(json.dumps(audit, indent=2))
    print(f'{name}: {"ok" if ok else f"FAILED (exit {code}, audit {audit}, see {log})"}', flush=True)
    return name, ok


def audit_block(block, args):
    """Saved scene re-rendered in a fresh process must reproduce the saved clean frame."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/'frame.png'
        subprocess.run([str(args.blender/'blender'), '--background', str(block/'object_large.blend'),
                        '--python', str(HERE/'audit_render.py'), '--', str(out)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        again = np.asarray(Image.open(out).convert('RGB'), np.int16)
    # inference order puts the target first, so chronological frame 0 is file 001
    saved = np.asarray(Image.open(block/'object_large'/'clean'/'001.png'), np.int16)
    changed = np.abs(again-saved).max(-1) > 8
    # Outside the object neighbourhood the saved frame reuses the empty render (BVH edge noise only).
    return dict(frame='clean/001.png', changed_fraction=float(changed.mean()),
                mean_abs_diff=float(np.abs(again-saved).mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--blender', type=Path, required=True, help='Blender 4.2.1 directory for BlenderProc')
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(8)))
    p.add_argument('--textures', nargs='+', choices=['textured', 'low'], default=['textured', 'low'])
    p.add_argument('--baselines', nargs='+', choices=['narrow', 'wide'], default=['narrow', 'wide'])
    p.add_argument('--resolution', type=int, default=518)
    p.add_argument('--samples', type=int, default=64)
    p.add_argument('--frames', type=int, default=13)
    p.add_argument('--device', choices=['cpu', 'gpu'], default='cpu')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--threads', type=int, default=5, help='render threads per block process')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'logs').mkdir()
    blocks = [(s, t, b) for s in args.seeds for t in args.textures for b in args.baselines]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda block: render(block, args), blocks))
    failed = [name for name, ok in results if not ok]
    if failed:
        sys.exit(f'{len(failed)} block(s) failed, no manifest written: {failed}')
    hashes = {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in SOURCES}
    rows, used = [], set()
    for name, _ in results:
        info = json.loads((args.out/name/'rows.json').read_text())
        if info['source_sha256'] != hashes:
            sys.exit(f'{name} was rendered by different source files')
        rows += info['rows']
        layout = json.loads((args.out/name/'validation.json').read_text())['layout']
        used |= {layout['floor'], layout['wall'], layout['support']['model'], layout['hidden']['model'],
                 *(i['model'] for i in layout['furniture'])}
    catalog = json.loads((args.assets/'catalog.json').read_text())['assets']
    order = [args.frames//2] + [i for i in range(args.frames) if i != args.frames//2]
    manifest = dict(
        version=5, preview_fps=5, role='mechanism_diagnostic_not_training', target_view=0,
        depth='camera_z_metres', extrinsics='OpenCV_camera_from_world',
        chronological_target_frame=args.frames//2, inference_frame_order=order, pixel_centres='integer',
        lighting='fixed_area_lights_direct_only_hidden_object_shadow_disabled',
        blender=info['blender'], blenderproc='2.8.0', process_per_block=True,
        generation={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, rows=rows,
        asset_sources={k: catalog[k] for k in sorted(used)},
        carrier=dict(catalog['CesiumMan'], modifications='Two-arm carry pose and seeded straight walk; original Cesium logo retained'),
        source_sha256=hashes)
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    # Re-read every persisted file; a suite without a passing check keeps no manifest.
    try:
        report = validate(args.out)
    except Exception:
        (args.out/'manifest.json').rename(args.out/'manifest.failed.json')
        raise
    (args.out/'persisted_validation.json').write_text(json.dumps(report, indent=2))
    links = '\n'.join(f'<h2>{f.parent.name}</h2><img width="1344" src="{f.relative_to(args.out)}">'
                      for f in sorted(args.out.glob('*/preview.png')))
    for f in sorted(args.out.glob('*/*/sequence.html')):
        links += f'<p><a href="{f.relative_to(args.out)}">{f.parent.parent.name} / {f.parent.name}：完整时间序列、动态预览</a></p>'
    (args.out/'index.html').write_text(
        '<meta charset="utf-8"><title>OCCAM 背景观测配对场景</title><h1>背景观测配对场景</h1>'
        '<p>每行：干净目标 GT｜真实人箱遮挡｜目标帧输入｜来源帧 supported / unsupported / sham（取证据像素最多的来源帧）。'
        '行间为空承托面、物体、放大物体；人物为带骨骼的 CesiumMan（Cesium，CC-BY-4.0），已修改为托箱行走；'
        '家具、物体与贴图来自 Poly Haven（CC0）。</p>' + links)
    print(f'VALIDATED: {len(rows)} cases/conditions -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
