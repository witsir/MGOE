import blenderproc as bproc
# Run with blenderproc run generate.py --out ... (not ordinary Python).
# Seeded furnished room; hidden object variants, real 3D occluder silhouette.
import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import shutil

import bpy
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import GEOMETRIES, apply_mask, condition_masks, dilate_mask, observed_from_sources
from layout import HAND_Z, LARGE_SCALE, sample_layout
from catalog import SUPPORTS
from scene import add_lights, build_room, flatten_materials, import_asset, place, support_top
from carrier import create_carrier

OUTPUTS_ENABLED = False
ASSET_DIR = None
CATALOG = None
LAST_RENDERS = None
SOURCE_HASHES = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                 for name in ("generate.py", "carrier.py", "protocol.py", "build_suite.py", "validate.py",
                              "layout.py", "scene.py", "catalog.py", "audit_render.py")}


def cuboid(name, size, color):
    obj = bproc.object.create_primitive('CUBE', scale=np.array(size)/2)
    obj.set_name(name)
    mat = bproc.material.create(name)
    mat.set_principled_shader_value('Base Color', (*color, 1))
    mat.set_principled_shader_value('Roughness', .8)
    obj.replace_materials(mat)
    return obj.blender_obj


def build_scene(texture, baseline, layout, size, samples, device, threads):
    global OUTPUTS_ENABLED
    bproc.clean_up()
    build_room(layout, ASSET_DIR, CATALOG)
    # Furniture: support under the hidden object, then context items.
    support = layout['support']
    pivot, support_meshes, _ = import_asset(ASSET_DIR/CATALOG[support['model']]['file'], 'support')
    place(pivot, support['position'], support['yaw'])
    for k, item in enumerate(layout['furniture']):
        pivot, _, _ = import_asset(ASSET_DIR/CATALOG[item['model']]['file'], f"{item['kind']} {k}")
        place(pivot, item['position'], item['yaw'])
    hidden = layout['hidden']
    x, y, top = hidden['position']
    top = support_top(support_meshes, x, y, top)
    target, target_meshes, _ = import_asset(ASSET_DIR/CATALOG[hidden['model']]['file'], 'hidden object')
    place(target, (x, y, top), hidden['yaw'], hidden['scale'])
    if texture == 'low':
        flatten_materials(target_meshes)
    for obj in target_meshes:
        obj['category_id'] = 1
        # No hidden-object shadows/reflections can disclose the variant elsewhere.
        obj.visible_shadow = False; obj.visible_diffuse = False; obj.visible_glossy = False
    K = np.array([[size*.9, 0, size/2], [0, size*.9, size/2], [0, 0, 1.]])
    bproc.camera.set_intrinsics_from_K_matrix(K, size, size, clip_start=.1, clip_end=20)
    poses = []
    look_at = np.array(layout['look_at'])
    for loc in np.array(layout['cameras'][baseline]):
        rot = bproc.camera.rotation_from_forward_vec(look_at-loc)
        pose = bproc.math.build_transformation_mat(loc, rot); bproc.camera.add_camera_pose(pose); poses.append(pose)
    extrinsics = np.linalg.inv(np.array(poses)@np.diag([1, -1, -1, 1]))
    frames = len(poses)
    # Fixed area lights and exposure, direct illumination only for causal control.
    add_lights(layout, bproc)
    bpy.context.scene.world.color = (0, 0, 0)
    bproc.renderer.set_max_amount_of_samples(samples); bproc.renderer.set_denoiser(None)
    bproc.renderer.set_render_devices(use_only_cpu=device == 'cpu')
    bpy.context.scene.cycles.seed = layout['seed']; bpy.context.scene.cycles.use_animated_seed = False
    bpy.context.scene.cycles.max_bounces = 1
    bpy.context.scene.cycles.diffuse_bounces = 0; bpy.context.scene.cycles.glossy_bounces = 0
    bpy.context.scene.cycles.use_adaptive_sampling = False
    bpy.context.scene.render.threads_mode = 'FIXED'; bpy.context.scene.render.threads = threads
    bpy.context.scene.view_settings.view_transform = 'Standard'; bpy.context.scene.view_settings.exposure = 0
    if not OUTPUTS_ENABLED:
        bproc.renderer.enable_depth_output(activate_antialiasing=False)
        bproc.renderer.enable_segmentation_output(map_by=['class'], default_values={'class': 0})
        OUTPUTS_ENABLED = True
    walk = layout['walk']
    box_size = walk['box']
    human, contacts = create_carrier(ASSET_DIR/'CesiumMan.glb', walk['path'], walk['yaw'], box_size[1],
                                     walk['phase'], HAND_Z)
    box = cuboid('carried box', box_size, (.48, .29, .12))
    # Packing tape on both sides and the top makes the box orientation visible.
    tapes = [cuboid('box tape', (.10, .006, box_size[2]), (.68, .51, .28)) for _ in range(2)]
    tapes.append(cuboid('box tape top', (.10, box_size[1], .006), (.68, .51, .28)))
    for tape, offset in zip(tapes, [(0, -box_size[1]/2-.002, 0), (0, box_size[1]/2+.002, 0), (0, 0, box_size[2]/2+.002)]):
        tape.parent = box
        tape.location = offset
    box.rotation_euler.z = walk['yaw']
    for obj in [box, *tapes]:
        obj['category_id'] = 2
        human.append(obj)
        obj.visible_shadow = False; obj.visible_diffuse = False; obj.visible_glossy = False
    for frame, (bx, by) in enumerate(walk['path']):
        box.location = (bx, by, HAND_Z-.08+box_size[2]/2)
        box.keyframe_insert('location', frame=frame)
    # Importing an animated glTF changes frame bounds: restore our camera timeline.
    bpy.context.scene.frame_start = 0; bpy.context.scene.frame_end = frames
    bpy.context.scene.render.fps = 5
    for i, obj in enumerate(bproc.object.get_all_mesh_objects(), 1): obj.blender_obj.pass_index = i
    return dict(target=target, target_meshes=target_meshes, scale=hidden['scale'], human=human,
                contacts=contacts, K=K, extrinsics=extrinsics)


def render_variant(state, geometry, blend_path):
    for obj in state['target_meshes']:
        obj.hide_render = geometry == 'empty'
    state['target'].scale = (state['scale'] * (LARGE_SCALE if geometry == 'object_large' else 1.),)*3
    for obj in state['human']:
        obj.hide_render = True
    bpy.context.view_layer.update()
    clean=bproc.renderer.render()
    for obj in state['human']:
        obj.hide_render = False
    bpy.context.view_layer.update()
    dirty=bproc.renderer.render()
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path.resolve()))
    depth=np.asarray(clean['depth'],np.float32)
    assert np.isfinite(depth).all() and (depth<20).all(), 'Room depth outside 20 metres'
    # Cameras keep clear of furniture and walls; anything nearer means a camera inside geometry.
    assert (depth>.2).all(), f'Camera within 0.2 m of geometry in frames {np.flatnonzero((depth<=.2).any((1,2))).tolist()}'
    result=dict(rgb=np.asarray(clean['colors'],np.uint8)[...,:3],depth=depth,
                raw_rgb=np.asarray(dirty['colors'],np.uint8)[...,:3],
                occluder=np.asarray(dirty['class_segmaps'])==2,
                target=np.asarray(clean['class_segmaps'])==1,K=state['K'],extrinsics=state['extrinsics'])
    return result


def write_block(root, texture, baseline, seed, args):
    block = root / f'seed{seed:03d}_{texture}_{baseline}'
    block.mkdir()
    geometries = GEOMETRIES
    # Recreating identical rooms produced different background sampling noise in
    # Blender 4.2.1. Reuse scene objects, lights and cameras across the variants;
    # the exact input-equality check below remains the acceptance criterion.
    layout = sample_layout(seed, args.frames, CATALOG)
    state = build_scene(texture, baseline, layout, args.resolution, args.samples, args.device, args.threads)
    renders = {g: render_variant(state, g, block/f'{g}.blend') for g in geometries}
    global LAST_RENDERS
    LAST_RENDERS = (block, renders)
    # Scoring retains target-first convention; browsing retains chronological order.
    target_frame=args.frames//2
    order=[target_frame]+[i for i in range(args.frames) if i!=target_frame]
    for r in renders.values():
        for key in ('rgb','depth','raw_rgb','occluder','target','extrinsics'):
            r[key]=r[key][order]
    # Hiding or rescaling the object rebuilds Cycles' BVH, which alters sampling noise
    # at unrelated geometric edges. The object casts no shadow and no indirect light,
    # so it only affects its projection plus the antialiasing footprint: outside
    # that neighbourhood every variant reuses the empty-support render.
    base = renders['empty']
    for g in geometries[1:]:
        r = renders[g]
        keep = dilate_mask(r['target'], radius=2)
        for key in ('rgb', 'raw_rgb'):
            r[key] = np.where(keep[..., None], r[key], base[key])
        r['depth'] = np.where(keep, r['depth'], base['depth'])
    union = np.logical_or.reduce([r['target'] for r in renders.values()])
    # Include projections of the same target rays for every background variant,
    # including the support/wall surface behind the removed object.
    yy,xx=np.where(union[0])
    for r in renders.values():
        rays=np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(r['K']).T
        cam=rays*r['depth'][0,yy,xx,None]
        E=r['extrinsics'][0]; world=(cam-E[:3,3])@E[:3,:3]
        for v in range(1,len(union)):
            E=r['extrinsics'][v]; pc=world@E[:3,:3].T+E[:3,3]
            uv=pc@r['K'].T; uv=uv[:,:2]/uv[:,2:]
            xy=np.rint(uv).astype(int); h,w=union[v].shape
            good=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
            union[v,xy[good,1],xy[good,0]]=True
    # Dilated projections, not one bounding box: at wide angles the object and the surface
    # behind it project far apart, and a box spanning both would hide unrelated content.
    evidence = dilate_mask(union, radius=max(4, args.resolution//100))
    motion_masks=dilate_mask(renders['empty']['occluder'],radius=2)
    evidence[0] = motion_masks[0]
    assert not (dilate_mask(union[0], radius=2) & ~evidence[0]).any(), 'Box fails to cover the hidden object'
    # Every input frame uses the actual animated person/box, with its own mask.
    for r in renders.values():
        r['clean_rgb'] = r['rgb'].copy()
        r['rgb'] = r['raw_rgb'].copy()
    masks = condition_masks(evidence, motion_masks)
    assert (masks['sham'].sum((1,2))==masks['unsupported'].sum((1,2))).all()
    assert not (masks['sham'][1:] & evidence[1:] & ~motion_masks[1:]).any()
    masks['clean'] = np.zeros_like(evidence)
    # All geometry information must disappear in the unsupported condition,
    # including silhouette and texture displacement. Never silently tolerate leakage.
    masked = [apply_mask(r['rgb'], masks['unsupported']) for r in renders.values()]
    if any(not np.array_equal(masked[0], x) for x in masked[1:]):
        differences = [np.argwhere(np.any(masked[0] != x, axis=-1))[:5].tolist() for x in masked[1:]]
        view = next(v for x in masked[1:] for v in range(len(x)) if (masked[0][v] != x[v]).any())
        for g, x, r in zip(geometries, masked, renders.values()):
            Image.fromarray(np.concatenate([x[view], r['clean_rgb'][view]], 1)).save(block/f'{g}.leak-view{view}.png')
        raise ValueError(f'Hidden-geometry RGB leakage outside common masks [view,y,x]: {differences}')
    # Same scored target pixels across geometry variants and conditions.
    region = union[0].copy()
    for r in renders.values():
        for c in ('supported', 'sham'):
            region &= observed_from_sources(r['depth'], r['extrinsics'], r['K'], masks[c])
    assert region.sum() >= max(100, args.resolution**2*.002), 'Insufficient common recoverable target'
    rows = []
    previews = []
    # Preview the source frame that contributes most evidence pixels.
    best = 1 + int(np.argmax((evidence[1:] & ~motion_masks[1:]).sum((1, 2))))
    for geometry, r in renders.items():
        case = block / geometry
        case.mkdir()
        unsupported_seen = observed_from_sources(r['depth'], r['extrinsics'], r['K'], masks['unsupported'])
        assert not unsupported_seen[region].any(), 'Background evidence remains in unsupported inputs'
        control = ~evidence[0] & np.isfinite(r['depth'][0]) & (r['depth'][0] > 0) & (r['depth'][0] < 20)
        np.savez_compressed(case/'gt.npz', depth=r['depth'], K=r['K'], extrinsics=r['extrinsics'],
                            target_region=region, control_region=control, evidence_mask=evidence, object_region=r['target'][0])
        (case/'raw').mkdir()
        for v, rgb in enumerate(r['rgb']):
            Image.fromarray(rgb).save(case/'raw'/f'{v:03d}.png')
        (case/'clean').mkdir()
        for v, rgb in enumerate(r['clean_rgb']):
            Image.fromarray(rgb).save(case/'clean'/f'{v:03d}.png')
        Image.fromarray(region.astype(np.uint8)*255).save(case/'target_region.png')
        for condition, mask in masks.items():
            rgb = r['clean_rgb'].copy() if condition == 'clean' else apply_mask(r['rgb'], mask)
            dest = case/condition
            (dest/'images').mkdir(parents=True)
            (dest/'masks').mkdir()
            for v in range(len(rgb)):
                Image.fromarray(rgb[v]).save(dest/'images'/f'{v:03d}.png')
                Image.fromarray(mask[v].astype(np.uint8)*255).save(dest/'masks'/f'{v:03d}.png')
            rows.append(dict(case=str(case.relative_to(root)), condition=condition, views=len(rgb),
                             target_pixels=int(region.sum()), control_pixels=int(control.sum())))
        write_sequence_preview(case,r,masks,order)
        previews.append([r['clean_rgb'][0], r['raw_rgb'][0], apply_mask(r['rgb'], masks['supported'])[0],
                         apply_mask(r['rgb'], masks['supported'])[best],
                         apply_mask(r['rgb'], masks['unsupported'])[best], apply_mask(r['rgb'], masks['sham'])[best]])
    tile = 224
    labels = ('clean GT', 'raw human+box', 'target input', 'source supported', 'source unsupported', 'source sham')
    gallery = Image.new('RGB', (tile*len(labels), (tile+24)*3), 'white')
    draw = ImageDraw.Draw(gallery)
    for i, row in enumerate(previews):
        for j, rgb in enumerate(row):
            gallery.paste(Image.fromarray(rgb).resize((tile, tile)), (j*tile, i*(tile+24)+24))
            draw.text((j*tile+4, i*(tile+24)+5), f'{geometries[i]} | {labels[j]}', fill='black')
    gallery.save(block/'preview.png')
    (block/'validation.json').write_text(json.dumps(dict(unsupported_rgb_identical=True,
        target_rgb_identical=True, unsupported_source_support=0, common_target_pixels=int(region.sum()),
        sham_equal_area=True, motion_mask_margin_pixels=2, chronological_target_frame=target_frame, inference_frame_order=order,
        max_hand_contact_error_m=float(max(state['contacts'])), layout=layout,
        source_frames_with_evidence=int((evidence[1:]&~motion_masks[1:]).any((1,2)).sum()), depth_range_m=[float(min(r['depth'].min() for r in renders.values())),float(max(r['depth'].max() for r in renders.values()))],
        object_projected_pixels={g:[int(t.sum()) for t in r['target']] for g,r in renders.items()}), indent=2))
    return rows


def save_failure_sheet():
    """On a failed check, keep the raw frames with the hidden object tinted red for diagnosis."""
    if LAST_RENDERS is None:
        return
    block, renders = LAST_RENDERS
    r = renders[GEOMETRIES[-1]]
    tiles = []
    for rgb, target in zip(r['raw_rgb'], r['target']):
        img = rgb.astype(np.float32)
        img[target] = .5*img[target] + .5*np.array([255, 0, 0])
        tiles.append(Image.fromarray(img.astype(np.uint8)).resize((200, 200)))
    sheet = Image.new('RGB', (200*5, 200*((len(tiles)+4)//5)), 'white')
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 5)*200, (i//5)*200))
    sheet.save(block/'failure_raw_frames.jpg')


def write_sequence_preview(case, render, masks, order):
    timeline=np.argsort(order)
    frames=[]
    thumbs=[]
    draw_size=256
    for t,i in enumerate(timeline):
        rgb=render['raw_rgb'][i]
        clean=render['clean_rgb'][i]
        masked=apply_mask(render['rgb'],masks['supported'])[i]
        panel=Image.new('RGB',(draw_size*3,draw_size+28),'white')
        d=ImageDraw.Draw(panel)
        for j,(img,label) in enumerate(((rgb,'RAW'),(masked,'MODEL INPUT'),(clean,'BACKGROUND GT'))):
            panel.paste(Image.fromarray(img).resize((draw_size,draw_size)),(j*draw_size,28))
            d.text((j*draw_size+6,6),f'Frame {t:02d} | {label}',fill='black')
        frames.append(panel)
        thumb=Image.fromarray(rgb).resize((196,196))
        thumbs.append(thumb)
    frames[0].save(case/'sequence.gif',save_all=True,append_images=frames[1:],duration=220,loop=0)
    if shutil.which('ffmpeg'):
        video_frames=case/'preview_frames';video_frames.mkdir()
        for t,frame in enumerate(frames): frame.save(video_frames/f'{t:03d}.png')
        subprocess.run(['ffmpeg','-loglevel','error','-y','-framerate','5','-i',str(video_frames/'%03d.png'),
                        '-c:v','libx264','-pix_fmt','yuv420p',str(case/'sequence.mp4')],check=True)
        shutil.rmtree(video_frames)
    sheet=Image.new('RGB',(196*4,220*((len(thumbs)+3)//4)),'white')
    d=ImageDraw.Draw(sheet)
    for t,thumb in enumerate(thumbs):
        x,y=(t%4)*196,(t//4)*220
        sheet.paste(thumb,(x,y+24));d.text((x+6,y+5),f'Frame {t:02d}',fill='black')
    sheet.save(case/'contact_sheet.jpg')
    paths=[f'raw/{i:03d}.png' for i in timeline]
    html='<meta charset="utf-8"><title>搬箱序列</title><h1>完整时间序列</h1><p>左：原始动态输入；中：实际均值填充输入；右：同相机静态背景 GT。</p><img src="sequence.gif"><h2>逐帧检查</h2>'
    html+=f'<input id="slider" type="range" min="0" max="{len(paths)-1}" value="0"><span id="label">0</span><br><img id="frame" width="650" src="{paths[0]}"><script>const paths={json.dumps(paths)};slider.oninput=()=>{{frame.src=paths[+slider.value];label.textContent=slider.value;}};</script>'
    if (case/'sequence.mp4').exists(): html+='<h2>视频</h2><video controls loop src="sequence.mp4" width="768"></video>'
    html+='<p>人体：CesiumMan，Cesium，CC-BY-4.0；修改了搬运动作与轨迹；原 Cesium 标识保留。家具、物体与贴图：Poly Haven，CC0。</p>'
    (case/'sequence.html').write_text(html)


def main():
    """Render one block in a fresh Blender process (build_suite.py runs one process per block).

    BlenderProc renders with Cycles persistent data; reusing a process across blocks was
    observed to carry stale image textures from earlier blocks into later renders.
    """
    global ASSET_DIR, CATALOG
    p = argparse.ArgumentParser()
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True, help='existing suite directory')
    p.add_argument('--block', nargs=3, metavar=('SEED', 'TEXTURE', 'BASELINE'), required=True)
    p.add_argument('--resolution', type=int, default=518)
    p.add_argument('--samples', type=int, default=64)
    p.add_argument('--frames', type=int, default=13)
    p.add_argument('--device', choices=['cpu', 'gpu'], default='cpu')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    seed, texture, baseline = int(args.block[0]), args.block[1], args.block[2]
    if texture not in ('textured', 'low') or baseline not in ('narrow', 'wide'):
        p.error('TEXTURE must be textured|low and BASELINE narrow|wide')
    if args.frames < 5 or args.frames % 2 != 1:
        p.error('--frames must be odd and at least 5')
    ASSET_DIR = args.assets
    assert (ASSET_DIR/'catalog.json').exists(), 'Run fetch_assets.py first'
    CATALOG = json.loads((ASSET_DIR/'catalog.json').read_text())['assets']
    assert all('measured_m' in v for v in CATALOG.values() if v['kind'] == 'model'), 'Run measure_assets.py first'
    assert all('top_m' in CATALOG[k] for k in SUPPORTS), 'Run measure_assets.py first'
    bproc.init()
    try:
        rows = write_block(args.out, texture, baseline, seed, args)
    except Exception:
        save_failure_sheet()
        raise
    block = args.out/f'seed{seed:03d}_{texture}_{baseline}'
    (block/'rows.json').write_text(json.dumps(dict(
        rows=rows, blender=bpy.app.version_string, source_sha256=SOURCE_HASHES), indent=2))
    print(f'BLOCK DONE: {block}', flush=True)


if __name__ == '__main__':
    main()
