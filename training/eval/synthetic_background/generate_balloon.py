import blenderproc as bproc

"""Generate one synthetic-background v2 block with a single physical balloon.

Run through BlenderProc, one fresh process per block:

  blenderproc run --custom-blender-path BLENDER generate_balloon.py \
      --assets ASSETS --reference indoor_furnished_v1 --out SUITE \
      --block 0 textured wide

The room, furniture, hidden object, lighting and cameras are rebuilt from the
v1 block's validation.json.  The v1 clean RGB, clean depth and target object
masks are reused so that the only change relative to v1 is the occluder.
"""
import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from protocol import (FILL, apply_mask, dilate_mask, masks_cover_all_frames,
                      observed_from_sources_points)
from layout import LARGE_SCALE
from catalog import SUPPORTS
from scene import add_lights, build_room, flatten_materials, import_asset, place, support_top
from balloon import (BALLOON_CATEGORY, MASK_MARGIN_PX, SHAM_AREA_TOL,
                     BALLOON_D_MIN_M, BALLOON_R_MAX_M, COVERAGE_MARGIN_PX,
                     SHAM_OFFSET_GAP_PX, angular_distance, balloon_positions,
                     camera_center, choose_radius, estimate_sham_distance,
                     fill_missing_positions, mask_iou, object_extent,
                     offset_centers, pixel_angle, position_at_pixel,
                     project_point, world_ray)

GEOMETRIES = ("empty", "object", "object_large")
CONDITIONS = ("supported", "unsupported", "sham")
SOURCES = ("generate_balloon.py", "balloon.py", "protocol.py", "build_suite_balloon.py",
           "validate.py", "validate_balloon.py", "layout.py", "scene.py", "catalog.py",
           "audit_render.py")
SOURCE_HASHES = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                 for name in SOURCES if (HERE / name).exists()}

OUTPUTS_ENABLED = False
ASSET_DIR = None
CATALOG = None
LAST_RENDERS = None
FILL_U8 = np.rint(FILL * 255).astype(np.uint8)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})


def _reorder(a, order):
    """Chronological array [V,...] -> inference order given order[inf] = chrono."""
    return np.asarray(a)[np.asarray(order, int)]


def _to_chrono(a, order):
    """Inference-order array -> chronological order."""
    return np.asarray(a)[np.argsort(np.asarray(order, int))]


def create_balloon(radius):
    """One joined opaque UV sphere with a small neck, category 2."""
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16,
                                         radius=float(radius), location=(0, 0, 0))
    body = bpy.context.active_object
    body.name = "synthetic balloon"
    # Small neck joined into the same object; it points down in world space.
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.16 * radius,
                                    radius2=0.28 * radius, depth=0.28 * radius,
                                    location=(0, 0, -radius - 0.14 * radius))
    neck = bpy.context.active_object
    bpy.ops.object.select_all(action='DESELECT')
    body.select_set(True)
    neck.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    balloon = bpy.context.active_object
    balloon.name = "synthetic balloon"
    mat = bpy.data.materials.new("balloon rubber")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.78, 0.045, 0.045, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.38
    bsdf.inputs["Metallic"].default_value = 0.0
    balloon.data.materials.clear()
    balloon.data.materials.append(mat)
    balloon["category_id"] = BALLOON_CATEGORY
    balloon["body_radius_m"] = float(radius)
    balloon["collision_radius_m"] = float(radius * 1.35)
    balloon.visible_shadow = False
    balloon.visible_diffuse = False
    balloon.visible_glossy = False
    balloon.rotation_euler = (0.0, 0.0, 0.0)
    balloon.location = (0.0, 0.0, 0.0)
    return balloon


def build_scene(layout, texture, baseline, size, samples, device, threads):
    global OUTPUTS_ENABLED
    bproc.clean_up()
    build_room(layout, ASSET_DIR, CATALOG)
    support = layout["support"]
    pivot, support_meshes, _ = import_asset(ASSET_DIR / CATALOG[support["model"]]["file"], "support")
    place(pivot, support["position"], support["yaw"])
    for k, item in enumerate(layout["furniture"]):
        pivot, _, _ = import_asset(ASSET_DIR / CATALOG[item["model"]]["file"], f"{item['kind']} {k}")
        place(pivot, item["position"], item["yaw"])
    hidden = layout["hidden"]
    x, y, top = hidden["position"]
    top = support_top(support_meshes, x, y, top)
    target, target_meshes, _ = import_asset(ASSET_DIR / CATALOG[hidden["model"]]["file"], "hidden object")
    place(target, (x, y, top), hidden["yaw"], hidden["scale"])
    if texture == "low":
        flatten_materials(target_meshes)
    for obj in target_meshes:
        obj["category_id"] = 1
        obj.visible_shadow = False
        obj.visible_diffuse = False
        obj.visible_glossy = False
    K = np.array([[size * .9, 0, size / 2], [0, size * .9, size / 2], [0, 0, 1.]])
    bproc.camera.set_intrinsics_from_K_matrix(K, size, size, clip_start=.1, clip_end=20)
    poses = []
    look_at = np.array(layout["look_at"])
    for loc in np.array(layout["cameras"][baseline]):
        rot = bproc.camera.rotation_from_forward_vec(look_at - loc)
        pose = bproc.math.build_transformation_mat(loc, rot)
        bproc.camera.add_camera_pose(pose)
        poses.append(pose)
    extrinsics = np.linalg.inv(np.array(poses) @ np.diag([1, -1, -1, 1]))
    frames = len(poses)
    add_lights(layout, bproc)
    bpy.context.scene.world.color = (0, 0, 0)
    bproc.renderer.set_max_amount_of_samples(samples)
    bproc.renderer.set_denoiser(None)
    bproc.renderer.set_render_devices(use_only_cpu=device == "cpu")
    bpy.context.scene.cycles.seed = layout["seed"]
    bpy.context.scene.cycles.use_animated_seed = False
    bpy.context.scene.cycles.max_bounces = 1
    bpy.context.scene.cycles.diffuse_bounces = 0
    bpy.context.scene.cycles.glossy_bounces = 0
    bpy.context.scene.cycles.use_adaptive_sampling = False
    bpy.context.scene.render.threads_mode = "FIXED"
    bpy.context.scene.render.threads = threads
    bpy.context.scene.view_settings.view_transform = "Standard"
    bpy.context.scene.view_settings.exposure = 0
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_end = frames
    bpy.context.scene.render.fps = 5
    if not OUTPUTS_ENABLED:
        bproc.renderer.enable_depth_output(activate_antialiasing=False)
        bproc.renderer.enable_segmentation_output(map_by=["class"],
                                                  default_values={"class": 0})
        OUTPUTS_ENABLED = True
    for i, obj in enumerate(bproc.object.get_all_mesh_objects(), 1):
        obj.blender_obj.pass_index = i
    return dict(target=target, target_meshes=target_meshes, scale=hidden["scale"],
                K=K, extrinsics=extrinsics, frames=frames, resolution=size)


def set_geometry(state, geometry):
    for obj in state["target_meshes"]:
        obj.hide_render = geometry == "empty"
    factor = LARGE_SCALE if geometry == "object_large" else 1.0
    state["target"].scale = (state["scale"] * factor,) * 3
    bpy.context.view_layer.update()


def set_trajectory(balloon, positions):
    balloon.animation_data_clear()
    for i, p in enumerate(positions):
        balloon.location = tuple(float(x) for x in p)
        balloon.keyframe_insert("location", frame=i)
    for curve in balloon.animation_data.action.fcurves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"
    bpy.context.view_layer.update()


def _render_current():
    r = bproc.renderer.render()
    rgb = np.asarray(r["colors"], np.uint8)[..., :3]
    depth = np.asarray(r["depth"], np.float32)
    seg = np.asarray(r["class_segmaps"])
    if seg.ndim == 4 and seg.shape[-1] == 1:
        seg = seg[..., 0]
    return dict(rgb=rgb, depth=depth, seg=seg)


def render_trajectory(balloon, positions, samples, frames=None):
    set_trajectory(balloon, positions)
    balloon.hide_render = False
    n = len(positions)
    # BlenderProc treats frame_end as the next free frame (exclusive).
    if frames is None:
        bpy.context.scene.frame_start = 0
        bpy.context.scene.frame_end = n
    else:
        bpy.context.scene.frame_start = int(frames)
        bpy.context.scene.frame_end = int(frames) + 1
    bproc.renderer.set_max_amount_of_samples(int(samples))
    bpy.context.scene.cycles.samples = int(samples)
    return _render_current()


def render_clean_segmentation(balloon, state, geometry):
    if geometry == "empty":
        return np.zeros((state["frames"], state["resolution"], state["resolution"]), bool)
    set_geometry(state, geometry)
    balloon.hide_render = True
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_end = state["frames"]  # BlenderProc: exclusive
    bproc.renderer.set_max_amount_of_samples(1)
    bpy.context.scene.cycles.samples = 1
    r = _render_current()
    balloon.hide_render = False
    return np.asarray(r["seg"] == 1, bool)


def build_scene_bvh(balloon, state):
    """World-space BVH of every rendered static mesh except the balloon."""
    set_geometry(state, "object_large")
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    verts, faces = [], []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj is balloon or obj.hide_render:
            continue
        try:
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
        except Exception:
            continue
        if mesh is None or len(mesh.polygons) == 0:
            if mesh is not None:
                evaluated.to_mesh_clear()
            continue
        base = len(verts)
        mat = obj.matrix_world
        verts.extend([mat @ v.co for v in mesh.vertices])
        faces.extend([tuple(base + i for i in p.vertices) for p in mesh.polygons])
        evaluated.to_mesh_clear()
    if not faces:
        raise RuntimeError("empty scene BVH")
    return BVHTree.FromPolygons(verts, faces)


def clearance(tree, p):
    hit = tree.find_nearest(Vector(tuple(float(x) for x in p)))
    return float("inf") if hit is None or hit[0] is None else float(hit[3])


def is_visible(tree, camera, point, radius):
    origin = Vector(tuple(float(x) for x in camera))
    target = Vector(tuple(float(x) for x in point))
    d = target - origin
    dist = d.length
    if dist <= 0:
        return False
    hit = tree.ray_cast(origin, d / dist, dist)
    if hit is None or hit[0] is None:
        return True
    return float(hit[3]) >= dist - radius * 1.35 - 0.02


def _object_center_ray_ok(tree, E, K, u, v, D, R, why=None):
    C = camera_center(E)
    p = position_at_pixel(E, K, u, v, D)
    clear = clearance(tree, p)
    cam_dist = float(np.linalg.norm(p - C))
    vis = is_visible(tree, C, p, R)
    ok = clear > R * 1.35 + 0.005 and cam_dist > R * 1.35 + 0.10 and vis
    if why is not None and not ok:
        why.append(f"clear={clear:.3f} cam={cam_dist:.3f} vis={vis} D={D:.3f}")
    return ok


def _candidate_center(e, angle, gap_px=SHAM_OFFSET_GAP_PX):
    r_obj = e["f_eff"] * math.tan(e["theta"])
    r_ball = e["f_eff"] * math.tan(e["theta_margin"])
    dist = r_obj + r_ball + gap_px
    return (e["u"] + dist * math.cos(angle),
            e["v"] + dist * math.sin(angle),
            r_obj, r_ball)


def _in_image(u, v, r, shape):
    h, w = shape
    return (u - r - 2 >= 0 and u + r + 2 <= w - 1 and
            v - r - 2 >= 0 and v + r + 2 <= h - 1)


def _intermediate_ok(tree, positions, extrinsics, R, samples=5):
    for i in range(len(positions) - 1):
        p0 = np.asarray(positions[i], np.float64)
        p1 = np.asarray(positions[i + 1], np.float64)
        C0 = camera_center(extrinsics[i])
        C1 = camera_center(extrinsics[i + 1])
        for t in np.linspace(0, 1, samples + 1):
            p = (1 - t) * p0 + t * p1
            if clearance(tree, p) <= R * 1.35 + 0.005:
                return False
            if np.linalg.norm(p - C0) <= R * 1.35 + 0.10:
                return False
            if np.linalg.norm(p - C1) <= R * 1.35 + 0.10:
                return False
    return True


DIRECTIONS = [-math.pi / 2, math.pi / 2, 0.0, math.pi,
              -math.pi / 4, -3 * math.pi / 4, math.pi / 4, 3 * math.pi / 4]


def unsupported_positions(extr, K, extents, R):
    positions, distances, alphas = balloon_positions(extr, K, extents, R)
    filled = fill_missing_positions(positions)
    return filled, distances, alphas


def supported_positions(extr, K, extents, R, unsupported, tree, target_frame):
    """A visible, collision-free trajectory offset from the object."""
    n = len(extents)
    for angle in DIRECTIONS:
        positions = []
        ok = True
        fail = ""
        for i, e in enumerate(extents):
            if e is None or i == target_frame:
                positions.append(np.asarray(unsupported[i], np.float64))
                continue
            u, v, r_obj, r_ball = _candidate_center(e, angle)
            if not _in_image(u, v, r_ball, (518, 518)):
                ok = False; fail = f"frame {i}: candidate outside image"; break
            D = float(np.linalg.norm(np.asarray(unsupported[i]) - camera_center(extr[i])))
            found = None
            why = []
            for factor in (1.0, 0.85, 1.15, 0.7, 1.3):
                Dt = D * factor
                if _object_center_ray_ok(tree, extr[i], K, u, v, Dt, R, why):
                    found = position_at_pixel(extr[i], K, u, v, Dt)
                    break
            if found is None:
                ok = False; fail = f"frame {i}: {why}"; break
            positions.append(found)
        if ok and _intermediate_ok(tree, positions, extr, R):
            log(f"supported direction {angle:.3f} ok")
            return positions
        if ok:
            fail = "intermediate collision"
        log(f"supported direction {angle:.3f} failed: {fail}")
    raise RuntimeError("no collision-free supported balloon trajectory")


def _dilated_area(seg, cls=2):
    return int(dilate_mask(seg == cls, MASK_MARGIN_PX).sum())


def sham_positions(extr, K, extents, R, unsupported, target_areas, tree, balloon,
                   state, samples=1):
    """Offset trajectory whose rendered exclusion-mask area matches unsupported."""
    n = len(extents)
    for angle in DIRECTIONS:
        positions, records = [], []
        ok = True
        fail = ""
        for i, e in enumerate(extents):
            if e is None or i == state["target_frame"]:
                positions.append(np.asarray(unsupported[i], np.float64))
                records.append(dict(frame=i, skipped=True))
                continue
            u, v, r_obj, r_ball = _candidate_center(e, angle)
            if not _in_image(u, v, r_ball, (518, 518)):
                ok = False; fail = f"frame {i}: candidate outside image"; break
            C = camera_center(extr[i])
            D_u = float(np.linalg.norm(np.asarray(unsupported[i]) - C))
            a_u = pixel_angle(K, e["u"], e["v"])
            a_s = pixel_angle(K, u, v)
            try:
                D = estimate_sham_distance(R, D_u, a_u, a_s)
            except ValueError as exc:
                ok = False; fail = f"frame {i}: sham distance {exc}"; break
            A_target = target_areas[i]
            if A_target <= 0:
                ok = False; fail = f"frame {i}: empty target area"; break
            found = None
            last_area = None
            for it in range(5):
                why = []
                if _object_center_ray_ok(tree, extr[i], K, u, v, D, R, why):
                    test = render_trajectory(balloon, [position_at_pixel(extr[i], K, u, v, D)] * n,
                                             samples=samples, frames=i)
                    A = _dilated_area(test["seg"][0])
                    last_area = (A, A_target, D)
                    if abs(A - A_target) / A_target <= 0.004:
                        found = dict(position=position_at_pixel(extr[i], K, u, v, D),
                                     distance=float(D), area=A, target=A_target,
                                     center=[float(u), float(v)], angle=float(angle))
                        break
                    D *= math.sqrt(max(A, 1) / A_target)
                else:
                    D *= 0.9
                    if D < 0.05:
                        break
            if found is None:
                ok = False
                fail = f"frame {i}: area not converged {last_area} ({'; '.join(why)})"
                break
            positions.append(found["position"])
            records.append(dict(frame=i, u=float(u), v=float(v), angle=float(angle),
                                distance=found["distance"], area=found["area"],
                                target_area=found["target"], skipped=False))
        if ok and _intermediate_ok(tree, positions, extr, R):
            log(f"sham direction {angle:.3f} ok")
            return positions, records
        if ok:
            fail = "intermediate collision"
        log(f"sham direction {angle:.3f} failed: {fail}")
    raise RuntimeError("no area-matched collision-free sham trajectory")


def canonical_raw_masks(raw_masks):
    """Union of the actual category-2 masks; all geometries then share one mask."""
    return np.logical_or.reduce(np.stack(raw_masks, 0), axis=0)


def make_preview(block, states, infos, order):
    tile = 224
    labels = ("clean target", "raw target", "target input",
              "source supported", "source unsupported", "source sham")
    rows = []
    for geom in GEOMETRIES:
        info = infos[geom]
        best = info["best_source"]
        rows.append([info["clean"][0], info["raw"]["unsupported"][0],
                     info["images"]["supported"][0],
                     info["images"]["supported"][best],
                     info["images"]["unsupported"][best],
                     info["images"]["sham"][best]])
    gallery = Image.new("RGB", (tile * len(labels), (tile + 24) * len(rows)), "white")
    draw = ImageDraw.Draw(gallery)
    for i, row in enumerate(rows):
        for j, rgb in enumerate(row):
            gallery.paste(Image.fromarray(rgb).resize((tile, tile)),
                          (j * tile, i * (tile + 24) + 24))
            draw.text((j * tile + 4, i * (tile + 24) + 5),
                      f"{GEOMETRIES[i]} | {labels[j]}", fill="black")
    gallery.save(block / "preview.png")


def write_sequence_preview(case, raw, images, masks, order):
    """Contact sheet + GIF in chronological order, using the model-input images."""
    inf_order = np.argsort(np.asarray(order, int))  # chrono -> inference index
    thumbs = []
    frames = []
    for chrono in range(len(order)):
        t = int(inf_order[chrono])
        panel = Image.new("RGB", (3 * 196, 196 + 24), "white")
        d = ImageDraw.Draw(panel)
        for j, (arr, label) in enumerate(((raw[t], "RAW"), (images[t], "MODEL INPUT"),
                                          (masks[t] * 255, "MASK"))):
            if arr.ndim == 2:
                img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
            else:
                img = Image.fromarray(arr)
            panel.paste(img.resize((196, 196)), (j * 196, 24))
            d.text((j * 196 + 4, 5), f"{label} | frame {chrono:02d}", fill="black")
        frames.append(panel)
        thumbs.append(Image.fromarray(raw[t]).resize((196, 196)))
    if frames:
        frames[0].save(case / "sequence.gif", save_all=True, append_images=frames[1:],
                       duration=260, loop=0)
    cols = 4
    sheet = Image.new("RGB", (196 * cols, 220 * ((len(thumbs) + cols - 1) // cols)), "white")
    d = ImageDraw.Draw(sheet)
    for chrono, thumb in enumerate(thumbs):
        x, y = (chrono % cols) * 196, (chrono // cols) * 220
        sheet.paste(thumb, (x, y + 24))
        d.text((x + 5, y + 5), f"frame {chrono:02d}", fill="black")
    sheet.save(case / "contact_sheet.jpg")


def save_failure_sheet(block):
    if LAST_RENDERS is None:
        return
    try:
        info = LAST_RENDERS
        tiles = []
        for rgb, obj in zip(info["raw"], info["object_mask"]):
            img = rgb.astype(np.float32)
            img[obj] = .5 * img[obj] + .5 * np.array([255, 0, 0])
            tiles.append(Image.fromarray(img.astype(np.uint8)).resize((200, 200)))
        sheet = Image.new("RGB", (200 * 5, 200 * ((len(tiles) + 4) // 5)), "white")
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i % 5) * 200, (i // 5) * 200))
        sheet.save(block / "failure_raw_frames.jpg")
    except Exception:
        pass


def write_block(root, texture, baseline, seed, args):
    global LAST_RENDERS
    block = root / f"seed{seed:03d}_{texture}_{baseline}"
    if block.exists():
        raise FileExistsError(f"refusing to overwrite {block}")
    block.mkdir(parents=True)
    ref_block = args.reference / block.name
    if not (ref_block / "object_large" / "gt.npz").exists():
        raise FileNotFoundError(f"missing v1 reference block {ref_block}")
    ref_val = json.loads((ref_block / "validation.json").read_text())
    layout = ref_val["layout"]
    order = list(ref_val["inference_frame_order"])
    inv_order = np.argsort(np.asarray(order, int))
    target_frame = int(ref_val["chronological_target_frame"])
    frames = int(ref_val["inference_frame_order"].__len__())
    if frames != args.frames:
        raise ValueError(f"reference has {frames} frames, expected {args.frames}")
    log(f"build {block.name} layout={layout['hidden']['model']} trajectory={layout['trajectory']}")
    state = build_scene(layout, texture, baseline, args.resolution, args.samples,
                        args.device, args.threads)
    state["target_frame"] = target_frame
    extruded = np.asarray(state["extrinsics"], np.float64)
    K = state["K"]
    # Reference clean RGB, clean depth and target object masks.
    clean = {}
    depth_inf = {}
    object_region = {}
    extr_inf = {}
    for geom in GEOMETRIES:
        ref_case = ref_block / geom
        files = sorted((ref_case / "clean" / "images").glob("*.png"))
        if len(files) != frames:
            raise ValueError(f"{ref_case}: expected {frames} clean frames")
        clean[geom] = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
        with np.load(ref_case / "gt.npz") as z:
            depth_inf[geom] = np.asarray(z["depth"], np.float32)
            object_region[geom] = np.asarray(z["object_region"], bool)
            extr_inf[geom] = np.asarray(z["extrinsics"], np.float64)
        if depth_inf[geom].shape[0] != frames:
            raise ValueError(f"{ref_case}: depth frame count mismatch")
    # The rebuilt camera must reproduce the reference extrinsics.
    max_extr_diff = float(np.abs(extruded - extr_inf["object_large"][inv_order]).max())
    if max_extr_diff > 1e-5:
        raise ValueError(f"camera extrinsics differ from v1: {max_extr_diff}")
    depth_chrono = {g: _to_chrono(depth_inf[g], order) for g in GEOMETRIES}
    object_region_chrono = {g: object_region[g].copy() for g in GEOMETRIES}
    # The two object scales do not always nest in projection (the larger object
    # can expose different background), so the scoring region is the explicit
    # union, not object_large alone.
    # Render the clean visible-object segmentation for both object geometries.
    log("clean segmentation")
    # The balloon must exist before the first segmentation pass: BlenderProc
    # caches the mesh-object list on that pass.  Create a unit balloon, keep it
    # hidden, then scale the same object to the selected radius.  Removing and
    # recreating it after the first segmap render leaves the new object without
    # a class id in the cached map.
    balloon = create_balloon(1.0)
    # The v1 code assigns pass indices after creating every mesh object.  Do
    # the same after the balloon exists so the segmap renderer has a complete
    # object table on its first pass.
    for i, obj in enumerate(bproc.object.get_all_mesh_objects(), 1):
        obj.blender_obj.pass_index = i
    object_masks_chrono = {}
    balloon.hide_render = True
    object_masks_chrono["object"] = render_clean_segmentation(balloon, state, "object")
    object_masks_chrono["object_large"] = render_clean_segmentation(balloon, state, "object_large")
    empty_mask = np.zeros((frames, args.resolution, args.resolution), bool)
    object_masks_chrono["empty"] = empty_mask
    # Target-frame check against the reference target object mask.
    for geom in ("object", "object_large"):
        iou = mask_iou(object_masks_chrono[geom][target_frame], object_region_chrono[geom])
        log(f"{geom} target object-mask IoU vs v1: {iou:.4f}")
        if iou < 0.98:
            raise ValueError(f"{geom}: rendered target object mask differs from v1 ({iou:.4f})")
        # The 64-sample v1 mask is authoritative for coverage at the target.
        object_masks_chrono[geom][target_frame] = object_region_chrono[geom]
    # Extent and fixed radius from the visible object_large surface.
    extents = []
    for i in range(frames):
        extents.append(object_extent(depth_chrono["object_large"][i], extruded[i], K,
                                     object_masks_chrono["object_large"][i],
                                     margin_px=COVERAGE_MARGIN_PX))
    if extents[target_frame] is None:
        raise ValueError("target frame has no visible object")
    R, lower, upper = choose_radius(extents)
    log(f"balloon radius R={R:.4f} m (bounds {max(lower):.4f}..{min(upper):.4f})")
    # Scale the existing object; never remove/recreate after the first segmap.
    balloon.scale = (float(R),) * 3
    balloon["body_radius_m"] = float(R)
    balloon["collision_radius_m"] = float(R * 1.35)
    bpy.context.view_layer.update()
    unsupported, distances, alphas = unsupported_positions(extruded, K, extents, R)
    unsupported[target_frame] = unsupported[target_frame]  # target is common
    # BVH includes object_large; build before the balloon is rendered.
    log("scene BVH")
    tree = build_scene_bvh(balloon, state)
    # Check the unsupported trajectory before any expensive colour renders.
    for i, p in enumerate(unsupported):
        C = camera_center(extruded[i])
        if clearance(tree, p) <= R * 1.35 + 0.005:
            raise ValueError(f"unsupported frame {i}: balloon collides with scene")
        if np.linalg.norm(p - C) <= R * 1.35 + 0.10:
            raise ValueError(f"unsupported frame {i}: balloon too close to camera")
        if not is_visible(tree, C, p, R):
            raise ValueError(f"unsupported frame {i}: balloon occluded by scene")
    if not _intermediate_ok(tree, unsupported, extruded, R):
        raise ValueError("unsupported balloon path collides between frames")
    # Render unsupported first: its mask area defines the sham target.
    log("render unsupported")
    unsupported_renders = {}
    for geom in GEOMETRIES:
        set_geometry(state, geom)
        unsupported_renders[geom] = render_trajectory(balloon, unsupported, args.samples)
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(block / f"{geom}.blend"))
    # Canonical target: the empty geometry with the balloon covering the object.
    target_raw = np.asarray(unsupported_renders["empty"]["rgb"][target_frame], np.uint8)
    target_depth = np.asarray(unsupported_renders["empty"]["depth"][target_frame], np.float32)
    target_raw_mask = np.asarray(unsupported_renders["empty"]["seg"][target_frame] == BALLOON_CATEGORY,
                                 bool)
    # Union with object_large's raw mask, in case of a one-pixel silhouette edge.
    target_raw_mask = np.logical_or(target_raw_mask,
                                    unsupported_renders["object_large"]["seg"][target_frame] == 2)
    target_mask = dilate_mask(target_raw_mask, MASK_MARGIN_PX)
    target_areas = [_dilated_area(unsupported_renders["object_large"]["seg"][i])
                    for i in range(frames)]
    log("unsupported balloon areas: " + str(target_areas))
    # Sham trajectory (area-matched physical balloon).
    log("sham area search")
    sham, sham_records = sham_positions(extruded, K, extents, R, unsupported,
                                       target_areas, tree, balloon, state)
    # Supported trajectory (offset, visible, no area constraint).
    log("supported trajectory")
    supported = supported_positions(extruded, K, extents, R, unsupported, tree,
                                    state["target_frame"])
    # Render the other two conditions.
    log("render supported")
    supported_renders = {}
    for geom in GEOMETRIES:
        set_geometry(state, geom)
        supported_renders[geom] = render_trajectory(balloon, supported, args.samples)
    log("render sham")
    sham_renders = {}
    for geom in GEOMETRIES:
        set_geometry(state, geom)
        sham_renders[geom] = render_trajectory(balloon, sham, args.samples)
    renders = dict(supported=supported_renders, unsupported=unsupported_renders,
                   sham=sham_renders)
    # Canonical raw masks per condition/frame: union of actual category-2 masks.
    canonical_raw = {}
    for cond in CONDITIONS:
        canonical_raw[cond] = canonical_raw_masks(
            [renders[cond][g]["seg"] == BALLOON_CATEGORY for g in GEOMETRIES])
        # The target frame is the shared empty render.
        canonical_raw[cond][target_frame] = target_raw_mask
    exclusion = {c: dilate_mask(canonical_raw[c], MASK_MARGIN_PX) for c in CONDITIONS}
    # Compose raw/depth for object variants outside their object neighbourhood.
    keep = {g: dilate_mask(object_masks_chrono[g], 2) for g in ("object", "object_large")}
    for cond in CONDITIONS:
        base = renders[cond]["empty"]
        for g in ("object", "object_large"):
            r = renders[cond][g]
            r["rgb"] = np.where(keep[g][..., None], r["rgb"], base["rgb"])
            r["depth"] = np.where(keep[g], r["depth"], base["depth"])
    # Model inputs.
    images = {c: {} for c in CONDITIONS}
    raw_out = {c: {} for c in CONDITIONS}
    for cond in CONDITIONS:
        for g in GEOMETRIES:
            r = renders[cond][g]
            rgb = np.asarray(r["rgb"], np.uint8)
            mask = exclusion[cond]
            images[cond][g] = np.stack([apply_mask(rgb[i], mask[i]) for i in range(frames)])
            raw_out[cond][g] = rgb
    # Shared target frame across every geometry/condition.
    for cond in CONDITIONS:
        for g in GEOMETRIES:
            images[cond][g][target_frame] = apply_mask(target_raw, target_mask)
            raw_out[cond][g][target_frame] = target_raw
            renders[cond][g]["depth"][target_frame] = target_depth
    # Clean condition (v1 static background).
    clean_images = {g: clean[g] for g in GEOMETRIES}
    clean_masks = {g: np.zeros((frames, args.resolution, args.resolution), bool)
                   for g in GEOMETRIES}
    # Object masks in inference order, with the v1 target mask authoritative.
    object_masks_inf = {}
    for g in GEOMETRIES:
        m = _reorder(object_masks_chrono[g], order).copy()
        if g in ("object", "object_large"):
            m[0] = object_region[g]
        object_masks_inf[g] = m
    # Common target / control regions (view 0 is the target in inference order).
    union_target = np.logical_or(object_masks_inf["object"][0],
                                 object_masks_inf["object_large"][0])
    ys, xs = np.where(union_target)
    region = np.ones(len(xs), bool)
    for g in GEOMETRIES:
        for cond in ("supported", "sham"):
            region &= observed_from_sources_points(
                depth_inf[g], extr_inf[g], K, _reorder(exclusion[cond], order), (ys, xs))
    target_region = np.zeros_like(union_target)
    target_region[ys[region], xs[region]] = True
    if target_region.sum() < max(100, args.resolution ** 2 * .002):
        raise ValueError(f"insufficient common target region ({target_region.sum()} px)")
    empty_valid = (depth_inf["empty"][0] > 0) & np.isfinite(depth_inf["empty"][0]) & \
                  (depth_inf["empty"][0] < 20)
    control_region = (~dilate_mask(union_target, 4) & ~dilate_mask(target_raw_mask, MASK_MARGIN_PX)
                      & empty_valid)
    if control_region.sum() < 100:
        raise ValueError("insufficient control region")
    # Z-buffer / visibility checks in chronological order.
    source_visible = {g: [] for g in ("object", "object_large")}
    supported_object_pixels = {g: [] for g in ("object", "object_large")}
    sham_object_pixels = {g: [] for g in ("object", "object_large")}
    for g in ("object", "object_large"):
        obj = object_masks_chrono[g]
        for i in range(frames):
            if i == target_frame:
                continue
            source_visible[g].append(bool((obj[i] & ~exclusion["supported"][i]).any()))
            supported_object_pixels[g].append(int((dilate_mask(obj[i], 2) & exclusion["supported"][i]).sum()))
            sham_object_pixels[g].append(int((dilate_mask(obj[i], 2) & exclusion["sham"][i]).sum()))
        # max/any across frames: a single leaking frame must fail.
        if not masks_cover_all_frames(obj, exclusion["unsupported"]):
            raise ValueError(f"{g}: object leaks around balloon in unsupported")
        if max(supported_object_pixels[g]) != 0:
            raise ValueError(f"{g}: supported balloon overlaps object")
        if max(sham_object_pixels[g]) != 0:
            raise ValueError(f"{g}: sham balloon overlaps object")
        if sum(source_visible[g]) < 6:
            raise ValueError(f"{g}: too few source views with the object visible")
        # Rendered depth must place the balloon in front of the object.
        unsup_depth = _reorder(unsupported_renders[g]["depth"], order)
        sup_depth = _reorder(supported_renders[g]["depth"], order)
        sham_depth = _reorder(sham_renders[g]["depth"], order)
        obj_inf = object_masks_inf[g]
        clean_depth = depth_inf[g]
        # The target frame is covered by the balloon in every condition; the
        # object-visible depth check applies to the source frames only.
        if np.any(unsup_depth[obj_inf] >= clean_depth[obj_inf] - 1e-4):
            raise ValueError(f"{g}: unsupported depth is not in front of the object")
        source = np.zeros_like(obj_inf, bool)
        source[1:] = obj_inf[1:]
        if np.any(np.abs(sup_depth[source] - clean_depth[source]) > 1e-3):
            raise ValueError(f"{g}: supported depth differs from clean depth on object")
        if np.any(np.abs(sham_depth[source] - clean_depth[source]) > 1e-3):
            raise ValueError(f"{g}: sham depth differs from clean depth on object")
        # The shared target balloon must cover the authoritative target mask.
        if (dilate_mask(object_region[g], 2) & ~target_mask).any():
            raise ValueError(f"{g}: target-frame balloon does not cover the object")
    # Mask / input equality checks.
    unsupported_arrays = {g: images["unsupported"][g] for g in GEOMETRIES}
    for g in GEOMETRIES[1:]:
        if not np.array_equal(unsupported_arrays["empty"], unsupported_arrays[g]):
            raise ValueError(f"unsupported input differs for {g}")
    for cond in ("supported", "unsupported", "sham"):
        for g in GEOMETRIES:
            if not np.array_equal(images[cond][g][target_frame],
                                  images["supported"]["empty"][target_frame]):
                raise ValueError("target-frame input differs across conditions")
    # Sham area match on the final exclusion masks.
    area_diff = []
    for i in range(frames):
        au = int(exclusion["unsupported"][i].sum())
        as_ = int(exclusion["sham"][i].sum())
        if au <= 0:
            raise ValueError(f"empty unsupported balloon mask at frame {i}")
        rel = abs(as_ - au) / au
        area_diff.append(rel)
        if rel > SHAM_AREA_TOL:
            raise ValueError(f"sham area mismatch frame {i}: {rel:.4f}")
    # Camera motion sanity.
    centres = np.stack([camera_center(e) for e in extruded])
    camera_span = float(np.linalg.norm(centres[:, None] - centres[None], axis=-1).max())
    if camera_span <= 0.5:
        raise ValueError("camera trajectory does not move")
    # Build per-geometry output.
    infos = {}
    for g in GEOMETRIES:
        case = block / g
        case.mkdir()
        (case / "raw").mkdir()
        for cond in ("clean", "supported", "unsupported", "sham"):
            (case / "raw" / cond / "images").mkdir(parents=True)
            (case / "raw" / cond / "segmentation").mkdir(parents=True)
            (case / cond / "images").mkdir(parents=True)
            (case / cond / "masks").mkdir(parents=True)
        # clean
        for i, rgb in enumerate(clean[g]):
            Image.fromarray(rgb).save(case / "clean" / "images" / f"{i:03d}.png")
            Image.fromarray(rgb).save(case / "raw" / "clean" / "images" / f"{i:03d}.png")
            Image.fromarray(np.zeros((args.resolution, args.resolution), np.uint8)).save(
                case / "clean" / "masks" / f"{i:03d}.png")
            Image.fromarray(np.zeros((args.resolution, args.resolution), np.uint8)).save(
                case / "raw" / "clean" / "segmentation" / f"{i:03d}.png")
        for cond in CONDITIONS:
            raw = _reorder(raw_out[cond][g], order)
            mask = _reorder(exclusion[cond], order)
            img = _reorder(images[cond][g], order)
            seg = _reorder(canonical_raw[cond], order)
            for i in range(frames):
                Image.fromarray(raw[i]).save(case / "raw" / cond / "images" / f"{i:03d}.png")
                Image.fromarray((seg[i].astype(np.uint8) * 255)).save(
                    case / "raw" / cond / "segmentation" / f"{i:03d}.png")
                Image.fromarray(img[i]).save(case / cond / "images" / f"{i:03d}.png")
                Image.fromarray((mask[i].astype(np.uint8) * 255)).save(
                    case / cond / "masks" / f"{i:03d}.png")
        Image.fromarray((target_region.astype(np.uint8) * 255)).save(case / "target_region.png")
        occ = {
            "supported": _reorder(renders["supported"][g]["depth"], order),
            "unsupported": _reorder(renders["unsupported"][g]["depth"], order),
            "sham": _reorder(renders["sham"][g]["depth"], order),
        }
        _npz(case / "gt.npz",
             depth=depth_inf[g], K=K, extrinsics=extr_inf[g],
             target_region=target_region, control_region=control_region,
             object_region=object_masks_inf[g][0], object_mask=object_masks_inf[g],
             occluded_depth_supported=occ["supported"],
             occluded_depth_unsupported=occ["unsupported"],
             occluded_depth_sham=occ["sham"],
             balloon_radius_m=np.float32(R),
             inference_frame_order=np.asarray(order, np.int32))
        supported_mask_inf = _reorder(exclusion["supported"], order)
        best = 1 + int(np.argmax((object_masks_inf[g][1:] & ~supported_mask_inf[1:]).sum((1, 2))))
        if best >= frames:
            best = 1
        infos[g] = dict(clean=clean[g], raw={c: _reorder(raw_out[c][g], order) for c in CONDITIONS},
                        images={c: _reorder(images[c][g], order) for c in CONDITIONS},
                        masks={c: _reorder(exclusion[c], order) for c in CONDITIONS},
                        best_source=best)
        write_sequence_preview(case, infos[g]["raw"]["unsupported"],
                               infos[g]["images"]["unsupported"], infos[g]["masks"]["unsupported"], order)
    make_preview(block, state, infos, order)
    # Validation metadata.
    object_pixels = {g: [int(x.sum()) for x in object_masks_chrono[g]] for g in GEOMETRIES}
    balloon_pixels = {c: [int(x.sum()) for x in exclusion[c]] for c in CONDITIONS}
    records = dict(
        unsupported_rgb_identical=True,
        target_rgb_identical=True,
        unsupported_source_object_visible_pixels=0,
        supported_source_object_visible_frames={g: int(sum(source_visible[g])) for g in source_visible},
        sham_source_object_visible_frames={g: int(sum(source_visible[g])) for g in source_visible},
        common_target_pixels=int(target_region.sum()),
        control_pixels=int(control_region.sum()),
        sham_area_max_rel_diff=float(max(area_diff)),
        balloon_radius_m=float(R),
        balloon_body_radius_bounds_m=[float(max(lower)), float(min(upper))],
        mask_margin_pixels=MASK_MARGIN_PX,
        sham_area_tolerance=SHAM_AREA_TOL,
        chronological_target_frame=target_frame,
        inference_frame_order=order,
        object_projected_pixels=object_pixels,
        balloon_mask_pixels=balloon_pixels,
        camera_span_m=camera_span,
        camera_extrinsics_max_diff_v1=float(max_extr_diff),
        object_target_mask_iou_v1={g: float(mask_iou(object_masks_chrono[g][target_frame],
                                                     object_region_chrono[g]))
                                   for g in ("object", "object_large")},
        trajectories={c: [[float(x) for x in p] for p in traj] for c, traj in
                      (("supported", supported), ("unsupported", unsupported), ("sham", sham))},
        trajectory_distances_m={c: [None if x is None else float(x) for x in dist]
                                for c, dist in (("unsupported", distances),)},
        sham_records=sham_records,
        layout=layout,
        reference_block=str(ref_block),
        reference_validation_sha256=hashlib.sha256((ref_block / "validation.json").read_bytes()).hexdigest(),
        blender=bpy.app.version_string,
        blenderproc="2.8.0",
        source_sha256=SOURCE_HASHES,
    )
    (block / "validation.json").write_text(json.dumps(records, indent=2))
    rows = []
    for g in GEOMETRIES:
        for cond in ("clean", "supported", "unsupported", "sham"):
            rows.append(dict(case=str(Path(block.name) / g), condition=cond, views=frames,
                             target_pixels=int(target_region.sum()),
                             control_pixels=int(control_region.sum())))
    (block / "rows.json").write_text(json.dumps(dict(
        rows=rows, source_sha256=SOURCE_HASHES, blender=bpy.app.version_string,
        blenderproc="2.8.0"), indent=2))
    LAST_RENDERS = dict(raw=_reorder(raw_out["unsupported"]["object_large"], order),
                        object_mask=object_masks_inf["object_large"])
    log(f"BLOCK DONE {block} target={target_region.sum()}px R={R:.3f}m")
    return rows


def main():
    global ASSET_DIR, CATALOG
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--block", nargs=3, metavar=("SEED", "TEXTURE", "BASELINE"), required=True)
    p.add_argument("--resolution", type=int, default=518)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--frames", type=int, default=13)
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    seed, texture, baseline = int(args.block[0]), args.block[1], args.block[2]
    if texture not in ("textured", "low") or baseline not in ("narrow", "wide"):
        p.error("TEXTURE must be textured|low and BASELINE narrow|wide")
    if args.frames < 5 or args.frames % 2 != 1:
        p.error("--frames must be odd and at least 5")
    if args.resolution % 2:
        p.error("--resolution must be even for the patch grid")
    ASSET_DIR = args.assets
    CATALOG = json.loads((ASSET_DIR / "catalog.json").read_text())["assets"]
    assert all("measured_m" in v for v in CATALOG.values() if v["kind"] == "model"), "run measure_assets.py"
    assert all("top_m" in CATALOG[k] for k in SUPPORTS), "run measure_assets.py"
    bproc.init()
    try:
        write_block(args.out, texture, baseline, seed, args)
    except Exception:
        block = args.out / f"seed{seed:03d}_{texture}_{baseline}"
        save_failure_sheet(block)
        raise


if __name__ == "__main__":
    main()
