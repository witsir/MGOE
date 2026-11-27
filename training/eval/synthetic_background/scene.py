"""Assemble a sampled layout in Blender (imported by generate.py inside BlenderProc)."""
import bpy
import numpy as np
from mathutils import Vector


def import_asset(path, name):
    """Import a glTF and pivot it at the bottom centre of its measured bounds."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    imported = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in imported if o.type == 'MESH']
    for obj in meshes:
        obj['category_id'] = 0  # static background unless the caller marks it
    pivot = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(pivot)
    for obj in imported:
        if obj.parent is None:
            obj.parent = pivot
    bpy.context.view_layer.update()
    points = np.array([obj.matrix_world @ Vector(c) for obj in meshes for c in obj.bound_box])
    lo, hi = points.min(0), points.max(0)
    offset = Vector((-(lo[0]+hi[0])/2, -(lo[1]+hi[1])/2, -lo[2]))
    for obj in imported:
        if obj.parent is pivot:
            obj.location += offset
    bpy.context.view_layer.update()
    return pivot, meshes, hi-lo


def place(pivot, position, yaw, scale=1.):
    pivot.location = Vector(position)
    pivot.rotation_euler.z = yaw
    pivot.scale = (scale,)*3
    bpy.context.view_layer.update()


def textured_quad(name, corners, uvs, image=None, color=(.8, .8, .8)):
    """One quad with explicit UVs, so textures tile at their physical size."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(c) for c in corners], [], [(0, 1, 2, 3)])
    layer = mesh.uv_layers.new()
    for loop in mesh.loops:
        layer.data[loop.index].uv = uvs[loop.vertex_index]
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes['Principled BSDF']
    shader.inputs['Roughness'].default_value = .8
    shader.inputs['Base Color'].default_value = (*color, 1)
    if image is not None:
        tex = nodes.new('ShaderNodeTexImage')
        tex.image = bpy.data.images.load(str(image), check_existing=True)
        links.new(tex.outputs['Color'], shader.inputs['Base Color'])
    mesh.materials.append(mat)
    obj['category_id'] = 0
    return obj


def build_room(layout, assets, catalog):
    W, D, H = layout['room']
    floor, wall = catalog[layout['floor']], catalog[layout['wall']]
    fs, ws = floor['dimensions_m'][:2], wall['dimensions_m'][:2]
    xy = [(-W/2, -D/2), (W/2, -D/2), (W/2, D/2), (-W/2, D/2)]
    textured_quad('floor', [(x, y, 0) for x, y in xy], [(x/fs[0], y/fs[1]) for x, y in xy], assets/floor['file'])
    textured_quad('ceiling', [(x, y, H) for x, y in xy], [(0, 0)]*4, color=(.85, .84, .82))
    for k in range(4):
        (x0, y0), (x1, y1) = xy[k], xy[(k+1) % 4]
        length = np.hypot(x1-x0, y1-y0)
        textured_quad(f'wall {k}', [(x0, y0, 0), (x1, y1, 0), (x1, y1, H), (x0, y0, H)],
                      [(0, 0), (length/ws[0], 0), (length/ws[0], H/ws[1]), (0, H/ws[1])], assets/wall['file'])


def support_top(meshes, x, y, expected, tolerance=.03):
    """Measured height of the support's top under (x, y); the hidden object stands on it."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    hit, location, _n, _i, obj, _m = bpy.context.scene.ray_cast(depsgraph, Vector((x, y, expected+1)), Vector((0, 0, -1)))
    if not hit or obj.name not in {m.name for m in meshes} or abs(location.z-expected) > tolerance:
        raise ValueError(f'Support top at ({x:.2f},{y:.2f}) is {location.z if hit else None}, expected {expected:.2f}')
    return location.z


def flatten_materials(meshes):
    """Replace textures with each material's mean base colour (the `low` texture variant)."""
    for obj in meshes:
        for slot in obj.material_slots:
            mat = slot.material.copy()
            shader = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
            base = shader.inputs['Base Color']
            color = np.array(base.default_value[:3])
            if base.is_linked and base.links[0].from_node.type == 'TEX_IMAGE':
                image = base.links[0].from_node.image
                pixels = np.empty(len(image.pixels), np.float32)
                image.pixels.foreach_get(pixels)
                srgb = pixels.reshape(-1, image.channels)[:, :3].mean(0)  # byte images store sRGB
                color = np.where(srgb <= .04045, srgb/12.92, ((srgb+.055)/1.055)**2.4)
                mat.node_tree.links.remove(base.links[0])
            base.default_value = (*color, 1)
            slot.material = mat


def add_lights(layout, bproc):
    for position in layout['lights']:
        light = bproc.types.Light()
        light.set_type('AREA')
        light.set_location(position)
        light.set_energy(layout['light_energy'])
        light.blender_obj.data.shape = 'DISK'
        light.blender_obj.data.size = 2.
    fill = bproc.types.Light()
    fill.set_type('AREA')
    fill.set_location(layout['fill_light'])
    fill.set_rotation_mat(bproc.camera.rotation_from_forward_vec(np.array(layout['look_at'])-layout['fill_light']))
    fill.set_energy(layout['light_energy']*.35)
    fill.blender_obj.data.size = 1.5
    # A low-energy upward fill avoids an unnaturally black ceiling.
    W, D, H = layout['room']
    fill = bproc.types.Light()
    fill.set_type('AREA')
    fill.set_location([0, 0, .15])
    fill.set_energy(layout['light_energy']*.3)
    fill.blender_obj.rotation_euler.x = np.pi
    fill.blender_obj.data.size = min(W, D)/2
