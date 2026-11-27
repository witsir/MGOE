"""Re-render frame 0 of a saved .blend without the carrier (plain Blender, fresh process).

blender --background BLOCK/object_large.blend --python audit_render.py -- OUT.png
build_suite.py compares the result with the saved clean frame: a mismatch means the
generating process rendered state that is not in the saved scene (e.g. stale textures).
"""
import sys
import bpy

out = sys.argv[sys.argv.index('--')+1]
scene = bpy.context.scene
for obj in bpy.data.objects:
    if obj.get('category_id') == 2:
        obj.hide_render = True
scene.frame_set(0)
scene.render.filepath = out
scene.render.image_settings.file_format = 'PNG'
bpy.ops.render.render(write_still=True)
