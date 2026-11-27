"""A skinned Cesium character with a baked walk and analytic two-arm carry pose.

CesiumMan: Cesium, CC-BY-4.0. Original logo retains its own trademark terms.
Animation is adapted here; attribution and downloaded-file hash live in assets.
"""
import math
import bpy
from mathutils import Matrix, Vector


def aim_child(armature, bone, child, destination):
    """Rotate a joint around its head to aim the next joint, not importer bone tails."""
    head = bone.head.copy()
    rotation = (child.head-head).rotation_difference(destination-head).to_matrix().to_4x4()
    bone.matrix = Matrix.Translation(head) @ rotation @ Matrix.Translation(-head) @ bone.matrix
    bpy.context.view_layer.update()


def pose_arm(armature, names, hand_world, pole_world):
    upper, lower, hand = [armature.pose.bones[n] for n in names]
    inv = armature.matrix_world.inverted()
    target = inv @ Vector(hand_world)
    shoulder = upper.head.copy()
    a = (lower.head-shoulder).length
    b = (hand.head-lower.head).length
    direction = target-shoulder
    distance = direction.length
    if not abs(a-b)+1e-5 < distance < a+b-1e-5:
        raise ValueError(f'Hand target outside arm reach: {distance}, lengths {a}, {b}')
    direction.normalize()
    pole = inv @ Vector(pole_world)-shoulder
    pole = (pole-direction*pole.dot(direction)).normalized()
    along = (a*a-b*b+distance*distance)/(2*distance)
    elbow = shoulder + along*direction + math.sqrt(max(0,a*a-along*along))*pole
    aim_child(armature, upper, lower, elbow)
    aim_child(armature, lower, hand, target)
    return (armature.matrix_world @ hand.head - Vector(hand_world)).length


def create_carrier(asset, path, yaw, box_width, phase=0, hand_z=1.02):
    """Box centre follows path[i] (x, y) at frame i, walking along heading yaw; the body is behind it."""
    heading = Vector((math.cos(yaw), math.sin(yaw), 0))
    left = Vector((-heading.y, heading.x, 0))
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(asset), bone_heuristic='TEMPERANCE')
    imported = [o for o in bpy.data.objects if o not in before]
    armature = next(o for o in imported if o.type=='ARMATURE')
    meshes = [o for o in imported if o.type=='MESH']
    root = bpy.data.objects.new('carrier trajectory', None)
    bpy.context.collection.objects.link(root)
    for obj in imported:
        if obj.parent is None:
            obj.parent = root
    root.scale = (1.25,)*3
    root.rotation_euler.z = math.atan2(heading.x, -heading.y)  # original faces -Y
    action = armature.animation_data.action
    # Capture source walk before replacing it with per-frame carry animation.
    poses=[]
    for i in range(len(path)):
        bpy.context.scene.frame_set(1+(phase+i*8)%47)
        poses.append({b.name:b.matrix_basis.copy() for b in armature.pose.bones})
    armature.animation_data_clear()
    contacts=[]
    for frame, pose in enumerate(poses):
        bpy.context.scene.frame_set(frame)
        for bone in armature.pose.bones:
            bone.matrix_basis = pose[bone.name]
        centre=Vector((*path[frame],0))
        root.location=centre-.38*heading+Vector((0,0,.025))
        bpy.context.view_layer.update()
        depsgraph=bpy.context.evaluated_depsgraph_get()
        # Keep the lowest shoe on the floor instead of translating an airborne pose.
        lowest=min((mesh.matrix_world @ vertex.co).z
                   for source in meshes for mesh in [source.evaluated_get(depsgraph)]
                   for vertex in mesh.data.vertices)
        root.location.z += .004-lowest
        bpy.context.view_layer.update()
        errs=[]
        for names, side in [
            (('Skeleton_arm_joint_L__4_','Skeleton_arm_joint_L__3_','Skeleton_arm_joint_L__2_'),1),
            (('Skeleton_arm_joint_R','Skeleton_arm_joint_R__2_','Skeleton_arm_joint_R__3_'),-1)]:
            hand=centre-.10*heading+side*box_width/2*left
            pole=centre-.45*heading+side*.65*left
            errs.append(pose_arm(armature,names,(hand.x,hand.y,hand_z),(pole.x,pole.y,.95)))
        contacts.append(max(errs))
        root.keyframe_insert('location', frame=frame)
        for bone in armature.pose.bones:
            bone.rotation_mode='QUATERNION'
            for prop in ('location','rotation_quaternion','scale'):
                bone.keyframe_insert(prop,frame=frame)
    for mesh in meshes:
        mesh['category_id']=2
        mesh.visible_shadow=False;mesh.visible_diffuse=False;mesh.visible_glossy=False
    for obj in (root,armature):
        for curve in obj.animation_data.action.fcurves:
            for key in curve.keyframe_points: key.interpolation='LINEAR'
    return meshes, contacts
