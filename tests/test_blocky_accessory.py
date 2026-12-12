# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Headless test of the blocky_r15 preset (direction-based retargeting) and of accessories with their own skeleton.

Run: blender --background --factory-startup --python tests/test_blocky_accessory.py

No external assets: builds a Mixamo-style target (T-pose arms, facing +X), animates blocky_r15 and checks the bone
directions on the target; builds a character with a "ponytail" that has its own skeleton (rest different from the
pose, like Sketchfab GLBs), merges/flattens it and checks that the mesh stays in place and that the spring delays
the tip. `braco_sup.L` is a bone of the avatar_fino skeleton (its names are kept as they are).
"""
import math
import os
import sys

import bpy
from mathutils import Euler, Matrix, Vector

FAILURES = []


def check(condition, message):
    print(f"[{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        FAILURES.append(message)


def _arm(name, bones, loc=(0, 0, 0)):
    ad = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, ad)
    bpy.context.scene.collection.objects.link(arm)
    arm.location = loc
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = {}
    for n, h, t, p in bones:
        b = ad.edit_bones.new(n)
        b.head, b.tail = h, t
        if p:
            b.parent = eb[p]
        eb[n] = b
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def _mixamo():
    """Minimal Mixamo target: facing +X, left +Y, T-pose arms."""
    ns = "mixamorig:"
    return _arm("target", [
        (ns + "Hips", (0, 0, 0.5), (0, 0, 0.56), None),
        (ns + "Spine", (0, 0, 0.56), (0, 0, 0.7), ns + "Hips"),
        (ns + "Head", (0, 0, 0.8), (0, 0, 0.9), ns + "Spine"),
        (ns + "LeftArm", (0, 0.1, 0.74), (0, 0.25, 0.74), ns + "Spine"),
        (ns + "LeftForeArm", (0, 0.25, 0.74), (0, 0.39, 0.74), ns + "LeftArm"),
        (ns + "RightArm", (0, -0.1, 0.74), (0, -0.25, 0.74), ns + "Spine"),
        (ns + "RightForeArm", (0, -0.25, 0.74), (0, -0.39, 0.74), ns + "RightArm"),
        (ns + "LeftUpLeg", (0, 0.06, 0.47), (0, 0.06, 0.27), ns + "Hips"),
        (ns + "LeftLeg", (0, 0.06, 0.27), (0, 0.06, 0.09), ns + "LeftUpLeg"),
        (ns + "LeftFoot", (0, 0.06, 0.09), (0.06, 0.06, 0.02), ns + "LeftLeg"),
        (ns + "LeftToeBase", (0.06, 0.06, 0.02), (0.1, 0.06, 0.02), ns + "LeftFoot"),
        (ns + "RightUpLeg", (0, -0.06, 0.47), (0, -0.06, 0.27), ns + "Hips"),
        (ns + "RightLeg", (0, -0.06, 0.27), (0, -0.06, 0.09), ns + "RightUpLeg"),
    ])


def _dir(arm, name):
    pb = arm.pose.bones[name]
    return (pb.tail - pb.head).normalized()


def test_retarget(RO):
    src = RO.build_blocky_r15("source")
    check(len(src.data.bones) == 16 and src.get("arpc_preset") == "blocky_r15", "blocky_r15: 12 bones + 4 IK targets")
    target = _mixamo()
    # frame 1: rest (arms down); frame 2: left arm raised forward (−Y on the avatar)
    pb = src.pose.bones["braco_sup.L"]
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = (1, 0, 0, 0)
    pb.keyframe_insert("rotation_quaternion", frame=1)
    pb.rotation_quaternion = Euler((math.radians(-90), 0, 0)).to_quaternion()   # points to −Y (forward)
    pb.keyframe_insert("rotation_quaternion", frame=2)
    n = RO.retarget_bake(src, target, 1, 2)
    check(n == 11, f"retarget: 11 bones mapped ({n})")
    scene = bpy.context.scene
    scene.frame_set(1)
    d1 = _dir(target, "mixamorig:LeftArm")
    check(d1.z < -0.95, f"avatar rest (arm down) becomes arm down on the T-pose target ({d1})")
    scene.frame_set(2)
    d2 = _dir(target, "mixamorig:LeftArm")
    check(d2.x > 0.95, f"avatar arm forward (−Y) becomes target forward (+X) ({d2})")
    dleg = _dir(target, "mixamorig:LeftUpLeg")
    check(dleg.z < -0.95, f"leg follows the rest pose ({dleg})")


def _character_with_ponytail():
    body = _arm("body", [("spine", (0, 0, 0), (0, 0, 1), None), ("head", (0, 0, 1), (0, 0, 1.4), "spine")])
    ponytail = _arm("ponytail", [("r1", (0, 0, 0), (0, 0, -0.2), None), ("r2", (0, 0, -0.2), (0, 0, -0.4), "r1")])
    ponytail.parent, ponytail.parent_type, ponytail.parent_bone = body, "BONE", "head"
    bpy.context.view_layer.update()
    ponytail.matrix_world = Matrix.Translation((0, 0.15, 1.3))
    # displayed pose different from the rest pose (like Sketchfab GLBs)
    ponytail.pose.bones["r1"].rotation_mode = "XYZ"
    ponytail.pose.bones["r1"].rotation_euler = (math.radians(30), 0, 0)
    bpy.ops.mesh.primitive_cube_add(size=0.1, location=(0, 0.15, 1.0))
    m = bpy.context.object
    m.name = "ponytail_mesh"
    m.parent = ponytail
    bpy.context.view_layer.update()
    m.matrix_world = Matrix.Translation((0, 0.15, 1.0))
    md = m.modifiers.new("Armature", "ARMATURE")
    md.object = ponytail
    vg = m.vertex_groups.new(name="r2")
    vg.add(range(len(m.data.vertices)), 1.0, "REPLACE")
    bpy.context.view_layer.update()
    return body, ponytail, m


def _world_verts(m):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = m.evaluated_get(dg)
    me = ev.to_mesh()
    pts = [ev.matrix_world @ v.co for v in me.vertices]
    ev.to_mesh_clear()
    return pts


def _deviation(a, b):
    return max((x - y).length for x, y in zip(a, b))


def test_accessory(AO, mode):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    body, ponytail, m = _character_with_ponytail()
    check(AO.nested_accessory_armatures(body) == [ponytail], f"{mode}: finds the nested armature")
    before = _world_verts(m)
    if mode == "rigid":
        AO.rigidify_accessory(ponytail)
    else:
        names = AO.merge_accessory(ponytail, body, bone="head", spring=dict(stiffness=0.2, damping=0.7))
        check(len(names) == 2 and all(n in body.data.bones for n in names), f"{mode}: bones merged into the body")
        check(body.data.bones[names[0]].parent.name == "head", f"{mode}: ponytail root is a child of head")
    bpy.context.view_layer.update()
    check(not AO.nested_accessory_armatures(body), f"{mode}: no nested skeleton")
    dv = _deviation(before, _world_verts(m))
    check(dv < 1e-4, f"{mode}: mesh stays in place (deviation {dv:.2e})")
    # the head turns: the ponytail follows (and, merged with a spring, the tip lags)
    head = body.pose.bones["head"]
    head.rotation_mode = "XYZ"
    head.rotation_euler = (0, 0, 0)
    head.keyframe_insert("rotation_euler", frame=1)
    head.rotation_euler = (0, 0, math.radians(60))
    head.keyframe_insert("rotation_euler", frame=4)
    if mode == "merged":
        AO.bake_spring(body, 1, 12)
        scene = bpy.context.scene
        scene.frame_set(4)
        tip = body.pose.bones[names[-1]]
        target_no_spring = body.pose.bones["head"].matrix @ body.data.bones["head"].matrix_local.inverted() @ \
            body.data.bones[names[-1]].tail_local
        lag = (tip.tail - target_no_spring).length
        check(lag > 0.005, f"merged: the spring delays the tip when the head turns ({lag:.3f} m)")
        scene.frame_set(12)
        tip = body.pose.bones[names[-1]]
        target_no_spring = body.pose.bones["head"].matrix @ body.data.bones["head"].matrix_local.inverted() @ \
            body.data.bones[names[-1]].tail_local
        check((tip.tail - target_no_spring).length < lag, "merged: the spring settles after the head stops")
    else:
        bpy.context.scene.frame_set(4)
        after = _world_verts(m)
        check(_deviation(before, after) > 0.05, "rigid: the ponytail follows the head")


def test_accessory_name_collision(AO):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    body, ponytail, mesh = _character_with_ponytail()
    body.data.bones["spine"].name = "hair_r1"
    mask = mesh.vertex_groups.new(name="hair_r2")
    mask.add([0], 0.25, "REPLACE")
    before = _world_verts(mesh)
    names = AO.merge_accessory(ponytail, body, prefix="hair_", spring={"stiffness": 0.2})
    bpy.context.view_layer.update()
    check(names == ["hair_r1.001", "hair_r2.001"], "merge avoids existing body bones and paint masks")
    check("arpc_spring" not in body.pose.bones["hair_r1"] and body.data.bones["hair_r1"].parent is None,
          "merge leaves the original body hierarchy and spring settings intact")
    check(mesh.vertex_groups[names[1]].weight(0) == 1 and mesh.vertex_groups["hair_r2"].weight(0) == 0.25,
          "merge keeps distinct skin and mask weights")
    check(_deviation(before, _world_verts(mesh)) < 1e-4, "merge with name collisions preserves the pose")


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(repo_root, "blender"))
    from arp_host import accessory_ops as AO
    from arp_host import retarget_ops as RO
    bpy.ops.wm.read_factory_settings(use_empty=True)
    test_retarget(RO)
    test_accessory(AO, "rigid")
    test_accessory(AO, "merged")
    test_accessory_name_collision(AO)
    print(f"\n{len(FAILURES)} failure(s)" if FAILURES else "\nOK")
    sys.exit(1 if FAILURES else 0)


main()
