# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Headless test of the spring-bone bake: colliders, pre-roll, loop seam blend and baking into a new action.

Run: blender --background --factory-startup --python tests/test_spring_bake.py

Builds a body bone with a 3-bone "hair" chain pointing +X, marks it `arpc_spring`, drops a sphere collider where the
chain rests and swings the body around Z. Checks that every chain node stays outside the collider, that the bake
lands in a new action (the original one is untouched) and that the loop seam is closed.
"""
import math
import os
import sys

import bpy
from mathutils import Vector

FAILURES = []


def check(condition, message):
    print(f"[{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        FAILURES.append(message)


def fcurves(action):
    """F-curves of an action on both the legacy and the slotted (4.4+/5.x) action API."""
    if hasattr(action, "layers") and len(action.layers):
        out = []
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    out.extend(bag.fcurves)
        return out
    return list(getattr(action, "fcurves", []))


def build():
    ad = bpy.data.armatures.new("body")
    arm = bpy.data.objects.new("body", ad)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    root = ad.edit_bones.new("root")
    root.head, root.tail = (0, 0, 0), (0, 0, 1)
    prev = root
    for i in range(3):
        b = ad.edit_bones.new(f"hair_{i}")
        b.head, b.tail = (0.2 * i, 0, 1), (0.2 * (i + 1), 0, 1)
        b.parent = prev
        b.use_connect = i > 0
        prev = b
    bpy.ops.object.mode_set(mode="OBJECT")
    for i in range(3):
        arm.pose.bones[f"hair_{i}"]["arpc_spring"] = '{"stiffness": 0.3, "damping": 0.7}'
    pb = arm.pose.bones["root"]
    pb.rotation_mode = "XYZ"
    for frame, angle in ((1, 0), (12, 90), (25, 0)):
        pb.rotation_euler = (0, 0, math.radians(angle))
        pb.keyframe_insert("rotation_euler", frame=frame)
    arm.animation_data.action.name = "swing"
    return arm


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(repo_root, "blender"))
    from arp_host import accessory_ops as AO
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm = build()

    # Collider attached to the root bone, sitting on the chain's rest line.
    col = AO.add_spring_collider(arm, "root", shape="SPHERE", radius=0.08)
    col.location = (0.4, 0.0, 0.0)   # bone-local: tail of root (z=1) + 0.4 along the hair's rest direction
    bpy.context.view_layer.update()
    check(AO.collect_colliders() == [col], "the collider is discoverable")
    center0 = col.matrix_world.translation.copy()
    check((center0 - Vector((0.4, 0.0, 1.0))).length < 1e-4, f"collider placed at {tuple(round(v, 3) for v in center0)}")

    baked = AO.bake_spring(arm, 1, 24, node_radius=0.01, preroll=24, loop=True, loop_blend=3,
                           action_name="swing_spring")
    check(baked == 3, f"three spring bones baked ({baked})")
    check(arm.animation_data.action.name == "swing_spring", "bake lands in a new action")
    original = bpy.data.actions["swing"]
    check(not any("hair_" in fc.data_path for fc in fcurves(original)), "the original action is untouched")
    new_paths = {fc.data_path for fc in fcurves(arm.animation_data.action)}
    check(all(f'pose.bones["hair_{i}"].rotation_quaternion' in new_paths for i in range(3)),
          "the new action has the hair rotation keys")
    check(int(arm.get("arpc_spring_contacts", 0)) > 0, f"contacts resolved ({arm.get('arpc_spring_contacts')})")

    scene = bpy.context.scene
    worst = 1e9
    tips = {}
    for frame in range(1, 25):
        scene.frame_set(frame)
        center, radius = col.matrix_world.translation, 0.08
        for i in range(3):
            tail = arm.matrix_world @ arm.pose.bones[f"hair_{i}"].tail
            worst = min(worst, (tail - center).length - radius)
        tips[frame] = (arm.matrix_world @ arm.pose.bones["hair_2"].tail).copy()
    check(worst > -2e-3, f"the chain stays outside the collider (min clearance {worst:.4f} m)")

    # Loop seam: the jump from the last frame back to frame 1 is no larger than the biggest in-cycle step.
    steps = [(tips[f + 1] - tips[f]).length for f in range(1, 24)]
    seam = (tips[1] - tips[24]).length
    check(seam <= max(steps) * 1.5, f"loop seam closed (seam {seam:.4f} m, max step {max(steps):.4f} m)")

    # Bone lengths are kept.
    scene.frame_set(12)
    for i in range(3):
        pb = arm.pose.bones[f"hair_{i}"]
        check(abs((pb.tail - pb.head).length - 0.2) < 1e-4, f"hair_{i} keeps its length")

    # UI operators: register the addon, mark a chain, add a collider and bake through the panel operators.
    import arp_host
    arp_host.register()
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        arm = build()
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="POSE")
        for pb in arm.pose.bones:
            if "arpc_spring" in pb:
                del pb["arpc_spring"]
        from arp_host import build as B
        for pb in arm.pose.bones:
            B.set_pose_bone_select(pb, pb.name.startswith("hair_"))
        check(bpy.ops.arpc.mark_spring_chain() == {"FINISHED"}, "operator: mark spring chain")
        arm.data.bones.active = arm.data.bones["root"]
        check(bpy.ops.arpc.add_spring_collider(radius=0.05) == {"FINISHED"}, "operator: add collider")
        scene = bpy.context.scene
        scene.arpc_bake_start, scene.arpc_bake_end = 1, 12
        scene.arpc_spring_action = "ui_spring"
        bpy.ops.object.mode_set(mode="OBJECT")
        check(bpy.ops.arpc.bake_spring() == {"FINISHED"}, "operator: bake spring")
        check(arm.animation_data.action.name == "ui_spring", "operator: baked into the named action")
    finally:
        arp_host.unregister()

    print(f"\n{len(FAILURES)} failure(s)" if FAILURES else "\nOK")
    sys.exit(1 if FAILURES else 0)


main()
