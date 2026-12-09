# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Accessories with their own skeleton (Sketchfab hair/ponytails attached to a character bone).

An imported accessory often brings its own armature (e.g. a 17-bone ponytail) parented to the character's head.
That nested skeleton breaks glTF exporters (the accessory ends up at the origin or disappears) and leaves the hair
rigid. Two ways out:

* `rigidify_accessory`: freezes the accessory's current shape, attaches the mesh to the bone/object the armature
  was attached to and deletes the armature (cheap; rigid hair, no nested skeleton);
* `merge_accessory`: merges the accessory bones into the character skeleton as children of the target bone
  (e.g. the head), with the vertex groups renamed (a single skeleton, which exports correctly), and marks the
  chains for `bake_spring`, which bakes a spring sway (the hair lags and sways when the head moves).
"""
import json

import bpy
from mathutils import Matrix, Vector


def _arm_of_mesh(mesh):
    return next((m.object for m in mesh.modifiers if m.type == "ARMATURE" and m.object), None)


def nested_accessory_armatures(char_arm):
    """Armatures attached (directly or indirectly, by object or bone) to `char_arm`."""
    out = []
    for o in bpy.data.objects:
        if o.type != "ARMATURE" or o == char_arm:
            continue
        p = o.parent
        while p is not None:
            if p == char_arm:
                out.append(o)
                break
            p = p.parent
    return out


def skinned_meshes(acc_arm):
    return [o for o in bpy.data.objects if o.type == "MESH" and _arm_of_mesh(o) == acc_arm]


def _set_world(ob, mw):
    ob.matrix_world = mw


def rigidify_accessory(acc_arm):
    """Freezes the accessory meshes in the current pose, attaches them to the armature's parent and deletes the
    armature. Returns the meshes."""
    dg = bpy.context.evaluated_depsgraph_get()
    meshes = skinned_meshes(acc_arm)
    parent, ptype, pbone = acc_arm.parent, acc_arm.parent_type, acc_arm.parent_bone
    for m in meshes:
        ev = m.evaluated_get(dg)
        new_mesh = bpy.data.meshes.new_from_object(ev, depsgraph=dg)
        mw = m.matrix_world.copy()
        for md in [md for md in m.modifiers if md.type == "ARMATURE"]:
            m.modifiers.remove(md)
        old_mesh = m.data
        m.data = new_mesh
        if old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
        m.vertex_groups.clear()
        m.parent = parent
        if parent is not None:
            m.parent_type = ptype if ptype == "BONE" else "OBJECT"
            if ptype == "BONE":
                m.parent_bone = pbone
        bpy.context.view_layer.update()
        _set_world(m, mw)
    bpy.data.objects.remove(acc_arm)
    return meshes


def _apply_pose_as_rest(arm, meshes):
    """The pose the accessory is shown in becomes the rest pose (Sketchfab GLBs often have a rest pose different
    from the displayed one): applies the Armature modifier on the meshes (current shape), applies the pose as rest
    and reconnects."""
    dg = bpy.context.evaluated_depsgraph_get()
    for m in meshes:
        ev = m.evaluated_get(dg)
        new_mesh = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
        old_mesh = m.data
        m.data = new_mesh
        if old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.select_set(False)


def merge_accessory(acc_arm, char_arm, bone: str = None, prefix: str = None, spring: dict = None):
    """Merges the bones of `acc_arm` into `char_arm` as children of `bone` (default: the bone the armature was
    attached to). Renames the bones with `prefix` (default: armature name + '_') and the meshes' vertex groups.
    `spring` (dict with stiffness, damping, gravity) is stored on each bone as `arpc_spring`. Returns the bone names."""
    bone = bone or (acc_arm.parent_bone if acc_arm.parent_type == "BONE" else None)
    if not bone or bone not in char_arm.data.bones:
        raise ValueError(f"invalid target bone: {bone!r}")
    prefix = prefix if prefix is not None else "".join(c if c.isalnum() else "_" for c in acc_arm.name) + "_"
    meshes = skinned_meshes(acc_arm)
    names = {b.name: prefix + b.name for b in acc_arm.data.bones}
    for m in meshes:
        for vg in m.vertex_groups:
            if vg.name in names:
                vg.name = names[vg.name]
    for b in acc_arm.data.bones:
        b.name = names[b.name]
    roots = [prefix + b.name[len(prefix):] for b in acc_arm.data.bones if b.parent is None]
    mws = {m: m.matrix_world.copy() for m in meshes}
    acc_arm.animation_data_clear()
    _apply_pose_as_rest(acc_arm, meshes)
    bpy.ops.object.mode_set(mode="OBJECT") if bpy.context.mode != "OBJECT" else None
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.update()
    mw_acc = acc_arm.matrix_world.copy()
    acc_arm.parent = None               # the join uses the world position; the parenting becomes the bone
    acc_arm.matrix_world = mw_acc
    acc_arm.select_set(True)
    char_arm.select_set(True)
    bpy.context.view_layer.objects.active = char_arm
    bpy.ops.object.join()
    bpy.ops.object.mode_set(mode="EDIT")
    eb = char_arm.data.edit_bones
    for r in roots:
        eb[r].parent = eb[bone]
        eb[r].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    for m in meshes:
        for md in m.modifiers:
            if md.type == "ARMATURE":
                md.object = char_arm
        m.parent = char_arm
        m.parent_type = "OBJECT"
        bpy.context.view_layer.update()
        m.matrix_world = mws[m]
    new_names = list(names.values())
    for n in new_names:
        pb = char_arm.pose.bones[n]
        pb.rotation_mode = "QUATERNION"
        if spring is not None:
            pb["arpc_spring"] = json.dumps(spring)
    return new_names


def spring_chains(arm):
    """Chains marked with `arpc_spring` (root → tip), in hierarchy order."""
    marked = {pb.name for pb in arm.pose.bones if "arpc_spring" in pb}
    chains = []
    for pb in arm.pose.bones:
        if pb.name in marked and (pb.parent is None or pb.parent.name not in marked):
            chain, cur = [], pb
            while cur is not None and cur.name in marked:
                chain.append(cur.name)
                children = [c for c in cur.children if c.name in marked]
                cur = children[0] if children else None
            chains.append(chain)
    return chains


def bake_spring(arm, frame_start: int, frame_end: int, stiffness: float = None, damping: float = None,
                gravity: float = None) -> int:
    """Bakes a spring sway on the `arpc_spring` chains: each bone's tip chases its rest position (attached to the
    already posed parent) with stiffness/damping; the bone rotates to point at it. Runs after the body animation.
    Returns the number of baked bones."""
    chains = spring_chains(arm)
    if not chains:
        return 0
    scene = bpy.context.scene
    mw = arm.matrix_world
    st = {}
    for chain in chains:
        for n in chain:
            cfg = json.loads(arm.pose.bones[n]["arpc_spring"])
            st[n] = dict(k=stiffness if stiffness is not None else cfg.get("stiffness", 0.25),
                         d=damping if damping is not None else cfg.get("damping", 0.75),
                         g=gravity if gravity is not None else cfg.get("gravity", 0.0), pos=None, vel=Vector())
            pb = arm.pose.bones[n]
            pb.matrix_basis = Matrix.Identity(4)
    total = 0
    for frame in range(int(frame_start), int(frame_end) + 1):
        scene.frame_set(frame)
        for chain in chains:
            for n in chain:
                pb = arm.pose.bones[n]
                pb.matrix_basis = Matrix.Identity(4)
                bpy.context.view_layer.update()
                target = mw @ pb.tail          # tip at rest, attached to the already posed parent
                head = mw @ pb.head
                s = st[n]
                if s["pos"] is None:
                    s["pos"] = target.copy()
                acc = (target - s["pos"]) * s["k"] + Vector((0, 0, -s["g"] * 0.01))
                s["vel"] = (s["vel"] + acc) * s["d"]
                s["pos"] = s["pos"] + s["vel"]
                length = (target - head).length
                s["pos"] = head + (s["pos"] - head).normalized() * length   # fixed bone length
                inv = mw.inverted()
                q = (inv.to_3x3() @ (target - head)).normalized().rotation_difference((inv.to_3x3() @ (s["pos"] - head)).normalized())
                m = pb.matrix.copy()
                rot = q.to_matrix().to_4x4() @ Matrix.Translation(-m.to_translation())
                pb.matrix = Matrix.Translation(m.to_translation()) @ rot @ m
                bpy.context.view_layer.update()
                pb.keyframe_insert("rotation_quaternion", frame=frame)
                total += 1
    return total // max(1, int(frame_end) - int(frame_start) + 1)
