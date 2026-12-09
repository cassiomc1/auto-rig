# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""`blocky_r15` preset and direction-based retargeting (different proportions).

The `blocky_r15` skeleton is the Nellinha Blox avatar_fino one: 12 R15-like bones, roll 0, facing -Y, L side on +X
(`data/remap_blocky_r15.json`; its bone names are that avatar's, kept as they are). Two uses:

* `build_blocky_r15()` creates that skeleton (with leg IK off by default) for a new character;
* `retarget_bake()` carries the motion of an animated `blocky_r15` skeleton (the cast's 20 actions) onto a Mixamo
  skeleton (Tripo characters), bone by bone, by the world DIRECTION of each bone rather than its position: T-pose
  arms in the Mixamo rest and arms down in the avatar rest do not matter, and the target's proportions are kept.

Unlike `build.remap_bake` (world matrix delta, which assumes the same rest and copies positions), only the rotation
goes to the target here; the root gets the hip offset scaled by the height.
"""
import json
import os

import bpy
from mathutils import Matrix, Vector

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_remap(preset: str = "blocky_r15") -> dict:
    with open(os.path.join(DATA, f"remap_{preset}.json"), encoding="utf-8") as fh:
        return json.load(fh)


def resolve_bone(arm, short: str):
    """Actual bone name in the target, tolerating namespaces (`mixamorig:Hips`, `Armature|Hips`)."""
    for b in arm.data.bones:
        if b.name == short or b.name.rsplit(":", 1)[-1] == short or b.name.rsplit("|", 1)[-1] == short:
            return b.name
    return None


def build_blocky_r15(name: str = "blocky_r15", height: float = None, collection=None, leg_ik: bool = True):
    """Creates the `blocky_r15` skeleton (feet at z=0, facing -Y). `height` scales from 1.86 m. With `leg_ik`, creates
    the ik_foot.* / ik_knee.* targets and IK constraints on the shins at influence 0 (turn on with
    `arm['leg_ik_amount']`)."""
    d = load_remap("blocky_r15")
    k = (height or d["height"]) / d["height"]
    ad = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, ad)
    (collection or bpy.context.scene.collection).objects.link(arm)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = {}
    for bname, head, tail, parent in d["skeleton"]:
        b = ad.edit_bones.new(bname)
        b.head, b.tail, b.roll = Vector(head) * k, Vector(tail) * k, 0.0
        if parent:
            b.parent = eb[parent]
        eb[bname] = b
    if leg_ik:
        for ik in d["leg_ik"]:
            shin = eb[ik["bone"]]
            foot = ad.edit_bones.new(ik["target"])
            foot.head, foot.tail = shin.tail, shin.tail + Vector((0, -0.12 * k, 0))
            foot.use_deform = False
            knee = ad.edit_bones.new(ik["pole"])
            knee.head = shin.head + Vector((0, -0.5 * k, 0))
            knee.tail = knee.head + Vector((0, -0.1 * k, 0))
            knee.use_deform = False
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    arm["arpc_preset"] = "blocky_r15"
    if leg_ik:
        arm["leg_ik_amount"] = 0.0
        for ik in d["leg_ik"]:
            c = arm.pose.bones[ik["bone"]].constraints.new("IK")
            c.target, c.subtarget = arm, ik["target"]
            c.pole_target, c.pole_subtarget = arm, ik["pole"]
            c.pole_angle = -1.5708
            c.chain_count = ik["chain"]
            c.influence = 0.0
            fc = c.driver_add("influence")
            var = fc.driver.variables.new()
            var.name, var.type = "ik", "SINGLE_PROP"
            var.targets[0].id = arm
            var.targets[0].data_path = '["leg_ik_amount"]'
            fc.driver.expression = "ik"
    return arm


def _target_frame(arm) -> Matrix:
    """Target [left, forward, up] basis in armature space, from the legs and feet."""
    bones = arm.data.bones
    lu, ru = resolve_bone(arm, "LeftUpLeg"), resolve_bone(arm, "RightUpLeg")
    up = Vector((0, 0, 1))
    left = (bones[lu].head_local - bones[ru].head_local) if lu and ru else Vector((1, 0, 0))
    left = (left - up * left.dot(up)).normalized()
    forward = left.cross(up)
    lf, lt = resolve_bone(arm, "LeftFoot"), resolve_bone(arm, "LeftToeBase")
    if lf and lt:   # forward sign from the toes (the cross product above may come out flipped)
        toe = bones[lt].head_local - bones[lf].head_local
        if toe.dot(forward) < 0:
            forward, left = -forward, -left
    return Matrix((left, forward, up)).transposed()   # columns = axes


def _source_frame(d: dict) -> Matrix:
    f = d["source_facing"]
    return Matrix((Vector(f["left"]), Vector(f["forward"]), Vector(f["up"]))).transposed()


def _depth(bone) -> int:
    n = 0
    while bone.parent:
        bone, n = bone.parent, n + 1
    return n


def retarget_bake(source_arm, target_arm, frame_start: int, frame_end: int, preset: str = "blocky_r15",
                  step: int = 1) -> int:
    """Bakes the motion of `source_arm` (blocky_r15) onto the target (Mixamo) frame by frame. Returns the number of
    mapped bones. The target's previous actions are unassigned (not deleted)."""
    d = load_remap(preset)
    F = (_target_frame(target_arm) @ _source_frame(d).inverted()).to_quaternion()
    Fi = F.inverted()
    pairs = []
    for s, t in d["map"].items():
        tn = resolve_bone(target_arm, t)
        if tn and s in source_arm.data.bones:
            pairs.append((s, tn))
    if not pairs:
        raise ValueError("no bone of the map found in the target")
    sb, tb = source_arm.data.bones, target_arm.data.bones
    corr = {}
    for s, t in pairs:
        dir_s = (sb[s].tail_local - sb[s].head_local).normalized()
        dir_t = Fi @ (tb[t].tail_local - tb[t].head_local).normalized()
        corr[t] = (s, dir_t.rotation_difference(dir_s), sb[s].matrix_local.to_quaternion().inverted())
    root_s = d["root"]["source"]
    root_t = resolve_bone(target_arm, d["root"]["target"])
    scale = (tb[root_t].head_local.z / max(sb[root_s].head_local.z, 1e-6)) if root_t else 1.0
    if target_arm.animation_data:
        target_arm.animation_data.action = None
    for pb in target_arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.matrix_basis = Matrix.Identity(4)
    order = sorted((b for b in tb), key=_depth)
    levels = sorted({_depth(tb[t]) for t in corr} | ({_depth(tb[root_t])} if root_t else set()))
    scene = bpy.context.scene
    for frame in range(int(frame_start), int(frame_end) + 1, max(1, int(step))):
        scene.frame_set(frame)
        posed = {}
        for b in order:     # armature-space matrix of every bone, root first
            P = posed[b.parent.name] if b.parent else Matrix.Identity(4)
            rest_rel = b.parent.matrix_local.inverted() @ b.matrix_local if b.parent else b.matrix_local
            M = P @ rest_rel
            if b.name in corr:
                s, C, src_rest_inv = corr[b.name]
                D = source_arm.pose.bones[s].matrix.to_quaternion() @ src_rest_inv
                R = F @ D @ C @ Fi @ b.matrix_local.to_quaternion()
                pos = M.to_translation()
                if b.name == root_t:
                    delta = source_arm.pose.bones[root_s].head - sb[root_s].head_local
                    pos = b.head_local + (F @ delta) * scale
                M = Matrix.Translation(pos) @ R.to_matrix().to_4x4()
            posed[b.name] = M
        for level in levels:
            for t in corr:
                if _depth(tb[t]) != level:
                    continue
                pb = target_arm.pose.bones[t]
                pb.matrix = posed[t]
                pb.keyframe_insert("rotation_quaternion", frame=frame)
                if t == root_t:
                    pb.keyframe_insert("location", frame=frame)
            bpy.context.view_layer.update()
    return len(corr)
