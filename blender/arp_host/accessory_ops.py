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


def _unique_bone_name(base, reserved):
    # Blender bone names are limited to 63 UTF-8 bytes. Keep the suffix intact.
    encoded = base.encode("utf-8")
    index = 0
    while True:
        suffix = f".{index:03d}" if index else ""
        name = encoded[:63 - len(suffix)].decode("utf-8", errors="ignore") + suffix
        if name not in reserved:
            return name
        index += 1


def merge_accessory(acc_arm, char_arm, bone: str = None, prefix: str = None, spring: dict = None):
    """Merges the bones of `acc_arm` into `char_arm` as children of `bone` (default: the bone the armature was
    attached to). Renames the bones with `prefix` (default: armature name + '_') and the meshes' vertex groups.
    `spring` (dict with stiffness, damping, gravity) is stored on each bone as `arpc_spring`. Returns the bone names."""
    bone = bone or (acc_arm.parent_bone if acc_arm.parent_type == "BONE" else None)
    if not bone or bone not in char_arm.data.bones:
        raise ValueError(f"invalid target bone: {bone!r}")
    prefix = prefix if prefix is not None else "".join(c if c.isalnum() else "_" for c in acc_arm.name) + "_"
    meshes = skinned_meshes(acc_arm)
    # Resolve collisions before joining. Otherwise Blender can rename a bone
    # during the join while the spring settings target an existing body bone.
    body_names = set(char_arm.data.bones.keys())
    body_names.update(vg.name for m in skinned_meshes(char_arm) for vg in m.vertex_groups)
    reserved = body_names | set(acc_arm.data.bones.keys())
    reserved.update(vg.name for m in meshes for vg in m.vertex_groups)
    new_names = []
    for b in acc_arm.data.bones:
        old = b.name
        name = _unique_bone_name(prefix + old, reserved) if prefix or old in body_names else old
        if old != name:
            # Blender also renames matching groups on meshes using this armature.
            b.name = name
            for m in meshes:
                if old in m.vertex_groups:
                    m.vertex_groups[old].name = b.name
        reserved.add(b.name)
        new_names.append(b.name)
    roots = [b.name for b in acc_arm.data.bones if b.parent is None]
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


COLLIDER_PROP = "arpc_collider"


def add_spring_collider(arm, bone: str, shape: str = "SPHERE", radius: float = 0.1, half_length: float = 0.1,
                        name: str = None):
    """Adds a collider empty parented to `bone` (at the bone's middle). `shape` is SPHERE or CAPSULE; a capsule
    runs along the bone's local Y over +-`half_length`. Radius/half length are scaled by the empty's scale."""
    shape = shape.upper()
    if shape not in {"SPHERE", "CAPSULE"}:
        raise ValueError("shape must be SPHERE or CAPSULE")
    empty = bpy.data.objects.new(name or f"COL_{bone}", None)
    bpy.context.scene.collection.objects.link(empty)
    empty.empty_display_type = "SPHERE"
    empty.empty_display_size = radius
    empty[COLLIDER_PROP] = shape
    empty["arpc_radius"] = float(radius)
    empty["arpc_half_length"] = float(half_length)
    empty.parent = arm
    empty.parent_type = "BONE"
    empty.parent_bone = bone
    # A bone parent attaches at the tail: move back to the bone's middle along its Y axis.
    length = arm.data.bones[bone].length
    empty.matrix_parent_inverse = Matrix.Identity(4)
    empty.location = Vector((0.0, -length * 0.5, 0.0))
    return empty


def collect_colliders():
    """Objects marked as spring colliders (`arpc_collider` = SPHERE | CAPSULE)."""
    return sorted((o for o in bpy.data.objects if COLLIDER_PROP in o), key=lambda o: o.name)


def _collider_state(obj):
    """World-space (shape, a, b, radius) of a collider at the current frame."""
    mw = obj.matrix_world
    scale = max(abs(v) for v in mw.to_scale())
    radius = float(obj.get("arpc_radius", obj.empty_display_size if obj.type == "EMPTY" else 0.1)) * scale
    if str(obj[COLLIDER_PROP]).upper() == "CAPSULE":
        half = float(obj.get("arpc_half_length", radius))
        return ("CAPSULE", mw @ Vector((0.0, -half, 0.0)), mw @ Vector((0.0, half, 0.0)), radius)
    return ("SPHERE", mw.translation.copy(), None, radius)


def _core_point(state, p):
    shape, a, b, radius = state
    if shape == "SPHERE":
        return a, radius
    ab = b - a
    len2 = ab.length_squared
    t = 0.0 if len2 <= 0.0 else max(0.0, min(1.0, (p - a).dot(ab) / len2))
    return a + ab * t, radius


def _push_out(state, p, node_radius):
    core, radius = _core_point(state, p)
    reach = radius + node_radius
    d = p - core
    dist = d.length
    if dist >= reach:
        return None
    direction = d / dist if dist > 1e-7 else Vector((0.0, 0.0, 1.0))
    return core + direction * reach


def resolve_contact(state, p, anchor, length, node_radius):
    """Mirror of `SpringCollider::resolve` (src/spring.rs): the closest point to `p` outside the collider and at
    `length` from `anchor` (intersection circle of the two spheres), or a plain push-out. None = no contact."""
    pushed = _push_out(state, p, node_radius)
    if pushed is None:
        return None
    core, radius = _core_point(state, p)
    reach = radius + node_radius
    axis = core - anchor
    d = axis.length
    if d < 1e-7 or d > length + reach or d < abs(length - reach):
        return pushed
    n = axis / d
    a = (length * length - reach * reach + d * d) / (2.0 * d)
    h = max(0.0, length * length - a * a) ** 0.5
    center = anchor + n * a
    q = p - center
    q = q - n * q.dot(n)
    if q.length < 1e-7:
        helper = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        q = helper - n * helper.dot(n)
    return center + q.normalized() * h


def _bake_schedule(frame_start: int, frame_end: int, preroll: int, loop: bool):
    """Frames to evaluate: pre-roll (the cycle's tail when looping, else the first frame held) then the range."""
    frames = list(range(int(frame_start), int(frame_end) + 1))
    count = len(frames)
    pre = [frames[(count - preroll % count + k) % count] if loop else frames[0] for k in range(preroll)]
    return pre, frames


def _target_action(arm, action_name):
    """Bake into a copy of the current action named `action_name` (or a new one), or into the current action."""
    ad = arm.animation_data or arm.animation_data_create()
    if not action_name:
        return ad.action
    src = ad.action
    act = src.copy() if src is not None else bpy.data.actions.new(action_name)
    act.name = action_name
    slot = getattr(ad, "action_slot", None)
    ad.action = act
    if hasattr(ad, "action_slot") and ad.action_slot is None and len(getattr(act, "slots", [])):
        ad.action_slot = act.slots[0] if slot is None else next(
            (s for s in act.slots if s.identifier == slot.identifier), act.slots[0])
    return act


def bake_spring(arm, frame_start: int, frame_end: int, stiffness: float = None, damping: float = None,
                gravity: float = None, colliders=None, node_radius: float = 0.0, friction: float = 0.5,
                preroll: int = 0, loop: bool = False, loop_blend: int = 0, action_name: str = None,
                iterations: int = 3) -> int:
    """Bakes a spring sway on the `arpc_spring` chains: each bone's tip chases its rest position (attached to the
    already posed parent) with stiffness/damping; the bone rotates to point at it. Runs after the body animation.

    * `colliders`: objects (default: every object marked `arpc_collider`, see `add_spring_collider`); a tip that
      enters a sphere/capsule (grown by `node_radius`) slides to its surface at the bone's length and keeps
      `friction` of its velocity, so hair and capes do not pass through the body;
    * `preroll`: frames simulated before `frame_start` (not keyed) so the bake starts settled; with `loop` the
      pre-roll replays the end of the range, landing in the cycle's periodic state;
    * `loop_blend`: with `loop`, the last N frames ease into the first frame's pose (seamless cycle);
    * `action_name`: bake into a copy of the current action with this name instead of the current action.
    Returns the number of baked bones."""
    chains = spring_chains(arm)
    if not chains:
        return 0
    if int(frame_end) < int(frame_start):
        raise ValueError("frame_end must be >= frame_start")
    pre, frames = _bake_schedule(frame_start, frame_end, max(0, int(preroll)), bool(loop))
    loop_blend = max(0, int(loop_blend)) if loop else 0
    if loop_blend >= len(frames):
        raise ValueError("loop_blend must be smaller than the frame count")
    colliders = collect_colliders() if colliders is None else list(colliders)
    friction = max(0.0, min(1.0, float(friction)))
    _target_action(arm, action_name)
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
            pb.rotation_mode = "QUATERNION"
            pb.matrix_basis = Matrix.Identity(4)
    keys = {n: {} for chain in chains for n in chain}
    contacts = 0
    for step, frame in enumerate(pre + frames):
        recording = step >= len(pre)
        scene.frame_set(frame)
        states = [_collider_state(o) for o in colliders]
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
                touched = False
                for _ in range(max(1, int(iterations))):
                    s["pos"] = head + (s["pos"] - head).normalized() * length   # fixed bone length
                    for state in states:
                        hit = resolve_contact(state, s["pos"], head, length, node_radius)
                        if hit is not None:
                            s["pos"] = hit
                            touched = True
                if touched:
                    s["vel"] = s["vel"] * friction
                    contacts += int(recording)
                inv = mw.inverted()
                q = (inv.to_3x3() @ (target - head)).normalized().rotation_difference((inv.to_3x3() @ (s["pos"] - head)).normalized())
                m = pb.matrix.copy()
                rot = q.to_matrix().to_4x4() @ Matrix.Translation(-m.to_translation())
                pb.matrix = Matrix.Translation(m.to_translation()) @ rot @ m
                bpy.context.view_layer.update()
                if recording:
                    keys[n][frame] = pb.rotation_quaternion.copy()
    if loop_blend:
        first = frames[0]
        for n, per_frame in keys.items():
            q0 = per_frame[first]
            for k in range(loop_blend):
                f = frames[len(frames) - loop_blend + k]
                t = (k + 1) / (loop_blend + 1)
                q = per_frame[f]
                target = q0 if q.dot(q0) >= 0.0 else -q0
                per_frame[f] = q.slerp(target, t)
    for n, per_frame in keys.items():
        pb = arm.pose.bones[n]
        for f, q in per_frame.items():
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f)
    arm["arpc_spring_contacts"] = contacts
    return len(keys)
