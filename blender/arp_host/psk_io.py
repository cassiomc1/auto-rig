# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Unreal ActorX PSK (skeletal mesh) and PSA (animation) writer for the export copy.

Mirror of `src/psk.rs` (the Rust crate is the reference and parses what this writes: `arp-clone validate-psk`).
Layout from Epic's BSD-licensed ActorX exporter: 32-byte chunk headers, 16-bit indices, parent-relative bone
transforms (the root's is world). The orientation convention (root plain, children conjugated) and the 0,2,1 face
order are derived from that exporter's 3ds Max code and are NOT verified by importing into Unreal; see the module
docs of `src/psk.rs`. Positions are scaled by `unit_scale` (100: meters to Unreal centimeters) and keep the
right-handed Z-up axes, as the reference exporter does.
"""
from __future__ import annotations

import struct

import bpy

TYPE_FLAG = 2003321
NAME_LEN = 64


def _name(text: str, length: int) -> bytes:
    raw = text.encode("ascii", errors="replace")
    if len(raw) >= length:
        raise ValueError(f"name '{text}' must be shorter than {length} bytes")
    return raw + b"\0" * (length - len(raw))


def _header(chunk_id: str, size: int, count: int) -> bytes:
    return _name(chunk_id, 20) + struct.pack("<iii", TYPE_FLAG, size, count)


def _stored(q, is_root: bool):
    q = q.normalized()
    return (q.x, q.y, q.z, q.w) if is_root else (-q.x, -q.y, -q.z, q.w)


def bone_order(arm_data):
    """Bones parents-first (depth-first from each root, in data order)."""
    out = []

    def visit(bone):
        out.append(bone)
        for child in bone.children:
            visit(child)

    for bone in arm_data.bones:
        if bone.parent is None:
            visit(bone)
    return out


def _bone_records(names, parents, transforms, lengths, unit_scale):
    """FNamedBoneBinary records (120 bytes each)."""
    data = b""
    for i, name in enumerate(names):
        children = sum(1 for j, p in enumerate(parents) if j != 0 and p == i)
        pos, rot = transforms[i]
        qx, qy, qz, qw = _stored(rot, i == 0)
        data += _name(name, NAME_LEN)
        data += struct.pack("<Iii", 0, children, parents[i])
        data += struct.pack("<4f", qx, qy, qz, qw)
        data += struct.pack("<3f", *(pos * unit_scale))
        data += struct.pack("<4f", lengths[i] * unit_scale, 0.0, 0.0, 0.0)
    return data


class _Skeleton:
    """PSK bone list of an armature: order, parent indices, an optional synthetic root."""

    def __init__(self, arm):
        self.arm = arm
        bones = bone_order(arm.data)
        if not bones:
            raise ValueError("armature has no bones")
        roots = [b for b in bones if b.parent is None]
        self.synthetic = len(roots) > 1
        off = 1 if self.synthetic else 0
        self.bones = bones
        self.index = {b.name: i + off for i, b in enumerate(bones)}
        self.names = (["root"] if self.synthetic else []) + [b.name for b in bones]
        self.parents = ([0] if self.synthetic else []) + [
            self.index[b.parent.name] if b.parent is not None else 0 for b in bones]
        self.lengths = ([1.0] if self.synthetic else []) + [b.length for b in bones]

    def rest(self):
        from mathutils import Quaternion, Vector
        mw = self.arm.matrix_world
        out = [(Vector((0.0, 0.0, 0.0)), Quaternion())] if self.synthetic else []
        for b in self.bones:
            m = b.parent.matrix_local.inverted() @ b.matrix_local if b.parent is not None else mw @ b.matrix_local
            out.append((m.to_translation(), m.to_quaternion()))
        return out

    def pose(self):
        from mathutils import Quaternion, Vector
        mw = self.arm.matrix_world
        out = [(Vector((0.0, 0.0, 0.0)), Quaternion())] if self.synthetic else []
        for b in self.bones:
            pb = self.arm.pose.bones[b.name]
            m = pb.parent.matrix.inverted() @ pb.matrix if pb.parent is not None else mw @ pb.matrix
            out.append((m.to_translation(), m.to_quaternion()))
        return out


def write_psk(filepath: str, arm, meshes, unit_scale: float = 100.0) -> dict:
    """Write the armature (rest pose) and its skinned meshes as a PSK. Returns counts."""
    skel = _Skeleton(arm)
    points, wedges, faces, weights, materials = [], [], [], [], []
    wedge_index = {}
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in meshes:
        # Rest geometry: evaluate with armature modifiers off so the bind pose is written.
        toggled = [m for m in obj.modifiers if m.type == "ARMATURE" and m.show_viewport]
        for m in toggled:
            m.show_viewport = False
        depsgraph.update()
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            mesh.calc_loop_triangles()
            mw = obj.matrix_world
            base = len(points)
            points.extend(mw @ v.co for v in mesh.vertices)
            mat_map = {}
            for slot_i in range(max(1, len(obj.material_slots))):
                slot = obj.material_slots[slot_i] if slot_i < len(obj.material_slots) else None
                name = slot.material.name if slot is not None and slot.material is not None else "material"
                if name not in materials:
                    materials.append(name)
                mat_map[slot_i] = materials.index(name)
            uv_layer = mesh.uv_layers.active.data if mesh.uv_layers.active is not None else None
            for tri in mesh.loop_triangles:
                mat = mat_map.get(tri.material_index, 0)
                corner = []
                for loop in tri.loops:
                    point = base + mesh.loops[loop].vertex_index
                    u, v = (uv_layer[loop].uv if uv_layer is not None else (0.0, 0.0))
                    key = (point, round(u, 6), round(1.0 - v, 6), mat)
                    if key not in wedge_index:
                        wedge_index[key] = len(wedges)
                        wedges.append(key)
                    corner.append(wedge_index[key])
                faces.append(((corner[0], corner[2], corner[1]), mat))
            groups = {g.index: g.name for g in obj.vertex_groups}
            for v in mesh.vertices:
                for g in v.groups:
                    bone = groups.get(g.group)
                    if bone in skel.index and g.weight > 0.0:
                        weights.append((g.weight, base + v.index, skel.index[bone]))
        finally:
            eval_obj.to_mesh_clear()
            for m in toggled:
                m.show_viewport = True
    if not faces:
        # Unreal refuses a skeletal mesh without geometry: one tiny triangle on the root.
        s = 0.01
        from mathutils import Vector
        points = [Vector((0, 0, 0)), Vector((s, 0, 0)), Vector((0, s, 0))]
        wedges = [(i, 0.0, 0.0, 0) for i in range(3)]
        faces = [((0, 2, 1), 0)]
        materials = ["dummy"]
        weights = [(1.0, i, 0) for i in range(3)]
    if len(points) > 65535 or len(wedges) > 65535:
        raise ValueError("PSK holds at most 65535 points and wedges (16-bit indices)")
    out = bytearray(_header("ACTRHEAD", 0, 0))
    out += _header("PNTS0000", 12, len(points))
    for p in points:
        out += struct.pack("<3f", *(p * unit_scale))
    out += _header("VTXW0000", 16, len(wedges))
    for point, u, v, mat in wedges:
        out += struct.pack("<HHffBBH", point, 0, u, v, mat, 0, 0)
    out += _header("FACE0000", 12, len(faces))
    for (a, b, c), mat in faces:
        out += struct.pack("<HHHBBI", a, b, c, mat, 0, 1)
    out += _header("MATT0000", 88, len(materials))
    for i, name in enumerate(materials):
        out += _name(name[:63], NAME_LEN) + struct.pack("<iIiIii", i, 0, 0, 0, 0, 0)
    out += _header("REFSKELT", 120, len(skel.names))
    out += _bone_records(skel.names, skel.parents, skel.rest(), skel.lengths, unit_scale)
    out += _header("RAWWEIGHTS", 12, len(weights))
    for w, point, bone in weights:
        out += struct.pack("<fii", w, point, bone)
    with open(filepath, "wb") as fh:
        fh.write(out)
    return {"points": len(points), "faces": len(faces), "bones": len(skel.names), "weights": len(weights)}


def write_psa(filepath: str, arm, sequences, unit_scale: float = 100.0) -> dict:
    """Write PSA sequences. `sequences` is a list of (name, action, frame_start, frame_end); each action is
    assigned to `arm` and sampled frame by frame (frame-major keys). The original action is restored."""
    skel = _Skeleton(arm)
    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    ad = arm.animation_data or arm.animation_data_create()
    previous = ad.action
    infos, keys = [], bytearray()
    first = 0
    try:
        for name, action, start, end in sequences:
            ad.action = action
            if hasattr(ad, "action_slot") and ad.action_slot is None and len(getattr(action, "slots", [])):
                ad.action_slot = action.slots[0]
            frames = list(range(int(start), int(end) + 1))
            for frame in frames:
                scene.frame_set(frame)
                for i, (pos, rot) in enumerate(skel.pose()):
                    keys += struct.pack("<3f", *(pos * unit_scale))
                    keys += struct.pack("<4f", *_stored(rot, i == 0))
                    keys += struct.pack("<f", 1.0)
            infos.append((name, len(frames), first))
            first += len(frames)
    finally:
        ad.action = previous
    n = len(skel.names)
    out = bytearray(_header("ANIMHEAD", 0, 0))
    out += _header("BONENAMES", 120, n)
    out += _bone_records(skel.names, skel.parents, skel.rest(), skel.lengths, unit_scale)
    out += _header("ANIMINFO", 168, len(infos))
    for name, count, start_frame in infos:
        out += _name(name[:63], NAME_LEN) + _name("None", NAME_LEN)
        out += struct.pack("<iiii", n, 0, 0, count * n)
        out += struct.pack("<fff", 1.0, float(count), float(fps))
        out += struct.pack("<iii", 0, start_frame, count)
    out += _header("ANIMKEYS", 32, first * n)
    out += keys
    with open(filepath, "wb") as fh:
        fh.write(out)
    return {"sequences": len(infos), "frames": first, "bones": n}
