# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Prepare Face: find the mouth on a head mesh, open a fused one, fill the facial shape keys
and (optionally) place the facial bones on what was found.

This is a Python mirror of ``src/face.rs`` (the Rust module is the reference and carries the
tests; keep the numbers here in step with it). The Blender host does not call the binary: like
``psk_io.py`` mirrors ``psk.rs``, this file mirrors ``face.rs`` because the work needs the mesh,
which only the host has. Distances are in face units ``F`` (nose tip height minus chin height).
Conventions as in the rest of the add-on: world space, ``-Y`` is the face front, ``+Z`` is up.
"""

import json
import math

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import build

PART_ATTR = "arpc_face_part"   # 0 skin, 1 upper teeth, 2 lower teeth, 3 mouth interior
GENERATED_KEYS = (
    "jaw_open", "viseme_aa", "viseme_ih", "viseme_ou", "viseme_ee", "viseme_oh",
    "mouth_smile", "mouth_pout", "chin_raise", "brow_raise", "brow_lower",
)
EYELID_KEYS = ("blink_l", "blink_r", "eye_look_up", "eye_look_down")

# lip shape per key, face units: spread (fraction of x), forward, upper open, lower open, back, corner lift
LIP_SHAPES = {
    "viseme_aa": (0.04, 0.0, 0.022, 0.043, 0.0, 0.0),
    "viseme_ih": (0.10, 0.0, 0.016, 0.022, 0.022, 0.0),
    "viseme_ou": (-0.32, 0.076, 0.016, 0.022, 0.0, 0.0),
    "viseme_ee": (0.17, 0.0, 0.022, 0.032, 0.032, 0.0),
    "viseme_oh": (-0.20, 0.043, 0.038, 0.059, 0.0, 0.0),
    "mouth_smile": (0.12, 0.0, 0.0, 0.0, 0.03, 0.06),
    "mouth_pout": (-0.25, 0.11, 0.0, 0.0, 0.0, 0.0),
}


class FaceNotFound(Exception):
    pass


def smoothstep(e0, e1, x):
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


class DepthGrid:
    """Depth (``d = -y``) of the first surface hit by a ray along +Y (front) or -Y (back)."""

    def __init__(self, verts, tris, keep):
        kept = [t for t in tris if keep(verts[t[0]]) or keep(verts[t[1]]) or keep(verts[t[2]])]
        used = sorted({i for t in kept for i in t})
        remap = {old: new for new, old in enumerate(used)}
        pts = [verts[i] for i in used]
        self.empty = not kept
        if self.empty:
            return
        self.y_min = min(p.y for p in pts)
        self.y_max = max(p.y for p in pts)
        self.bvh = BVHTree.FromPolygons(pts, [[remap[i] for i in t] for t in kept], all_triangles=True)

    def depth(self, u, v, front=True):
        if front:
            hit = self.bvh.ray_cast(Vector((u, self.y_min - 1.0, v)), Vector((0.0, 1.0, 0.0)))
        else:
            hit = self.bvh.ray_cast(Vector((u, self.y_max + 1.0, v)), Vector((0.0, -1.0, 0.0)))
        return None if hit[0] is None else -hit[0].y


def _zigzag(p, start, step, start_max, prominence, stop):
    out = []
    looking_max = not start_max
    best = start
    i = start
    while 0 <= i < len(p) and (i <= stop if step > 0 else i >= stop):
        if looking_max:
            if p[i] > p[best]:
                best = i
            elif p[best] - p[i] > prominence:
                out.append((best, True))
                looking_max = False
                best = i
        elif p[i] < p[best]:
            best = i
        elif p[i] - p[best] > prominence:
            out.append((best, False))
            looking_max = True
            best = i
        i += step
    return out


class Landmarks:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def half_width(self):
        return 0.5 * abs(self.corners[1].x - self.corners[0].x)

    def seam_z(self, x):
        s = self.seam
        if x <= s[0][0]:
            return s[0][1]
        for a, b in zip(s, s[1:]):
            if x <= b[0]:
                t = (x - a[0]) / max(b[0] - a[0], 1e-9)
                return a[1] + (b[1] - a[1]) * t
        return s[-1][1]


def detect(verts, tris, head=None):
    """Mirror of ``face::detect``: raises FaceNotFound with the reason."""
    if not verts or not tris:
        raise FaceNotFound("the mesh has no triangles")
    if head is not None:
        base, top = head
        length = max((top - base).length, 1e-6)
        cx = base.x
        z_lo, z_hi = min(base.z, top.z) - 0.3 * length, max(base.z, top.z) + 0.15 * length
        half = 0.9 * length
    else:
        xs = [p.x for p in verts]
        zs_all = [p.z for p in verts]
        cx, z_lo, z_hi, half = 0.5 * (min(xs) + max(xs)), min(zs_all), max(zs_all), float("inf")

    def keep(p):
        return z_lo <= p.z <= z_hi and abs(p.x - cx) <= half

    grid = DepthGrid(verts, tris, keep)
    if grid.empty:
        raise FaceNotFound("no triangles in the head region")
    h = max(z_hi - z_lo, 1e-6)
    n = 400
    step = h / n
    zs = [z_hi - i * step for i in range(n + 1)]
    raw = [grid.depth(cx, z) for z in zs]
    found = [d for d in raw if d is not None]
    if not found:
        raise FaceNotFound("no surface on the centre line")
    floor = min(found)
    filled = [floor if d is None else d for d in raw]
    prof = [(filled[max(i - 1, 0)] + filled[i] + filled[min(i + 1, n)]) / 3.0 for i in range(n + 1)]
    lo_i = int((0.15 * h) / step)
    hi_i = min(int((z_hi - (z_lo + 0.25 * h)) / step), n)
    nose_i = None
    for i in range(lo_i, hi_i + 1):
        if raw[i] is not None and (nose_i is None or prof[i] >= prof[nose_i]):
            nose_i = i
    if nose_i is None:
        raise FaceNotFound("no nose found on the centre line")
    prominence = 0.004 * h
    down = _zigzag(prof, nose_i, 1, True, prominence, n)

    def pick(k, is_max):
        return down[k][0] if k < len(down) and down[k][1] == is_max else None

    sub_i, ul_i, lip_i, ll_i = pick(0, False), pick(1, True), pick(2, False), pick(3, True)
    if None in (sub_i, ul_i, lip_i, ll_i):
        raise FaceNotFound("no lip line under the nose")
    nose_z, lip_z = zs[nose_i], zs[lip_i]
    if not (0.04 * h <= nose_z - lip_z <= 0.35 * h):
        raise FaceNotFound("the lip line is not where a mouth would be below the nose")
    chin_i = pick(5, True)
    chin_z = zs[chin_i] if chin_i is not None else lip_z - 0.95 * (nose_z - lip_z)
    unit = max(nose_z - chin_z, 1e-5)

    def at(i):
        return Vector((cx, -prof[i], zs[i]))

    if chin_i is not None:
        chin = at(chin_i)
    else:
        d = grid.depth(cx, chin_z)
        chin = Vector((cx, -(prof[ll_i] if d is None else d), chin_z))
    delta = 0.06 * unit

    def crease(x, z):
        d, a, b = grid.depth(x, z), grid.depth(x, z + delta), grid.depth(x, z - delta)
        if d is None or a is None or b is None:
            return None
        return 0.5 * (a + b) - d

    c0 = crease(cx, lip_z) or 0.0
    if c0 <= 0.0:
        raise FaceNotFound("the lip line has no crease")

    def follow(direction):
        pts = []
        z, x = lip_z, cx
        sx = unit / 100.0
        while abs(x - cx) < 0.9 * unit:
            x += direction * sx
            best = None
            for k in range(-12, 13):
                zz = z + k * unit / 200.0
                d = grid.depth(x, zz)
                if d is not None and (best is None or d < best[1]):
                    best = (zz, d)
            if best is None:
                break
            c = crease(x, best[0])
            if c is None or c <= 0.55 * c0:
                break
            z = best[0]
            pts.append((x, z))
        reach = abs(pts[-1][0] - cx) if pts else 0.0
        return [p for p in pts if abs(p[0] - cx) <= 0.85 * reach]

    right, left = follow(-1.0), follow(1.0)
    if len(right) < 5 or len(left) < 5:
        raise FaceNotFound("the lip crease fades right away: no mouth corners")
    seam = list(reversed(right)) + [(cx, lip_z)] + left

    def corner(p):
        d = grid.depth(p[0], p[1])
        return Vector((p[0], -(prof[lip_i] if d is None else d), p[1]))

    corners = (corner(seam[0]), corner(seam[-1]))
    wr, wl = cx - seam[0][0], seam[-1][0] - cx
    symmetry = min(wr, wl) / max(wr, wl, 1e-6)
    hinge_z = nose_z - 0.08 * unit
    back = grid.depth(cx, hinge_z, front=False)
    if back is None:
        back = -prof[nose_i]
    depth = prof[nose_i] - back
    jaw_hinge = Vector((cx, -(prof[nose_i] - 0.52 * depth), hinge_z))
    up = _zigzag(prof, nose_i, -1, True, 0.5 * prominence, 0)
    nasion = brow = None
    if len(up) >= 2 and not up[0][1] and up[1][1]:
        a, b = up[0][0], up[1][0]
        if zs[a] - nose_z < 0.9 * unit and zs[b] - zs[a] < 0.5 * unit:
            nasion, brow = at(a), at(b)
    return Landmarks(
        center_x=cx, unit=unit, nose_tip=at(nose_i), subnasale=at(sub_i), upper_lip=at(ul_i),
        lip_line=at(lip_i), lower_lip=at(ll_i), chin=chin, seam=seam, corners=corners,
        jaw_hinge=jaw_hinge, nasion=nasion, brow=brow,
        confidence=min(c0 / (0.03 * unit), 1.0) * symmetry,
    )


def lower_side(verts, tris, lm):
    total = [0.0] * len(verts)
    count = [0] * len(verts)
    for t in tris:
        c = (verts[t[0]] + verts[t[1]] + verts[t[2]]) / 3.0
        s = c.z - lm.seam_z(c.x)
        for i in t:
            total[i] += s
            count[i] += 1
    return [(total[i] / count[i] if count[i] else verts[i].z - lm.seam_z(verts[i].x)) < 0.0
            for i in range(len(verts))]


def mouth_is_closed(verts, tris, lm):
    edges = {}
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(a, b), max(a, b))
            edges[key] = edges.get(key, 0) + 1
    half = lm.half_width()
    near = 0
    for (a, b), n in edges.items():
        if n != 1:
            continue
        m = (verts[a] + verts[b]) * 0.5
        if (abs(m.x - lm.center_x) < 0.8 * half and abs(m.z - lm.seam_z(m.x)) < 0.08 * lm.unit
                and -m.y > -lm.lip_line.y - 0.6 * lm.unit):
            near += 1
    return near < 4


def shape_key(name, verts, lower, part, lm, jaw_degrees=11.0):
    """Mirror of ``face::shape_key``: {vertex: world offset}, or None when not made."""
    f = lm.unit
    half = max(lm.half_width(), 1e-5)
    cx = lm.center_x
    d_lip = -lm.lip_line.y
    out = {}
    if name == "jaw_open":
        rot = Matrix.Rotation(math.radians(jaw_degrees), 3, "X")
        hinge = lm.jaw_hinge
        for i, p in enumerate(verts):
            seam = lm.seam_z(p.x)
            tag = part[i]
            if tag == 1:
                continue
            if tag == 2:
                w = 1.0
            elif tag == 3:
                w = 0.55 * smoothstep(seam + 0.055 * f, seam - 0.22 * f, p.z)
            else:
                ax = abs(p.x - cx)
                inner = 1.0 - smoothstep(0.62 * half, half + 0.03 * f, ax)
                grad = smoothstep(seam + 0.11 * f, seam - 0.27 * f, p.z)
                wv = inner + (1.0 - inner) * grad if lower[i] else (1.0 - inner) * grad
                w = (wv * smoothstep(lm.chin.z - 0.75 * f, lm.chin.z - 0.22 * f, p.z)
                     * smoothstep(-hinge.y, -hinge.y + 0.65 * f, -p.y)
                     * (1.0 - smoothstep(0.65 * f, 1.5 * f, ax)))
            if w > 0.0:
                out[i] = (hinge + rot @ (p - hinge) - p) * w
    elif name == "chin_raise":
        for i, p in enumerate(verts):
            if part[i] or not lower[i]:
                continue
            seam = lm.seam_z(p.x)
            w = ((1.0 - smoothstep(0.9 * half, 1.6 * half, abs(p.x - cx)))
                 * smoothstep(lm.chin.z - 0.45 * f, lm.chin.z - 0.1 * f, p.z)
                 * (1.0 - smoothstep(seam - 0.02 * f, seam + 0.05 * f, p.z))
                 * smoothstep(d_lip - 0.6 * f, d_lip - 0.33 * f, -p.y))
            if w > 0.0:
                out[i] = Vector((0.0, -0.02 * f, 0.045 * f)) * w
    elif name in ("brow_raise", "brow_lower"):
        if lm.nasion is None or lm.brow is None:
            return None
        nz, d_brow = lm.nasion.z, -lm.brow.y
        for i, p in enumerate(verts):
            if part[i]:
                continue
            w = (smoothstep(nz + 0.1 * f, nz + 0.3 * f, p.z)
                 * (1.0 - smoothstep(nz + 0.7 * f, nz + 1.1 * f, p.z))
                 * (1.0 - smoothstep(0.55 * f, 0.9 * f, abs(p.x - cx)))
                 * smoothstep(d_brow - 0.5 * f, d_brow - 0.25 * f, -p.y))
            if w <= 0.0:
                continue
            if name == "brow_raise":
                out[i] = Vector((0.0, 0.0, 0.06 * f)) * w
            else:
                out[i] = Vector((-0.05 * (p.x - cx), -0.01 * f, -0.04 * f)) * w
    elif name in LIP_SHAPES:
        spread, fwd, up, lo, back, lift = LIP_SHAPES[name]
        wide = 1.9 if lift > 0.0 else 1.5
        for i, p in enumerate(verts):
            if part[i]:
                continue
            x = p.x - cx
            ax = abs(x)
            w = ((1.0 - smoothstep(0.83 * half, wide * half, ax))
                 * (1.0 - smoothstep(0.135 * f, 0.32 * f, abs(p.z - lm.seam_z(p.x))))
                 * smoothstep(d_lip - 0.6 * f, d_lip - 0.33 * f, -p.y))
            if w <= 0.0:
                continue
            lens = max(0.0, 1.0 - (x / half) ** 2)
            corner = min(ax / half, 1.0) ** 2
            opening = -lo if lower[i] else up
            out[i] = Vector((
                spread * x,
                -fwd * f * max(0.0, 1.0 - ax / (1.5 * half)) + back * f * (0.5 + 0.5 * corner),
                opening * f * lens + lift * f * corner,
            )) * w
    else:
        return None
    return {i: d for i, d in out.items() if d.length_squared > 1e-14}


def fitted_bones(lm):
    """Mirror of ``face::fitted_bones``: {name: (head, tail)} in world space."""
    f, cx, half, seam = lm.unit, lm.center_x, lm.half_width(), lm.lip_line.z
    jaw_tail = Vector((cx, lm.chin.y + 0.15 * f, lm.chin.z + 0.05 * f))

    def lips(p):
        return (Vector((cx - 0.5 * half, p.y + 0.05 * f, p.z)), Vector((cx + 0.5 * half, p.y + 0.05 * f, p.z)))

    def teeth(dz):
        y = lm.lip_line.y + 0.2 * f
        return (Vector((cx - 0.35 * half, y, seam + dz * f)), Vector((cx + 0.35 * half, y, seam + dz * f)))

    nasion = lm.nasion if lm.nasion is not None else lm.nose_tip + Vector((0.0, 0.2 * f, 0.5 * f))
    nose_head = lm.nose_tip.lerp(nasion, 0.6) + Vector((0.0, 0.1 * f, 0.0))
    out = {
        "jawbone.x": (lm.jaw_hinge, jaw_tail),
        "c_jawbone.x": (lm.jaw_hinge, jaw_tail),
        "lips_top.x": lips(lm.upper_lip),
        "c_lips_top.x": lips(lm.upper_lip),
        "lips_bottom.x": lips(lm.lower_lip),
        "c_lips_bottom.x": lips(lm.lower_lip),
        "teeth_upper.x": teeth(0.05),
        "teeth_lower.x": teeth(-0.05),
        "tongue.x": (Vector((cx, lm.lip_line.y + 0.45 * f, seam - 0.08 * f)),
                     Vector((cx, lm.lip_line.y + 0.2 * f, seam - 0.05 * f))),
        "nose.x": (nose_head, lm.nose_tip + Vector((0.0, 0.05 * f, 0.0))),
    }
    return {k: v for k, v in out.items() if (v[1] - v[0]).length > 1e-6}


# --- Blender side -------------------------------------------------------------------------------

def _world_mesh(obj):
    """World positions of the base mesh (not the shape-key mix) and its triangles."""
    me = obj.data
    me.calc_loop_triangles()
    mw = obj.matrix_world
    verts = [mw @ v.co for v in me.vertices]
    tris = [tuple(t.vertices) for t in me.loop_triangles]
    return verts, tris


def _head_bone(obj):
    arm = None
    for mod in obj.modifiers:
        if mod.type == "ARMATURE" and mod.object is not None:
            arm = mod.object
            break
    if arm is None and obj.parent is not None and obj.parent.type == "ARMATURE":
        arm = obj.parent
    if arm is None:
        return None, None
    bone = arm.data.bones.get("head.x") or arm.data.bones.get("head_ref.x")
    if bone is None:
        return arm, None
    return arm, (arm.matrix_world @ bone.head_local, arm.matrix_world @ bone.tail_local)


def _parts(obj):
    attr = obj.data.attributes.get(PART_ATTR)
    if attr is None or attr.domain != "POINT":
        return [0] * len(obj.data.vertices)
    return [d.value for d in attr.data]


def _key_is_empty(kb, basis):
    return all((a.co - b.co).length_squared < 1e-14 for a, b in zip(kb.data, basis.data))


def _material(name, rgb, rough):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*rgb, 1.0)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
            bsdf.inputs["Roughness"].default_value = rough
    return mat


def open_mouth(obj, lm):
    """Cut a fused lip line open and add a mouth interior and teeth to the same mesh.

    Returns a message. Refuses when the mesh already carries sculpted shape keys (new vertices
    would not exist in them). The cut is the plane through the seam's middle height, limited to
    the lips' front faces between the corners; the interior and teeth are tagged in the
    ``arpc_face_part`` point attribute so the keys and weights can tell them apart.
    """
    me = obj.data
    if PART_ATTR in me.attributes:
        return "mouth already prepared"
    if me.shape_keys is not None:
        basis = me.shape_keys.reference_key
        if any(kb != basis and not _key_is_empty(kb, basis) for kb in me.shape_keys.key_blocks):
            return "not cut: the mesh has sculpted shape keys (cut it by hand, or remove them first)"
        obj.shape_key_clear()
    f, cx, half = lm.unit, lm.center_x, lm.half_width()
    d_lip = -lm.lip_line.y
    inner = sorted(z for x, z in lm.seam if abs(x - cx) <= 0.7 * half)
    seam_z = inner[len(inner) // 2] if inner else lm.lip_line.z
    mw = obj.matrix_world
    inv = mw.inverted()
    bm = bmesh.new()
    bm.from_mesh(me)
    part_layer = bm.verts.layers.int.new(PART_ATTR)

    def world(v):
        return mw @ v.co

    faces = []
    for face in bm.faces:
        c = mw @ face.calc_center_median()
        if abs(c.x - cx) < half and abs(c.z - seam_z) < 0.065 * f and -c.y > d_lip - 0.3 * f:
            faces.append(face)
    geom = list({e for fc in faces for e in fc.edges}) + faces + list({v for fc in faces for v in fc.verts})
    plane_co = inv @ Vector((cx, 0.0, seam_z))
    plane_no = (mw.to_3x3().transposed() @ Vector((0.0, 0.0, 1.0))).normalized()
    res = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-6, plane_co=plane_co, plane_no=plane_no)
    cut = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge) and len(e.link_faces) == 2
           and all(abs(world(v).x - cx) < half - 0.025 * f for v in e.verts)]
    bmesh.ops.split_edges(bm, edges=cut)

    slots = {m.name: i for i, m in enumerate(me.materials) if m is not None}
    for name, rgb, rough in (("arpc_mouth", (0.06, 0.012, 0.012), 0.9), ("arpc_teeth", (0.62, 0.58, 0.5), 0.45)):
        if name not in slots:
            me.materials.append(_material(name, rgb, rough))
            slots[name] = len(me.materials) - 1

    def place(loc, scale=(1.0, 1.0, 1.0)):
        return inv @ Matrix.Translation(loc) @ Matrix.Diagonal((*scale, 1.0))

    bag_center = Vector((cx, -(d_lip - 0.48 * f), seam_z - 0.054 * f))
    made = bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=1.0,
                                     matrix=place(bag_center, (1.04 * half, 0.3 * f, 0.3 * f)))
    bag = made["verts"]
    bag_faces = list({fc for v in bag for fc in v.link_faces})
    bmesh.ops.reverse_faces(bm, faces=bag_faces)   # seen from inside the head
    for fc in bag_faces:
        fc.material_index = slots["arpc_mouth"]
    for v in bag:
        v[part_layer] = 3

    def teeth(dz, height, tag):
        center = Vector((cx, -(d_lip - 0.36 * f), seam_z + dz * f))
        made = bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=0.28 * f, radius2=0.28 * f,
                                     depth=height * f, matrix=place(center))
        verts = made["verts"]
        behind = [v for v in verts if -world(v).y < -center.y + 0.054 * f]
        bmesh.ops.delete(bm, geom=behind, context="VERTS")
        kept = [v for v in verts if v.is_valid]
        for v in kept:
            v[part_layer] = tag
            for fc in v.link_faces:
                fc.material_index = slots["arpc_teeth"]
        return kept

    upper = teeth(0.012, 0.076, 1)
    lower = teeth(-0.054, 0.065, 2)
    bm.to_mesh(me)
    bm.free()
    me.update()
    _weight_mouth_parts(obj)
    return f"mouth opened: {len(cut)} lip edges cut, interior and {len(upper) + len(lower)} teeth vertices added"


def _weight_mouth_parts(obj):
    """Interior and upper teeth follow the head bone, lower teeth the jaw, when those groups exist."""
    head = obj.vertex_groups.get("head.x")
    jaw = obj.vertex_groups.get("jawbone.x") or head
    if head is None:
        return
    groups = {1: head, 2: jaw, 3: head}
    for i, tag in enumerate(_parts(obj)):
        if tag in groups:
            groups[tag].add([i], 1.0, "REPLACE")


def fill_shape_keys(obj, lm, jaw_degrees=11.0, overwrite=False):
    """Create the facial keys (Basis first) and write the generated offsets into empty ones.

    A key that already differs from Basis is kept unless ``overwrite``. Returns (filled, kept, missing).
    """
    build.ensure_facial_shape_keys(obj)
    verts, tris = _world_mesh(obj)
    part = _parts(obj)
    lower = lower_side(verts, tris, lm)
    me = obj.data
    basis = me.shape_keys.reference_key
    to_local = obj.matrix_world.inverted().to_3x3()
    filled, kept, missing = [], [], []
    for name in GENERATED_KEYS:
        offsets = shape_key(name, verts, lower, part, lm, jaw_degrees)
        if offsets is None:
            missing.append(name)
            continue
        kb = me.shape_keys.key_blocks.get(name) or obj.shape_key_add(name=name, from_mix=False)
        if not overwrite and not _key_is_empty(kb, basis):
            kept.append(name)
            continue
        for i, b in enumerate(basis.data):
            d = offsets.get(i)
            kb.data[i].co = b.co + to_local @ d if d is not None else b.co
        filled.append(name)
    missing += [k for k in EYELID_KEYS if k in me.shape_keys.key_blocks]
    return filled, kept, missing


def fit_bones(arm, lm):
    """Move the facial bones the landmarks place and remember them on the armature, so Match to Rig
    keeps them (``build.apply_face_fit``); returns their names."""
    to_arm = arm.matrix_world.inverted()
    places = {name: [list(to_arm @ h), list(to_arm @ t)] for name, (h, t) in fitted_bones(lm).items()
              if name in arm.data.bones}
    if not places:
        return []
    arm[build.FACE_FIT_PROP] = json.dumps(places)
    build.set_mode(arm, "EDIT")
    moved = build.apply_face_fit(arm)
    build.set_mode(arm, "OBJECT")
    return moved


def prepare_face(obj, open_closed_mouth=True, overwrite=False, place_bones=False, jaw_degrees=11.0,
                 min_confidence=0.5):
    """Prepare Face: detect, open a fused mouth, fill keys, optionally fit bones. Returns (changed, report lines).

    Below ``min_confidence`` (a weak or lopsided lip crease) nothing is changed: the mesh is not cut and
    no key is written, since a wrong lip line would cut the face in the wrong place.
    """
    arm, head = _head_bone(obj)
    verts, tris = _world_mesh(obj)
    try:
        lm = detect(verts, tris, head)
    except FaceNotFound as err:
        return False, [f"no face found: {err}; nothing changed"]
    report = [f"face found (confidence {lm.confidence:.2f}): lip line at z {lm.lip_line.z:.4f}, "
              f"mouth {2 * lm.half_width():.4f} wide"]
    if lm.confidence < min_confidence:
        report.append(f"confidence below {min_confidence:.2f}: nothing changed (is the face toward -Y, "
                      "with a visible line between the lips?)")
        return False, report
    if arm is not None and "jawbone.x" in arm.data.bones:
        group = obj.vertex_groups.get("jawbone.x")
        weighted = group is not None and any(
            g.group == group.index and g.weight > 0.0 for v in obj.data.vertices for g in v.groups)
        if not weighted:
            report.append("the rig's facial bones do not move this mesh (no jawbone.x weights): the mouth moves "
                          "through these shape keys, which lampiao lipsync drives; bind again to use the bones too")
    if mouth_is_closed(verts, tris, lm) and PART_ATTR not in obj.data.attributes:
        if open_closed_mouth:
            report.append(open_mouth(obj, lm))
        else:
            report.append("mouth is closed (one fused surface): jaw_open will only stretch the skin")
    filled, kept, missing = fill_shape_keys(obj, lm, jaw_degrees, overwrite)
    report.append(f"filled {len(filled)} key(s): {', '.join(filled) or 'none'}")
    if kept:
        report.append(f"kept {len(kept)} sculpted key(s): {', '.join(kept)}")
    for name in missing:
        if name in ("brow_raise", "brow_lower"):
            report.append(f"{name}: not generated (no brow ridge found)")
        else:
            report.append(f"{name}: not generated (eyelids are not detected; sculpt it)")
    if place_bones and arm is not None:
        moved = fit_bones(arm, lm)
        report.append(f"placed {len(moved)} facial bone(s) on the landmarks" if moved
                      else "no facial bones to place (run Match to Rig with facial features first)")
    obj["arpc_face_report"] = "\n".join(report)
    return True, report
