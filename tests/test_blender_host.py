# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Headless acceptance test for the Blender host binding.

Run: blender --background --factory-startup --python tests/test_blender_host.py

Builds the human preset, matches the rig, generates a watertight character
mesh from metaballs laid along the deform skeleton, heat-binds it, checks
IK/FK switching moves the deform hand, and exports lampiao_gltf GLBs (plus the
deprecated dumal_gltf alias) and a UE5 FBX, validating the results.
"""

import json
import os
import struct
import subprocess
import sys

import bpy
from mathutils import Vector

FAILURES = []
OUT_DIR = "/tmp/arpc-blender-test"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check(condition, message):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {message}")
    if not condition:
        FAILURES.append(message)


def _psk_chunks(data):
    """(id, size, count, offset) of every PSK/PSA chunk."""
    out, pos = [], 0
    while pos < len(data):
        cid = data[pos:pos + 20].split(b"\0")[0].decode()
        _flag, size, count = struct.unpack_from("<iii", data, pos + 20)
        out.append((cid, size, count, pos + 32))
        pos += 32 + size * count
    return out


def check_psk_files(psk_path, psa_path, arm):
    from mathutils import Quaternion, Vector
    data = open(psk_path, "rb").read()
    chunks = {c[0]: c for c in _psk_chunks(data)}
    check(list(chunks)[:1] == ["ACTRHEAD"] and chunks["REFSKELT"][1] == 120, "PSK chunk layout")
    check(chunks["FACE0000"][2] > 100 and chunks["RAWWEIGHTS"][2] > 100, "PSK carries the skinned mesh")
    _, _, count, off = chunks["REFSKELT"]
    names, parents, pos_w, rot_w = [], [], [], []
    for i in range(count):
        rec = off + i * 120
        names.append(data[rec:rec + 64].split(b"\0")[0].decode())
        parent = struct.unpack_from("<i", data, rec + 72)[0]
        qx, qy, qz, qw = struct.unpack_from("<4f", data, rec + 76)
        p = Vector(struct.unpack_from("<3f", data, rec + 92))
        q = Quaternion((qw, qx, qy, qz)) if i == 0 else Quaternion((qw, -qx, -qy, -qz))
        if i == 0:
            pos_w.append(p)
            rot_w.append(q)
        else:
            pos_w.append(rot_w[parent] @ p + pos_w[parent])
            rot_w.append(rot_w[parent] @ q)
        parents.append(parent)
    check("upperarm_l" in names and "pelvis" in names, "PSK uses UE5 mannequin names")
    bone = arm.data.bones.get("arm_stretch.l")
    if bone is not None and "upperarm_l" in names:
        expected = (arm.matrix_world @ bone.head_local) * 100.0
        got = pos_w[names.index("upperarm_l")]
        check((got - expected).length < 0.05, f"PSK rest chain reproduces upperarm_l head ({(got - expected).length:.4f} cm)")
    pdata = open(psa_path, "rb").read()
    pchunks = {c[0]: c for c in _psk_chunks(pdata)}
    check(pchunks["ANIMINFO"][2] == 1 and pchunks["ANIMKEYS"][2] == 10 * count,
          f"PSA has one 10-frame sequence over {count} bones")
    _, _, nkeys, koff = pchunks["ANIMKEYS"]
    first = [struct.unpack_from("<7f", pdata, koff + b * 32) for b in range(count)]
    last = [struct.unpack_from("<7f", pdata, koff + (9 * count + b) * 32) for b in range(count)]
    moved = max(max(abs(x - y) for x, y in zip(f, l)) for f, l in zip(first, last))
    check(moved > 1e-3, f"PSA keys change between frame 1 and frame 10 (max delta {moved:.4f})")
    builds = [p for p in (os.path.join(REPO_ROOT, "target", d, "arp-clone") for d in ("release", "debug"))
              if os.path.exists(p)]
    binary = max(builds, key=os.path.getmtime) if builds else None   # the freshest build
    if binary:
        for path in (psk_path, psa_path):
            res = subprocess.run([binary, "validate-psk", path], capture_output=True, text=True)
            check(res.returncode == 0, f"arp-clone validate-psk accepts {os.path.basename(path)}")


def synthetic_head(name, lip=None):
    """The Rust face test head: a 0.1 m sphere with nose, lips, lip crease, chin and brow (or plain)."""
    import math
    nt, np_ = 140, 200

    def bump(x, z, cz, sx, sz):
        return math.exp(-(x / sx) ** 2 - ((z - cz) / sz) ** 2)

    verts = []
    for i in range(nt + 1):
        th = math.pi * i / nt
        for j in range(np_):
            ph = 2 * math.pi * j / np_
            d = Vector((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)))
            r = 0.1
            if lip is not None and d.y < 0.0:
                x, z = d.x * 0.1, d.z * 0.1
                r += (-d.y) ** 2 * (0.025 * bump(x, z, 0.012, 0.010, 0.016)
                                    + 0.010 * bump(x, z, lip + 0.008, 0.022, 0.006)
                                    + 0.009 * bump(x, z, lip - 0.008, 0.020, 0.006)
                                    - 0.006 * bump(x, z, lip, 0.020, 0.0025)
                                    + 0.012 * bump(x, z, lip - 0.040, 0.020, 0.010)
                                    + 0.016 * bump(x, z, 0.046, 0.045, 0.007))
            verts.append(d * r)
    faces = []
    for i in range(nt):
        for j in range(np_):
            a, b = i * np_ + j, i * np_ + (j + 1) % np_
            c, e = (i + 1) * np_ + j, (i + 1) * np_ + (j + 1) % np_
            faces += [(a, c, b), (b, c, e)]
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _tube(x0, x1, r, rings, segs, cz=0.0, caps=False, flip=False):
    """Tube along +X (outward faces), optionally capped."""
    import math
    verts, tris = [], []
    for i in range(rings + 1):
        x = x0 + (x1 - x0) * i / rings
        for j in range(segs):
            a = 2.0 * math.pi * j / segs
            verts.append((x, r * math.cos(a), cz + r * math.sin(a)))
    for i in range(rings):
        for j in range(segs):
            a, b = i * segs + j, i * segs + (j + 1) % segs
            c, d = (i + 1) * segs + j, (i + 1) * segs + (j + 1) % segs
            tris += [(a, b, c), (b, d, c)]
    if caps:
        c0 = len(verts)
        verts += [(x0, 0.0, cz), (x1, 0.0, cz)]
        last = rings * segs
        for j in range(segs):
            a, b = j, (j + 1) % segs
            tris += [(c0, b, a), (c0 + 1, last + a, last + b)]
    if flip:
        tris = [(a, c, b) for a, b, c in tris]
    return verts, tris


def _mesh_object(name, verts, tris):
    me = bpy.data.meshes.new(name)
    me.from_pydata([Vector(v) for v in verts], [], [list(t) for t in tris])
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _arm_weight(x):
    t = min(max((x - 0.4) / 0.2, 0.0), 1.0)
    out = []
    if t < 1.0:
        out.append(("upper", 1.0 - t))
    if t > 0.0:
        out.append(("lower", t))
    return out


def check_clothing():
    """Fit Clothing Weights and Hide Body Under Clothes (clothing_ops mirrors src/clothing.rs)."""
    from arp_host import clothing_ops

    # body: an arm along X with a torso block right under it
    av, at = _tube(-1.0, 1.0, 0.05, 40, 16, caps=True)
    tv, tt = _tube(-1.0, 1.0, 0.1, 10, 16, cz=-0.17, caps=True)
    base = len(av)
    bverts = av + tv
    btris = at + [(a + base, b + base, c + base) for a, b, c in tt]
    bweights = [_arm_weight(v[0]) for v in av] + [[("torso", 1.0)] for _ in tv]
    arm_only = [_arm_weight(v[0]) for v in av]
    sv, st = _tube(0.1, 0.9, 0.065, 16, 16)
    py_w, rep = clothing_ops.transfer_weights([Vector(v) for v in bverts], btris, bweights,
                                              [Vector(v) for v in sv], st)
    torso = sum(1 for ws in py_w if any(n == "torso" and w > 0.01 for n, w in ws))
    check(torso == 0 and all(py_w), f"clothing: sleeve takes no torso weight ({rep['matched']} matched)")
    builds = [p for p in (os.path.join(REPO_ROOT, "target", d, "arp-clone") for d in ("release", "debug"))
              if os.path.exists(p)]
    binary = max(builds, key=os.path.getmtime) if builds else None
    if binary:
        path = os.path.join(OUT_DIR, "transfer.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"body": {"positions": bverts, "triangles": btris},
                       "body_weights": [[[n, w] for n, w in ws] for ws in bweights],
                       "cloth": {"positions": sv, "triangles": st}}, fh)
        res = subprocess.run([binary, "transfer-weights", path], capture_output=True, text=True)
        rust = json.loads(res.stdout)["weights"] if res.returncode == 0 else []
        worst = 1.0 if len(rust) != len(py_w) else 0.0
        for a, b in zip(py_w, rust):
            da, db = dict(a), {n: w for n, w in b}
            for n in set(da) | set(db):
                worst = max(worst, abs(da.get(n, 0.0) - db.get(n, 0.0)))
        check(worst < 1e-3, f"clothing: Python and Rust transfer agree (max {worst:.2e})")
        # a thick sleeve: the inner wall faces the arm and is filled from the outer wall
        ov, ot = _tube(0.1, 0.9, 0.07, 16, 16)
        iv, it = _tube(0.1, 0.9, 0.06, 16, 16, flip=True)
        nb = len(ov)
        cv = ov + iv
        ct = ot + [(a + nb, b + nb, c + nb) for a, b, c in it]
        for ring in (0, 16):
            for j in range(16):
                a, b = ring * 16 + j, ring * 16 + (j + 1) % 16
                ct += [(a, b + nb, b), (a, a + nb, b + nb)]
        py_thick, rep_thick = clothing_ops.transfer_weights([Vector(v) for v in av], at, arm_only,
                                                            [Vector(v) for v in cv], ct)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"body": {"positions": av, "triangles": at},
                       "body_weights": [[[n, w] for n, w in ws] for ws in arm_only],
                       "cloth": {"positions": cv, "triangles": ct}}, fh)
        res = subprocess.run([binary, "transfer-weights", path], capture_output=True, text=True)
        out = json.loads(res.stdout) if res.returncode == 0 else {}
        worst = 0.0
        for a, b in zip(py_thick, out.get("weights", [])):
            da, db = dict(a), {n: w for n, w in b}
            for n in set(da) | set(db):
                worst = max(worst, abs(da.get(n, 0.0) - db.get(n, 0.0)))
        check(rep_thick["inner"] > 0 and out.get("inner") == rep_thick["inner"] and worst < 2e-3,
              f"clothing: inner wall weighted the same in Python and Rust ({rep_thick['inner']} inner, max {worst:.2e})")
        inner_ok = all(abs(dict(py_thick[v]).get("lower", 0.0) - dict(py_thick[v + nb]).get("lower", 0.0)) < 0.05
                       for v in range(16, nb - 16))
        check(inner_ok, "clothing: the inside of a thick sleeve follows the outside")
        # a strip hanging far off the arm is filled (biharmonic) the same way in Python and Rust
        fv, ft = [], []
        for j in range(16):
            for i in range(21):
                fv.append((-0.8 + 1.6 * i / 20, -0.02 + 0.5 * j / 15, 0.055))
        for j in range(15):
            for i in range(20):
                a = j * 21 + i
                ft += [(a, a + 1, a + 22), (a, a + 22, a + 21)]
        py_strip, rep_strip = clothing_ops.transfer_weights([Vector(v) for v in av], at, arm_only,
                                                            [Vector(v) for v in fv], ft)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"body": {"positions": av, "triangles": at},
                       "body_weights": [[[n, w] for n, w in ws] for ws in arm_only],
                       "cloth": {"positions": fv, "triangles": ft}}, fh)
        res = subprocess.run([binary, "transfer-weights", path], capture_output=True, text=True)
        out = json.loads(res.stdout) if res.returncode == 0 else {}
        worst = 1.0 if len(out.get("weights", [])) != len(py_strip) else 0.0
        for a, b in zip(py_strip, out.get("weights", [])):
            da, db = dict(a), {n: w for n, w in b}
            for n in set(da) | set(db):
                worst = max(worst, abs(da.get(n, 0.0) - db.get(n, 0.0)))
        sums_ok = all(abs(sum(w for _, w in ws) - 1.0) < 1e-4 for ws in py_strip)
        check(rep_strip["filled"] > 100 and sums_ok and worst < 2e-3 and not rep_strip["warnings"],
              f"clothing: biharmonic fill of a hanging strip agrees ({rep_strip['filled']} filled, max {worst:.2e})")
        # hidden faces at rest: same set as arp-clone cull-hidden
        cov, cot = _tube(0.1, 0.9, 0.06, 32, 16, caps=True)
        py_hidden = clothing_ops.hidden_faces([Vector(v) for v in av], at, [([Vector(v) for v in cov], cot, False)])
        py_set = {t for t, h in enumerate(py_hidden) if h}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"body": {"positions": av, "triangles": at},
                       "covers": [{"positions": cov, "triangles": cot}]}, fh)
        res = subprocess.run([binary, "cull-hidden", path], capture_output=True, text=True)
        rs_set = set(json.loads(res.stdout)["hidden"]) if res.returncode == 0 else set()
        check(py_set and py_set == rs_set,
              f"clothing: Python and Rust hide the same faces ({len(py_set)} vs {len(rs_set)})")

    # in Blender: an armature, a skinned arm, a sleeve weighted only to the upper arm
    arm_data = bpy.data.armatures.new("cloth_rig")
    arm = bpy.data.objects.new("cloth_rig", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    prev = None
    for name, h, t in (("root", -1.0, 0.0), ("upper", 0.0, 0.5), ("lower", 0.5, 1.0)):
        eb = arm_data.edit_bones.new(name)
        eb.head, eb.tail = (h, 0.0, 0.0), (t, 0.0, 0.0)
        eb.parent = prev
        prev = eb
    bpy.ops.object.mode_set(mode="OBJECT")
    body = _mesh_object("cloth_body", av, at)
    for v, ws in enumerate(arm_only):
        for n, w in ws:
            (body.vertex_groups.get(n) or body.vertex_groups.new(name=n)).add([v], w, "REPLACE")
    body.modifiers.new("Armature", "ARMATURE").object = arm
    sleeve = _mesh_object("cloth_sleeve", *_tube(0.1, 0.9, 0.06, 32, 16, caps=True))
    sleeve.data.materials.append(bpy.data.materials.new("cloth_plain"))  # a default material is opaque
    # strap mode: the weights blend the chain's ends by position along it
    strap = _mesh_object("cloth_strap", *_tube(0.0, 1.0, 0.06, 10, 8))
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    strap.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    op_result = bpy.ops.arpc.fit_clothing_weights(strap_bones="upper, lower")
    gu, gl = strap.vertex_groups.get("upper"), strap.vertex_groups.get("lower")
    strap_ok = op_result == {"FINISHED"} and gu is not None and gl is not None
    for v in strap.data.vertices if strap_ok else []:
        want = min(max(v.co.x / 0.5, 0.0), 1.0)
        got = {strap.vertex_groups[g.group].name: g.weight for g in v.groups}
        strap_ok &= abs(got.get("lower", 0.0) - want) < 1e-4 and abs(got.get("upper", 0.0) - (1 - want)) < 1e-4
    check(strap_ok, "clothing: Strap Bones blends the first and last bone")
    bpy.data.objects.remove(strap)
    lines = clothing_ops.fit_clothing_weights(body, [sleeve])
    lower = sleeve.vertex_groups.get("lower")
    check(lower is not None and any(m.type == "ARMATURE" and m.object is arm for m in sleeve.modifiers),
          f"clothing: Fit Clothing Weights skins the sleeve ({lines[0]})")
    lines = clothing_ops.hide_body_under_clothes(body, [sleeve], test_poses=False)
    vg = body.vertex_groups.get(clothing_ops.HIDDEN_GROUP)
    masked_rest = sum(1 for v in body.data.vertices if any(g.group == vg.index for g in v.groups)) if vg else 0
    mod = body.modifiers.get(clothing_ops.MASK_NAME)
    check(masked_rest > 0 and mod is not None and mod.invert_vertex_group,
          f"clothing: body under the sleeve masked ({lines[-1]})")
    glass = bpy.data.materials.new("cloth_glass")
    if hasattr(glass, "surface_render_method"):
        glass.surface_render_method = "BLENDED"
    else:
        glass.blend_method = "BLEND"
    sleeve.data.materials[0] = glass
    try:
        clothing_ops.hide_body_under_clothes(body, [sleeve], test_poses=False)
        see_through_refused = False
    except ValueError:
        see_through_refused = True
    check(see_through_refused, "clothing: a see-through garment hides nothing")
    sleeve.data.materials[0] = bpy.data.materials["cloth_plain"]
    # a rigid cuff on the forearm: bending the elbow exposes skin near it, so fewer faces stay hidden
    for g in list(sleeve.vertex_groups):
        sleeve.vertex_groups.remove(g)
    sleeve.vertex_groups.new(name="lower").add(list(range(len(sleeve.data.vertices))), 1.0, "REPLACE")
    lines = clothing_ops.hide_body_under_clothes(body, [sleeve], test_poses=True)
    masked_posed = sum(1 for v in body.data.vertices if any(g.group == vg.index for g in v.groups))
    check(0 < masked_posed < masked_rest and "in 5 poses" in lines[-1],
          f"clothing: faces exposed by a bend stay visible ({masked_posed} < {masked_rest}; {lines[-1]})")
    if binary:
        # the posed cull agrees with arp-clone cull-hidden (same linear blend, same poses)
        path = os.path.join(OUT_DIR, "cull_posed.json")
        sv, st = _tube(0.1, 0.9, 0.06, 32, 16, caps=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"body": {"positions": av, "triangles": at},
                       "body_weights": [[[n, w] for n, w in ws] for ws in arm_only],
                       "covers": [{"positions": sv, "triangles": st, "double_sided": True,
                                   "weights": [[["lower", 1.0]] for _ in sv]}],
                       "bones": [{"name": "root", "head": [-1, 0, 0], "tail": [0, 0, 0]},
                                 {"name": "upper", "parent": "root", "head": [0, 0, 0], "tail": [0.5, 0, 0]},
                                 {"name": "lower", "parent": "upper", "head": [0.5, 0, 0], "tail": [1, 0, 0]}]}, fh)
        res = subprocess.run([binary, "cull-hidden", path], capture_output=True, text=True)
        rust = json.loads(res.stdout) if res.returncode == 0 else {}
        py_count = int(lines[-1].split(": ", 1)[1].split(" of ")[0])
        check(rust.get("hidden_count") == py_count,
              f"clothing: posed cull agrees with arp-clone ({py_count} vs {rust.get('hidden_count')})")
    for obj in (sleeve, body, arm):
        bpy.data.objects.remove(obj, do_unlink=True)


def check_prepare_face(character, arm):
    """Prepare Face (face_ops mirrors src/face.rs): finds, opens and fills; faceless meshes are left alone."""
    from arp_host import face_ops

    # the skinned test character is a metaball blob: no face, with or without its head bone, nothing changes
    n_char = len(character.data.vertices)
    found, report = face_ops.prepare_face(character, place_bones=True)
    check(not found and len(character.data.vertices) == n_char and face_ops.PART_ATTR not in character.data.attributes,
          f"face: faceless character left alone ({report[0]})")
    check(face_ops._head_bone(character)[1] is not None, "face: the character's head bone is used to limit the search")
    # a weak lip line (here: an impossible confidence bar) changes nothing
    shy = synthetic_head("shy_test", lip=-0.030)
    found, report = face_ops.prepare_face(shy, min_confidence=2.0)
    check(not found and shy.data.shape_keys is None and face_ops.PART_ATTR not in shy.data.attributes,
          f"face: low confidence cuts nothing ({report[-1]})")
    bpy.data.objects.remove(shy, do_unlink=True)

    head = synthetic_head("face_test", lip=-0.030)
    verts, tris = face_ops._world_mesh(head)
    lm = face_ops.detect(verts, tris)
    check(abs(lm.lip_line.z + 0.030) < 0.003, f"face: lip line found at z {lm.lip_line.z:.4f}")
    builds = [p for p in (os.path.join(REPO_ROOT, "target", d, "arp-clone") for d in ("release", "debug"))
              if os.path.exists(p)]
    if builds:
        mesh_path = os.path.join(OUT_DIR, "face_mesh.json")
        with open(mesh_path, "w", encoding="utf-8") as fh:
            json.dump({"vertices": [list(v) for v in verts], "triangles": [list(t) for t in tris],
                       "keys": ["jaw_open", "viseme_ou", "brow_raise"]}, fh)
        res = subprocess.run([max(builds, key=os.path.getmtime), "face-shapes", mesh_path],
                             capture_output=True, text=True)
        rust = json.loads(res.stdout)["landmarks"] if res.returncode == 0 else {}
        same = (abs(rust.get("lip_line", [0, 0, 9])[2] - lm.lip_line.z) < 1e-3
                and abs(rust.get("half_width", 9) - lm.half_width()) < 2e-3
                and abs(rust.get("jaw_hinge", [0, 9, 0])[1] - lm.jaw_hinge.y) < 1e-3)
        check(same, f"face: the Python mirror matches arp-clone face-shapes ({rust.get('half_width')} vs {lm.half_width():.4f})")
        # and the generated offsets agree too (the constants are duplicated in face_ops.py)
        rust_keys = json.loads(res.stdout).get("keys", {}) if res.returncode == 0 else {}
        part = [0] * len(verts)
        lower = face_ops.lower_side(verts, tris, lm)
        worst = 0.0
        for name in ("jaw_open", "viseme_ou", "brow_raise"):
            py = face_ops.shape_key(name, verts, lower, part, lm)
            rs = {int(e[0]): Vector(e[1:]) for e in rust_keys.get(name, [])}
            for i in set(py) | set(rs):
                worst = max(worst, (py.get(i, Vector()) - rs.get(i, Vector())).length)
        check(rust_keys and worst < 1e-4, f"face: Python and Rust key offsets agree (max {worst:.2e} m)")
    found, report = face_ops.prepare_face(head)
    check(found and any("mouth opened" in line for line in report), f"face: closed mouth opened ({report[:2]})")
    check(face_ops.PART_ATTR in head.data.attributes, "face: interior and teeth are tagged")
    keys = head.data.shape_keys.key_blocks
    filled = [k for k in face_ops.GENERATED_KEYS if k in keys
              and any((a.co - b.co).length > 1e-6 for a, b in zip(keys[k].data, keys["Basis"].data))]
    check(len(filled) == len(face_ops.GENERATED_KEYS), f"face: all generated keys filled ({filled})")
    chin = min(range(len(keys["Basis"].data)), key=lambda i: (keys["Basis"].data[i].co - lm.chin).length)
    check(keys["jaw_open"].data[chin].co.z < keys["Basis"].data[chin].co.z - 0.002, "face: jaw_open lowers the chin")
    check(any("blink_l" in line and "eyelids" in line for line in report), "face: blinks reported as not generated")
    # a sculpted key is kept on a second run, and the mouth is not cut twice
    keys["viseme_aa"].data[0].co.x += 0.01
    n_verts = len(head.data.vertices)
    _, report2 = face_ops.prepare_face(head)
    check(any("kept" in line and "viseme_aa" in line for line in report2), "face: sculpted key kept")
    check(len(head.data.vertices) == n_verts, "face: second run does not cut again")
    plain = synthetic_head("plain_test")
    found, report = face_ops.prepare_face(plain)
    check(not found and plain.data.shape_keys is None, f"face: plain sphere has no face ({report[0]})")
    for obj in (head, plain):
        bpy.data.objects.remove(obj, do_unlink=True)

    # a skinned head on a rig: the head bone limits the search, new parts get weights, bones are fitted
    # and the fit survives Match to Rig
    from arp_host import build
    rig = build.create_reference_armature("human", "facefit")
    build.match_to_rig(rig)
    hb = rig.data.bones["head.x"]
    head_base, head_top = rig.matrix_world @ hb.head_local, rig.matrix_world @ hb.tail_local
    skinned = synthetic_head("skinned_test", lip=-0.030)
    skinned.location = (head_base + head_top) * 0.5
    bpy.context.view_layer.update()
    for name in ("head.x", "jawbone.x"):
        skinned.vertex_groups.new(name=name)
    skinned.vertex_groups["head.x"].add(list(range(len(skinned.data.vertices))), 1.0, "REPLACE")
    skinned.modifiers.new("Armature", "ARMATURE").object = rig
    check(face_ops._head_bone(skinned)[1] is not None, "face: head bone read from the Armature modifier")
    found, report = face_ops.prepare_face(skinned, place_bones=True)
    check(found and any("placed" in line for line in report), f"face: bones placed on a rig ({report[-1]})")
    check(any("no jawbone.x weights" in line for line in report), "face: unweighted jaw reported")
    verts, tris = face_ops._world_mesh(skinned)
    parts = face_ops._parts(skinned)
    jaw_group = skinned.vertex_groups["jawbone.x"].index
    lower_teeth = [i for i, t in enumerate(parts) if t == 2]
    check(lower_teeth and all(any(g.group == jaw_group and g.weight > 0.99 for g in skinned.data.vertices[i].groups)
                              for i in lower_teeth), "face: lower teeth weighted to jawbone.x")
    lm = face_ops.detect(*face_ops._world_mesh(skinned), (head_base, head_top))
    jaw_head = rig.matrix_world @ rig.data.bones["jawbone.x"].head_local
    check((jaw_head - lm.jaw_hinge).length < 0.01, f"face: jawbone.x on the found hinge ({(jaw_head - lm.jaw_hinge).length:.4f} m)")
    build.match_to_rig(rig)
    again = rig.matrix_world @ rig.data.bones["jawbone.x"].head_local
    check((again - jaw_head).length < 1e-5, "face: the fitted jaw survives Match to Rig")
    for obj in (skinned, rig):
        bpy.data.objects.remove(obj, do_unlink=True)


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(repo_root, "blender"))
    os.makedirs(OUT_DIR, exist_ok=True)

    import arp_host
    from arp_host import build, export_ops, skin_ops

    arp_host.register()

    # Clean factory scene leftovers.
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    # --- Reference armature + Match to Rig ---------------------------------
    arm = build.create_reference_armature("human", "character1")
    check(arm is not None, "reference armature created")
    ref_count = sum(1 for b in arm.data.bones if build.is_ref_name(b.name))
    check(ref_count >= 50, f"reference bones present ({ref_count} >= 50)")
    ref_col = arm.data.collections.get("Reference")
    check(ref_col is not None and not ref_col.is_visible, "Reference collection hidden by default")

    build.match_to_rig(arm)
    bone_names = set(arm.data.bones.keys())
    for expected in ("arm_stretch.l", "forearm_twist.l", "thigh_stretch.r", "hand.l",
                     "c_hand_ik.l", "c_foot_roll_cursor.l", "c_root_master.x"):
        check(expected in bone_names, f"bone '{expected}' exists after Match to Rig")
    check(arm.data.bones["arm_stretch.l"].use_deform, "arm_stretch.l is a deform bone")
    check(not arm.data.bones["c_hand_ik.l"].use_deform, "c_hand_ik.l is not deforming")
    for col_name in ("Main", "Secondary", "Deform", "Reference"):
        check(col_name in arm.data.collections, f"collection '{col_name}' exists")
    check(not arm.data.collections["Deform"].is_visible, "Deform collection hidden")
    check(not arm.data.collections["Reference"].is_visible, "Reference collection hidden after match")

    hand_pb = arm.pose.bones["hand.l"]
    copy_cons = [c for c in hand_pb.constraints if c.type == "COPY_TRANSFORMS"]
    check(len(copy_cons) >= 2, f"hand.l has FK+IK Copy Transforms ({len(copy_cons)} >= 2)")
    forearm_ik = arm.pose.bones["c_forearm_ik.l"]
    ik_cons = [c for c in forearm_ik.constraints if c.type == "IK"]
    check(len(ik_cons) == 1 and ik_cons[0].subtarget == "mch_hand_soft.l",
          "IK constraint on c_forearm_ik.l targeting soft hand bone")
    check("arp_ik_fk" in arm.pose.bones["c_arm_ik.l"], "IK/FK switch property exists")
    driver_paths = []
    if arm.animation_data:
        driver_paths = [d.data_path for d in arm.animation_data.drivers]
    has_driver = any('ARP_' in p and 'influence' in p for p in driver_paths)
    check(has_driver, f"IK/FK switch drivers present on Copy Transforms ({len(driver_paths)} drivers)")

    # --- IK/FK switching actually moves the deform bone --------------------
    def hand_pos():
        bpy.context.view_layer.update()
        return arm.pose.bones["hand.l"].matrix.to_translation().copy()

    rest = hand_pos()
    arm.pose.bones["c_hand_fk.l"].location = Vector((0.25, 0.0, 0.0))
    fk_pos = hand_pos()
    check((fk_pos - rest).length > 0.05, f"FK moves deform hand ({(fk_pos-rest).length:.3f} m)")
    arm.pose.bones["c_hand_fk.l"].location = Vector((0.0, 0.0, 0.0))

    arm.pose.bones["c_arm_ik.l"]["arp_ik_fk"] = 1.0
    arm.pose.bones["c_hand_ik.l"].location = Vector((0.25, 0.0, 0.0))
    ik_pos = hand_pos()
    check((ik_pos - rest).length > 0.05, f"IK moves deform hand ({(ik_pos-rest).length:.3f} m)")
    arm.pose.bones["c_hand_ik.l"].location = Vector((0.0, 0.0, 0.0))
    arm.pose.bones["c_arm_ik.l"]["arp_ik_fk"] = 0.0
    bpy.context.view_layer.update()

    # --- Watertight character from metaballs along the deform skeleton -----
    skeleton = build.load_skeleton("human")
    bpy.ops.object.metaball_add(type="BALL", location=(0.0, 0.0, 0.0))
    meta_obj = bpy.context.active_object
    meta_obj.name = "character1_meta"
    meta = meta_obj.data
    meta.resolution = 0.05
    try:
        meta.render_resolution = 0.05
    except Exception:
        pass

    def radius_for(name):
        if name.startswith(("thumb", "index", "middle", "ring", "pinky")):
            return 0.030
        if name.startswith("spine") or name == "root.x":
            return 0.175
        if name == "head.x":
            return 0.125
        if name.startswith(("arm", "forearm", "shoulder")):
            return 0.075
        if name.startswith(("thigh", "leg")):
            return 0.095
        if name.startswith("hand"):
            return 0.060
        if name.startswith("foot") or name.startswith("toes"):
            return 0.055
        return 0.080

    first = True
    for entry in skeleton["deform"]:
        head = Vector(entry["head"])
        tail = Vector(entry["tail"])
        for step in range(5):
            point = head.lerp(tail, step / 4.0)
            if first:
                element = meta.elements[0]
                first = False
            else:
                element = meta.elements.new()
            element.co = point
            element.radius = radius_for(entry["name"])
            element.stiffness = 2.0
    bpy.context.view_layer.objects.active = meta_obj
    bpy.ops.object.convert(target="MESH")
    mesh_obj = bpy.context.active_object
    mesh_obj.name = "character1_mesh"
    check(mesh_obj.type == "MESH" and len(mesh_obj.data.vertices) > 100,
          f"metaball character converted to mesh ({len(mesh_obj.data.vertices)} verts)")

    # --- Heat bind + weight finalization ------------------------------------
    try:
        skin_ops.bind_heat(arm, [mesh_obj])
        skin_ops.bind_heat.__wrapped__ if hasattr(skin_ops.bind_heat, "__wrapped__") else None
    except Exception as exc:
        check(False, f"heat binding raised: {exc}")
    skin_ops.post_process_weights([mesh_obj], max_influences=4)
    deform_names = {b.name for b in arm.data.bones if b.use_deform}
    group_names = [g.name for g in mesh_obj.vertex_groups]
    weighted = set()
    max_per_vertex = 0
    for vertex in mesh_obj.data.vertices:
        active = [g for g in vertex.groups if g.weight > 0.01]
        max_per_vertex = max(max_per_vertex, len(active))
        for g in active:
            weighted.add(group_names[g.group])
    skinned = weighted & deform_names
    check(len(skinned) >= 10, f"vertices weighted to {len(skinned)} deform bones (>= 10)")
    check(max_per_vertex <= 4, f"max influences per vertex <= 4 ({max_per_vertex})")

    # Distances below 1 are deliberately different from the nearest vertex index.
    def point_mesh(name, xs):
        data = bpy.data.meshes.new(name)
        data.from_pydata([(x, 0, 0) for x in xs], [], [])
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    source = point_mesh("weight_source", [0, 1])
    target = point_mesh("weight_target", [0.98, 0.01])
    try:
        left, right = sorted(deform_names)[:2]
        source.vertex_groups.new(name=left).add([0], 0.0002, "REPLACE")
        source.vertex_groups.new(name=right).add([1], 0.6, "REPLACE")
        mask = target.vertex_groups.new(name="paint_mask")
        mask.add([0, 1], 0.95, "REPLACE")
        skin_ops.transfer_weights_nearest(source, target, arm=arm)
        skin_ops.post_process_weights([target], max_influences=1, arm=arm)
        check(target.vertex_groups[right].weight(0) == 1.0 and target.vertex_groups[left].weight(1) == 1.0,
              "nearest transfer follows source indices and normalizes tiny weights")
        check(all(abs(mask.weight(i) - 0.95) < 1e-6 for i in (0, 1)),
              "custom paint masks survive transfer and do not consume a bone influence")
    finally:
        for obj in (source, target):
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(data)

    # --- Exports --------------------------------------------------------------
    for profile, filename, magic in (
        # Deprecated alias (DuMalEngine is discontinued): still resolves to lampiao_gltf.
        ("dumal_gltf", "character1_alias.glb", b"glTF"),
        ("lampiao_gltf", "character1_lampiao.glb", b"glTF"),
    ):
        path = os.path.join(OUT_DIR, filename)
        try:
            export_ops.export_character(arm, [mesh_obj], profile, "UNIVERSAL", path)
        except Exception as exc:
            check(False, f"{profile} export raised: {exc}")
            continue
        exists = os.path.exists(path) and os.path.getsize(path) > 1000
        check(exists, f"{profile} GLB written ({os.path.getsize(path) if exists else 0} bytes)")
        if exists:
            data = open(path, "rb").read()
            check(data[:4] == magic, f"{profile} GLB magic header")
            json_len = struct.unpack_from("<I", data, 12)[0]
            doc = json.loads(data[20:20 + json_len])
            node_names = [n.get("name") for n in doc.get("nodes", [])]
            check("arm_stretch.l" in node_names, f"{profile} GLB contains arm_stretch.l node")
            check("c_hand_ik.l" not in node_names, f"{profile} GLB exports deform bones only")

    ue_path = os.path.join(OUT_DIR, "character1_ue.fbx")
    try:
        export_ops.export_character(arm, [mesh_obj], "ue5_mannequin", "HUMANOID", ue_path)
        fbx_ok = os.path.exists(ue_path) and open(ue_path, "rb").read(21) == b"Kaydara FBX Binary  \x00"
        check(fbx_ok, "ue5_mannequin FBX written with binary header")
    except Exception as exc:
        check(False, f"ue5 FBX export raised: {exc}")

    # --- Phase 2 systems ------------------------------------------------------
    def mat_diff(a, b):
        return sum(abs(a[r][c] - b[r][c]) for r in range(4) for c in range(4))

    # Bendy bones.
    bendy_count = build.apply_bendy(arm)
    check(bendy_count > 0, f"apply_bendy set segments on {bendy_count} bones")
    check(arm.data.bones["spine_01.x"].bbone_segments == 8, "spine_01.x has 8 bendy segments")

    # Additive control adds motion on top of the base pose.
    check("c_spine_01_add.x" in arm.data.bones, "additive spine control exists")
    bpy.context.view_layer.update()
    spine_before = arm.pose.bones["spine_01.x"].matrix.copy()
    arm.pose.bones["c_spine_01_add.x"].rotation_euler.z = 0.35
    bpy.context.view_layer.update()
    spine_after = arm.pose.bones["spine_01.x"].matrix.copy()
    check(mat_diff(spine_before, spine_after) > 0.001, "additive control bends the deform spine")
    arm.pose.bones["c_spine_01_add.x"].rotation_euler.z = 0.0
    bpy.context.view_layer.update()

    # Kilt bones with Limit Distance to their leg.
    check("kilt_01.l" in arm.data.bones and arm.data.bones["kilt_01.l"].use_deform,
          "kilt bone exists as deform bone")
    kilt_cons = [c for c in arm.pose.bones["kilt_01.l"].constraints if c.type == "LIMIT_DISTANCE"]
    check(len(kilt_cons) == 1 and kilt_cons[0].subtarget == "thigh_stretch.l",
          "kilt_01.l limited to thigh_stretch.l")

    # Foot roll moves the deform foot.
    bpy.context.view_layer.update()
    foot_before = arm.pose.bones["foot.l"].matrix.copy()
    build.apply_foot_roll(arm, "l", heel_roll=0.3)
    foot_after = arm.pose.bones["foot.l"].matrix.copy()
    check(mat_diff(foot_before, foot_after) > 0.001, "foot roll moves the deform foot")
    arm.pose.bones["c_foot_01.l"].rotation_euler = (0.0, 0.0, 0.0)
    arm.pose.bones["c_foot_fk.l"].rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    # Soft IK pulls an over-extended target back.
    arm.pose.bones["c_arm_ik.l"]["arp_ik_fk"] = 1.0
    arm.pose.bones["c_hand_ik.l"].location = Vector((1.2, 0.0, 0.0))
    bpy.context.view_layer.update()
    root_pos = arm.pose.bones["c_arm_ik.l"].matrix.to_translation()
    before_dist = (arm.pose.bones["c_hand_ik.l"].matrix.to_translation() - root_pos).length
    max_len = arm.data.bones["c_arm_ik.l"].length + arm.data.bones["c_forearm_ik.l"].length
    adjusted_count = build.apply_soft_ik(arm, 0.3)
    after_dist = (arm.pose.bones["c_hand_ik.l"].matrix.to_translation() - root_pos).length
    allowed = build.soft_ik_distance(before_dist, max_len, 0.3)
    check(adjusted_count >= 1 and after_dist < before_dist - 0.01,
          f"soft IK pulled hand target back ({before_dist:.2f} -> {after_dist:.2f} m)")
    check(after_dist <= allowed + 0.03, f"soft IK respects limit ({after_dist:.2f} <= {allowed:.2f})")
    arm.pose.bones["c_hand_ik.l"].location = Vector((0.0, 0.0, 0.0))
    arm.pose.bones["c_arm_ik.l"]["arp_ik_fk"] = 0.0
    # apply_soft_ik posed targets via matrix assignment; fully clear basis.
    for target_name in ("c_hand_ik.l", "c_hand_ik.r", "c_foot_ik.l", "c_foot_ik.r"):
        pb_target = arm.pose.bones[target_name]
        pb_target.location = Vector((0.0, 0.0, 0.0))
        pb_target.rotation_euler = (0.0, 0.0, 0.0)
        pb_target.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    # Live driver Soft IK: raw target beyond reach, mch bone stays in limits.
    arm.pose.bones["c_arm_ik.l"]["arp_ik_fk"] = 1.0
    arm.pose.bones["c_hand_ik.l"]["arp_soft_ik"] = 0.3
    arm.pose.bones["c_hand_ik.l"].location = Vector((1.2, 0.0, 0.0))
    bpy.context.view_layer.update()
    root_pos = arm.pose.bones["c_arm_ik.l"].matrix.to_translation()
    raw_dist = (arm.pose.bones["c_hand_ik.l"].matrix.to_translation() - root_pos).length
    mch_dist = (arm.pose.bones["mch_hand_soft.l"].matrix.to_translation() - root_pos).length
    allowed_live = build.soft_ik_distance(raw_dist, max_len, 0.3)
    check(mch_dist <= allowed_live + 0.03 and mch_dist < raw_dist - 0.05,
          f"live soft IK limits mch bone ({mch_dist:.2f} <= {allowed_live:.2f} < raw {raw_dist:.2f})")
    # Stretch driver scales the IK chain under over-extension.
    arm.pose.bones["c_hand_ik.l"]["arp_soft_ik"] = 0.0
    arm.pose.bones["c_arm_stretch.l"]["arp_stretch_amount"] = 1.0
    arm.update_tag()  # custom-prop writes need an explicit tag in background mode
    bpy.context.view_layer.update()
    evaluated = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    stretch_scale = evaluated.pose.bones["c_arm_ik.l"].scale.y
    check(stretch_scale > 1.05, f"stretch driver scales IK chain (scale.y={stretch_scale:.2f})")
    arm.pose.bones["c_hand_ik.l"].location = Vector((0.0, 0.0, 0.0))
    arm.pose.bones["c_arm_stretch.l"]["arp_stretch_amount"] = 0.0
    arm.pose.bones["c_arm_ik.l"]["arp_ik_fk"] = 0.0
    bpy.context.view_layer.update()

    # Facial shape keys + picker layout (incl. user override).
    created_keys = build.ensure_facial_shape_keys(mesh_obj)
    check("blink_l" in created_keys
          and "blink_l" in mesh_obj.data.shape_keys.key_blocks,
          "facial shape keys created (blink_l)")
    # A key the mesh already plays (an imported blink at weight 1) must not leak into new, empty keys.
    from arp_host import face_ops
    probe = bpy.data.objects.new("key_probe", mesh_obj.data.copy())
    bpy.context.collection.objects.link(probe)
    if probe.data.shape_keys is None or "own_blink" not in probe.data.shape_keys.key_blocks:
        probe.shape_key_add(name="Basis", from_mix=False)
        own = probe.shape_key_add(name="own_blink", from_mix=False)
        for point in own.data:
            point.co.z += 0.05
        own.value = 1.0
    for kb in list(probe.data.shape_keys.key_blocks)[1:]:
        if kb.name != "own_blink":
            probe.shape_key_remove(kb)
    build.ensure_facial_shape_keys(probe)
    leaked = [kb.name for kb in probe.data.shape_keys.key_blocks
              if kb.name not in ("Basis", "own_blink")
              and not face_ops._key_is_empty(kb, probe.data.shape_keys.reference_key)]
    check(not leaked, f"new facial keys start at Basis, not the active mix (leaked: {leaked[:3]})")
    bpy.data.objects.remove(probe, do_unlink=True)
    groups = build.load_picker_layout(arm)
    arm_group = next((g for g in groups if g["name"] == "Arm L"), None)
    check(arm_group is not None and any(b["bone"] == "c_hand_ik.l" for b in arm_group["buttons"]),
          "picker layout has Arm L group with c_hand_ik.l")
    override_path = os.path.join(OUT_DIR, "picker_override.json")
    with open(override_path, "w", encoding="utf-8") as fh:
        json.dump([{"name": "Custom", "buttons": [{"label": "Hand", "bone": "c_hand_ik.l"}]}], fh)
    override_groups = build.load_picker_layout(arm, override_path)
    check(override_groups and override_groups[0]["name"] == "Custom",
          "picker user-layout override loads")

    check_prepare_face(mesh_obj, arm)
    check_clothing()

    # Spline IK on the bird neck.
    bird_arm = build.create_reference_armature("bird", "bird1")
    build.match_to_rig(bird_arm)
    curve_obj = bpy.data.objects.get("bird1_neck_01_curve")
    check(curve_obj is not None and curve_obj.type == "CURVE", "bird spline curve object created")
    spline_cons = [c for c in bird_arm.pose.bones["neck_01.x"].constraints if c.type == "SPLINE_IK"]
    check(len(spline_cons) == 1 and spline_cons[0].chain_count == 3,
          "neck_01.x has SPLINE_IK constraint (chain 3)")
    for obj in (curve_obj, bird_arm):
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)

    # Breast deform bones.
    check("breast.l" in arm.data.bones and arm.data.bones["breast.l"].use_deform,
          "breast.l deform bone exists")
    check(arm.data.bones["breast.l"].parent.name.startswith("spine_"),
          "breast.l parented to top spine bone")

    # Smart host subset: frame, turn, markers, mirror, Go solver, fingers.
    build.frame_selected_front([mesh_obj])
    check(mesh_obj.select_get(), "smart frame-selected selects the mesh")
    rot_before = arm.rotation_euler.z
    build.turn_armature(arm, 1)
    check(abs(arm.rotation_euler.z - rot_before - 1.5708) < 0.01, "smart turn rotates 90 degrees")
    arm.rotation_euler.z = rot_before
    bpy.context.view_layer.update()
    marker = build.add_marker(arm, "elbow.l", Vector((0.5, 0.0, 1.05)))
    check(marker is not None and marker.get("arp_joint") == "elbow.l", "smart marker placed")
    mirrored = build.mirror_markers(arm)
    check(any(m.get("arp_joint") == "elbow.r" for m in mirrored), "smart markers mirrored to .r")
    right = next(m for m in mirrored if m["arp_joint"] == "elbow.r")
    right["arp_locked"] = True
    original = right.location.copy()
    marker.location.y += 0.1
    build.mirror_markers(arm)
    check((right.location - original).length < 1e-6, "mirroring preserves locked markers")
    marker.location.y -= 0.1
    right["arp_locked"] = False
    tail_before = arm.data.bones["arm_ref.l"].tail_local.copy()
    build.solve_from_markers(arm)
    tail_after = arm.data.bones["arm_ref.l"].tail_local.copy()
    check((tail_after - tail_before).length > 0.01, "smart Go! moves elbow reference toward marker")
    fingers_found = build.detect_fingers_on_mesh(arm, mesh_obj)
    check(fingers_found >= 1, f"smart voxel fingers found components ({fingers_found})")

    # Extended skinning: split parts, scale fix, optimize, refinements.
    try:
        skin_ops.bind_heat_extended(arm, [mesh_obj], split_parts=True)
        check(mesh_obj.name in bpy.data.objects, "split-parts bind keeps a joined mesh")
        skin_ops.bind_heat_extended(arm, [mesh_obj], scale_fix=True)
        skin_ops.bind_heat_extended(arm, [mesh_obj], optimize_high_res=True, optimize_threshold=100)
        skin_ops.refine_head_weights(arm, [mesh_obj])
        skin_ops.improve_hips_weights(arm, [mesh_obj])
        skin_ops.improve_heel_weights(arm, [mesh_obj])
        skin_ops.post_process_weights([mesh_obj], max_influences=4)
        check(True, "extended skinning (split/scale/optimize/refine) ran without error")
    except Exception as exc:
        check(False, f"extended skinning raised: {exc}")

    # Spine-count variant (5 segments) through the binding.
    try:
        arm5 = build.create_reference_armature("human", "spineref", spine_count=5)
        check("spine_05_ref.x" in arm5.data.bones, "spine5 reference spine_05_ref.x exists")
        build.match_to_rig(arm5)
        check("spine_05.x" in arm5.data.bones and "c_spine_05.x" in arm5.pose.bones,
              "spine5 deform + control derived")
        bpy.data.objects.remove(arm5, do_unlink=True)
    except Exception as exc:
        check(False, f"spine5 variant raised: {exc}")

    # Wing fold on a bird rig.
    try:
        bird2 = build.create_reference_armature("bird", "bird2")
        build.match_to_rig(bird2)
        bpy.context.view_layer.update()
        wing_before = bird2.pose.bones["wing_forearm.l"].matrix.copy()
        build.apply_wing_fold(bird2, "l", 0.5)
        wing_after = bird2.pose.bones["wing_forearm.l"].matrix.copy()
        check(mat_diff(wing_before, wing_after) > 0.001, "wing fold moves wing forearm")
        wing_drivers = bird2.animation_data.drivers if bird2.animation_data else []
        check(any("c_wing_forearm.l" in fc.data_path for fc in wing_drivers),
              "wing fold is driver-based (arp_wing_fold prop)")
        for obj_name in ("bird2_neck_01_curve", "bird2"):
            obj = bpy.data.objects.get(obj_name)
            if obj is not None:
                bpy.data.objects.remove(obj, do_unlink=True)
    except Exception as exc:
        check(False, f"wing fold test raised: {exc}")

    # Check/Fix rig.
    head_pb = arm.pose.bones["head.x"]
    bogus_name = "ARP_BOGUS_TEST"
    bogus = head_pb.constraints.new("COPY_TRANSFORMS")
    bogus.name = bogus_name
    bogus.target = arm
    bogus.subtarget = "no_such_bone"
    issues = build.check_rig(arm)
    check(any("no_such_bone" in issue for issue in issues), "check_rig finds missing-bone constraint")
    removed = build.fix_rig(arm)
    check(removed >= 1 and bogus_name not in [c.name for c in head_pb.constraints],
          "fix_rig removes broken constraint")

    # Breast controls, bendy tangent handles, auto-eyelids, blink, correctives.
    check("c_breast.l" in arm.pose.bones, "breast control exists")
    breast_cons = [c for c in arm.pose.bones["breast.l"].constraints if c.type == "COPY_TRANSFORMS"]
    check(len(breast_cons) >= 1, "breast deform driven by its control")
    check(getattr(arm.data.bones["spine_01.x"], "bbone_handle_type_start", "") == "TANGENT",
          "bendy tangent handles applied")
    eye_cons = [c for c in arm.pose.bones["c_eye.l"].constraints if c.type == "DAMPED_TRACK"]
    check(len(eye_cons) >= 1, "auto-eyelid damped track on eye control")
    blinked = build.apply_blink(arm, 1.0)
    evaluated_arm = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    lid_angle = evaluated_arm.pose.bones["c_eyelid_top.l"].rotation_euler.x
    check(blinked >= 1 and lid_angle > 0.4,
          f"blink pose closes eyelids (evaluated lid angle={lid_angle:.2f})")
    build.apply_blink(arm, 0.0)
    corrective = build.add_corrective_shape_key(mesh_obj, arm, "jaw_corrective", "c_jawbone.x", "c_head.x", 20.0)
    check(corrective is not None and corrective.name == "jaw_corrective",
          "corrective shape key created")
    if corrective is not None:
        arm.pose.bones["c_jawbone.x"].rotation_euler.x = 0.6
        arm.update_tag()
        bpy.context.view_layer.update()
        evaluated_mesh = mesh_obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        corr_value = evaluated_mesh.data.shape_keys.key_blocks["jaw_corrective"].value
        check(corr_value > 0.2, f"corrective key driven by jaw angle (value={corr_value:.2f})")
        arm.pose.bones["c_jawbone.x"].rotation_euler.x = 0.0
        arm.update_tag()
        bpy.context.view_layer.update()

    # Lip emphasis + muzzle helpers.
    rolled = build.apply_lip_roll(arm, top=0.2, bottom=0.0)
    check(rolled >= 1 and abs(arm.pose.bones["c_lips_top.x"].rotation_euler.x) > 0.1,
          "lip roll rotates top lip")
    build.apply_lip_roll(arm, top=-0.2)
    stickied = build.apply_lip_sticky(arm, 0.8)
    check(stickied >= 1, "lip sticky applied")
    build.apply_lip_roll(arm, top=-0.08, bottom=-0.2)
    squished = build.apply_lip_squishy(arm, 0.5)
    check(squished >= 1 and arm.pose.bones["c_lips_top.x"].scale.x < 0.95,
          "lip squishy scales lip controls")
    arm.pose.bones["c_lips_top.x"].scale = (1.0, 1.0, 1.0)
    arm.pose.bones["c_lips_bottom.x"].scale = (1.0, 1.0, 1.0)
    muzzled = build.apply_muzzle(arm, 0.5)
    check(muzzled >= 1, "muzzle emphasis applied")
    arm.pose.bones["c_jawbone.x"].rotation_euler = (0.0, 0.0, 0.0)
    arm.pose.bones["c_lips_bottom.x"].rotation_euler = (0.0, 0.0, 0.0)
    arm.pose.bones["c_lips_top.x"].rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    # Bake + root-motion extraction into a GLB animation.
    scene = bpy.context.scene
    if not arm.animation_data:
        arm.animation_data_create()
    traj = arm.pose.bones["c_traj"]
    hand_fk = arm.pose.bones["c_hand_fk.l"]
    scene.frame_set(1)
    traj.location = Vector((0.0, 0.0, 0.0))
    traj.keyframe_insert(data_path="location", frame=1)
    hand_fk.rotation_euler.x = 0.0
    hand_fk.keyframe_insert(data_path="rotation_euler", frame=1)
    scene.frame_set(10)
    traj.location.x = 0.5
    traj.keyframe_insert(data_path="location", frame=10)
    hand_fk.rotation_euler.x = 0.4
    hand_fk.keyframe_insert(data_path="rotation_euler", frame=10)
    scene.frame_set(1)
    bpy.context.view_layer.update()

    # Animation contract inputs on the source action, and an attachment socket on the right hand.
    src_action = arm.animation_data.action
    src_action["loop"] = True
    src_action["speed_mps"] = 1.25
    src_action.pose_markers.new("footstep.L").frame = 1
    src_action.pose_markers.new("hit").frame = 7
    hand_bone = next((b.name for b in arm.data.bones if b.use_deform and b.name == "hand.r"), None)
    socket = bpy.data.objects.new("SOCKET_hand.R", None)
    scene.collection.objects.link(socket)
    socket.parent = arm
    if hand_bone:
        socket.parent_type = "BONE"
        socket.parent_bone = hand_bone
    socket.matrix_world = arm.matrix_world @ arm.data.bones[hand_bone].matrix_local if hand_bone else arm.matrix_world
    bpy.context.view_layer.update()

    def export_data():
        return {(type(x).__name__, x.name) for ids in (bpy.data.actions, bpy.data.meshes, bpy.data.armatures)
                for x in ids}

    for label, root_motion, filename in (
        ("bake", False, "character1_bake.glb"),
        ("bake+root-motion", True, "character1_bake_root.glb"),
    ):
        path = os.path.join(OUT_DIR, filename)
        scene.frame_set(7)
        before = export_data()
        try:
            export_ops.export_character(
                arm, [mesh_obj], "lampiao_gltf", "UNIVERSAL", path,
                bake=not root_motion, root_motion=root_motion, frame_start=1, frame_end=10,
            )
            data = open(path, "rb").read()
            json_len = struct.unpack_from("<I", data, 12)[0]
            doc = json.loads(data[20:20 + json_len])
            anims = doc.get("animations", [])
            channels = sum(len(a.get("channels", [])) for a in anims)
            check(scene.frame_current == 7 and arm.animation_data.action == src_action
                  and bpy.data.objects.get("SOCKET_hand.R") == socket,
                  f"{label} restores the playhead, source action and socket")
            check(before == export_data(), f"{label} leaves no temporary actions, meshes or armatures")
            check([a.get("name") for a in anims] == [src_action.name] and channels >= 1,
                  f"{label} GLB has animation ({len(anims)} clip(s), {channels} channels)")
            if root_motion:
                # The authored 0.5 m trajectory must be on the armature, even when
                # the playhead was midway through the clip at export time.
                anim = anims[0]
                channel = next(c for c in anim["channels"] if c["target"]["path"] == "translation"
                               and doc["nodes"][c["target"]["node"]]["name"] == arm.name + "_export")
                acc = doc["accessors"][anim["samplers"][channel["sampler"]]["output"]]
                view = doc["bufferViews"][acc["bufferView"]]
                offset = 28 + json_len + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
                last = offset + (acc["count"] - 1) * view.get("byteStride", 12)
                x0, x1 = (struct.unpack_from("<f", data, at)[0] for at in (offset, last))
                check(abs(x0) < 1e-5 and abs(x1 - 0.5) < 1e-5,
                      f"{label} armature translates from {x0:.4f} to {x1:.4f} m")
            stem = os.path.splitext(path)[0]
            contract = json.load(open(stem + ".animation-contract.json", encoding="utf-8"))
            clip = contract["clips"][0]
            check(clip["name"] == src_action.name and clip.get("loop") is True and clip.get("speed_mps") == 1.25
                  and [e["name"] for e in clip["events"]] == ["footstep.L", "hit"],
                  f"{label} animation contract carries loop, speed and pose-marker events")
            manifest = json.load(open(stem + ".manifest.json", encoding="utf-8"))
            check(manifest["actions"] == [{"name": src_action.name, "frame_start": 1, "frame_end": 10}]
                  and [s["name"] for s in manifest.get("sockets", [])] == ["SOCKET_hand.R"]
                  and manifest.get("height", 0) > 0.5,
                  f"{label} manifest lists the socket and the mesh height")
            check(any(n.get("name") == "SOCKET_hand.R" for n in doc.get("nodes", [])),
                  f"{label} GLB carries the socket node")
            builds = [p for p in (os.path.join(REPO_ROOT, "target", d, "arp-clone") for d in ("release", "debug"))
                      if os.path.exists(p)]
            binary = max(builds, key=os.path.getmtime) if builds else None
            if binary:
                res = subprocess.run([binary, "check-delivery", path], capture_output=True, text=True)
                check(res.returncode == 0, f"arp-clone check-delivery passes the {label} export: "
                      f"{res.stdout[-600:] if res.returncode else 'ok'}{res.stderr[-300:]}")
                res = subprocess.run([binary, "anim-contract", path, "--contract",
                                      stem + ".animation-contract.json"], capture_output=True, text=True)
                check(res.returncode == 0, f"arp-clone anim-contract accepts the {label} contract: "
                      f"{res.stdout[-400:] if res.returncode else 'ok'}{res.stderr[-300:]}")
        except Exception as exc:
            check(False, f"{label} export raised: {exc}")

    # A failed export must also undo the temporary socket rename and data copies.
    from unittest.mock import patch
    before = export_data()
    active = bpy.context.view_layer.objects.active
    selected = set(bpy.context.selected_objects)
    with patch.object(export_ops.skin_ops, "post_process_weights", side_effect=RuntimeError("test failure")):
        try:
            export_ops.export_character(arm, [mesh_obj], "lampiao_gltf", "UNIVERSAL",
                                        os.path.join(OUT_DIR, "cancelled.glb"))
            check(False, "simulated export failure was propagated")
        except RuntimeError as exc:
            check(str(exc) == "test failure" and before == export_data()
                  and arm.animation_data.action == src_action and bpy.data.objects.get("SOCKET_hand.R") == socket
                  and active == bpy.context.view_layer.objects.active and selected == set(bpy.context.selected_objects),
                  "failed export restores source data, selection and socket names")

    # Unreal PSK/PSA: mesh + skeleton, baked animation next to it; parsed back here and by the Rust CLI.
    try:
        psk_path = os.path.join(OUT_DIR, "character1.psk")
        export_ops.export_character(
            arm, [mesh_obj], "unreal_psk", "HUMANOID", psk_path,
            bake=True, root_motion=False, frame_start=1, frame_end=10,
        )
        psa_path = psk_path[:-4] + ".psa"
        check(os.path.exists(psk_path) and os.path.exists(psa_path), "unreal_psk wrote .psk and .psa")
        check_psk_files(psk_path, psa_path, arm)
    except Exception as exc:
        check(False, f"unreal_psk export raised: {exc}")

    # Soft-Link export mode (flattened, scale=1, baked animation).
    try:
        softlink_path = os.path.join(OUT_DIR, "character1_softlink.glb")
        export_ops.export_character(
            arm, [mesh_obj], "lampiao_gltf", "UNIVERSAL", softlink_path,
            bake=True, root_motion=False, frame_start=1, frame_end=10,
            stretch_mode="SOFT_LINK",
        )
        sl_data = open(softlink_path, "rb").read()
        sl_len = struct.unpack_from("<I", sl_data, 12)[0]
        sl_doc = json.loads(sl_data[20:20 + sl_len])
        check(len(sl_doc.get("animations", [])) >= 1, "soft-link GLB has animation")
    except Exception as exc:
        check(False, f"soft-link export raised: {exc}")

    # Action assignment (action manager primitive).
    if arm.animation_data and arm.animation_data.action:
        check(build.assign_action(arm, arm.animation_data.action.name),
              "assign_action reassigns the baked source action")

    # Custom limbs: add, duplicate, toggle.
    try:
        record = build.add_custom_limb(arm, "tail", "x")
        check(record["deform"][0] in arm.data.bones, "custom limb deform bone created")
        record2 = build.duplicate_custom_limb(arm)
        check(record2["index"] > record["index"], "custom limb duplicated with new index")
        enabled = build.toggle_custom_limb(arm, -1)
        check(enabled is False and build.is_pose_bone_hidden(arm.pose.bones[record2["deform"][0]]),
              "custom limb toggle hides bones")
        build.toggle_custom_limb(arm, -1)
    except Exception as exc:
        check(False, f"custom limb test raised: {exc}")

    # Remap bake: source arm (trajectory action) -> fresh target rig.
    try:
        dst = build.create_reference_armature("human", "character2")
        build.match_to_rig(dst)
        scene.frame_set(1)
        bpy.context.view_layer.update()
        remap_start = dst.pose.bones["root.x"].matrix.to_translation().copy()
        mapped_count = build.remap_bake(arm, dst, 1, 10)
        scene.frame_set(10)
        bpy.context.view_layer.update()
        remap_end = dst.pose.bones["root.x"].matrix.to_translation().copy()
        check(mapped_count > 10, f"remap mapped {mapped_count} bones")
        check((remap_end - remap_start).length > 0.1,
              f"remap transferred root motion ({(remap_end-remap_start).length:.2f} m)")
        scene.frame_set(1)
        bpy.data.objects.remove(dst, do_unlink=True)
    except Exception as exc:
        check(False, f"remap test raised: {exc}")

    # Quick Rig convert + preserve on simple test armatures.
    try:
        qr_data = bpy.data.armatures.new("qr_arm")
        qr = bpy.data.objects.new("qr", qr_data)
        bpy.context.scene.collection.objects.link(qr)
        build.set_mode(qr, "EDIT")
        for bone_name, head, tail, parent in (
            ("pelvis", (0, 0, 0), (0, 0, 0.5), None),
            ("spine", (0, 0, 0.5), (0, 0, 1.0), "pelvis"),
            ("upperarm_l", (0.1, 0, 1.0), (0.35, 0, 1.0), "spine"),
        ):
            eb = qr.data.edit_bones.new(bone_name)
            eb.head = head
            eb.tail = tail
            eb.use_deform = True
            if parent:
                eb.parent = qr.data.edit_bones[parent]
        build.set_mode(qr, "OBJECT")
        bpy.ops.mesh.primitive_cube_add(size=0.4, location=(0, 0, 0.5))
        qr_cube = bpy.context.active_object
        qr_cube.name = "qr_mesh"
        for group_name in ("pelvis", "spine", "upperarm_l"):
            group = qr_cube.vertex_groups.new(name=group_name)
            group.add(list(range(len(qr_cube.data.vertices))), 1.0, "REPLACE")
        converted = build.quickrig_convert(qr, [qr_cube])
        check(converted >= 2 and "root.x" in qr.data.bones
              and qr_cube.vertex_groups.get("root.x") is not None,
              "quickrig convert renames bones and vertex groups")
        bpy.data.objects.remove(qr_cube, do_unlink=True)
        bpy.data.objects.remove(qr, do_unlink=True)

        qr2_data = bpy.data.armatures.new("qr2_arm")
        qr2 = bpy.data.objects.new("qr2", qr2_data)
        bpy.context.scene.collection.objects.link(qr2)
        build.set_mode(qr2, "EDIT")
        eb = qr2.data.edit_bones.new("basebone")
        eb.head = (0, 0, 0)
        eb.tail = (0, 0, 1.0)
        eb.use_deform = True
        build.set_mode(qr2, "OBJECT")
        added = build.quickrig_preserve(qr2)
        check(added >= 1 and "c_basebone" in qr2.data.bones, "quickrig preserve adds controls")
        bpy.context.view_layer.update()
        base_before = qr2.pose.bones["basebone"].matrix.copy()
        qr2.pose.bones["c_basebone"].rotation_mode = "XYZ"
        qr2.pose.bones["c_basebone"].rotation_euler.x = 0.3
        bpy.context.view_layer.update()
        check(mat_diff(base_before, qr2.pose.bones["basebone"].matrix) > 0.001,
              "quickrig preserve control drives deform bone")
        bpy.data.objects.remove(qr2, do_unlink=True)
    except Exception as exc:
        check(False, f"quickrig test raised: {exc}")

    # Procedural wing animations (custom wings on human rig).
    try:
        from arp_host import anim_library
        wing_arm = build.create_reference_armature("human", "winged_hero")
        build.match_to_rig(wing_arm)
        build.add_custom_limb(wing_arm, "wings", "both")
        s_f, e_f = anim_library.chain_animations(
            wing_arm,
            ["wing_unfold", "wing_flap", "wing_hover", "wing_glide", "wing_fold"],
            frames_per_clip=20,
        )
        check(s_f == 1 and e_f == 100, f"wing animation chain spans 1..100 (got {s_f}..{e_f})")
        scene.frame_set(1)
        bpy.context.view_layer.update()
        tip_f1 = wing_arm.pose.bones["custom_wings01_03.l"].matrix.to_translation().copy()
        scene.frame_set(30)
        bpy.context.view_layer.update()
        tip_f30 = wing_arm.pose.bones["custom_wings01_03.l"].matrix.to_translation().copy()
        check((tip_f30 - tip_f1).length > 0.05,
              f"wing_flap moves wing tip deform bone ({(tip_f30 - tip_f1).length:.3f} m)")
        scene.frame_set(50)
        bpy.context.view_layer.update()
        hover_z = wing_arm.pose.bones["root.x"].matrix.to_translation().z
        check(hover_z > 0.9, f"wing_hover lifts root above ground (z={hover_z:.2f} m)")
        bpy.data.objects.remove(wing_arm, do_unlink=True)
    except Exception as exc:
        check(False, f"wing animation test raised: {exc}")

    # Motion-craft knobs: anticipation moves the other way first, follow-through keeps loops closed.
    try:
        from arp_host import anim_library

        def arm_z_keys(rig):
            act = rig.animation_data.action
            curves = list(getattr(act, "fcurves", []) or [])
            if not curves:
                curves = [fc for layer in act.layers for strip in layer.strips
                          for bag in strip.channelbags for fc in bag.fcurves]
            out = {}
            for fc in curves:
                out[(fc.data_path, fc.array_index)] = [k.co[1] for k in fc.keyframe_points]
            return out

        knob_arm = build.create_reference_armature("human", "knob_hero")
        build.match_to_rig(knob_arm)
        anim_library.apply_animation_preset(knob_arm, "wave", frame_start=1, duration=24, anticipation=1.0)
        wave = arm_z_keys(knob_arm)[('pose.bones["c_arm_fk.r"].rotation_euler', 2)]
        check(max(wave[:4]) > 0.05 and min(wave) < -0.3,
              f"anticipation swings the waving arm the other way first (first keys {wave[:4]})")
        knob_arm.animation_data_clear()
        anim_library.apply_animation_preset(knob_arm, "wave", frame_start=1, duration=24, overshoot=1.0)
        wave = arm_z_keys(knob_arm)[('pose.bones["c_arm_fk.r"].rotation_euler', 2)]
        check(max(wave[-5:]) > 0.02 and abs(wave[-1]) < 1e-6,
              f"overshoot carries the arm past rest and back (last keys {wave[-5:]})")
        knob_arm.animation_data_clear()
        anim_library.apply_animation_preset(knob_arm, "jump", frame_start=1, duration=24,
                                            anticipation=1.0, overshoot=1.0)
        knee = arm_z_keys(knob_arm)[('pose.bones["c_leg_fk.l"].rotation_euler', 0)]
        check(min(knee) >= -1e-6, f"knobs never bend the jump's knee backwards (min {min(knee):.4f})")
        knob_arm.animation_data_clear()
        anim_library.apply_animation_preset(knob_arm, "idle", frame_start=1, duration=24, follow_through=1.0)
        seam = max(abs(v[0] - v[-1]) for v in arm_z_keys(knob_arm).values())
        check(seam < 1e-5, f"follow-through keeps the idle loop closed (seam {seam:.6f})")
        try:
            anim_library.apply_animation_preset(knob_arm, "idle", overshoot=2.0)
            check(False, "overshoot above 1 is refused")
        except ValueError:
            check(True, "overshoot above 1 is refused")
        bpy.data.objects.remove(knob_arm, do_unlink=True)
    except Exception as exc:
        check(False, f"motion knob test raised: {exc}")

    # Idempotent re-match (spec: deterministic rebuild).
    try:
        build.match_to_rig(arm)
        again = "arm_stretch.l" in arm.data.bones and "arm_stretch.l.001" not in arm.data.bones
        check(again, "re-match is idempotent (no .001 duplicates)")
    except Exception as exc:
        check(False, f"re-match raised: {exc}")

    print(f"\n=== Blender host test finished: {len(FAILURES)} failure(s) ===")
    for failure in FAILURES:
        print(f"FAILED: {failure}")
    if FAILURES:
        sys.exit(1)
    print("BLENDER_HOST_TEST_PASS")


if __name__ == "__main__":
    main()
