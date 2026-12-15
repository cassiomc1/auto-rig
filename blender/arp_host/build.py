# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Blender host binding: realizes Rust-derived rig data as a live armature.

The Rust core (`arp-clone gen-data`) emits, per preset:
  <preset>.json           RigDef (schema arpc.rig) - reference bones
  <preset>_skeleton.json  Match-to-Rig derivation (schema arpc.skeleton)
                          deform bones, controls, facial bones, IK
                          definitions, and the bone-collection layout.

This module consumes that data only: it creates edit bones, assigns bone
collections/colors, adds IK + Copy-Transforms constraints with IK/FK
switch drivers, calibrates pole angles geometrically, and attaches custom
shapes. All rig *decisions* (names, layout, poles) come from Rust.
"""

from __future__ import annotations

import json
import math
import os

import bpy
from mathutils import Matrix, Vector

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FORWARD = Vector((0.0, -1.0, 0.0))


def load_data(filename: str) -> dict:
    path = os.path.join(DATA_DIR, filename)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


SPINE_COUNTS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64]


def _data_prefix(preset: str, spine_count: int = 3) -> str:
    if preset == "human" and int(spine_count) in SPINE_COUNTS and int(spine_count) != 3:
        return f"human_spine{int(spine_count)}"
    return preset


def _snap_spine_count(spine_count: int) -> int:
    count = int(spine_count)
    if count in SPINE_COUNTS:
        return count
    return min(SPINE_COUNTS, key=lambda c: abs(c - count))


def load_preset(preset: str, spine_count: int = 3) -> dict:
    return load_data(f"{_data_prefix(preset, spine_count)}.json")


def load_skeleton(preset: str, spine_count: int = 3) -> dict:
    return load_data(f"{_data_prefix(preset, spine_count)}_skeleton.json")


def active_spine_count(arm) -> int:
    try:
        return int(arm.get("arpc_spine_count", 3))
    except Exception:
        return 3


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def set_active(obj) -> None:
    # Manual deselection: bpy.ops.object.select_all poll-fails in EDIT mode.
    for other in bpy.context.selected_objects:
        if other != obj:
            try:
                other.select_set(False)
            except Exception:
                pass
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def set_mode(obj, mode: str) -> None:
    set_active(obj)
    if bpy.context.object and bpy.context.object.mode != mode:
        bpy.ops.object.mode_set(mode=mode)


def split_side(name: str):
    for side in (".l", ".r", ".x"):
        if name.endswith(side):
            return name[: -len(side)], side
    return name, ""


def is_ref_name(name: str) -> bool:
    base, _ = split_side(name)
    return base.endswith("_ref")


def bone_depth(edit_bones, name: str) -> int:
    depth = 0
    bone = edit_bones.get(name)
    seen = set()
    while bone is not None and bone.parent is not None and bone.name not in seen:
        seen.add(bone.name)
        depth += 1
        bone = bone.parent
    return depth


def ensure_collection(arm, name: str):
    cols = arm.data.collections
    if name in cols:
        return cols[name]
    return cols.new(name)


def assign_collection(arm, edit_bone, entries_by_name, collection_name: str) -> None:
    if edit_bone.name in entries_by_name.get(collection_name, ()):  # already listed
        pass
    col = ensure_collection(arm, collection_name)
    try:
        col.assign(edit_bone)
    except Exception:
        # Blender < 4.2 fallback: layers are handled by collection_assign op.
        try:
            bpy.ops.armature.collection_assign(collection_name=collection_name)
        except Exception:
            pass


def align_bone_roll(edit_bone, preferred_axis: Vector) -> None:
    try:
        axis = Vector(preferred_axis).normalized()
        if axis.length > 1e-4:
            edit_bone.align_roll(axis)
    except Exception:
        pass


def plane_axis(parent_head, head, tail):
    """Bend-plane normal axis for roll alignment (mirrors Rust roll_from_plane)."""
    if parent_head is None:
        return FORWARD
    a = Vector(head) - Vector(parent_head)
    b = Vector(tail) - Vector(head)
    normal = a.cross(b)
    if normal.length < 1e-5:
        return FORWARD
    return normal.normalized()


# ---------------------------------------------------------------------------
# Reference armature creation
# ---------------------------------------------------------------------------

def create_reference_armature(preset: str, char_name: str = "character1", spine_count: int = 3):
    spine_count = _snap_spine_count(spine_count) if preset == "human" else 3
    rig = load_preset(preset, spine_count)
    arm_data = bpy.data.armatures.new(f"{char_name}_arm")
    arm = bpy.data.objects.new(char_name, arm_data)
    bpy.context.scene.collection.objects.link(arm)
    set_mode(arm, "EDIT")
    ensure_collection(arm, "Reference")

    created = {}
    for entry in rig["bones"]:
        eb = arm_data.edit_bones.new(entry["name"])
        eb.head = Vector(entry["head"])
        eb.tail = Vector(entry["tail"])
        eb.use_connect = False
        eb.use_deform = False
        created[entry["name"]] = eb
    for entry in rig["bones"]:
        eb = created[entry["name"]]
        parent_name = entry.get("parent")
        if parent_name and parent_name in created:
            eb.parent = created[parent_name]
        base, _ = split_side(entry["name"])
        if base.startswith(("spine", "neck", "head", "root")):
            align_bone_roll(eb, FORWARD)
        elif parent_name and parent_name in created:
            parent_entry = next(e for e in rig["bones"] if e["name"] == parent_name)
            align_bone_roll(eb, plane_axis(parent_entry["head"], entry["head"], entry["tail"]))
        else:
            align_bone_roll(eb, FORWARD)
    for entry in rig["bones"]:
        assign_collection(arm, created[entry["name"]], {}, "Reference")

    # Snapshot so match_to_rig / re-editing find the same definition.
    arm["arpc_rig_def"] = json.dumps(rig)
    arm["arpc_preset"] = preset
    arm["arpc_spine_count"] = int(spine_count)
    arm["arpc_schema"] = "arpc.rig"
    set_mode(arm, "OBJECT")
    set_collection_visibility(arm, {"Reference": False})
    set_active(arm)
    return arm


def set_collection_visibility(arm, visibility: dict) -> None:
    for name, visible in visibility.items():
        col = arm.data.collections.get(name)
        if col is not None:
            try:
                col.is_visible = bool(visible)
            except Exception:
                pass


def active_preset(arm) -> str:
    return arm.get("arpc_preset", "human")


# ---------------------------------------------------------------------------
# Match to Rig
# ---------------------------------------------------------------------------

def _remove_generated_bones(arm) -> None:
    """Remove every non-reference bone, deepest first (idempotent re-match)."""
    edit_bones = arm.data.edit_bones
    removable = [b.name for b in edit_bones if not is_ref_name(b.name)]
    removable.sort(key=lambda n: bone_depth(edit_bones, n), reverse=True)
    for name in removable:
        bone = edit_bones.get(name)
        if bone is not None:
            edit_bones.remove(bone)


def _create_bones(arm, entries, deform: bool, collection_map: dict) -> dict:
    edit_bones = arm.data.edit_bones
    created = {}
    for entry in entries:
        name = entry["name"]
        if name in edit_bones:
            continue
        eb = edit_bones.new(name)
        eb.head = Vector(entry["head"])
        eb.tail = Vector(entry["tail"])
        eb.use_deform = bool(entry.get("use_deform", deform))
        eb.use_connect = False
        created[name] = eb
    # Parents + rolls second pass (parents must exist).
    entry_by_name = {e["name"]: e for e in entries}
    for entry in entries:
        eb = edit_bones.get(entry["name"])
        if eb is None:
            continue
        parent_name = entry.get("parent")
        if parent_name and parent_name in edit_bones:
            eb.parent = edit_bones[parent_name]
        parent_entry = entry_by_name.get(parent_name or "")
        if parent_entry is not None:
            align_bone_roll(eb, plane_axis(parent_entry["head"], entry["head"], entry["tail"]))
        else:
            # Parent is a reference/deform bone outside this entry list.
            if parent_name and parent_name in edit_bones:
                p = edit_bones[parent_name]
                align_bone_roll(eb, plane_axis(tuple(p.head), entry["head"], entry["tail"]))
            else:
                align_bone_roll(eb, FORWARD)
    for entry in entries:
        eb = edit_bones.get(entry["name"])
        if eb is None:
            continue
        for collection_name in collection_map.get(entry["name"], ()):  # per-bone collections
            assign_collection(arm, eb, {}, collection_name)
    return created


def _source_map(skeleton: dict, deform_names: set, control_names: set) -> dict:
    """deform bone -> (fk_source, ik_source, switch_bone). Mirrors SPEC §2.5/2.6."""
    facial_controls = {
        e["name"] for e in skeleton.get("facial", []) if e.get("kind") == "control"
    }
    all_controls = control_names | facial_controls
    result = {}

    def side_suffix(name):
        _, side = split_side(name)
        return side

    # Explicit deform -> (fk, ik, switch) entries from Rust (quadruped legs) win over the name rules below.
    explicit = {
        e["deform"]: (e.get("fk"), e.get("ik"), e.get("switch"))
        for e in skeleton.get("fk_ik_sources", [])
    }
    for name in deform_names:
        side = side_suffix(name)
        base, _ = split_side(name)
        fk = ik = switch = None
        if name in explicit:
            fk, ik, switch = explicit[name]
        elif name == "root.x":
            # Human rigs drive the root from c_root_master.x; other presets (dog, horse, bird) from c_root.x.
            fk = "c_root_master.x" if "c_root_master.x" in all_controls else "c_root.x"
        elif base.startswith("spine_") or base in ("neck", "head", "shoulder"):
            fk = f"c_{name}"
        elif base == "arm_stretch":
            fk, ik, switch = f"c_arm_fk{side}", f"c_arm_ik{side}", f"c_arm_ik{side}"
        elif base == "forearm_stretch":
            fk, ik, switch = f"c_forearm_fk{side}", f"c_forearm_ik{side}", f"c_arm_ik{side}"
        elif base == "hand":
            fk, ik, switch = f"c_hand_fk{side}", f"c_hand_ik{side}", f"c_arm_ik{side}"
        elif base == "thigh_stretch":
            fk, ik, switch = f"c_thigh_fk{side}", f"c_thigh_ik{side}", f"c_thigh_ik{side}"
        elif base == "leg_stretch":
            fk, ik, switch = f"c_leg_fk{side}", f"c_leg_ik{side}", f"c_thigh_ik{side}"
        elif base == "foot":
            fk = f"c_foot_fk{side}"
            ik = f"c_foot_01{side}" if f"c_foot_01{side}" in all_controls else f"c_foot_ik{side}"
            switch = f"c_thigh_ik{side}"
        elif base == "toes_01":
            fk, ik, switch = f"c_toes_fk{side}", f"c_toes_ik{side}", f"c_thigh_ik{side}"
        else:
            candidate = f"c_{name}"
            if candidate in all_controls:
                fk = candidate
        # Validate existence.
        if fk is not None and fk not in all_controls and fk not in control_names:
            fk = None
        if ik is not None and ik not in all_controls:
            ik = None
        if switch is not None and switch not in all_controls:
            switch = None
        if fk is not None or ik is not None:
            result[name] = (fk, ik, switch)
    return result


def _add_switch_driver(constraint, arm, switch_bone: str, invert: bool) -> None:
    driver = constraint.driver_add("influence").driver
    driver.type = "SCRIPTED"
    var = driver.variables.new()
    var.name = "v"
    var.type = "SINGLE_PROP"
    # Blender >= 4.x exposes `targets` (list); older exposes singular `target`.
    try:
        target = var.targets[0]
    except Exception:
        target = var.target
    target.id = arm
    # Full path from the armature object (verified on Blender 5.3; the
    # bone_target shortcut resolves to 0 there).
    target.bone_target = ""
    target.data_path = f'pose.bones["{switch_bone}"]["arp_ik_fk"]'
    driver.expression = "1-v" if invert else "v"


def _calibrate_pole_angle(arm, ik_def: dict, constraint) -> float:
    """Geometric search: pick pole_angle maximizing bend toward the pole."""
    pose_bones = arm.pose.bones
    chain_root = ik_def["chain_root"]
    target_name = ik_def["target"]
    pole_name = ik_def["pole"]
    if chain_root not in pose_bones or target_name not in pose_bones or pole_name not in pose_bones:
        return 0.0
    best_angle, best_score = 0.0, -2.0
    for degrees in range(-180, 180, 15):
        constraint.pole_angle = math.radians(degrees)
        bpy.context.view_layer.update()
        root_pos = pose_bones[chain_root].matrix.to_translation()
        joint_pos = pose_bones[chain_root].matrix.to_translation()
        # The elbow/knee is the tail of the chain root bone.
        joint_pos = pose_bones[chain_root].tail
        target_pos = pose_bones[target_name].matrix.to_translation()
        pole_pos = pose_bones[pole_name].matrix.to_translation()
        mid = (root_pos + target_pos) * 0.5
        away = joint_pos - mid
        toward_pole = pole_pos - mid
        if away.length < 1e-6 or toward_pole.length < 1e-6:
            continue
        score = away.normalized().dot(toward_pole.normalized())
        if score > best_score:
            best_score, best_angle = score, constraint.pole_angle
    constraint.pole_angle = best_angle
    bpy.context.view_layer.update()
    return best_angle


def _make_custom_shapes(arm):
    """Create wireframe custom-shape objects in a `<arm>_cs` collection."""
    import bmesh

    cs_name = f"{arm.name}_cs"
    collection = bpy.data.collections.get(cs_name)
    if collection is None:
        collection = bpy.data.collections.new(cs_name)
        bpy.context.scene.collection.children.link(collection)

    def shape_object(name, kind):
        existing = bpy.data.objects.get(f"{cs_name}_{name}")
        if existing is not None:
            return existing
        mesh = bpy.data.meshes.new(f"{cs_name}_{name}")
        bm = bmesh.new()
        if kind == "cube":
            bmesh.ops.create_cube(bm, size=0.18)
        elif kind == "sphere":
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.09)
        elif kind == "ring":
            bmesh.ops.create_cone(
                bm, cap_ends=False, cap_tris=False, segments=16,
                radius1=0.09, radius2=0.09, depth=0.0,
            )
        else:  # octa
            bmesh.ops.create_cone(
                bm, cap_ends=False, cap_tris=False, segments=4,
                radius1=0.09, radius2=0.09, depth=0.16,
            )
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(f"{cs_name}_{name}", mesh)
        obj.display_type = "WIRE"
        obj.hide_render = True
        collection.objects.link(obj)
        return obj

    shapes = {
        "cube": shape_object("cube", "cube"),
        "sphere": shape_object("sphere", "sphere"),
        "ring": shape_object("ring", "ring"),
        "octa": shape_object("octa", "octa"),
    }
    for pb in arm.pose.bones:
        name = pb.name
        if not name.startswith("c_"):
            continue
        if name in ("c_pos", "c_traj"):
            shape, scale = shapes["cube"], (1.6, 1.6, 0.4)
        elif "_pole" in name or "pole" in name:
            shape, scale = shapes["octa"], (1.0, 1.0, 1.0)
        elif name.startswith("c_head") or "_skull" in name:
            shape, scale = shapes["sphere"], (1.3, 1.3, 1.3)
        elif name.startswith(("c_thumb", "c_index", "c_middle", "c_ring", "c_pinky")):
            shape, scale = shapes["sphere"], (0.45, 0.45, 0.45)
        elif "hand" in name or "foot" in name:
            shape, scale = shapes["cube"], (0.8, 0.8, 0.8)
        else:
            shape, scale = shapes["ring"], (1.0, 1.0, 1.0)
        pb.custom_shape = shape
        pb.custom_shape_scale_xyz = scale


def _apply_bone_colors(arm) -> None:
    colors = {".l": (1.0, 0.25, 0.2), ".r": (0.25, 0.45, 1.0), ".x": (0.3, 1.0, 0.4)}
    for bone in arm.data.bones:
        _, side = split_side(bone.name)
        rgb = colors.get(side)
        if rgb is None:
            continue
        try:
            bone.color.rgb = rgb
        except Exception:
            pass
        try:
            bone.color.palette = "THEME01"
        except Exception:
            pass


def match_to_rig(arm):
    """Derive deform + control rigs on an existing reference armature."""
    preset = active_preset(arm)
    skeleton = load_skeleton(preset, active_spine_count(arm))
    deform_entries = skeleton["deform"]
    control_entries = skeleton["controls"]
    facial_entries = skeleton.get("facial", [])
    facial_deform = [e for e in facial_entries if e.get("kind") == "deform"]
    facial_controls = [e for e in facial_entries if e.get("kind") == "control"]

    # Collection assignment map (bone name -> collection names).
    collection_map: dict = {}
    for col in skeleton.get("collections", []):
        for bone_name in col["bones"]:
            collection_map.setdefault(bone_name, []).append(col["name"])
    for entry in facial_deform:
        collection_map.setdefault(entry["name"], []).append("Deform")
    for entry in facial_controls:
        target = "Secondary" if ("_skull" in entry["name"] or "eyelid" in entry["name"]) else "Main"
        collection_map.setdefault(entry["name"], []).append(target)
    additive_entries = [
        {**a, "use_deform": False} for a in skeleton.get("additive", [])
    ]
    kilt_data = skeleton.get("kilt") or {}
    kilt_entries = [
        {**b, "use_deform": True} for b in kilt_data.get("bones", [])
    ]
    breast_entries = [
        {**b, "use_deform": True} for b in skeleton.get("breast", [])
    ]
    for entry in breast_entries:
        collection_map.setdefault(entry["name"], []).append("Deform")
    # Live Soft-IK helper bones (mch_*_soft), one per IK target.
    control_by_name = {e["name"]: e for e in control_entries}
    soft_by_target = {}
    soft_entries = []
    for ik_def in skeleton.get("ik", []):
        target = ik_def["target"]
        base, side = split_side(target)
        stem = base[2:] if base.startswith("c_") else base
        if stem.endswith("_ik"):
            stem = stem[:-3]
        mch_name = f"mch_{stem}_soft{side}"
        soft_by_target[target] = mch_name
        target_entry = control_by_name.get(target)
        if target_entry is not None:
            soft_entries.append({
                "name": mch_name,
                "parent": target_entry.get("parent"),
                "head": target_entry["head"],
                "tail": target_entry["tail"],
                "use_deform": False,
            })
        # Static root helper: coincident with the chain root bone but
        # parented to its parent control, so Soft IK driver variables
        # reading it do not create a depsgraph cycle with the IK chain.
        root_entry = control_by_name.get(ik_def["chain_root"])
        if root_entry is not None:
            root_base, root_side = split_side(ik_def["chain_root"])
            root_stem = root_base[2:] if root_base.startswith("c_") else root_base
            if root_stem.endswith("_ik"):
                root_stem = root_stem[:-3]
            soft_entries.append({
                "name": f"mch_{root_stem}_root{root_side}",
                "parent": root_entry.get("parent"),
                "head": root_entry["head"],
                "tail": root_entry["tail"],
                "use_deform": False,
            })
    for entry in soft_entries:
        collection_map.setdefault(entry["name"], []).append("internal")
    for entry in additive_entries:
        collection_map.setdefault(entry["name"], []).append("Secondary")
    for entry in kilt_entries:
        collection_map.setdefault(entry["name"], []).append("Deform")
    spline_bones = {
        bone for spline_def in skeleton.get("spline_ik", []) for bone in spline_def["bones"]
    }

    set_mode(arm, "EDIT")
    _remove_generated_bones(arm)
    _create_bones(arm, deform_entries, deform=True, collection_map=collection_map)
    _create_bones(arm, facial_deform, deform=True, collection_map=collection_map)
    _create_bones(arm, control_entries, deform=False, collection_map=collection_map)
    _create_bones(arm, facial_controls, deform=False, collection_map=collection_map)
    apply_face_fit(arm)
    _create_bones(arm, additive_entries, deform=False, collection_map=collection_map)
    _create_bones(arm, kilt_entries, deform=True, collection_map=collection_map)
    _create_bones(arm, breast_entries, deform=True, collection_map=collection_map)
    breast_control_entries = [
        {**b, "use_deform": False} for b in skeleton.get("breast_controls", [])
    ]
    for entry in breast_control_entries:
        collection_map.setdefault(entry["name"], []).append("Main")
    _create_bones(arm, breast_control_entries, deform=False, collection_map=collection_map)
    _create_bones(arm, soft_entries, deform=False, collection_map=collection_map)
    # Foot-roll / toes IK controls follow the softened foot target.
    for side in ("l", "r"):
        mch_foot = arm.data.edit_bones.get(f"mch_foot_soft.{side}")
        if mch_foot is not None:
            for child_name in (f"c_foot_01.{side}", f"c_toes_ik.{side}"):
                child = arm.data.edit_bones.get(child_name)
                if child is not None:
                    child.parent = mch_foot
    set_mode(arm, "OBJECT")
    spline_curves = _make_spline_curves(arm, skeleton)

    visibility = {
        col["name"]: bool(col.get("visible", True))
        for col in skeleton.get("collections", [])
    }
    visibility.setdefault("Reference", False)
    visibility.setdefault("internal", False)
    set_collection_visibility(arm, visibility)
    _apply_bone_colors(arm)

    # --- Pose-mode realization: props, IK, copy-transforms, shapes -------
    set_mode(arm, "POSE")
    pose_bones = arm.pose.bones

    # IK/FK switch properties (0 = FK, 1 = IK).
    switch_bones = set()
    for ik_def in skeleton.get("ik", []):
        switch_bones.add(ik_def["chain_root"])
    for bone_name in switch_bones:
        if bone_name in pose_bones:
            pose_bones[bone_name]["arp_ik_fk"] = 0.0
    # Soft IK amount (0 = hard IK) on each IK target; stretch amount on
    # stretch secondaries.
    for target_name in soft_by_target:
        if target_name in pose_bones:
            pose_bones[target_name]["arp_soft_ik"] = 0.0
    for pb in pose_bones:
        if pb.name.startswith("c_") and "_stretch" in pb.name:
            pb["arp_stretch_amount"] = 0.0

    # Live Soft IK plumbing: root/raw copy empties feed a driver-driven
    # soft empty; the mch_*_soft bone copies it and IK/deform follow it.
    soft_info = {}  # target -> (mch_name, empty_root, empty_raw, max_len)
    for old_obj in list(bpy.data.objects):
        if old_obj.type == "EMPTY" and old_obj.name.startswith(f"{arm.name}_soft"):
            bpy.data.objects.remove(old_obj, do_unlink=True)
    for ik_def in skeleton.get("ik", []):
        target_name = ik_def["target"]
        mch_name = soft_by_target.get(target_name)
        if mch_name is None or mch_name not in pose_bones:
            continue
        base, side = split_side(target_name)
        stem = base[2:] if base.startswith("c_") else base
        if stem.endswith("_ik"):
            stem = stem[:-3]
        max_len = arm.data.bones[ik_def["chain_root"]].length
        if ik_def.get("chain_bone") in arm.data.bones:
            max_len += arm.data.bones[ik_def["chain_bone"]].length
        _rb, _rs = split_side(ik_def["chain_root"])
        _rstem = _rb[2:] if _rb.startswith("c_") else _rb
        if _rstem.endswith("_ik"):
            _rstem = _rstem[:-3]
        root_helper = f"mch_{_rstem}_root{_rs}"
        empty_soft = _make_soft_empty(f"{arm.name}_soft_{stem}{side}", root_helper, target_name, arm, target_name, max_len)
        mch_pb = pose_bones[mch_name]
        loc_con = mch_pb.constraints.new("COPY_LOCATION")
        loc_con.name = f"ARP_SOFT_{mch_name}"
        loc_con.target = empty_soft
        try:
            loc_con.target_space = "WORLD"
            loc_con.owner_space = "WORLD"
        except Exception:
            pass
        soft_info[target_name] = (mch_name, root_helper, max_len)

    ik_constraints = []
    for ik_def in skeleton.get("ik", []):
        head_bone_name = ik_def.get("chain_bone") or ik_def["chain_root"]
        if head_bone_name not in pose_bones:
            continue
        pb = pose_bones[head_bone_name]
        con = pb.constraints.new("IK")
        con.name = f"ARP_IK_{ik_def['chain_root']}"
        con.target = arm
        con.subtarget = soft_by_target.get(ik_def["target"], ik_def["target"])
        if ik_def.get("pole") in pose_bones:
            con.pole_target = arm
            con.pole_subtarget = ik_def["pole"]
        con.chain_count = int(ik_def.get("chain_count", 2))
        try:
            con.use_stretch = False
        except Exception:
            pass
        ik_constraints.append((ik_def, con))

    deform_names = {e["name"] for e in deform_entries} | {e["name"] for e in breast_entries}
    facial_deform_names = {e["name"] for e in facial_deform}
    control_names = {e["name"] for e in control_entries}
    sources = _source_map(skeleton, deform_names | facial_deform_names, control_names)
    # Spline-IK chain bones are driven by the curve, not Copy Transforms.
    sources = {k: v for k, v in sources.items() if k not in spline_bones}
    # Deform IK sources follow the softened target bones.
    sources = {
        name: (fk, soft_by_target.get(ik, ik) if ik else ik, switch)
        for name, (fk, ik, switch) in sources.items()
    }

    # Stretch drivers: scale IK chain bones by over-extension amount
    # (prop arp_stretch_amount on the c_<stem>_stretch secondary).
    for ik_def in skeleton.get("ik", []):
        info = soft_info.get(ik_def["target"])
        if info is None:
            continue
        _mch_name, root_helper, max_len = info
        root_base, side = split_side(ik_def["chain_root"])
        root_stem = root_base[2:] if root_base.startswith("c_") else root_base
        if root_stem.endswith("_ik"):
            root_stem = root_stem[:-3]
        stretch_ctrl = f"c_{root_stem}_stretch{side}"
        if stretch_ctrl not in pose_bones:
            continue
        for chain_bone_name in (ik_def["chain_root"], ik_def.get("chain_bone")):
            if not chain_bone_name or chain_bone_name not in pose_bones:
                continue
            _add_stretch_driver(pose_bones[chain_bone_name], arm, root_helper, ik_def["target"], stretch_ctrl, max_len)
    for deform_name, (fk, ik, switch) in sources.items():
        if deform_name not in pose_bones:
            continue
        pb = pose_bones[deform_name]
        if fk and fk in pose_bones:
            con = pb.constraints.new("COPY_TRANSFORMS")
            con.name = f"ARP_FK_{deform_name}"
            con.target = arm
            con.subtarget = fk
            con.owner_space = "WORLD"
            con.target_space = "WORLD"
            con.mix_mode = "REPLACE"
            if ik and switch:
                _add_switch_driver(con, arm, switch, invert=True)
        if ik and ik in pose_bones:
            con = pb.constraints.new("COPY_TRANSFORMS")
            con.name = f"ARP_IK_{deform_name}"
            con.target = arm
            con.subtarget = ik
            con.owner_space = "WORLD"
            con.target_space = "WORLD"
            con.mix_mode = "REPLACE"
            if fk and switch:
                _add_switch_driver(con, arm, switch, invert=False)

    # Additive controls: LOCAL-space ADD on top of the FK/IK copy stack.
    for entry in skeleton.get("additive", []):
        target_name = entry["target_deform"]
        if target_name not in pose_bones or entry["name"] not in pose_bones:
            continue
        con = pose_bones[target_name].constraints.new("COPY_TRANSFORMS")
        con.name = f"ARP_ADD_{entry['name']}"
        con.target = arm
        con.subtarget = entry["name"]
        # Blender >= 5 renamed the ADD mix mode to AFTER; 4.x uses ADD.
        try:
            con.mix_mode = "ADD"
        except TypeError:
            con.mix_mode = "AFTER"
        con.target_space = "LOCAL"
        con.owner_space = "LOCAL"

    # Spline IK chains driven by their curve objects.
    for spline_def in skeleton.get("spline_ik", []):
        chain = spline_def["bones"]
        curve_obj = spline_curves.get(chain[0]) if chain else None
        if curve_obj is None or chain[0] not in pose_bones:
            continue
        con = pose_bones[chain[0]].constraints.new("SPLINE_IK")
        con.name = f"ARP_SPLINE_{chain[0]}"
        con.target = curve_obj
        con.chain_count = int(spline_def.get("chain_count", len(chain)))
        for prop, value in (("use_curve_radius", True), ("use_chain_offset", False)):
            try:
                setattr(con, prop, value)
            except Exception:
                pass

    # Breast controls drive breast deform bones (world copy at rest).
    for entry in skeleton.get("breast_controls", []):
        target_name = entry.get("target_deform")
        if target_name in pose_bones and entry["name"] in pose_bones:
            con = pose_bones[target_name].constraints.new("COPY_TRANSFORMS")
            con.name = f"ARP_BREAST_{entry['name']}"
            con.target = arm
            con.subtarget = entry["name"]
            con.owner_space = "WORLD"
            con.target_space = "WORLD"
            con.mix_mode = "REPLACE"

    # Auto-eyelids: damped-track eyes + lid drivers from eye rotation.
    try:
        auto_eyelids(arm)
    except Exception:
        pass

    # Wing fold drivers (bird wings): fold prop drives wing controls.
    try:
        setup_wing_fold_drivers(arm)
    except Exception:
        pass

    # Kilt bones: Limit Distance to their leg.
    for kb in kilt_data.get("bones", []):
        if kb["name"] not in pose_bones or kb.get("leg") not in pose_bones:
            continue
        con = pose_bones[kb["name"]].constraints.new("LIMIT_DISTANCE")
        con.name = f"ARP_KILT_{kb['name']}"
        con.target = arm
        con.subtarget = kb["leg"]
        con.distance = float(kb.get("distance", 0.3))

    for ik_def, con in ik_constraints:
        _calibrate_pole_angle(arm, ik_def, con)

    # Rig convention: XYZ Euler on controls (Blender 5 pose bones default
    # to QUATERNION, which makes rotation_euler writes inert).
    for pb in pose_bones:
        if pb.name.startswith("c_"):
            pb.rotation_mode = "XYZ"

    _make_custom_shapes(arm)
    set_mode(arm, "OBJECT")
    try:
        arm.data.display_type = "BBONE"
    except Exception:
        pass
    set_active(arm)
    return arm


def set_reference_visibility(arm, show: bool) -> None:
    set_collection_visibility(arm, {"Reference": bool(show)})
    if show:
        set_mode(arm, "EDIT")
        for eb in arm.data.edit_bones:
            eb.select = is_ref_name(eb.name)
    else:
        set_mode(arm, "OBJECT")


# ---------------------------------------------------------------------------
# Smart (host subset): snap reference endpoints to the mesh surface,
# mirror left references onto right. The geometric solver itself is Rust.
# ---------------------------------------------------------------------------

def _mesh_triangles_objects(mesh_objects):
    return [o for o in mesh_objects if o.type == "MESH"]


def snap_refs_to_surface(arm, mesh_objects, inward: float = 0.04):
    meshes = _mesh_triangles_objects(mesh_objects)
    if not meshes:
        raise RuntimeError("Smart snap needs at least one mesh object")
    depsgraph = bpy.context.evaluated_depsgraph_get()
    # Character centroid from mesh bound boxes (world space).
    points = []
    for obj in meshes:
        for corner in obj.bound_box:
            points.append(obj.matrix_world @ Vector(corner))
    centroid = sum(points, Vector((0.0, 0.0, 0.0))) / max(1, len(points))

    arm_inv = arm.matrix_world.inverted()
    updates = {}
    for bone in arm.data.bones:
        if not is_ref_name(bone.name):
            continue
        for attr in ("head_local", "tail_local"):
            world_pt = arm.matrix_world @ getattr(bone, attr)
            outward = world_pt - centroid
            outward.z = 0.0
            if outward.length < 1e-4:
                outward = Vector((0.0, -1.0, 0.0))
            outward.normalize()
            origin = world_pt + outward * 0.6
            hit_result = bpy.context.scene.ray_cast(depsgraph, origin, -outward)
            hit, location, normal = hit_result[0], hit_result[1], hit_result[2]
            if hit:
                center = location - Vector(normal) * inward
                updates[(bone.name, attr)] = arm_inv @ center

    set_mode(arm, "EDIT")
    for bone in arm.data.edit_bones:
        for attr in ("head", "tail"):
            key = (bone.name, f"{attr}_local")
            if key in updates:
                setattr(bone, attr, updates[key])
    set_mode(arm, "OBJECT")
    return arm


def mirror_refs(arm) -> None:
    set_mode(arm, "EDIT")
    edit_bones = arm.data.edit_bones
    for eb in list(edit_bones):
        if not eb.name.endswith(".l") or not is_ref_name(eb.name):
            continue
        base, _ = split_side(eb.name)
        right_name = f"{base}.r"
        right = edit_bones.get(right_name)
        if right is None:
            continue
        right.head = Vector((-eb.head.x, eb.head.y, eb.head.z))
        right.tail = Vector((-eb.tail.x, eb.tail.y, eb.tail.z))
        right.parent = edit_bones.get(f"{split_side(eb.parent.name)[0]}.r") if eb.parent else None
    set_mode(arm, "OBJECT")


# ---------------------------------------------------------------------------
# Phase-2 systems: spline curves, bendy bones, additive/kilt data is
# realized in match_to_rig; below are the operator-facing helpers.
# ---------------------------------------------------------------------------

def _make_spline_curves(arm, skeleton: dict) -> dict:
    """Create (or replace) curve objects for spline-IK chains.

    Returns {first_chain_bone_name: curve_object}."""
    result = {}
    for spline_def in skeleton.get("spline_ik", []):
        chain = spline_def["bones"]
        if not chain:
            continue
        obj_name = f"{arm.name}_{chain[0].split('.')[0]}_curve"
        existing = bpy.data.objects.get(obj_name)
        if existing is not None:
            bpy.data.objects.remove(existing, do_unlink=True)
        curve = bpy.data.curves.new(obj_name, type="CURVE")
        curve.dimensions = "3D"
        spline = curve.splines.new("POLY")
        points = spline_def["curve_points"]
        spline.points.add(max(0, len(points) - 1))
        for i, point in enumerate(points):
            spline.points[i].co = (float(point[0]), float(point[1]), float(point[2]), 1.0)
        obj = bpy.data.objects.new(obj_name, curve)
        bpy.context.scene.collection.objects.link(obj)
        obj.hide_render = True
        result[chain[0]] = obj
    return result


def apply_bendy(arm) -> int:
    """Apply Rust bendy segment suggestions as B-Bone segment counts,
    with eased handles on the pose bones when available."""
    skeleton = load_skeleton(active_preset(arm), active_spine_count(arm))
    entries = skeleton.get("bendy", [])
    set_mode(arm, "EDIT")
    count = 0
    for entry in entries:
        eb = arm.data.edit_bones.get(entry["bone"])
        if eb is not None:
            eb.bbone_segments = int(entry.get("segments", 8))
            for handle_attr in ("bbone_handle_type_start", "bbone_handle_type_end"):
                try:
                    setattr(eb, handle_attr, "TANGENT")
                except Exception:
                    pass
            count += 1
    set_mode(arm, "POSE")
    for entry in entries:
        pb = arm.pose.bones.get(entry["bone"])
        if pb is None:
            continue
        for attr, value in (
            ("bbone_use_ease_in", True),
            ("bbone_use_ease_out", True),
            ("bbone_ease_in", 0.5),
            ("bbone_ease_out", 0.5),
        ):
            try:
                setattr(pb, attr, value)
            except Exception:
                pass
    set_mode(arm, "OBJECT")
    return count


def apply_foot_roll(arm, side: str, heel_roll: float = 0.0, bank: float = 0.0,
                    toes_lift: float = 0.0, break_angle: float = 0.4,
                    overshoot: float = 0.0) -> bool:
    """Apply foot-roll amounts to the foot-roll controls (pose-space)."""
    set_mode(arm, "POSE")
    pose_bones = arm.pose.bones
    applied = False
    foot01 = pose_bones.get(f"c_foot_01.{side}")
    if foot01 is not None:
        foot01.rotation_mode = "XYZ"
        foot01.rotation_euler.x += float(heel_roll)
        foot01.rotation_euler.z += float(bank) * 0.5
        applied = True
    cursor = pose_bones.get(f"c_foot_roll_cursor.{side}")
    if cursor is not None:
        cursor.rotation_euler.z = float(bank)
    # FK foot pitch so foot roll also works in FK mode.
    foot_fk = pose_bones.get(f"c_foot_fk.{side}")
    if foot_fk is not None:
        foot_fk.rotation_mode = "XYZ"
        foot_fk.rotation_euler.x += float(heel_roll)
        applied = True
    toes = pose_bones.get(f"c_toes_ik.{side}")
    if toes is not None:
        toes.rotation_mode = "XYZ"
        # Toe break: past the break angle, overshoot curls the toes more.
        extra = max(0.0, float(heel_roll) - float(break_angle)) * float(overshoot)
        toes.rotation_euler.x += float(toes_lift) + extra
        applied = True
    bpy.context.view_layer.update()
    set_mode(arm, "OBJECT")
    return applied


def soft_ik_distance(distance: float, max_length: float, softness: float) -> float:
    """Python port of Rust `kinematics::soft_ik_distance`."""
    if max_length <= 0.0 or distance <= 0.0:
        return 0.0
    s = max(0.0, min(0.95, float(softness)))
    reach = min(distance, max_length)
    if s <= 0.0:
        return reach
    hinge = (1.0 - s) * max_length
    if reach <= hinge:
        return reach
    return hinge + (reach - hinge) * (1.0 - s)


def apply_soft_ik(arm, softness: float = 0.15) -> int:
    """Pull each IK target back under Soft IK limits (current pose).

    Edits the target control's pose matrix nums so the chain never fully
    straightens; returns how many targets were adjusted. Keyframe the
    result to bake Soft IK into an action.
    """
    skeleton = load_skeleton(active_preset(arm))
    set_mode(arm, "POSE")
    bpy.context.view_layer.update()
    adjusted = 0
    pose_bones = arm.pose.bones
    for ik_def in skeleton.get("ik", []):
        chain_root = ik_def["chain_root"]
        chain_bone = ik_def.get("chain_bone")
        target_name = ik_def["target"]
        if chain_root not in pose_bones or target_name not in pose_bones:
            continue
        max_length = arm.data.bones[chain_root].length
        if chain_bone and chain_bone in arm.data.bones:
            max_length += arm.data.bones[chain_bone].length
        root_pb = pose_bones[chain_root]
        target_pb = pose_bones[target_name]
        bpy.context.view_layer.update()
        root_pos = root_pb.matrix.to_translation()
        target_pos = target_pb.matrix.to_translation()
        delta = target_pos - root_pos
        dist = delta.length
        allowed = soft_ik_distance(dist, max_length, softness)
        if dist > 1e-6 and allowed < dist - 1e-6:
            desired = root_pos + delta.normalized() * allowed
            rotation = target_pb.matrix.to_quaternion().to_matrix().to_4x4()
            target_pb.matrix = Matrix.Translation(desired) @ rotation
            adjusted += 1
    bpy.context.view_layer.update()
    set_mode(arm, "OBJECT")
    return adjusted


FACE_FIT_PROP = "arpc_face_bones"


def apply_face_fit(arm):
    """Re-place facial bones that Prepare Face fitted to the mesh (stored on the armature), in EDIT mode.

    Match to Rig rebuilds the facial bones from the preset layout; without this a re-match would drop the fit.
    """
    raw = arm.get(FACE_FIT_PROP)
    if not raw:
        return []
    try:
        places = json.loads(raw)
    except ValueError:
        return []
    moved = []
    for name, (head, tail) in places.items():
        eb = arm.data.edit_bones.get(name)
        if eb is not None:
            eb.head = head
            eb.tail = tail
            moved.append(name)
    return moved


def ensure_facial_shape_keys(mesh_obj, names=None, preset: str = "human"):
    """Create the canonical facial shape keys on a mesh (Basis first)."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        return []
    if names is None:
        names = load_skeleton(preset).get("facial_shape_keys", [])
    if mesh_obj.data.shape_keys is None:
        mesh_obj.shape_key_add(name="Basis")
    created = []
    existing = {kb.name for kb in mesh_obj.data.shape_keys.key_blocks}
    for name in names:
        if name not in existing:
            mesh_obj.shape_key_add(name=name, from_mix=False)  # an active key must not leak into a new one
            created.append(name)
    return created


def load_picker_layout(arm, override_path: str = ""):
    """Picker groups: user JSON override if given, else the Rust layout."""
    if override_path and os.path.exists(override_path):
        with open(override_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        groups = data.get("groups", data) if isinstance(data, dict) else data
        return [
            {
                "name": g.get("name", "Custom"),
                "buttons": [
                    {"label": b.get("label", b.get("bone", "")), "bone": b.get("bone", "")}
                    for b in g.get("buttons", [])
                ],
            }
            for g in groups
        ]
    skeleton = load_skeleton(active_preset(arm), active_spine_count(arm))
    return skeleton.get("picker", {}).get("groups", [])


# ---------------------------------------------------------------------------
# Live Soft IK plumbing (helper empties + drivers) and stretch drivers
# ---------------------------------------------------------------------------

def _driver_var(driver, var_name, obj=None, channel=None, prop_path=None, bone_target=None):
    var = driver.variables.new()
    var.name = var_name
    target = var.targets[0]
    if prop_path is not None:
        var.type = "SINGLE_PROP"
        target.id = obj
        target.bone_target = ""
        target.data_path = prop_path
    else:
        var.type = "TRANSFORMS"
        target.id = obj
        target.transform_type = channel
        target.transform_space = "WORLD_SPACE"
        # Bone targets read evaluated pose matrices; constrained empties
        # would report their (zero) basis location instead.
        target.bone_target = bone_target or ""
    return var


def _dist_expr():
    return "sqrt((tx-rx)*(tx-rx)+(ty-ry)*(ty-ry)+(tz-rz)*(tz-rz))"


def _add_root_raw_vars(driver, arm, root_bone, target_bone, names=("rx", "ry", "rz", "tx", "ty", "tz")):
    for var_name, channel in zip(names[:3], ("LOC_X", "LOC_Y", "LOC_Z")):
        _driver_var(driver, var_name, arm, channel=channel, bone_target=root_bone)
    for var_name, channel in zip(names[3:], ("LOC_X", "LOC_Y", "LOC_Z")):
        _driver_var(driver, var_name, arm, channel=channel, bone_target=target_bone)


def _make_copy_empty(name, arm, subtarget):
    existing = bpy.data.objects.get(name)
    if existing is not None:
        bpy.data.objects.remove(existing, do_unlink=True)
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_type = "SPHERE"
    obj.empty_display_size = 0.03
    obj.hide_render = True
    bpy.context.scene.collection.objects.link(obj)
    con = obj.constraints.new("COPY_TRANSFORMS")
    con.target = arm
    con.subtarget = subtarget
    con.owner_space = "WORLD"
    con.target_space = "WORLD"
    con.mix_mode = "REPLACE"
    return obj


def _make_soft_empty(name, root_bone, raw_bone, arm, target_bone, max_len):
    existing = bpy.data.objects.get(name)
    if existing is not None:
        bpy.data.objects.remove(existing, do_unlink=True)
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_type = "SPHERE"
    obj.empty_display_size = 0.035
    obj.hide_render = True
    bpy.context.scene.collection.objects.link(obj)
    # Short single-letter variables + compact algebra keep the expression
    # well under Blender's driver-expression length limit:
    # adj = (1-s)*(min(d,M) + s*M), factor = adj/d when d > (1-s)*M.
    dist = "sqrt((d-a)*(d-a)+(e-b)*(e-b)+(f-c)*(f-c))"
    m_lit = f"{max_len:.4f}"
    hinge = f"((1-s)*{m_lit})"
    factor = f"(((1-s)*(min({dist},{m_lit})+s*{m_lit}))/{dist} if {dist}>{hinge} else 1.0)"
    for axis, (r_comp, t_comp) in enumerate((("a", "d"), ("b", "e"), ("c", "f"))):
        fcurve = obj.driver_add("location", axis)
        driver = fcurve.driver
        driver.type = "SCRIPTED"
        _add_root_raw_vars(driver, arm, root_bone, raw_bone, names=("a", "b", "c", "d", "e", "f"))
        _driver_var(driver, "s", arm, prop_path=f'pose.bones["{target_bone}"]["arp_soft_ik"]')
        driver.expression = f"{r_comp}+({t_comp}-{r_comp})*{factor}"
    return obj


def _add_stretch_driver(pose_bone, arm, root_bone, target_bone, stretch_ctrl, rest_len):
    fcurve = pose_bone.driver_add("scale", 1)
    driver = fcurve.driver
    driver.type = "SCRIPTED"
    _add_root_raw_vars(driver, arm, root_bone, target_bone)
    _driver_var(driver, "s", arm, prop_path=f'pose.bones["{stretch_ctrl}"]["arp_stretch_amount"]')
    dist = _dist_expr()
    driver.expression = (
        f"1.0 + s * max(0.0, min(2.0, ({dist} - {rest_len:.6f}) / {rest_len:.6f}))"
    )


# ---------------------------------------------------------------------------
# Wing fold, extended foot roll, bendy ease
# ---------------------------------------------------------------------------

def setup_wing_fold_drivers(arm) -> int:
    """Driver-based wing fold: `arp_wing_fold` prop on c_wing_arm.*
    drives forearm/hand pitch (replaces manual rotation posing)."""
    pose_bones = arm.pose.bones
    count = 0
    for side in ("l", "r"):
        arm_ctrl = pose_bones.get(f"c_wing_arm.{side}")
        if arm_ctrl is None:
            continue
        arm_ctrl["arp_wing_fold"] = 0.0
        for bone_name, factor in ((f"c_wing_forearm.{side}", 0.8), (f"c_wing_hand.{side}", 0.5)):
            pb = pose_bones.get(bone_name)
            if pb is None:
                continue
            pb.rotation_mode = "XYZ"
            driver = pb.driver_add("rotation_euler", 0).driver
            driver.type = "SCRIPTED"
            var = driver.variables.new()
            var.name = "f"
            var.type = "SINGLE_PROP"
            target = var.targets[0]
            target.id = arm
            target.bone_target = ""
            target.data_path = f'pose.bones["c_wing_arm.{side}"]["arp_wing_fold"]'
            driver.expression = f"f*{factor}"
            count += 1
    return count


def apply_wing_fold(arm, side: str, amount: float) -> bool:
    set_mode(arm, "POSE")
    applied = False
    pose_bones = arm.pose.bones
    arm_ctrl = pose_bones.get(f"c_wing_arm.{side}")
    if arm_ctrl is not None and "arp_wing_fold" in arm_ctrl:
        arm_ctrl["arp_wing_fold"] = float(amount)
        arm.update_tag()
        applied = True
    else:
        for bone_name, factor in ((f"c_wing_forearm.{side}", 0.8), (f"c_wing_hand.{side}", 0.5)):
            pb = pose_bones.get(bone_name)
            if pb is not None:
                pb.rotation_mode = "XYZ"
                pb.rotation_euler.x += float(amount) * factor
                applied = True
    bpy.context.view_layer.update()
    set_mode(arm, "OBJECT")
    return applied


# ---------------------------------------------------------------------------
# Smart markers (host UI subset): empties + Go solver + voxel fingers
# ---------------------------------------------------------------------------

MARKER_COLLECTION = "ARP Markers"

# Joint key -> (reference bone, is_tail) drives, mirrored from Rust smart.rs.
def _smart_endpoints(joint: str):
    if "#" in joint:
        bone, end = joint.split("#", 1)
        return [(bone, end == "tail")]
    side = ".l" if joint.endswith(".l") else ".r" if joint.endswith(".r") else ".x"
    base = joint
    for suffix in (".l", ".r", ".x"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    table = {
        "pelvis": [("root_ref", False)],
        "navel": [("root_ref", True), ("spine_01_ref", False)],
        "waist": [("root_ref", True), ("spine_01_ref", False)],
        "chest": [("spine_02_ref", True), ("spine_03_ref", False)],
        "neck_base": [("spine_03_ref", True), ("neck_ref", False)],
        "head_base": [("neck_ref", True), ("head_ref", False)],
        "head_top": [("head_ref", True)],
        "shoulder": [("shoulder_ref", True), ("arm_ref", False)],
        "elbow": [("arm_ref", True), ("forearm_ref", False)],
        "wrist": [("forearm_ref", True), ("hand_ref", False)],
        "hand_end": [("hand_ref", True)],
        "hip": [("thigh_ref", False)],
        "knee": [("thigh_ref", True), ("leg_ref", False)],
        "ankle": [("leg_ref", True), ("foot_ref", False)],
        "ball": [("foot_ref", True), ("toes_ref", False)],
        "toe_tip": [("toes_ref", True)],
        "eye": [("eye_ref", False)],
        "jaw": [("jawbone_ref", False)],
        "brow": [("brow_ref", False)],
    }
    return [(f"{bone}{side}", tail) for bone, tail in table.get(base, [])]


def _marker_collection():
    col = bpy.data.collections.get(MARKER_COLLECTION)
    if col is None:
        col = bpy.data.collections.new(MARKER_COLLECTION)
        bpy.context.scene.collection.children.link(col)
    return col


def frame_selected_front(mesh_objects) -> None:
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    for obj in mesh_objects:
        obj.select_set(True)
    if mesh_objects:
        bpy.context.view_layer.objects.active = mesh_objects[0]
    try:
        bpy.ops.view3d.view_selected()
    except Exception:
        pass  # headless: no 3D view region


def turn_armature(arm, quarter_steps: int = 1) -> float:
    import math as _math

    arm.rotation_euler.z += int(quarter_steps) * (_math.pi / 2.0)
    bpy.context.view_layer.update()
    return arm.rotation_euler.z


def add_marker(arm, joint: str, world_point=None, depth: float = 0.08, locked: bool = False):
    if world_point is None:
        world_point = bpy.context.scene.cursor.location.copy()
    point = Vector(world_point)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    origin = point + Vector((0.0, 0.0, 2.0))
    result = bpy.context.scene.ray_cast(depsgraph, origin, Vector((0.0, 0.0, -1.0)))
    if result[0]:
        location, normal = Vector(result[1]), Vector(result[2])
        center = location - normal * (float(depth) * 0.5)
    else:
        center = point
    return _place_marker(arm, joint, center, depth, locked)


def _place_marker(arm, joint, center, depth, locked):
    # Marker names can collide across characters or with unrelated scene objects.
    obj = next((m for m in list_markers(arm) if m["arp_joint"] == joint), None)
    if obj is None:
        obj = bpy.data.objects.new(f"marker_{joint}", None)
        _marker_collection().objects.link(obj)
    obj.empty_display_type = "SPHERE"
    obj.empty_display_size = 0.035
    obj.hide_render = True
    obj.location = center
    obj["arp_joint"] = joint
    obj["arp_depth"] = float(depth)
    obj["arp_locked"] = bool(locked)
    obj["arp_arm"] = arm.name
    return obj


def list_markers(arm=None):
    markers = []
    for obj in bpy.data.objects:
        if obj.type == "EMPTY" and "arp_joint" in obj:
            if arm is None or obj.get("arp_arm") == arm.name:
                markers.append(obj)
    return markers


def mirror_markers(arm):
    created = []
    arm_inv = arm.matrix_world.inverted()
    markers = {m["arp_joint"]: m for m in list_markers(arm)}
    for joint, marker in markers.items():
        bone, sep, endpoint = joint.partition("#")
        if not bone.endswith(".l"):
            continue
        mirrored_joint = bone[:-2] + ".r" + sep + endpoint
        existing = markers.get(mirrored_joint)
        if existing is not None and existing.get("arp_locked", False):
            continue
        local = arm_inv @ marker.location
        world = arm.matrix_world @ Vector((-local.x, local.y, local.z))
        # The original location already includes the depth adjustment.
        created.append(_place_marker(arm, mirrored_joint, world, marker.get("arp_depth", 0.08),
                                     marker.get("arp_locked", False)))
    return created


def solve_from_markers(arm) -> int:
    drives = {}
    arm_inv = arm.matrix_world.inverted()
    # Locked markers take precedence when aliases drive the same endpoint.
    for marker in sorted(list_markers(arm), key=lambda m: (bool(m.get("arp_locked")), "#" in m["arp_joint"])):
        local = arm_inv @ marker.location
        for bone_name, is_tail in _smart_endpoints(marker["arp_joint"]):
            drives[(bone_name, is_tail)] = local
    if not drives:
        return 0
    set_mode(arm, "EDIT")
    edit_bones = arm.data.edit_bones
    for bone_name, is_tail in drives:
        eb = edit_bones.get(bone_name)
        if eb is None:
            continue
        if is_tail:
            eb.tail = drives[(bone_name, True)]
        else:
            eb.head = drives[(bone_name, False)]
    # Chain follow: undriven child heads follow driven parent tails.
    for eb in edit_bones:
        if (eb.name, False) in drives or eb.parent is None:
            continue
        if (eb.parent.name, True) in drives:
            eb.head = drives[(eb.parent.name, True)]
    set_mode(arm, "OBJECT")
    return len(drives)


def _voxel_fingers(points, voxel_size: float, origin: Vector):
    """Python port of Rust `smart::detect_fingers` (voxel components)."""
    from collections import defaultdict, deque

    if not points or voxel_size <= 0:
        return []
    cells = defaultdict(list)
    for p in points:
        key = (int(p.x // voxel_size), int(p.y // voxel_size), int(p.z // voxel_size))
        cells[key].append(p)
    keys = set(cells)
    visited = set()
    components = []
    for start in sorted(keys):
        if start in visited:
            continue
        queue = deque([start])
        visited.add(start)
        comp = []
        while queue:
            cell = queue.popleft()
            comp.append(cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        n = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                        if n in keys and n not in visited:
                            visited.add(n)
                            queue.append(n)
        components.append(comp)
    components.sort(key=len, reverse=True)
    fingers = []
    for comp in components[:5]:
        pts = [p for cell in comp for p in cells[cell]]
        centroid = sum(pts, Vector((0.0, 0.0, 0.0))) / len(pts)
        tip = max(pts, key=lambda p: (p - origin).length_squared)
        direction = tip - origin
        fingers.append({
            "centroid": centroid,
            "tip": tip,
            "direction": direction.normalized() if direction.length > 1e-6 else direction,
            "is_thumb": False,
        })
    if len(fingers) >= 2:
        mean = sum((f["direction"] for f in fingers), Vector((0.0, 0.0, 0.0))) / len(fingers)
        if mean.length > 1e-6:
            mean.normalize()
            worst = min(range(len(fingers)), key=lambda i: fingers[i]["direction"].dot(mean))
            fingers[worst]["is_thumb"] = True
    return fingers


def detect_fingers_on_mesh(arm, mesh_obj, voxel_size: float = 0.02) -> int:
    """Position finger reference bones from voxel-centroid detection."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        return 0
    world_verts = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
    arm_inv = arm.matrix_world.inverted()
    total = 0
    set_mode(arm, "EDIT")
    edit_bones = arm.data.edit_bones
    for side in ("l", "r"):
        hand_ref = edit_bones.get(f"hand_ref.{side}")
        if hand_ref is None:
            continue
        hand_world = arm.matrix_world @ hand_ref.tail
        pts = [p for p in world_verts if (p - hand_world).length < 0.35]
        fingers = _voxel_fingers(pts, voxel_size, hand_world)
        if not fingers:
            continue
        total += len(fingers)
        thumb = next((f for f in fingers if f["is_thumb"]), None)
        rest = [f for f in fingers if f is not thumb]
        rest.sort(key=lambda f: f["centroid"].x if side == "l" else -f["centroid"].x)
        ordered = ([thumb] if thumb else []) + rest
        names = ["thumb", "index", "middle", "ring", "pinky"]
        for finger_name, finger in zip(names, ordered):
            base = finger["centroid"]
            tip = finger["tip"]
            joints = [base.lerp(tip, t) for t in (0.34, 0.67, 1.0)]
            points = [arm_inv @ base] + [arm_inv @ j for j in joints]
            prev = ref_name = None
            for index in range(3):
                if index == 0 and finger_name != "thumb":
                    ref_name = f"{finger_name}1_base_ref.{side}"
                else:
                    ref_name = f"{finger_name}{index + 1}_ref.{side}"
                eb = edit_bones.get(ref_name)
                if eb is None:
                    continue
                eb.head = points[index]
                eb.tail = points[index + 1]
                prev = ref_name
    set_mode(arm, "OBJECT")
    return total


# ---------------------------------------------------------------------------
# Remap (live bake), Quick Rig (live), Check/Fix, actions, custom limbs
# ---------------------------------------------------------------------------

def _norm_mapping(name: str) -> str:
    base = name
    for suffix in (".l", ".r", ".x"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    if base.startswith("c_"):
        base = base[2:]
    if base.startswith("cc_"):
        base = base[3:]
    for suffix in ("_l", "_r"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    for suffix in ("_stretch", "_twist", "_bend", "_pole", "_ik", "_fk", "_ref"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base.replace("_", "").lower()


def _side_key(name: str) -> str:
    lower = name.lower()
    if lower.startswith("left") or lower.endswith("_l") or name.endswith(".l"):
        side = "l"
    elif lower.startswith("right") or lower.endswith("_r") or name.endswith(".r"):
        side = "r"
    else:
        side = "x"
    norm = _norm_mapping(name)
    canon = {
        "hips": "root", "pelvis": "root", "spine": "spine01", "spine1": "spine01",
        "spine2": "spine02", "chest": "spine02", "spine3": "spine03",
        "upperchest": "spine03", "neck1": "neck",
        "leftuparm": "arm", "leftarm": "arm", "upperarm": "arm",
        "leftforearm": "forearm", "lowerarm": "forearm",
        "lefthand": "hand", "leftupleg": "thigh", "leftthigh": "thigh",
        "upperleg": "thigh", "leftleg": "leg", "lowerleg": "leg",
        "calf": "leg", "shin": "leg", "leftfoot": "foot", "lefttoes": "toes01",
        "ball": "toes01",
    }.get(norm, norm)
    if canon.startswith("left"):
        canon = canon[4:]
    elif canon.startswith("right"):
        canon = canon[5:]
    return f"{canon}.{side}"


def auto_map_bones(source_names, target_names):
    targets = {}
    for target in target_names:
        targets.setdefault(_side_key(target), target)
    mapping = []
    unmapped = []
    for source in source_names:
        if source in target_names:
            mapping.append((source, source))
        elif _side_key(source) in targets:
            mapping.append((source, targets[_side_key(source)]))
        else:
            unmapped.append(source)
    return mapping, unmapped


def remap_bake(source_arm, target_arm, frame_start: int, frame_end: int) -> int:
    """Bake retargeted world-delta motion onto the target's deform bones.

    Assumes both armatures share world orientation at rest (identity
    object transforms relative to each other). Deform copy constraints on
    the target are disabled during the bake and left disabled (the target
    becomes a baked deform rig); restore influences to re-enable live IK/FK.
    """
    source_names = [b.name for b in source_arm.data.bones if b.use_deform]
    target_names = [b.name for b in target_arm.data.bones if b.use_deform]
    mapping, _unmapped = auto_map_bones(source_names, target_names)
    disabled = []
    for name in target_names:
        pb = target_arm.pose.bones.get(name)
        if pb is None:
            continue
        pb.rotation_mode = "QUATERNION"
        for con in pb.constraints:
            disabled.append((con, con.influence))
            con.influence = 0.0
    scene = bpy.context.scene
    for frame in range(int(frame_start), int(frame_end) + 1):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        for source_name, target_name in mapping:
            src_pb = source_arm.pose.bones.get(source_name)
            dst_pb = target_arm.pose.bones.get(target_name)
            if src_pb is None or dst_pb is None:
                continue
            src_rest = source_arm.data.bones[source_name].matrix_local
            dst_rest = target_arm.data.bones[target_name].matrix_local
            dst_pb.matrix = src_pb.matrix @ src_rest.inverted() @ dst_rest
            dst_pb.keyframe_insert(data_path="location", frame=frame)
            dst_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            dst_pb.keyframe_insert(data_path="scale", frame=frame)
        bpy.context.view_layer.update()
    return len(mapping)


def quickrig_convert_name(existing: str):
    norm = _norm_mapping(existing)
    lower = existing.lower()
    if lower.startswith("left") or lower.endswith("_l") or existing.endswith(".l"):
        side = "l"
    elif lower.startswith("right") or lower.endswith("_r") or existing.endswith(".r"):
        side = "r"
    elif existing.endswith(".x"):
        side = "x"
    else:
        side = ""
    core = norm
    for prefix in ("left", "right"):
        if core.startswith(prefix):
            core = core[len(prefix):]
            break
    if core.startswith("hand") and len(core) > 4 and not core.startswith("hand"):
        core = core[4:]
    finger_core = core[4:] if core.startswith("hand") and any(core[4:].startswith(f) for f in ("thumb", "index", "middle", "ring", "pinky")) else core
    table = {
        "hips": "root.x", "pelvis": "root.x", "root": "root.x",
        "spine": "spine_01.x", "spine1": "spine_01.x",
        "spine2": "spine_02.x", "chest": "spine_02.x",
        "spine3": "spine_03.x", "upperchest": "spine_03.x",
        "neck": "neck.x", "neck1": "neck.x", "head": "head.x",
        "jaw": "jawbone.x", "jawbone": "jawbone.x",
    }
    if core in table:
        return table[core]
    suffix = f".{side}" if side else ""
    base_table = {
        "clavicle": "shoulder", "shoulder": "shoulder",
        "upperarm": "arm_stretch", "arm": "arm_stretch", "uparm": "arm_stretch",
        "lowerarm": "forearm_stretch", "forearm": "forearm_stretch",
        "hand": "hand",
        "upperleg": "thigh_stretch", "upleg": "thigh_stretch", "thigh": "thigh_stretch",
        "lowerleg": "leg_stretch", "leg": "leg_stretch", "calf": "leg_stretch", "shin": "leg_stretch",
        "foot": "foot", "toes": "toes_01", "toe": "toes_01", "ball": "toes_01",
        "eye": "eye",
    }
    if core in base_table:
        return f"{base_table[core]}{suffix}"
    for finger in ("thumb", "index", "middle", "ring", "pinky", "little"):
        if finger_core.startswith(finger):
            rest = finger_core[len(finger):]
            digits = ""
            for ch in rest:
                if ch.isdigit():
                    digits += ch
                else:
                    break
            idx = int(digits) if digits else 1
            canonical = "pinky" if finger == "little" else finger
            return f"{canonical}{max(1, idx)}{suffix}"
    if core.startswith("tail"):
        digits = "".join(ch for ch in core[4:] if ch.isdigit())
        return f"tail_{int(digits) if digits else 1:02}.x"
    return None


def quickrig_convert(arm, mesh_objects) -> int:
    set_mode(arm, "EDIT")
    rename_map = {}
    used = {b.name for b in arm.data.edit_bones}
    for eb in list(arm.data.edit_bones):
        new_name = quickrig_convert_name(eb.name)
        if new_name and new_name != eb.name and new_name not in used:
            rename_map[eb.name] = new_name
            used.discard(eb.name)
            used.add(new_name)
            eb.name = new_name
    set_mode(arm, "OBJECT")
    for mesh_obj in mesh_objects:
        if mesh_obj.type != "MESH":
            continue
        for group in mesh_obj.vertex_groups:
            if group.name in rename_map:
                group.name = rename_map[group.name]
    return len(rename_map)


def quickrig_preserve(arm) -> int:
    deform = [b for b in arm.data.bones if b.use_deform]
    set_mode(arm, "EDIT")
    created = 0
    new_controls = {}
    for bone in deform:
        control_name = f"c_{bone.name}"
        if control_name in arm.data.edit_bones:
            continue
        eb = arm.data.edit_bones.new(control_name)
        eb.head = bone.head_local.copy() if hasattr(bone, "head_local") else bone.head.copy()
        # Edit-bone coordinates come from the matching edit bone.
        src_eb = arm.data.edit_bones.get(bone.name)
        if src_eb is not None:
            eb.head = src_eb.head.copy()
            eb.tail = src_eb.tail.copy()
        eb.use_deform = False
        new_controls[bone.name] = eb
        created += 1
    for bone in deform:
        eb = new_controls.get(bone.name)
        if eb is None:
            continue
        if bone.parent is not None and f"c_{bone.parent.name}" in arm.data.edit_bones:
            eb.parent = arm.data.edit_bones[f"c_{bone.parent.name}"]
        elif "c_pos" in arm.data.edit_bones:
            eb.parent = arm.data.edit_bones["c_pos"]
        assign_collection(arm, eb, {}, "Main")
    set_mode(arm, "POSE")
    for bone in deform:
        control_name = f"c_{bone.name}"
        if bone.name not in arm.pose.bones or control_name not in arm.pose.bones:
            continue
        con = arm.pose.bones[bone.name].constraints.new("COPY_TRANSFORMS")
        con.name = f"ARP_QR_{bone.name}"
        con.target = arm
        con.subtarget = control_name
        con.owner_space = "WORLD"
        con.target_space = "WORLD"
        con.mix_mode = "REPLACE"
        try:
            arm.pose.bones[control_name].custom_shape = None
        except Exception:
            pass
    set_mode(arm, "OBJECT")
    return created


def check_rig(arm):
    issues = []
    names = {b.name for b in arm.data.bones}
    for bone in arm.data.bones:
        if bone.use_deform and bone.parent is not None and bone.parent.name not in names:
            issues.append(f"deform bone '{bone.name}' has missing parent '{bone.parent.name}'")
        if (bone.tail_local - bone.head_local).length < 1e-4:
            issues.append(f"bone '{bone.name}' has (near-)zero length")
    for pb in arm.pose.bones:
        for con in pb.constraints:
            subtarget = getattr(con, "subtarget", "")
            if subtarget and subtarget not in names:
                issues.append(f"constraint '{con.name}' on '{pb.name}' targets missing bone '{subtarget}'")
            pole = getattr(con, "pole_subtarget", "")
            if pole and pole not in names:
                issues.append(f"constraint '{con.name}' on '{pb.name}' pole targets missing bone '{pole}'")
    return issues


def fix_rig(arm) -> int:
    names = {b.name for b in arm.data.bones}
    removed = 0
    set_mode(arm, "POSE")
    for pb in arm.pose.bones:
        for con in list(pb.constraints):
            subtarget = getattr(con, "subtarget", "")
            pole = getattr(con, "pole_subtarget", "")
            if (subtarget and subtarget not in names) or (pole and pole not in names):
                pb.constraints.remove(con)
                removed += 1
    set_mode(arm, "OBJECT")
    return removed


def assign_action(arm, action_name: str) -> bool:
    action = bpy.data.actions.get(action_name)
    if action is None:
        return False
    if not arm.animation_data:
        arm.animation_data_create()
    arm.animation_data.action = action
    return True


def _custom_limbs(arm):
    try:
        return json.loads(arm.get("arpc_custom_limbs", "[]"))
    except Exception:
        return []


def _save_custom_limbs(arm, limbs) -> None:
    arm["arpc_custom_limbs"] = json.dumps(limbs)


def add_custom_limb(arm, kind: str = "tail", side: str = "x") -> dict:
    if side == "both":
        records = [add_custom_limb(arm, kind, "l"), add_custom_limb(arm, kind, "r")]
        return records[0]
    suffix = f".{side}" if side in ("l", "r") else ".x"
    limbs = _custom_limbs(arm)
    index = 1 + max([r.get("index", 0) for r in limbs if r.get("kind") == kind and r.get("side") == side] + [0])
    directions = {"tail": Vector((0.0, 1.0, 0.25)), "ears": Vector((0.3, 0.0, 1.0)),
                  "spline": Vector((0.0, 0.0, 1.0)), "wings": Vector((1.0, 0.0, -0.2))}
    direction = directions.get(kind, Vector((0.0, 0.0, -1.0))).normalized()
    if side == "r":
        direction.x = -abs(direction.x)
    elif side == "l":
        direction.x = abs(direction.x)
    root_bone = arm.data.bones.get("c_root_master.x") or arm.data.bones.get("root.x")
    base = root_bone.head_local.copy() if root_bone is not None else Vector((0.0, 0.0, 1.0))
    if kind == "wings":
        base = Vector((0.08 if side != "r" else -0.08, -0.05, 1.2))
    deform_names = []
    control_names = []
    set_mode(arm, "EDIT")
    prev_deform = arm.data.edit_bones.get("root.x")
    prev_control = arm.data.edit_bones.get("c_root_master.x") or arm.data.edit_bones.get("c_pos")
    point = base.copy()
    for segment in range(1, 4):
        name = f"custom_{kind}{index:02}_{segment:02}{suffix}"
        control_name = f"c_{name}"
        tail = point + direction * 0.14
        eb = arm.data.edit_bones.new(name)
        eb.head = point.copy()
        eb.tail = tail.copy()
        eb.use_deform = True
        if prev_deform is not None:
            eb.parent = prev_deform
        assign_collection(arm, eb, {}, "Deform")
        cb = arm.data.edit_bones.new(control_name)
        cb.head = point.copy()
        cb.tail = tail.copy()
        cb.use_deform = False
        if prev_control is not None:
            cb.parent = prev_control
        assign_collection(arm, cb, {}, "Main")
        deform_names.append(name)
        control_names.append(control_name)
        prev_deform = eb
        prev_control = cb
        point = tail
    set_mode(arm, "POSE")
    for deform_name, control_name in zip(deform_names, control_names):
        con = arm.pose.bones[deform_name].constraints.new("COPY_TRANSFORMS")
        con.name = f"ARP_CUSTOM_{deform_name}"
        con.target = arm
        con.subtarget = control_name
        con.owner_space = "WORLD"
        con.target_space = "WORLD"
        con.mix_mode = "REPLACE"
        arm.pose.bones[control_name].rotation_mode = "XYZ"
    set_mode(arm, "OBJECT")
    record = {"kind": kind, "side": side, "index": index, "enabled": True,
              "deform": deform_names, "controls": control_names}
    limbs.append(record)
    _save_custom_limbs(arm, limbs)
    return record


def duplicate_custom_limb(arm) -> dict:
    limbs = _custom_limbs(arm)
    if not limbs:
        raise RuntimeError("No custom limb to duplicate")
    last = limbs[-1]
    return add_custom_limb(arm, last["kind"], last["side"])


def set_pose_bone_select(pb, selected: bool) -> None:
    """Blender 4.2–4.5 (`pb.bone.select`) and 5.x (`pb.select`) compatible setter."""
    if hasattr(pb, "select"):
        pb.select = selected
    else:
        pb.bone.select = selected


def pose_bone_selected(pb) -> bool:
    """Blender 4.2–4.5 (`pb.bone.select`) and 5.x (`pb.select`) compatible getter."""
    return bool(pb.select) if hasattr(pb, "select") else bool(pb.bone.select)


def set_pose_bone_hide(pb, hidden: bool) -> None:
    """Blender 4.2–4.5 (`pb.bone.hide`) and 5.x (`pb.hide`) compatible setter."""
    if hasattr(pb, "hide"):
        pb.hide = hidden
    else:
        pb.bone.hide = hidden


def is_pose_bone_hidden(pb) -> bool:
    """Blender 4.2–4.5 (`pb.bone.hide`) and 5.x (`pb.hide`) compatible getter."""
    return bool(pb.hide) if hasattr(pb, "hide") else bool(pb.bone.hide)


def toggle_custom_limb(arm, record_index: int = -1) -> bool:
    limbs = _custom_limbs(arm)
    if not limbs:
        raise RuntimeError("No custom limb to toggle")
    record = limbs[record_index]
    record["enabled"] = not record.get("enabled", True)
    _save_custom_limbs(arm, limbs)
    set_mode(arm, "POSE")
    for name in record["deform"] + record["controls"]:
        pb = arm.pose.bones.get(name)
        if pb is not None:
            set_pose_bone_hide(pb, not record["enabled"])
    set_mode(arm, "OBJECT")
    return bool(record["enabled"])


# ---------------------------------------------------------------------------
# Facial extras: auto-eyelids, blink pose, corrective shape keys
# ---------------------------------------------------------------------------

def auto_eyelids(arm) -> int:
    """Damped-track eye controls to the eye target; eyelid tops follow
    eye pitch by driver (auto-eyelid behavior, SPEC §8)."""
    pose_bones = arm.pose.bones
    count = 0
    for side in ("l", "r"):
        eye = pose_bones.get(f"c_eye.{side}")
        eyelid = pose_bones.get(f"c_eyelid_top.{side}")
        if eye is not None and "c_eye_target.x" in pose_bones:
            con = eye.constraints.new("DAMPED_TRACK")
            con.name = f"ARP_EYE_{side}"
            con.target = arm
            con.subtarget = "c_eye_target.x"
            try:
                con.track_axis = "TRACK_Y"
            except Exception:
                pass
            count += 1
        if eye is not None and eyelid is not None:
            eyelid.rotation_mode = "XYZ"
            eyelid["arp_blink"] = 0.0
            driver = eyelid.driver_add("rotation_euler", 0).driver
            driver.type = "SCRIPTED"
            var = driver.variables.new()
            var.name = "v"
            var.type = "SINGLE_PROP"
            target = var.targets[0]
            target.id = arm
            target.bone_target = ""
            target.data_path = f'pose.bones["c_eye.{side}"].rotation_euler[0]'
            blink_var = driver.variables.new()
            blink_var.name = "b"
            blink_var.type = "SINGLE_PROP"
            blink_target = blink_var.targets[0]
            blink_target.id = arm
            blink_target.bone_target = ""
            blink_target.data_path = f'pose.bones["c_eyelid_top.{side}"]["arp_blink"]'
            driver.expression = "v*0.5+b"
    return count


def apply_blink(arm, amount: float = 1.0) -> int:
    """Blink pose via the arp_blink prop added by auto-eyelids
    (additive to the eye-tracked lid rotation)."""
    set_mode(arm, "POSE")
    count = 0
    for side in ("l", "r"):
        pb = arm.pose.bones.get(f"c_eyelid_top.{side}")
        if pb is not None:
            pb.rotation_mode = "XYZ"
            pb["arp_blink"] = float(amount) * 0.6
            count += 1
    arm.update_tag()
    bpy.context.view_layer.update()
    set_mode(arm, "OBJECT")
    return count


def add_corrective_shape_key(mesh_obj, arm, name: str, bone_a: str, bone_b: str,
                               threshold_degrees: float = 20.0):
    """Create a shape key driven by the relative angle between two bones
    (corrective shape key tool, SPEC §8). Returns the key block or None."""
    if mesh_obj is None or mesh_obj.type != "MESH" or arm is None:
        return None
    if mesh_obj.data.shape_keys is None:
        mesh_obj.shape_key_add(name="Basis")
    key_block = mesh_obj.data.shape_keys.key_blocks.get(name)
    if key_block is None:
        key_block = mesh_obj.shape_key_add(name=name, from_mix=False)
    import math as _math
    threshold = _math.radians(float(threshold_degrees))
    driver = key_block.driver_add("value").driver
    driver.type = "SCRIPTED"
    var = driver.variables.new()
    var.name = "v"
    var.type = "ROTATION_DIFF"
    for index, bone_name in enumerate((bone_a, bone_b)):
        target = var.targets[index]
        target.id = arm
        target.bone_target = bone_name
        target.transform_type = "ROT_X"
        target.transform_space = "LOCAL_SPACE"
    driver.expression = f"min(1.0,max(0.0,(abs(v)-{threshold:.4f})/{threshold:.4f}))"
    return key_block


# ---------------------------------------------------------------------------
# Lip emphasis + muzzle helpers (SPEC §8 lip detail)
# ---------------------------------------------------------------------------

def _pose_lip_bone(arm, name: str):
    pb = arm.pose.bones.get(name)
    if pb is not None:
        pb.rotation_mode = "XYZ"
    return pb


def apply_lip_roll(arm, top: float = 0.0, bottom: float = 0.0) -> int:
    """Roll lips inward/outward via the lip controls' pitch."""
    set_mode(arm, "POSE")
    count = 0
    for name, amount in (("c_lips_top.x", top), ("c_lips_bottom.x", bottom)):
        pb = _pose_lip_bone(arm, name)
        if pb is not None:
            pb.rotation_euler.x += float(amount)
            count += 1
    bpy.context.view_layer.update()
    set_mode(arm, "OBJECT")
    return count


def apply_lip_sticky(arm, amount: float = 0.5) -> int:
    """Sticky lips: bottom lip follows the jaw emphasis, top follows less."""
    set_mode(arm, "POSE")
    count = 0
    bottom = _pose_lip_bone(arm, "c_lips_bottom.x")
    if bottom is not None:
        bottom.rotation_euler.x += float(amount) * 0.25
        count += 1
    top = _pose_lip_bone(arm, "c_lips_top.x")
    if top is not None:
        top.rotation_euler.x += float(amount) * 0.1
        count += 1
    bpy.context.view_layer.update()
    set_mode(arm, "OBJECT")
    return count


def apply_lip_squishy(arm, amount: float = 0.5) -> int:
    """Squishy lips: widen/narrow via lip control scale."""
    set_mode(arm, "POSE")
    count = 0
    for name in ("c_lips_top.x", "c_lips_bottom.x"):
        pb = arm.pose.bones.get(name)
        if pb is not None:
            pb.scale = (1.0 - float(amount) * 0.3, 1.0 + float(amount) * 0.2, 1.0)
            count += 1
    bpy.context.view_layer.update()
    set_mode(arm, "OBJECT")
    return count


def apply_muzzle(arm, amount: float = 0.5) -> int:
    """Muzzle emphasis for quadruped-style facial rigs: jaw + lower lip."""
    set_mode(arm, "POSE")
    count = 0
    jaw = arm.pose.bones.get("c_jawbone.x")
    if jaw is not None:
        jaw.rotation_mode = "XYZ"
        jaw.rotation_euler.x += float(amount) * 0.4
        count += 1
    bottom = _pose_lip_bone(arm, "c_lips_bottom.x")
    if bottom is not None:
        bottom.rotation_euler.x += float(amount) * 0.2
        count += 1
    bpy.context.view_layer.update()
    set_mode(arm, "OBJECT")
    return count
