# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Export host operations: deform-skeleton copy, engine renaming, and
native FBX/glTF export driven by the Rust `ExportProfile` definitions.

Profile defaults mirror `arp-clone profile <name>` (src/export_profiles.rs);
the Rust CLI remains the source of truth for profile JSON.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import bpy

from . import build as host_build
from . import psk_io, skin_ops

# Profile defaults (mirror of src/export_profiles.rs builtins).
PROFILES = {
    "lampiao_gltf": {"format": "GLB", "rig_type": "UNIVERSAL", "engine": "LAMPIAO"},
    "unity_humanoid": {"format": "GLB", "rig_type": "HUMANOID", "engine": "UNITY"},
    "ue5_mannequin": {"format": "FBX", "rig_type": "HUMANOID", "engine": "UNREAL"},
    "godot_humanoid": {"format": "GLB", "rig_type": "HUMANOID", "engine": "GODOT"},
    "vrm_humanoid": {"format": "GLB", "rig_type": "HUMANOID", "engine": "VRM"},
    "mixamo": {"format": "FBX", "rig_type": "HUMANOID", "engine": "MIXAMO"},
    "universal": {"format": "GLTF_SEPARATE", "rig_type": "UNIVERSAL", "engine": "OTHER"},
    "unreal_psk": {"format": "PSK", "rig_type": "HUMANOID", "engine": "UNREAL"},
}

# Retired names that still resolve (mirror of export_profiles::DEPRECATED_ALIASES).
# `dumal_gltf` targeted DuMalEngine, which is discontinued.
DEPRECATED_ALIASES = {"dumal_gltf": "lampiao_gltf"}
DEFAULT_PROFILE = "lampiao_gltf"


def canonical_profile(name):
    """Return the profile `name` resolves to (itself, or a deprecated alias's replacement)."""
    return DEPRECATED_ALIASES.get(name, name)


def _split_side(name: str):
    for side in (".l", ".r", ".x"):
        if name.endswith(side):
            return name[: -len(side)], side[1]
    return name, "x"


def _ue_name(base: str, side: str):
    suffix = {"l": "_l", "r": "_r"}.get(side, "")
    table = {
        "root": "pelvis", "spine_01": "spine_01", "spine_02": "spine_02",
        "spine_03": "spine_03", "neck": "neck_01", "head": "head",
        "shoulder": f"clavicle{suffix}", "arm_stretch": f"upperarm{suffix}",
        "arm": f"upperarm{suffix}",
        "forearm_stretch": f"lowerarm{suffix}", "forearm": f"lowerarm{suffix}",
        "hand": f"hand{suffix}", "thigh_stretch": f"thigh{suffix}",
        "thigh": f"thigh{suffix}", "leg_stretch": f"calf{suffix}",
        "leg": f"calf{suffix}", "foot": f"foot{suffix}",
        "toes_01": f"ball{suffix}", "toes": f"ball{suffix}",
    }
    return table.get(base)


def _unity_name(base: str, side: str):
    left = {
        "root": "Hips", "spine_01": "Spine", "spine_02": "Chest",
        "spine_03": "UpperChest", "neck": "Neck", "head": "Head",
        "shoulder": "LeftShoulder", "arm_stretch": "LeftUpperArm",
        "arm": "LeftUpperArm", "forearm_stretch": "LeftLowerArm",
        "forearm": "LeftLowerArm", "hand": "LeftHand",
        "thigh_stretch": "LeftUpperLeg", "thigh": "LeftUpperLeg",
        "leg_stretch": "LeftLowerLeg", "leg": "LeftLowerLeg",
        "foot": "LeftFoot", "toes_01": "LeftToes", "toes": "LeftToes",
    }.get(base)
    if left is None:
        return None
    return left.replace("Left", "Right", 1) if side == "r" else left


def _vrm_name(base: str, side: str):
    left = {
        "root": "hips", "spine_01": "spine", "spine_02": "chest",
        "spine_03": "upperChest", "neck": "neck", "head": "head",
        "jawbone": "jaw", "eye": "leftEye",
        "shoulder": "leftShoulder", "arm_stretch": "leftUpperArm",
        "arm": "leftUpperArm", "forearm_stretch": "leftLowerArm",
        "forearm": "leftLowerArm", "hand": "leftHand",
        "thigh_stretch": "leftUpperLeg", "thigh": "leftUpperLeg",
        "leg_stretch": "leftLowerLeg", "leg": "leftLowerLeg",
        "foot": "leftFoot", "toes_01": "leftToes", "toes": "leftToes",
    }.get(base)
    if left is None:
        return None
    return left.replace("left", "right", 1) if side == "r" else left


def _mixamo_name(base: str, side: str):
    left = {
        "root": "mixamorig:Hips", "spine_01": "mixamorig:Spine",
        "spine_02": "mixamorig:Spine1", "spine_03": "mixamorig:Spine2",
        "neck": "mixamorig:Neck", "head": "mixamorig:Head",
        "shoulder": "mixamorig:LeftShoulder", "arm_stretch": "mixamorig:LeftArm",
        "arm": "mixamorig:LeftArm", "forearm_stretch": "mixamorig:LeftForeArm",
        "forearm": "mixamorig:LeftForeArm", "hand": "mixamorig:LeftHand",
        "thigh_stretch": "mixamorig:LeftUpLeg", "thigh": "mixamorig:LeftUpLeg",
        "leg_stretch": "mixamorig:LeftLeg", "leg": "mixamorig:LeftLeg",
        "foot": "mixamorig:LeftFoot", "toes_01": "mixamorig:LeftToeBase",
        "toes": "mixamorig:LeftToeBase",
    }.get(base)
    if left is None:
        return None
    return left.replace("Left", "Right", 1) if side == "r" else left


def rename_for_profile(profile_name: str, rig_type: str, bone_name: str) -> str:
    engine = PROFILES[profile_name]["engine"]
    base, side = _split_side(bone_name)
    if rig_type == "HUMANOID":
        mapped = None
        if engine == "UNREAL":
            mapped = _ue_name(base, side)
        elif engine in ("UNITY", "GODOT"):
            mapped = _unity_name(base, side)
        elif engine == "VRM":
            mapped = _vrm_name(base, side)
        elif engine == "MIXAMO":
            mapped = _mixamo_name(base, side)
        if mapped:
            return mapped
    # Universal / ecosystem profiles: clean names without the c_ prefix.
    if bone_name.startswith("c_") and not bone_name.startswith("cc_"):
        return bone_name[2:]
    return bone_name


def _filtered_kwargs(operator, candidates: dict) -> dict:
    try:
        props = {p.identifier for p in operator.get_rna_type().properties}
    except Exception:
        return candidates
    return {k: v for k, v in candidates.items() if k in props}


def _bone_depth(edit_bones, name: str) -> int:
    depth = 0
    bone = edit_bones.get(name)
    seen = set()
    while bone is not None and bone.parent is not None and bone.name not in seen:
        seen.add(bone.name)
        depth += 1
        bone = bone.parent
    return depth


def _collect_fcurve_containers(action):
    """Return list of fcurve collections (channelbags or legacy action.fcurves)."""
    containers = []
    slots = list(getattr(action, "slots", []) or [])
    for layer in getattr(action, "layers", []) or []:
        for strip in getattr(layer, "strips", []) or []:
            channelbag = getattr(strip, "channelbag", None)
            if callable(channelbag):
                if slots:
                    for slot in slots:
                        try:
                            bag = channelbag(slot)
                            if bag is not None:
                                containers.append(bag.fcurves)
                        except Exception:
                            pass
                else:
                    try:
                        bag = channelbag()
                        if bag is not None:
                            containers.append(bag.fcurves)
                    except Exception:
                        pass
            channelbags = getattr(strip, "channelbags", None)
            if channelbags:
                try:
                    for bag in channelbags:
                        if bag is not None and bag.fcurves not in containers:
                            containers.append(bag.fcurves)
                except Exception:
                    pass
    if containers:
        return containers
    try:
        containers.append(action.fcurves)
    except Exception:
        pass
    return containers


def _collect_fcurves(action):
    """All F-Curves of an action across Blender's legacy and layered APIs."""
    fcurves = []
    for coll in _collect_fcurve_containers(action):
        fcurves.extend(list(coll))
    return fcurves


_POSE_BONE_RE = re.compile(r'pose\.bones\["([^"]+)"\]')


def _prune_stale_action_channels(action, valid_bones: set[str]) -> int:
    """Remove F-Curves targeting bones that were stripped from the export armature."""
    removed = 0
    for coll in _collect_fcurve_containers(action):
        stale = []
        for fc in list(coll):
            m = _POSE_BONE_RE.search(fc.data_path)
            if m and m.group(1) not in valid_bones:
                stale.append(fc)
        for fc in stale:
            try:
                coll.remove(fc)
                removed += 1
            except Exception:
                pass
    return removed


def _add_ue_ik_bones(edit_bones) -> None:
    """Add Unreal Engine Mannequin IK helper bones (SPEC §9.3)."""
    root = edit_bones.get("pelvis")
    if root is None:
        return
    ik_foot_root = edit_bones.new("ik_foot_root")
    ik_foot_root.head = (0.0, 0.0, 0.0)
    ik_foot_root.tail = (0.0, 0.0, 0.1)
    ik_foot_root.use_deform = False

    for side in ("l", "r"):
        foot = edit_bones.get(f"foot_{side}")
        if foot is not None:
            b = edit_bones.new(f"ik_foot_{side}")
            b.head = foot.head.copy()
            b.tail = foot.tail.copy()
            b.parent = ik_foot_root
            b.use_deform = False

    ik_hand_root = edit_bones.new("ik_hand_root")
    ik_hand_root.head = (0.0, 0.0, 0.0)
    ik_hand_root.tail = (0.0, 0.0, 0.1)
    ik_hand_root.use_deform = False

    hand_r = edit_bones.get("hand_r")
    ik_hand_gun = edit_bones.new("ik_hand_gun")
    if hand_r is not None:
        ik_hand_gun.head = hand_r.head.copy()
        ik_hand_gun.tail = hand_r.tail.copy()
    else:
        ik_hand_gun.head = (0.0, 0.0, 1.0)
        ik_hand_gun.tail = (0.0, 0.0, 1.1)
    ik_hand_gun.parent = ik_hand_root
    ik_hand_gun.use_deform = False

    for side in ("l", "r"):
        hand = edit_bones.get(f"hand_{side}")
        if hand is not None:
            b = edit_bones.new(f"ik_hand_{side}")
            b.head = hand.head.copy()
            b.tail = hand.tail.copy()
            b.parent = ik_hand_gun
            b.use_deform = False


SOCKET_PREFIX = "SOCKET_"
CONTRACT_FORMAT = "arp-clone.animation-contract/1"
# Action custom properties copied into the animation contract (besides loop and speed_mps).
CONTRACT_PASSTHROUGH = ("blend_direction", "root_motion", "interruptible", "cancel_window")


def socket_empties(arm) -> list:
    """Attachment empties of `arm`: objects named SOCKET_<role> parented to the armature (or one of its bones)."""
    return sorted(
        (o for o in bpy.data.objects
         if o.name.startswith(SOCKET_PREFIX) and o.type == "EMPTY" and o.parent == arm),
        key=lambda o: o.name,
    )


def clip_terms(action, clip_name: str, frame_start: int, frame_end: int, fps: float) -> dict:
    """Animation-contract entry of one clip: loop flag (custom property `loop`, or a `_loop` name suffix), the
    authored `speed_mps`, and the action's pose markers as events in seconds from `frame_start`."""
    entry = {
        "name": clip_name,
        "frame_range": [int(frame_start), int(frame_end)],
        "length_s": round((int(frame_end) - int(frame_start)) / fps, 6),
    }
    looping = action.get("loop") if action is not None else None
    if looping is None and action is not None and action.name.lower().endswith("_loop"):
        looping = True
    if looping is not None:
        entry["loop"] = bool(looping)
    if action is not None:
        speed = action.get("speed_mps")
        if speed is not None:
            entry["speed_mps"] = float(speed)
        for key in CONTRACT_PASSTHROUGH:
            if key in action.keys():
                value = action[key]
                entry[key] = value if isinstance(value, (bool, int, float, str)) else str(value)
        markers = sorted(action.pose_markers, key=lambda m: (m.frame, m.name))
        entry["events"] = [
            {"name": m.name, "t": round((m.frame - int(frame_start)) / fps, 6)}
            for m in markers
            if int(frame_start) <= m.frame <= int(frame_end)
        ]
    else:
        entry["events"] = []
    return entry


def write_animation_contract(filepath: str, clips: list[dict], fps: float) -> str:
    """Write `<out>.animation-contract.json` next to the export (read by `arp-clone anim-contract` and
    `state-machine --contract`)."""
    stem = os.path.splitext(filepath)[0]
    path = f"{stem}.animation-contract.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"format": CONTRACT_FORMAT, "fps": fps, "clips": clips}, fh, indent=2)
        fh.write("\n")
    return path


def _mesh_bounds(mesh_objects) -> tuple[list[float], list[float]] | None:
    """World bounds (Blender space, Z up) of the evaluated meshes."""
    deps = bpy.context.evaluated_depsgraph_get()
    lo, hi = [1e30] * 3, [-1e30] * 3
    seen = False
    for ob in mesh_objects:
        ev = ob.evaluated_get(deps)
        me = ev.to_mesh()
        try:
            mw = ev.matrix_world
            for v in me.vertices:
                p = mw @ v.co
                seen = True
                for i in range(3):
                    lo[i] = min(lo[i], float(p[i]))
                    hi[i] = max(hi[i], float(p[i]))
        finally:
            ev.to_mesh_clear()
    return (lo, hi) if seen else None


def _write_ecosystem_manifest(export_arm, profile_name: str, rig_type: str,
                              filepath: str, frame_start=None, frame_end=None,
                              action_name: str | None = None, extra: dict | None = None) -> str:
    """Write `<out>.manifest.json` sidecar for lampiao_gltf (SPEC §9.4.2)."""
    bones = list(export_arm.data.bones)
    min_pt = [1e9, 1e9, 1e9]
    max_pt = [-1e9, -1e9, -1e9]
    for b in bones:
        for p in (b.head_local, b.tail_local):
            for i in range(3):
                min_pt[i] = min(min_pt[i], float(p[i]))
                max_pt[i] = max(max_pt[i], float(p[i]))
    if not bones:
        min_pt = [0.0, 0.0, 0.0]
        max_pt = [0.0, 0.0, 0.0]
    actions = []
    if action_name:
        actions.append({
            "name": action_name,
            "frame_start": int(frame_start or 0),
            "frame_end": int(frame_end or 0),
        })
    manifest = {
        "schema": "arpc.manifest",
        "version": 1,
        "profile": profile_name,
        "engine": PROFILES[profile_name]["engine"],
        "rig_type": rig_type,
        "rig_name": export_arm.name.removesuffix("_export"),
        "glb": os.path.basename(filepath),
        "bone_count": len(bones),
        "max_influences": 4,
        "bounds": {"min": min_pt, "max": max_pt},
        "actions": actions,
        "joints": [b.name for b in bones],
    }
    manifest.update(extra or {})
    stem = filepath[:-4] if filepath.lower().endswith(".glb") else filepath
    manifest_path = f"{stem}.manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    return manifest_path


def _rename_action_channels(action, rename_map: dict) -> None:
    for fc in _collect_fcurves(action):
        path = fc.data_path
        for old, new in rename_map.items():
            token = f'pose.bones["{old}"]'
            if token in path:
                path = path.replace(token, f'pose.bones["{new}"]')
        fc.data_path = path
        group = getattr(fc, "group", None)
        if group is not None and group.name in rename_map:
            group.name = rename_map[group.name]


def _extract_root_motion(export_arm, frame_start: int, frame_end: int, strip_scale: bool = False):
    """Flatten deform bones and move trajectory motion onto the object.

    Captures evaluated deform world matrices and the c_traj delta per
    frame, then re-keys flattened deform bones in root-removed space
    while the armature object carries the trajectory delta. Evaluating
    the result reproduces the original world-space motion.
    """
    scene = bpy.context.scene
    traj_name = None
    for candidate in ("c_traj", "c_pos"):
        if candidate in export_arm.pose.bones:
            traj_name = candidate
            break
    if traj_name is None:
        return None
    scene.frame_set(frame_start)
    traj = export_arm.pose.bones[traj_name]
    orig_arm_world = export_arm.matrix_world.copy()
    rest_world = orig_arm_world @ traj.bone.matrix_local

    deform_names = [
        b.name for b in export_arm.data.bones
        if b.use_deform or b.name.startswith("cc_")
    ]
    frames = list(range(int(frame_start), int(frame_end) + 1))
    deltas = {}
    captured = {}
    for frame in frames:
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        deltas[frame] = ((export_arm.matrix_world @ traj.matrix) @ rest_world.inverted()).copy()
        captured[frame] = {}
        for name in deform_names:
            if name not in export_arm.pose.bones:
                continue
            world_mat = (export_arm.matrix_world @ export_arm.pose.bones[name].matrix).copy()
            if strip_scale:
                from mathutils import Matrix as _Matrix
                loc, quat, _scale = world_mat.decompose()
                world_mat = _Matrix.Translation(loc) @ quat.to_matrix().to_4x4()
            captured[frame][name] = world_mat

    host_build.set_mode(export_arm, "EDIT")
    deform_set = set(deform_names)
    for eb in export_arm.data.edit_bones:
        if eb.name in deform_set:
            eb.parent = None
    host_build.set_mode(export_arm, "POSE")
    if export_arm.animation_data:
        export_arm.animation_data.action = None
    export_arm.rotation_mode = "QUATERNION"
    for name in deform_names:
        pb = export_arm.pose.bones.get(name)
        if pb is not None:
            while pb.constraints:
                pb.constraints.remove(pb.constraints[0])
            pb.rotation_mode = "QUATERNION"

    for frame in frames:
        export_arm.matrix_world = deltas[frame] @ orig_arm_world
        loc, quat, scale = export_arm.matrix_world.decompose()
        export_arm.location = loc
        export_arm.rotation_quaternion = quat
        export_arm.scale = scale
        export_arm.keyframe_insert(data_path="location", frame=frame)
        export_arm.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        export_arm.keyframe_insert(data_path="scale", frame=frame)
        inverse = export_arm.matrix_world.inverted()
        for name in deform_names:
            pb = export_arm.pose.bones.get(name)
            if pb is not None and name in captured[frame]:
                pb.matrix = inverse @ captured[frame][name]
                pb.keyframe_insert(data_path="location", frame=frame)
                pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
                pb.keyframe_insert(data_path="scale", frame=frame)
        bpy.context.view_layer.update()

    host_build.set_mode(export_arm, "OBJECT")
    if export_arm.animation_data:
        return export_arm.animation_data.action
    return None


def _bake_deform_action(export_arm, frame_start, frame_end, root_motion: bool, stretch_mode: str = "NONE"):
    """Visual-keying bake of deform bones on the export copy."""
    # Sample the original controls before a deform-only NLA bake replaces the
    # action and freezes the trajectory at the current frame. Extraction itself
    # visually bakes every deform bone and creates a new action on the copy.
    soft_link = stretch_mode == "SOFT_LINK"
    if root_motion or soft_link:
        extracted = _extract_root_motion(export_arm, frame_start, frame_end, strip_scale=soft_link)
        if extracted is not None:
            return extracted
    host_build.set_mode(export_arm, "POSE")
    for pb in export_arm.pose.bones:
        host_build.set_pose_bone_select(
            pb, pb.bone.use_deform or pb.name.startswith("cc_")
        )
    kwargs = _filtered_kwargs(bpy.ops.nla.bake, {
        "frame_start": int(frame_start),
        "frame_end": int(frame_end),
        "step": 1,
        "only_selected": True,
        "visual_keying": True,
        "clear_constraints": False,
        "use_current_action": False,
        "clean_strips": True,
        "bake_types": {"POSE"},
    })
    source = export_arm.animation_data.action if export_arm.animation_data else None
    result = bpy.ops.nla.bake(**kwargs)
    action = export_arm.animation_data.action if export_arm.animation_data else None
    if "FINISHED" not in result or action is None or action == source:
        # Renaming or pruning channels on the shared source would edit the user's action.
        raise RuntimeError("bake did not create a separate deform action")
    host_build.set_mode(export_arm, "OBJECT")
    return action


def export_character(arm, mesh_objects, profile_name: str, rig_type: str,
                     filepath: str, bake: bool = False, root_motion: bool = False,
                     frame_start=None, frame_end=None, stretch_mode: str = "NONE",
                     add_ik_bones: bool = False, write_manifest: bool = True,
                     lampiao_bridge_script: str = "") -> str:
    """Copy the deform skeleton, rename per profile, and export natively.

    With ``bake=True`` the deform bones are visual-key baked to an action
    on the copy first (renamed channels follow bone renames; stale control
    channels are pruned). With ``root_motion=True`` (implies bake)
    trajectory motion is extracted onto the armature object and deform
    bones are flattened so world motion is preserved in the export.
    ``stretch_mode`` supports ``NONE``, ``FIX_RIG``, ``NO_PARENTS``, and
    ``SOFT_LINK`` (SPEC §9.5).
    """
    profile_name = canonical_profile(profile_name)
    if profile_name not in PROFILES:
        raise RuntimeError(f"unknown export profile '{profile_name}'")
    fmt = PROFILES[profile_name]["format"]
    scene = bpy.context.scene
    bake = bake or root_motion
    frame_start = scene.frame_start if frame_start is None else int(frame_start)
    frame_end = scene.frame_end if frame_end is None else int(frame_end)
    if bake and frame_end < frame_start:
        raise ValueError("bake end frame precedes start frame")
    source = arm.animation_data.action if arm.animation_data else None
    clip_name = source.name if source else "baked"
    saved_frame = scene.frame_current, scene.frame_subframe
    active = bpy.context.view_layer.objects.active
    selected = list(bpy.context.selected_objects)

    # --- Duplicate armature + meshes --------------------------------------
    # Copy the object (not just its data) so the pose keeps its constraints, drivers and action: the visual
    # bake below samples the deform bones as the controls drive them.
    export_arm = None
    export_meshes = []
    mesh_copies = []
    export_sockets = []
    renamed_sockets = []
    baked_action = None
    try:
        export_arm = arm.copy()
        export_arm.data = arm.data.copy()
        export_arm.name = arm.name + "_export"
        scene.collection.objects.link(export_arm)
        for mesh_obj in mesh_objects:
            if mesh_obj.type != "MESH":
                continue
            copy_mesh = mesh_obj.copy()
            export_meshes.append(copy_mesh)
            mesh_copies.append(mesh_obj.data.copy())
            copy_mesh.data = mesh_copies[-1]
            scene.collection.objects.link(copy_mesh)
            copy_mesh.parent = export_arm
            for modifier in copy_mesh.modifiers:
                if modifier.type == "ARMATURE":
                    modifier.object = export_arm

        # Attachment sockets follow the export copy (bone parents are renamed with the bones below).
        sockets_to_copy = socket_empties(arm) if fmt in ("GLB", "GLTF_SEPARATE") else []
        for sock in sockets_to_copy:
            name = sock.name
            renamed_sockets.append((sock, name))
            sock.name = name + "__arpc_src"     # the exported copy carries the real name
            copy_sock = sock.copy()
            export_sockets.append(copy_sock)
            copy_sock.name = name
            scene.collection.objects.link(copy_sock)
            copy_sock.parent = export_arm
            copy_sock.parent_type = sock.parent_type
            copy_sock.parent_bone = sock.parent_bone

        # Limit influences on the copies before renaming groups.
        skin_ops.post_process_weights(export_meshes, max_influences=4, arm=export_arm)

        # Optional visual-keying bake (and root-motion extraction) on the copy.
        if stretch_mode == "FIX_RIG":
            for pb in export_arm.pose.bones:
                if "arp_stretch_amount" in pb:
                    pb["arp_stretch_amount"] = 0.0
        if bake:
            baked_action = _bake_deform_action(export_arm, frame_start, frame_end, root_motion, stretch_mode)
        # The copy's control bones are stripped below: drop its constraints and drivers so the deform bones follow
        # only the baked keys (or stay in rest pose), and never key the original's shared action.
        for pb in export_arm.pose.bones:
            for constraint in list(pb.constraints):
                pb.constraints.remove(constraint)
        if export_arm.animation_data is not None:
            for driver in list(export_arm.animation_data.drivers):
                export_arm.animation_data.drivers.remove(driver)
            if baked_action is None:
                export_arm.animation_data.action = None

        # --- Strip to deform bones (+ cc_ custom bones), rename ---------------
        bpy.ops.object.select_all(action="DESELECT")
        export_arm.select_set(True)
        bpy.context.view_layer.objects.active = export_arm
        bpy.ops.object.mode_set(mode="EDIT")
        edit_bones = export_arm.data.edit_bones
        keep = {
            b.name for b in edit_bones
            if (b.use_deform or b.name.startswith("cc_"))
            and not b.name.endswith("_ref")
            and "_ref." not in b.name
            and not b.name.startswith("mch_")
        }
        removable = [b.name for b in edit_bones if b.name not in keep]
        removable.sort(key=lambda n: _bone_depth(edit_bones, n), reverse=True)
        for name in removable:
            bone = edit_bones.get(name)
            if bone is not None:
                edit_bones.remove(bone)
        if stretch_mode == "NO_PARENTS":
            for eb in edit_bones:
                eb.parent = None
        rename_map = {}
        used = set()
        for eb in list(edit_bones):
            new_name = rename_for_profile(profile_name, rig_type, eb.name)
            base_new = new_name
            counter = 1
            while new_name in used:
                counter += 1
                new_name = f"{base_new}_{counter}"
            used.add(new_name)
            rename_map[eb.name] = new_name
            eb.name = new_name
        if profile_name == "ue5_mannequin" and add_ik_bones:
            _add_ue_ik_bones(edit_bones)
        bpy.ops.object.mode_set(mode="OBJECT")

        # Embed ecosystem profile metadata as custom properties (exported in glTF extras).
        export_arm["arpc_profile"] = profile_name
        export_arm["arpc_engine"] = PROFILES[profile_name]["engine"]
        export_arm["arpc_rig_type"] = rig_type

        # Baked action channels must follow bone renames, and stale control F-Curves
        # (for stripped bones) must be pruned to avoid exporter warnings.
        bone_names = {b.name for b in export_arm.data.bones}
        if baked_action is not None:
            _rename_action_channels(baked_action, rename_map)
            _prune_stale_action_channels(baked_action, bone_names)
            if profile_name == "lampiao_gltf":
                for fc in _collect_fcurves(baked_action):
                    for kp in getattr(fc, "keyframe_points", []):
                        kp.interpolation = "LINEAR"

        # Sockets parented to a bone follow its new name (and keep their world placement).
        for copy_sock in export_sockets:
            if copy_sock.parent_type == "BONE" and copy_sock.parent_bone in rename_map:
                mw = copy_sock.matrix_world.copy()
                copy_sock.parent_bone = rename_map[copy_sock.parent_bone]
                bpy.context.view_layer.update()
                copy_sock.matrix_world = mw

        # Vertex groups must follow bone renames.
        for mesh_obj in export_meshes:
            for group in mesh_obj.vertex_groups:
                if group.name in rename_map:
                    group.name = rename_map[group.name]
        # Drop groups that no longer match any bone.
        for mesh_obj in export_meshes:
            stale = [g for g in mesh_obj.vertex_groups if g.name not in bone_names]
            for group in stale:
                mesh_obj.vertex_groups.remove(group)

        # --- Native export ------------------------------------------------------
        bpy.ops.object.select_all(action="DESELECT")
        export_arm.select_set(True)
        for mesh_obj in export_meshes:
            mesh_obj.select_set(True)
        for copy_sock in export_sockets:
            copy_sock.select_set(True)
        bpy.context.view_layer.objects.active = export_arm
        # glTF stores the bind pose. Sample the same pose for the sidecar, independent
        # of the playhead and of the last frame visited during root-motion extraction.
        if bake:
            scene.frame_set(frame_start)
        pose_position = export_arm.data.pose_position
        export_arm.data.pose_position = "REST"
        bpy.context.view_layer.update()
        bounds = _mesh_bounds(export_meshes) if write_manifest and profile_name == "lampiao_gltf" else None
        sockets = []
        for copy_sock in export_sockets:
            m = copy_sock.matrix_world
            sockets.append({
                "name": copy_sock.name,
                "bone": copy_sock.parent_bone if copy_sock.parent_type == "BONE" else None,
                "location": [round(float(x), 6) for x in m.translation],
                "forward": [round(float(x), 6) for x in m.col[1][:3]],
                "up": [round(float(x), 6) for x in m.col[2][:3]],
            })

        export_arm.data.pose_position = pose_position
        bpy.context.view_layer.update()

        if fmt == "PSK":
            # PSK mesh + skeleton; with a bake, the baked action also goes to <name>.psa next to it.
            psk_io.write_psk(filepath, export_arm, export_meshes, unit_scale=100.0)
            if baked_action is not None:
                psa_path = os.path.splitext(filepath)[0] + ".psa"
                psk_io.write_psa(psa_path, export_arm, [(clip_name, baked_action, frame_start, frame_end)],
                                 unit_scale=100.0)
        elif fmt == "FBX":
            kwargs = _filtered_kwargs(bpy.ops.export_scene.fbx, {
                "filepath": filepath,
                "use_selection": True,
                "object_types": {"ARMATURE", "MESH"},
                "bake_anim": bool(bake),
                "axis_up": "Y",
                "axis_forward": "-Z",
                "apply_unit_scale": True,
                "global_scale": 100.0 if profile_name == "ue5_mannequin" else 1.0,
                "mesh_smooth_type": "EDGE" if profile_name == "ue5_mannequin" else "FACE",
                "use_tspace": True,
                "add_leaf_bones": False,
            })
            bpy.ops.export_scene.fbx(**kwargs)
        else:
            gltf_format = "GLB" if fmt == "GLB" else "GLTF_SEPARATE"
            is_lampiao = profile_name == "lampiao_gltf"
            kwargs = _filtered_kwargs(bpy.ops.export_scene.gltf, {
                "filepath": filepath,
                "export_format": gltf_format,
                "use_selection": True,
                "export_def_bones": True,
                "export_yup": True,
                "export_apply": True,
                "export_extras": bool(is_lampiao),
                "export_animations": bool(bake),
                # Only the active bake belongs in this delivery. Blender otherwise
                # collects compatible actions from the entire file for a single rig.
                "export_animation_mode": "ACTIVE_ACTIONS",
                "export_anim_single_armature": False,
                "export_nla_strips_merged_animation_name": clip_name,
                "export_force_sampling": bool(is_lampiao),
                "export_optimize_animation_size": not bool(is_lampiao),
                "export_anim_slide_to_zero": bool(is_lampiao),
                "export_morph": bool(is_lampiao),
                "export_morph_normal": bool(is_lampiao),
                "export_all_influences": False,
                "export_skins": True,
            })
            if "FINISHED" not in bpy.ops.export_scene.gltf(**kwargs):
                raise RuntimeError("glTF export was cancelled")

        # Animation contract of the baked clip: pose markers and loop/speed_mps of the source action.
        contract_path = None
        if baked_action is not None and fmt in ("GLB", "GLTF_SEPARATE"):
            fps = scene.render.fps / scene.render.fps_base
            contract_path = write_animation_contract(
                filepath, [clip_terms(source, clip_name, frame_start, frame_end, fps)], fps
            )

        # Ecosystem sidecar manifest + optional lampiao bridge hook (SPEC §9.4.2).
        manifest_path = None
        if write_manifest and profile_name == "lampiao_gltf":
            act_name = clip_name if baked_action is not None else None
            extra = {
                "axes": {"authoring": "Z up, -Y forward (Blender)", "export": "glTF Y up, +Z forward",
                         "socket": "local +Y forward, +Z up"},
                "sockets": sockets,
            }
            if bounds is not None:
                extra["mesh_bounds"] = {"min": bounds[0], "max": bounds[1]}
                extra["height"] = round(bounds[1][2] - bounds[0][2], 6)
            if contract_path:
                extra["animation_contract"] = os.path.basename(contract_path)
            manifest_path = _write_ecosystem_manifest(
                export_arm, profile_name, rig_type, filepath, frame_start, frame_end, act_name, extra
            )
        if profile_name == "lampiao_gltf" and lampiao_bridge_script:
            cmd = [sys.executable, lampiao_bridge_script, filepath]
            if manifest_path:
                cmd.append(manifest_path)
            subprocess.run(cmd, check=True)

    finally:
        # --- Cleanup copies -------------------------------------------------
        try:
            if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            bpy.ops.object.select_all(action="DESELECT")
        except RuntimeError:
            pass
        for copy_sock in export_sockets:
            bpy.data.objects.remove(copy_sock, do_unlink=True)
        for sock, name in renamed_sockets:
            sock.name = name
        for mesh_obj in export_meshes:
            bpy.data.objects.remove(mesh_obj, do_unlink=True)
        # The glTF exporter can leave an extra user on these private copies.
        for data in mesh_copies:
            bpy.data.meshes.remove(data, do_unlink=True)
        if export_arm is not None:
            # A failed bake can leave its new action on the copy before the
            # helper returns it. Never remove the action shared with the source.
            if baked_action is None and export_arm.animation_data:
                candidate = export_arm.animation_data.action
                if candidate != source:
                    baked_action = candidate
            data = export_arm.data
            bpy.data.objects.remove(export_arm, do_unlink=True)
            if data.users == 0:
                bpy.data.armatures.remove(data)
        if baked_action is not None and baked_action != source and baked_action.users == 0:
            bpy.data.actions.remove(baked_action)
        scene.frame_set(saved_frame[0], subframe=saved_frame[1])
        for obj in selected:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = active
    return filepath
