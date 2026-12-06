# SPDX-License-Identifier: GPL-3.0-or-later
"""Export host operations: deform-skeleton copy, engine renaming, and
native FBX/glTF export driven by the Rust `ExportProfile` definitions.

Profile defaults mirror `arp-clone profile <name>` (src/export_profiles.rs);
the Rust CLI remains the source of truth for profile JSON.
"""

from __future__ import annotations

import bpy

from . import build as host_build
from . import skin_ops

# Profile defaults (mirror of src/export_profiles.rs builtins).
PROFILES = {
    "dumal_gltf": {"format": "GLB", "rig_type": "HUMANOID", "engine": "DUMAL"},
    "lampiao_gltf": {"format": "GLB", "rig_type": "UNIVERSAL", "engine": "LAMPIAO"},
    "unity_humanoid": {"format": "GLB", "rig_type": "HUMANOID", "engine": "UNITY"},
    "ue5_mannequin": {"format": "FBX", "rig_type": "HUMANOID", "engine": "UNREAL"},
    "godot_humanoid": {"format": "GLB", "rig_type": "HUMANOID", "engine": "GODOT"},
    "universal": {"format": "GLTF_SEPARATE", "rig_type": "UNIVERSAL", "engine": "OTHER"},
}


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


def rename_for_profile(profile_name: str, rig_type: str, bone_name: str) -> str:
    engine = PROFILES[profile_name]["engine"]
    base, side = _split_side(bone_name)
    if rig_type == "HUMANOID":
        mapped = None
        if engine == "UNREAL":
            mapped = _ue_name(base, side)
        elif engine in ("UNITY", "GODOT"):
            mapped = _unity_name(base, side)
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


def _collect_fcurves(action):
    """All F-Curves of an action across Blender's legacy and layered APIs.

    Blender 5.x layered actions: fcurves live in
    ``strip.channelbag(slot).fcurves`` per action slot.
    """
    fcurves = []
    slots = list(getattr(action, "slots", []) or [])
    for layer in getattr(action, "layers", []) or []:
        for strip in getattr(layer, "strips", []) or []:
            bags = []
            channelbag = getattr(strip, "channelbag", None)
            if callable(channelbag):
                if slots:
                    for slot in slots:
                        try:
                            bags.append(channelbag(slot))
                        except Exception:
                            pass
                else:
                    try:
                        bags.append(channelbag())
                    except Exception:
                        pass
            channelbags = getattr(strip, "channelbags", None)
            if channelbags:
                try:
                    bags.extend(list(channelbags))
                except Exception:
                    pass
            for bag in bags:
                if bag is not None:
                    fcurves.extend(list(bag.fcurves))
    if fcurves:
        return fcurves
    try:
        fcurves.extend(list(action.fcurves))
    except Exception:
        pass
    return fcurves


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
    traj = export_arm.pose.bones[traj_name]
    orig_arm_world = export_arm.matrix_world.copy()

    saved_loc = traj.location.copy()
    saved_rot = traj.rotation_euler.copy()
    saved_scale = traj.scale.copy()
    traj.location = (0.0, 0.0, 0.0)
    traj.rotation_euler = (0.0, 0.0, 0.0)
    traj.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    rest_world = (export_arm.matrix_world @ traj.matrix).copy()
    traj.location = saved_loc
    traj.rotation_euler = saved_rot
    traj.scale = saved_scale
    bpy.context.view_layer.update()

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
    scene = bpy.context.scene
    if frame_start is None:
        frame_start = scene.frame_start
    if frame_end is None:
        frame_end = scene.frame_end
    host_build.set_mode(export_arm, "POSE")
    for pb in export_arm.pose.bones:
        pb.select = pb.bone.use_deform or pb.name.startswith("cc_")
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
    try:
        bpy.ops.nla.bake(**kwargs)
    except Exception as exc:
        print(f"[arp_host] bake failed ({exc}); falling back to exporter sampling")
        host_build.set_mode(export_arm, "OBJECT")
        return None
    action = export_arm.animation_data.action if export_arm.animation_data else None
    soft_link = stretch_mode == "SOFT_LINK"
    if (root_motion or soft_link) and action is not None:
        try:
            extracted = _extract_root_motion(export_arm, int(frame_start), int(frame_end), strip_scale=soft_link)
            if extracted is not None:
                action = extracted
        except Exception as exc:
            print(f"[arp_host] root-motion extraction failed ({exc}); keeping baked action")
            host_build.set_mode(export_arm, "OBJECT")
    else:
        host_build.set_mode(export_arm, "OBJECT")
    return action


def export_character(arm, mesh_objects, profile_name: str, rig_type: str,
                     filepath: str, bake: bool = False, root_motion: bool = False,
                     frame_start=None, frame_end=None, stretch_mode: str = "NONE") -> str:
    """Copy the deform skeleton, rename per profile, and export natively.

    With ``bake=True`` the deform bones are visual-key baked to an action
    on the copy first (renamed channels follow bone renames). With
    ``root_motion=True`` (implies bake) trajectory motion is extracted
    onto the armature object and deform bones are flattened so world
    motion is preserved in the export.
    """
    if profile_name not in PROFILES:
        raise RuntimeError(f"unknown export profile '{profile_name}'")
    fmt = PROFILES[profile_name]["format"]

    # --- Duplicate armature + meshes --------------------------------------
    export_arm_data = arm.data.copy()
    export_arm = bpy.data.objects.new(arm.name + "_export", export_arm_data)
    bpy.context.scene.collection.objects.link(export_arm)
    export_meshes = []
    for mesh_obj in mesh_objects:
        if mesh_obj.type != "MESH":
            continue
        copy_mesh = mesh_obj.copy()
        copy_mesh.data = mesh_obj.data.copy()
        bpy.context.scene.collection.objects.link(copy_mesh)
        copy_mesh.parent = export_arm
        for modifier in copy_mesh.modifiers:
            if modifier.type == "ARMATURE":
                modifier.object = export_arm
        export_meshes.append(copy_mesh)

    # Limit influences on the copies before renaming groups.
    skin_ops.post_process_weights(export_meshes, max_influences=4)

    # Optional visual-keying bake (and root-motion extraction) on the copy.
    baked_action = None
    if stretch_mode == "FIX_RIG":
        for pb in export_arm.pose.bones:
            if "arp_stretch_amount" in pb:
                pb["arp_stretch_amount"] = 0.0
    if bake:
        baked_action = _bake_deform_action(export_arm, frame_start, frame_end, root_motion, stretch_mode)

    # --- Strip to deform bones (+ cc_ custom bones), rename ---------------
    bpy.ops.object.select_all(action="DESELECT")
    export_arm.select_set(True)
    bpy.context.view_layer.objects.active = export_arm
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = export_arm.data.edit_bones
    keep = {
        b.name for b in edit_bones
        if b.use_deform or b.name.startswith("cc_")
    }
    removable = [b.name for b in edit_bones if b.name not in keep]
    removable.sort(key=lambda n: _bone_depth(edit_bones, n), reverse=True)
    for name in removable:
        bone = edit_bones.get(name)
        if bone is not None:
            edit_bones.remove(bone)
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
    bpy.ops.object.mode_set(mode="OBJECT")

    # Baked action channels must follow bone renames.
    if baked_action is not None:
        _rename_action_channels(baked_action, rename_map)

    # Vertex groups must follow bone renames.
    for mesh_obj in export_meshes:
        for group in mesh_obj.vertex_groups:
            if group.name in rename_map:
                group.name = rename_map[group.name]
    # Drop groups that no longer match any bone.
    bone_names = {b.name for b in export_arm.data.bones}
    for mesh_obj in export_meshes:
        stale = [g for g in mesh_obj.vertex_groups if g.name not in bone_names]
        for group in stale:
            mesh_obj.vertex_groups.remove(group)

    # --- Native export ------------------------------------------------------
    bpy.ops.object.select_all(action="DESELECT")
    export_arm.select_set(True)
    for mesh_obj in export_meshes:
        mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = export_arm

    if fmt == "FBX":
        kwargs = _filtered_kwargs(bpy.ops.export_scene.fbx, {
            "filepath": filepath,
            "use_selection": True,
            "object_types": {"ARMATURE", "MESH"},
            "bake_anim": bool(bake),
            "axis_up": "Y",
            "axis_forward": "-Z",
            "apply_unit_scale": True,
            "global_scale": 100.0 if profile_name == "ue5_mannequin" else 1.0,
            "mesh_smooth_type": "FACE",
            "use_tspace": True,
            "add_leaf_bones": False,
        })
        bpy.ops.export_scene.fbx(**kwargs)
    else:
        gltf_format = "GLB" if fmt == "GLB" else "GLTF_SEPARATE"
        kwargs = _filtered_kwargs(bpy.ops.export_scene.gltf, {
            "filepath": filepath,
            "export_format": gltf_format,
            "use_selection": True,
            "export_def_bones": True,
            "export_yup": True,
            "export_apply": True,
            "export_animations": bool(bake),
            "export_bake_animation": bool(bake) and baked_action is None,
            "export_nla_strips": True,
            "export_all_influences": False,
            "export_skins": True,
        })
        bpy.ops.export_scene.gltf(**kwargs)

    # --- Cleanup copies -----------------------------------------------------
    bpy.ops.object.select_all(action="DESELECT")
    for mesh_obj in export_meshes:
        bpy.data.objects.remove(mesh_obj, do_unlink=True)
    bpy.data.objects.remove(export_arm, do_unlink=True)
    return filepath
