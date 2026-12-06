# SPDX-License-Identifier: GPL-3.0-or-later
"""Skinning host operations: Blender bone-heat binding + weight finalization.

Heat binding itself is Blender-native (`parent_set(type='ARMATURE_AUTO')`);
the clean -> limit(4) -> normalize finalization mirrors the Rust core's
`skin` module so host and headless results agree.
"""

from __future__ import annotations

import bpy


def _deform_group_names(arm) -> set:
    return {b.name for b in arm.data.bones if b.use_deform}


def bind_heat(arm, mesh_objects) -> None:
    """Parent meshes to the armature with automatic (bone-heat) weights."""
    meshes = [o for o in mesh_objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("Heat binding needs at least one mesh object")
    deform_names = _deform_group_names(arm)
    for mesh in meshes:
        # Drop stale deform groups from an earlier bind; keep custom groups.
        stale = [g for g in mesh.vertex_groups if g.name in deform_names]
        for group in stale:
            mesh.vertex_groups.remove(group)
    bpy.ops.object.select_all(action="DESELECT")
    for mesh in meshes:
        mesh.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type="ARMATURE_AUTO", keep_transform=True)


def post_process_weights(mesh_objects, max_influences: int = 4, threshold: float = 0.001) -> None:
    """Clean -> limit -> normalize weights on meshes (pure Python port of
    the Rust `skin` finalization)."""
    for obj in mesh_objects:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        group_names = [g.name for g in obj.vertex_groups]
        for vertex in mesh.vertices:
            weights = {}
            original_groups = []
            for entry in vertex.groups:
                name = group_names[entry.group]
                original_groups.append(name)
                weights[name] = weights.get(name, 0.0) + entry.weight
            # Clean tiny influences.
            weights = {n: w for n, w in weights.items() if w >= threshold}
            if not weights:
                continue
            # Limit to the strongest influences and normalize.
            ranked = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
            ranked = ranked[: max(1, int(max_influences))]
            total = sum(w for _, w in ranked)
            if total <= 1e-8:
                continue
            final = {n: w / total for n, w in ranked}
            for name in original_groups:
                group = obj.vertex_groups.get(name)
                if group is not None:
                    group.add([vertex.index], final.get(name, 0.0), "REPLACE")
        mesh.update()


def _separate_loose_parts(mesh_obj):
    """Split a mesh into loose-part objects; returns all resulting objects."""
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    before = set(bpy.data.objects)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")
    parts = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    return [mesh_obj] + parts


def _scale_mesh_data(mesh_obj, factor: float) -> None:
    coords = []
    for vertex in mesh_obj.data.vertices:
        coords.extend((vertex.co.x * factor, vertex.co.y * factor, vertex.co.z * factor))
    mesh_obj.data.vertices.foreach_set("co", coords)
    mesh_obj.data.update()


def transfer_weights_nearest(source_obj, target_obj) -> None:
    """Copy weights from the nearest source vertex (KD-tree, local space)."""
    from mathutils.kdtree import KDTree

    source_verts = source_obj.data.vertices
    if not source_verts or not target_obj.data.vertices:
        return
    tree = KDTree(len(source_verts))
    for vertex in source_verts:
        tree.insert(vertex.co, vertex.index)
    tree.balance()
    source_groups = [g.name for g in source_obj.vertex_groups]
    target_group_map = {g.name: g for g in target_obj.vertex_groups}
    for gname in source_groups:
        if gname not in target_group_map:
            target_group_map[gname] = target_obj.vertex_groups.new(name=gname)
    # Clear existing weights on target before transferring.
    all_target_indices = [v.index for v in target_obj.data.vertices]
    for group in target_group_map.values():
        group.remove(all_target_indices)
    per_source = []
    for vertex in source_verts:
        per_source.append([(source_groups[g.group], g.weight) for g in vertex.groups if g.weight > 0.0])
    for vertex in target_obj.data.vertices:
        _dist, _co, index = tree.find(vertex.co)
        for gname, weight in per_source[int(index)]:
            target_group_map[gname].add([vertex.index], weight, "REPLACE")


def bind_heat_extended(arm, mesh_objects, split_parts: bool = False,
                       scale_fix: bool = False, optimize_high_res: bool = False,
                       optimize_threshold: int = 20000) -> None:
    """Bone-heat binding with SPEC §5 orchestration options.

    - split_parts: bind each loose part separately, then re-join.
    - scale_fix: bind at x100 data scale (tiny meshes), then restore.
    - optimize_high_res: bind a decimated copy and transfer weights back
      by nearest neighbor for meshes above the vertex threshold.
    """
    meshes = [o for o in mesh_objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("Heat binding needs at least one mesh object")
    results = []
    for mesh_obj in meshes:
        if optimize_high_res and len(mesh_obj.data.vertices) > int(optimize_threshold):
            ratio = max(0.01, float(optimize_threshold) / len(mesh_obj.data.vertices))
            copy_obj = mesh_obj.copy()
            copy_obj.data = mesh_obj.data.copy()
            bpy.context.scene.collection.objects.link(copy_obj)
            bpy.context.view_layer.objects.active = copy_obj
            if copy_obj.data.shape_keys is not None:
                copy_obj.shape_key_clear()
            decimate = copy_obj.modifiers.new("ARP_OptimizeDecimate", "DECIMATE")
            decimate.ratio = ratio
            bpy.ops.object.modifier_apply(modifier=decimate.name)
            _bind_one(arm, [copy_obj], scale_fix=scale_fix)
            transfer_weights_nearest(copy_obj, mesh_obj)
            # Parent + armature modifier on the original.
            mesh_obj.parent = arm
            if not any(m.type == "ARMATURE" for m in mesh_obj.modifiers):
                modifier = mesh_obj.modifiers.new("Armature", "ARMATURE")
                modifier.object = arm
            bpy.data.objects.remove(copy_obj, do_unlink=True)
            results.append(mesh_obj)
            continue
        if split_parts:
            parts = _separate_loose_parts(mesh_obj)
            _bind_one(arm, parts, scale_fix=scale_fix)
            if len(parts) > 1:
                bpy.ops.object.select_all(action="DESELECT")
                for part in parts:
                    part.select_set(True)
                bpy.context.view_layer.objects.active = parts[0]
                bpy.ops.object.join()
                results.append(parts[0])
            else:
                results.append(mesh_obj)
            continue
        _bind_one(arm, [mesh_obj], scale_fix=scale_fix)
        results.append(mesh_obj)
    post_process_weights(results, max_influences=4)
    return results


def _bind_one(arm, mesh_objects, scale_fix: bool = False) -> None:
    if scale_fix:
        for mesh_obj in mesh_objects:
            _scale_mesh_data(mesh_obj, 100.0)
    try:
        bind_heat(arm, mesh_objects)
    finally:
        if scale_fix:
            for mesh_obj in mesh_objects:
                if mesh_obj.name in bpy.data.objects:
                    _scale_mesh_data(mesh_obj, 0.01)


def _armature_point(arm, mesh_obj, co):
    from mathutils import Vector

    world = mesh_obj.matrix_world @ Vector(co)
    return arm.matrix_world.inverted() @ world


def _blend_toward(obj, mesh, targets_by_index) -> None:
    group_names = [g.name for g in obj.vertex_groups]
    for vertex in mesh.vertices:
        target = targets_by_index.get(vertex.index)
        if not target:
            continue
        strength = 0.7
        current = {}
        for entry in vertex.groups:
            current[group_names[entry.group]] = entry.weight
        blended = {}
        names = set(current) | set(target)
        for name in names:
            blended[name] = current.get(name, 0.0) * (1.0 - strength) + target.get(name, 0.0) * strength
        total = sum(blended.values())
        if total <= 1e-8:
            continue
        for name, weight in blended.items():
            group = obj.vertex_groups.get(name)
            if group is None:
                group = obj.vertex_groups.new(name=name)
            group.add([vertex.index], weight / total, "REPLACE")


def refine_head_weights(arm, mesh_objects) -> None:
    """Shift weights above the head midline toward head/neck bones."""
    head = arm.data.bones.get("head.x")
    if head is None:
        return
    mid_z = (head.head_local.z + head.tail_local.z) * 0.5
    for obj in mesh_objects:
        if obj.type != "MESH":
            continue
        targets = {}
        for vertex in obj.data.vertices:
            point = _armature_point(arm, obj, vertex.co)
            if point.z >= mid_z:
                targets[vertex.index] = {"head.x": 0.85, "neck.x": 0.15}
        _blend_toward(obj, obj.data, targets)


def improve_hips_weights(arm, mesh_objects) -> None:
    """Blend pelvis-region weights toward root/spine_01."""
    root = arm.data.bones.get("root.x")
    if root is None:
        return
    center = root.head_local.copy()
    for obj in mesh_objects:
        if obj.type != "MESH":
            continue
        targets = {}
        for vertex in obj.data.vertices:
            point = _armature_point(arm, obj, vertex.co)
            if (point - center).length < 0.28:
                targets[vertex.index] = {"root.x": 0.6, "spine_01.x": 0.4}
        _blend_toward(obj, obj.data, targets)


def improve_heel_weights(arm, mesh_objects) -> None:
    """Shift heel-region weights (behind the foot ball) to the foot bone."""
    for obj in mesh_objects:
        if obj.type != "MESH":
            continue
        targets = {}
        for vertex in obj.data.vertices:
            point = _armature_point(arm, obj, vertex.co)
            if point.z < 0.14 and point.y > -0.12:
                side = "l" if point.x >= 0 else "r"
                if arm.data.bones.get(f"foot.{side}") is not None:
                    targets[vertex.index] = {f"foot.{side}": 0.75, f"leg_stretch.{side}": 0.25}
        _blend_toward(obj, obj.data, targets)


def active_meshes(arm=None):
    """Selected meshes, else all scene meshes outside custom-shape collections."""
    selected = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if selected:
        return selected
    result = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if obj.name.endswith(("_cube", "_sphere", "_ring", "_octa")) and "_cs_" in obj.name:
            continue
        result.append(obj)
    return result
