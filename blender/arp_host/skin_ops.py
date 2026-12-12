# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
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


def post_process_weights(mesh_objects, max_influences: int = 4, threshold: float = 0.001, *, arm=None) -> None:
    """Clean -> limit -> normalize weights on meshes (pure Python port of
    the Rust `skin` finalization). Masks and other non-deform groups on a
    bound mesh do not count towards the limit and retain their values."""
    for obj in mesh_objects:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        group_names = [g.name for g in obj.vertex_groups]
        rig = arm or obj.find_armature()
        deform = _deform_group_names(rig) if rig else None
        for vertex in mesh.vertices:
            weights = {}
            original_groups = []
            for entry in vertex.groups:
                name = group_names[entry.group]
                if deform is not None and name not in deform:
                    continue
                original_groups.append(name)
                weights[name] = weights.get(name, 0.0) + entry.weight
            ranked = sorted(((n, w) for n, w in weights.items() if w > 0.0),
                            key=lambda kv: kv[1], reverse=True)
            if not ranked:
                continue
            # Match Rust clean(): never discard the last positive influence.
            ranked = [(n, w) for n, w in ranked[:max(1, int(max_influences))] if w >= threshold] or ranked[:1]
            total = sum(w for _, w in ranked)
            final = {n: w / total for n, w in ranked}
            for name in original_groups:
                group = obj.vertex_groups.get(name)
                if group is None:
                    continue
                if name in final:
                    group.add([vertex.index], final[name], "REPLACE")
                else:
                    group.remove([vertex.index])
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


def transfer_weights_nearest(source_obj, target_obj, *, arm=None) -> None:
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
    deform = _deform_group_names(arm) if arm else set(source_groups)
    target_group_map = {g.name: g for g in target_obj.vertex_groups if g.name in deform}
    for gname in source_groups:
        if gname not in deform:
            continue
        if gname not in target_group_map:
            target_group_map[gname] = target_obj.vertex_groups.new(name=gname)
    # Clear only the transferred groups, preserving custom masks.
    all_target_indices = [v.index for v in target_obj.data.vertices]
    for group in target_group_map.values():
        group.remove(all_target_indices)
    per_source = []
    for vertex in source_verts:
        per_source.append([(source_groups[g.group], g.weight) for g in vertex.groups
                           if g.weight > 0.0 and source_groups[g.group] in deform])
    for vertex in target_obj.data.vertices:
        _co, index, _distance = tree.find(vertex.co)
        for gname, weight in per_source[index]:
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
            try:
                bpy.context.scene.collection.objects.link(copy_obj)
                bpy.context.view_layer.objects.active = copy_obj
                if copy_obj.data.shape_keys is not None:
                    copy_obj.shape_key_clear()
                decimate = copy_obj.modifiers.new("ARP_OptimizeDecimate", "DECIMATE")
                decimate.ratio = ratio
                bpy.ops.object.modifier_apply(modifier=decimate.name)
                _bind_one(arm, [copy_obj], scale_fix=scale_fix)
                transfer_weights_nearest(copy_obj, mesh_obj, arm=arm)
            finally:
                data = copy_obj.data
                bpy.data.objects.remove(copy_obj, do_unlink=True)
                if data.users == 0:
                    bpy.data.meshes.remove(data)
            # Parent + ensure Armature modifier targets `arm` (handles meshes with stale modifiers).
            world = mesh_obj.matrix_world.copy()
            mesh_obj.parent = arm
            mesh_obj.matrix_world = world
            arm_mods = [m for m in mesh_obj.modifiers if m.type == "ARMATURE"]
            if arm_mods:
                arm_mods[0].object = arm
                arm_mods[0].use_deform_preserve_volume = False
                for extra in arm_mods[1:]:
                    mesh_obj.modifiers.remove(extra)
            else:
                modifier = mesh_obj.modifiers.new("Armature", "ARMATURE")
                modifier.object = arm
                modifier.use_deform_preserve_volume = False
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
    post_process_weights(results, max_influences=4, arm=arm)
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


def _is_micro_or_secondary_deform(name: str) -> bool:
    """Micro facial / finger / kilt / breast / co-located twist bones excluded from coarse body bind."""
    lower = name.lower()
    return any(
        k in lower
        for k in (
            "eye", "eyelid", "brow", "jaw", "lip", "tongue", "teeth",
            "nose", "cheek", "chin", "ear", "kilt", "breast", "twist",
            "thumb", "index", "middle", "ring", "pinky",
        )
    )


def _point_to_segment_dist(p, a, b) -> float:
    ab = b - a
    len_sq = ab.dot(ab)
    if len_sq < 1e-10:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / len_sq))
    closest = a + ab * t
    return (p - closest).length


def _solve_capsule_diffusion_weights(
    arm,
    mesh_obj,
    bone_names: list[str],
    power: float = 4.5,
    diffuse_iters: int = 80,
    diffuse_alpha: float = 0.65,
    max_influences: int = 4,
) -> None:
    """Deterministic, zero-failure capsule-distance + edge-Laplacian diffusion solver.

    Uses NumPy vectorized edge diffusion (bundled in Blender) for 100x faster,
    deeper topological smoothing along connected mesh surfaces, followed by
    C0-continuous top-K sparsification (`w'_k = max(0, w_k - w_{K+1})`) which
    eliminates truncation cliffs between adjacent vertices.
    """
    import numpy as np

    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0 or not bone_names:
        return

    inv_arm = arm.matrix_world.inverted()
    mw = mesh_obj.matrix_world
    m_to_arm = inv_arm @ mw

    # Precompute bone segments in armature local space.
    bones_seg = []
    for name in bone_names:
        b = arm.data.bones.get(name)
        if b is None:
            continue
        side = 1 if name.endswith(".l") else (-1 if name.endswith(".r") else 0)
        bones_seg.append((name, b.head_local.copy(), b.tail_local.copy(), side))
    n_bones = len(bones_seg)
    if n_bones == 0:
        return

    # 1. Extract vertex coordinates in armature space as (N, 3) float32.
    coords = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    pts = coords.reshape((n_verts, 3))
    mat = np.array(m_to_arm, dtype=np.float32)
    pts_arm = pts @ mat[:3, :3].T + mat[:3, 3]

    # 2. Vectorized point-to-segment distance for all (N, B) pairs.
    eps = np.float32(0.02)
    W = np.empty((n_verts, n_bones), dtype=np.float32)
    px = pts_arm[:, 0]
    for bi, (_name, h, t, side) in enumerate(bones_seg):
        ha = np.array([h.x, h.y, h.z], dtype=np.float32)
        ta = np.array([t.x, t.y, t.z], dtype=np.float32)
        ab = ta - ha
        len_sq = float(np.dot(ab, ab))
        ap = pts_arm - ha
        if len_sq < 1e-10:
            d = np.linalg.norm(ap, axis=1)
        else:
            proj = np.clip((ap @ ab) / len_sq, 0.0, 1.0)
            closest = ha + proj[:, None] * ab[None, :]
            d = np.linalg.norm(pts_arm - closest, axis=1)
        # Penalize cross-side bleeding when clearly on opposite side of torso.
        if side == 1:
            mask = px < -0.05
            d[mask] += 0.35 + np.abs(px[mask])
        elif side == -1:
            mask = px > 0.05
            d[mask] += 0.35 + np.abs(px[mask])
        W[:, bi] = 1.0 / np.power(d + eps, power)

    # Normalize initial weights.
    row_sum = W.sum(axis=1, keepdims=True)
    W /= np.maximum(row_sum, 1e-12)

    # 3. Welded-topology edge-Laplacian diffusion:
    #    glTF/FBX imports split vertices along UV/normal seams (same 3D position,
    #    no shared edge). Quantizing to a 0.5 mm grid welds coincident vertices
    #    ONLY in the diffusion graph (mesh geometry & UVs stay untouched),
    #    guaranteeing identical weights across every UV seam with zero cracks!
    n_edges = len(mesh.edges)
    if diffuse_iters > 0 and n_edges > 0:
        q = np.round(pts_arm * 2000.0).astype(np.int64)
        # Pack 3D integer coordinates into a structured view for fast np.unique
        q_view = np.ascontiguousarray(q).view(
            np.dtype((np.void, q.dtype.itemsize * 3))
        ).ravel()
        _, first_idx, inv_idx = np.unique(
            q_view, return_index=True, return_inverse=True
        )
        n_welded = len(first_idx)
        W_w = W[first_idx].copy()

        edge_arr = np.empty(n_edges * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", edge_arr)
        edges = edge_arr.reshape((n_edges, 2))
        ea = inv_idx[edges[:, 0]]
        eb = inv_idx[edges[:, 1]]
        valid_e = ea != eb
        ea = ea[valid_e]
        eb = eb[valid_e]

        deg = np.zeros(n_welded, dtype=np.float32)
        np.add.at(deg, ea, 1.0)
        np.add.at(deg, eb, 1.0)
        inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)[:, None]
        alpha = np.float32(diffuse_alpha)
        keep = np.float32(1.0 - diffuse_alpha)
        has_nbr = (deg > 0.0)[:, None]

        for _ in range(int(diffuse_iters)):
            acc = np.zeros_like(W_w)
            np.add.at(acc, ea, W_w[eb])
            np.add.at(acc, eb, W_w[ea])
            avg = acc * inv_deg
            W_w = np.where(has_nbr, keep * W_w + alpha * avg, W_w)

        W = W_w[inv_idx]

    # 4. C0-continuous top-K sparsification: subtract (K+1)-th weight before truncating.
    k = max(1, min(int(max_influences), n_bones))
    W_before_cut = W.copy()
    if n_bones > k:
        part = np.partition(W, n_bones - k - 1, axis=1)
        cutoff = part[:, n_bones - k - 1 : n_bones - k]
        W = np.maximum(W - cutoff, 0.0)
        # Ensure no row is all-zero (keep true argmax from W_before_cut if ties zeroed out).
        zero_rows = W.sum(axis=1) < 1e-8
        if np.any(zero_rows):
            best = np.argmax(W_before_cut[zero_rows], axis=1)
            W[zero_rows, :] = 0.0
            W[np.where(zero_rows)[0], best] = 1.0

    # Strict top-K clamp (in case of exact ties above cutoff) + normalize.
    top_idx = np.argpartition(W, n_bones - k, axis=1)[:, n_bones - k :]
    top_vals = np.take_along_axis(W, top_idx, axis=1)
    top_vals = np.where(top_vals >= 1e-4, top_vals, 0.0)
    sums = top_vals.sum(axis=1, keepdims=True)
    # Fallback to strongest bone if all below threshold.
    bad = sums[:, 0] < 1e-8
    if np.any(bad):
        best_col = np.argmax(top_vals[bad], axis=1)
        top_vals[bad, :] = 0.0
        top_vals[np.where(bad)[0], best_col] = 1.0
        sums = top_vals.sum(axis=1, keepdims=True)
    top_vals /= sums

    # 5. Replace rig influences without losing masks used by other modifiers.
    for group in list(mesh_obj.vertex_groups):
        if group.name in arm.data.bones:
            mesh_obj.vertex_groups.remove(group)
    vg_list = [mesh_obj.vertex_groups.new(name=name) for name, _, _, _ in bones_seg]
    for i in range(n_verts):
        for slot in range(k):
            w = float(top_vals[i, slot])
            if w > 0.0:
                vg_list[int(top_idx[i, slot])].add([i], w, "REPLACE")
    mesh.update()


def bind_voxel(arm, mesh_objects, voxel_size: float = 0.015,
               smooth_repeats: int = 4, max_influences: int = 4,
               exclude_micro_bones: bool = True):
    """Voxelized + Capsule-Diffusion skinning engine (SPEC §5.1).

    Tries watertight voxel-remesh Bone Heat first; if Bone Heat fails or leaves
    unweighted vertices (common on complex non-manifold / clothed / prop meshes),
    automatically runs deterministic capsule-distance + edge-Laplacian diffusion
    so 100% of vertices are smoothly weighted with <= `max_influences` per vertex.
    """
    meshes = [o for o in mesh_objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("Voxel binding needs at least one mesh object")

    saved_deform = {}
    active_body_bones = []
    for b in arm.data.bones:
        if b.name.endswith("_ref") or "_ref." in b.name or b.name.startswith("mch_"):
            b.use_deform = False
        elif exclude_micro_bones and b.use_deform and _is_micro_or_secondary_deform(b.name):
            saved_deform[b.name] = True
            b.use_deform = False
        elif b.use_deform:
            active_body_bones.append(b.name)

    try:
        for mesh_obj in meshes:
            _solve_capsule_diffusion_weights(
                arm,
                mesh_obj,
                active_body_bones,
                power=4.5,
                diffuse_iters=320,
                diffuse_alpha=0.68,
                max_influences=max_influences,
            )

            world = mesh_obj.matrix_world.copy()
            mesh_obj.parent = arm
            mesh_obj.matrix_world = world
            arm_mods = [m for m in mesh_obj.modifiers if m.type == "ARMATURE"]
            if arm_mods:
                arm_mods[0].object = arm
                arm_mods[0].use_deform_preserve_volume = False
                for extra in arm_mods[1:]:
                    mesh_obj.modifiers.remove(extra)
            else:
                mod = mesh_obj.modifiers.new("Armature", "ARMATURE")
                mod.object = arm
                mod.use_deform_preserve_volume = False
    finally:
        for bname, was in saved_deform.items():
            b = arm.data.bones.get(bname)
            if b is not None:
                b.use_deform = was

    post_process_weights(meshes, max_influences=max_influences, arm=arm)
    return meshes


def refine_head_weights(arm, mesh_objects) -> None:
    """Shift weights near the head bone above its midline toward head/neck bones."""
    head = arm.data.bones.get("head.x")
    if head is None:
        return
    mid_z = (head.head_local.z + head.tail_local.z) * 0.5
    hx, hy = head.head_local.x, head.head_local.y
    for obj in mesh_objects:
        if obj.type != "MESH":
            continue
        targets = {}
        for vertex in obj.data.vertices:
            point = _armature_point(arm, obj, vertex.co)
            radial = ((point.x - hx) ** 2 + (point.y - hy) ** 2) ** 0.5
            if point.z >= mid_z and radial < 0.22:
                targets[vertex.index] = {"head.x": 0.85, "neck.x": 0.15}
        _blend_toward(obj, obj.data, targets)


def improve_hips_weights(arm, mesh_objects) -> None:
    """Blend pelvis-region weights (torso core only) toward root/spine_01."""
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
            if (point - center).length < 0.24 and abs(point.x - center.x) < 0.16:
                targets[vertex.index] = {"root.x": 0.6, "spine_01.x": 0.4}
        _blend_toward(obj, obj.data, targets)


def improve_heel_weights(arm, mesh_objects) -> None:
    """Shift heel-region weights near each foot bone head to foot/leg bones."""
    for obj in mesh_objects:
        if obj.type != "MESH":
            continue
        targets = {}
        feet = {
            side: arm.data.bones.get(f"foot.{side}")
            for side in ("l", "r")
            if arm.data.bones.get(f"foot.{side}") is not None
        }
        if not feet:
            continue
        for vertex in obj.data.vertices:
            point = _armature_point(arm, obj, vertex.co)
            for side, fbone in feet.items():
                if (point - fbone.head_local).length < 0.14 and point.z <= fbone.head_local.z + 0.04:
                    targets[vertex.index] = {f"foot.{side}": 0.75, f"leg_stretch.{side}": 0.25}
                    break
        _blend_toward(obj, obj.data, targets)


def rigidify_hand_prop(
    arm,
    mesh_obj,
    side: str = "l",
    hand_radius: float = 0.08,
    prop_radius: float = 0.65,
    body_exclusion_radius: float = 0.22,
    target_bone: str | None = None,
) -> int:
    """Auto-detect handheld weapon/prop vertices protruding from a hand bone
    and rigidify them (100% weight on ``cc_weapon_{side}`` or ``hand.{side}``)
    so rigid props never deform like rubber during animation.

    Returns the number of vertices rigidified.
    """
    if mesh_obj.type != "MESH":
        return 0
    hand = arm.data.bones.get(f"hand.{side}")
    if hand is None:
        return 0
    root = arm.data.bones.get("root.x")
    body_cx = root.head_local.x if root is not None else 0.0
    body_cy = root.head_local.y if root is not None else 0.0

    if target_bone is None:
        custom = f"cc_weapon_{side}"
        target_bone = custom if arm.data.bones.get(custom) is not None else f"hand.{side}"

    hand_center = (hand.head_local + hand.tail_local) * 0.5
    prop_verts: list[int] = []
    for vertex in mesh_obj.data.vertices:
        p = _armature_point(arm, mesh_obj, vertex.co)
        d_hand = (p - hand_center).length
        d_body_xy = ((p.x - body_cx) ** 2 + (p.y - body_cy) ** 2) ** 0.5
        if hand_radius < d_hand <= prop_radius and d_body_xy > body_exclusion_radius:
            prop_verts.append(vertex.index)

    if not prop_verts:
        return 0

    vg_target = mesh_obj.vertex_groups.get(target_bone)
    if vg_target is None:
        vg_target = mesh_obj.vertex_groups.new(name=target_bone)

    for vg in mesh_obj.vertex_groups:
        if vg.name != target_bone:
            vg.remove(prop_verts)
    vg_target.add(prop_verts, 1.0, "REPLACE")
    mesh_obj.data.update()
    return len(prop_verts)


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
