# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Clean-room one-click auto-rigging helpers and procedural animation library.

Inspired by modern zero-marker auto-rigging workflows (upload -> auto-orient ->
auto-place joints -> bind -> preview/chain animations -> export), implemented
100% deterministically with pure geometry and Blender's native Python API
(no AI, no proprietary assets).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess

import bpy
from mathutils import Vector

from . import build, export_ops, face_ops, skin_ops

ANIMATION_PRESETS = (
    "idle",
    "walk",
    "wave",
    "jump",
    "crouch",
    "hero_aim",
    "wing_flap",
    "wing_glide",
    "wing_fold",
    "wing_unfold",
    "wing_hover",
)


def _wing_chains(pb) -> list[tuple[str, str, str, str]]:
    """Return discovered wing control chains as `(side, root, mid, tip)`.

    Supports both the `bird` preset (`c_wing_arm/forearm/hand.{l,r}`) and
    custom wing limbs attached to any rig (`c_custom_wings01_01/02/03.{l,r}`).
    """
    chains: list[tuple[str, str, str, str]] = []
    for side in ("l", "r"):
        if f"c_wing_arm.{side}" in pb:
            chains.append((
                side,
                f"c_wing_arm.{side}",
                f"c_wing_forearm.{side}",
                f"c_wing_hand.{side}",
            ))
        for idx in range(1, 5):
            r = f"c_custom_wings{idx:02}_01.{side}"
            if r in pb:
                chains.append((
                    side,
                    r,
                    f"c_custom_wings{idx:02}_02.{side}",
                    f"c_custom_wings{idx:02}_03.{side}",
                ))
    return chains


def auto_orient_and_normalize_mesh(mesh_obj, target_height: float = 1.75,
                                   max_verts: int = 55000) -> dict:
    """Auto-orient a humanoid mesh to face -Y (+Z up), normalize height, center
    X/Y with feet at Z=0, remove stale modifiers, and decimate ultra-high-res
    meshes while preserving UVs and PBR textures.
    """
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = mesh_obj
    mesh_obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Detect if mesh is wider along Y than X (rotated +-90 deg around Z)
    def world_bounds():
        pts = [mesh_obj.matrix_world @ Vector(v) for v in mesh_obj.bound_box]
        mins = [min(p[i] for p in pts) for i in range(3)]
        maxs = [max(p[i] for p in pts) for i in range(3)]
        return mins, maxs

    mins, maxs = world_bounds()
    dx = maxs[0] - mins[0]
    dy = maxs[1] - mins[1]
    dz = maxs[2] - mins[2]
    rotated_deg = 0.0
    if dy > dx * 1.15 and dz > 0.0:
        mesh_obj.rotation_mode = "XYZ"
        mesh_obj.rotation_euler = (0.0, 0.0, math.radians(-90.0))
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        rotated_deg = -90.0
        mins, maxs = world_bounds()
        dz = maxs[2] - mins[2]

    # Normalize height to target_height
    scale_f = float(target_height) / max(1e-4, dz)
    mesh_obj.scale = (scale_f, scale_f, scale_f)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Center X/Y and place feet on Z=0
    mins, maxs = world_bounds()
    mesh_obj.location = (
        -(mins[0] + maxs[0]) * 0.5,
        -(mins[1] + maxs[1]) * 0.5,
        -mins[2],
    )
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Remove stale pre-existing modifiers before optional decimation
    for mod in list(mesh_obj.modifiers):
        mesh_obj.modifiers.remove(mod)

    raw_verts = len(mesh_obj.data.vertices)
    # Blender cannot apply a topology-changing modifier to a mesh with morphs.
    if max_verts > 0 and raw_verts > max_verts and mesh_obj.data.shape_keys is None:
        dec = mesh_obj.modifiers.new("ARP_OptimizeHighRes", "DECIMATE")
        dec.ratio = max(0.01, float(max_verts) / float(raw_verts))
        bpy.ops.object.modifier_apply(modifier=dec.name)

    return {
        "raw_verts": raw_verts,
        "final_verts": len(mesh_obj.data.vertices),
        "rotated_deg": rotated_deg,
        "height": float(target_height),
    }


def auto_detect_human_markers(mesh_obj) -> dict[str, tuple[float, float, float]]:
    """Deterministic zero-marker geometric joint detector from mesh vertex cloud.

    Adapts automatically to both realistic and stylized/chibi proportions by
    measuring the neck pinch, shoulder span, lateral arm contours, and left/right
    leg centroids across horizontal Z slices.
    """
    import numpy as np

    n = len(mesh_obj.data.vertices)
    coords = np.empty(n * 3, dtype=np.float32)
    mesh_obj.data.vertices.foreach_get("co", coords)
    pts = coords.reshape((n, 3))
    mw = np.array(mesh_obj.matrix_world, dtype=np.float32)
    pts = pts @ mw[:3, :3].T + mw[:3, 3]

    z_min = float(pts[:, 2].min())
    z_max = float(pts[:, 2].max())
    h = max(1e-4, z_max - z_min)
    cx = float(np.median(pts[:, 0]))
    cy = float(np.median(pts[:, 1]))

    def z_slice(z_frac: float, band: float = 0.025):
        z0 = z_min + z_frac * h
        return pts[np.abs(pts[:, 2] - z0) <= band * h]

    def mean_or(arr, fallback):
        if len(arr) == 0:
            return fallback
        m = arr.mean(axis=0)
        return (float(m[0]), float(m[1]), float(m[2]))

    # 1. Detect neck pinch (narrowest X-span in [0.70, 0.88] H)
    neck_frac = 0.81
    min_span = 1e9
    for step in range(19):
        f = 0.70 + step * 0.01
        sl = z_slice(f, 0.015)
        if len(sl) >= 10:
            span = float(np.percentile(sl[:, 0], 95) - np.percentile(sl[:, 0], 5))
            if 0.03 * h < span < min_span:
                min_span = span
                neck_frac = f

    root_frac = max(0.40, min(0.54, neck_frac * 0.58))
    spine3_frac = neck_frac - 0.05
    spine2_frac = root_frac + (spine3_frac - root_frac) * 0.65
    spine1_frac = root_frac + (spine3_frac - root_frac) * 0.32
    shoulder_frac = neck_frac - 0.07
    elbow_frac = root_frac + (shoulder_frac - root_frac) * 0.45
    wrist_frac = max(0.32, root_frac - 0.03)

    markers = {
        "root.x": mean_or(z_slice(root_frac), (cx, cy, z_min + root_frac * h)),
        "spine_01.x": mean_or(z_slice(spine1_frac), (cx, cy, z_min + spine1_frac * h)),
        "spine_02.x": mean_or(z_slice(spine2_frac), (cx, cy, z_min + spine2_frac * h)),
        "spine_03.x": mean_or(z_slice(spine3_frac), (cx, cy, z_min + spine3_frac * h)),
        "neck.x": mean_or(z_slice(neck_frac, 0.02), (cx, cy, z_min + neck_frac * h)),
        "head_base.x": mean_or(z_slice(min(0.92, neck_frac + 0.03), 0.02), (cx, cy, z_min + (neck_frac + 0.03) * h)),
        "head_top.x": (cx, cy, z_max - 0.015 * h),
    }

    def side_quantile(z_frac: float, left: bool, q: float, fb_x: float):
        sl = z_slice(z_frac, 0.03)
        sub = sl[sl[:, 0] >= cx] if left else sl[sl[:, 0] <= cx]
        if len(sub) < 5:
            return (cx + (fb_x if left else -fb_x), cy, z_min + z_frac * h)
        dx = np.abs(sub[:, 0] - cx)
        thresh = float(np.percentile(dx, q))
        band = sub[np.abs(dx - thresh) <= 0.02 * h]
        if len(band) == 0:
            band = sub
        m = band.mean(axis=0)
        return (float(m[0]), float(m[1]), z_min + z_frac * h)

    def side_centroid(z_frac: float, left: bool, fb_x: float):
        sl = z_slice(z_frac, 0.03)
        sub = sl[sl[:, 0] > cx + 0.01 * h] if left else sl[sl[:, 0] < cx - 0.01 * h]
        return mean_or(sub, (cx + (fb_x if left else -fb_x), cy, z_min + z_frac * h))

    for suf, is_left in (("l", True), ("r", False)):
        sh = side_quantile(shoulder_frac, is_left, 70.0, 0.11 * h)
        el = side_quantile(elbow_frac, is_left, 82.0, 0.16 * h)
        wr = side_quantile(wrist_frac, is_left, 88.0, 0.19 * h)
        ht = (wr[0], wr[1], max(z_min + 0.05 * h, wr[2] - 0.05 * h))
        hip = side_centroid(root_frac - 0.02, is_left, 0.06 * h)
        knee = side_centroid(root_frac * 0.52, is_left, 0.06 * h)
        ankle = side_centroid(0.06, is_left, 0.06 * h)
        ball = (ankle[0], ankle[1] - 0.05 * h, z_min + 0.022 * h)
        toes = (ankle[0], ankle[1] - 0.09 * h, z_min + 0.012 * h)

        markers[f"shoulder.{suf}"] = sh
        markers[f"elbow.{suf}"] = el
        markers[f"wrist.{suf}"] = wr
        markers[f"hand_tip.{suf}"] = ht
        markers[f"hip.{suf}"] = hip
        markers[f"knee.{suf}"] = knee
        markers[f"ankle.{suf}"] = ankle
        markers[f"ball.{suf}"] = ball
        markers[f"toes.{suf}"] = toes

    return markers


def auto_place_human_refs(arm, mesh_obj) -> dict[str, tuple[float, float, float]]:
    """Detect joints geometrically and snap all human `*_ref` bones in place."""
    m = auto_detect_human_markers(mesh_obj)
    build.set_mode(arm, "EDIT")
    eb = arm.data.edit_bones

    def set_b(name: str, h, t):
        b = eb.get(name)
        if b is not None:
            b.head = Vector(h)
            b.tail = Vector(t)

    set_b("root_ref.x", m["root.x"], m["spine_01.x"])
    set_b("spine_01_ref.x", m["spine_01.x"], m["spine_02.x"])
    set_b("spine_02_ref.x", m["spine_02.x"], m["spine_03.x"])
    set_b("spine_03_ref.x", m["spine_03.x"], m["neck.x"])
    set_b("neck_ref.x", m["neck.x"], m["head_base.x"])
    set_b("head_ref.x", m["head_base.x"], m["head_top.x"])

    for s in ("l", "r"):
        set_b(f"shoulder_ref.{s}", m["spine_03.x"], m[f"shoulder.{s}"])
        set_b(f"arm_ref.{s}", m[f"shoulder.{s}"], m[f"elbow.{s}"])
        set_b(f"forearm_ref.{s}", m[f"elbow.{s}"], m[f"wrist.{s}"])
        set_b(f"hand_ref.{s}", m[f"wrist.{s}"], m[f"hand_tip.{s}"])
        set_b(f"thigh_ref.{s}", m[f"hip.{s}"], m[f"knee.{s}"])
        set_b(f"leg_ref.{s}", m[f"knee.{s}"], m[f"ankle.{s}"])
        set_b(f"foot_ref.{s}", m[f"ankle.{s}"], m[f"ball.{s}"])
        set_b(f"toes_ref.{s}", m[f"ball.{s}"], m[f"toes.{s}"])
        heel = Vector(m[f"ankle.{s}"]) + Vector((0.0, 0.05, -0.08))
        set_b(f"foot_heel_ref.{s}", heel, heel + Vector((0.0, 0.04, 0.0)))

    head_delta = Vector(m["head_base.x"]) - Vector((0.0, 0.0, 1.54))
    for b in eb:
        if any(k in b.name for k in ("eye", "jaw", "lip", "brow", "cheek", "nose", "ear", "chin", "tongue", "teeth")):
            b.head += head_delta
            b.tail += head_delta
        for s in ("l", "r"):
            if b.name.endswith(f".{s}") and any(
                f in b.name for f in ("thumb", "index", "middle", "ring", "pinky")
            ):
                hr = eb.get(f"hand_ref.{s}")
                if hr is not None:
                    off = hr.tail - Vector((0.68 if s == "l" else -0.68, 0.0, 1.38))
                    b.head += off
                    b.tail += off
    build.set_mode(arm, "OBJECT")
    return m


def _reset_pose_bones(arm):
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
        if "arp_ik_fk" in pb:
            pb["arp_ik_fk"] = 0.0
        if "arp_soft_ik" in pb:
            pb["arp_soft_ik"] = 0.0


def _key_pose_bones(arm, names: list[str], frame: int):
    for n in names:
        pb = arm.pose.bones.get(n)
        if pb is not None:
            pb.keyframe_insert(data_path="location", frame=frame)
            pb.keyframe_insert(data_path="rotation_euler", frame=frame)


# Presets that loop: anticipation and overshoot leave them alone (they would break the seam); their
# follow-through lag wraps around the cycle.
CYCLIC_PRESETS = ("idle", "walk", "wing_flap", "wing_glide", "wing_hover")
# One-shots whose legs would bend past straight if their curves ran past either end: their own timing
# (jump already crouches first) is kept, and anticipation and overshoot leave them alone.
_NO_WARP_PRESETS = ("jump", "crouch")
# Motion cycles per clip, so follow-through lags a fraction of one cycle, not of the clip.
_CYCLES = {"wing_flap": 2.0, "wing_hover": 3.0}


def _follow_depth(wing_chains) -> dict[int, list[str]]:
    """Bones that trail their parent for follow-through, by how many links down the chain they sit."""
    depth = {
        1: ["c_spine_02.x", "c_forearm_fk.l", "c_forearm_fk.r"],
        2: ["c_neck.x", "c_head.x"],
    }
    for _side, _w0, w1, w2 in wing_chains:
        depth[1].append(w1)
        depth[2].append(w2)
    return depth


def _check_knob(name: str, value: float) -> float:
    v = float(value)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1 (got {value})")
    return v


def apply_animation_preset(arm, preset: str, frame_start: int = 1,
                           duration: int = 60, anticipation: float = 0.0,
                           overshoot: float = 0.0,
                           follow_through: float = 0.0) -> tuple[int, int]:
    """Keyframe a built-in procedural animation (`idle`, `walk`, `wave`, `jump`,
    `crouch`, `hero_aim`, `wing_flap`, `wing_glide`, `wing_fold`, `wing_unfold`,
    `wing_hover`) onto `arm` starting at `frame_start`.
    Returns `(frame_start, frame_end)`.

    Motion-craft knobs, each 0..1 (0, the default, keys exactly the plain preset):
    - `anticipation`: one-shot presets first move a little the other way, then
      snap into the action (the first 20 % of the clip is re-timed).
    - `overshoot`: one-shot presets run a little past their end pose and settle
      back (the last 30 % is re-timed), where the preset's curve continues past
      its end (wave, hero_aim, wing_unfold). Neither applies to `jump` (it
      already crouches first) or `crouch`, whose knees would bend past straight.
    - `follow_through`: where the preset moves them, spine, neck, head, forearms
      and outer wing segments trail the bones they hang from (up to 4 % of one
      motion cycle per link), so motion ripples down the chain; in loops the lag
      wraps around, in one-shots it fades in and out so the first and last poses
      are unchanged.
    """
    if preset not in ANIMATION_PRESETS:
        raise ValueError(f"unknown animation preset '{preset}' (expected {ANIMATION_PRESETS})")
    anticipation = _check_knob("anticipation", anticipation)
    overshoot = _check_knob("overshoot", overshoot)
    follow_through = _check_knob("follow_through", follow_through)
    cyclic = preset in CYCLIC_PRESETS

    build.set_mode(arm, "POSE")
    pb = arm.pose.bones
    frame_end = frame_start + max(4, int(duration)) - 1
    wing_chains = _wing_chains(pb)
    tracked = [
        "c_root_master.x", "c_spine_01.x", "c_spine_02.x", "c_spine_02_add.x",
        "c_neck.x", "c_head.x", "c_arm_fk.l", "c_forearm_fk.l", "c_arm_fk.r",
        "c_forearm_fk.r", "c_hand_ik.l", "c_thigh_fk.l", "c_leg_fk.l",
        "c_foot_roll_cursor.l", "c_thigh_fk.r", "c_leg_fk.r", "c_foot_roll_cursor.r",
    ]
    for _side, w0, w1, w2 in wing_chains:
        for wn in (w0, w1, w2):
            if wn not in tracked:
                tracked.append(wn)

    def _smoothstep(x: float) -> float:
        x = max(0.0, min(1.0, x))
        return x * x * (3.0 - 2.0 * x)

    def _pose_wing_wave(phase: float, amp: float = 1.0) -> None:
        w0_ang = math.sin(phase) * 38.0 * amp
        w0_swp = math.cos(phase) * 10.0 * amp
        w1_ang = math.sin(phase - 0.75) * 28.0 * amp
        w1_tuck = max(0.0, math.sin(phase - 0.3)) * 14.0 * amp
        w2_ang = math.sin(phase - 1.50) * 24.0 * amp
        for side, w0, w1, w2 in wing_chains:
            sgn = 1.0 if side == "l" else -1.0
            if w0 in pb:
                pb[w0].rotation_euler = (
                    math.radians(w0_swp),
                    math.radians(sgn * w0_ang),
                    math.radians(sgn * w0_swp * 0.5),
                )
            if w1 in pb:
                pb[w1].rotation_euler = (
                    math.radians(w1_tuck),
                    math.radians(sgn * w1_ang),
                    0.0,
                )
            if w2 in pb:
                pb[w2].rotation_euler = (
                    0.0,
                    math.radians(sgn * w2_ang),
                    0.0,
                )

    def _pose_wing_fold(amount: float) -> None:
        amt = max(0.0, min(1.0, amount))
        for side, w0, w1, w2 in wing_chains:
            sgn = 1.0 if side == "l" else -1.0
            if w0 in pb:
                if "arp_wing_fold" in pb[w0]:
                    pb[w0]["arp_wing_fold"] = amt
                pb[w0].rotation_euler = (
                    math.radians(-18.0 * amt),
                    math.radians(sgn * -24.0 * amt),
                    math.radians(sgn * -62.0 * amt),
                )
            if w1 in pb:
                pb[w1].rotation_euler = (
                    math.radians(12.0 * amt),
                    math.radians(sgn * 18.0 * amt),
                    math.radians(sgn * 75.0 * amt),
                )
            if w2 in pb:
                pb[w2].rotation_euler = (
                    0.0,
                    math.radians(sgn * -14.0 * amt),
                    math.radians(sgn * -55.0 * amt),
                )

    def _pose_at(t: float) -> None:
        """Pose every bone for clip time `t` (0..1; the curves continue past both ends)."""
        _reset_pose_bones(arm)
        s2 = math.sin(t * 2.0 * math.pi)
        s4 = math.sin(t * 4.0 * math.pi)
        env = math.sin(t * math.pi)

        if preset == "idle":
            if "c_spine_02.x" in pb:
                pb["c_spine_02.x"].rotation_euler = (math.radians(2.5 * s2), 0.0, math.radians(3.0 * s2))
            if "c_head.x" in pb:
                pb["c_head.x"].rotation_euler = (math.radians(3.0 * s2), 0.0, math.radians(8.0 * s2))
            if "c_root_master.x" in pb:
                pb["c_root_master.x"].location = (0.015 * s2, 0.0, -0.01 * abs(s2))

        elif preset == "walk":
            if "c_root_master.x" in pb:
                pb["c_root_master.x"].location = (0.02 * s2, 0.0, -0.03 * abs(s2))
            if "c_spine_01.x" in pb:
                pb["c_spine_01.x"].rotation_euler = (0.0, math.radians(4.0 * s2), math.radians(-8.0 * s2))
            if "c_thigh_fk.l" in pb:
                pb["c_thigh_fk.l"].rotation_euler = (math.radians(-22.0 * s2), 0.0, 0.0)
            if "c_leg_fk.l" in pb:
                pb["c_leg_fk.l"].rotation_euler = (math.radians(28.0 * max(0.0, s2)), 0.0, 0.0)
            if "c_foot_roll_cursor.l" in pb:
                pb["c_foot_roll_cursor.l"].rotation_euler = (math.radians(16.0 * max(0.0, -s2)), 0.0, 0.0)
            if "c_thigh_fk.r" in pb:
                pb["c_thigh_fk.r"].rotation_euler = (math.radians(22.0 * s2), 0.0, 0.0)
            if "c_leg_fk.r" in pb:
                pb["c_leg_fk.r"].rotation_euler = (math.radians(28.0 * max(0.0, -s2)), 0.0, 0.0)
            if "c_foot_roll_cursor.r" in pb:
                pb["c_foot_roll_cursor.r"].rotation_euler = (math.radians(16.0 * max(0.0, s2)), 0.0, 0.0)
            if "c_arm_fk.l" in pb:
                pb["c_arm_fk.l"].rotation_euler = (math.radians(16.0 * s2), 0.0, 0.0)
            if "c_arm_fk.r" in pb:
                pb["c_arm_fk.r"].rotation_euler = (math.radians(-16.0 * s2), 0.0, 0.0)

        elif preset == "wave":
            if "c_arm_fk.r" in pb:
                pb["c_arm_fk.r"].rotation_euler = (math.radians(-20.0 * env), 0.0, math.radians(-35.0 * env))
            if "c_forearm_fk.r" in pb:
                pb["c_forearm_fk.r"].rotation_euler = (math.radians((-45.0 + 18.0 * s4) * env), 0.0, 0.0)
            if "c_head.x" in pb:
                pb["c_head.x"].rotation_euler = (math.radians(5.0 * env), math.radians(6.0 * env), math.radians(-10.0 * env))

        elif preset == "jump":
            if t < 0.25:
                k = t / 0.25
                dz = -0.10 * k
                knee = 28.0 * k
            elif t < 0.75:
                k = math.sin(((t - 0.25) / 0.5) * math.pi)
                dz = 0.24 * k - 0.05 * (1.0 - k)
                knee = 22.0 * k
            else:
                k = 1.0 - (t - 0.75) / 0.25
                dz = -0.06 * k
                knee = 18.0 * k
            if "c_root_master.x" in pb:
                pb["c_root_master.x"].location = (0.0, 0.0, dz)
            for s in ("l", "r"):
                if f"c_thigh_fk.{s}" in pb:
                    pb[f"c_thigh_fk.{s}"].rotation_euler = (math.radians(-knee * 0.7), 0.0, 0.0)
                if f"c_leg_fk.{s}" in pb:
                    pb[f"c_leg_fk.{s}"].rotation_euler = (math.radians(knee), 0.0, 0.0)

        elif preset == "crouch":
            if "c_root_master.x" in pb:
                pb["c_root_master.x"].location = (0.0, 0.0, -0.12 * env)
            for s in ("l", "r"):
                if f"c_thigh_fk.{s}" in pb:
                    pb[f"c_thigh_fk.{s}"].rotation_euler = (math.radians(-22.0 * env), 0.0, 0.0)
                if f"c_leg_fk.{s}" in pb:
                    pb[f"c_leg_fk.{s}"].rotation_euler = (math.radians(34.0 * env), 0.0, 0.0)

        elif preset == "hero_aim":
            if "c_arm_ik.l" in pb:
                pb["c_arm_ik.l"]["arp_ik_fk"] = 1.0
            if "c_hand_ik.l" in pb:
                pb["c_hand_ik.l"]["arp_soft_ik"] = 0.15
                pb["c_hand_ik.l"].location = (0.05 * env, -0.14 * env, 0.16 * env)
            if "c_arm_fk.r" in pb:
                pb["c_arm_fk.r"].rotation_euler = (math.radians(-16.0 * env), 0.0, math.radians(-12.0 * env))
            if "c_forearm_fk.r" in pb:
                pb["c_forearm_fk.r"].rotation_euler = (math.radians(-28.0 * env), 0.0, 0.0)
            if "c_head.x" in pb:
                pb["c_head.x"].rotation_euler = (math.radians(3.0 * env), 0.0, math.radians(-12.0 * env))

        elif preset == "wing_flap":
            phase = t * 4.0 * math.pi  # 2 organic flap cycles per clip
            _pose_wing_wave(phase, amp=1.0)
            if "c_spine_02.x" in pb:
                pb["c_spine_02.x"].rotation_euler = (math.radians(-4.0 * math.sin(phase - 0.5)), 0.0, 0.0)
            if "c_root_master.x" in pb:
                pb["c_root_master.x"].location = (0.0, 0.0, 0.03 * math.sin(phase - 0.8))

        elif preset == "wing_glide":
            s6 = math.sin(t * 6.0 * math.pi)
            for side, w0, w1, w2 in wing_chains:
                sgn = 1.0 if side == "l" else -1.0
                asym = 1.0 if side == "l" else -1.0
                if w0 in pb:
                    pb[w0].rotation_euler = (
                        math.radians(-4.0),
                        math.radians(sgn * (14.0 + 3.0 * s2)),
                        math.radians(sgn * -8.0),
                    )
                if w1 in pb:
                    pb[w1].rotation_euler = (
                        0.0,
                        math.radians(sgn * (4.0 + 3.5 * s4 + 1.5 * asym * s6)),
                        0.0,
                    )
                if w2 in pb:
                    pb[w2].rotation_euler = (
                        0.0,
                        math.radians(sgn * (5.0 * s6)),
                        0.0,
                    )
            if "c_root_master.x" in pb:
                pb["c_root_master.x"].location = (0.04 * s2, 0.0, 0.28 + 0.03 * s2)
                pb["c_root_master.x"].rotation_euler = (math.radians(14.0), math.radians(5.0 * s2), 0.0)
            if "c_spine_01.x" in pb:
                pb["c_spine_01.x"].rotation_euler = (math.radians(-8.0), 0.0, 0.0)
            for s in ("l", "r"):
                if f"c_thigh_fk.{s}" in pb:
                    pb[f"c_thigh_fk.{s}"].rotation_euler = (math.radians(14.0), 0.0, 0.0)
                if f"c_leg_fk.{s}" in pb:
                    pb[f"c_leg_fk.{s}"].rotation_euler = (math.radians(18.0), 0.0, 0.0)

        elif preset == "wing_fold":
            k = _smoothstep(t)
            _pose_wing_fold(k)
            if "c_spine_02.x" in pb:
                pb["c_spine_02.x"].rotation_euler = (math.radians(3.0 * k), 0.0, 0.0)

        elif preset == "wing_unfold":
            k = 1.0 - _smoothstep(t)
            # Subtle heroic chest lift & spread overshoot near the end of unfold
            overshoot = math.sin(max(0.0, (t - 0.65) / 0.35) * math.pi) if t > 0.65 else 0.0
            _pose_wing_fold(k)
            if overshoot > 0.0:
                for side, w0, _w1, _w2 in wing_chains:
                    sgn = 1.0 if side == "l" else -1.0
                    if w0 in pb:
                        e = pb[w0].rotation_euler
                        pb[w0].rotation_euler = (e.x, e.y + math.radians(sgn * 12.0 * overshoot), e.z)
            if "c_spine_02.x" in pb:
                pb["c_spine_02.x"].rotation_euler = (math.radians(-6.0 * (1.0 - k)), 0.0, 0.0)

        elif preset == "wing_hover":
            phase = t * 6.0 * math.pi  # 3 rhythmic hover beats per clip
            _pose_wing_wave(phase, amp=0.92)
            bob = 0.26 + 0.08 * math.sin(phase - 0.9)
            if "c_root_master.x" in pb:
                pb["c_root_master.x"].location = (0.015 * s2, 0.0, bob)
                pb["c_root_master.x"].rotation_euler = (math.radians(6.0 + 3.0 * math.sin(phase - 0.5)), 0.0, 0.0)
            if "c_spine_02.x" in pb:
                pb["c_spine_02.x"].rotation_euler = (math.radians(-5.0 * math.sin(phase - 0.4)), 0.0, 0.0)
            for s, ph_off in (("l", 0.0), ("r", 0.6)):
                if f"c_thigh_fk.{s}" in pb:
                    pb[f"c_thigh_fk.{s}"].rotation_euler = (
                        math.radians(-10.0 + 5.0 * math.sin(phase - 1.2 + ph_off)), 0.0, 0.0
                    )
                if f"c_leg_fk.{s}" in pb:
                    pb[f"c_leg_fk.{s}"].rotation_euler = (
                        math.radians(22.0 + 6.0 * math.sin(phase - 1.5 + ph_off)), 0.0, 0.0
                    )

    def _warp(t: float) -> float:
        """Clip time re-timed for anticipation and overshoot (one-shots only)."""
        if cyclic or preset in _NO_WARP_PRESETS:
            return t
        w = t
        if anticipation > 0.0 and t < 0.2:
            w -= anticipation * 0.2 * math.sin(math.pi * t / 0.2)
        if overshoot > 0.0 and t > 0.7:
            w += overshoot * 0.15 * math.sin(math.pi * (t - 0.7) / 0.3)
        return w

    followers = _follow_depth(wing_chains) if follow_through > 0.0 else {}
    for f in range(frame_start, frame_end + 1):
        bpy.context.scene.frame_set(f)
        t = (f - frame_start) / max(1.0, float(frame_end - frame_start))
        tw = _warp(t)
        trailing = {}
        for depth, names in followers.items():
            fade = 1.0 if cyclic else math.sin(math.pi * t)
            _pose_at(tw - follow_through * 0.04 * depth * fade / _CYCLES.get(preset, 1.0))
            for n in names:
                if n in pb:
                    trailing[n] = (pb[n].location.copy(), pb[n].rotation_euler.copy())
        _pose_at(tw)
        for n, (loc, rot) in trailing.items():
            pb[n].location = loc
            pb[n].rotation_euler = rot
        _key_pose_bones(arm, tracked, f)

    build.set_mode(arm, "OBJECT")
    return frame_start, frame_end


def chain_animations(arm, presets: list[str], frames_per_clip: int = 45,
                     anticipation: float = 0.0, overshoot: float = 0.0,
                     follow_through: float = 0.0) -> tuple[int, int]:
    """Multi-Stage Motion chaining: concatenate up to N procedural animation
    presets into one continuous timeline Action. The motion-craft knobs apply to
    every stage (see `apply_animation_preset`).
    """
    cur = 1
    end = 1
    for p in presets:
        _, end = apply_animation_preset(arm, p, frame_start=cur, duration=frames_per_clip,
                                        anticipation=anticipation, overshoot=overshoot,
                                        follow_through=follow_through)
        cur = end + 1
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = end
    return 1, end


def import_meshes(input_mesh: str) -> list:
    """Import supported geometry and return only newly created mesh objects."""
    before = set(bpy.data.objects)
    ext = os.path.splitext(input_mesh)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=input_mesh)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=input_mesh)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=input_mesh)
    else:
        raise ValueError(f"unsupported mesh extension '{ext}'")

    # The glTF importer can create hidden meshes for bone display shapes.
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.context.visible_objects
              if o not in before and o.type == "MESH" and len(o.data.vertices)]
    if not meshes:
        raise RuntimeError("no visible mesh with vertices found in input file")
    return meshes


def _core_binary(core_bin: str | None) -> str:
    """The Rust `arp-clone` core: the given path, $ARPC_BIN, this checkout's release build, or PATH."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (core_bin, os.environ.get("ARPC_BIN"),
                 os.path.join(here, "..", "..", "target", "release", "arp-clone"),
                 shutil.which("arp-clone")):
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise RuntimeError("split_clips needs the arp-clone core: build it (cargo build --release) or set ARPC_BIN")


def _glb_clip_names(path: str) -> list[str]:
    with open(path, "rb") as fh:
        head = fh.read(20)
        if len(head) < 20 or head[:4] != b"glTF":
            return []
        doc = json.loads(fh.read(struct.unpack_from("<I", head, 12)[0]))
    return [a.get("name", "") for a in doc.get("animations", [])]


def split_baked_clips(out_path: str, names: list[str], frames_per_clip: int, fps: float,
                      core_bin: str | None = None) -> list[dict]:
    """Cut the one baked strip of a one-click export into one clip per preset (`arp-clone split-clip`), then
    rewrite the animation contract and the manifest next to the GLB to list those clips."""
    found = _glb_clip_names(out_path)
    if len(found) != 1:
        raise RuntimeError(f"split_clips expects one baked clip in the export, found {len(found)}")
    tmp = out_path + ".split.glb"
    run = subprocess.run([_core_binary(core_bin), "split-clip", out_path, "--clip", found[0],
                          "--names", ",".join(names), "--keys", str(frames_per_clip), "--out", tmp],
                         capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f"split-clip failed: {run.stderr.strip() or run.stdout.strip()}")
    os.replace(tmp, out_path)
    clips = []
    for k, name in enumerate(names):
        first = 1 + k * frames_per_clip
        clips.append({
            "name": name,
            "frame_range": [first, first + frames_per_clip - 1],
            "length_s": round((frames_per_clip - 1) / fps, 6),
            "loop": name in CYCLIC_PRESETS,
            "events": [],
        })
    stem = os.path.splitext(out_path)[0]
    contract = f"{stem}.animation-contract.json"
    if os.path.isfile(contract):
        export_ops.write_animation_contract(out_path, clips, fps)
    manifest = f"{stem}.manifest.json"
    if os.path.isfile(manifest):
        with open(manifest, encoding="utf-8") as fh:
            data = json.load(fh)
        data["actions"] = [{"name": c["name"], "frame_start": c["frame_range"][0],
                            "frame_end": c["frame_range"][1]} for c in clips]
        with open(manifest, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
    return clips


def one_click_auto_rig(input_mesh: str, out_path: str, profile: str = "lampiao_gltf",
                       animations: list[str] | None = None,
                       target_height: float = 1.75, anticipation: float = 0.0,
                       overshoot: float = 0.0, follow_through: float = 0.0,
                       split_clips: bool = False, prepare_face: bool = False,
                       core_bin: str | None = None) -> dict:
    """End-to-end zero-marker 1-click auto-rig pipeline for any raw GLB/FBX/OBJ.
    The motion-craft knobs go to every chained animation (see `apply_animation_preset`).

    `prepare_face` runs Prepare Face before skinning (so a cut mouth is skinned too): it fills the mouth and brow
    shape keys from the head's geometry instead of leaving them empty; a face it cannot find changes nothing and
    is reported under `face`. `split_clips` exports one glTF clip per chained preset, named after it, instead of
    one strip (needs the arp-clone core)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    meshes = import_meshes(input_mesh)
    mesh = max(meshes, key=lambda o: len(o.data.vertices))
    # Treat the imported parts as a single character. Preserve the world
    # placement of clothing and accessories when detaching their old parents.
    bpy.context.view_layer.update()
    worlds = {part: part.matrix_world.copy() for part in meshes}
    bpy.ops.object.select_all(action="DESELECT")
    for part in meshes:
        part.parent = None
        part.matrix_world = worlds[part]
        if part.data.users > 1:
            part.data = part.data.copy()
        part.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    bpy.context.view_layer.update()
    if len(meshes) > 1:
        vertex_count = sum(len(part.data.vertices) for part in meshes)
        if "FINISHED" not in bpy.ops.object.join() or len(mesh.data.vertices) != vertex_count:
            raise RuntimeError("could not combine all input mesh parts")
    for o in list(bpy.data.objects):
        if o != mesh:
            bpy.data.objects.remove(o, do_unlink=True)

    norm_info = auto_orient_and_normalize_mesh(mesh, target_height=target_height)
    arm = build.create_reference_armature("human", char_name=mesh.name)
    auto_place_human_refs(arm, mesh)
    build.match_to_rig(arm)
    build.apply_bendy(arm)
    build.auto_eyelids(arm)
    face = None
    if prepare_face:
        try:
            changed, lines = face_ops.prepare_face(mesh, open_closed_mouth=True)
            face = {"changed": changed, "report": lines}
        except Exception as err:  # a face the detector cannot handle must not stop the rig
            face = {"changed": False, "report": [f"Prepare Face failed: {err}"]}
    skin_ops.bind_voxel(arm, [mesh], max_influences=4)
    build.ensure_facial_shape_keys(mesh)

    bake = False
    f_start, f_end = 1, 1
    if animations:
        f_start, f_end = chain_animations(arm, animations, frames_per_clip=45,
                                          anticipation=anticipation, overshoot=overshoot,
                                          follow_through=follow_through)
        bake = True

    profile = export_ops.canonical_profile(profile)
    rig_type = export_ops.PROFILES[profile]["rig_type"]
    export_ops.export_character(
        arm, [mesh], profile, rig_type, out_path,
        bake=bake, frame_start=f_start, frame_end=f_end,
        add_ik_bones=(profile == "ue5_mannequin"),
    )
    clips = None
    if split_clips and bake and len(animations) > 1:
        fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
        clips = split_baked_clips(out_path, list(animations), 45, fps, core_bin)
    empty = []
    keys = mesh.data.shape_keys
    if keys is not None:
        basis = keys.reference_key
        empty = [kb.name for kb in keys.key_blocks if kb != basis and face_ops._key_is_empty(kb, basis)]
    return {
        "out_path": out_path,
        "profile": profile,
        "bones": len(arm.data.bones),
        "check_rig_issues": len(build.check_rig(arm)),
        "animations": animations or [],
        "frames": [f_start, f_end] if bake else None,
        "clips": clips,
        "face": face,
        "empty_shape_keys": empty,
        **norm_info,
    }
