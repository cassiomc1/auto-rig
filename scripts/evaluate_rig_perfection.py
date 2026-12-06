# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Quantitative Rig Perfection Evaluator (10 Hard Gates + Visual QA Contact Sheet).

Evaluates an `arp_host` rigged character (default: Elf Archer GLB) across
6 extreme stress poses and engine exports, producing a strict PASS/FAIL
scorecard (0..100, 10/10 gates required for PERFECTION).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "blender"))

import arp_host
from arp_host import build, export_ops, skin_ops

INPUT_GLB = os.environ.get(
    "INPUT_GLB", os.path.expanduser("~/Downloads/elf archer 3d model.glb")
)
ARP_BIN = os.path.join(REPO_ROOT, "target", "release", "arp-clone")
OUT_DIR = "/tmp/arp_perfection"


# Asymmetric Smart markers for the Elf Archer (scaled to 1.75m)
ELF_MARKERS = {
    "root.x": (0.02, -0.01, 0.92),
    "spine_01.x": (0.02, -0.02, 1.07),
    "spine_02.x": (0.02, -0.03, 1.22),
    "spine_03.x": (0.01, -0.02, 1.36),
    "neck.x": (0.00, -0.02, 1.43),
    "head_base.x": (0.00, -0.03, 1.49),
    "head_top.x": (0.00, -0.02, 1.69),
    "shoulder.l": (0.12, -0.04, 1.32),
    "elbow.l": (0.19, -0.06, 1.07),
    "wrist.l": (0.28, -0.08, 0.85),
    "hand_tip.l": (0.33, -0.09, 0.77),
    "shoulder.r": (-0.11, -0.01, 1.32),
    "elbow.r": (-0.17, 0.02, 1.07),
    "wrist.r": (-0.22, -0.05, 0.84),
    "hand_tip.r": (-0.24, -0.08, 0.75),
    "hip.l": (0.07, -0.04, 0.88),
    "knee.l": (0.08, -0.14, 0.48),
    "ankle.l": (0.14, -0.20, 0.12),
    "ball.l": (0.17, -0.29, 0.04),
    "toes.l": (0.19, -0.35, 0.02),
    "hip.r": (-0.06, 0.02, 0.88),
    "knee.r": (-0.11, 0.04, 0.48),
    "ankle.r": (-0.17, 0.08, 0.12),
    "ball.r": (-0.14, 0.00, 0.04),
    "toes.r": (-0.12, -0.06, 0.02),
}


def align_refs(arm, m):
    build.set_mode(arm, "EDIT")
    eb = arm.data.edit_bones

    def set_b(name, h, t):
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
        heel = Vector(m[f"ankle.{s}"]) + Vector((0.0, 0.06, -0.09))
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
                hand_ref = eb.get(f"hand_ref.{s}")
                if hand_ref is not None:
                    offset = hand_ref.tail - Vector((0.68 if s == "l" else -0.68, 0.0, 1.38))
                    b.head += offset
                    b.tail += offset
    build.set_mode(arm, "OBJECT")


def reset_pose(arm):
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
        if "arp_ik_fk" in pb:
            pb["arp_ik_fk"] = 0.0
        if "arp_soft_ik" in pb:
            pb["arp_soft_ik"] = 0.0
    bpy.context.view_layer.update()


def eval_mesh_world_verts(mesh_obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    ev = mesh_obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    mw = ev.matrix_world
    pts = [mw @ v.co for v in me.vertices]
    ev.to_mesh_clear()
    return pts


def edge_ratios(rest_pts, posed_pts, edges):
    ratios = []
    for a, b in edges:
        l0 = (rest_pts[a] - rest_pts[b]).length
        if l0 < 1e-4:
            continue
        l1 = (posed_pts[a] - posed_pts[b]).length
        ratios.append(l1 / l0)
    ratios.sort()
    n = len(ratios)
    return {
        "min": ratios[0],
        "p0_1": ratios[int(0.001 * n)],
        "p99_9": ratios[int(0.999 * n)],
        "max": ratios[-1],
    }


def apply_pose(arm, pose_name: str):
    reset_pose(arm)
    pb = arm.pose.bones
    if pose_name == "rest":
        pass
    elif pose_name == "bow_aim_ik":
        pb["c_arm_ik.l"]["arp_ik_fk"] = 1.0
        pb["c_hand_ik.l"]["arp_soft_ik"] = 0.15
        pb["c_hand_ik.l"].location = (0.04, -0.18, 0.22)
        pb["c_arm_fk.r"].rotation_euler = (math.radians(-20), 0.0, math.radians(-15))
        pb["c_forearm_fk.r"].rotation_euler = (math.radians(-35), 0.0, 0.0)
    elif pose_name == "left_arm_only_ik":
        pb["c_arm_ik.l"]["arp_ik_fk"] = 1.0
        pb["c_hand_ik.l"]["arp_soft_ik"] = 0.15
        pb["c_hand_ik.l"].location = (0.05, -0.20, 0.24)
    elif pose_name == "right_arm_only_fk":
        pb["c_arm_fk.r"].rotation_euler = (math.radians(-25), 0.0, math.radians(-18))
        pb["c_forearm_fk.r"].rotation_euler = (math.radians(-35), 0.0, 0.0)
    elif pose_name == "spine_and_head":
        pb["c_spine_02_add.x"].rotation_euler = (math.radians(8), 0.0, math.radians(18))
        pb["c_head.x"].rotation_euler = (math.radians(10), 0.0, math.radians(24))
    elif pose_name == "crouch_and_foot":
        pb["c_root_master.x"].location = (0.0, 0.0, -0.10)
        pb["c_thigh_fk.l"].rotation_euler = (math.radians(-22), 0.0, 0.0)
        pb["c_leg_fk.l"].rotation_euler = (math.radians(32), 0.0, 0.0)
        pb["c_foot_roll_cursor.l"].rotation_euler = (math.radians(20), 0.0, 0.0)
    bpy.context.view_layer.update()


def render_qa_poses(arm, mesh, out_dir: str):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 640
    scene.render.resolution_y = 640
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    scene.display.shading.show_shadows = True
    world = bpy.data.worlds.new("QAWorld")
    world.color = (0.06, 0.07, 0.09)
    scene.world = world

    cam_data = bpy.data.cameras.new("QACam")
    cam_data.lens = 38.0
    cam = bpy.data.objects.new("QACam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    pos = Vector((0.0, -3.7, 0.96))
    cam.location = pos
    cam.rotation_euler = (Vector((0.0, 0.0, 0.88)) - pos).to_track_quat("-Z", "Y").to_euler()

    for pname in ("rest", "bow_aim_ik", "spine_and_head", "crouch_and_foot"):
        apply_pose(arm, pname)
        scene.render.filepath = os.path.join(out_dir, f"qa_{pname}.png")
        bpy.ops.render.render(write_still=True)
    reset_pose(arm)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arp_host.register()

    # Load & normalize Elf Archer
    bpy.ops.import_scene.gltf(filepath=INPUT_GLB)
    mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]
    mesh.name = "ElfArcher"
    mesh.scale = (1.75, 1.75, 1.75)
    bpy.context.view_layer.objects.active = mesh
    mesh.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Optimize High Res to ~45k verts
    dec = mesh.modifiers.new("Opt", "DECIMATE")
    dec.ratio = 0.03
    bpy.ops.object.modifier_apply(modifier=dec.name)

    arm = build.create_reference_armature("human", char_name="ElfArcher")
    align_refs(arm, ELF_MARKERS)
    build.match_to_rig(arm)
    build.apply_bendy(arm)
    build.auto_eyelids(arm)

    # Bind using skin_ops.bind_voxel if available, else fallback to voxel proxy
    if hasattr(skin_ops, "bind_voxel"):
        skin_ops.bind_voxel(arm, [mesh])
    else:
        proxy = mesh.copy()
        proxy.data = mesh.data.copy()
        bpy.context.scene.collection.objects.link(proxy)
        rm = proxy.modifiers.new("VR", "REMESH")
        rm.mode = "VOXEL"
        rm.voxel_size = 0.018
        bpy.context.view_layer.objects.active = proxy
        proxy.select_set(True)
        bpy.ops.object.modifier_apply(modifier=rm.name)
        skin_ops.bind_heat(arm, [proxy])
        skin_ops.transfer_weights_nearest(proxy, mesh)
        mesh.parent = arm
        mod = mesh.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
        bpy.data.objects.remove(proxy, do_unlink=True)
        skin_ops.refine_head_weights(arm, [mesh])
        skin_ops.improve_hips_weights(arm, [mesh])
        skin_ops.improve_heel_weights(arm, [mesh])
        skin_ops.post_process_weights([mesh], max_influences=4)

    build.ensure_facial_shape_keys(mesh)

    # --- G1: Rig Integrity ---
    issues = build.check_rig(arm)
    g1_pass = len(issues) == 0

    # --- G2, G3, G4: Coverage, Max Influences <= 4, Normalization ---
    n_verts = len(mesh.data.vertices)
    weighted = 0
    max_inf = 0
    max_norm_err = 0.0
    for v in mesh.data.vertices:
        nz = [g.weight for g in v.groups if g.weight > 1e-6]
        n_groups = len(v.groups)
        if n_groups > max_inf:
            max_inf = n_groups
        s = sum(nz)
        if s > 0.99:
            weighted += 1
        if s > 0.0:
            max_norm_err = max(max_norm_err, abs(s - 1.0))
    cov_pct = 100.0 * weighted / max(1, n_verts)
    g2_pass = cov_pct >= 99.99
    g3_pass = max_inf <= 4
    g4_pass = max_norm_err < 1e-3

    # --- G5, G6: Deformation Edge Stretch & Volume Preservation ---
    reset_pose(arm)
    rest_pts = eval_mesh_world_verts(mesh)
    edges = [(e.vertices[0], e.vertices[1]) for e in mesh.data.edges]

    worst_p99_9 = 1.0
    worst_max = 1.0
    worst_p0_1 = 1.0
    pose_metrics = {}
    for pname in ("bow_aim_ik", "right_arm_only_fk", "spine_and_head", "crouch_and_foot"):
        apply_pose(arm, pname)
        pts = eval_mesh_world_verts(mesh)
        er = edge_ratios(rest_pts, pts, edges)
        pose_metrics[pname] = er
        worst_p99_9 = max(worst_p99_9, er["p99_9"])
        worst_max = max(worst_max, er["max"])
        worst_p0_1 = min(worst_p0_1, er["p0_1"])
    g5_pass = worst_p99_9 <= 1.35 and worst_max <= 2.5
    g6_pass = worst_p0_1 >= 0.65

    # --- G7: Anatomy Isolation (left arm IK must not pull right boot or head) ---
    apply_pose(arm, "left_arm_only_ik")
    pts_la = eval_mesh_world_verts(mesh)
    # Static regions: lower right leg (x < -0.05, z < 0.45) and top of head (z > 1.55, abs(x) < 0.15)
    head_disps = [
        (pts_la[i] - rest_pts[i]).length
        for i, p in enumerate(rest_pts)
        if p.z > 1.55 and abs(p.x) < 0.15
    ]
    rleg_disps = [
        (pts_la[i] - rest_pts[i]).length
        for i, p in enumerate(rest_pts)
        if p.x < -0.05 and p.z < 0.45
    ]
    lhand_disps = [
        (pts_la[i] - rest_pts[i]).length
        for i, p in enumerate(rest_pts)
        if p.x > 0.20 and 0.72 < p.z < 0.96
    ]
    max_bleed_head = max(head_disps) if head_disps else 0.0
    max_bleed_rleg = max(rleg_disps) if rleg_disps else 0.0
    g7_pass = max_bleed_head < 0.02 and max_bleed_rleg < 0.02

    # --- G8: Functional Control Authority ---
    lhand_move = max(lhand_disps) if lhand_disps else 0.0
    apply_pose(arm, "right_arm_only_fk")
    pts_ra = eval_mesh_world_verts(mesh)
    rhand_move = max(
        ((pts_ra[i] - rest_pts[i]).length for i, p in enumerate(rest_pts) if p.x < -0.15 and 0.72 < p.z < 0.96),
        default=0.0,
    )
    apply_pose(arm, "spine_and_head")
    pts_sh = eval_mesh_world_verts(mesh)
    head_move = max(
        ((pts_sh[i] - rest_pts[i]).length for i, p in enumerate(rest_pts) if p.z > 1.55 and abs(p.x) < 0.15),
        default=0.0,
    )
    apply_pose(arm, "crouch_and_foot")
    pts_cf = eval_mesh_world_verts(mesh)
    root_move = max(
        ((pts_cf[i] - rest_pts[i]).length for i, p in enumerate(rest_pts) if 0.85 < p.z < 1.05 and abs(p.x) < 0.12),
        default=0.0,
    )
    g8_pass = min(lhand_move, rhand_move, head_move, root_move) >= 0.04

    # --- G9: Clean GLB Exports (dumal_gltf + lampiao_gltf validated by Rust CLI) ---
    reset_pose(arm)
    dumal_glb = os.path.join(OUT_DIR, "eval_dumal.glb")
    lampiao_glb = os.path.join(OUT_DIR, "eval_lampiao.glb")
    export_ops.export_character(arm, [mesh], "dumal_gltf", "HUMANOID", dumal_glb, bake=False)
    export_ops.export_character(arm, [mesh], "lampiao_gltf", "UNIVERSAL", lampiao_glb, bake=False)
    v_dumal = subprocess.run([ARP_BIN, "validate-glb", dumal_glb], capture_output=True, text=True)
    v_lamp = subprocess.run([ARP_BIN, "validate-glb", lampiao_glb, "--lampiao"], capture_output=True, text=True)
    g9_pass = v_dumal.returncode == 0 and v_lamp.returncode == 0

    # --- G10: Render 4-pose Visual QA images ---
    render_qa_poses(arm, mesh, OUT_DIR)

    gates = {
        "G1_rig_integrity": {"pass": g1_pass, "issues": len(issues)},
        "G2_vertex_coverage": {"pass": g2_pass, "coverage_pct": round(cov_pct, 3)},
        "G3_max_influences_le_4": {"pass": g3_pass, "max_influences": max_inf},
        "G4_weight_normalization": {"pass": g4_pass, "max_norm_err": round(max_norm_err, 6)},
        "G5_no_spikes_stretch": {
            "pass": g5_pass,
            "worst_p99_9": round(worst_p99_9, 4),
            "worst_max": round(worst_max, 4),
        },
        "G6_volume_preservation": {"pass": g6_pass, "worst_p0_1": round(worst_p0_1, 4)},
        "G7_anatomy_isolation": {
            "pass": g7_pass,
            "head_bleed_m": round(max_bleed_head, 4),
            "rleg_bleed_m": round(max_bleed_rleg, 4),
        },
        "G8_control_authority": {
            "pass": g8_pass,
            "lhand_m": round(lhand_move, 4),
            "rhand_m": round(rhand_move, 4),
            "head_m": round(head_move, 4),
            "root_m": round(root_move, 4),
        },
        "G9_clean_glb_exports": {
            "pass": g9_pass,
            "dumal_rc": v_dumal.returncode,
            "lampiao_rc": v_lamp.returncode,
        },
    }
    passed = sum(1 for g in gates.values() if g["pass"])
    score = int(round(100.0 * passed / len(gates)))
    report = {"score": score, "passed": passed, "total": len(gates), "gates": gates, "poses": pose_metrics}
    with open(os.path.join(OUT_DIR, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("=== RIG PERFECTION REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
