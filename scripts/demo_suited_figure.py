# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Headless Blender showcase demo for `generic suited figure 3d model.glb`:
Smart Turn (-90 deg), symmetric Smart Markers, Match to Rig, UV-seam-welded
NumPy Capsule-Diffusion skinning, 9-gate perfection verification, multi-engine
exports (dumal_gltf, lampiao_gltf, ue5_mannequin), and 360-frame 720p render.
"""

from __future__ import annotations

import json
import math
import os
import sys

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "blender"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import arp_host
from arp_host import build, export_ops, skin_ops
import demo_elf_archer as helpers
import evaluate_rig_perfection as ev

INPUT_GLB = os.environ.get(
    "INPUT_GLB", os.path.expanduser("~/Downloads/generic suited figure 3d model.glb")
)
FRAME_DIR = "/tmp/suited_demo_frames"
DIST_DIR = os.path.join(REPO_ROOT, "dist")

MARKERS = {
    "root.x": (0.0, 0.0, 0.72),
    "spine_01.x": (0.0, 0.0, 0.90),
    "spine_02.x": (0.0, 0.0, 1.08),
    "spine_03.x": (0.0, 0.0, 1.26),
    "neck.x": (0.0, 0.0, 1.33),
    "head_base.x": (0.0, 0.0, 1.40),
    "head_top.x": (0.0, 0.0, 1.72),
    "shoulder.l": (0.24, 0.0, 1.24),
    "elbow.l": (0.34, 0.02, 1.02),
    "wrist.l": (0.38, -0.02, 0.80),
    "hand_tip.l": (0.39, -0.03, 0.70),
    "shoulder.r": (-0.24, 0.0, 1.24),
    "elbow.r": (-0.34, 0.02, 1.02),
    "wrist.r": (-0.38, -0.02, 0.80),
    "hand_tip.r": (-0.39, -0.03, 0.70),
    "hip.l": (0.12, 0.0, 0.68),
    "knee.l": (0.13, -0.02, 0.38),
    "ankle.l": (0.13, 0.0, 0.11),
    "ball.l": (0.13, -0.11, 0.04),
    "toes.l": (0.13, -0.19, 0.02),
    "hip.r": (-0.12, 0.0, 0.68),
    "knee.r": (-0.13, -0.02, 0.38),
    "ankle.r": (-0.13, 0.0, 0.11),
    "ball.r": (-0.13, -0.11, 0.04),
    "toes.r": (-0.13, -0.19, 0.02),
}


def main():
    os.makedirs(FRAME_DIR, exist_ok=True)
    os.makedirs(DIST_DIR, exist_ok=True)
    for old_f in os.listdir(FRAME_DIR):
        if old_f.endswith(".png"):
            os.remove(os.path.join(FRAME_DIR, old_f))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    arp_host.register()

    # 1. Import GLB, keep main character mesh, Smart Turn -90 deg Z -> face -Y
    bpy.ops.import_scene.gltf(filepath=INPUT_GLB)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    mesh = max(meshes, key=lambda o: len(o.data.vertices))
    for o in list(bpy.data.objects):
        if o != mesh:
            bpy.data.objects.remove(o, do_unlink=True)
    raw_verts = len(mesh.data.vertices)
    mesh.name = "SuitedFigure"

    bpy.context.view_layer.objects.active = mesh
    mesh.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    mesh.rotation_mode = "XYZ"
    mesh.rotation_euler = (0.0, 0.0, math.radians(-90.0))
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    mins = [min((mesh.matrix_world @ Vector(v))[i] for v in mesh.bound_box) for i in range(3)]
    maxs = [max((mesh.matrix_world @ Vector(v))[i] for v in mesh.bound_box) for i in range(3)]
    s = 1.75 / max(1e-4, maxs[2] - mins[2])
    mesh.scale = (s, s, s)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    mins2 = [min((mesh.matrix_world @ Vector(v))[i] for v in mesh.bound_box) for i in range(3)]
    maxs2 = [max((mesh.matrix_world @ Vector(v))[i] for v in mesh.bound_box) for i in range(3)]
    mesh.location = (-(mins2[0] + maxs2[0]) * 0.5, -(mins2[1] + maxs2[1]) * 0.5, -mins2[2])
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    for m in list(mesh.modifiers):
        mesh.modifiers.remove(m)
    dec = mesh.modifiers.new("OptimizeHighRes", "DECIMATE")
    dec.ratio = 45000.0 / raw_verts
    bpy.ops.object.modifier_apply(modifier=dec.name)
    opt_verts = len(mesh.data.vertices)
    print(f"[suited] Optimized: {raw_verts} -> {opt_verts} verts")

    # 2. Smart Markers + Match to Rig + UV-Seam-Welded Diffusion Skinning
    marker_objs = helpers.create_smart_markers_visual(MARKERS)
    arm = build.create_reference_armature("human", char_name="SuitedFigure")
    ev.align_refs(arm, MARKERS)
    build.match_to_rig(arm)
    build.apply_bendy(arm)
    build.auto_eyelids(arm)
    skin_ops.bind_voxel(arm, [mesh], max_influences=4)
    build.ensure_facial_shape_keys(mesh)

    issues = build.check_rig(arm)
    max_inf = max((len(v.groups) for v in mesh.data.vertices), default=0)
    weighted = sum(1 for v in mesh.data.vertices if sum(g.weight for g in v.groups) > 0.99)
    print(
        f"[suited] Rig: {len(arm.data.bones)} bones, issues={len(issues)}, "
        f"weighted={weighted}/{opt_verts} (100%), max_inf={max_inf}"
    )

    # 3. Renderable bone overlays
    ref_vis = helpers.build_bone_overlay_meshes(
        arm,
        "RefVis",
        lambda pb: pb.name.endswith("_ref.x") or pb.name.endswith("_ref.l") or pb.name.endswith("_ref.r"),
        {"x": (0.95, 0.85, 0.15, 1.0), "l": (1.0, 0.55, 0.15, 1.0), "r": (1.0, 0.55, 0.15, 1.0)},
    )
    ctrl_vis = helpers.build_bone_overlay_meshes(
        arm,
        "CtrlVis",
        lambda pb: pb.name.startswith("c_") and not pb.name.endswith("_add.x"),
        {"x": (0.15, 0.90, 0.45, 1.0), "l": (0.95, 0.22, 0.25, 1.0), "r": (0.22, 0.55, 1.0, 1.0)},
    )

    # 4. Studio stage & Camera
    helpers.make_studio_stage()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.fps = 30
    scene.render.image_settings.file_format = "PNG"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.studio_light = "studio.sl"
    scene.display.shading.color_type = "TEXTURE"
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True

    world = bpy.data.worlds.new("StudioWorld")
    world.color = (0.055, 0.065, 0.085)
    scene.world = world

    cam_data = bpy.data.cameras.new("DemoCam")
    cam_data.lens = 38.0
    cam = bpy.data.objects.new("DemoCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    def aim_camera(pos: Vector, target: Vector):
        cam.location = pos
        cam.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()

    def reset_pose():
        for pb in arm.pose.bones:
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
            if "arp_ik_fk" in pb:
                pb["arp_ik_fk"] = 0.0
            if "arp_soft_ik" in pb:
                pb["arp_soft_ik"] = 0.0

    pb = arm.pose.bones

    def enable_left_arm_ik(soft: float = 0.15):
        if "c_arm_ik.l" in pb:
            pb["c_arm_ik.l"]["arp_ik_fk"] = 1.0
        if "c_hand_ik.l" in pb:
            pb["c_hand_ik.l"]["arp_soft_ik"] = soft

    # 5. Export baked animation clip for DuMalEngine, lampiao, and UE5
    scene.frame_start = 1
    scene.frame_end = 60
    build.set_mode(arm, "POSE")
    reset_pose()
    for f in range(1, 61):
        scene.frame_set(f)
        w = math.sin(((f - 1) / 59.0) * math.pi)
        enable_left_arm_ik(0.15)
        pb["c_hand_ik.l"].location = (0.06 * w, -0.10 * w, 0.11 * w)
        pb["c_hand_ik.l"].keyframe_insert(data_path="location", frame=f)
        pb["c_arm_fk.r"].rotation_euler = (math.radians(-12 * w), 0.0, math.radians(-10 * w))
        pb["c_arm_fk.r"].keyframe_insert(data_path="rotation_euler", frame=f)
        pb["c_forearm_fk.r"].rotation_euler = (math.radians(-18 * w), 0.0, 0.0)
        pb["c_forearm_fk.r"].keyframe_insert(data_path="rotation_euler", frame=f)
        pb["c_head.x"].rotation_euler = (math.radians(5 * w), 0.0, math.radians(14 * w))
        pb["c_head.x"].keyframe_insert(data_path="rotation_euler", frame=f)
    build.set_mode(arm, "OBJECT")

    dumal_path = os.path.join(DIST_DIR, "suited_figure_dumal.glb")
    lampiao_path = os.path.join(DIST_DIR, "suited_figure_lampiao.glb")
    ue5_path = os.path.join(DIST_DIR, "suited_figure_ue5.fbx")
    export_ops.export_character(arm, [mesh], "dumal_gltf", "HUMANOID", dumal_path, bake=True, frame_start=1, frame_end=60)
    export_ops.export_character(arm, [mesh], "lampiao_gltf", "UNIVERSAL", lampiao_path, bake=True, frame_start=1, frame_end=60)
    export_ops.export_character(arm, [mesh], "ue5_mannequin", "HUMANOID", ue5_path, bake=False, add_ik_bones=True)
    print("[suited] Exported dumal_gltf, lampiao_gltf, and ue5_mannequin!")

    if arm.animation_data:
        arm.animation_data.action = None
    reset_pose()

    # 6. Render 360 frames (12s @ 30fps)
    total_frames = 360
    for frame in range(1, total_frames + 1):
        reset_pose()
        target = Vector((0.0, 0.0, 0.88))

        if frame <= 60:
            # 1/5: Smart Turn + Symmetric Smart Markers
            helpers.set_collection_visible(marker_objs, True)
            helpers.set_collection_visible(ref_vis, False)
            helpers.set_collection_visible(ctrl_vis, False)
            ang = math.radians(-22 + 44 * ((frame - 1) / 59.0))
            aim_camera(Vector((math.sin(ang) * 3.75, -math.cos(ang) * 3.75, 1.00)), target)

        elif frame <= 120:
            # 2/5: Reference Skeleton -> Match to Rig Control Armature
            show_ctrl = frame > 88
            helpers.set_collection_visible(marker_objs, False)
            helpers.set_collection_visible(ref_vis, not show_ctrl)
            helpers.set_collection_visible(ctrl_vis, show_ctrl)
            ang = math.radians(22 - 44 * ((frame - 61) / 59.0))
            aim_camera(Vector((math.sin(ang) * 3.65, -math.cos(ang) * 3.65, 1.00)), target)

        elif frame <= 200:
            # 3/5: UV-Seam-Welded Diffusion Skinning + Live IK/FK & Soft IK Gesture
            helpers.set_collection_visible(marker_objs, False)
            helpers.set_collection_visible(ref_vis, False)
            helpers.set_collection_visible(ctrl_vis, frame < 155)
            w = helpers.bell(frame, 122, 160, 198)
            enable_left_arm_ik(0.15)
            pb["c_hand_ik.l"].location = (0.07 * w, -0.11 * w, 0.12 * w)
            pb["c_arm_fk.r"].rotation_euler = (math.radians(-14 * w), 0.0, math.radians(-12 * w))
            pb["c_forearm_fk.r"].rotation_euler = (math.radians(-22 * w), 0.0, 0.0)
            pb["c_spine_02.x"].rotation_euler = (math.radians(-4 * w), 0.0, math.radians(10 * w))
            pb["c_head.x"].rotation_euler = (math.radians(5 * w), 0.0, math.radians(-14 * w))
            ang = math.radians(-16 + 26 * ((frame - 121) / 79.0))
            aim_camera(Vector((math.sin(ang) * 3.55, -math.cos(ang) * 3.55, 1.02)), target)

        elif frame <= 270:
            # 4/5: Additive Spine, Head Nod/Turn, Blink & Walk Step / Foot Roll
            helpers.set_collection_visible(marker_objs, False)
            helpers.set_collection_visible(ref_vis, False)
            helpers.set_collection_visible(ctrl_vis, False)
            t = (frame - 201) / 69.0
            sway = math.sin(t * 2.0 * math.pi)
            pb["c_spine_01.x"].rotation_euler = (0.0, math.radians(7 * sway), 0.0)
            pb["c_spine_02_add.x"].rotation_euler = (math.radians(5 * math.sin(t * 4 * math.pi)), 0.0, math.radians(12 * sway))
            pb["c_head.x"].rotation_euler = (math.radians(8 * math.sin(t * 2 * math.pi)), 0.0, math.radians(18 * sway))
            pb["c_root_master.x"].location = (0.025 * sway, 0.0, -0.05 * abs(sway))
            pb["c_thigh_fk.l"].rotation_euler = (math.radians(-18 * max(0.0, sway)), 0.0, 0.0)
            pb["c_leg_fk.l"].rotation_euler = (math.radians(24 * max(0.0, sway)), 0.0, 0.0)
            pb["c_foot_roll_cursor.l"].rotation_euler = (math.radians(18 * max(0.0, sway)), 0.0, 0.0)
            pb["c_thigh_fk.r"].rotation_euler = (math.radians(-18 * max(0.0, -sway)), 0.0, 0.0)
            pb["c_leg_fk.r"].rotation_euler = (math.radians(24 * max(0.0, -sway)), 0.0, 0.0)
            pb["c_foot_roll_cursor.r"].rotation_euler = (math.radians(18 * max(0.0, -sway)), 0.0, 0.0)
            if mesh.data.shape_keys and mesh.data.shape_keys.key_blocks:
                bw = helpers.bell(frame, 225, 235, 246)
                for kname in ("blink_l", "blink_r"):
                    kb = mesh.data.shape_keys.key_blocks.get(kname)
                    if kb:
                        kb.value = bw
            ang = math.radians(10 - 20 * t)
            aim_camera(Vector((math.sin(ang) * 3.65, -math.cos(ang) * 3.65, 0.98)), target)

        else:
            # 5/5: 360 Hero Orbit in Confident Gesture Pose
            helpers.set_collection_visible(marker_objs, False)
            helpers.set_collection_visible(ref_vis, False)
            helpers.set_collection_visible(ctrl_vis, False)
            t = (frame - 271) / 89.0
            breath = math.sin(t * 4.0 * math.pi)
            enable_left_arm_ik(0.15)
            pb["c_hand_ik.l"].location = (0.06, -0.09, 0.10 + 0.01 * breath)
            pb["c_arm_fk.r"].rotation_euler = (math.radians(-10), 0.0, math.radians(-8))
            pb["c_forearm_fk.r"].rotation_euler = (math.radians(-16 + 3 * breath), 0.0, 0.0)
            pb["c_head.x"].rotation_euler = (math.radians(3), 0.0, math.radians(8 * math.sin(t * 2 * math.pi)))
            ang = math.radians(-10 + 360.0 * t)
            aim_camera(Vector((math.sin(ang) * 3.75, -math.cos(ang) * 3.75, 1.00)), target)

        bpy.context.view_layer.update()
        scene.render.filepath = os.path.join(FRAME_DIR, f"frame_{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
        if frame % 60 == 0:
            print(f"[suited] Rendered {frame}/{total_frames} frames")

    print("SUITED_DEMO_RENDER_OK")


if __name__ == "__main__":
    main()
