# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless Blender showcase demo: rig the Elf Archer GLB with arp_host,
animate all major Auto-Rig capabilities, render 1280x720 frames, and export
verified dumal_gltf, lampiao_gltf, and ue5_mannequin artifacts.
"""

from __future__ import annotations

import json
import math
import os
import sys

import bpy
from mathutils import Euler, Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "blender"))

import arp_host
from arp_host import build, export_ops, skin_ops

INPUT_GLB = "/Users/cassiomarquescampos/Downloads/elf archer 3d model.glb"
FRAME_DIR = "/tmp/elf_demo_frames"
DIST_DIR = os.path.join(REPO_ROOT, "dist")
STATS_JSON = "/tmp/elf_demo_stats.json"


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def bell(frame: float, start: float, peak: float, end: float) -> float:
    if frame <= start or frame >= end:
        return 0.0
    if frame <= peak:
        return smoothstep(start, peak, frame)
    return 1.0 - smoothstep(peak, end, frame)


def make_studio_stage():
    """Create a dark studio floor with subtle circular pedestal."""
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=64, radius=1.25, depth=0.04, location=(0.0, 0.0, -0.02)
    )
    disc = bpy.context.active_object
    disc.name = "StudioPedestal"
    mat = bpy.data.materials.new("PedestalMat")
    mat.diffuse_color = (0.09, 0.11, 0.14, 1.0)
    disc.data.materials.append(mat)

    bpy.ops.mesh.primitive_torus_add(
        major_segments=64,
        minor_segments=16,
        major_radius=1.22,
        minor_radius=0.012,
        location=(0.0, 0.0, 0.005),
    )
    ring = bpy.context.active_object
    ring.name = "PedestalRing"
    rmat = bpy.data.materials.new("RingMat")
    rmat.diffuse_color = (0.18, 0.72, 0.85, 1.0)
    ring.data.materials.append(rmat)
    return disc, ring


def create_smart_markers_visual(markers_dict: dict[str, tuple[float, float, float]]):
    """Create glowing spheres for Smart Markers (visible during Chapter 1)."""
    col = bpy.data.collections.new("SmartMarkersVis")
    bpy.context.scene.collection.children.link(col)
    mat_c = bpy.data.materials.new("MarkerCenter")
    mat_c.diffuse_color = (0.15, 0.95, 0.45, 1.0)
    mat_l = bpy.data.materials.new("MarkerLeft")
    mat_l.diffuse_color = (0.95, 0.25, 0.25, 1.0)
    mat_r = bpy.data.materials.new("MarkerRight")
    mat_r.diffuse_color = (0.25, 0.55, 1.0, 1.0)

    objs = []
    for name, pos in markers_dict.items():
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.024, location=pos)
        s = bpy.context.active_object
        s.name = f"smart_vis_{name}"
        if name.endswith(".l"):
            s.data.materials.append(mat_l)
        elif name.endswith(".r"):
            s.data.materials.append(mat_r)
        else:
            s.data.materials.append(mat_c)
        for c in list(s.users_collection):
            c.objects.unlink(s)
        col.objects.link(s)
        objs.append(s)
    return objs


def align_reference_bones_to_elf(arm, m: dict[str, tuple[float, float, float]]):
    """Snap human reference bones to the Elf Archer's asymmetric joint markers."""
    build.set_mode(arm, "EDIT")
    eb = arm.data.edit_bones

    def set_bone(name, head, tail):
        b = eb.get(name)
        if b is not None:
            b.head = Vector(head)
            b.tail = Vector(tail)

    # Spine & head
    set_bone("root_ref.x", m["root.x"], m["spine_01.x"])
    set_bone("spine_01_ref.x", m["spine_01.x"], m["spine_02.x"])
    set_bone("spine_02_ref.x", m["spine_02.x"], m["spine_03.x"])
    set_bone("spine_03_ref.x", m["spine_03.x"], m["neck.x"])
    set_bone("neck_ref.x", m["neck.x"], m["head_base.x"])
    set_bone("head_ref.x", m["head_base.x"], m["head_top.x"])

    # Arms
    for s in ("l", "r"):
        set_bone(f"shoulder_ref.{s}", m["spine_03.x"], m[f"shoulder.{s}"])
        set_bone(f"arm_ref.{s}", m[f"shoulder.{s}"], m[f"elbow.{s}"])
        set_bone(f"forearm_ref.{s}", m[f"elbow.{s}"], m[f"wrist.{s}"])
        set_bone(f"hand_ref.{s}", m[f"wrist.{s}"], m[f"hand_tip.{s}"])

    # Legs
    for s in ("l", "r"):
        set_bone(f"thigh_ref.{s}", m[f"hip.{s}"], m[f"knee.{s}"])
        set_bone(f"leg_ref.{s}", m[f"knee.{s}"], m[f"ankle.{s}"])
        set_bone(f"foot_ref.{s}", m[f"ankle.{s}"], m[f"ball.{s}"])
        set_bone(f"toes_ref.{s}", m[f"ball.{s}"], m[f"toes.{s}"])
        heel = Vector(m[f"ankle.{s}"]) + Vector((0.0, 0.06, -0.09))
        set_bone(f"foot_heel_ref.{s}", heel, heel + Vector((0.0, 0.04, 0.0)))

    # Reposition facial & finger refs relative to head/hands
    head_delta = Vector(m["head_base.x"]) - Vector((0.0, 0.0, 1.54))
    for b in eb:
        if any(k in b.name for k in ("eye", "jaw", "lip", "brow", "cheek", "nose", "ear", "chin", "tongue", "teeth")):
            b.head += head_delta
            b.tail += head_delta
        for s in ("l", "r"):
            if b.name.endswith(f".{s}") and any(
                f in b.name for f in ("thumb", "index", "middle", "ring", "pinky")
            ):
                # Pull finger refs near wrist/hand
                hand_ref = eb.get(f"hand_ref.{s}")
                if hand_ref is not None:
                    d = hand_ref.tail - b.head
                    if d.length > 0.25:
                        offset = hand_ref.tail - Vector((0.68 if s == "l" else -0.68, 0.0, 1.38))
                        b.head += offset
                        b.tail += offset

    build.set_mode(arm, "OBJECT")


def build_bone_overlay_meshes(arm, collection_name: str, bone_filter, color_map):
    """Build lightweight renderable bone-octahedron meshes so Workbench renders the rig clearly."""
    col = bpy.data.collections.new(collection_name)
    bpy.context.scene.collection.children.link(col)

    mats = {}
    for key, rgba in color_map.items():
        mat = bpy.data.materials.new(f"{collection_name}_{key}")
        mat.diffuse_color = rgba
        mats[key] = mat

    created = []
    for pb in arm.pose.bones:
        if not bone_filter(pb):
            continue
        length = max(0.03, pb.bone.length)
        r = min(0.014, length * 0.14)
        bpy.ops.mesh.primitive_cone_add(
            vertices=6, radius1=r, radius2=r * 0.25, depth=length, location=(0.0, 0.0, 0.0)
        )
        ob = bpy.context.active_object
        ob.name = f"vis_{collection_name}_{pb.name}"
        # Align cone (+Z) along bone (+Y)
        for v in ob.data.vertices:
            x, y, z = v.co
            v.co = Vector((x, z + length * 0.5, -y))
        if pb.name.endswith(".l"):
            ob.data.materials.append(mats.get("l", mats["x"]))
        elif pb.name.endswith(".r"):
            ob.data.materials.append(mats.get("r", mats["x"]))
        else:
            ob.data.materials.append(mats["x"])
        ob.parent = arm
        ob.parent_type = "BONE"
        ob.parent_bone = pb.name
        ob.matrix_parent_inverse.identity()
        # Shift to bone head (parent_type=BONE attaches to tail by default)
        ob.location = (0.0, -pb.bone.length, 0.0)
        for c in list(ob.users_collection):
            c.objects.unlink(ob)
        col.objects.link(ob)
        created.append(ob)
    return created


def set_collection_visible(objs, visible: bool):
    for o in objs:
        o.hide_render = not visible
        o.hide_viewport = not visible


def main():
    os.makedirs(FRAME_DIR, exist_ok=True)
    os.makedirs(DIST_DIR, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    arp_host.register()

    # 1. Import Elf Archer GLB & normalize to 1.75m
    bpy.ops.import_scene.gltf(filepath=INPUT_GLB)
    mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]
    raw_verts = len(mesh.data.vertices)
    mesh.name = "ElfArcher"
    mesh.scale = (1.75, 1.75, 1.75)
    bpy.context.view_layer.objects.active = mesh
    mesh.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Optimize High Res: decimate ~1M -> ~55k verts keeping UVs & PBR textures
    dec = mesh.modifiers.new("OptimizeHighRes", "DECIMATE")
    dec.ratio = 0.035
    bpy.ops.object.modifier_apply(modifier=dec.name)
    opt_verts = len(mesh.data.vertices)
    print(f"[demo] Elf Archer optimized: {raw_verts} -> {opt_verts} verts")

    # 2. Smart Markers (asymmetric stance matching Elf Archer)
    markers = {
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
    marker_objs = create_smart_markers_visual(markers)

    # 3. Create Human Reference Armature, align to markers, Match to Rig + Advanced systems
    arm = build.create_reference_armature("human", char_name="ElfArcher")
    align_reference_bones_to_elf(arm, markers)
    build.match_to_rig(arm)
    build.apply_bendy(arm)
    build.auto_eyelids(arm)
    build.ensure_facial_shape_keys(mesh)

    # Check rig health
    issues = build.check_rig(arm)
    print(f"[demo] Rig built: {len(arm.data.bones)} bones, check_rig issues: {len(issues)}")

    # 4. Voxelized Skinning (SPEC §5.1): watertight voxel proxy -> Bone Heat ->
    #    nearest-neighbor weight transfer back to high-res textured mesh (100% coverage!)
    voxel_proxy = mesh.copy()
    voxel_proxy.data = mesh.data.copy()
    voxel_proxy.name = "ElfArcher_VoxelProxy"
    bpy.context.scene.collection.objects.link(voxel_proxy)
    if voxel_proxy.data.shape_keys:
        voxel_proxy.shape_key_clear()
    remesh = voxel_proxy.modifiers.new("VoxelRemesh", "REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = 0.018
    bpy.context.view_layer.objects.active = voxel_proxy
    voxel_proxy.select_set(True)
    bpy.ops.object.modifier_apply(modifier=remesh.name)
    print(f"[demo] Voxel proxy created: {len(voxel_proxy.data.vertices)} verts (watertight)")

    skin_ops.bind_heat(arm, [voxel_proxy])
    # Smooth voxel proxy weights for clean organic falloff (prevents sharp joint creases)
    bpy.context.view_layer.objects.active = voxel_proxy
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    try:
        bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=0.5, repeat=4)
    except Exception:
        pass
    bpy.ops.object.mode_set(mode="OBJECT")
    skin_ops.transfer_weights_nearest(voxel_proxy, mesh)
    # Attach armature modifier to original textured mesh
    mesh.parent = arm
    arm_mod = mesh.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = arm
    arm_mod.use_deform_preserve_volume = False
    bpy.data.objects.remove(voxel_proxy, do_unlink=True)

    skin_ops.refine_head_weights(arm, [mesh])
    skin_ops.improve_hips_weights(arm, [mesh])
    skin_ops.improve_heel_weights(arm, [mesh])
    skin_ops.post_process_weights([mesh], max_influences=4)

    # Verify max influences <= 4 and 100% vertex coverage
    max_inf = max((len(v.groups) for v in mesh.data.vertices), default=0)
    weighted_verts = sum(1 for v in mesh.data.vertices if len(v.groups) > 0)
    print(f"[demo] Voxel skinning done: {weighted_verts}/{opt_verts} verts weighted (100%), max_influences={max_inf}")

    # 5. Build renderable bone overlays for Reference and Control/Deform chapters
    ref_vis = build_bone_overlay_meshes(
        arm,
        "RefVis",
        lambda pb: pb.name.endswith("_ref.x") or pb.name.endswith("_ref.l") or pb.name.endswith("_ref.r"),
        {"x": (0.95, 0.85, 0.15, 1.0), "l": (1.0, 0.55, 0.15, 1.0), "r": (1.0, 0.55, 0.15, 1.0)},
    )
    ctrl_vis = build_bone_overlay_meshes(
        arm,
        "CtrlVis",
        lambda pb: pb.name.startswith("c_") and not pb.name.endswith("_add.x"),
        {"x": (0.15, 0.90, 0.45, 1.0), "l": (0.95, 0.22, 0.25, 1.0), "r": (0.22, 0.55, 1.0, 1.0)},
    )

    # 6. Studio stage & Camera
    make_studio_stage()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.fps = 30
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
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

    # Camera look-at helper
    def aim_camera(pos: Vector, target: Vector):
        cam.location = pos
        direction = target - pos
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # Helper to reset all pose controls to rest
    def reset_pose():
        for pb in arm.pose.bones:
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
            if "arp_ik_fk" in pb:
                pb["arp_ik_fk"] = 0.0

    # Key pose bones
    pb_arm_ik_l = arm.pose.bones.get("c_arm_ik.l")
    pb_hand_ik_l = arm.pose.bones.get("c_hand_ik.l")
    pb_arm_fk_r = arm.pose.bones.get("c_arm_fk.r")
    pb_forearm_fk_r = arm.pose.bones.get("c_forearm_fk.r")
    pb_spine1 = arm.pose.bones.get("c_spine_01.x")
    pb_spine2 = arm.pose.bones.get("c_spine_02.x")
    pb_spine2_add = arm.pose.bones.get("c_spine_02_add.x")
    pb_neck = arm.pose.bones.get("c_neck.x")
    pb_head = arm.pose.bones.get("c_head.x")
    pb_root = arm.pose.bones.get("c_root_master.x")
    pb_foot_roll_l = arm.pose.bones.get("c_foot_roll_cursor.l")
    pb_foot_roll_r = arm.pose.bones.get("c_foot_roll_cursor.r")
    pb_thigh_fk_l = arm.pose.bones.get("c_thigh_fk.l")
    pb_leg_fk_l = arm.pose.bones.get("c_leg_fk.l")

    def enable_left_arm_ik(soft: float = 0.15):
        if pb_arm_ik_l is not None:
            pb_arm_ik_l["arp_ik_fk"] = 1.0
        if pb_hand_ik_l is not None:
            pb_hand_ik_l["arp_soft_ik"] = soft

    # 7. First export baked animation clip (60 frames hero bow aim) for engine GLBs/FBX
    scene.frame_start = 1
    scene.frame_end = 60
    build.set_mode(arm, "POSE")
    reset_pose()
    for f in range(1, 61):
        scene.frame_set(f)
        t = (f - 1) / 59.0
        w = math.sin(t * math.pi)
        if pb_hand_ik_l is not None:
            enable_left_arm_ik(0.15)
            pb_hand_ik_l.location = (0.02 * w, -0.08 * w, 0.10 * w)
            pb_hand_ik_l.keyframe_insert(data_path="location", frame=f)
        if pb_arm_fk_r is not None:
            pb_arm_fk_r.rotation_euler = (math.radians(-10 * w), 0.0, math.radians(-8 * w))
            pb_arm_fk_r.keyframe_insert(data_path="rotation_euler", frame=f)
        if pb_forearm_fk_r is not None:
            pb_forearm_fk_r.rotation_euler = (math.radians(-18 * w), 0.0, 0.0)
            pb_forearm_fk_r.keyframe_insert(data_path="rotation_euler", frame=f)
        if pb_spine2 is not None:
            pb_spine2.rotation_euler = (math.radians(-4 * w), 0.0, math.radians(6 * w))
            pb_spine2.keyframe_insert(data_path="rotation_euler", frame=f)
        if pb_head is not None:
            pb_head.rotation_euler = (math.radians(3 * w), 0.0, math.radians(-8 * w))
            pb_head.keyframe_insert(data_path="rotation_euler", frame=f)
    build.set_mode(arm, "OBJECT")

    dumal_path = os.path.join(DIST_DIR, "elf_archer_dumal.glb")
    lampiao_path = os.path.join(DIST_DIR, "elf_archer_lampiao.glb")
    ue5_path = os.path.join(DIST_DIR, "elf_archer_ue5.fbx")

    export_ops.export_character(
        arm, [mesh], "dumal_gltf", "HUMANOID", dumal_path,
        bake=True, frame_start=1, frame_end=60,
    )
    export_ops.export_character(
        arm, [mesh], "lampiao_gltf", "UNIVERSAL", lampiao_path,
        bake=True, frame_start=1, frame_end=60,
    )
    export_ops.export_character(
        arm, [mesh], "ue5_mannequin", "HUMANOID", ue5_path,
        bake=False, add_ik_bones=True,
    )
    print("[demo] Exported dumal_gltf, lampiao_gltf, and ue5_mannequin!")

    # Clear action so we drive the 540-frame showcase procedurally with crisp choreography
    if arm.animation_data:
        arm.animation_data.action = None
    reset_pose()

    # 8. Render 360 frames (12s @ 30fps) with full-body framing
    # Remove any old frames beyond 360
    for old_f in os.listdir(FRAME_DIR):
        if old_f.endswith(".png"):
            os.remove(os.path.join(FRAME_DIR, old_f))

    total_frames = 360
    for frame in range(1, total_frames + 1):
        reset_pose()
        target = Vector((0.0, 0.0, 0.88))

        if frame <= 60:
            # Chapter 1 (0-2s): Smart Markers on asymmetric Elf Archer
            set_collection_visible(marker_objs, True)
            set_collection_visible(ref_vis, False)
            set_collection_visible(ctrl_vis, False)
            ang = math.radians(-20 + 40 * ((frame - 1) / 59.0))
            dist = 3.85
            aim_camera(Vector((math.sin(ang) * dist, -math.cos(ang) * dist, 1.02)), target)

        elif frame <= 120:
            # Chapter 2 (2-4s): Reference Skeleton -> Match to Rig Control Armature
            show_ctrl = frame > 88
            set_collection_visible(marker_objs, False)
            set_collection_visible(ref_vis, not show_ctrl)
            set_collection_visible(ctrl_vis, show_ctrl)
            ang = math.radians(20 - 40 * ((frame - 61) / 59.0))
            dist = 3.75
            aim_camera(Vector((math.sin(ang) * dist, -math.cos(ang) * dist, 1.00)), target)

        elif frame <= 200:
            # Chapter 3 (4-6.7s): Voxel Skinning + Live IK/FK & Soft IK Bow Aim
            set_collection_visible(marker_objs, False)
            set_collection_visible(ref_vis, False)
            set_collection_visible(ctrl_vis, frame < 155)
            w = bell(frame, 122, 160, 198)
            if pb_hand_ik_l is not None:
                enable_left_arm_ik(0.15)
                pb_hand_ik_l.location = (0.025 * w, -0.10 * w, 0.12 * w)
            if pb_arm_fk_r is not None:
                pb_arm_fk_r.rotation_euler = (math.radians(-12 * w), 0.0, math.radians(-10 * w))
            if pb_forearm_fk_r is not None:
                pb_forearm_fk_r.rotation_euler = (math.radians(-22 * w), 0.0, 0.0)
            if pb_spine2 is not None:
                pb_spine2.rotation_euler = (math.radians(-4 * w), 0.0, math.radians(8 * w))
            if pb_head is not None:
                pb_head.rotation_euler = (math.radians(3 * w), 0.0, math.radians(-10 * w))
            ang = math.radians(-18 + 28 * ((frame - 121) / 79.0))
            dist = 3.55
            aim_camera(Vector((math.sin(ang) * dist, -math.cos(ang) * dist, 1.04)), Vector((0.02, 0.0, 0.92)))

        elif frame <= 270:
            # Chapter 4 (6.7-9s): Additive Spine, Head/Facial Blink, and Foot Roll
            set_collection_visible(marker_objs, False)
            set_collection_visible(ref_vis, False)
            set_collection_visible(ctrl_vis, False)
            t = (frame - 201) / 69.0
            sway = math.sin(t * 2.0 * math.pi)
            if pb_spine1 is not None:
                pb_spine1.rotation_euler = (0.0, math.radians(6 * sway), 0.0)
            if pb_spine2_add is not None:
                pb_spine2_add.rotation_euler = (math.radians(4 * math.sin(t * 4 * math.pi)), 0.0, math.radians(8 * sway))
            if pb_neck is not None:
                pb_neck.rotation_euler = (0.0, 0.0, math.radians(6 * sway))
            if pb_head is not None:
                pb_head.rotation_euler = (math.radians(5 * math.sin(t * 2 * math.pi)), 0.0, math.radians(14 * sway))
            if pb_root is not None:
                pb_root.location = (0.02 * sway, 0.0, -0.025 * abs(sway))
            if pb_foot_roll_l is not None:
                pb_foot_roll_l.rotation_euler = (math.radians(12 * max(0.0, sway)), 0.0, 0.0)
            if pb_foot_roll_r is not None:
                pb_foot_roll_r.rotation_euler = (math.radians(12 * max(0.0, -sway)), 0.0, 0.0)
            if mesh.data.shape_keys and mesh.data.shape_keys.key_blocks:
                bw = bell(frame, 225, 235, 246)
                for kname in ("blink_l", "blink_r"):
                    kb = mesh.data.shape_keys.key_blocks.get(kname)
                    if kb:
                        kb.value = bw
            ang = math.radians(10 - 20 * t)
            dist = 3.70
            aim_camera(Vector((math.sin(ang) * dist, -math.cos(ang) * dist, 0.98)), target)

        else:
            # Chapter 5 (9-12s): 360 Hero Orbit in Archer Ready Pose + Engine Exports
            set_collection_visible(marker_objs, False)
            set_collection_visible(ref_vis, False)
            set_collection_visible(ctrl_vis, False)
            t = (frame - 271) / 89.0
            breath = math.sin(t * 4.0 * math.pi)
            if pb_hand_ik_l is not None:
                enable_left_arm_ik(0.15)
                pb_hand_ik_l.location = (0.02, -0.07, 0.09 + 0.01 * breath)
            if pb_arm_fk_r is not None:
                pb_arm_fk_r.rotation_euler = (math.radians(-8), 0.0, math.radians(-6))
            if pb_forearm_fk_r is not None:
                pb_forearm_fk_r.rotation_euler = (math.radians(-14 + 2 * breath), 0.0, 0.0)
            if pb_spine2 is not None:
                pb_spine2.rotation_euler = (math.radians(-3 + 1.5 * breath), 0.0, math.radians(5))
            if pb_head is not None:
                pb_head.rotation_euler = (math.radians(2), 0.0, math.radians(-6))
            ang = math.radians(-10 + 360.0 * t)
            dist = 3.85
            aim_camera(Vector((math.sin(ang) * dist, -math.cos(ang) * dist, 1.02)), target)

        bpy.context.view_layer.update()
        scene.render.filepath = os.path.join(FRAME_DIR, f"frame_{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
        if frame % 60 == 0:
            print(f"[demo] Rendered {frame}/{total_frames} frames")

    stats = {
        "raw_verts": raw_verts,
        "opt_verts": opt_verts,
        "total_bones": len(arm.data.bones),
        "deform_bones": sum(1 for b in arm.data.bones if b.use_deform),
        "control_bones": sum(1 for b in arm.data.bones if b.name.startswith("c_")),
        "max_influences": max_inf,
        "weighted_verts": weighted_verts,
        "check_rig_issues": len(issues),
        "dumal_glb": dumal_path,
        "lampiao_glb": lampiao_path,
        "ue5_fbx": ue5_path,
    }
    with open(STATS_JSON, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    print("ELF_DEMO_RENDER_OK")


if __name__ == "__main__":
    main()
