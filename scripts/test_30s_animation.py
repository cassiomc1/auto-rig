# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""30-second (900 frames @ 30fps) multi-stage animation test using the
zero-marker 1-click auto-rig + anim_library.chain_animations pipeline.

Chains all 6 built-in procedural animation presets (5s / 150 frames each):
  00-05s: idle
  05-10s: wave
  10-15s: walk
  15-20s: crouch
  20-25s: jump
  25-30s: hero_aim
"""

from __future__ import annotations

import math
import os
import sys

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "blender"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import arp_host
from arp_host import anim_library, build, export_ops, skin_ops
import demo_elf_archer as helpers

INPUT_GLB = os.environ.get(
    "INPUT_GLB", os.path.expanduser("~/Downloads/generic suited figure 3d model.glb")
)
FRAME_DIR = "/tmp/anim30s_frames"
DIST_DIR = os.path.join(REPO_ROOT, "dist")
STAGES = ["idle", "wave", "walk", "crouch", "jump", "hero_aim"]
FRAMES_PER_STAGE = 150  # 6 * 150 = 900 frames = 30.0s @ 30fps


def main():
    os.makedirs(FRAME_DIR, exist_ok=True)
    os.makedirs(DIST_DIR, exist_ok=True)
    for f in os.listdir(FRAME_DIR):
        if f.endswith(".png"):
            os.remove(os.path.join(FRAME_DIR, f))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    arp_host.register()

    # 1. Zero-marker 1-click auto-rig
    bpy.ops.import_scene.gltf(filepath=INPUT_GLB)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    mesh = max(meshes, key=lambda o: len(o.data.vertices))
    for o in list(bpy.data.objects):
        if o != mesh:
            bpy.data.objects.remove(o, do_unlink=True)
    mesh.name = "SuitedFigure"

    info = anim_library.auto_orient_and_normalize_mesh(mesh, target_height=1.75, max_verts=45000)
    arm = build.create_reference_armature("human", char_name="SuitedFigure")
    anim_library.auto_place_human_refs(arm, mesh)
    build.match_to_rig(arm)
    build.apply_bendy(arm)
    build.auto_eyelids(arm)
    skin_ops.bind_voxel(arm, [mesh], max_influences=4)
    build.ensure_facial_shape_keys(mesh)
    print(f"[30s] Auto-rigged: {info}, bones={len(arm.data.bones)}, issues={len(build.check_rig(arm))}")

    # 2. Chain all 6 procedural animations -> 900 frames (30.0 seconds @ 30fps)
    f_start, f_end = anim_library.chain_animations(arm, STAGES, frames_per_clip=FRAMES_PER_STAGE)
    print(f"[30s] Chained {len(STAGES)} stages -> frames [{f_start}, {f_end}] ({(f_end - f_start + 1)/30.0:.2f}s)")

    # 3. Export full 30-second baked GLB for DuMalEngine
    glb_out = os.path.join(DIST_DIR, "suited_figure_30s_anim.glb")
    export_ops.export_character(
        arm, [mesh], "dumal_gltf", "HUMANOID", glb_out,
        bake=True, frame_start=f_start, frame_end=f_end,
    )
    print(f"[30s] Exported 30s baked GLB: {glb_out}")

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

    cam_data = bpy.data.cameras.new("Cam30s")
    cam_data.lens = 38.0
    cam = bpy.data.objects.new("Cam30s", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    total_frames = f_end
    target = Vector((0.0, 0.0, 0.90))
    for frame in range(1, total_frames + 1):
        scene.frame_set(frame)
        t = (frame - 1) / max(1.0, float(total_frames - 1))
        # Smooth continuous 360 deg + gentle elevation wave over 30s
        ang = math.radians(-20.0 + 360.0 * t)
        dist = 3.65 + 0.20 * math.sin(t * 4.0 * math.pi)
        z_cam = 1.00 + 0.12 * math.sin(t * 2.0 * math.pi)
        pos = Vector((math.sin(ang) * dist, -math.cos(ang) * dist, z_cam))
        cam.location = pos
        cam.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = os.path.join(FRAME_DIR, f"frame_{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
        if frame % 150 == 0:
            print(f"[30s] Rendered {frame}/{total_frames} frames ({frame/30.0:.1f}s)")

    print("ANIM_30S_RENDER_OK")


if __name__ == "__main__":
    main()
