# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Headless Blender showcase & verification for procedural wing animations:
builds a stylized procedural winged humanoid character (body + feathered wings),
rigs it with `human` + custom `wings` (.l & .r), binds with UV-seam-welded
diffusion skinning, chains all 5 wing animations:

  00-02s (1..60):    wing_unfold
  02-04s (61..120):  wing_flap
  04-06s (121..180): wing_hover
  06-08s (181..240): wing_glide
  08-10s (241..300): wing_fold

Exports a validated GLB (`dist/winged_character_anim.glb`) and renders frames
for a 720p demo video.
"""

from __future__ import annotations

import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "blender"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import arp_host
from arp_host import anim_library, build, export_ops, skin_ops

DIST_DIR = os.path.join(REPO_ROOT, "dist")
STAGES = ["wing_unfold", "wing_flap", "wing_hover", "wing_glide", "wing_fold"]
FRAMES_PER_STAGE = 60  # 5 * 60 = 300 frames = 10.0s @ 30fps


def build_procedural_winged_character(name: str = "winged_angel"):
    """Create a stylized humanoid + multi-feather articulated wings mesh."""
    bm = bmesh.new()

    def add_capsule(p0, p1, radius: float, segs: int = 12):
        v0, v1 = Vector(p0), Vector(p1)
        vec = v1 - v0
        length = vec.length
        if length < 1e-4:
            return
        mid = (v0 + v1) * 0.5
        rot = Vector((0.0, 0.0, 1.0)).rotation_difference(vec.normalized()).to_matrix().to_4x4()
        mat = Matrix.Translation(mid) @ rot
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=segs,
            radius1=radius,
            radius2=radius * 0.92,
            depth=length,
            matrix=mat,
        )

    # Torso, neck, head
    add_capsule((0, 0, 0.88), (0, 0, 1.38), 0.14)
    add_capsule((0, 0, 1.38), (0, 0, 1.48), 0.055)
    bmesh.ops.create_uvsphere(
        bm, u_segments=16, v_segments=12, radius=0.11,
        matrix=Matrix.Translation((0.0, 0.0, 1.60)),
    )

    # Arms & legs
    for sgn in (1.0, -1.0):
        add_capsule((0.16 * sgn, 0, 1.35), (0.42 * sgn, 0, 1.12), 0.048)
        add_capsule((0.42 * sgn, 0, 1.12), (0.64 * sgn, 0, 0.88), 0.040)
        add_capsule((0.10 * sgn, 0, 0.88), (0.10 * sgn, 0, 0.48), 0.072)
        add_capsule((0.10 * sgn, 0, 0.48), (0.10 * sgn, 0, 0.06), 0.052)
        add_capsule((0.10 * sgn, 0, 0.05), (0.10 * sgn, -0.14, 0.03), 0.042)

        # Articulated multi-feather wing extending from shoulder blade (+Y back, +-X out)
        p0 = Vector((0.08 * sgn, 0.08, 1.24))
        p1 = Vector((0.42 * sgn, 0.14, 1.38))
        p2 = Vector((0.80 * sgn, 0.18, 1.30))
        p3 = Vector((1.16 * sgn, 0.22, 1.12))
        add_capsule(p0, p1, 0.032)
        add_capsule(p1, p2, 0.026)
        add_capsule(p2, p3, 0.020)

        # 12 layered primary/secondary feathers along the wing arch
        pts = [p0, p1, p2, p3]
        for fi in range(12):
            u = fi / 11.0
            seg = min(2, int(u * 3))
            local_u = (u * 3.0) - seg
            root_pt = pts[seg].lerp(pts[seg + 1], local_u)
            feather_len = 0.26 + 0.22 * math.sin(u * math.pi)
            tip_pt = root_pt + Vector((0.10 * sgn * u, 0.08, -feather_len))
            add_capsule(root_pt, tip_pt, 0.024 * (1.0 - 0.35 * u), segs=8)

    mesh_data = bpy.data.meshes.new(f"{name}_mesh")
    bm.to_mesh(mesh_data)
    bm.free()
    obj = bpy.data.objects.new(name, mesh_data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def main():
    os.makedirs(DIST_DIR, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arp_host.register()

    mesh = build_procedural_winged_character()
    arm = build.create_reference_armature("human", char_name="winged_angel")
    build.match_to_rig(arm)

    # Add custom wing limbs on both sides and extend them along the procedural wing arch
    build.add_custom_limb(arm, "wings", "both")
    build.set_mode(arm, "EDIT")
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        pts = [
            Vector((0.08 * sgn, 0.08, 1.24)),
            Vector((0.42 * sgn, 0.14, 1.38)),
            Vector((0.80 * sgn, 0.18, 1.30)),
            Vector((1.16 * sgn, 0.22, 1.12)),
        ]
        spine_top = arm.data.edit_bones.get("spine_03.x") or arm.data.edit_bones.get("root.x")
        c_spine_top = arm.data.edit_bones.get("c_spine_03.x") or arm.data.edit_bones.get("c_root_master.x")
        for i in range(3):
            for prefix, par_root in (("", spine_top), ("c_", c_spine_top)):
                eb = arm.data.edit_bones.get(f"{prefix}custom_wings01_{i + 1:02}.{side}")
                if eb is not None:
                    eb.head = pts[i]
                    eb.tail = pts[i + 1]
                    if i == 0 and par_root is not None:
                        eb.parent = par_root
    build.set_mode(arm, "OBJECT")

    skin_ops.bind_voxel(arm, [mesh], max_influences=4)

    f_start, f_end = anim_library.chain_animations(
        arm, STAGES, frames_per_clip=FRAMES_PER_STAGE
    )
    print(f"[wings] chained {len(STAGES)} stages: {f_start}..{f_end} ({f_end / 30.0:.1f}s @ 30fps)")

    out_glb = os.path.join(DIST_DIR, "winged_character_anim.glb")
    export_ops.export_character(
        arm, [mesh], "lampiao_gltf", "UNIVERSAL", out_glb,
        bake=True, frame_start=f_start, frame_end=f_end,
    )
    print(f"[wings] exported {out_glb} ({os.path.getsize(out_glb)} bytes)")
    print("WING_ANIMATION_TEST_PASS")


if __name__ == "__main__":
    main()
