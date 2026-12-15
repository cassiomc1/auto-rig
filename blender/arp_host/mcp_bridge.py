# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Blender entry point for the two headless MCP tools. Run via blender --python."""

import json
from pathlib import Path
import sys

import bpy


def run_pipeline(args):
    from arp_host import anim_library, build, export_ops, skin_ops

    bpy.ops.wm.read_factory_settings(use_empty=True)
    preset = args.get("preset", "human")
    profile = export_ops.canonical_profile(args.get("profile", export_ops.DEFAULT_PROFILE))
    arm = build.create_reference_armature(preset, spine_count=args.get("spine_count", 3))
    build.match_to_rig(arm)
    if args.get("input_mesh"):
        meshes = anim_library.import_meshes(args["input_mesh"])
    else:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(0.0, 0.0, 1.0))
        mesh = bpy.context.active_object
        mesh.name = "character_mesh"
        meshes = [mesh]

    skin_ops.bind_heat(arm, meshes)
    export_ops.export_character(
        arm, meshes, profile, export_ops.PROFILES[profile]["rig_type"], args["out_path"],
        bake=args.get("bake", False), root_motion=args.get("root_motion", False),
    )
    result = {"status": "ok", "out_path": args["out_path"], "preset": preset, "profile": profile}
    if preset == "human":
        result["spine_count"] = build.active_spine_count(arm)
    return result


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import arp_host
    from arp_host import anim_library

    tool, payload = sys.argv[sys.argv.index("--") + 1:]
    args = json.loads(payload)
    arp_host.register()
    if tool == "blender_run_pipeline":
        result = run_pipeline(args)
    elif tool == "blender_auto_rig_one_click":
        result = anim_library.one_click_auto_rig(
            args["input_mesh"], args["out_path"], profile=args.get("profile", "lampiao_gltf"),
            animations=args.get("animations"), target_height=args.get("target_height", 1.75),
            anticipation=args.get("anticipation") or 0.0, overshoot=args.get("overshoot") or 0.0,
            follow_through=args.get("follow_through") or 0.0,
            split_clips=bool(args.get("split_clips", False)), prepare_face=bool(args.get("prepare_face", False)),
            core_bin=args.get("core_bin"),
        )
    else:
        raise ValueError(f"Unknown Blender tool '{tool}'")
    if not Path(args["out_path"]).is_file():
        raise RuntimeError(f"Blender did not produce the requested file {args['out_path']}")
    print("ARP_MCP_RESULT:" + json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
