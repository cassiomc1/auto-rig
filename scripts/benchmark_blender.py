# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Performance harness for the Blender host binding (validation E-08).

Run: blender --background --factory-startup --python scripts/benchmark_blender.py

Builds the human rig once, generates metaball characters at several
resolutions, times heat binding and lampiao_gltf export per size, and
prints one JSON line per configuration.
"""

import json
import os
import sys
import time

import bpy
from mathutils import Vector


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(repo_root, "blender"))
    from arp_host import build, export_ops, skin_ops

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    arm = build.create_reference_armature("human", "bench")
    build.match_to_rig(arm)
    skeleton = build.load_skeleton("human")

    def radius_for(name):
        if name.startswith(("thumb", "index", "middle", "ring", "pinky")):
            return 0.030
        if name.startswith("spine") or name == "root.x":
            return 0.175
        if name == "head.x":
            return 0.125
        if name.startswith(("arm", "forearm", "shoulder")):
            return 0.075
        if name.startswith(("thigh", "leg")):
            return 0.095
        return 0.060

    for resolution in (0.10, 0.07, 0.05):
        bpy.ops.object.metaball_add(type="BALL", location=(0.0, 0.0, 0.0))
        meta_obj = bpy.context.active_object
        meta = meta_obj.data
        meta.resolution = resolution
        try:
            meta.render_resolution = resolution
        except Exception:
            pass
        first = True
        for entry in skeleton["deform"]:
            head, tail = Vector(entry["head"]), Vector(entry["tail"])
            for step in range(5):
                element = meta.elements[0] if first else meta.elements.new()
                first = False
                element.co = head.lerp(tail, step / 4.0)
                element.radius = radius_for(entry["name"])
                element.stiffness = 2.0
        bpy.context.view_layer.objects.active = meta_obj
        bpy.ops.object.convert(target="MESH")
        mesh_obj = bpy.context.active_object
        start = time.perf_counter()
        skin_ops.bind_heat(arm, [mesh_obj])
        skin_ops.post_process_weights([mesh_obj], max_influences=4)
        bind_s = time.perf_counter() - start
        out_path = f"/tmp/arpc-bench-{resolution}.glb"
        start = time.perf_counter()
        export_ops.export_character(arm, [mesh_obj], "lampiao_gltf", "UNIVERSAL", out_path)
        export_s = time.perf_counter() - start
        print(json.dumps({
            "resolution": resolution,
            "vertices": len(mesh_obj.data.vertices),
            "bind_seconds": round(bind_s, 3),
            "export_seconds": round(export_s, 3),
            "glb_bytes": os.path.getsize(out_path),
        }))
        bpy.data.objects.remove(mesh_obj, do_unlink=True)
    print("BENCHMARK_DONE")


if __name__ == "__main__":
    main()
