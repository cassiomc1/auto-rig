# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Auto-Rig Clone — Blender host binding.

Thin Blender realization layer for the Rust `arp-clone` core: all rig
decisions (presets, Match-to-Rig derivation, Smart solving data, skinning
math, export profiles) come from Rust-generated JSON in `data/`; this
package only creates Blender bones, collections, constraints, drivers,
custom shapes, and UI, and drives Blender's native heat binding and
FBX/glTF exporters.

Regenerate `data/` after changing the Rust core:
    cargo run --release -- gen-data blender/arp_host/data
"""

bl_info = {
    "name": "Auto-Rig Clone (Host Binding)",
    "author": "Auto-Rig Clone Contributors",
    "version": (0, 2, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > ARP",
    "description": "Clean-room ARP-compatible host binding: reference bones, "
                   "Match to Rig, Smart snap, heat skinning, dumal_gltf / "
                   "lampiao_gltf export. Rig data derived by the Rust core.",
    "category": "Import-Export",
}

from . import ui  # noqa: E402


def register():
    ui.register()


def unregister():
    ui.unregister()


if __name__ == "__main__":
    register()
