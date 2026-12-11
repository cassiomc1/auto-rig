# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Operators, N-panel tabs, and the control picker for the ARP host binding."""

from __future__ import annotations

import json

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from . import accessory_ops, build, export_ops, skin_ops

PRESET_ITEMS = [
    ("human", "Human", "Humanoid preset"),
    ("dog", "Dog", "Quadruped preset"),
    ("horse", "Horse", "Quadruped preset (large)"),
    ("bird", "Bird", "Bird preset with wings"),
    ("empty", "Empty", "Root reference only"),
]

PROFILE_ITEMS = [
    ("lampiao_gltf", "lampiao (lampiao_gltf)", "Single-file GLB for the lampiao renderer"),
    ("unity_humanoid", "Unity Humanoid", "Unity humanoid skeleton"),
    ("ue5_mannequin", "Unreal Engine 5 Mannequin", "UE5 mannequin naming, FBX x100"),
    ("godot_humanoid", "Godot Humanoid", "Godot SkeletonProfileHumanoid"),
    ("vrm_humanoid", "VRM 1.0 Humanoid", "VRM 1.0 / VTuber humanoid GLB"),
    ("mixamo", "Mixamo (FBX)", "Mixamo mixamorig:* FBX skeleton"),
    ("universal", "Universal (Other)", "Deform skeleton, cleaned names"),
    ("unreal_psk", "Unreal PSK/PSA", "ActorX PSK mesh + PSA animation, UE5 mannequin names, x100"),
]

PICKER_BONES = [
    ["c_pos", "c_traj", "c_root_master.x", "c_root.x"],
    ["c_spine_01.x", "c_spine_02.x", "c_spine_03.x"],
    ["c_neck.x", "c_head.x", "c_skull_01.x"],
    ["c_shoulder.l", "c_arm_fk.l", "c_hand_fk.l"],
    ["c_arm_ik.l", "c_hand_ik.l", "c_arms_pole.l"],
    ["c_shoulder.r", "c_arm_fk.r", "c_hand_fk.r"],
    ["c_arm_ik.r", "c_hand_ik.r", "c_arms_pole.r"],
    ["c_thigh_fk.l", "c_leg_fk.l", "c_foot_fk.l"],
    ["c_thigh_ik.l", "c_foot_ik.l", "c_leg_pole.l"],
    ["c_thigh_fk.r", "c_leg_fk.r", "c_foot_fk.r"],
    ["c_thigh_ik.r", "c_foot_ik.r", "c_leg_pole.r"],
    ["c_jawbone.x", "c_eye_target.x", "c_foot_roll_cursor.l"],
]


def _active_armature(context):
    obj = context.active_object
    if obj is not None and obj.type == "ARMATURE":
        return obj
    for selected in context.selected_objects:
        if selected.type == "ARMATURE":
            return selected
    return None


def _require_armature(context, operator):
    arm = _active_armature(context)
    if arm is None:
        operator.report({"ERROR"}, "Select an armature first")
        return None
    return arm


class ARPC_OT_add_preset(bpy.types.Operator):
    bl_idname = "arpc.add_preset"
    bl_label = "Add Preset Armature"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(name="Preset", items=PRESET_ITEMS, default="human")
    char_name: StringProperty(name="Character Name", default="character1")
    spine_count: IntProperty(name="Spine Segments", default=3, min=1, max=64)

    def execute(self, context):
        build.create_reference_armature(
            self.preset, self.char_name or "character1", spine_count=int(self.spine_count)
        )
        return {"FINISHED"}


class ARPC_OT_match_to_rig(bpy.types.Operator):
    bl_idname = "arpc.match_to_rig"
    bl_label = "Match to Rig"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        build.match_to_rig(arm)
        self.report({"INFO"}, f"Matched rig on '{arm.name}' (preset {build.active_preset(arm)})")
        return {"FINISHED"}


class ARPC_OT_edit_reference(bpy.types.Operator):
    bl_idname = "arpc.edit_reference"
    bl_label = "Edit Reference Bones"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        col = arm.data.collections.get("Reference")
        show = not (col and col.is_visible)
        build.set_reference_visibility(arm, show)
        return {"FINISHED"}


class ARPC_OT_smart_snap(bpy.types.Operator):
    bl_idname = "arpc.smart_snap"
    bl_label = "Smart: Snap References to Surface"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        try:
            build.snap_refs_to_surface(arm, skin_ops.active_meshes(arm))
        except RuntimeError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class ARPC_OT_mirror_refs(bpy.types.Operator):
    bl_idname = "arpc.mirror_refs"
    bl_label = "Smart: Mirror References"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        build.mirror_refs(arm)
        return {"FINISHED"}


class ARPC_OT_bind_heat(bpy.types.Operator):
    bl_idname = "arpc.bind_heat"
    bl_label = "Bind (Heat)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        try:
            scene = context.scene
            skin_ops.bind_heat_extended(
                arm,
                skin_ops.active_meshes(arm),
                split_parts=bool(scene.arpc_bind_split),
                scale_fix=bool(scene.arpc_bind_scale_fix),
                optimize_high_res=bool(scene.arpc_bind_optimize),
            )
        except RuntimeError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class ARPC_OT_post_weights(bpy.types.Operator):
    bl_idname = "arpc.post_weights"
    bl_label = "Clean / Limit / Normalize Weights"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        limit = int(context.scene.arpc_limit_influences)
        skin_ops.post_process_weights(skin_ops.active_meshes(arm), max_influences=limit)
        return {"FINISHED"}


class ARPC_OT_refine_weights(bpy.types.Operator):
    bl_idname = "arpc.refine_weights"
    bl_label = "Refine Weights (Head/Hips/Heel)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        meshes = skin_ops.active_meshes(arm)
        skin_ops.refine_head_weights(arm, meshes)
        skin_ops.improve_hips_weights(arm, meshes)
        skin_ops.improve_heel_weights(arm, meshes)
        skin_ops.post_process_weights(meshes, max_influences=int(context.scene.arpc_limit_influences))
        return {"FINISHED"}


class ARPC_OT_export(bpy.types.Operator):
    bl_idname = "arpc.export_character"
    bl_label = "Export Character"
    bl_options = {"REGISTER"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        scene = context.scene
        filepath = scene.arpc_export_path
        if not filepath:
            self.report({"ERROR"}, "Set an export file path first")
            return {"CANCELLED"}
        try:
            export_ops.export_character(
                arm,
                skin_ops.active_meshes(arm),
                scene.arpc_export_profile,
                scene.arpc_export_rig_type,
                filepath,
                bake=bool(scene.arpc_export_bake),
                root_motion=bool(scene.arpc_export_root_motion),
                frame_start=int(scene.arpc_bake_start),
                frame_end=int(scene.arpc_bake_end),
                stretch_mode=scene.arpc_stretch_mode,
            )
        except Exception as exc:  # Blender operators raise assorted errors
            self.report({"ERROR"}, f"Export failed: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Exported to {filepath}")
        return {"FINISHED"}


class ARPC_OT_apply_soft_ik(bpy.types.Operator):
    bl_idname = "arpc.apply_soft_ik"
    bl_label = "Apply Soft IK (Current Pose)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        adjusted = build.apply_soft_ik(arm, float(context.scene.arpc_soft_ik))
        self.report({"INFO"}, f"Soft IK adjusted {adjusted} target(s)")
        return {"FINISHED"}


class ARPC_OT_apply_bendy(bpy.types.Operator):
    bl_idname = "arpc.apply_bendy"
    bl_label = "Apply Bendy Bones"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        count = build.apply_bendy(arm)
        self.report({"INFO"}, f"Bendy segments set on {count} bone(s)")
        return {"FINISHED"}


class ARPC_OT_create_shape_keys(bpy.types.Operator):
    bl_idname = "arpc.create_facial_shape_keys"
    bl_label = "Create Facial Shape Keys"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        meshes = skin_ops.active_meshes()
        if not meshes:
            self.report({"ERROR"}, "Select a mesh first")
            return {"CANCELLED"}
        created_total = 0
        for mesh_obj in meshes:
            created_total += len(build.ensure_facial_shape_keys(mesh_obj))
        self.report({"INFO"}, f"Created {created_total} facial shape key(s)")
        return {"FINISHED"}


class ARPC_OT_prepare_face(bpy.types.Operator):
    """Find the mouth, open a fused one, and fill the jaw, viseme, smile, pout, chin and brow keys"""

    bl_idname = "arpc.prepare_face"
    bl_label = "Prepare Face"
    bl_options = {"REGISTER", "UNDO"}

    open_mouth: BoolProperty(
        name="Open Closed Mouth", default=True,
        description="Cut a fused lip line and add a mouth interior and teeth")
    overwrite: BoolProperty(
        name="Overwrite Sculpted Keys", default=False,
        description="Replace keys that already differ from Basis")
    place_bones: BoolProperty(
        name="Place Facial Bones", default=False,
        description="Move jaw, lip, teeth, tongue and nose bones onto the found landmarks")
    jaw_degrees: FloatProperty(name="Jaw Angle", default=11.0, min=1.0, max=40.0)

    def execute(self, context):
        from . import face_ops

        meshes = skin_ops.active_meshes()
        if not meshes:
            self.report({"ERROR"}, "Select the head mesh first")
            return {"CANCELLED"}
        any_found = False
        for mesh_obj in meshes:
            found, lines = face_ops.prepare_face(
                mesh_obj, self.open_mouth, self.overwrite, self.place_bones, self.jaw_degrees)
            any_found = any_found or found
            for line in lines:
                self.report({"INFO"} if found else {"WARNING"}, f"{mesh_obj.name}: {line}")
        return {"FINISHED"} if any_found else {"CANCELLED"}


class ARPC_OT_fit_clothing_weights(bpy.types.Operator):
    """Skin the selected garments from the active body: each garment vertex takes the weights of the body surface
    under it when the normals agree; the rest are filled over the garment"""

    bl_idname = "arpc.fit_clothing_weights"
    bl_label = "Fit Clothing Weights"
    bl_options = {"REGISTER", "UNDO"}

    strap_bones: StringProperty(
        name="Strap Bones", default="",
        description="Two bone names, comma separated (e.g. spine, spine.003): blend them along the garment "
                    "instead of copying the body (belts, straps). Empty: copy the body surface")

    def execute(self, context):
        from . import clothing_ops

        body = context.active_object
        garments = [o for o in context.selected_objects if o.type == "MESH" and o is not body]
        if body is None or body.type != "MESH" or not garments:
            self.report({"ERROR"}, "Select the garments, then the skinned body last (active)")
            return {"CANCELLED"}
        try:
            chain = [b.strip() for b in self.strap_bones.split(",") if b.strip()]
            lines = clothing_ops.fit_clothing_weights(body, garments, strap_chain=chain or None)
        except ValueError as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}
        for line in lines:
            self.report({"INFO"}, line)
        return {"FINISHED"}


class ARPC_OT_hide_body_under_clothes(bpy.types.Operator):
    """Mask the body faces the selected garments hide at rest and with each joint under them bent +/-45 degrees
    (vertex group + Mask modifier; nothing is deleted)"""

    bl_idname = "arpc.hide_body_under_clothes"
    bl_label = "Hide Body Under Clothes"
    bl_options = {"REGISTER", "UNDO"}

    test_poses: BoolProperty(
        name="Test Poses", default=True,
        description="Keep faces that show when a joint under the garments bends")
    pose_angle: FloatProperty(name="Bend Angle", default=45.0, min=5.0, max=120.0)

    def execute(self, context):
        from . import clothing_ops

        body = context.active_object
        garments = [o for o in context.selected_objects if o.type == "MESH" and o is not body]
        if body is None or body.type != "MESH" or not garments:
            self.report({"ERROR"}, "Select the garments, then the body last (active)")
            return {"CANCELLED"}
        try:
            lines = clothing_ops.hide_body_under_clothes(body, garments, self.pose_angle, self.test_poses)
        except ValueError as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}
        for line in lines:
            self.report({"INFO"}, line)
        return {"FINISHED"}


class ARPC_OT_smart_get_selected(bpy.types.Operator):
    bl_idname = "arpc.smart_get_selected"
    bl_label = "Smart: Get Selected Objects"
    bl_options = {"REGISTER"}

    def execute(self, context):
        build.frame_selected_front(skin_ops.active_meshes())
        return {"FINISHED"}


class ARPC_OT_smart_turn(bpy.types.Operator):
    bl_idname = "arpc.smart_turn"
    bl_label = "Smart: Turn 90 Degrees"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        build.turn_armature(arm, 1)
        return {"FINISHED"}


class ARPC_OT_smart_add_marker(bpy.types.Operator):
    bl_idname = "arpc.smart_add_marker"
    bl_label = "Smart: Add Marker at Cursor"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        joint = context.scene.arpc_marker_joint or "elbow.l"
        build.add_marker(arm, joint)
        self.report({"INFO"}, f"Marker '{joint}' placed")
        return {"FINISHED"}


class ARPC_OT_smart_mirror_markers(bpy.types.Operator):
    bl_idname = "arpc.smart_mirror_markers"
    bl_label = "Smart: Mirror Markers"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        build.mirror_markers(arm)
        return {"FINISHED"}


class ARPC_OT_smart_go(bpy.types.Operator):
    bl_idname = "arpc.smart_go"
    bl_label = "Smart: Go! (Solve References)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        driven = build.solve_from_markers(arm)
        self.report({"INFO"}, f"Smart solved {driven} reference endpoints")
        return {"FINISHED"}


class ARPC_OT_smart_fingers(bpy.types.Operator):
    bl_idname = "arpc.smart_fingers"
    bl_label = "Smart: Detect Fingers (Voxel)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        meshes = skin_ops.active_meshes(arm)
        if not meshes:
            self.report({"ERROR"}, "Select a character mesh first")
            return {"CANCELLED"}
        total = 0
        for mesh_obj in meshes:
            total += build.detect_fingers_on_mesh(arm, mesh_obj)
        self.report({"INFO"}, f"Detected {total} finger component(s)")
        return {"FINISHED"}


class ARPC_OT_remap_bake(bpy.types.Operator):
    bl_idname = "arpc.remap_bake"
    bl_label = "Remap Bake (Active = Target)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        target = _require_armature(context, self)
        if target is None:
            return {"CANCELLED"}
        source = bpy.data.objects.get(context.scene.arpc_remap_source)
        if source is None or source.type != "ARMATURE" or source == target:
            self.report({"ERROR"}, "Set a different source armature object name")
            return {"CANCELLED"}
        count = build.remap_bake(
            source, target,
            int(context.scene.arpc_bake_start), int(context.scene.arpc_bake_end),
        )
        self.report({"INFO"}, f"Remapped {count} bones (target deform constraints disabled)")
        return {"FINISHED"}


class ARPC_OT_quickrig_convert(bpy.types.Operator):
    bl_idname = "arpc.quickrig_convert"
    bl_label = "Quick Rig: Convert"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        count = build.quickrig_convert(arm, skin_ops.active_meshes(arm))
        self.report({"INFO"}, f"Converted {count} bone(s)")
        return {"FINISHED"}


class ARPC_OT_quickrig_preserve(bpy.types.Operator):
    bl_idname = "arpc.quickrig_preserve"
    bl_label = "Quick Rig: Preserve + Controls"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        count = build.quickrig_preserve(arm)
        self.report({"INFO"}, f"Added {count} control(s)")
        return {"FINISHED"}


class ARPC_OT_check_rig(bpy.types.Operator):
    bl_idname = "arpc.check_rig"
    bl_label = "Check Rig"
    bl_options = {"REGISTER"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        issues = build.check_rig(arm)
        for issue in issues:
            print(f"[arp_host] check: {issue}")
        self.report({"INFO"} if not issues else {"WARNING"}, f"{len(issues)} rig issue(s)")
        return {"FINISHED"}


class ARPC_OT_fix_rig(bpy.types.Operator):
    bl_idname = "arpc.fix_rig"
    bl_label = "Fix Rig"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        removed = build.fix_rig(arm)
        self.report({"INFO"}, f"Removed {removed} broken constraint(s)")
        return {"FINISHED"}


class ARPC_OT_assign_action(bpy.types.Operator):
    bl_idname = "arpc.assign_action"
    bl_label = "Assign Action"
    bl_options = {"REGISTER"}

    action_name: StringProperty(name="Action")

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        if build.assign_action(arm, self.action_name):
            self.report({"INFO"}, f"Assigned action '{self.action_name}'")
            return {"FINISHED"}
        self.report({"ERROR"}, f"Action '{self.action_name}' not found")
        return {"CANCELLED"}


class ARPC_OT_add_custom_limb(bpy.types.Operator):
    bl_idname = "arpc.add_custom_limb"
    bl_label = "Add Custom Limb"
    bl_options = {"REGISTER", "UNDO"}

    kind: EnumProperty(name="Kind", items=[
        ("tail", "Tail", "Tail chain limb"), ("ears", "Ears", "Ear chain limb"),
        ("spline", "Spline", "Spline chain limb"), ("wings", "Wings", "Wing chain limb"),
        ("custom", "Custom", "Generic chain limb"),
    ], default="tail")
    side: EnumProperty(name="Side", items=[
        ("l", "Left", "Left side"), ("r", "Right", "Right side"),
        ("x", "Center", "Center"), ("both", "Both", "Mirror pair"),
    ], default="x")

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        build.add_custom_limb(arm, self.kind, self.side)
        return {"FINISHED"}


class ARPC_OT_duplicate_custom_limb(bpy.types.Operator):
    bl_idname = "arpc.duplicate_custom_limb"
    bl_label = "Duplicate Custom Limb"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        try:
            build.duplicate_custom_limb(arm)
        except RuntimeError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class ARPC_OT_toggle_custom_limb(bpy.types.Operator):
    bl_idname = "arpc.toggle_custom_limb"
    bl_label = "Toggle Last Custom Limb"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        try:
            enabled = build.toggle_custom_limb(arm, -1)
        except RuntimeError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, "Custom limb enabled" if enabled else "Custom limb disabled")
        return {"FINISHED"}


class ARPC_OT_apply_wing_fold(bpy.types.Operator):
    bl_idname = "arpc.apply_wing_fold"
    bl_label = "Apply Wing Fold"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        amount = float(context.scene.arpc_wing_fold)
        applied = build.apply_wing_fold(arm, "l", amount) or build.apply_wing_fold(arm, "r", amount)
        self.report({"INFO"} if applied else {"WARNING"}, "Wing fold applied" if applied else "No wing controls found")
        return {"FINISHED"}


class ARPC_OT_select_bone(bpy.types.Operator):
    bl_idname = "arpc.select_bone"
    bl_label = "Select Control"
    bl_options = {"REGISTER"}

    bone_name: StringProperty(name="Bone")

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        if self.bone_name not in arm.pose.bones:
            self.report({"WARNING"}, f"Bone '{self.bone_name}' not present on this rig")
            return {"CANCELLED"}
        build.set_mode(arm, "POSE")
        for pb in arm.pose.bones:
            build.set_pose_bone_select(pb, pb.name == self.bone_name)
        arm.data.bones.active = arm.data.bones[self.bone_name]
        return {"FINISHED"}


class ARPC_OT_mark_spring_chain(bpy.types.Operator):
    bl_idname = "arpc.mark_spring_chain"
    bl_label = "Mark Spring Chain"
    bl_description = "Mark the selected pose bones as spring bones (hair, cape, tail) for Bake Spring"
    bl_options = {"REGISTER", "UNDO"}

    stiffness: FloatProperty(name="Stiffness", default=0.25, min=0.0, max=1.0)
    damping: FloatProperty(name="Velocity Kept", default=0.75, min=0.0, max=0.99)
    gravity: FloatProperty(name="Gravity", default=0.0, min=0.0, max=100.0)

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        cfg = json.dumps({"stiffness": self.stiffness, "damping": self.damping, "gravity": self.gravity})
        marked = 0
        for pb in arm.pose.bones:
            if build.pose_bone_selected(pb):
                pb["arpc_spring"] = cfg
                marked += 1
        if not marked:
            self.report({"WARNING"}, "Select the chain's pose bones first")
            return {"CANCELLED"}
        self.report({"INFO"}, f"{marked} spring bones marked")
        return {"FINISHED"}


class ARPC_OT_add_spring_collider(bpy.types.Operator):
    bl_idname = "arpc.add_spring_collider"
    bl_label = "Add Spring Collider"
    bl_description = "Add a sphere or capsule collider attached to the active bone (keeps spring bones out of the body)"
    bl_options = {"REGISTER", "UNDO"}

    shape: EnumProperty(name="Shape", items=[("SPHERE", "Sphere", ""), ("CAPSULE", "Capsule", "")], default="SPHERE")
    radius: FloatProperty(name="Radius", default=0.1, min=0.001, unit="LENGTH")
    half_length: FloatProperty(name="Half Length", default=0.1, min=0.0, unit="LENGTH")

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        bone = arm.data.bones.active
        if bone is None:
            self.report({"ERROR"}, "Make a bone active first")
            return {"CANCELLED"}
        empty = accessory_ops.add_spring_collider(arm, bone.name, self.shape, self.radius, self.half_length)
        self.report({"INFO"}, f"Collider '{empty.name}' added on '{bone.name}'")
        return {"FINISHED"}


class ARPC_OT_bake_spring(bpy.types.Operator):
    bl_idname = "arpc.bake_spring"
    bl_label = "Bake Spring"
    bl_description = "Bake the marked spring chains (with colliders) into keyframes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _require_armature(context, self)
        if arm is None:
            return {"CANCELLED"}
        scene = context.scene
        try:
            baked = accessory_ops.bake_spring(
                arm, scene.arpc_bake_start, scene.arpc_bake_end,
                node_radius=scene.arpc_spring_node_radius, friction=scene.arpc_spring_friction,
                preroll=scene.arpc_spring_preroll, loop=scene.arpc_spring_loop,
                loop_blend=scene.arpc_spring_loop_blend,
                action_name=scene.arpc_spring_action.strip() or None,
            )
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if not baked:
            self.report({"WARNING"}, "No spring chains: use Mark Spring Chain first")
            return {"CANCELLED"}
        self.report({"INFO"}, f"{baked} spring bones baked, {arm.get('arpc_spring_contacts', 0)} contacts")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

class ARPC_PT_rig(bpy.types.Panel):
    bl_idname = "ARPC_PT_rig"
    bl_label = "Rig & Smart"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ARP"

    def draw(self, context):
        layout = self.layout
        layout.label(text="Preset (reference bones):")
        layout.prop(context.scene, "arpc_spine_count", text="Spine Segments")
        row = layout.row(align=True)
        for preset, label, _tip in PRESET_ITEMS:
            op = row.operator("arpc.add_preset", text=label)
            op.preset = preset
            op.spine_count = int(context.scene.arpc_spine_count)
        layout.separator()
        layout.operator("arpc.match_to_rig", icon="BONE_DATA")
        layout.operator("arpc.edit_reference", icon="EDITMODE_HLT")
        layout.separator()
        layout.label(text="Smart (deterministic, no AI):")
        layout.operator("arpc.smart_snap", icon="SNAP_FACE")
        layout.operator("arpc.mirror_refs", icon="MOD_MIRROR")
        layout.separator()
        layout.prop(context.scene, "arpc_soft_ik", text="Soft IK Amount")
        layout.operator("arpc.smart_get_selected", icon="EMPTY_ARROWS")
        layout.operator("arpc.smart_turn", icon="FILE_REFRESH")
        layout.prop(context.scene, "arpc_marker_joint", text="Marker Joint")
        layout.operator("arpc.smart_add_marker", icon="EMPTY_SINGLE_ARROW")
        layout.operator("arpc.smart_mirror_markers", icon="MOD_MIRROR")
        layout.operator("arpc.smart_fingers", icon="GREASEPENCIL")
        layout.operator("arpc.smart_go", icon="PLAY")
        layout.separator()
        layout.operator("arpc.apply_soft_ik", icon="CONSTRAINT_BONE")
        layout.operator("arpc.apply_bendy", icon="OUTLINER_DATA_ARMATURE")


class ARPC_PT_skin(bpy.types.Panel):
    bl_idname = "ARPC_PT_skin"
    bl_label = "Skinning"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ARP"

    def draw(self, context):
        layout = self.layout
        layout.operator("arpc.bind_heat", icon="MOD_ARMATURE")
        layout.prop(context.scene, "arpc_limit_influences", text="Max Influences")
        layout.operator("arpc.post_weights", icon="WEIGHT_PAINT_HLT")
        layout.operator("arpc.create_facial_shape_keys", icon="SHAPEKEY_DATA")
        layout.operator("arpc.prepare_face", icon="MONKEY")
        layout.operator("arpc.fit_clothing_weights", icon="MOD_CLOTH")
        layout.operator("arpc.hide_body_under_clothes", icon="HIDE_ON")
        layout.prop(context.scene, "arpc_bind_split", text="Bind Split Parts")
        layout.prop(context.scene, "arpc_bind_scale_fix", text="Bind Scale Fix")
        layout.prop(context.scene, "arpc_bind_optimize", text="Bind Optimize High Res")
        layout.operator("arpc.refine_weights", icon="WEIGHT_PAINT_HLT")


class ARPC_PT_export(bpy.types.Panel):
    bl_idname = "ARPC_PT_export"
    bl_label = "Export"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ARP"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        layout.prop(scene, "arpc_export_profile", text="Profile")
        layout.prop(scene, "arpc_export_rig_type", text="Skeleton")
        layout.prop(scene, "arpc_export_bake", text="Bake Animations")
        layout.prop(scene, "arpc_export_root_motion", text="Extract Root Motion")
        layout.prop(scene, "arpc_stretch_mode", text="Stretch Mode")
        row = layout.row(align=True)
        row.prop(scene, "arpc_bake_start", text="From")
        row.prop(scene, "arpc_bake_end", text="To")
        layout.prop(scene, "arpc_export_path", text="File")
        layout.operator("arpc.export_character", icon="EXPORT")
        layout.separator()
        layout.label(text="Actions (assign to active armature):")
        for action in list(bpy.data.actions)[:12]:
            row = layout.row(align=True)
            row.label(text=action.name)
            op = row.operator("arpc.assign_action", text="Assign")
            op.action_name = action.name


class ARPC_PT_remap(bpy.types.Panel):
    bl_idname = "ARPC_PT_remap"
    bl_label = "Remap / Quick Rig / Custom"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ARP"

    def draw(self, context):
        layout = self.layout
        layout.prop(context.scene, "arpc_remap_source", text="Source Armature")
        layout.operator("arpc.remap_bake", icon="ARMATURE_DATA")
        layout.separator()
        layout.operator("arpc.quickrig_convert", icon="FILE_REFRESH")
        layout.operator("arpc.quickrig_preserve", icon="BONE_DATA")
        layout.separator()
        layout.operator("arpc.check_rig", icon="CHECKBOX_HLT")
        layout.operator("arpc.fix_rig", icon="TOOL_HANDLES")
        layout.separator()
        layout.operator("arpc.add_custom_limb", icon="PLUS")
        layout.operator("arpc.duplicate_custom_limb", icon="DUPLICATE")
        layout.operator("arpc.toggle_custom_limb", icon="HIDE_OFF")
        layout.separator()
        layout.prop(context.scene, "arpc_wing_fold", text="Wing Fold")
        layout.operator("arpc.apply_wing_fold", icon="EMPTY_ARROWS")


class ARPC_PT_spring(bpy.types.Panel):
    bl_idname = "ARPC_PT_spring"
    bl_label = "Spring Bones"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ARP"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        layout.operator("arpc.mark_spring_chain", icon="FORCE_HARMONIC")
        layout.operator("arpc.add_spring_collider", icon="MESH_UVSPHERE")
        row = layout.row(align=True)
        row.prop(scene, "arpc_bake_start", text="From")
        row.prop(scene, "arpc_bake_end", text="To")
        layout.prop(scene, "arpc_spring_node_radius", text="Node Radius")
        layout.prop(scene, "arpc_spring_friction", text="Friction")
        layout.prop(scene, "arpc_spring_preroll", text="Pre-roll")
        row = layout.row(align=True)
        row.prop(scene, "arpc_spring_loop", text="Loop")
        sub = row.row(align=True)
        sub.enabled = scene.arpc_spring_loop
        sub.prop(scene, "arpc_spring_loop_blend", text="Blend")
        layout.prop(scene, "arpc_spring_action", text="New Action")
        layout.operator("arpc.bake_spring", icon="REC")


class ARPC_PT_picker(bpy.types.Panel):
    bl_idname = "ARPC_PT_picker"
    bl_label = "Control Picker"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ARP"

    def draw(self, context):
        layout = self.layout
        layout.prop(context.scene, "arpc_picker_path", text="Layout JSON (optional)")
        arm = _active_armature(context)
        if arm is None:
            layout.label(text="Select an armature")
            return
        available = set(arm.data.bones.keys())
        groups = build.load_picker_layout(arm, context.scene.arpc_picker_path)
        for group in groups:
            buttons = [b for b in group.get("buttons", []) if b.get("bone") in available]
            if not buttons:
                continue
            layout.label(text=group.get("name", ""))
            for start in range(0, len(buttons), 3):
                row = layout.row(align=True)
                for button in buttons[start:start + 3]:
                    op = row.operator("arpc.select_bone", text=button.get("label", button.get("bone", "")))
                    op.bone_name = button.get("bone", "")


CLASSES = (
    ARPC_OT_add_preset,
    ARPC_OT_match_to_rig,
    ARPC_OT_edit_reference,
    ARPC_OT_smart_snap,
    ARPC_OT_mirror_refs,
    ARPC_OT_bind_heat,
    ARPC_OT_post_weights,
    ARPC_OT_export,
    ARPC_OT_apply_soft_ik,
    ARPC_OT_apply_bendy,
    ARPC_OT_create_shape_keys,
    ARPC_OT_prepare_face,
    ARPC_OT_fit_clothing_weights,
    ARPC_OT_hide_body_under_clothes,
    ARPC_OT_refine_weights,
    ARPC_OT_smart_get_selected,
    ARPC_OT_smart_turn,
    ARPC_OT_smart_add_marker,
    ARPC_OT_smart_mirror_markers,
    ARPC_OT_smart_go,
    ARPC_OT_smart_fingers,
    ARPC_OT_remap_bake,
    ARPC_OT_quickrig_convert,
    ARPC_OT_quickrig_preserve,
    ARPC_OT_check_rig,
    ARPC_OT_fix_rig,
    ARPC_OT_assign_action,
    ARPC_OT_add_custom_limb,
    ARPC_OT_duplicate_custom_limb,
    ARPC_OT_toggle_custom_limb,
    ARPC_OT_apply_wing_fold,
    ARPC_OT_select_bone,
    ARPC_OT_mark_spring_chain,
    ARPC_OT_add_spring_collider,
    ARPC_OT_bake_spring,
    ARPC_PT_rig,
    ARPC_PT_skin,
    ARPC_PT_export,
    ARPC_PT_remap,
    ARPC_PT_spring,
    ARPC_PT_picker,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.arpc_limit_influences = IntProperty(
        name="Max Influences", default=4, min=1, max=8
    )
    bpy.types.Scene.arpc_export_profile = EnumProperty(
        name="Export Profile", items=PROFILE_ITEMS, default="lampiao_gltf"
    )
    bpy.types.Scene.arpc_export_rig_type = EnumProperty(
        name="Skeleton Type",
        items=[
            ("UNIVERSAL", "Universal", "Deform skeleton for any creature"),
            ("HUMANOID", "Humanoid", "Humanoid template skeleton"),
        ],
        default="UNIVERSAL",
    )
    bpy.types.Scene.arpc_export_bake = BoolProperty(
        name="Bake Animations", default=False
    )
    bpy.types.Scene.arpc_export_path = StringProperty(
        name="Export File", subtype="FILE_PATH", default=""
    )
    bpy.types.Scene.arpc_soft_ik = FloatProperty(
        name="Soft IK Amount", default=0.15, min=0.0, max=0.9
    )
    bpy.types.Scene.arpc_export_root_motion = BoolProperty(
        name="Extract Root Motion", default=False
    )
    bpy.types.Scene.arpc_bake_start = IntProperty(
        name="Bake Start Frame", default=1, min=0
    )
    bpy.types.Scene.arpc_bake_end = IntProperty(
        name="Bake End Frame", default=250, min=1
    )
    bpy.types.Scene.arpc_picker_path = StringProperty(
        name="Picker Layout JSON", subtype="FILE_PATH", default=""
    )
    bpy.types.Scene.arpc_spine_count = EnumProperty(
        name="Spine Segments",
        items=[(str(n), str(n), f"{n} spine segments") for n in build.SPINE_COUNTS],
        default="3",
    )
    bpy.types.Scene.arpc_marker_joint = StringProperty(
        name="Marker Joint", default="elbow.l"
    )
    bpy.types.Scene.arpc_remap_source = StringProperty(
        name="Source Armature Object", default=""
    )
    bpy.types.Scene.arpc_wing_fold = FloatProperty(
        name="Wing Fold Amount", default=0.5, min=0.0, max=1.0
    )
    bpy.types.Scene.arpc_bind_split = BoolProperty(name="Split Parts", default=False)
    bpy.types.Scene.arpc_bind_scale_fix = BoolProperty(name="Scale Fix", default=False)
    bpy.types.Scene.arpc_bind_optimize = BoolProperty(name="Optimize High Res", default=False)
    bpy.types.Scene.arpc_spring_node_radius = FloatProperty(
        name="Spring Node Radius", default=0.01, min=0.0, unit="LENGTH"
    )
    bpy.types.Scene.arpc_spring_friction = FloatProperty(
        name="Spring Friction", description="Velocity kept on contact (0 = sticky)", default=0.5, min=0.0, max=1.0
    )
    bpy.types.Scene.arpc_spring_preroll = IntProperty(
        name="Spring Pre-roll", description="Frames simulated before the range", default=10, min=0
    )
    bpy.types.Scene.arpc_spring_loop = BoolProperty(
        name="Spring Loop", description="The range is a cycle: pre-roll wraps and the seam is blended", default=False
    )
    bpy.types.Scene.arpc_spring_loop_blend = IntProperty(
        name="Spring Loop Blend", default=3, min=0
    )
    bpy.types.Scene.arpc_spring_action = StringProperty(
        name="Spring Action", description="Bake into a copy of the current action with this name (empty: current)",
        default=""
    )
    bpy.types.Scene.arpc_stretch_mode = EnumProperty(
        name="Stretch Export Mode",
        items=[
            ("NONE", "Keep Stretch", "Export stretch as baked"),
            ("FIX_RIG", "Fix Rig", "Zero stretch amounts before bake"),
            ("SOFT_LINK", "Soft-Link", "Flatten with scale=1, root-motion style"),
        ],
        default="NONE",
    )


def unregister():
    del bpy.types.Scene.arpc_limit_influences
    del bpy.types.Scene.arpc_export_profile
    del bpy.types.Scene.arpc_export_rig_type
    del bpy.types.Scene.arpc_export_bake
    del bpy.types.Scene.arpc_export_path
    del bpy.types.Scene.arpc_soft_ik
    del bpy.types.Scene.arpc_export_root_motion
    del bpy.types.Scene.arpc_bake_start
    del bpy.types.Scene.arpc_bake_end
    del bpy.types.Scene.arpc_picker_path
    del bpy.types.Scene.arpc_spine_count
    del bpy.types.Scene.arpc_marker_joint
    del bpy.types.Scene.arpc_remap_source
    del bpy.types.Scene.arpc_wing_fold
    del bpy.types.Scene.arpc_bind_split
    del bpy.types.Scene.arpc_bind_scale_fix
    del bpy.types.Scene.arpc_bind_optimize
    del bpy.types.Scene.arpc_stretch_mode
    del bpy.types.Scene.arpc_spring_node_radius
    del bpy.types.Scene.arpc_spring_friction
    del bpy.types.Scene.arpc_spring_preroll
    del bpy.types.Scene.arpc_spring_loop
    del bpy.types.Scene.arpc_spring_loop_blend
    del bpy.types.Scene.arpc_spring_action
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
