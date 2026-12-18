# Implementation spec — clean-room Auto-Rig Pro clone (Rust core)

**Document version:** 1.1 (English edition, Rust adaptation)
**Date:** 2026-12-05
**Scope:** re-implement 100% of the *public behavior* of Auto-Rig Pro (ARP,
Lucky3D) as a **standalone open-source Rust crate + CLI** (its own repository,
decoupled from `lampiao`), **without AI, without proprietary
binaries, and without copying code, assets, presets, or texts from the
original addon**, with a native export profile for `lampiao`
(`lampiao_gltf`). Host applications (Blender)
realize bones, constraints, drivers, and mesh/animation export channels from
the data this core derives; see §1.1 and `docs/IMPLEMENTATION.md`.
**Method:** clean-room specification from official documentation, official
changelog, third-party published bone lists, and Blender/Unity/Unreal/Godot
API documentation. No binary reverse engineering, no reading of ARP's source
code, no copying of the product's `.blend` files.
**Language:** English throughout; bone names, properties, and APIs stay in
their original English forms.

---

## Table of contents

- [0. Conventions, sources, and status](#0-conventions-sources-and-status)
- [1. Architecture overview](#1-architecture-overview)
- [2. Module 1 — Rig types and presets](#2-module-1--rig-types-and-presets)
- [3. Module 2 — Smart markers and automatic bone placement](#3-module-2--smart-markers-and-automatic-bone-placement)
- [4. Module 3 — Auto-rig: from reference to deform skeleton](#4-module-3--auto-rig-from-reference-to-deform-skeleton)
- [5. Module 4 — Skinning (Heat Map, Voxel, and corrections)](#5-module-4--skinning-heat-map-voxel-and-corrections)
- [6. Module 5 — Control rig (controls, IK/FK, twist, spline, kilt, picker)](#6-module-5--control-rig-controls-ikfk-twist-spline-kilt-picker)
- [7. Module 6 — Remap / retarget](#7-module-6--remap--retarget)
- [8. Module 7 — Facial rig](#8-module-7--facial-rig)
- [9. Module 8 — Export (FBX/glTF, Universal vs Humanoid, engines, ecosystem)](#9-module-8--export-fbxgltf-universal-vs-humanoid-engines-and-ecosystem)
- [10. Module 9 — Quick Rig](#10-module-9--quick-rig)
- [11. Data model and inter-module contracts](#11-data-model-and-inter-module-contracts)
- [12. Native host reuse vs writing from scratch](#12-native-host-reuse-vs-writing-from-scratch)
- [13. Phased build plan](#13-phased-build-plan)
- [14. Technical risks and how ARP works around them](#14-technical-risks-and-how-arp-works-around-them)
- [15. Acceptance test checklist by phase](#15-acceptance-test-checklist-by-phase)
- [16. Licensing](#16-licensing)
- [17. Experimental validation plan](#17-experimental-validation-plan)
- [18. Unconfirmed items and conclusion](#18-unconfirmed-items-and-conclusion)
- [Appendix A — Traceability matrix (module → sources)](#appendix-a--traceability-matrix-module--sources)
- [Appendix B — Glossary](#appendix-b--glossary)

---

## 0. Conventions, sources, and status

### 0.1 Status legend

| Mark | Meaning |
|---|---|
| **[D]** | Documented in an official ARP source (docs, FAQ, changelog, license). |
| **[O]** | Observed in a third-party source (bone list, `.bmap` preset, tutorial, discussion), not officially confirmed. |
| **[I]** | Inferred from documented behavior; an engineering decision of this spec, not a claim about ARP's internals. |
| **[NC]** | Not confirmed in this check. Must not be treated as fact. |

### 0.2 Official ARP sources

| Code | Source | Used for |
|---|---|---|
| **D1** | https://lucky3d.fr/auto-rig-pro/doc/auto_rig.html | Main flow: Add Armature, Smart, Rig Definition, Limb Options, Match to Rig, Skinning, UI, picker |
| **D2** | https://lucky3d.fr/auto-rig-pro/doc/rig_behaviour_doc.html | Hierarchy, collections, naming, IK/FK, snap, foot roll, root motion, secondary controllers |
| **D3** | https://lucky3d.fr/auto-rig-pro/doc/ge_export_doc.html | FBX/glTF export, Humanoid/Universal, engine presets, root motion, bake |
| **D4** | https://lucky3d.fr/auto-rig-pro/doc/remap_doc.html | Remap: source/target, presets, rest pose, IK pole modes, interactive tweaks |
| **D5** | https://lucky3d.fr/auto-rig-pro/doc/quick_rig_doc.html | Quick Rig: limbs, Convert/Preserve, orphans, presets |
| **D6** | https://lucky3d.fr/auto-rig-pro/doc/faq.html | Limitations, binding errors, roll, topology, presets, AI |
| **D7** | https://lucky3d.fr/auto-rig-pro/doc/updates_log.html | Changelog 3.x: current behavior, fixes, bone names, new options |
| **D8** | https://lucky3d.fr/auto-rig-pro/doc/license.html | Addon licensing, AI binaries, assets |
| **D9** | https://superhivemarket.com/products/auto-rig-pro | Commercial page; returned **HTTP 403** in this check, used only as an existence reference |

### 0.3 Third-party and API sources

| Code | Source | Used for |
|---|---|---|
| **O1** | https://site-builder.wiki/posts/29829 | ARP Human rig bone list (2020), by layer |
| **O2** | https://gist.github.com/muratagawa/ed07632bdd07bdec442fa194821b92b9 | Quick Rig `.bmap` preset (CC4 → ARP), control names |
| **O3** | https://github.com/haterade22/TAOM/blob/bannerlord-1.4.5/docs/ai-includes/troll-race-arp-retargeting-workflow.md | Real ARP control names used in retarget; API notes |
| **B1** | https://docs.blender.org/api/current/bpy.types.EditBone.html | `head`, `tail`, `roll`, `parent`, `use_connect`, `use_deform`, `bbone_*`, `align_roll` |
| **B2** | https://docs.blender.org/api/current/bpy.types.Bone.html | `matrix_local`, `bbone_segments`, `color`, `collections`, `use_deform` |
| **B3** | https://docs.blender.org/api/current/bpy.types.PoseBone.html | `matrix`, `matrix_basis`, `custom_shape`, `custom_shape_scale_xyz`, `bbone_*` |
| **B4** | https://docs.blender.org/api/current/bpy.types.BoneCollection.html | Bone collections (Blender 4+) |
| **B5** | https://docs.blender.org/api/current/bpy.types.KinematicConstraint.html | IK: `target`, `subtarget`, `pole_target`, `pole_angle`, `chain_count`, `use_stretch` |
| **B6** | https://docs.blender.org/api/current/bpy.types.SplineIKConstraint.html | Spline IK: `target`, `chain_count`, `use_curve_radius`, `use_chain_offset`, `bulge` |
| **B7** | https://docs.blender.org/api/current/bpy.types.ChildOfConstraint.html | Child Of, `inverse_matrix`, animatable influence |
| **B8** | https://docs.blender.org/api/current/bpy.types.CopyTransformsConstraint.html | Copy Transforms, `mix_mode`, `owner_space`, `target_space`, influence |
| **B9** | https://docs.blender.org/api/current/bpy.types.CopyRotationConstraint.html | Copy Rotation, axes and `mix_mode` |
| **B10** | https://docs.blender.org/api/current/bpy.types.Driver.html | Drivers, variables, expression, `SIMPLE_EXPRESSION` |
| **B11** | https://docs.blender.org/api/current/bpy.types.ArmatureModifier.html | `use_deform_preserve_volume`, `use_vertex_groups`, `object` |
| **B12** | https://docs.blender.org/api/current/bpy.types.Object.html | `closest_point_on_mesh`, `ray_cast`, `matrix_world`, `vertex_groups` |
| **B13** | https://docs.blender.org/api/current/mathutils.bvhtree.html | BVHTree for raycast and surface queries |
| **B14** | https://docs.blender.org/api/current/mathutils.kdtree.html | KDTree for neighbors and weight transfer |
| **B15** | https://docs.blender.org/manual/en/latest/files/import_export/fbx.html | FBX exporter options |
| **B16** | https://docs.blender.org/manual/en/latest/files/import_export/gltf.html | glTF exporter options |
| **E1** | https://docs.godotengine.org/en/stable/classes/class_skeletonprofilehumanoid.html | Godot's canonical 56-bone humanoid profile list |
| **E2** | https://docs.godotengine.org/en/stable/tutorials/assets_pipeline/retargeting_3d_skeletons.html | T-pose, +Z, Y-up, auto-map, Bone Renamer, Rest Fixer rules |
| **E3** | https://docs.unity3d.com/Manual/ConfiguringtheAvatar.html | Humanoid avatar, T-pose, bone mapping |
| **E4** | https://docs.unity3d.com/ScriptReference/HumanBodyBones.html | Unity humanoid bone enumeration |
| **E5** | https://dev.epicgames.com/documentation/en-us/unreal-engine/using-retargeted-animations-in-unreal-engine | UE retarget and skeleton-similarity requirements |

> **Warning:** bone list O1 is from 2020 and contains obvious transcription
> errors (`c_leg_fk_l`, `leg_lef.l`, `foot_lef.l`). Where sources conflict,
> D1/D2 and O2/O3 prevail; corrected names are marked **[I]**.

---

## 1. Architecture overview

### 1.1 Architectural decisions

| Decision | Choice | Justification | Source |
|---|---|---|---|
| **Repository / distribution** | **Standalone Rust crate + CLI** (GPL-3.0-or-later), decoupled from `lampiao` (Rust renderer) | Keeps the release cycle, headless CI (`cargo test`), and library reuse independent, and avoids licensing friction with the private `lampiao` repo. The implementation language is Rust (decided 2026-12-05), so the core is host-independent data/geometry logic | requirement + architecture decision |
| **Ecosystem integration** | Dedicated export profile **`lampiao_gltf`** | The rig feeds lampiao (incl. `py/lampiao_blender.py` and `src/anim.rs` consumers) through clean `.glb`/`.gltf` artifacts + JSON manifests, with no code coupling | requirement |
| **Process** | Pure Rust library + `arp-clone` CLI; a host (Blender) realizes bones/constraints/drivers/UI from the derived data | Rust cannot run inside Blender as a `bpy` addon; the clean split is: this crate derives *what* the rig is, hosts realize *where* it lives. Skinning heat/voxel ops and mesh export channels are host operations (§12) | decision |
| **Dependencies** | **None** — std only (`Vec3`/`Quat`/`Mat4`, JSON, GLB writing implemented in-crate) | Builds and tests fully offline; no ABI or version risk | requirement ("pure") |
| **Data** | Versioned JSON schemas (`arpc.rig`, `arpc.export`, `arpc.manifest`) | Persistence in host files (e.g. armature custom properties) and interoperability | [I] |
| **Rig** | Own rig in ARP's spirit: reference bones → deform skeleton → control rig | No dependency on Rigify | [I] |
| **Skinning** | Native heat orchestration (host) + own voxel transfer + weight corrections (core) | ARP uses Blender bone heat and an approximate voxel engine | D1, D6 |
| **Retarget** | Own matrix implementation + JSON presets | ARP calls this Remap | D4 |
| **Export** | Copy the deform skeleton, rename/reorient per profile, call host/native exporters; this crate also writes skeleton-only GLBs headlessly | ARP layers exactly this over the native exporters | D3 |
| **AI** | Out of scope; "Smart" is deterministic and geometric | User requirement | requirement |

### 1.2 Suggested module tree (as implemented)

```text
src/
  lib.rs                  crate root, module map
  main.rs                 arp-clone CLI
  json.rs                 minimal JSON value/parser/serializer
  naming.rs               .l/.r/.x suffixes, sanitization, rename maps
  mathx.rs                Vec3/Quat/Mat4, roll, mirror, projection, blending
  rigdef.rs               RigDef schema (arpc.rig v1), validation
  presets.rs              human / dog / horse / bird / empty templates
  skeleton.rs             Match-to-Rig derivation: deform bones, controls,
                          IK definitions, bone collections, pole anchors
  smart.rs                markers, raycast projection, body solver, fingers
  skin.rs                 clean/limit/normalize, twist smoothing, rigidify,
                          nearest (voxel) transfer
  facial.rs               facial bone derivation, shape-key naming
  remap.rs                bone-map auto-mapping, world-delta retarget
  quickrig.rs             limb detection, name conversion (Convert/Preserve)
  export_profiles.rs      lampiao_gltf, unity, ue, godot, vrm, mixamo, universal, unreal_psk
  gltf.rs                 GLB skeleton writer + sidecar manifest
tests/
  integration.rs          end-to-end pipeline tests
docs/
  SPEC.md                 this document
  IMPLEMENTATION.md       traceability + phase status
```

### 1.3 Contract between modules (Rust signatures)

```rust
pub fn by_name(preset: &str, name: &str) -> Result<RigDef, String>
pub fn solve_body(template: &RigDef, markers: &[Marker]) -> RigDef
pub fn detect_fingers(points: &[Vec3], voxel_size: f32, hand_origin: Vec3) -> Vec<FingerCandidate>
pub fn derive_deform_bones(rig: &RigDef) -> Vec<SkeletonBone>
pub fn derive_control_bones(rig: &RigDef, deform: &[SkeletonBone]) -> Vec<SkeletonBone>
pub fn derive_ik_defs(rig: &RigDef) -> Vec<IkDef>
pub fn bone_collections(rig: &RigDef, deform: &[SkeletonBone], controls: &[SkeletonBone]) -> Vec<BoneCollectionDef>
pub fn transfer_weights_nearest(src_pos: &[Vec3], src_w: &[VertexWeights], dst_pos: &[Vec3]) -> Vec<VertexWeights>
pub fn auto_map(source: &[String], target: &[String]) -> (Vec<BoneMapEntry>, Vec<String>)
pub fn retarget_matrix(source_pose: Mat4, source_rest: Mat4, target_rest: Mat4) -> Mat4
pub fn analyze(bones: &[String]) -> QuickRigReport
pub fn skeleton_glb(rig: &RigDef, profile: &ExportProfile) -> Vec<u8>
pub fn sidecar_manifest(rig: &RigDef, profile: &ExportProfile, actions: &[ActionRange], glb: &str) -> Json
```

`RigDef` is the source of truth before Match-to-Rig; afterwards a host stores
a snapshot (`arpc_rig_def` JSON) to allow "Edit Reference Bones" without
losing options.

---

## 2. Module 1 — Rig types and presets

### 2.1 What is a "preset" vs an "export type"

ARP has two classifications that are often confused:

| Concept | Values | What it is | Source |
|---|---|---|---|
| **Rig preset** | Human, Dog, Horse, Bird, Empty | Initial set of reference bones and limbs | D1, D6 |
| **Body type** | Biped, Multi-Ped | Only the visual orientation of spine control shapes; does not change bone math | D1 |
| **Exported skeleton type** | Universal, Humanoid | Universal exports the deform skeleton of any creature; Humanoid applies a human template and engine options | D3 |

**Important correction:** "Universal" is **not** a rig preset. Documentation
lists presets as Human, Dog, Horse, Bird, and Empty; "Universal" appears
exclusively in export (D1, D3, D6).

### 2.2 Naming: the backbone of everything else

| Pattern | Meaning | Examples | Source |
|---|---|---|---|
| `c_` prefix | Controller: selectable bone made for animating; may or may not deform | `c_root_master.x`, `c_hand_ik.l` | D2 |
| `_ref` suffix | Reference bone: alignment guide, never deforms, hidden until "Edit Reference Bones" | `root_ref.x`, `arm_ref.l` | D2 |
| `_stretch` | Deform bone receiving the IK/FK blend and stretch | `arm_stretch.l`, `leg_stretch.l` | O1 |
| `_twist` | Twist deform bone | `forearm_twist.l`, `thigh_twist.l` | O1 |
| `_bend` | Secondary curvature controller | `c_spine_02_bend.x`, `c_elbow_bend.l` | O1, D2 |
| `_pole` | IK pole controller | `c_arms_pole.l`, `c_leg_pole.l` | O1, O2 |
| `_ik` / `_fk` | Controllers of the two kinematic modes | `c_hand_ik.l`, `c_hand_fk.l` | O1, O2 |
| `_01`, `_02`… | Chain index | `spine_01.x`, `c_spine_02.x` | O1 |
| `.l` / `.r` | Left/right side. We adopt `.l` = +X, `.r` = −X, character facing −Y | `hand.l`, `c_foot_ik.r` | D2 + [I] |
| `.x` | Center | `c_root_master.x`, `head.x` | D2 |
| `cc_` | Custom controller: custom bone that must be exported | `cc_sword`, `cc_hat` | D3 |

**Golden rule:** never rename bones outside this namespace. Names with `c_`,
`_ref`, `_stretch`, `_twist`, `_bend` are reserved (`is_reserved`). ARP warns
that renaming or deleting generated bones "breaks the rig" (D1, D6).

### 2.3 Collections and layers

| Collection (Blender 4+) | Layer (≤3.6) | Contents | Default visibility | Source |
|---|---|---|---|---|
| Main | 0 | Main controls: `c_pos`, `c_traj`, `c_root_master`, spine, head, IK/FK, fingers | visible | D2 |
| Secondary | 1 | Bend/twist/stretch/pin, skulls, eyelids, etc. | visible | D2 |
| Deform | 31 | Deforming bones, incl. `_stretch`, `_twist` | hidden | D2 |
| Reference | 17 | `*_ref` bones | hidden; revealed by "Edit Reference Bones" | D2 |
| internal/mch | other | Internal mechanics: constraint helpers, targets, roll bones | hidden | D2 |
| color_l / color_r / color_x | — | Per-side sub-collections used by the Color Theme | — | D2 |

Hosts create collections with Blender 4.2+ bone collections
(`armature.collections.new`, B4). Colors: red for `.l`, blue for `.r`, green
for `.x` (D2), via `bone.color.palette` (B2). This crate emits the same
layout as data (`bone_collections`).

### 2.4 Human preset — reference bones

Landmark semantics (exact coordinates are data in `src/presets.rs`, built for
a 1.8 m character facing −Y):

| Reference bone | Head → Tail (semantics) | Parent | Limb | Source |
|---|---|---|---|---|
| `root_ref.x` | Pelvis center → navel height | — | Spine | O1, D1 |
| `spine_01_ref.x` | Navel → chest base | `root_ref.x` | Spine | O1, D1 |
| `spine_02_ref.x` | Chest base → neck base | `spine_01_ref.x` | Spine | O1, D1 |
| `spine_03_ref.x` | Neck base → chest top (optional, depends on Count) | `spine_02_ref.x` | Spine | O1, D1 |
| `neck_ref.x` | Neck base → skull base | `spine_03_ref.x` | Head | O1, D1 |
| `head_ref.x` | Skull base → head top | `neck_ref.x` | Head | O1, D1 |
| `shoulder_ref.l` | Neck base → shoulder joint | `spine_03_ref.x` | Arm | O1, D1 |
| `arm_ref.l` | Shoulder → elbow | `shoulder_ref.l` | Arm | O1, D1 |
| `forearm_ref.l` | Elbow → wrist | `arm_ref.l` | Arm | O1, D1 |
| `hand_ref.l` | Wrist → middle-finger base | `forearm_ref.l` | Arm/Fingers | O1 |
| `thigh_ref.l` | Hip → knee | `root_ref.x` | Leg | O1, D1 |
| `leg_ref.l` | Knee → ankle | `thigh_ref.l` | Leg | O1, D1 |
| `foot_ref.l` | Ankle → foot ball | `leg_ref.l` | Leg | O1, D1 |
| `toes_ref.l` | Ball → toe tips | `foot_ref.l` | Leg | O1, D1 |
| `toes_end_ref.l` | Toe tips → end | `toes_ref.l` | Leg | O1 |
| `foot_heel_ref.l` | Heel → back of foot | `foot_ref.l` | Leg | O1, D1 |
| `foot_bank_01_ref.l` | Foot width, inner side | `foot_ref.l` | Leg | O1 |
| `foot_bank_02_ref.l` | Foot width, outer side | `foot_ref.l` | Leg | O1 |
| `thumb1_ref.l`…`thumb3_ref.l` | Thumb phalanges | `hand_ref.l` | Fingers | O1, O2 |
| `index1_base_ref.l`…`index3_ref.l` | Metacarpal + index phalanges | `hand_ref.l` | Fingers | O1, O2 |
| `middle1_base_ref.l`… | Middle finger, same pattern | `hand_ref.l` | Fingers | O1 |
| `ring1_base_ref.l`… | Ring finger, same pattern | `hand_ref.l` | Fingers | O1 |
| `pinky1_base_ref.l`… | Pinky, same pattern | `hand_ref.l` | Fingers | O1 |
| `eyelid_top_ref.*`, `eyelid_bot_ref.*` | Upper/lower eyelid edges | `head_ref.x` | Head/Facial | D1 |
| `eyelid_corner_01_ref.x`, `_02` | Eye corners | `head_ref.x` | Facial | D1 |
| `eye_ref.*`, `eye_offset_ref.x` | Eyeball center / global eye direction | `head_ref.x` | Facial | D1 |
| `jawbone_ref.x` | Jaw pivot | `head_ref.x` | Facial | D1 |
| `lips_*_ref.x` | Lip loops, corners, roll | `head_ref.x` | Facial | D1 |
| `brow_*_ref.x` / `eyebrow_*` | Eyebrows | `head_ref.x` | Facial | D1 |
| `cheek_push_ref.*`, `cheek_pole_ref.*` | Cheek push direction / pole | `head_ref.x` | Facial | D1 |

### 2.5 Human preset — deform skeleton

| Deform bone | Parent | Function | Source |
|---|---|---|---|
| `root.x` | — | Pelvis; carries the pelvic region's weight | O1, O3 |
| `spine_01.x`, `spine_02.x`, `spine_03.x` | `root.x` → … | Spine | O1 |
| `neck.x` | `spine_03.x` | Neck | O1 + [I] |
| `head.x` | `neck.x` | Head | O1, D3 |
| `shoulder.l` | `spine_03.x` | Clavicle | O1 |
| `c_arm_twist_offset.l` | `shoulder.l` | Shoulder compensation deform bone (listed in both deform and control tables in sources; modeled as deform [I]) | O1, D7 |
| `arm_stretch.l` | `shoulder.l` | Arm deform (receives IK/FK + stretch) | O1, O3 |
| `forearm_stretch.l` | `arm_stretch.l` | Forearm deform | O1, O3 |
| `forearm_twist.l` | `forearm_stretch.l` | Forearm twist | O1 |
| `hand.l` | `forearm_stretch.l` | Hand | O1 |
| `thigh_twist.l` | `root.x` | Thigh twist, near the hip | O1, D5 |
| `thigh_stretch.l` | `root.x` | Thigh deform | O1, O3 |
| `leg_stretch.l` | `thigh_stretch.l` | Shin deform | O1, O3 |
| `leg_twist.l` | `leg_stretch.l` | Shin twist, near the ankle | O1 |
| `foot.l` | `leg_stretch.l` | Foot | O1 |
| `toes_01.l` | `foot.l` | Toes | O1 |
| `thumb1.l`…`thumb3.l` | `hand.l` → … | Thumb | O1 |
| `index1.l`…`index3.l` | `hand.l` → … | Index | O1 |
| `middle1.l`…`middle3.l` | `hand.l` → … | Middle | O1 |
| `ring1.l`…`ring3.l` | `hand.l` → … | Ring | O1 |
| `pinky1.l`…`pinky3.l` | `hand.l` → … | Pinky | O1 |

### 2.6 Human preset — main controls

| Control | Parent | Role | Source |
|---|---|---|---|
| `c_pos` | — | Global character position/scale control | O1, D2 |
| `c_traj` | `c_pos` | Trajectory/root motion; parent of `c_root_master` | O1, D3 |
| `c_root_master.x` | `c_traj` | Pelvis/root master; controls the whole body | O1, O3 |
| `c_root.x` | `c_root_master.x` | Hip control | O3 |
| `c_spine_01.x`…`c_spine_03.x` | `c_root_master.x` → … | Spine controls | O1, O3 |
| `c_neck.x` | `c_spine_03.x` | Neck | O1 |
| `c_head.x` | `c_neck.x` | Head | O1 |
| `c_shoulder.l` | `c_spine_03.x` | Clavicle | O1, O3 |
| `c_arm_fk.l` | `c_shoulder.l` | Arm FK | O1, O2 |
| `c_forearm_fk.l` | `c_arm_fk.l` | Forearm FK | O1, O2 |
| `c_hand_fk.l` | `c_forearm_fk.l` | Hand FK | O1, O2 |
| `c_arm_ik.l` | `c_shoulder.l` | Arm IK (2-bone chain) | O1 |
| `c_hand_ik.l` | `c_traj` (Child Of) | Hand IK target | O1, O2 |
| `c_arms_pole.l` | `c_hand_ik.l` or `c_traj` | Elbow pole | O1, O2 |
| `c_thigh_fk.l` | `c_root_master.x` | Thigh FK | O1, O3 |
| `c_leg_fk.l` | `c_thigh_fk.l` | Shin FK | O1 + [I] |
| `c_foot_fk.l` | `c_leg_fk.l` | Foot FK | O1, O3 |
| `c_toes_fk.l` | `c_foot_fk.l` | Toes FK | O1 |
| `c_thigh_ik.l` | `c_root_master.x` | Thigh IK | O1 |
| `c_foot_ik.l` | `c_traj` (Child Of) | Foot IK target | O1, O2 |
| `c_foot_01.l` | `c_foot_ik.l` | Foot rotation from the ball | O1 |
| `c_toes_ik.l` | `c_foot_ik.l` | Toes IK target | O1, O2 |
| `c_foot_roll_cursor.l` | `c_foot_ik.l` | Roll cursor: X rotates heel/ball; Z banks | O1, D2 |
| `c_leg_pole.l` | `c_foot_ik.l` | Knee pole | O1, O2 |
| `c_thumb1_base.l`…`c_pinky3.l` | hand chain | Finger controls | O1, O2 |
| `c_arm_twist_offset.l` | `c_arm_ik.l` / mechanics | Arm twist offset | O1, D7 |

### 2.7 Human preset — secondary controls

| Control | Role | Source |
|---|---|---|
| `c_root_bend.x`, `c_waist_bend.x` | Spine-base curvature | O1 |
| `c_spine_01_bend.x`…`c_spine_03_bend.x` | Per-segment curvature | O1, D2 |
| `c_neck_01.x` | Neck curvature | O1 |
| `c_skull_01.x`, `c_skull_02.x`, `c_skull_03.x` | Facial blocks: jaw/mouth, mid-face, crown | O1, D1 |
| `c_thigh_b.l`, `c_thigh_twist.l`, `c_thigh_bend_contact.l`, `c_thigh_bend_01/02.l`, `c_thigh_stretch.l` | Thigh curvature/twist/stretch | O1 |
| `c_leg_bend_01/02.l`, `c_leg_twist.l`, `c_leg_stretch.l` | Shin curvature/twist/stretch | O1 |
| `c_stretch_leg.l`, `c_stretch_leg_pin.l` | Foot stretch and pin | O1 |
| `c_arm_twist.l`, `c_shoulder_bend.l`, `c_arm_stretch.l`, `c_arm_bend.l` | Arm curvature/stretch | O1 |
| `c_forearm_stretch.l`, `c_elbow_bend.l`, `c_forearm_bend.l`, `c_forearm_twist.l`, `c_wrist_bend.l` | Forearm curvature/stretch/twist | O1 |
| `c_stretch_arm.l`, `c_stretch_arm_pin.l` | Hand stretch and pin | O1 |

### 2.8 Dog, Horse, and Bird presets

Dog, Horse, and Bird presets exist (D1, D6). The structure below is **[I]**,
derived from the available limbs and the naming convention; exact upstream
Dog/Horse/Bird names are **[NC]** (validate via E-01, §17).

#### 2.8.1 Quadruped template (Dog/Horse) — implemented in `presets.rs`

| Region | Bones (our template) | Note |
|---|---|---|
| Root | `root.x`, `spine_01.x`…`spine_0N.x`, `neck.x`, `head.x` | Dog: 3 spine; Horse: 4 spine |
| Front | `front_shoulder.l`, `front_arm.l`, `front_forearm.l`, `front_foot.l`, `front_toes.l` | 3-bone leg + toes |
| Hind | `hind_thigh.l`, `hind_leg.l`, `hind_foot.l`, `hind_toes.l` | 3-bone leg + toes |
| Tail | `tail_01.x`…`tail_0K.x` | Tail limb, variable count |
| Ears | `ear_01.l/r`… | Ears limb, variable count |
| Facial | `jawbone`, `eye`, `eyelid_*`, `lips_*`, `brow_*` | Muzzle controller on by default (D7) |

Controls (`skeleton.rs`): an FK control `c_<deform>` per deform bone, plus per leg a 2-bone IK chain
(`c_front_arm_ik` → `c_front_forearm_ik`, `c_hind_thigh_ik` → `c_hind_leg_ik`), an IK foot `c_<foot>_ik` with IK
toes, and a pole `c_front_leg_pole` / `c_hind_leg_pole` placed in the sagittal plane on the side the middle joint
bends (front elbow back, hind stifle forward; `bend_pole_anchor`). `c_<upper>_ik` carries the IK/FK switch; the
deform → FK/IK/switch map is emitted as `fk_ik_sources`. Zero-marker fitting from a mesh: `quadruped.rs`.

#### 2.8.2 Bird template — implemented in `presets.rs`

| Region | Bones (our template) | Note |
|---|---|---|
| Body | `root.x`, `spine_01..02`, `neck_01..03`, `head.x` | Long neck is a Spline IK candidate (D1) |
| Wings | `wing_shoulder.l`, `wing_arm.l`, `wing_forearm.l`, `wing_hand.l`, `feather_*` | Wings = Arm variant with feathers (D1) |
| Legs | `thigh.l`, `leg.l`, `foot.l`, `toes_*.l` | 3-bone leg + Toes IK (D1) |
| Tail | `tail_01..02` | Tail feathers may be custom bones |

### 2.9 Empty preset

Creates `root_ref.x` only (hosts add `c_pos`, `c_traj`, `c_root_master.x`),
leaving the limb list empty for free assembly via "Add Limbs" (D1).

### 2.10 Preset instantiation algorithm

```rust
pub fn by_name(preset: &str, name: &str) -> Result<RigDef, String> {
    // presets::human / dog / horse / bird / empty build the RigDef,
    // whose bones/limbs are the template; hosts write reference bones,
    // apply rolls, and store the RigDef JSON snapshot.
}
```

### 2.11 Orientation and roll

1. **Bone Y = head → tail.**
2. **Minimum length:** reject bones with `length < 1e-4`.
3. **Spine/neck/head roll:** aligned with preferred axis `(0, −1, 0)`.
4. **Arm/leg roll:** from the chain plane (`roll_from_plane`, `mathx`).
5. **Pole angle:** hosts calibrate after chain creation by geometric search
   around the core's `pole_anchor` (§6.4).
6. **Auto IK Roll:** on by default (D1).
7. **Symmetry:** mirror the matrix in X and recompute roll.

---

## 3. Module 2 — Smart markers and automatic bone placement

### 3.1 Observable behavior

1. **Get Selected Objects**: frames the selected meshes frontally (host UI).
2. **Turn**: rotates in 90° steps to face −Y (host/UI + marker transform).
3. **Mirror**: mirrors markers in X (can be disabled for asymmetric models) (D1, D6).
4. **Add `<joint>`**: places a marker on the surface via raycast (core: `project_ray_to_mesh`).
5. **Fingers (Voxel Centroid)**: deterministic finger detection, no AI (D1, D6).
6. **Facial**: facial markers + eyeball object (host UI; core solves positions).
7. **Go!**: computes reference bones from local neighborhood, volume/centroid, and standard biped proportions (D1, D6). Core: `solve_body`.

*(Note: AI-based Guess Markers / Guess Fingers are out of scope.)*

### 3.2 Data model and projection

```rust
pub struct Marker {
    pub joint: String,          // e.g. "elbow.l", "pelvis", "arm_ref.l#tail"
    pub position: Vec3,         // surface point, world space
    pub normal: Vec3,           // outward surface normal
    pub depth: f32,             // full local thickness (0 = unknown)
    pub source_object: String,
    pub locked: bool,
    pub mirrored_from: Option<String>,
}
```

Projection onto the surface uses ray–triangle intersection (Möller–Trumbore
in the core; BVH-accelerated in hosts, B13), optional `Use Markers Depth`
(D7), and an inward offset by half the local thickness
(`estimate_thickness` → `joint_center`) to center the bone inside the mesh
volume.

### 3.3 Geometric derivation and fingers (Voxel Centroid)

- **Body:** world-space surface queries + slice centroids/capsules +
  anthropometric fallback (Drillis & Contini / Winter) when a marker is
  missing — the preset template itself is the fallback (`solve_body`).
- **Fingers:** hand crop → voxelization with `Finger Thickness` and
  `Voxel Precision` → connected components → slice centroids → joint
  detection → thumb/other-finger classification (`detect_fingers`,
  `finger_joints`). No AI (D1).
- **Face:** sphere fit to the eyeball + projection of eyelids, lips,
  eyebrows, jaw, and cheeks (D1, D7; host-assisted).

---

## 4. Module 3 — Auto-rig: from reference to deform skeleton

### 4.1 The `Match to Rig` pipeline

1. Snapshot the `RigDef` and validate.
2. Compute rolls (`Auto IK Roll`).
3. Create **deform bones** (`use_deform = true`, `Deform` collection).
4. Create **controls** (`c_*`, `Main` / `Secondary` collections).
5. Create **internal/mechanics bones** (`internal` collection).
6. Create **constraints** in topological order.
7. Create **drivers** and custom properties.
8. Assign collections, colors, and custom shapes.
9. Hide `Reference`; optionally update vertex groups and `Init Scale`.

Steps 3–6 and 8 (data) are derived by `derive_deform_bones`,
`derive_control_bones`, `derive_ik_defs`, and `bone_collections` in this
crate; hosts realize them (Blender edit bones, constraints, drivers, custom
shape objects in a `<character>_cs` collection).

### 4.2 Limb registry

Full support for the documented limbs (D1/D6/D7): **Spine** (1–64), **Arm**,
**Leg** (incl. 3-Bones Leg), **Head**, **Ears**, **Tail**, **Spline IK**,
**Bendy Bones**, **Kilt**, **Wings**, and optional **Breast**. Operations:
**Add Limb**, **Duplicate**, **Disable**, **Limb Options**, and **Custom
Limbs** (serialized in the `RigDef` JSON `limbs` list).

---

## 5. Module 4 — Skinning (Heat Map, Voxel, and corrections)

### 5.1 Engines and pipeline

- **Heat Maps (host):** orchestrates `bpy.ops.object.parent_set(type='ARMATURE_AUTO')`
  with **Split Parts** (separate connected components + transfer),
  **Optimize High Res** (temporary decimate + face-interpolation transfer),
  and **Scale Fix** (temporary ×100 scale for tiny meshes) [D1, D7].
- **Voxelized (core transfer + host remesh):** `voxel_remesh` on a copy →
  heat bind on the closed surface → remove weightless vertices →
  nearest transfer (`transfer_weights_nearest`, KD-tree-accelerated in
  hosts, B14) to the original mesh [D1].
- **Pluggable interface (`SkinEngine` concept):** external engines can be
  plugged in without bundling proprietary addons.
- **Post-bind corrections (core):** `Refine Head Weights`,
  `Improve Hips Weights`, `Improve Heel Weights`,
  `Smooth Twist Weights` (gradient along the chain — `smooth_twist_weights`,
  mass-preserving), `Facial Features` (rigid eyes/teeth — `rigidify`,
  tongue, eyelids) [D1, D7].
- **Finalization (core):** `clean` → `limit_total(4)` (mandatory for
  Unity/UE/Godot/lampiao) → `normalize`, preserving locked
  vertex groups (`lock_weight`) [D1, D3].
- **Clothing (core + host, no AI):** re-implemented from the published
  description of rigfit's CPU stages (weilueluo/rigfit `docs/reference.md`).
  `clothing::transfer_weights_surface` gives each garment vertex the
  barycentric blend of the body triangle under its closest point, accepted
  only within 30° of the garment normal (a BVH search filtered per
  triangle). An inner surface (its normal ray meets the body and then the
  garment again, like the inside of a thick sleeve) is gated with the
  flipped normal, so it takes the skin it covers; this is our addition. The
  rest is filled with a cotangent biharmonic solve over the garment
  (minimum of `xᵀ L M⁻¹ L x`, lumped area mass; a banded Cholesky in reverse
  Cuthill-McKee order factored once for all bones, or Jacobi-preconditioned
  conjugate gradient when the band would exceed 25 M entries), clamped to
  0..1, then the C0-continuous 4-influence limit. `mode: "strap"` instead
  blends the first and last bone of `bone_chain` by projection on the
  segment between their heads (rigfit `docs/reference.md`, "Contact, weights
  and visibility"). `clothing_stress` bends each joint that moves the
  garments (their own bones and the body bones under them) by ±45°, or plays
  up to 24 frames of a GLB clip (`glb_anim::sample_clip`: STEP, LINEAR with
  slerp, CUBICSPLINE; inverse bind matrices when present; `convert` picks
  Y-up to Z-up or none by how many joints land inside the body bounds), and
  counts garment vertices that newly enter the body, by the generalized
  winding number (`surface.rs`: signed solid angles, Van Oosterom and
  Strackee 1983, with the dipole far field of Barill et al. 2018), so open
  bodies work where `voxelize_solid` leaks, with max and p99 depth, and
  garment triangles that newly cross a body triangle (exact segment-triangle
  test in f64 with a scale-relative margin, BVH pair search), so a coarse
  edge cutting a finger fails with no vertex inside. Garments may declare
  `over` (lower layers; unknown names and cycles are errors); each is then
  also checked against every garment under it: a vertex is under when the
  closest point of the lower garment lies across its surface and is farther
  from the body, a test that does not depend on normal orientation.
  `garment_fit::fit_garments` pushes garments out of the body and lower
  layers (fitted first): vertices inside or closer than half the gap
  (0.15% of the body size, rigfit's `gap_ratio`) are pinned to the closest
  body point plus the gap, the rest take a screened-Laplacian smooth
  displacement that fades over 2% of the body size, coincident vertices are
  welded, and detection repeats up to 8 times. Rigid parts move by one
  translation of at most 6% of their size. A result with more crossing
  triangles than the input is discarded. This is a much simpler scheme than
  rigfit's ARAP with one-sided constraints; there is no self-collision. `hidden_faces` keeps a body face
  only when rays from four samples in a 35° cone all hit a garment within
  4% of the body size at rest and in every test pose; single-sided
  garments hide only from the side they face. The host's **Fit Clothing
  Weights** and **Hide Body Under Clothes** (`clothing_ops.py`, a Python
  mirror with `BVHTree`; the mask is a vertex group + Mask modifier, see-
  through materials are skipped) are compared with the binary by the host
  test.

---

## 6. Module 5 — Control rig (controls, IK/FK, twist, spline, kilt, picker)

- **Custom shapes & collections (host):** own primitives via `bmesh`
  (circles, cubes, spheres) in the `character1_cs` collection, theme colors
  (`THEME01`–`THEME20`), and Blender 4.2+ bone collections [D2, B4]. The
  core emits the collection layout and per-side color groups.
- **IK/FK & snap (data + host):** 2× Copy Transforms with complementary
  drivers (`v` and `1−v` on an `ik_fk` custom property), geometric
  `pole_angle` calibration around `pole_anchor`, topological `FK↔IK` snap
  with `view_layer.update()`, and `Smart IK Pole` [D1, D2].
- **Stretch & Soft IK (host):** `use_stretch` + clamp; Soft IK by
  driver/rational approximation (with a do-not-export warning) [D1, D2].
- **Secondary controllers (data + host):** **Twist** (exportable, 1–3+
  bones), **Bendy Bones** (not exportable), **Additive** (`rig_add`)
  [D1, D2].
- **Specialized systems (host-realized, core-derived layout):** **Spline
  IK**, **Kilt** (`Limit Distance` with legs), **Wings** (feathers + fold
  `ActionConstraint`), **Foot Roll** (`c_foot_roll_cursor`,
  break/overshoot/bank), **Fingers** (grasp, fist, rot-from-scale,
  auto-spread, IK-FK), **Extract Root Motion** (`c_pos` → `c_traj` →
  `c_root_master.x`) [D1, D2].
- **Picker/UI (host):** `VIEW_3D` panel with a JSON-configurable grid,
  control selection, collection toggles, dedicated camera [D2].

---

## 7. Module 6 — Remap / retarget

- **Flow:** validation (zero the target with Alt-G/Alt-R) → `Build Bones
  List` (heuristic + JSON presets Mixamo/Rokoko/XSens/UE5 + `Replace
  Namespace`) → `Auto-Scale` → `In Place` → `Redefine Rest Pose` (stored in
  custom prop `arpc_retarget_rest` without destroying the armature) →
  Retarget by **world delta** (`P_t = (P_s · R_s⁻¹) · R_t`) in topological
  order [D4]. Core: `auto_map`, `auto_scale`, `apply_retarget`.
- **IK & pole modes:** `Absolute`, `Relative: Target`, `Relative: Chain`,
  `IK World Space`, plus `Location` retarget for the face and
  `Interactive Tweaks` (Euler mode) [D4].
- **Multiple actions & root motion:** action batches, curve simplification
  (`Simplify Factor`), and root-motion transfer [D3, D4].
- **Motion from joint points (no AI):** `pose_points::solve` (CLI
  `pose-from-points`, MCP `pose_from_points`) reads 3D joint positions per
  frame (a pose tracker, optical mocap as CSV) and recovers bone rotations
  in closed form, parents first: the bone turns by the shortest arc that
  aims its main child at the target, then twists about that direction by
  `atan2(Σ a·(p⊥×q⊥), Σ p⊥·q⊥)` over the other targets (other children, or
  the grandchild that shows a knee or elbow bend); a straight rest limb
  uses its rest Z axis and the twist fades in with the bend, so it never
  flips. Then hemisphere continuity, an optional per-frame rate limit and a
  zero-phase exponential filter. The root gets a translation scaled by the
  ratio of rest to target segment lengths. `add_glb_animation` writes the
  result into a rig GLB as a clip (Z-up to Y-up, local rotations from the
  GLB's own rest nodes). The read-out follows the closed-form step of
  Ani4D (He, Vedaldi and Jiang, arXiv 2612.06393); its network is not part
  of this.

---

## 8. Module 7 — Facial rig

- **Modes:** **Bones**, **Shape Keys**, or **Mixed**, with toggleable
  features (`Eyebrows`, `Eyes`, `Ears`, `Nose`, `Lips`, `Tongue`, `Teeth`,
  `Chin`) [D1, D7]. Core: `facial::derive_facial_bones`,
  `facial_shape_keys`.
- **Structure:** `c_skull_01/02/03`, `c_jawbone.x`, eyes with `Damped Track`
  to `c_eye_target.x` + `Auto-eyelids` + `Blink Pose`, brows (soft/linear),
  eyelids aligned to the globe, lips (4 quadrants, roll, sticky, squishy,
  retain), `Muzzle` for animals [D1, D2].
- **Shape keys (Shape Keys / Mixed):** `blink_l/r`, `eye_look_up/down` (Eyes),
  `brow_raise/lower` (Eyebrows), `jaw_open`, `mouth_smile`, `mouth_pout` and the
  lip-sync vowels `viseme_aa/ih/ou/ee/oh` (Lips; VRM 1.0's aa/ih/ou/ee/oh),
  `chin_raise` (Chin), `tongue_out` (Tongue). The host creates them empty, to
  sculpt; lampiao's `lipsync` drives `jaw_open` + the visemes + blinks from a
  voice WAV and its English or Portuguese transcript, by these names.
- **Generated face keys (no AI, no sculpting):** `face::face_shapes_json` (CLI
  `face-shapes`, MCP `face_shapes`) casts depth rays at the head (`-Y` front)
  and reads the centre-line profile: nose tip, the crease under it, upper lip,
  lip line, lower lip, chin; above the nose, nose root and brow ridge. It
  follows the lip crease sideways to the mouth corners and measures everything
  in the face unit `F` (nose tip to chin height), so one set of numbers fits
  any head. From those landmarks it fills `jaw_open` (a turn about a hinge in
  front of the ears, lower lip and chin following, upper lip still), the five
  visemes, `mouth_smile`, `mouth_pout`, `chin_raise` and, with a brow ridge,
  `brow_raise/lower`, and places the jaw, lip, teeth, tongue and nose bones
  (`facial rig.json --face out.json`). It reports instead of guessing: no
  face → `found: false` and nothing generated; a fused lip line (common in
  AI-generated heads) → `mouth_closed`; blinks and eye looks are never
  generated (eyelids are not detected).
- **Prepare Face (host):** `blender/arp_host/face_ops.py` is a Python mirror
  of `src/face.rs` (the host never calls the binary; `face.rs` is the
  reference and the host test checks both agree). It cuts a closed mouth
  along the lip line, adds a mouth interior and teeth tagged in the
  `arpc_face_part` attribute (weighted to `head.x` / `jawbone.x` when those
  groups exist), fills only keys still equal to Basis unless told to
  overwrite, optionally places the facial bones, and stores its report on
  the object (`arpc_face_report`). It changes nothing below confidence 0.5
  (a weak or lopsided lip crease), refuses to cut a mesh that already has
  sculpted keys, and reports when the rig's jaw bone does not move the mesh.
  Fitted bones are remembered on the armature (`arpc_face_bones`) and
  re-applied by Match to Rig, which otherwise rebuilds the facial bones from
  the preset layout.
- **Shape Keys Tools (host):** guided `TRANSFORMS` driver creation and
  `Corrective Shape Keys` by relative bone angle [D1].

---

## 9. Module 8 — Export (FBX/glTF, Universal vs Humanoid, engines, ecosystem)

### 9.1 Observable behavior

Export runs from the host's Export tab or `File > Export`:

1. Select the armature (and optionally meshes).
2. Choose the **skeleton type**: **Universal** or **Humanoid**.
3. Choose the **engine/destination**: **Unity**, **Unreal Engine**,
   **Godot**, **lampiao (`lampiao_gltf`)**, or **Others**.
4. Adjust profile options.
5. Enable **Bake Animations** if animations are wanted.
6. Export.

| Type | Description | Use | Source |
|---|---|---|---|
| **Universal** | Exports the deform skeleton for any creature: bipeds, quadrupeds, spiders, centaurs | Non-human rigs, custom rigs, props | D3 |
| **Humanoid** | Humanoid template skeleton; includes face/metacarpal options and engine axes/names | Retarget, root motion in engines | D3 |

### 9.2 Export pipeline

The exporter never exports the control rig directly. It:

1. Validates the rig (`Check Rig` / `Fix Rig`).
2. Duplicates the armature and keeps only deform bones (and `cc_` custom bones).
3. Applies the template (**Universal** or **Humanoid**) and the **engine
   profile** (`unity`, `ue`, `godot`, `lampiao_gltf`).
4. Prepares meshes (modifiers, triangulation, 4-influence limit, shape keys).
5. Bakes animations (one key per frame) and transfers root motion when applicable.
6. Calls the native FBX or glTF/GLB exporter (host), or this crate's
   headless skeleton-GLB writer (`gltf::skeleton_glb`).
7. *(Optional, `lampiao_gltf` profile)*: fires the validation/handoff hook
   for `py/lampiao_blender.py` when configured, consuming the sidecar
   manifest. This crate now emits that manifest directly (`arpc.manifest`).

Reference host-side flow (Blender binding):

```text
check_rig -> duplicate armature (deform + cc_ bones only)
          -> apply Universal/Humanoid template + engine profile
          -> prepare meshes (<=4 influences, modifiers, shape keys)
          -> bake animations / transfer root motion (optional)
          -> native FBX/glTF exporter
          -> (lampiao) sidecar manifest + bridge hook
```

### 9.3 Standard engines (Unity, Unreal Engine, Godot)

- **Unity:** Humanoid (`HumanBodyBones`, T-pose) or Generic (root motion on
  the object), `Limit Total 4`, `Units x100` (FBX) or glTF [D3, E3, E4].
  Implemented renames: `unity_humanoid_name`.
- **Unreal Engine (UE4/UE5):** Mannequin naming (`pelvis`, `spine_01..05`,
  `clavicle_l`, `upperarm_l`, `lowerarm_l`, …), `Mannequin Axes`,
  `Add IK Bones` (`ik_foot_*`, `ik_hand_*`), `Units x100`,
  `Smoothing: EDGE`, `Dummy Mesh` [D3, E5]. Implemented: `ue_mannequin_name`.
- **Godot:** `SkeletonProfileHumanoid` (56 bones, T-pose, +Z forward, Y-up),
  `Godot Root Axes`, glTF/GLB preferred [D3, E1, E2].
  Implemented: `godot_humanoid_name`.

### 9.4 Native ecosystem profile (`lampiao_gltf`)

Because this crate lives in its **own repository**, integration with
lampiao happens exclusively through a glTF 2.0 artifact contract (`.glb` /
`.gltf` + JSON sidecar) via a dedicated profile. The retired name
`dumal_gltf` (DuMalEngine, discontinued) is accepted as a deprecated alias
and resolves to `lampiao_gltf` (`export_profiles::DEPRECATED_ALIASES`).

#### 9.4.1 Profile `lampiao_gltf` (`export_profiles::lampiao_gltf`)

Designed for direct consumption by the headless Rust renderer **lampiao**
(`src/anim.rs`) and optional integration with the **`py/lampiao_blender.py`**
bridge:

| Parameter | Default | Justification |
|---|---|---|
| Format | `GLB` | Single binary file for headless/agent pipelines |
| Orientation | `export_yup = true` | glTF 2.0 standard expected by the Rust loader |
| Skeleton | `Universal` or `Humanoid`, deform bones only | Minimal node tree for fast `src/anim.rs` evaluation |
| Influences per vertex | Max 4, strictly normalized weights | No skinning artifacts in the headless renderer |
| Animations | Bake 1 key/frame, `LINEAR` interpolation, `export_anim_slide_to_zero = true` | Deterministic frame-by-frame evaluation in `src/anim.rs` |
| Morph targets / shape keys | `export_morph = true`, `export_morph_normal = true` (when facial is on) | Facial expressions without Blender drivers |
| `py/lampiao_blender.py` integration | Optional hook (`lampiao_bridge_hook`) receiving the exported `.glb` path + light JSON manifest (actions, frame ranges, bounds) | Total decoupling: the addon imports no lampiao code; it calls a user-configured callback/CLI. This crate emits the manifest (`arpc.manifest`) itself |

### 9.5 FBX, glTF, Bake, Stretch, and Custom Bones (`cc_`)

- **FBX/glTF (host):** runtime property introspection
  (`get_rna_type().properties`) for Blender-version compatibility [B15, B16].
- **Bake (host):** 1 key/frame on deform bones; optional simplification
  (`Simplify Factor`).
- **Stretch (host):** modes `Fix Rig` (zero stretch), `No Parents` (flat
  hierarchy), and `Soft-Link` (stretch converted to translation, `scale=1`)
  [D3].
- **Custom bones:** `cc_` prefix or `cc`/`custom_bone` property, with
  automatic FK-control reparenting to the matching deform bone [D3]. The
  core preserves `cc_*` names through every profile rename.

---

## 10. Module 9 — Quick Rig

Converts an existing skeleton + skinned mesh into a full rig of this addon,
preserving weights and generating IK/FK [D5]:

- **Modes:** **Convert** (converts the skeleton and renames vertex groups),
  **Preserve** (keeps the base skeleton intact and adds a control rig on
  top), **Animation** (bakes existing animation), **Bind Only (Remap)** [D5].
- **Features:** limb detection, `Twist Scheme` (proximal at shoulder/hip,
  distal at wrist/ankle), `Weights Overrides`, `Orphan Bones` (with parent,
  constraints, and shape-key drivers), JSON presets (Mixamo, CC4, UE5
  Manny) [D5, O2]. Core: `quickrig::analyze`, `convert_name`.

---

## 11. Data model and inter-module contracts

### 11.1 Principles

1. Versioned `RigDef` JSON is the single source of truth (stored in host
   files and exportable).
2. Strict separation **Reference → Deform → Control**.
3. Deterministic, idempotent construction.
4. No copied ARP presets or assets.

### 11.2 `RigDef` (JSON, schema `arpc.rig` v1)

```json
{
  "schema": "arpc.rig",
  "version": 1,
  "name": "character1",
  "preset": "human",
  "forward": "-Y",
  "up": "Z",
  "unit_scale": 1.0,
  "bones": [
    { "name": "root_ref.x", "head": [0, 0, 0.95], "tail": [0, 0, 1.05],
      "parent": null, "limb": "spine" }
  ],
  "limbs": [
    { "name": "Spine", "kind": "spine", "enabled": true,
      "options": { "count": 3 } }
  ],
  "facial": { "enabled": true, "mode": "BONES",
              "features": ["Eyebrows", "Eyes", "Nose", "Lips", "Tongue", "Teeth", "Chin"] },
  "custom_bones": [],
  "bind": { "engine": "HEAT", "split_parts": true,
            "preserve_volume": false, "max_influences": 4 },
  "export_profiles": ["lampiao_gltf", "unity_humanoid",
                      "ue5_mannequin", "godot_humanoid"]
}
```

### 11.3 Ecosystem profiles (`ExportProfile` JSON, schema `arpc.export` v1)

```json
{
  "schema": "arpc.export",
  "version": 1,
  "name": "lampiao_gltf",
  "format": "GLB",
  "rig_type": "UNIVERSAL",
  "engine": "LAMPIAO",
  "settings": {
    "selected_only": false, "export_def_bones": true,
    "export_all_influences": false, "max_influences": 4,
    "export_yup": true, "bake_animations": true,
    "export_anim_slide_to_zero": true, "export_morph": true,
    "apply_modifiers": true, "lampiao_bridge_hook": false,
    "lampiao_bridge_script": ""
  }
}
```

```json
{
  "schema": "arpc.export",
  "version": 1,
  "name": "lampiao_gltf",
  "format": "GLB",
  "rig_type": "UNIVERSAL",
  "engine": "LAMPIAO",
  "settings": {
    "selected_only": false, "export_def_bones": true,
    "export_all_influences": false, "max_influences": 4,
    "export_yup": true, "bake_animations": true,
    "export_anim_slide_to_zero": true, "export_morph": true,
    "apply_modifiers": true, "lampiao_bridge_hook": false,
    "lampiao_bridge_script": ""
  }
}
```

---

## 12. Native host reuse vs writing from scratch

- **Reuse host-native:** armature/bone creation, bone collections (4.2+),
  constraints (`IK`, `SPLINE_IK`, `COPY_TRANSFORMS`, `COPY_ROTATION`,
  `CHILD_OF`, `LIMIT_DISTANCE`, `DAMPED_TRACK`, `ACTION`),
  `parent_set(ARMATURE_AUTO)`, `voxel_remesh`, BVH/KD queries, FBX and glTF
  mesh/animation exporters, picker UI, custom-shape objects.
- **Write from scratch (this crate):** plane-based roll, geometric
  `pole_anchor` calibration data, IK↔FK snap policy, Soft IK formulas,
  deterministic marker solver and voxel-centroid fingers, weight
  corrections, world-delta retarget engine, name mapping/conversion,
  export profiles and GLB skeleton/manifest writing, headless test suite.

---

## 13. Phased build plan

| Phase | Name | Scope | Exit criterion | Effort (pw) |
|---|---|---|---|---|
| **0** | Foundation | Standalone repo, naming, mathx, RigDef/JSON schemas, presets data, headless tests (`cargo test`) | Tests pass; CLI installs/builds | 2–3 |
| **1** | **Humanoid MVP** | Human preset; manual markers; Match derivation; deform rig; weight ops; IK/FK definitions; **`lampiao_gltf` skeleton export** + basic Unity/UE profiles | Rig derived, weighted, and a valid GLB skeleton + manifest produced in the ecosystem profile | 10–14 |
| **2** | Full human | Spine 1–64 parameterization, fingers, twist, foot roll, spline, kilt, wings/tail/ears, basic facial, shape keys | All D1 limbs implemented; basic picker (host) | 12–16 |
| **3** | Deterministic Smart | Marker projection, geometric solver, voxel centroid, symmetry, facial markers | 3 test characters; joint error < 2 cm | 8–10 |
| **4** | Advanced controls + facial | Soft IK, stretch, Twist/Bendy/Additive, foot-roll break, full facial, blink, full picker | D1/D2 control parity; snap < 1 mm | 10–14 |
| **5** | Remap + Quick Rig | Full retarget, presets, rest pose, 4 pole modes; Quick Rig Convert/Preserve | Mixamo/Rokoko/XSens retarget; Quick Rig on 3 skeletons | 8–10 |
| **6** | Export parity + polish | All presets (Unity, UE, Godot, `lampiao_gltf` + `py/lampiao_blender.py` hook), root motion, action manager, custom bones, check/fix | Parity checklist; import validated in every target engine | 6–8 |
| **7** | Parity and hardening | Edge cases, migrations, accessibility, docs, CI matrix | Stable 1.0 release | 4–6 |

**Estimated total:** 60–81 person-weeks. Current status: see
`docs/IMPLEMENTATION.md` (Rust core of Phases 0–1 complete, plus the Blender
host binding: reference creation, Match-to-Rig realization, IK/FK drivers,
custom shapes, picker, Smart snap/mirror, heat binding, and
lampiao/UE export — verified headlessly in Blender; Phase-2 systems
also land in this round: spine 1–64, Soft IK, Bendy Bones, Additive
controls, Spline IK, Kilt, foot-roll application, facial shape keys,
data-driven picker layouts, and bake/root-motion export).

---

## 14. Technical risks and how ARP works around them

Main mapped risks and mitigations: Bone Heat failures on separated /
non-watertight meshes (`Split Parts` + `Voxelized`), tiny scale
(`Scale Fix`), straight IK chains or inverted `pole_angle`
(pre-curvature + search calibration), candy wrapper (`Twist` + `Smooth
Twist`), export incompatibility of `Preserve Volume`/Bendy/Stretch
(`Fix Rig`, `No Parents`, `Soft-Link`), A↔T rest-pose divergence in
retarget (`Redefine Rest Pose`), and Blender API changes across versions
(runtime introspection + version matrix in hosts; the Rust core is
version-independent by construction).

---

## 15. Acceptance test checklist by phase

Headless harness: `cargo test` (unit + `tests/integration.rs`), plus CLI
smoke tests (`preset` → `validate` → `solve` → `export-skeleton` → parse
GLB). All fixtures are procedural and generated in-code.

### Ecosystem highlights (Phases 1 and 6)

| ID | Test | Criterion |
|---|---|---|
| **T-01-12** | `lampiao_gltf` export (MVP) | Produces a valid `.glb`, Y-up, ≤ 4 influences, `LINEAR` animation evaluated from frame 0 by lampiao (`src/anim.rs`) via the manifest |
| **T-06-12** | `lampiao_gltf` + bridge | Produces `.glb` + JSON manifest and correctly feeds the configurable hook for `py/lampiao_blender.py` with no import coupling |

*(All other T-00-1 … T-07-7 tests from v1.0 remain mandatory and map onto
the Rust unit/integration suites in §13's phases.)*

---

## 16. Licensing

- **Standalone repository license:** **`PolyForm-Noncommercial-1.0.0`** (<https://polyformproject.org/licenses/noncommercial/1.0.0>), with
  `SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0` headers in every source file.
  (Chosen for compatibility with Blender-facing hosts; the Rust core itself
  has no dependencies.)
- **Repository-isolation advantage:**
  - No licensing friction with the private Rust **lampiao** repository:
    communication is exclusively via `.glb`/`.gltf` files and JSON
    manifests — no GPL code linked into, or copied into, the Rust binary.
- **Clean-room:** no copied code, assets, custom shapes, icons, texts, or
  presets from Auto-Rig Pro; no AI; no proprietary dependencies.

---

## 17. Experimental validation plan

Experiments **E-01…E-13** (bone inventory per preset, marker solver, Heat
vs Voxel, pole angle, snap precision, rest pose in retarget, engine
imports, performance, facial, Quick Rig, bendy/spline in export, asymmetry,
action slots) remain the guide for converting **[NC]** items into
**[D]/[O]** by observing public behavior only.

---

## 18. Unconfirmed items and conclusion

The **standalone GPL-3.0-or-later Rust core** with the
**`lampiao_gltf`** export profile keeps the rig logic clean, modular, and
reusable from any host, while offering first-class integration with
**lampiao** — without coupling rig development to its Rust render core. Deliberate deviations, all marked [I] above:
`c_arm_twist_offset` modeled as a deform bone; Dog/Horse/Bird template names
inferred; headless GLB exports carry skeletons (hosts add mesh/animation
channels).

---

## Appendix A — Traceability matrix (module → sources)

| Module | Main sources | Secondary |
|---|---|---|
| 1. Presets | D1, D2, O1, O2 | D7 |
| 2. Smart | D1, D6, D7 | O1 |
| 3. Auto-rig | D1, D2, D7 | O1 |
| 4. Skinning | D1, D6, D7 | B11 |
| 5. Control rig | D1, D2, D7 | B5–B9, O1, O3 |
| 6. Remap | D4, D7 | O3 |
| 7. Facial | D1, D2, D7 | O1 |
| 8. Export (`lampiao_gltf`, engines) | D3, B15, B16, E1–E5 | D7, internal contract |
| 9. Quick Rig | D5, O2 | D7 |

## Appendix B — Glossary

- **Reference bone:** guide bone, non-deforming, used to align the rig.
- **Deform bone:** bone receiving vertex groups and deforming the mesh.
- **Control bone:** selectable bone (`c_`) used for animation.
- **`lampiao_gltf`:** glTF/GLB export profile optimized for lampiao
  (`src/anim.rs`), with an optional hook to `py/lampiao_blender.py`.


## Hair chains in the standalone CLI

`detect-springs bones.json` reports the immediate parent in `anchor_parent` and an ordered `hair_flex` envelope parallel to `bones` for hair chains. The envelope is empty for other categories. The first coefficient is zero and a one-joint chain remains pinned. A smooth cubic curve increases to 1 at the tip, or 0.36 on short front/fringe chains. The envelope describes relative motion for a host integrator. It does not alter vertex weights.

The parts classifier and secondary-chain detector use the same hair vocabulary, including Portuguese names such as `Cabelo`, `Trança`, `Franja` and `Mecha`. <!-- pt-ok: rig labels --> Children of a different secondary category begin their own chains. Hosts should preserve authored keys, integrate in local space and reset state at cuts.

### Generating deform bones from hair guides

Run `arp-clone generate-hair-bones guides.json --out bindings.json` or call the MCP tool `generate_hair_bones` with the same fields.

```json
{
  "anchor_parent": "Head",
  "guides": [{
    "path": [[0,1.8,0], [0,1.95,0.08], [0,1.83,0.18]],
    "segments": 3,
    "fringe": true,
    "samples": [0, 0.25, 0.5, 0.75, 1]
  }],
  "predictions": []
}
```

Provide 1–64 root-to-tip curves in a common rest space. Each path has 2–512 points with three finite coordinates. The CLI also accepts decoded `chains` in place of `guides`. Choose 2–8 segments per guide. Omit `samples` to bind each retained point by arc length. Otherwise each fraction represents the root-to-tip position of a vertex or cross section.

Optional predictions must already use the guide coordinate system. Only the nearest compatible curve influences the interior. The root and tip are fixed. The displacement is capped at 24% of a segment. Each entry in `bindings` reports the prediction index or null, plus tuples [joint A, weight A, joint B, weight B]. Indices refer to the returned `bones` array. The host maps them to its skin, computes inverse binds and validates the resulting asset.
