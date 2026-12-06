# Implementation status and traceability

**Language:** Rust (std-only, edition 2021). **License:** GPL-3.0-or-later.
**Spec:** `docs/SPEC.md` (English, adapted from the clean-room specification;
implementation language changed from Python/Blender-addon to a Rust core with
host bindings — see SPEC §1.1).

## Module traceability

| SPEC module | Rust file(s) | Status |
|---|---|---|
| 0. Conventions / sources | `docs/SPEC.md` §0 | Documented |
| 1. Architecture | `src/lib.rs`, this file | Rust crate + CLI (`arp-clone`); hosts realize bones/constraints |
| 2. Rig types & presets | `src/presets.rs`, `src/naming.rs`, `src/skeleton.rs` (collections) | **Implemented.** Human full; Dog/Horse shared quadruped template; Bird template; Empty. Bone naming, collections (Main/Secondary/Deform/Reference + color_l/r/x), roll helpers |
| 3. Smart markers | `src/smart.rs` | **Implemented (core).** Marker model + JSON, ray–triangle surface projection, thickness estimation → joint centers, mirror markers, geometric body solver with template fallback, voxel-centroid finger detection + joint slicing. Interactive click placement is host-side |
| 4. Auto-rig (Match to Rig) | `src/skeleton.rs`, `blender/arp_host/build.py` | **Implemented.** Deform skeleton with `_stretch`/`_twist` and twist-offset bones, control list (IK/FK arms/legs, poles, foot-roll cursor, finger/spine-bend secondaries for Human; FK chains for other presets), IK definitions, geometric pole anchors. The Blender binding realizes bones/collections/constraints/drivers/custom shapes from the Rust `arpc.skeleton` JSON (idempotent re-match verified headlessly) |
| 5. Skinning | `src/skin.rs`, `blender/arp_host/skin_ops.py` | **Implemented.** clean, limit_total (max 4), normalize, duplicate merging, twist-chain smoothing (mass-preserving), rigidify (eyes/teeth), nearest-neighbor transfer = voxel-bind transfer core. The binding runs Blender bone heat (`ARMATURE_AUTO`) and the same clean→limit→normalize finalization; verified on a metaball character (all deform groups weighted, ≤4 influences) |
| 6. Control rig | `src/skeleton.rs`, `src/mathx.rs`, `blender/arp_host/build.py`, `ui.py` | **Implemented.** Control-bone layout, IK chain/target/pole definitions, pole-anchor geometry, roll from bend plane. The binding realizes IK constraints (geometric pole-angle calibration), Copy-Transforms IK/FK blending with `arp_ik_fk` switch drivers (FK and IK both verified to move the deform hand), custom shapes, bone colors, XYZ-Euler control convention, Soft IK target adjustment (Rust `kinematics` math, ported in the binding, verified numerically), Bendy Bones segment application, additive controls (LOCAL-space ADD/AFTER copy on top of FK chains, verified to bend the deform spine), Spline IK curve objects with constraints (bird neck verified), kilt bones with Limit Distance (verified), foot-roll application (verified), and a data-driven picker (Rust-derived groups + user JSON override, verified). Live driver Soft IK (soft empties + mch bones + drivers, verified) plus stretch drivers on IK chain bones |
| 7. Remap / retarget | `src/remap.rs` | **Implemented.** Auto-mapping (exact + synonym heuristics, per-side, automatic namespace stripping for Mixamo/CC4/Bip01/`Armature\|`), `replace_namespace`, built-in named presets (`mixamo`, `rokoko`, `xsens`, `ue5_mannequin`, `unity_humanoid`, `cc4`), pole modes, auto-scale factor, world-delta retarget `P_t = (P_s · R_s⁻¹) · R_t`, batch apply in topological order. Pose evaluation/baking against a live rig is host-side |
| 8. Facial rig | `src/facial.rs` (+ facial refs in `presets.rs`) | **Implemented (derivation).** Bones/ShapeKeys/Mixed modes, per-feature toggles, skull blocks, jaw, eyes/eyelids, brows, lips, tongue, teeth, nose, ears; shape-key naming incl. blink/jaw-open. Drivers and corrective keys are host-side |
| 9. Export | `src/export_profiles.rs`, `src/gltf.rs`, `blender/arp_host/export_ops.py` | **Implemented.** Profiles `dumal_gltf`, `lampiao_gltf`, `unity_humanoid`, `ue5_mannequin`, `godot_humanoid`, `universal`; engine bone renaming; GLB skeleton writer + pure-Rust structural GLB validator (`validate_glb_bytes`); ecosystem sidecar manifest (actions, bounds, joints, max influences) + optional `lampiao_bridge_script` hook. The Blender binding exports skinned meshes with stale control F-curve pruning, `FIX_RIG`/`NO_PARENTS`/`SOFT_LINK` stretch modes, `EDGE` smoothing + optional UE5 IK bones, `export_anim_slide_to_zero`/`export_morph`/`export_extras` for `lampiao_gltf`/`dumal_gltf` |
| 10. Quick Rig | `src/quickrig.rs` | **Implemented (detection/conversion).** UE/Mixamo/generic name conversion to addon deform names, limb detection, orphan reporting, twist scheme. Applying conversion to a live skeleton (vertex-group renames, control-rig build) is host-side |
| 11. Data model | `src/rigdef.rs`, `src/export_profiles.rs`, `src/json.rs` | **Implemented.** `arpc.rig` v1 and `arpc.export` v1 JSON schemas exactly as SPEC §11, round-trip tested; `arpc.manifest` sidecar defined in `src/gltf.rs` |
| — Universal MCP Server | `src/mcp.rs`, `docs/MCP.md`, `mcp.json` | **Implemented.** Zero-dependency JSON-RPC 2.0 stdio MCP server (`arp-clone mcp`) exposing 15 tools, 18 resources, and 3 prompts for any MCP-compatible agent (plus optional headless Blender bridge) |
| 12. Native vs from-scratch | this table | Native/host: Blender bones, collections, constraints, drivers, heat/voxel ops, FBX/glTF mesh export, UI. Rust core: naming, roll/pole geometry, Smart solver, finger voxels, weight ops, retarget matrices, name mapping, profiles, GLB skeleton |
| 13. Phases | below | Phases 0–1 equivalents implemented in the Rust core; host binding is the next phase |
| 14. Risks | `docs/SPEC.md` §14 | Carried over; mitigations living in this crate are marked Implemented above |
| 15. Acceptance tests | `cargo test` (56 tests) + CLI smoke tests | Unit tests per module plus `tests/integration.rs` end-to-end: preset → Smart solve → derivation → skin ops → remap → `dumal_gltf`/`lampiao_gltf` GLB+manifest validity |

## Phase status (SPEC §13, adapted to the Rust core)

| Phase | Scope | Status |
|---|---|---|
| 0. Foundation | Naming, math, RigDef/JSON schemas, presets data, headless test harness | **Done** (`cargo test`, CLI) |
| 1. Humanoid MVP | Human preset, manual markers, Match derivation, IK/FK layout, weight ops, `dumal_gltf` + `lampiao_gltf` skeleton export, basic Unity/UE profiles | **Done** — Rust core + Blender binding MVP, verified by `cargo test` and `blender --background --python tests/test_blender_host.py` (92 checks) |
| 2. Full human | Spine 1–64 parameterization, fingers, twist, foot roll, spline/kilt/wings/tail/ears limbs, basic facial | Partially: fingers/twist/foot-roll cursor/wings/tail/ears/bird-neck templates and facial derivation exist; spine count options and spline/kilt constraint systems are host-binding work |
| 3. Deterministic Smart | Projection, geometric solver, voxel fingers, symmetry, facial markers | **Core done** (projection, solver, fingers, mirror); interactive placement is host UI |
| 4. Advanced controls + facial | Soft IK, stretch, Twist/Bendy/Additive, foot-roll break, full facial, picker | Facial derivation done; constraint/driver systems are host-binding work |
| 5. Remap + Quick Rig | Full retarget, presets, rest pose, pole modes; Quick Rig Convert/Preserve | Core done (auto-map, delta retarget, pole modes, detection/conversion); live-rig application is host-side |
| 6. Export parity + polish | All engine presets, root motion, action manager, custom bones, check/fix | Profiles + skeleton GLB done; mesh/animation channels via host exporter; `cc_*` custom bones pass through renaming |
| 7. Hardening | Edge cases, migrations, docs, CI matrix | Docs done; CI = `cargo test` + clippy (clean) |

## Host-binding contract (implemented in `blender/arp_host`)

The Blender binding consumes only the public types, via JSON data files
generated by `arp-clone gen-data blender/arp_host/data`:

- `RigDef` (JSON `arpc.rig`) — reference bones to create/edit.
- `skeleton::derive_deform_bones`, `derive_control_bones`, `derive_ik_defs`,
  `bone_collections`, `pole_anchor` — bones, collections, and IK wiring to
  realize as Blender bones/constraints/drivers/custom shapes.
- `skin::*` — post-bind weight cleanup/limit/smoothing/transfer steps.
- `facial::derive_facial_bones`, `facial_shape_keys` — facial realization.
- `remap::*`, `quickrig::*` — mapping/conversion decisions.
- `export_profiles::*` + `gltf::*` — profile settings for Blender's glTF/FBX
  exporters and the skeleton/manifest artifacts validated here.

Remaining polish/external validation: numeric root-motion parity
inside the real engines, E-07 engine-import runs (artifacts pass the
in-repo `scripts/validate_glb.py` structural validator), and E-08
large-mesh profiling beyond the included benchmark harness. CI workflow
(`.github/workflows/ci.yml`) and `scripts/package_extension.sh` are in
place and the extension zip builds successfully.

Known deliberate deviations from the source spec, also noted in SPEC §18:

- `c_arm_twist_offset` is modeled as a deform bone (the spec's own tables
  list it as both deform and control).
- Dog/Horse/Bird template bone names are inferred [I], unconfirmed [NC]
  upstream; they are data in `presets.rs` and easy to adjust.
- GLB skeleton node rotations are rest-frame local transforms; mesh skins
  and animation channels come from the host exporter.
