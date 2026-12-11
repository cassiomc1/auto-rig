# Implementation status and traceability

**Language:** Rust (std-only, edition 2021). **License:** PolyForm-Noncommercial-1.0.0.
**Spec:** `docs/SPEC.md` (English, adapted from the clean-room specification;
implementation language changed from Python/Blender-addon to a Rust core with
host bindings — see SPEC §1.1).

## Module traceability

| SPEC module | Rust file(s) | Status |
|---|---|---|
| 0. Conventions / sources | `docs/SPEC.md` §0 | Documented |
| 1. Architecture | `src/lib.rs`, this file | Rust crate + CLI (`arp-clone`); hosts realize bones/constraints |
| 2. Rig types & presets | `src/presets.rs`, `src/naming.rs`, `src/skeleton.rs` (collections) | **Implemented.** Human full; Dog/Horse shared quadruped template with four-leg IK/FK (bend-side poles, Soft IK, `fk_ik_sources`); Bird template; Empty. Bone naming, collections (Main/Secondary/Deform/Reference + color_l/r/x), roll helpers |
| 3. Smart markers | `src/smart.rs`, `src/skeletonize.rs`, `blender/arp_host/anim_library.py` | **Implemented.** Marker model + JSON, ray–triangle surface projection, thickness estimation → joint centers, mirror markers, geometric body solver with template fallback, voxel-centroid finger detection + joint slicing, zero-marker `auto_detect_human_joints`, universal creature classifier (`classify_creature`; heading-invariant four-paw quadruped detection), zero-marker Dog/Horse fitting (`src/quadruped.rs`, `fit_quadruped`), 1D medial-axis curve-skeleton (`extract_curve_skeleton`), auto A/T-Pose normalization (`normalize_to_a_pose`), and headless 1-click auto-rig (`one_click_auto_rig`) |
| 4. Auto-rig (Match to Rig) | `src/skeleton.rs`, `blender/arp_host/build.py` | **Implemented.** Deform skeleton with `_stretch`/`_twist` and twist-offset bones, control list (IK/FK arms/legs, poles, foot-roll cursor, finger/spine-bend secondaries for Human; FK chains for other presets), IK definitions, geometric pole anchors. The Blender binding realizes bones/collections/constraints/drivers/custom shapes from the Rust `arpc.skeleton` JSON (idempotent re-match verified headlessly, Blender 4.2–5.x compatible) |
| 5. Skinning | `src/skin.rs`, `blender/arp_host/skin_ops.py` | **Implemented.** `clean`, `limit_total`, $C^0$-continuous `limit_total_continuous` (max 4), `normalize`, duplicate merging, twist-chain smoothing (mass-preserving), `rigidify`, `detect_and_rigidify_prop` / `rigidify_hand_prop` (100% rigid handheld weapon/prop weights), nearest-neighbor voxel transfer, and surface-edge Dijkstra `bind_geodesic` (top-K normalized weights, explicit unweighted-component reporting; Rust/CLI/MCP only). Weight cleanup rejects invalid/nonpositive influences and handles very small/large totals safely. The Blender binding runs UV-seam-welded NumPy Capsule-Diffusion + heat binding with stale Armature/vertex-group cleanup and `clean` → `limit` → `normalize` finalization. Clothing (`src/clothing.rs`, `src/surface.rs`, `blender/arp_host/clothing_ops.py`): garment weights from the body surface under each vertex with a 30° normal gate and a biharmonic fill (or a two-bone strap blend), a stress-pose and GLB-clip penetration test by generalized winding number with exact triangle crossings, p99 depth and garment layers, a push-out of garments sunk into the body (`src/garment_fit.rs`, Rust/CLI/MCP only), and body faces hidden under clothes (ray samples at rest and in test poses); the host buttons **Fit Clothing Weights** (with a Strap Bones option) and **Hide Body Under Clothes** are a Python mirror checked against the binary; layers, clip poses, crossings and the push-out are Rust/CLI/MCP only |
| 6. Control rig & kinematics | `src/skeleton.rs`, `src/kinematics.rs`, `src/mathx.rs`, `blender/arp_host/build.py`, `ui.py` | **Implemented.** Control-bone layout, analytic 2-bone IK, single-chain fixed-root FABRIK (Rust/CLI/MCP only; no angular limits), Soft IK, `solve_foot_locking` (anti-foot-sliding IK grounding + quintic blend-out, disabled when blend frames = 0), rotation/scale-preserving key simplification, `simulate_spring_chain` (Verlet/XPBD secondary bone physics) and `src/spring.rs` `simulate_spring_chain_ext` (sphere/capsule colliders resolved on the bone-length sphere, animated rest offsets, pre-roll, loop seam blend; Blender `accessory_ops.bake_spring` + Spring Bones panel bake into a new action), pole-anchor geometry, roll from bend plane. The Blender binding realizes IK constraints, Copy-Transforms IK/FK switch drivers, custom shapes, bone colors, live Soft IK + stretch drivers, Bendy Bones, additive controls, Spline IK curves, kilt bones, foot roll, breast controls, wing fold, and data-driven picker |
| 7. Remap / retarget | `src/remap.rs` | **Implemented.** Auto-mapping (exact + synonym heuristics, per-side, automatic namespace stripping for Mixamo/CC4/Bip01/`Armature\|`), `replace_namespace`, built-in named presets (`mixamo`, `rokoko`, `xsens`, `ue5_mannequin`, `unity_humanoid`, `cc4`), pole modes, auto-scale factor, world-delta retarget `P_t = (P_s · R_s⁻¹) · R_t`, batch apply in topological order. Live pose evaluation/baking is realized in `blender/arp_host/build.py`. `src/pose_points.rs` turns joint points per frame (trackers, mocap) into bone rotations in closed form (swing to the main child, twist from the others), smoothed, and writes them into a rig GLB as a clip (`pose-from-points`, MCP `pose_from_points`) |
| 8. Facial rig | `src/facial.rs` (+ facial refs in `presets.rs`), `src/face.rs`, `blender/arp_host/build.py`, `blender/arp_host/face_ops.py` | **Implemented.** Bones/ShapeKeys/Mixed modes, per-feature toggles, skull blocks, jaw, eyes/eyelids, brows, lips, tongue, teeth, nose, ears; shape-key naming incl. blink/jaw-open, auto-eyelids, lip roll/sticky/squishy, muzzle emphasis, and corrective keys in the Blender binding. Face landmarks from depth rays and generated `jaw_open`/viseme/smile/pout/chin/brow keys + fitted facial bones (`face-shapes`, MCP `face_shapes`); the host's **Prepare Face** is a Python mirror of `face.rs` that also opens a fused mouth (interior + teeth) — keep the two in step (the host test compares them) |
| 9. Export | `src/export_profiles.rs`, `src/gltf.rs`, `blender/arp_host/export_ops.py` | **Implemented.** 8 profiles (the retired `dumal_gltf` resolves to `lampiao_gltf`): `lampiao_gltf`, `unity_humanoid`, `ue5_mannequin`, `godot_humanoid`, `vrm_humanoid`, `mixamo`, `universal`, `unreal_psk` (ActorX PSK/PSA writer + reader in `src/psk.rs`, Blender writer in `psk_io.py`, layout from Epic's BSD ActorX exporter); engine bone renaming; GLB skeleton writer + pure-Rust structural GLB validator (`validate_glb_bytes` with `GlbValidationMode`, including bufferView/accessor bounds); GLB clip contract, loop-seam repair and frame-0 yaw zeroing in `src/glb_anim.rs` (CLI `validate-glb --clips`, `repair-loop`, `rezero-yaw`; MCP `validate_glb`, `repair_loop`, `rezero_yaw`); ecosystem sidecar manifest (actions, bounds, joints, max influences) + optional `lampiao_bridge_script` hook. The Blender binding exports skinned meshes with stale control F-curve pruning, `FIX_RIG`/`NO_PARENTS`/`SOFT_LINK` stretch modes, `EDGE` smoothing + optional UE5 IK bones, and `LINEAR` interpolation enforcement for `lampiao_gltf` |
| 10. Quick Rig | `src/quickrig.rs`, `blender/arp_host/build.py` | **Implemented.** UE/Mixamo/generic name conversion to addon deform names, limb detection, orphan reporting, twist scheme, plus live Convert & Preserve operators in the Blender binding |
| 11. Data model | `src/rigdef.rs`, `src/export_profiles.rs`, `src/json.rs` | **Implemented.** `arpc.rig` v1 and `arpc.export` v1 JSON schemas exactly as SPEC §11, round-trip tested; RigDef validates hierarchy cycles, positive finite scale, and exact schema version; `arpc.manifest` sidecar defined in `src/gltf.rs` |
| — Pure-Rust Rig Auditor | `src/audit.rs`, `scripts/evaluate_rig_perfection.py` | **Implemented.** `audit_rig` scores rigs `0–100` across `G1_rigdef_integrity`, `G2_skeleton_derivation`, `G3_finite_rolls`, `G4_lr_symmetry`, `G5_multi_engine_glb_export`, optional `G6_skin_weights_quality`, and evidence-driven SkinTokens-style gates `G7_skin_active_support`, `G8_bone_containment`, `G9_deformation_smoothness`, `G10_reference_chamfer` (`src/skin_metrics.rs`, MCP `evaluate_skinning`), with actionable recommendations (CLI `arp-clone audit` & MCP `audit_rig`) |
| — Animation Auditor | `src/audit.rs` | **Implemented (Rust/CLI/MCP).** Sampled-channel validation, quaternion norm/sign checks, sign-invariant loop endpoints, and linear/angular velocity seams. Diagnostic only on sampled JSON channels; GLB clips are repaired separately by `repair_loop` / `rezero_yaw` (`src/glb_anim.rs`). No automatic Blender integration. |
| — Procedural Animation Library | `blender/arp_host/anim_library.py` | **Implemented.** 11 built-in procedural animations (`idle`, `walk`, `wave`, `jump`, `crouch`, `hero_aim`, `wing_flap`, `wing_glide`, `wing_fold`, `wing_unfold`, `wing_hover`), motion-craft knobs `anticipation`, `overshoot` and `follow_through` (0..1; 0 keys exactly the plain preset, checked keyframe by keyframe against the previous code), `chain_animations` multi-stage timeline builder, and zero-marker `one_click_auto_rig` pipeline (verified up to 30s / 900 frames) |
| — Universal MCP Server | `src/mcp.rs`, `docs/MCP.md`, `mcp.json` | **Implemented.** Zero-dependency JSON-RPC 2.0 stdio MCP server (`arp-clone mcp`) exposing **42 tools**, **20 resources**, and **3 prompts** for any MCP-compatible agent (plus headless Blender 1-click & pipeline bridges) |
| 12. Native vs from-scratch | this table | Native/host: Blender bones, collections, constraints, drivers, heat/diffusion skinning, FBX/glTF mesh export, UI. Rust core: naming, roll/pole geometry, Smart solver, finger voxels, creature classification, medial-axis skeletonization, pose normalization, kinematics/physics, weight ops, retarget matrices, name mapping, profiles, GLB skeleton/validator, rig auditor, MCP server |
| 13. Phases | below | Phases 0–7 implemented and verified across Rust CI + headless Blender 4.5/5.x |
| 14. Risks | `docs/SPEC.md` §14 | Carried over; mitigations living in this crate are marked Implemented above |
| 15. Acceptance tests | `cargo test` (**232 tests**: 213 unit + 19 integration, incl. `tests/quadruped.rs` on procedural dog/horse meshes) + `tests/test_blender_host.py` (141 checks) + `tests/test_spring_bake.py` (16 checks) + `tests/test_blocky_accessory.py` (16 checks) + `tests/test_quadruped_host.py` (118 checks) | Full end-to-end Rust pipeline, MCP stdio test, headless Blender host suite, and `ohmyrust` strict lint guardrails (`clippy.toml` + `Cargo.toml [lints]`) |

## Phase status (SPEC §13, adapted to the Rust core)

| Phase | Scope | Status |
|---|---|---|
| 0. Foundation | Naming, math, RigDef/JSON schemas, presets data, headless test harness | **Done** (`cargo test`, CLI) |
| 1. Humanoid MVP | Human preset, manual markers, Match derivation, IK/FK layout, weight ops, `lampiao_gltf` skeleton export, basic Unity/UE profiles | **Done** — Rust core + Blender binding MVP, verified by `cargo test` and `blender --background --python tests/test_blender_host.py` (141 checks) |
| 2. Full human | Spine 1–64 parameterization, fingers, twist, foot roll, spline/kilt/wings/tail/ears limbs, basic facial | **Done** — spine 1–64, fingers, twist, foot roll, spline/kilt/wings/tail/ears, and facial derivation realized in both Rust core and `blender/arp_host` |
| 3. Deterministic Smart | Projection, geometric solver, voxel fingers, symmetry, zero-marker detection, medial-axis skeletonization, auto A/T-Pose | **Done** — deterministic Smart solver, zero-marker detector, creature classifier, curve-skeleton extractor, pose normalizer, and Blender Smart/1-click operators |
| 4. Advanced controls + facial | Soft IK, stretch, Twist/Bendy/Additive, foot-roll break, foot-locking, spring bones, full facial, picker | **Done** — live Soft IK + stretch drivers, Bendy/Additive/Spline/Kilt, foot-locking & XPBD spring chains, facial shape keys/blink/auto-eyelids/correctives, and data-driven picker |
| 5. Remap + Quick Rig | Full retarget, presets, rest pose, pole modes; Quick Rig Convert/Preserve | **Done** — 6 built-in remap presets + namespace stripping + world-delta retarget + live Blender Remap bake and Quick Rig Convert/Preserve |
| 6. Export parity + polish | All 8 engine profiles (`lampiao_gltf`, Unity, UE5, Godot, VRM 1.0, Mixamo, Universal, Unreal PSK/PSA), root motion, action manager, custom bones, check/fix, prop rigidify | **Done** — all 8 profiles, GLB validator, prop rigidify, root-motion baking, Check/Fix Rig, and 30s multi-stage animation export verified |
| 7. Hardening | Edge cases, Blender 4.2–5.x API compat, `ohmyrust` strict lints (`clippy.toml` + `[lints]`), docs, CI matrix | **Done** — CI runs `cargo fmt --check`, `clippy --all-targets -- -D warnings`, Rust tests (currently 160), and the three headless Blender 4.5 suites (with `--python-exit-code 1`). Local Blender 5.3 regression: 104 + 16 + 16 checks passed; engine/visual QA remains external |

## Headless extensions beyond the source spec

`audit_animation_json`, `solve_fabrik` / `solve_fabrik_json`, and
`bind_geodesic` / `bind_geodesic_json` are independent Rust extensions, not
additional claims about Auto-Rig Pro behavior. Their CLI/MCP contracts,
defaults, examples, and failure semantics are documented in
[MCP §5](MCP.md#5-headless-geometry-and-animation-tools).

Animation auditing reports issues without repair; GLB clip repairs live in
`src/glb_anim.rs` and only rewrite `LINEAR`/`STEP` float samples in the BIN
chunk (`CUBICSPLINE` channels are reported and left alone; quantized or sparse accessors are refused with an error). FABRIK solves one fixed-root
chain without joint limits or multiple effectors. Geodesic binding follows a
supplied surface graph, not a volumetric grid, and leaves unseeded components
unweighted. None is automatically invoked by the Blender binding; real-asset
quality validation remains separate from algorithm and transport tests.

`skin_metrics.rs` re-implements the evaluation metrics described in the
SkinTokens paper (arXiv 2602.04805, CC BY 4.0) and RigNet from their prose:
active support at weight 0.1, voxel bone containment, deformation stretch, and
J2J/J2B/B2B Chamfer distances. No SkinTokens code or model is used. The gate
thresholds (`MetricThresholds`) are conservative defaults, not calibrated on a
dataset; containment needs a watertight mesh at the chosen voxel resolution.

`psk.rs` / `psk_io.py` follow the chunk layout of Epic's BSD-3-Clause ActorX
reference exporter (`Vertebrate.h`). The orientation convention (root plain,
children conjugated, in right-hand terms) and the 0,2,1 face order are derived
from its 3ds Max code under the assumption that Max quaternions use the
left-handed rotation sense; another permissive exporter (UEViewer, MIT)
mirrors all bones uniformly from Unreal's space instead, so the convention is
**unverified until a file is imported into Unreal**. The files round-trip
through the Rust reader and the headless Blender suite, which only proves
internal consistency.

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
