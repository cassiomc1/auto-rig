<p align="center">
  <img src="docs/hero.gif" alt="Auto-Rig — Pure Rust Core • Blender • MCP" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/rust-std--only%20(0%20deps)-f97316?style=flat-square" alt="Rust std-only">
  <img src="https://img.shields.io/badge/blender-4.2%20%E2%80%93%205.x-38bdf8?style=flat-square" alt="Blender 4.2 - 5.x">
  <img src="https://img.shields.io/badge/MCP-32%20tools%20%C2%B7%2020%20resources-0ea5e9?style=flat-square" alt="Universal MCP Server">
  <img src="https://img.shields.io/badge/tests-160%20Rust%20%2B%20136%20Blender-22c55e?style=flat-square" alt="Tests">
  <a href="https://polyformproject.org/licenses/noncommercial/1.0.0"><img src="https://img.shields.io/badge/license-PolyForm--Noncommercial--1.0.0-6366f1?style=flat-square" alt="PolyForm Noncommercial 1.0.0"></a>
</p>

# Auto-Rig Clone — clean-room ARP-compatible rig core in Rust

A standalone, open-source **Rust crate + CLI** that re-implements the public
behavior of Auto-Rig Pro (Lucky3D) from official documentation, changelogs,
third-party published bone lists, and Blender/Unity/Unreal/Godot API docs.

- **100% Rust, std-only** — zero external crates; builds and tests offline.
- **No AI** — "Smart" placement is deterministic geometry only.
- **No proprietary binaries, assets, presets, icons, or text copied** from the
  original addon.
- **License:** [PolyForm-Noncommercial-1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) (see [`LICENSE`](LICENSE)).
- **Standalone repository** — decoupled from lampiao (Rust); integration happens only through `.glb` artifacts and JSON manifests.
- **Native ecosystem export profile:** `lampiao_gltf` (lampiao headless
  renderer, the default), plus Unity, Unreal Engine,
  Godot, VRM 1.0 (`vrm_humanoid`), Mixamo (`mixamo`), Unreal PSK/PSA
  (`unreal_psk`), and Universal profiles. The retired `dumal_gltf` name
  (DuMalEngine is discontinued) still resolves, to `lampiao_gltf`.
- **Everything is in English:** code, CLI, docs, and tests.

> Clean-room note: this project was specified from public documentation only.
> No binary reverse engineering, no reading of the original addon's source
> code, and no copying of its `.blend` files took place.

## Repository layout

```text
Cargo.toml                  package definition (lib + bin, no dependencies, strict [lints])
clippy.toml                 BeautifulRust / ohmyrust clippy rules (zero raw bool params)
src/
  lib.rs                    crate root and module map
  main.rs                   arp-clone CLI
  naming.rs                 bone naming conventions + engine name maps
  mathx.rs                  Vec3/Quat/Mat4, bone roll, mirroring, projection
  rigdef.rs                 RigDef schema arpc.rig v1 (JSON in/out, validation)
  presets.rs                Human / Dog / Horse / Bird / Empty templates
  skeleton.rs               Match-to-Rig derivation: deform bones, controls,
                            IK definitions, bone collections, pole anchors
  smart.rs                  deterministic Smart markers: raycast projection,
                            geometric body solver, voxel-centroid fingers
  skin.rs                   weight clean/limit(4)/C0-continuous sparsification,
                            twist smoothing, prop rigidify, voxel transfer,
                            surface-geodesic binding
  kinematics.rs             analytic 2-bone IK, FABRIK, Soft IK, foot locking,
                            Verlet/XPBD spring-bone physics, root-motion delta
  audit.rs                  Rig Perfection Auditor (G1..G10) and animation auditing
  skin_metrics.rs           SkinTokens-style metrics: active support, voxel bone
                            containment, LBS edge stretch, skeleton Chamfer
  spring.rs                 spring chains with sphere/capsule colliders,
                            pre-roll and loop seam blending
  psk.rs                    Unreal ActorX PSK/PSA writer + reader
  skeletonize.rs            creature classifier, 1D medial-axis curve-skeleton,
                            auto A-Pose/T-Pose rest-pose normalization
  facial.rs                 facial bone derivation + shape-key naming
  remap.rs                  auto-mapping (synonyms) + world-delta retarget
  quickrig.rs               existing-skeleton detection + name conversion
  export_profiles.rs        lampiao_gltf / unity / ue / godot /
                            vrm_humanoid / mixamo / universal / unreal_psk
  gltf.rs                   GLB skeleton writer, structural GLB validator
                            (incl. accessor bounds), ecosystem sidecar manifest
  glb_anim.rs               GLB clip contract, loop-seam repair, frame-0 yaw
                            zeroing (rewrites BIN floats only)
  json.rs                   minimal JSON parser/serializer (std-only)
  mcp.rs                    universal MCP server over stdio (JSON-RPC 2.0)
mcp.json                    ready-to-use MCP client config template
blender/
  arp_host/                 Blender host binding (realizes Rust data in Blender)
    __init__.py             addon registration (bl_info + manifest)
    blender_manifest.toml   Blender 4.2+ Extensions manifest
    build.py                reference armatures, Match to Rig, IK/drivers,
                            custom shapes, Smart snap/mirror
    skin_ops.py             UV-seam-welded capsule-diffusion + heat binding,
                            C0 top-4 sparsification, prop rigidify
    anim_library.py         zero-marker 1-click auto-rig & 11 procedural anims
    export_ops.py           deform-skeleton copy, engine renaming, FBX/glTF
    psk_io.py               Unreal ActorX PSK/PSA writer
    retarget_ops.py         blocky_r15 preset + direction-based retarget bake
    accessory_ops.py        accessory rigidify/merge + spring-bone bake
    ui.py                   N-panel tabs (ARP), operators, control picker
    data/                   Rust-generated preset + skeleton JSON (gen-data)
tests/
  integration.rs            end-to-end pipeline tests (Rust)
  test_blender_host.py      headless Blender acceptance test for the binding
  test_spring_bake.py       headless spring-bone bake test
  test_blocky_accessory.py  headless blocky_r15 + accessory merge test
scripts/                    validators, benchmarks, demos, packaging, English check
docs/
  SPEC.md                   full English implementation specification
  IMPLEMENTATION.md         module traceability and phase status
  VALIDATION.md             experimental validation plan & automated commands
  MCP.md                    universal MCP server guide (any AI agent)
```

## Universal MCP Server (works with any AI agent)

`arp-clone mcp` exposes the full auto-rig pipeline as a **zero-dependency Model
Context Protocol (MCP) server** over stdio (JSON-RPC 2.0, MCP `2024-11-05` /
`2025-03-26`). It works with Antigravity, Claude Code, Claude Desktop, Cursor,
Windsurf, OpenAI Codex CLI, Gemini CLI, VS Code, and any generic MCP client:

```json
{
  "mcpServers": {
    "auto-rig": {
      "command": "arp-clone",
      "args": ["mcp"]
    }
  }
}
```

It exposes **32 tools** (`list_catalog`, `generate_preset`, `validate_rig`,
`derive_skeleton`, `solve_smart_markers`, `auto_detect_joints`,
`detect_fingers`, `derive_facial_rig`, `clean_skin_weights`,
`solve_two_bone_ik`, `auto_map_retarget`, `analyze_quickrig`,
`get_export_profile`, `export_skeleton_glb`, `validate_glb`,
`list_animations`, `blender_auto_rig_one_click`, `audit_rig`,
`classify_creature`, `extract_curve_skeleton`, `normalize_rig_pose`,
`solve_foot_locking`, `audit_animation`, `solve_fabrik`, `bind_geodesic`,
`evaluate_skinning`, `simulate_spring_chain`, `export_skeleton_psk`,
`validate_psk`, `repair_loop`, `rezero_yaw`, and optional `blender_run_pipeline`), **20 resources**
(`arp://catalog`, `arp://preset/*`, `arp://profile/*`, `arp://remap-preset/*`),
and **3 workflow prompts**. See [`docs/MCP.md`](docs/MCP.md) and [`mcp.json`](mcp.json).

## Build and test

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test            # 160 tests: 153 unit + 7 end-to-end integration
cargo build --release # produces target/release/arp-clone
```

Everything in this repository is written in English (code, comments, messages, docs, names, PR titles). CI's
`english` job fails a pull request that adds Portuguese lines; run `python3 scripts/check_english.py` (added lines
vs `origin/main`) before pushing. A line that must keep Portuguese (such as the avatar_fino bone names in
`data/remap_blocky_r15.json`) carries `pt-ok`.

## Blender host binding

`blender/arp_host` is a thin Blender addon that realizes the Rust-derived
data (bundled in `blender/arp_host/data/`, regenerated with
`arp-clone gen-data blender/arp_host/data`) as a live rig:

1. Enable the addon (or add the `blender/` folder to Blender's Python path).
2. N-Panel → **ARP** tab → add a preset (Human/Dog/Horse/Bird/Empty)
   reference armature, pose the `*_ref` bones onto your mesh
   (or use **Smart: Snap References to Surface** / **Mirror References**).
3. **Match to Rig** — builds deform + control rigs, bone collections,
   custom shapes, IK, and IK/FK switch drivers (`arp_ik_fk` property).
4. Select the mesh(es) → **Bind (Heat)** (clean/limit-4/normalize included).
5. Animate with the **Control Picker** or directly on `c_*` controls.
6. **Export** with profile `lampiao_gltf`, Unity, UE5, Godot,
   or Universal (GLB/FBX via Blender's native exporters).

Advanced systems: parameterized spine (1–64 segments via
`arp-clone preset human --spine-count N` or the binding's spine selector),
live Soft IK (driver-driven soft target bones) + stretch drivers,
Bendy Bones (segments, tangent handles, ease), additive controls
(`c_*_add`) layered on FK chains, Spline IK curves (e.g. bird neck),
kilt bones with Limit-Distance, foot roll (heel/bank/toe break/overshoot),
wing fold, breast bones + controls, facial shape keys with blink pose,
auto-eyelids and corrective keys, Smart markers with Go solver and voxel
fingers, extended skinning (Split Parts / Scale Fix / Optimize High Res /
head-hips-heel refinements), live Remap and Quick Rig operators,
Check/Fix Rig, custom limbs, data-driven picker layouts (plus user JSON
override), and export-time visual-key baking with root-motion extraction
and Fix-Rig/Soft-Link stretch modes.

Headless verification of the binding:

```bash
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_host.py
blender --background --factory-startup --python-exit-code 1 --python tests/test_spring_bake.py
```

### Blocky R15 preset and accessories with their own skeleton

- `arp_host.retarget_ops` — `blocky_r15` preset (the 12-bone R15-like skeleton of the Nellinha Blox
  `avatar_fino`, data in `data/remap_blocky_r15.json`): `build_blocky_r15()` creates it (leg IK driven by the
  `leg_ik_amount` property, off by default) and `retarget_bake(source, target, f0, f1)` bakes its motion onto a Mixamo
  skeleton (Tripo/Meshy characters) by bone **direction**, so a T-pose target and an arms-down source match and the
  target keeps its proportions; facing is detected from the target's legs and feet.
- `arp_host.accessory_ops` — accessories imported with their own armature (Sketchfab ponytails pinned to the head):
  `rigidify_accessory()` freezes the mesh on the bone and drops the nested armature; `merge_accessory()` applies the
  displayed pose as rest, joins the bones under the target bone of the character skeleton (one skeleton, exports
  correctly to glTF/lampião) and marks them for `bake_spring()`, a damped spring bake so hair lags and settles.

```bash
blender --background --factory-startup --python-exit-code 1 --python tests/test_blocky_accessory.py
```

## CLI guide

```bash
# Emit a preset rig definition (schema arpc.rig)
arp-clone preset human --name character1 --out human.json
arp-clone preset dog --name rex --out dog.json

# Validate a rig definition
arp-clone validate human.json

# Print an export profile (schema arpc.export)
arp-clone profile lampiao_gltf

# Solve a rig from Smart markers (deterministic; --mirror mirrors .l -> .r)
arp-clone solve markers.json --preset human --mirror --out solved.json

# Export a skeleton GLB + sidecar manifest for lampiao (the default profile)
arp-clone export-skeleton human.json --profile lampiao_gltf \
          --out character1.glb --action Walk:0:24 --action Idle:25:50

# Detect fingers from hand-surface points (voxel centroid, no AI)
arp-clone fingers points.json --voxel 0.008 --origin 0,0,0.84

# Analyze an existing skeleton for Quick Rig conversion
arp-clone quickrig bones.json

# Run the pure-Rust Rig Perfection Auditor (0-100 score across G1..G5/G6)
arp-clone audit human.json

# Classify creature anatomy, extract 1D medial-axis skeleton, or normalize pose
arp-clone classify points.json
arp-clone skeletonize points.json --voxel 0.06
arp-clone normalize-pose human.json --angle 45 --out a_pose.json
arp-clone foot-lock positions.json --ground 0.0
```

`export-skeleton` writes `<out>.manifest.json` next to the GLB with the
profile, joint names, rest bounds, and animation frame ranges — the exact
artifact the lampiao bridge (`py/lampiao_blender.py` hook) consumes.

### Animation auditing, FABRIK, and surface-geodesic binding

These extensions run in the Rust library, CLI, or MCP without Blender. They
are not Blender UI operators and do not replace the host's existing IK or
binding pipeline automatically.

| CLI command | MCP tool | Purpose |
|---|---|---|
| `audit-animation clip.json` | `audit_animation` | Report quaternion validity, sign flips, loop endpoint errors, and velocity seams; no automatic repair |
| `fabrik chain.json` | `solve_fabrik` | Solve a fixed-root chain while preserving segment lengths; no joint-angle limits or multiple effectors |
| `bind-geodesic mesh.json` | `bind_geodesic` | Bind over a supplied surface-edge graph using Dijkstra distances; not volumetric voxel binding |
| `validate-glb x.glb --clips A,B --bones X,Y [--min-rot-bones N]` | `validate_glb` (`clips`, `bones`, `min_rot_bones`) | Clip contract: required clips and skin joints, and at least N joints whose rotation changes in each required clip |
| `repair-loop x.glb --clips A,B --out y.glb [--fraction 0.12] [--translation keep\|blend]` | `repair_loop` | Close loop seams: spread the end-to-start difference over the last fraction of each channel (smoothstep); closed loops stay byte-identical; rewrites only BIN floats |
| `rezero-yaw x.glb --clips A,B --node hips --out y.glb [--axis 0,1,0]` | `rezero_yaw` | Remove the frame-0 heading (twist about an axis in the node's parent space) from rotation and translation of that node |

```bash
arp-clone audit-animation clip.json --out audit.json
arp-clone fabrik chain.json --out solved-chain.json
arp-clone bind-geodesic mesh.json --out weights.json
arp-clone validate-glb hero.glb --clips Idle,Walk,Run --bones hips,hand_r --min-rot-bones 3
arp-clone repair-loop hero.glb --clips Idle,Walk --out hero_loops.glb
arp-clone rezero-yaw hero.glb --clips Attack --node hips --out hero_forward.glb
```

Clip names match exactly or by the part after the last `|` (Blender exports
`Armature|Walk`). `repair-loop` and `rezero-yaw` edit only `LINEAR`/`STEP`
samplers with float outputs, leave the JSON chunk byte-identical, and report
`CUBICSPLINE` channels (or clips without the node's rotation) as warnings
instead of changing them (`rezero-yaw` then leaves the whole clip untouched, so
rotation and translation stay consistent). `repair-loop` keeps translations by
default, because blending a travelling root back to its start would pull the
character back. Accessors are bounds-checked and must have the component count
of their channel (`VEC4` rotation, `VEC3` translation/scale), so a corrupt file
is an error, never a crash.

Use the [JSON examples and contracts](docs/MCP.md#5-headless-geometry-and-animation-tools)
to create these input files. All three commands emit JSON to stdout unless
`--out` is supplied. Audit errors and unweighted geodesic vertices produce a
report and exit status 1; warnings alone do not. FABRIK nonconvergence is a
valid result with `converged: false`, not a command failure. Malformed input
fails validation. MCP clients must inspect report fields as well as `isError`.

Geodesic binding never bridges disconnected components: components without
bone seeds remain unweighted and are reported for the caller to resolve.
Real-asset deformation quality and engine playback still require external QA.

## Coordinate and naming conventions

- Character faces **−Y**, up is **+Z**, `.l` = **+X**, `.r` = **−X**, `.x` = center.
- `c_*` = control bone, `*_ref` = reference bone, `cc_*` = custom export bone,
  `mch_*` = internal mechanics bone.
- Bone collections (for hosts): `Main`, `Secondary`, `Deform` (hidden),
  `Reference` (hidden until edited), plus per-side color sub-collections.

## Host integration

This crate is the headless core. Host applications realize the derived data:

- **Blender** (via the thin Python binding in `blender/arp_host`) creates
  armatures, bone collections, constraints (IK, Copy Transforms, Child Of),
  drivers, custom shapes, and the picker UI from `SkeletonBone`/`IkDef`
  values, and runs `parent_set(ARMATURE_AUTO)` / `voxel_remesh` for binding.
- **lampiao** consumes the exported `.glb` + manifest directly.

See `docs/IMPLEMENTATION.md` for the per-module contract and status.

## Build plan

See `docs/SPEC.md` §13 and `docs/IMPLEMENTATION.md`. The Rust core (presets,
skeleton derivation, Smart solving, skinning math, facial derivation,
remap, quick rig detection, export profiles, GLB skeleton export) is
implemented and tested, and the Blender host binding is implemented and
verified headlessly (104 host checks + 16 spring-bake checks + 16 blocky/accessory checks: reference creation, Match to Rig,
IK/FK drivers, live Soft IK + stretch drivers, custom shapes, picker,
Smart markers/fingers/Go, heat binding incl. Split Parts/Scale Fix/
Optimize + head/hips/heel refinements, lampiao GLB and UE FBX
export, Bendy Bones, additive controls, Spline IK, kilt, foot roll,
wing fold, facial shape keys/blink/correctives, breast controls, custom
limbs, live Remap and Quick Rig, Check/Fix Rig, action assignment, and
bake/root-motion/Soft-Link animation export). CI (`.github/workflows`)
and extension packaging (`scripts/package_extension.sh`) are included;
engine-import validation (E-07) remains an external checklist
(`docs/VALIDATION.md`).
