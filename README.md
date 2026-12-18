<p align="center">
  <img src="docs/hero.gif" alt="Auto-Rig — Pure Rust Core • Blender • MCP" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/rust-std--only%20(0%20deps)-f97316?style=flat-square" alt="Rust std-only">
  <img src="https://img.shields.io/badge/blender-4.2%20%E2%80%93%205.x-38bdf8?style=flat-square" alt="Blender 4.2 - 5.x">
  <img src="https://img.shields.io/badge/MCP-46%20tools%20%C2%B7%2020%20resources-0ea5e9?style=flat-square" alt="Universal MCP Server">
  <img src="https://github.com/cassiomc1/auto-rig/actions/workflows/ci.yml/badge.svg" alt="Tests">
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
  quadruped.rs              zero-marker quadruped detection (body axis, head end,
                            four paws, trunk) and Dog/Horse template fitting
  facial.rs                 facial bone derivation + shape-key naming
  face.rs                   face landmarks from depth rays + generated mouth/brow keys
  surface.rs                triangle BVH, closest point, rays, generalized
                            winding number (inside/outside of open meshes)
  clothing.rs               garment weight transfer (surface, biharmonic fill,
                            strap), stress poses and clip frames with layers
                            and exact crossings, body faces hidden under clothes
  garment_fit.rs            push garments out of the body and lower layers
  pose_points.rs            joint points per frame -> bone rotations + GLB clip
  remap.rs                  auto-mapping (synonyms) + world-delta retarget
  bone_regions.rs           bone organization by body region with role classification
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
    face_ops.py             Prepare Face: Python mirror of src/face.rs + mouth cut
    clothing_ops.py         Fit Clothing Weights + Hide Body Under Clothes
                            (Python mirror of src/clothing.rs)
    retarget_ops.py         blocky_r15 preset + direction-based retarget bake
    accessory_ops.py        accessory rigidify/merge + spring-bone bake
    ui.py                   N-panel tabs (ARP), operators, control picker
    data/                   Rust-generated preset + skeleton JSON (gen-data)
tests/
  integration.rs            end-to-end pipeline tests (Rust)
  test_blender_host.py      headless Blender acceptance test for the binding
  test_mcp_blender.py       end-to-end MCP, Blender and export checks
  test_spring_bake.py       headless spring-bone bake test
  test_blocky_accessory.py  headless blocky_r15 + accessory merge test
  quadruped.rs              procedural dog/horse meshes: detection, fit, gait clip pipeline
  test_quadruped_host.py    headless dog/horse four-leg IK/FK test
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

It exposes **46 tools** (`list_catalog`, `generate_preset`, `validate_rig`,
`derive_skeleton`, `solve_smart_markers`, `auto_detect_joints`,
`detect_fingers`, `derive_facial_rig`, `clean_skin_weights`,
`solve_two_bone_ik`, `auto_map_retarget`, `analyze_quickrig`,
`get_export_profile`, `export_skeleton_glb`, `validate_glb`,
`list_animations`, `blender_auto_rig_one_click`, `audit_rig`,
`classify_creature`, `fit_quadruped`, `extract_curve_skeleton`, `normalize_rig_pose`,
`solve_foot_locking`, `audit_animation`, `solve_fabrik`, `bind_geodesic`, `face_shapes`,
`transfer_weights_surface`, `clothing_stress`, `fit_clothing`, `cull_hidden_faces`, `inside_mesh`, `pose_from_points`,
`evaluate_skinning`, `simulate_spring_chain`, `export_skeleton_psk`,
`validate_psk`, `repair_loop`, `rezero_yaw`, `step_clips`, `split_clip`, `state_machine`, `anim_contract`, `check_delivery`,
`pose_sheet`, `fit_template`, and optional `blender_run_pipeline`), **20 resources**
(`arp://catalog`, `arp://preset/*`, `arp://profile/*`, `arp://remap-preset/*`),
and **3 workflow prompts**. See [`docs/MCP.md`](docs/MCP.md) and [`mcp.json`](mcp.json).

## Build and test

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --locked   # unit and integration tests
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
`arp-clone preset human --spine-count N`, nearest bundled count in Blender),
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

Run `scripts/package_extension.sh` to build `dist/arp_host.zip` for Blender's **Install from Disk**.
The script generates the data in a temporary directory. It uses Blender to build and validate
the extension when available and falls back to `zip` otherwise.

Headless verification of the binding:

```bash
cargo build --locked
python3 tests/test_mcp_blender.py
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

## Quadrupeds (dog, horse)

Quadrupeds get the same pipeline as humanoids, headless and in Blender:

- **Detection** — `classify` / `classify_creature` find a quadruped at any heading and position from four paws in
  a front and a hind left/right pair. A muzzle or tail tip touching the ground (midline) and a tail lying along the
  ground are not taken for legs. The measurement (paws, heading, back and belly heights) comes back with the
  class; `horse` is recommended from a back height of 1.0 m (glTF meters), `dog` below.
- **Fit** — `fit-quadruped` / `fit_quadruped` fit the Dog or Horse template to the mesh: the spine sits inside the
  trunk, the body axis is mapped through head, front paws, hind paws and tail, and each leg is pulled onto its paw.
  The rig stays in the template frame (facing -Y); `origin` and `heading_deg` place it on the mesh
  (`world = origin + Rz(heading) * rig`).
- **Four-leg rig** — Match to Rig gives each leg a 2-bone IK chain (`c_front_arm_ik` → `c_front_forearm_ik`,
  `c_hind_thigh_ik` → `c_hind_leg_ik`), an IK foot (`c_front_foot_ik`, `c_hind_foot_ik`) with IK toes, a pole
  (`c_front_leg_pole`, `c_hind_leg_pole`) on the side the joint bends (elbow back, stifle forward) and Soft IK,
  beside the FK chain (`c_front_arm`, ...) with an IK/FK switch on `c_<upper>_ik`. The skeleton JSON lists the
  deform → FK/IK/switch sources (`fk_ik_sources`), and the root deform follows `c_root.x`.
- **Clips** — `validate-glb --quadruped` requires every leg to rotate in each required clip (a walk with a frozen
  leg fails even when the tail moves); `rezero-yaw --node root.x` measures heading against the root's rest
  rotation, so a root lying along the spine is not turned around.
- **Gaits** — `repair-loop --translation keep-travel` closes a gallop's vertical bob and sideways drift while
  keeping its forward travel (`keep` leaves the bob, `blend` pulls the travel back). Each leg's seam is spread
  only over the end window, so the four-beat footfall order is kept (tested on a transverse gallop). The report
  warns when a seam exceeds the largest key step (a hoof in contact in the window may slide) and when it exceeds
  3x that step (the clip is likely not one whole cycle, e.g. 1.5 strides).

```bash
arp-clone classify dog_points.json
arp-clone fit-quadruped dog_points.json --out dog_fit.json
arp-clone validate-glb dog.glb --clips Walk,Trot --quadruped
arp-clone rezero-yaw dog.glb --clips Trot --node root.x --out dog_forward.glb
arp-clone repair-loop horse.glb --clips Gallop --translation keep-travel --out horse_loop.glb
blender --background --factory-startup --python-exit-code 1 --python tests/test_quadruped_host.py
```

Not covered yet: Blender procedural animation presets are humanoid and bird only, so quadruped clips come from
elsewhere (Meshy, Tripo, hand animation) and are checked and repaired with the commands above.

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
# ...or an Unreal ActorX skeleton (a .psk target; MCP export_skeleton_psk also binds a mesh)
arp-clone export-skeleton human.json --profile unreal_psk --out character1.psk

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

# Facial bones and shape-key names for a rig (BONES, SHAPE_KEYS or MIXED)
arp-clone facial human.json --mode MIXED --out facial.json

# Bone-name mapping: a bundled retarget preset, or auto-mapping of a source skeleton
arp-clone remap --preset mixamo --out mixamo_map.json
arp-clone remap source_bones.json --strip-prefix mixamorig: --out map.json
# Finger chains map too (UE5 `index_01_l`, Mixamo `LeftHandIndex1`, Unity `LeftIndexProximal`, CC4 `CC_Base_L_Mid1`),
# e.g. a hand-animation library on the UE5 skeleton such as Handcraft (github.com/kevintngo/handcraft)

# Check an Unreal PSK/PSA file (chunks, bones, mesh counts or sequences)
arp-clone validate-psk hero.psk
```

`export-skeleton` writes `<out>.manifest.json` next to the GLB with the
profile, joint names, rest bounds, and animation frame ranges — the exact
artifact the lampiao bridge (`py/lampiao_blender.py` hook) consumes.

The Blender host's export does the same for a character and adds what a game
needs from it: the mesh `height` and bounds, the axis conventions, and the
attachment sockets — empties named `SOCKET_<role>` (`SOCKET_hand.R`,
`SOCKET_weapon_tip`, …) parented to the armature or a bone, local +Y forward
and +Z up, exported as nodes under their bone. A baked glTF export contains
one clip named after the source action (`baked` if there is no action).
The host writes its `loop` flag, `speed_mps` and pose markers to
`<out>.animation-contract.json`. Marker times are seconds from the start
of the bake. The action's `loop` property overrides the `_loop` name suffix.

`check-delivery out.glb` checks both sidecars, including event times and
speeds. A contract named by the manifest must exist. Relative paths resolve
from the manifest's directory. Use `--contract` to override that path.
A bare contract name such as `Walk` applies to every matching rig, with
an exact entry such as `Hero|Walk` taking precedence for that rig.
An explicit `loop: false` makes a state a one-shot even if it has a speed.

### Animation auditing, FABRIK, and surface-geodesic binding

These extensions run in the Rust library, CLI, or MCP without Blender. They
are not Blender UI operators and do not replace the host's existing IK or
binding pipeline automatically.

| CLI command | MCP tool | Purpose |
|---|---|---|
| `fit-quadruped points.json [--preset dog\|horse]` | `fit_quadruped` | Detect a quadruped's paws and body axis and fit the Dog or Horse template; returns the rig, measurement, origin and heading |
| `audit-animation clip.json` | `audit_animation` | Report quaternion validity, sign flips, loop endpoint errors, and velocity seams; no automatic repair. With `"style": true`, also motion-craft notes (`DEAD_HOLD`, `ABRUPT_START`, `ABRUPT_STOP`, `POP`, `LINEAR_MOTION`, each with a hint) that never fail the audit |
| `fabrik chain.json` | `solve_fabrik` | Solve a fixed-root chain while preserving segment lengths; no joint-angle limits or multiple effectors |
| `bind-geodesic mesh.json` | `bind_geodesic` | Bind over a supplied surface-edge graph using Dijkstra distances; not volumetric voxel binding |
| `bind-volumetric-geodesic mesh.json` | `bind_volumetric_geodesic` | Seed surface distances by bone visibility. Fully occluded components can borrow distances from the initially reached surface within `link_dis` meters (default 0.05). Set it to 0 for strict visibility. The report flags bridged vertices and lists any remaining unweighted vertices. |
| `face-shapes face.json` | `face_shapes` | Find the mouth, chin, jaw hinge and brow of a head mesh with depth rays and fill `jaw_open`, the visemes, smile, pout, chin and brow keys (sparse offsets) plus facial bone placements; reports a closed mouth and keys it cannot make. The Blender **Prepare Face** button does the same on the selected mesh and opens a closed mouth |
| `transfer-weights garment.json` | `transfer_weights_surface` | Skin a garment from the body surface under it (normals within 30 degrees, so a sleeve takes no torso weight; the inside of a thick garment takes the skin it covers); loose hems are filled over the garment. The Blender **Fit Clothing Weights** button does the same on the selected garments |
| `clothing-stress garment.json [--glb anim.glb --clip NAME]` | `clothing_stress` | Bend each joint that moves the garments +/-45 degrees (or play a GLB clip) and count vertices that go into the body or under a lower layer, and triangles that cross; exits 1 on a fail |
| `fit-clothing garment.json` | `fit_clothing` | Push garments out of the body (and lower layers) with a 0.15% gap and a smooth fade; exits 1 when a vertex is left inside or under a lower layer |
| `cull-hidden covers.json` | `cull_hidden_faces` | List the body faces the garments cover at rest and in the test poses (ray samples). The Blender **Hide Body Under Clothes** button masks them with a vertex group and a Mask modifier |
| `inside-mesh query.json` | `inside_mesh` | Inside/outside by generalized winding number, open meshes included |
| `pose-from-points points.json [--glb rig.glb --glb-out out.glb] [--clip NAME]` | `pose_from_points` | Joint positions per frame (trackers, mocap) to bone rotations, root translation and residual, smoothed; optionally written into a rig GLB as a clip |
| `validate-glb x.glb --clips A,B --bones X,Y [--min-rot-bones N] [--quadruped] [--moving-groups name=j1+j2,...]` | `validate_glb` (`clips`, `bones`, `min_rot_bones`, `moving_groups`, `quadruped`) | Clip contract: required clips and skin joints, at least N joints whose rotation changes in each required clip, and at least one rotating joint per group (`--quadruped`: one group per leg) |
| `repair-loop x.glb --clips A,B --out y.glb [--fraction 0.12] [--translation keep\|blend\|keep-travel] [--up 0,1,0]` | `repair_loop` | Close loop seams: spread the end-to-start difference over the last fraction of each channel (smoothstep); `keep-travel` closes only the non-travel part of translation seams; warns on seams above the largest key step or 3x it (not a whole cycle); closed loops stay byte-identical; rewrites only BIN floats |
| `rezero-yaw x.glb --clips A,B --node hips --out y.glb [--axis 0,1,0]` | `rezero_yaw` | Remove the frame-0 heading (twist about an axis in the node's parent space, relative to the node's rest rotation) from rotation and translation of that node; a clip already facing forward stays byte-identical |
| `step-clips x.glb --clips A,B --out y.glb [--every 2] [--fps F] [--keep-smooth root]` | `step_clips` | Re-time clips on twos (or threes): each key takes the pose of the last hold boundary and the samplers become `STEP`, the held look of drawn animation; key times are kept, a closed loop stays closed, constant channels, morph weights and `--keep-smooth` nodes untouched, keys sparser than one frame reported. Rewrites the JSON chunk (sampler interpolation) and keeps the BIN layout |
| `split-clip x.glb --clip NAME --names idle,wave,jump --out y.glb [--keys N]` | `split_clip` | Cut one baked strip into named clips that each start at 0 s: `--keys` per clip on the channel with the most keys (default equal parts); sparser channels are sampled at each clip's ends. Appends the new samplers to the BIN chunk |
| `state-machine x.glb [--out sm.json] [--default Idle] [--blend 0.2] [--contract c.json\|extras] [--mermaid]` | `state_machine` | Neutral animation state machine JSON for a game engine: idle-like clips are the default, walk/run/sprint follow a `speed` parameter, fly/hover/glide/flap a `flying` flag, one-shots (jump, wave, attack, or a clip whose end does not match its start) fire on their own trigger and return to the default. With `--contract` the clip terms come first: `speed_mps` sets the locomotion thresholds (halfway between authored speeds), `loop` decides one-shot vs loop, and each state lists its `events`. `--mermaid` (MCP `format: "mermaid"`) prints the same machine as a Mermaid `stateDiagram-v2` instead of JSON. Describes only; the GLB is unchanged, and no engine-native file is written |
| `anim-contract x.glb [--contract animation-contract.json\|extras]` | `anim_contract` | Animation contract check: per clip a `loop` flag, the authored `speed_mps` and named events in seconds (`hit`, `active_start`, `footstep.L`, …), from the sidecar the Blender host writes (pose markers and the action's `loop`/`speed_mps` properties) or from `animations[].extras`. Missing clips and events outside a clip fail; uncovered clips, disagreeing lengths and loops whose end does not meet their start warn |
| `check-delivery out.glb [--manifest M] [--contract C] [--height H]` | `check_delivery` | Export round trip against `<out>.manifest.json` and `<out>.animation-contract.json`: mesh height within 1% (glTF Y up), nothing below the ground, skin joints equal to the manifest's, every promised clip present, and `SOCKET_<role>[.L\|.R]` attachment nodes named by the convention, parented to a joint, at the manifest's place and facing (Blender local +Y forward, +Z up) |
| `pose-sheet skin.json` | `pose_sheet` | Extreme-pose sheet per rig family (human: arms overhead, elbows/knees fully bent, wrists, crouch, split; quadruped: legs folded, sit, neck down, tail curl; bird: wings folded/raised, neck down, knees): linear-blend skinning, the cone volume each bent joint keeps (loss > 0.15 thins, > 0.3 collapses), edge stretch, whole-mesh volume. Poses with missing bones are skipped, not passed |
| `fit-template points.json [--preset human] [--landmarks lm.json] [--free]` | `fit_template` | Opt-in starting rig: the preset's reference bones moved, turned (about +Z unless `--free`) and scaled onto the mesh's curve skeleton by ICP with Umeyama similarity steps; 3+ landmark pairs start it and stay in every step. Reports the transform and the RMS before/after |

```bash
arp-clone audit-animation clip.json --out audit.json
arp-clone fabrik chain.json --out solved-chain.json
arp-clone bind-geodesic mesh.json --out weights.json
arp-clone validate-glb hero.glb --clips Idle,Walk,Run --bones hips,hand_r --min-rot-bones 3
arp-clone repair-loop hero.glb --clips Idle,Walk --out hero_loops.glb
arp-clone rezero-yaw hero.glb --clips Attack --node hips --out hero_forward.glb
arp-clone step-clips hero.glb --clips Attack --every 2 --keep-smooth root --out hero_twos.glb
arp-clone state-machine hero.glb --out hero.state-machine.json
```

Clip names match exactly or by the part after the last `|` (Blender exports
`Armature|Walk`). `repair-loop` and `rezero-yaw` edit only `LINEAR`/`STEP`
samplers with float outputs, leave the JSON chunk byte-identical, and report
`CUBICSPLINE` channels (or clips without the node's rotation) as warnings
instead of changing them (`rezero-yaw` then leaves the whole clip untouched, so
rotation and translation stay consistent). `repair-loop` keeps translations by
default, because blending a travelling root back to its start would pull the
character back; `keep-travel` keeps the travel along the clip's horizontal
velocity and closes the rest. Accessors are bounds-checked and must have the component count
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
verified headlessly (reference creation, Match to Rig, quadruped rigs, spring baking, accessories,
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
