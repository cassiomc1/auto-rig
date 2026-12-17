# Universal MCP Server (`arp-clone mcp`)

`arp-clone` ships a **zero-dependency, std-only Rust Model Context Protocol (MCP) server** over stdio (`JSON-RPC 2.0`, MCP protocol versions `2024-11-05` and `2025-03-26`). Because it is a single native binary with ~2 ms startup and no Node/Python runtime requirements, it works out of the box with **any MCP-compatible agent**:

- **Antigravity** (`~/.gemini/antigravity/mcp_config.json`)
- **Claude Code** (`claude mcp add auto-rig -- /path/to/arp-clone mcp`)
- **Claude Desktop** (`claude_desktop_config.json`)
- **Cursor** (`.cursor/mcp.json`)
- **Windsurf** (`~/.codeium/windsurf/mcp_config.json`)
- **OpenAI Codex CLI** (`~/.codex/config.toml`)
- **Gemini CLI** (`~/.gemini/settings.json`)
- **VS Code Copilot / Cline / Zed** (standard `mcpServers` JSON)

## 1. Build the binary

```bash
cargo build --release
# Binary is at: ./target/release/arp-clone
```

Or install it into your `PATH`:

```bash
cargo install --path .
# Binary is now available as `arp-clone` everywhere
```

## 2. Connect to any agent

### Standard `mcpServers` JSON (Antigravity, Claude Desktop, Cursor, Windsurf, Gemini CLI)

See also [`mcp.json`](../mcp.json) in the repository root:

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

If you did not run `cargo install --path .`, replace `"arp-clone"` with the absolute path to `target/release/arp-clone`.

### Claude Code

```bash
claude mcp add auto-rig -- /absolute/path/to/arp-clone mcp
```

### OpenAI Codex CLI (`~/.codex/config.toml`)

```toml
[mcp_servers.auto-rig]
command = "arp-clone"
args = ["mcp"]
```

## 3. Capabilities exposed

### Tools (46)

| Tool | Description |
|---|---|
| `list_catalog` | List all rig presets, export profiles (`lampiao_gltf`, `unity_humanoid`, `ue5_mannequin`, `godot_humanoid`, `vrm_humanoid`, `mixamo`, `universal`, `unreal_psk`), and remap presets. |
| `generate_preset` | Generate a validated `RigDef` (`arpc.rig` v1) for `human` (with optional `spine_count` 1–64), `dog`, `horse`, `bird`, or `empty`. |
| `validate_rig` | Validate a `RigDef` JSON (inline or file path). |
| `derive_skeleton` | Run Match-to-Rig derivation: deform bones, control bones, IK chains, bone collections, bendy/additive/kilt/spline/breast metadata, and picker layout. |
| `solve_smart_markers` | Deterministic geometric Smart marker solver (no AI), with optional X-mirroring. |
| `auto_detect_joints` | Zero-marker deterministic humanoid joint detector from a 3D mesh point cloud (no AI), adapting to realistic and stylized/chibi proportions. |
| `detect_fingers` | Deterministic Voxel Centroid finger detection from 3D hand-surface points. |
| `derive_facial_rig` | Derive facial bones and shape keys (`BONES` / `SHAPE_KEYS` / `MIXED`) with per-feature toggles. |
| `clean_skin_weights` | Clean, limit to max influences (default 4), and normalize per-vertex weights. |
| `solve_two_bone_ik` | Analytic 2-bone IK + Soft IK target adjustment. |
| `auto_map_retarget` | Auto-map source skeleton bones (with Mixamo/CC4/Bip01/`Armature\|` namespace stripping + synonyms) or load built-in remap presets (`mixamo`, `rokoko`, `xsens`, `ue5_mannequin`, `unity_humanoid`, `cc4`). Finger segments map in every common convention (`index_01_l`, `LeftHandIndex1`, `LeftIndexProximal`/`LeftLittleDistal`, `CC_Base_L_Mid1`) onto `thumb1.l` .. `pinky3.r`; the `mixamo`, `ue5_mannequin`, `unity_humanoid` and `cc4` presets include the 30 finger bones. A fourth segment or a metacarpal stays unmapped. |
| `analyze_quickrig` | Analyze an external skeleton for Quick Rig conversion (mapped bones, limbs, orphans, twist scheme). |
| `get_export_profile` | Inspect an export profile (`lampiao_gltf`, `unity_humanoid`, `ue5_mannequin`, `godot_humanoid`, `vrm_humanoid`, `mixamo`, `universal`, `unreal_psk`) and preview bone renames. |
| `export_skeleton_glb` | Export a glTF 2.0 `.glb` skeleton and `.manifest.json` sidecar. Each action needs a nonempty `name` and integer frames with `frame_start <= frame_end`. Invalid ranges fail before writing either file. |
| `validate_glb` | Structurally validate any `.glb` file (header, chunks, JSON, bufferView/accessor bounds, skins, leaked `c_*`/`*_ref`/`mch_*` bones, optional `strict_lampiao` LINEAR check); with `clips`/`bones`/`min_rot_bones`, also a clip contract (required clips and joints, and moving rotations per clip); `moving_groups` (`[{name, joints}]`) and `quadruped: true` (one group per leg, found from the joint names) require each group to rotate in every required clip. |
| `repair_loop` | Close loop seams of named clips in a `.glb` (spread the end-to-start difference over the last `fraction`, default 0.12; skips channels with fewer than 3 keys in that window; `translation`: `keep`, `blend` or `keep-travel`, which keeps the travel along the clip's horizontal velocity and closes the vertical bob and sideways drift; `up` sets the up axis, default `[0, 1, 0]`). Writes `out_path`; reports the seam before repair, `channels_seam_over_step` and `channels_not_a_cycle`, with a warning per channel. |
| `step_clips` | Re-time named clips of a `.glb` on twos (`every`, default 2) or threes: each key takes the pose of the last hold boundary (`fps` counts the frames, default the clip's median key spacing) and the samplers become `STEP`. Key times are kept and a closed loop stays closed (its last key keeps the start pose); nodes in `keep_smooth`, constant channels and `CUBICSPLINE` samplers are left as they were, and keys sparser than one frame are reported. Only rotation, translation and scale channels step (morph `weights` are left as they were). Writes `out_path`; reports `channels_stepped`, `channels_constant`, `loops_kept_closed`, `poses_held` per clip. |
| `split_clip` | Cut one clip of a `.glb` that holds several motions back to back (a one-click bake) into named clips (`names`, in time order) that each start at 0 s. Boundaries count `keys` per clip on the channel with the most keys (default: equal parts); channels with fewer keys are sampled at each clip's ends, so every clip covers its whole range. New samplers are appended to the BIN chunk; `CUBICSPLINE` is refused. Writes `out_path`; reports each clip's start and length. |
| `state_machine` | Describe the clips of a `.glb` as a neutral state machine JSON (`format: arp-clone.state-machine/1`): `states` (clip, kind `idle`/`locomotion`/`flight`/`one_shot`/`loop` and whether the name or the loop seam decided it, `loop`, `duration`), `parameters` (`speed` float, `flying` bool, one trigger per one-shot, extra loop and extra flight clip) and `transitions` (`from`, `to`, `when`: a condition, `trigger:<name>` or `end`; `from: "*"` is any state; `blend` seconds). `end` on a loop means one full cycle. State names are the part after the last `|`, or the full clip name when two clips share it. `default` picks the entry state, `blend` (0.2) the cross-fade. `contract` (an `animation-contract.json` path, or `extras`) puts the clip terms first: `speed_mps` sets the locomotion thresholds halfway between authored speeds, `loop: false` makes a one-shot even with a positive speed (`kind_from: "contract"`), and each state gains `events` and `speed_mps`; without it the output is unchanged. Optional `out_path`. `format: "mermaid"` returns `{format, glb, default, mermaid}` with a Mermaid `stateDiagram-v2` of the same machine (state labels carry kind, loop and `speed_mps`; events become notes; `from: "*"` becomes an `Any state (*)` node) and writes that text to `out_path`. |
| `anim_contract` | Check an animation contract (`format: arp-clone.animation-contract/1`; per clip `loop`, `speed_mps`, `length_s`, `events` as `[{name, t}]` or `{name: seconds}`, other keys such as `blend_direction` kept) against the clips of a `.glb`: `contract` is the sidecar path (the Blender host writes `<out>.animation-contract.json` from pose markers and the action's `loop`/`speed_mps` properties) or `extras` (default) for `animations[].extras`. Errors: contract clips missing from the file, events outside their clip, bad speeds; warnings: uncovered clips, lengths off by more than a frame and 2%, loops whose end does not meet their start. Optional `out_path`. |
| `check_delivery` | Export round trip of a `.glb` against its `<out>.manifest.json` (`height`, `joints`, `actions`, `sockets` with bone, location, forward and up in Blender space) and animation contract, found next to it or named (`manifest`, `contract`, `height`). An explicit `contract` overrides the manifest’s path, which otherwise must resolve relative to the manifest. The check includes `anim_contract` errors and warnings, mesh height within 1% (POSITION min/max through node transforms, glTF Y up), nothing more than 0.5% of the height below y = 0, skin joints equal to the manifest's, every promised clip present, and `SOCKET_<role>[.L\|.R]` nodes (lower-case role) parented to a joint, within 1% of the height of their manifest place and within 8° of its facing (Blender local +Y forward and +Z up are glTF local -Z and +Y). Optional `out_path`. |
| `pose_sheet` | Extreme-pose sheet over `{mesh, weights, bones, family?}` (+Z up, -Y forward; family from the bone names when omitted): each pose is a list of `aim` (point a bone along a world direction) and `bend` (turn it by an angle toward a direction) steps applied in order about the posed heads, then linear-blend skinned. Per bent joint: the cone volume from its head over the triangles within 0.75 x the longer of the bone and its parent, `kept` and `loss` (> 0.15 thins, > 0.3 collapses); per pose `max_loss`, `max_stretch`, `volume_change`. Poses whose bones are missing are `skipped` with the names; `ok` needs one pose run and no collapse. |
| `fit_template` | Opt-in starting rig: a preset's reference bones (`preset`, default human) fitted to a mesh by similarity (scale, rotation, translation): targets are the mesh's curve skeleton (`points`, voxel 3% of the height) or given `targets`; 3+ `landmarks` (`ref_bone` or `ref_bone:tail` → point) start the fit by Umeyama least squares and stay in every ICP step, else the bounding box starts it; ICP drops the worst 20% of pairs each step. Rotation about +Z unless `free`. Returns `{rig, fit: {scale, rotation_deg, axis, translation, rms_start, rms, landmark_rms}}`; only bones at least 3% of the height take part. |
| `rezero_yaw` | Remove the frame-0 heading of `node` (twist about `axis` in its parent space, default `[0, 1, 0]`, measured against the node's rest rotation so a quadruped root lying along the spine works) from named clips; a clip whose node channels are `CUBICSPLINE` is left untouched with a warning. Writes `out_path`. |
| `list_animations` | List built-in procedural animation presets (`idle`, `walk`, `wave`, `jump`, `crouch`, `hero_aim`, `wing_flap`, `wing_glide`, `wing_fold`, `wing_unfold`, `wing_hover`) for multi-stage motion chaining. |
| `blender_auto_rig_one_click` | Zero-marker 1-click headless Blender pipeline: import any raw `.glb`/`.fbx`/`.obj`, auto-orient to `-Y`, normalize scale, geometrically place joints, bind with UV-seam-welded diffusion skinning, optionally chain multi-stage animations, and export to any profile. `anticipation`, `overshoot` and `follow_through` (0..1, default 0) add those motion-craft touches to the chained presets (anticipation and overshoot on one-shots other than `jump`/`crouch`; follow-through trails spine, neck, head, forearms and wing tips). `split_clips` (default false) exports one clip per chained animation, named after it and starting at 0 s, instead of one strip, and rewrites the contract and manifest to match (it calls this core's `split-clip`). `prepare_face` (default false) runs Prepare Face before skinning, so the mouth and brow keys hold offsets taken from the head instead of staying empty; a face it cannot find changes nothing and is reported under `face`. The result lists `clips`, `face` and `empty_shape_keys`. |
| `audit_rig` | Pure-Rust Rig Perfection Auditor with 0–100 score and recommendations. Always `G1`–`G5` (integrity, skeleton derivation, finite rolls, L/R symmetry, multi-engine GLB export); with `weights`: `G6` normalization and `G7` active support; with `mesh`: `G8` bone containment; with both: `G9` deformation smoothness; with `reference_rig_json`/`reference_preset`: `G10` skeleton Chamfer. Tune limits with `thresholds`. |
| `classify_creature` | Deterministic anatomy classifier from a 3D point cloud (`biped`, `quadruped`, `bird`, `serpentine`, `generic`) with ground-contact clusters and recommended preset. Quadrupeds are found at any heading from four paws in left/right pairs; `quadruped` returns the measurement (paws, heading, back/belly heights) and `dog` or `horse` is recommended from the back height (horse from 1.0 m). |
| `fit_quadruped` | Zero-marker quadruped auto-rig: detect the four paws, body axis and trunk of a dense point cloud (+Z up, any heading) and fit the Dog or Horse template (`preset`, default: recommended). Returns `rig` (template frame, facing -Y), `measure`, `origin`, `heading_deg` (`world = origin + Rz(heading) * rig`) and `paw_error`. |
| `extract_curve_skeleton` | Extract a 1D curve-skeleton / medial-axis tree from any arbitrary 3D mesh point cloud (voxelization + Laplacian contraction + BFS tree + extremities). |
| `normalize_rig_pose` | Unfold an asymmetric or dynamically posed humanoid `RigDef` into a canonical A-Pose (`45°`) or T-Pose (`0°`) while preserving exact bone lengths. |
| `solve_foot_locking` | Anti-foot-sliding IK grounding solver that pins ground-contact foot frames and smoothly blends out on lift-off. |
| `blender_run_pipeline` | Optional headless Blender bridge: builds a live rig via `blender/arp_host`, binds a mesh (or procedural character), and exports a full skinned `.glb`/`.fbx`. |
| `audit_animation` | Audit sampled positions/quaternions, loop endpoints, and velocity seams without modifying the clip. With `style: true`, also returns `style` notes on motion craft (`DEAD_HOLD`, `ABRUPT_START`, `ABRUPT_STOP`, `POP`, `LINEAR_MOTION`; each with `track`, `channel`, `frame` and a `hint`), which never make it invalid. |
| `solve_fabrik` | Solve a single fixed-root IK chain with constant segment lengths and explicit convergence reporting. |
| `bind_geodesic` | Bind weights using Dijkstra distances on supplied surface edges, reporting unseeded components rather than bridging them. |
| `face_shapes` | Find a head's mouth, chin, jaw hinge and brow with depth rays and return sparse offsets for `jaw_open`, `viseme_aa/ih/ou/ee/oh`, `mouth_smile`, `mouth_pout`, `chin_raise`, `brow_raise/lower`, plus facial bone placements; `found: false` with a reason when there is no face, `mouth_closed` when the lips are one surface. |
| `transfer_weights_surface` | Skin a garment from a weighted body: each garment vertex blends the weights of the body triangle under its closest point when the normals agree within 30 degrees (a sleeve takes no torso weight); the inside of a thick garment is tested with its normal flipped, so it takes the skin it covers; vertices with no such point (loose hems) are filled by a biharmonic solve over the garment. `mode: "strap"` with `bone_chain` and `bones` blends the first and last bone of the chain instead (belts, straps). Returns `weights`, `matched`, `inner`, `filled`, `fallback` and `warnings`. |
| `clothing_stress` | Bend each joint that moves the garments (their own bones and the body bones under them) by +/-45 degrees, or play the frames of a GLB clip (`glb_path`, `clip`), and count garment vertices that newly enter the posed body (generalized winding number, so open bodies work), with max and p99 depth, and garment triangles that newly cross it (exact triangle-triangle test). With `garments[].over`, each garment is also checked against the garments under it. `pass: false` names the worst pose, count and depth. |
| `fit_clothing` | Push garments out of the body and out of the garments under them: violating vertices go to the closest body point plus a gap of 0.15% of the body size, the rest follow a smooth displacement that fades with distance; `mode: "rigid"` moves each part as one piece. Reports inside, under and crossing counts before and after, p95 edge strain and the largest move; never returns more crossings than the input. |
| `cull_hidden_faces` | Body faces covered by opaque garments at rest and, with weights and bones, in every test pose: rays from four samples per face in a 35-degree cone must all hit a garment within 4% of the body size. Returns `hidden` face indices; rays are samples, not a proof. |
| `inside_mesh` | Inside/outside of query points by generalized winding number (open, non-manifold or multi-shell meshes too). Returns `winding` and `inside` per point and the mesh's open-edge count. |
| `pose_from_points` | Turn joint positions per frame (pose trackers, mocap CSV) into pose-bone rotations, a root translation and a residual, with continuity, optional rate limit and zero-phase smoothing; with `glb_path`/`out_path`, adds the motion to a rig GLB as an animation clip. |
| `evaluate_skinning` | SkinTokens-style metrics on raw data: active support (R_z / R_m at weight ≥ 0.1), voxel bone containment, LBS edge stretch under per-joint test poses, skeleton Chamfer J2J/J2B/B2B. |
| `simulate_spring_chain` | Spring-bone chain with sphere/capsule colliders (static or per-frame), pre-roll, and loop seam blending; returns per-frame positions, contacts, and residual penetration. |
| `export_skeleton_psk` | Write an Unreal ActorX `.psk` (UE5 mannequin names, ×100) from a rig, with an optional bound mesh and a rest-pose `.psa`. |
| `validate_psk` | Parse a `.psk`/`.psa` and report chunks, bones, mesh counts, or sequences. |

### Running the Blender tools

Use `blender` on PATH or set `blender_bin` to the executable path. Start the MCP server
from the repository root or use a binary built inside this checkout so it can find
`blender/arp_host/mcp_bridge.py`. Installing the CLI alone does not install the Blender host.

`blender_run_pipeline` uses a procedural test mesh only when you omit `input_mesh`.
Both tools accept GLB, glTF, FBX and OBJ files. An unsupported format or a file without
visible mesh geometry fails the call. The one-click tool joins all visible mesh parts into
one character before fitting. Export just the character and its clothing from your scene.
For human rigs the Blender pipeline selects the nearest bundled spine
count, choosing the smaller number on ties, and returns the actual `spine_count`. For
example, requesting 7 returns 6. The Rust `generate_preset` tool supports every count from 1 to 64.

### Resources (20)

- `arp://catalog`
- `arp://preset/{human|dog|horse|bird|empty}`
- `arp://profile/{lampiao_gltf|unity_humanoid|ue5_mannequin|godot_humanoid|vrm_humanoid|mixamo|universal|unreal_psk}`
- `arp://remap-preset/{mixamo|rokoko|xsens|ue5_mannequin|unity_humanoid|cc4}`

### Prompts (3)

- `rig_character` — End-to-end rigging, export, and GLB validation workflow.
- `retarget_mocap` — Mocap bone mapping and retargeting workflow.
- `quickrig_convert` — External skeleton analysis and Quick Rig conversion workflow.

## 4. Quick smoke test

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' \
  '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"list_catalog","arguments":{}}}' \
  | ./target/release/arp-clone mcp
```

## 5. Headless geometry and animation tools

These independent Rust extensions are available through library APIs, CLI,
and MCP. They do not add Blender UI operators or automatically alter the
Blender auto-rig, IK, or binding pipelines. They are not claims of additional
Auto-Rig Pro compatibility. No BoneDry source code or dependency is included.

Each JSON example below is both a CLI input file and the `arguments` object
for its corresponding MCP `tools/call`. A successful MCP call returns the
JSON report serialized in `content[0].text`.

### Animation audit

Save as `clip.json`; run `arp-clone audit-animation clip.json` or call
`audit_animation` with these arguments:

```json
{
  "times": [0, 0.5, 1],
  "tracks": [{
    "name": "root",
    "positions": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    "rotations": [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]]
  }],
  "looping": true,
  "position_tolerance": 0.001,
  "rotation_tolerance": 0.01,
  "velocity_tolerance": 0.1,
  "style": true
}
```

- At least two strictly increasing timestamps (seconds) and one track are
  required. Each named track supplies positions, rotations, or both, with
  one sample per timestamp. Quaternions use **[x, y, z, w]** ordering.
- `looping` defaults to `false`. Loop checks assume the last sample duplicates
  the first endpoint. Tolerances default to the values shown and must be
  finite and nonnegative. Position tolerance uses position units; rotation
  tolerance uses radians. The shared velocity tolerance uses units/second
  for translation and radians/second for rotation.
- Timestamps are rounded to f32 precision; channel samples must fit the
  finite f32 range, with calculations performed in f64. Invalid numeric
  samples and timestamp ordering are report errors; malformed shapes/types/options
  fail the request. Quaternion normalization has a fixed `1e-3` tolerance.
- Loop orientations treat `q` and `-q` as equivalent. Adjacent quaternion
  sign flips remain warnings. Angular velocity uses shortest-arc rotation
  deltas in parent space; seam checks account for each interval's duration.
- Output contains `valid`, `frame_count`, `track_count`, and `issues`. Issues
  include `code`, `severity`, and `message`, plus `track` and `frame` where
  applicable. Errors make
  `valid` false; warnings do not. The clip is never modified.

Error codes: `TIME_NONFINITE`, `TIME_NOT_INCREASING`, `POSITION_NONFINITE`,
`QUATERNION_NONFINITE`, `QUATERNION_ZERO`, `QUATERNION_UNNORMALIZED`,
`LOOP_POSITION`, `LOOP_ROTATION`. Warning codes: `QUATERNION_SIGN_FLIP`,
`LOOP_LINEAR_VELOCITY`, `LOOP_ANGULAR_VELOCITY`.

### FABRIK chain solving

Save as `chain.json`; run `arp-clone fabrik chain.json` or call `solve_fabrik`:

```json
{
  "positions": [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
  "target": [1, 1, 0],
  "tolerance": 0.0001,
  "max_iterations": 64
}
```

At least two finite joints with nonzero adjacent segment lengths are
required. The first joint stays fixed; lengths are preserved to floating-point
precision. `tolerance` defaults to `0.0001` and must be finite and positive;
`max_iterations` defaults to 64 and must be an integer from 1 to 10000.
Coordinates use a common caller-defined space and unit.

Output contains `positions`, `converged`, `iterations`, and `error` (distance
from the returned tip to the target). Unreachable targets yield the closest
reach-bound configuration; exhausted iterations return the current solution.
Both cases may report `converged: false` without failing the request. Direct
solutions use zero iterations; other iterations count backward/forward passes.
This solver has no angular limits, pole input, branching, or multiple effectors.

### Surface-geodesic skinning

Save as `mesh.json`; run `arp-clone bind-geodesic mesh.json` or call `bind_geodesic`:

```json
{
  "positions": [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
  "edges": [[0, 1], [1, 2]],
  "bones": [
    {"name": "left", "head": [0, 0, 0], "tail": [0, 0, 1]},
    {"name": "right", "head": [2, 0, 0], "tail": [2, 0, 1]}
  ],
  "max_influences": 4,
  "falloff": 2
}
```

- Supply undirected surface edges as pairs of integer vertex indices.
  Coordinates must be finite and share a common space. Bone names must be
  unique and nonblank, and head/tail endpoints must differ.
- For each bone, vertices tied for minimum distance to its segment seed a
  Dijkstra search, initialized with that distance. Edge costs are Euclidean
  lengths. No artificial edges connect disconnected components.
- Keep the nearest `max_influences` bones, breaking ties by name, then
  normalize inverse-distance weights using the `falloff` exponent. Retained
  zero-distance bones share mass equally. Defaults are 4 influences and
  falloff 2; limits are integer 1–32 and finite positive falloff.
- Output contains `method: "surface_geodesic"`, `vertex_count`, `weights`
  (per-vertex arrays of `[bone_name, weight]`), `unweighted_vertices`, and
  `warnings`. Unseeded components receive empty weights, not a nearest-bone
  fallback. Empty meshes are allowed.
- This is a supplied surface-graph method, not volumetric/voxel geodesic
  binding. Disconnected islands and surface shortcuts need asset-specific
  review. There is one Dijkstra search per bone; working memory is
  O(VK + V + E), where K is the influence limit.

### Clothing on a skinned body

Save as `garment.json`; run `arp-clone fit-clothing garment.json` (when the
garment sinks into the body), `transfer-weights`, then `clothing-stress` and
`cull-hidden` on the same kind of input (MCP: `fit_clothing`,
`transfer_weights_surface`, `clothing_stress`, `cull_hidden_faces`):

```json
{
  "body": {"positions": [[0, 0, 0]], "triangles": [[0, 1, 2]]},
  "body_weights": [[["upper_arm.l", 1.0]]],
  "cloth": {"positions": [[0, 0, 0]], "triangles": [[0, 1, 2]]},
  "cloth_weights": [[["upper_arm.l", 1.0]]],
  "bones": [{"name": "upper_arm.l", "parent": "spine", "head": [0, 0, 0], "tail": [0.3, 0, 0]}]
}
```

- `transfer-weights` needs `body`, `body_weights` and `cloth`; options are
  `max_normal_angle` (30), `max_distance` (5% of the body size) and
  `max_influences` (4, C0-continuous limit). A garment part with no accepted
  body point at all (flipped normals, far away) takes the closest body point
  and is listed in `fallback` with a warning.
- An inner surface is one whose normal ray meets the skin it sits on (no
  farther than twice its closest-body distance) and then the garment itself
  (the far side of a sleeve or skirt); `inner` counts them. A shrug's sleeve
  facing the torso across a gap is not one.
  Hem rings mix wall and rim normals and may be filled instead.
- `clothing-stress` needs `cloth_weights` and `bones` too. Generated poses
  bend about each bone's local X axis; pass `poses` (`bone`, `axis`,
  `angle_deg`) to choose them. It fails when more than `max_fraction`
  (0.002) of the garment goes deeper than `depth_tolerance` (0.2% of the body
  size). The CLI exits 1 on a fail; MCP returns the report with
  `pass: false`.
- The fill over loose parts is biharmonic (cotangent Laplacian with lumped
  area mass, solved directly by a banded Cholesky in reverse Cuthill-McKee
  order, or by conjugate gradient when too large), so weights blend smoothly
  into the matched region; values are clamped to 0..1 and renormalized.
- `transfer-weights` with `"mode": "strap"`, `bone_chain` (names, first to
  last) and `bones` gives each vertex the first and last bone of the chain,
  blended by its projection on the segment between their heads.
- Layers: instead of `cloth`/`cloth_weights`, give `garments`
  (`name`, `positions`, `triangles`, `weights`, `over`: names of the garments
  directly under it). Unknown names and cycles are errors. A garment vertex
  is under a lower garment when the closest point of that garment lies across
  its surface (within 5% of the body size) and is farther from the body than
  the vertex; this does not depend on normal orientation. Vertices already
  under at rest are reported as `rest_under` with a warning, not counted in
  the poses.
- Each pose entry has `garment`, `against` (`body` or a garment), `pose`,
  `bone`, `angle_deg`, `new_inside`, `fraction`, `max_depth`, `p99_depth`,
  `crossings`, `new_crossings` and `crossing_fraction`. A pose fails when
  either fraction exceeds `max_fraction`, so a coarse garment whose edge cuts
  a finger with no vertex inside still fails. Touching and coplanar contacts
  are not crossings: an edge that passes exactly through a vertex or edge of
  the other mesh (both meshes with a loop on the same plane) can be missed.
- Clip poses: `glb_path` and `clip` (CLI `--glb`, `--clip`) sample up to
  `max_frames` (24, first and last kept; 0 for every key time) of a skinned
  GLB's clip and pose the meshes by linear blend skinning with the joints'
  matrices (inverse bind matrices when the skin has them). Weight bone names
  must be joint names. `convert` maps GLB coordinates to the meshes': `auto`
  (default; whichever puts more joints inside the body bounds), `y_to_z`
  (standard Y-up glTF into auto-rig's Z-up space) or `none` (a `lampiao_gltf`
  skeleton export keeps Z-up numbers). `bones` is optional with a clip.
- `fit-clothing` takes `body` and `cloth` or `garments` (`name`, `positions`,
  `triangles`, `mode`: `cloth` or `rigid`, `over`). Options: `gap_ratio`
  (0.0015), `radius_ratio` (0.02, how far a push fades), `sweeps` (8).
  Coincident vertices (UV seams) move together. The CLI exits 1 when a vertex
  is left inside the body or under a lower layer. This is projection and smoothing, not a simulation: no
  self-collision.
- `cull-hidden` takes `covers` (`positions`, `triangles`, optional
  `weights`, `double_sided`). A single-sided garment hides only from the side
  it faces. Test poses run only when the body and every cover are weighted
  and `bones` is given. Nothing is deleted: the output is a list of faces.
- `inside-mesh` takes `mesh` and `points`; a winding number of 0.5 or more
  is inside. Ray parity and voxel flood fill (`evaluate_skinning`'s
  containment) leak on open meshes; this does not.

### Joint points to animation

`arp-clone pose-from-points points.json [--glb rig.glb --glb-out out.glb --clip walk]`
(MCP `pose_from_points` with `glb_path`, `out_path`, `clip`):

```json
{
  "bones": [{"name": "hips", "head": [0, 0, 1], "tail": [0, 0, 1.1]},
            {"name": "spine", "parent": "hips", "head": [0, 0, 1.1], "tail": [0, 0, 1.3]}],
  "frames": [{"hips": [0, 0, 1], "spine": [0, 0, 1.1], "spine:tail": [0, 0, 1.3]}],
  "map": {"pelvis": "hips"},
  "fps": 30, "up": "z", "smooth": 0.3, "max_step": 0
}
```

- A point named like a bone is its head; `bone:tail` is a tail (needed for
  leaves). `map` renames tracker points. `up: "y"` reads Y-up points.
- Rotations are pose-bone quaternions (x, y, z, w) relative to the rest
  pose; `residual_deg` is the angle left between each solved bone and its
  target. `smooth` lags fast motion; set 0 for raw frames.
- The GLB clip matches joints by name and reports `unmatched_bones`; the
  input GLB is not changed.

### CLI exit status versus MCP results

All three CLI commands accept `--out FILE`; otherwise the JSON report goes
to stdout. Invalid input fails with an error. A completed audit with errors
or binding with unweighted vertices writes its report **before exiting 1**.
Warnings-only audits and valid FABRIK results (even nonconverged) exit 0.

MCP returns `isError: true` for rejected input. The text of such a result is a JSON object
`{"ok": false, "code": "<module>.<reason>", "message": "...", "fix": "..."}`: `code` is stable for
programs to branch on (`mcp.unknown_tool`, `mcp.missing_argument`, `mcp.invalid_argument`, `io.file_not_found`,
`io.permission_denied`, `io.read_failed`, `io.write_failed`, `rig.unknown_preset`, `glb.invalid_input`,
`blender.unavailable`, and `<module>.invalid_input` for a bad input file, …), `message` is the error as written before codes existed, and `fix` says
what to change. Completed diagnostic reports
use `isError: false` even when `valid: false`, `converged: false`, or
`unweighted_vertices` is nonempty. Always inspect these fields before using
the result; successful transport is not a quality guarantee.
