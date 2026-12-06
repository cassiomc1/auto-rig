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

### Tools (23)

| Tool | Description |
|---|---|
| `list_catalog` | List all rig presets, export profiles (`dumal_gltf`, `lampiao_gltf`, `unity_humanoid`, `ue5_mannequin`, `godot_humanoid`, `vrm_humanoid`, `mixamo`, `universal`), and remap presets. |
| `generate_preset` | Generate a validated `RigDef` (`arpc.rig` v1) for `human` (with optional `spine_count` 1–64), `dog`, `horse`, `bird`, or `empty`. |
| `validate_rig` | Validate a `RigDef` JSON (inline or file path). |
| `derive_skeleton` | Run Match-to-Rig derivation: deform bones, control bones, IK chains, bone collections, bendy/additive/kilt/spline/breast metadata, and picker layout. |
| `solve_smart_markers` | Deterministic geometric Smart marker solver (no AI), with optional X-mirroring. |
| `auto_detect_joints` | Zero-marker deterministic humanoid joint detector from a 3D mesh point cloud (no AI), adapting to realistic and stylized/chibi proportions. |
| `detect_fingers` | Deterministic Voxel Centroid finger detection from 3D hand-surface points. |
| `derive_facial_rig` | Derive facial bones and shape keys (`BONES` / `SHAPE_KEYS` / `MIXED`) with per-feature toggles. |
| `clean_skin_weights` | Clean, limit to max influences (default 4), and normalize per-vertex weights. |
| `solve_two_bone_ik` | Analytic 2-bone IK + Soft IK target adjustment. |
| `auto_map_retarget` | Auto-map source skeleton bones (with Mixamo/CC4/Bip01/`Armature\|` namespace stripping + synonyms) or load built-in remap presets (`mixamo`, `rokoko`, `xsens`, `ue5_mannequin`, `unity_humanoid`, `cc4`). |
| `analyze_quickrig` | Analyze an external skeleton for Quick Rig conversion (mapped bones, limbs, orphans, twist scheme). |
| `get_export_profile` | Inspect an export profile (`dumal_gltf`, `lampiao_gltf`, `unity_humanoid`, `ue5_mannequin`, `godot_humanoid`, `vrm_humanoid`, `mixamo`, `universal`) and preview bone renames. |
| `export_skeleton_glb` | Export a glTF 2.0 `.glb` skeleton + `.manifest.json` sidecar. |
| `validate_glb` | Structurally validate any `.glb` file (header, chunks, JSON, skins, leaked `c_*`/`*_ref`/`mch_*` bones, optional `strict_lampiao` LINEAR check). |
| `list_animations` | List built-in procedural animation presets (`idle`, `walk`, `wave`, `jump`, `crouch`, `hero_aim`, `wing_flap`, `wing_glide`, `wing_fold`, `wing_unfold`, `wing_hover`) for multi-stage motion chaining. |
| `blender_auto_rig_one_click` | Zero-marker 1-click headless Blender pipeline: import any raw `.glb`/`.fbx`/`.obj`, auto-orient to `-Y`, normalize scale, geometrically place joints, bind with UV-seam-welded diffusion skinning, optionally chain multi-stage animations, and export to any profile. |
| `audit_rig` | Pure-Rust Rig Perfection Auditor (`G1`–`G6` quality gates: integrity, skeleton derivation, finite rolls, L/R symmetry, multi-engine GLB export, and optional skin-weight quality) with 0–100 score and recommendations. |
| `classify_creature` | Deterministic anatomy classifier from a 3D point cloud (`biped`, `quadruped`, `bird`, `serpentine`, `generic`) with ground-contact clusters and recommended preset. |
| `extract_curve_skeleton` | Extract a 1D curve-skeleton / medial-axis tree from any arbitrary 3D mesh point cloud (voxelization + Laplacian contraction + BFS tree + extremities). |
| `normalize_rig_pose` | Unfold an asymmetric or dynamically posed humanoid `RigDef` into a canonical A-Pose (`45°`) or T-Pose (`0°`) while preserving exact bone lengths. |
| `solve_foot_locking` | Anti-foot-sliding IK grounding solver that pins ground-contact foot frames and smoothly blends out on lift-off. |
| `blender_run_pipeline` | Optional headless Blender bridge: builds a live rig via `blender/arp_host`, binds a mesh (or procedural character), and exports a full skinned `.glb`/`.fbx`. |

### Resources (20)

- `arp://catalog`
- `arp://preset/{human|dog|horse|bird|empty}`
- `arp://profile/{dumal_gltf|lampiao_gltf|unity_humanoid|ue5_mannequin|godot_humanoid|vrm_humanoid|mixamo|universal}`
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
