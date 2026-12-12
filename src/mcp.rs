// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Universal Model Context Protocol (MCP) server over stdio (JSON-RPC 2.0).
//!
//! Works with any MCP-compatible AI agent (Antigravity, Claude Code, Claude
//! Desktop, Cursor, Windsurf, OpenAI Codex CLI, Gemini CLI, VS Code, Zed, ...).
//! Std-only, zero external dependencies, instant startup.
//!
//! Protocol: JSON-RPC 2.0 line-delimited frames on stdin/stdout (also accepts
//! `Content-Length:` framed input). Diagnostics go to stderr only.

use crate::audit;
use crate::export_profiles;
use crate::facial;
use crate::gltf::{
    sidecar_manifest, skeleton_glb, validate_glb_bytes, ActionRange, GlbValidationMode,
};
use crate::json::{self, Json};
use crate::kinematics;
use crate::mathx::Vec3;
use crate::presets;
use crate::psk;
use crate::quickrig;
use crate::remap;
use crate::rigdef::{FacialSettings, RigDef};
use crate::skeleton;
use crate::skeletonize;
use crate::skin;
use crate::skin_metrics;
use crate::smart::{self, Marker};
use crate::spring;
use std::io::{self, BufRead, Write};
use std::process::Command;

pub const SERVER_NAME: &str = "arp-clone";
pub const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";

fn obj(pairs: Vec<(&str, Json)>) -> Json {
    Json::obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn vec3_json(v: Vec3) -> Json {
    Json::Arr(vec![
        Json::num(v.x as f64),
        Json::num(v.y as f64),
        Json::num(v.z as f64),
    ])
}

fn parse_vec3(v: &Json, field: &str) -> Result<Vec3, String> {
    let arr = v
        .as_arr()
        .ok_or_else(|| format!("'{field}' must be an array [x, y, z]"))?;
    if arr.len() != 3 {
        return Err(format!("'{field}' must have 3 numeric components"));
    }
    Ok(Vec3::new(
        arr[0]
            .as_f64()
            .ok_or_else(|| format!("'{field}[0]' must be a number"))? as f32,
        arr[1]
            .as_f64()
            .ok_or_else(|| format!("'{field}[1]' must be a number"))? as f32,
        arr[2]
            .as_f64()
            .ok_or_else(|| format!("'{field}[2]' must be a number"))? as f32,
    ))
}

fn load_rig_from_args(args: &Json) -> Result<RigDef, String> {
    if let Some(rig_json) = args.get("rig_json") {
        if let Some(s) = rig_json.as_str() {
            return RigDef::from_json_str(s);
        }
        return RigDef::from_json(rig_json);
    }
    if let Some(path) = args.get("rig_path").and_then(|x| x.as_str()) {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read rig_path '{path}': {e}"))?;
        return RigDef::from_json_str(&content);
    }
    if let Some(preset) = args.get("preset").and_then(|x| x.as_str()) {
        let name = args
            .get("character_name")
            .and_then(|x| x.as_str())
            .unwrap_or("character1");
        return presets::by_name(preset, name);
    }
    Err("provide one of 'rig_json', 'rig_path', or 'preset'".into())
}

fn json_rpc_result(id: Json, result: Json) -> Json {
    obj(vec![
        ("jsonrpc", Json::s("2.0")),
        ("id", id),
        ("result", result),
    ])
}

fn json_rpc_error(id: Json, code: i64, message: &str) -> Json {
    obj(vec![
        ("jsonrpc", Json::s("2.0")),
        ("id", id),
        (
            "error",
            obj(vec![
                ("code", Json::num(code as f64)),
                ("message", Json::s(message)),
            ]),
        ),
    ])
}

fn tool_ok(payload: &Json) -> Json {
    obj(vec![
        (
            "content",
            Json::Arr(vec![obj(vec![
                ("type", Json::s("text")),
                ("text", Json::s(&json::stringify(payload))),
            ])]),
        ),
        ("isError", Json::Bool(false)),
    ])
}

fn tool_err(msg: &str) -> Json {
    obj(vec![
        (
            "content",
            Json::Arr(vec![obj(vec![
                ("type", Json::s("text")),
                ("text", Json::s(msg)),
            ])]),
        ),
        ("isError", Json::Bool(true)),
    ])
}

fn schema_obj(props: Vec<(&str, Json)>, required: &[&str]) -> Json {
    let mut pairs = vec![("type", Json::s("object")), ("properties", obj(props))];
    if !required.is_empty() {
        pairs.push((
            "required",
            Json::Arr(required.iter().map(|s| Json::s(s)).collect()),
        ));
    }
    obj(pairs)
}

fn prop_str(desc: &str) -> Json {
    obj(vec![
        ("type", Json::s("string")),
        ("description", Json::s(desc)),
    ])
}

fn prop_num(desc: &str) -> Json {
    obj(vec![
        ("type", Json::s("number")),
        ("description", Json::s(desc)),
    ])
}

fn prop_int(desc: &str) -> Json {
    obj(vec![
        ("type", Json::s("integer")),
        ("description", Json::s(desc)),
    ])
}

fn prop_bool(desc: &str) -> Json {
    obj(vec![
        ("type", Json::s("boolean")),
        ("description", Json::s(desc)),
    ])
}

fn prop_arr(desc: &str, item_type: &str) -> Json {
    obj(vec![
        ("type", Json::s("array")),
        ("description", Json::s(desc)),
        ("items", obj(vec![("type", Json::s(item_type))])),
    ])
}

fn prop_list(desc: &str, items: Json) -> Json {
    obj(vec![
        ("type", Json::s("array")),
        ("description", Json::s(desc)),
        ("items", items),
    ])
}

fn prop_vec3(desc: &str) -> Json {
    obj(vec![
        ("type", Json::s("array")),
        ("description", Json::s(desc)),
        ("items", obj(vec![("type", Json::s("number"))])),
        ("minItems", Json::num(3.0)),
        ("maxItems", Json::num(3.0)),
    ])
}

fn metric_mesh_schema() -> Json {
    schema_obj(
        vec![
            (
                "positions",
                prop_list("Mesh vertices", prop_vec3("Vertex position")),
            ),
            (
                "triangles",
                prop_list(
                    "Triangles as vertex index triples",
                    obj(vec![
                        ("type", Json::s("array")),
                        (
                            "items",
                            obj(vec![
                                ("type", Json::s("integer")),
                                ("minimum", Json::num(0.0)),
                            ]),
                        ),
                        ("minItems", Json::num(3.0)),
                        ("maxItems", Json::num(3.0)),
                    ]),
                ),
            ),
        ],
        &["positions", "triangles"],
    )
}

fn metric_bones_schema(desc: &str) -> Json {
    prop_list(
        desc,
        schema_obj(
            vec![
                ("name", prop_str("Unique bone name")),
                ("parent", prop_str("Optional parent bone name")),
                ("head", prop_vec3("Bone head")),
                ("tail", prop_vec3("Bone tail")),
            ],
            &["name", "head", "tail"],
        ),
    )
}

fn metric_thresholds_schema() -> Json {
    schema_obj(
        vec![
            (
                "max_influences",
                prop_int("Active influences allowed per vertex, 1..32 (default 4)"),
            ),
            (
                "max_uncovered_fraction",
                prop_num("Allowed fraction of vertices without a weight >= 0.1 (default 0)"),
            ),
            (
                "max_over_limit_fraction",
                prop_num("Allowed fraction of vertices over max_influences (default 0)"),
            ),
            (
                "min_bone_inside",
                prop_num("Minimum fraction of each bone inside the mesh (default 0.5)"),
            ),
            (
                "max_edge_stretch",
                prop_num("Maximum LBS edge stretch ratio (default 2.0)"),
            ),
            (
                "pose_angle",
                prop_num("Test pose bend angle in radians (default pi/4)"),
            ),
            (
                "max_j2j_normalized",
                prop_num("Maximum J2J distance over the reference diagonal (default 0.05)"),
            ),
            (
                "voxel_resolution",
                prop_int("Voxels along the longest axis, 8..256 (default 64)"),
            ),
        ],
        &[],
    )
}

fn tool_def(name: &str, description: &str, input_schema: Json) -> Json {
    obj(vec![
        ("name", Json::s(name)),
        ("description", Json::s(description)),
        ("inputSchema", input_schema),
    ])
}

pub fn tools_list() -> Json {
    let tools = vec![
        tool_def(
            "list_catalog",
            "List all built-in rig presets (human, dog, horse, bird, empty), export profiles (lampiao_gltf, unity_humanoid, ue5_mannequin, godot_humanoid, vrm_humanoid, mixamo, universal, unreal_psk), and retarget/remap presets (mixamo, rokoko, xsens, ue5_mannequin, unity_humanoid, cc4).",
            schema_obj(vec![], &[]),
        ),
        tool_def(
            "generate_preset",
            "Generate a validated RigDef JSON (schema arpc.rig v1) for a preset. Supports parameterized spine counts (1-64) for human rigs and optional saving to disk.",
            schema_obj(
                vec![
                    ("preset", prop_str("Preset name: human | dog | horse | bird | empty")),
                    ("character_name", prop_str("Character name (default: character1)")),
                    ("spine_count", prop_int("Optional spine bone count 1..64 (human preset only)")),
                    ("out_path", prop_str("Optional file path to write the RigDef JSON")),
                ],
                &["preset"],
            ),
        ),
        tool_def(
            "validate_rig",
            "Validate a RigDef JSON (inline object/string or file path) against arpc.rig v1 rules (schema, bone lengths, parent hierarchy, naming).",
            schema_obj(
                vec![
                    ("rig_json", obj(vec![("description", Json::s("RigDef JSON object or string"))])),
                    ("rig_path", prop_str("Path to a RigDef JSON file on disk")),
                ],
                &[],
            ),
        ),
        tool_def(
            "derive_skeleton",
            "Run Match-to-Rig derivation on a RigDef (or preset), returning deform bones, control bones, IK definitions, bone collections, bendy/additive/kilt/spline/breast metadata, and picker layout (arpc.skeleton JSON).",
            schema_obj(
                vec![
                    ("rig_json", obj(vec![("description", Json::s("RigDef JSON object or string"))])),
                    ("rig_path", prop_str("Path to a RigDef JSON file on disk")),
                    ("preset", prop_str("Or derive directly from a built-in preset name")),
                    ("character_name", prop_str("Character name when using preset")),
                    ("out_path", prop_str("Optional file path to write the derived skeleton JSON")),
                ],
                &[],
            ),
        ),
        tool_def(
            "solve_smart_markers",
            "Deterministically solve reference bone positions from Smart 3D markers (no AI). Supports optional X-mirroring (.l -> .r) and saving the solved RigDef.",
            schema_obj(
                vec![
                    ("preset", prop_str("Base template preset (default: human)")),
                    ("character_name", prop_str("Character name (default: character1)")),
                    ("mirror", prop_bool("Mirror .l markers to .r before solving (default: false)")),
                    (
                        "markers",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("List of marker objects: {joint, position:[x,y,z], normal?:[x,y,z], depth?:number, locked?:bool}")),
                        ]),
                    ),
                    ("out_path", prop_str("Optional file path to write the solved RigDef JSON")),
                ],
                &["markers"],
            ),
        ),
        tool_def(
            "detect_fingers",
            "Deterministic Voxel Centroid finger detection from 3D hand-surface points (no AI). Returns detected fingers with centroid, tip, direction, voxel_count, and is_thumb.",
            schema_obj(
                vec![
                    (
                        "points",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Array of [x, y, z] 3D surface points on the hand")),
                        ]),
                    ),
                    ("voxel_size", prop_num("Voxel grid resolution in meters (default: 0.008)")),
                    ("origin", prop_vec3("Wrist/palm origin [x, y, z] (default: [0,0,0])")),
                ],
                &["points"],
            ),
        ),
        tool_def(
            "derive_facial_rig",
            "Derive facial rig bones and shape keys for a RigDef with selectable mode (BONES, SHAPE_KEYS, MIXED) and per-feature toggles.",
            schema_obj(
                vec![
                    ("rig_json", obj(vec![("description", Json::s("RigDef JSON object or string"))])),
                    ("rig_path", prop_str("Path to a RigDef JSON file on disk")),
                    ("preset", prop_str("Or use a built-in preset (default: human)")),
                    ("mode", prop_str("BONES | SHAPE_KEYS | MIXED (default: MIXED)")),
                    (
                        "features",
                        prop_arr(
                            "Enabled facial features (Eyebrows, Eyes, Ears, Nose, Lips, Tongue, Teeth, Chin)",
                            "string",
                        ),
                    ),
                ],
                &[],
            ),
        ),
        tool_def(
            "clean_skin_weights",
            "Clean, limit to max_influences (default 4 for game engines), and normalize per-vertex skin weights.",
            schema_obj(
                vec![
                    (
                        "weights",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Array of vertices; each vertex is an array of [bone_name, weight] pairs")),
                        ]),
                    ),
                    ("threshold", prop_num("Minimum weight threshold to keep before limiting (default: 0.001)")),
                    ("max_influences", prop_int("Maximum bone influences per vertex (default: 4)")),
                ],
                &["weights"],
            ),
        ),
        tool_def(
            "audit_animation",
            "Audit sampled animation for invalid quaternions, sign flips and loop position/rotation/velocity seams. Quaternions use [x,y,z,w]; looping clips include a duplicated endpoint. Returns valid (false on errors) and severity-tagged issues; does not modify the clip.",
            schema_obj(
                vec![
                    ("times", prop_arr("Strictly increasing sample times in seconds (at least two)", "number")),
                    ("tracks", prop_list("Named tracks with positions and/or rotations, one sample per time", schema_obj(
                        vec![
                            ("name", prop_str("Track name")),
                            ("positions", prop_list("Translation samples in a consistent coordinate space", prop_vec3("Position"))),
                            ("rotations", prop_list("Quaternion samples [x,y,z,w]", obj(vec![
                                ("type", Json::s("array")),
                                ("items", obj(vec![("type", Json::s("number"))])),
                                ("minItems", Json::num(4.0)),
                                ("maxItems", Json::num(4.0)),
                            ]))),
                        ], &["name"]
                    ))),
                    ("looping", prop_bool("Check loop closure and endpoint velocities (default false)")),
                    ("style", prop_bool("Also return motion-craft notes in `style` (DEAD_HOLD, ABRUPT_START, ABRUPT_STOP, POP, LINEAR_MOTION with a hint each); they never make the audit invalid (default false)")),
                    ("position_tolerance", prop_num("Nonnegative loop position tolerance (default 0.001)")),
                    ("rotation_tolerance", prop_num("Nonnegative loop angle tolerance in radians (default 0.01)")),
                    ("velocity_tolerance", prop_num("Nonnegative seam velocity tolerance, units/s and radians/s (default 0.1)")),
                ],
                &["times", "tracks"],
            ),
        ),
        tool_def(
            "solve_fabrik",
            "Solve a single long IK chain with FABRIK, fixed root and preserved segment lengths (no joint limits). Returns positions, converged, iterations and target error; an unreachable target is not a tool error.",
            schema_obj(
                vec![
                    ("positions", prop_list("Ordered joint positions, at least two; no zero-length segments", prop_vec3("Joint position"))),
                    ("target", prop_vec3("End-effector target in the same coordinate space")),
                    ("tolerance", prop_num("Positive target distance tolerance (default 0.0001)")),
                    ("max_iterations", prop_int("Iteration budget, 1..10000 (default 64)")),
                ],
                &["positions", "target"],
            ),
        ),
        tool_def(
            "bind_geodesic",
            "Bind skin weights using shortest paths along mesh surface edges, not volumetric voxels. Each bone seeds its nearest vertices; disconnected unseeded components remain unweighted and are explicitly reported. Returns normalized top-K weights, unweighted_vertices and warnings.",
            schema_obj(
                vec![
                    ("positions", prop_list("Mesh vertices in the same coordinate space as bones", prop_vec3("Vertex position"))),
                    ("edges", prop_list("Undirected mesh edges [vertex_index,vertex_index]", obj(vec![
                        ("type", Json::s("array")),
                        ("items", obj(vec![("type", Json::s("integer")), ("minimum", Json::num(0.0))])),
                        ("minItems", Json::num(2.0)),
                        ("maxItems", Json::num(2.0)),
                    ]))),
                    ("bones", prop_list("Nonzero-length deform bone segments with unique names", schema_obj(
                        vec![
                            ("name", prop_str("Unique nonempty deform bone name")),
                            ("head", prop_vec3("Bone head")),
                            ("tail", prop_vec3("Bone tail")),
                        ], &["name", "head", "tail"]
                    ))),
                    ("max_influences", prop_int("Influences per vertex, 1..32 (default 4)")),
                    ("falloff", prop_num("Positive inverse-distance exponent (default 2)")),
                ],
                &["positions", "edges", "bones"],
            ),
        ),
        tool_def(
            "face_shapes",
            "Fill facial shape keys from a head's geometry (-Y front, +Z up): finds nose, lips, lip line, mouth corners, chin, jaw hinge and brow ridge with depth rays, then returns sparse per-vertex offsets for jaw_open, viseme_aa/ih/ou/ee/oh, mouth_smile, mouth_pout, chin_raise, brow_raise and brow_lower (the keys lampiao lipsync drives), plus fitted facial bone placements. Reports a closed (fused) mouth, which a host must cut along the returned seam, and keys it cannot make (blinks need eyelids). found=false with a reason when no face is found; nothing is guessed.",
            schema_obj(
                vec![
                    ("vertices", prop_list("Mesh vertices (world space: -Y is the face front, +Z up)", prop_vec3("Vertex position"))),
                    ("triangles", prop_list("Triangles as vertex index triples", obj(vec![
                        ("type", Json::s("array")),
                        ("items", obj(vec![("type", Json::s("integer")), ("minimum", Json::num(0.0))])),
                        ("minItems", Json::num(3.0)),
                        ("maxItems", Json::num(3.0)),
                    ]))),
                    ("head", schema_obj(vec![("head", prop_vec3("Head bone base")), ("tail", prop_vec3("Head bone top"))], &["head", "tail"])),
                    ("parts", schema_obj(vec![
                        ("upper_teeth", prop_list("Vertex indices of the upper teeth (stay still)", prop_int("Vertex index"))),
                        ("lower_teeth", prop_list("Vertex indices of the lower teeth (move with the jaw)", prop_int("Vertex index"))),
                        ("interior", prop_list("Vertex indices of the mouth interior", prop_int("Vertex index"))),
                    ], &[])),
                    ("keys", prop_list("Keys to make (default: all it can)", prop_str("Shape key name"))),
                    ("jaw_degrees", prop_num("jaw_open hinge angle in degrees, 1..40 (default 11)")),
                ],
                &["vertices", "triangles"],
            ),
        ),
        tool_def(
            "solve_two_bone_ik",
            "Analytically solve 2-bone IK joint position with optional Soft IK target compression.",
            schema_obj(
                vec![
                    ("root", prop_vec3("Chain root position [x, y, z]")),
                    ("target", prop_vec3("Requested IK target position [x, y, z]")),
                    ("pole", prop_vec3("Pole vector target position [x, y, z]")),
                    ("len1", prop_num("Upper bone length")),
                    ("len2", prop_num("Lower bone length")),
                    ("softness", prop_num("Soft IK factor 0.0..0.95 (default: 0.0 = hard IK)")),
                ],
                &["root", "target", "pole", "len1", "len2"],
            ),
        ),
        tool_def(
            "auto_map_retarget",
            "Auto-map source skeleton bone names onto target skeleton bones (with automatic Mixamo/CC4/Bip01/Armature| namespace stripping and synonym matching), or load a built-in remap preset.",
            schema_obj(
                vec![
                    ("preset", prop_str("Optional built-in remap preset: mixamo | rokoko | xsens | ue5_mannequin | unity_humanoid | cc4")),
                    ("source_bones", prop_arr("Source skeleton bone names (required when preset is not set)", "string")),
                    ("target_bones", prop_arr("Target skeleton bone names (defaults to human deform bones if omitted)", "string")),
                    ("strip_prefix", prop_str("Optional custom namespace prefix to strip from source_bones")),
                ],
                &[],
            ),
        ),
        tool_def(
            "analyze_quickrig",
            "Analyze an existing external skeleton's bone list (Mixamo, UE5, CC4, generic) for Quick Rig conversion: maps deform names, detects limbs, reports orphans, and determines twist scheme.",
            schema_obj(
                vec![("bones", prop_arr("List of bone names from the external armature", "string"))],
                &["bones"],
            ),
        ),
        tool_def(
            "get_export_profile",
            "Return an export profile JSON (schema arpc.export v1) and optionally preview how a list of bone names will be renamed under that profile.",
            schema_obj(
                vec![
                    ("profile", prop_str("Profile name: lampiao_gltf | unity_humanoid | ue5_mannequin | godot_humanoid | universal")),
                    ("preview_bones", prop_arr("Optional bone names to preview profile renaming", "string")),
                ],
                &["profile"],
            ),
        ),
        tool_def(
            "export_skeleton_glb",
            "Export a RigDef (or preset) to a glTF 2.0 skeleton .glb plus a .manifest.json sidecar for lampiao, Unity, UE5, Godot, or Universal.",
            schema_obj(
                vec![
                    ("rig_json", obj(vec![("description", Json::s("RigDef JSON object or string"))])),
                    ("rig_path", prop_str("Path to a RigDef JSON file on disk")),
                    ("preset", prop_str("Or export directly from a built-in preset name")),
                    ("character_name", prop_str("Character name when using preset")),
                    ("profile", prop_str("Export profile (default: lampiao_gltf)")),
                    ("out_path", prop_str("Output .glb file path")),
                    (
                        "actions",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Optional action ranges [{name, frame_start, frame_end}] for the sidecar manifest")),
                        ]),
                    ),
                ],
                &["out_path"],
            ),
        ),
        tool_def(
            "validate_glb",
            "Structurally validate a .glb file on disk (GLB 2.0 header, chunks, JSON, skins, leaked control/ref/mch bones, and optional strict lampiao LINEAR interpolation check).",
            schema_obj(
                vec![
                    ("glb_path", prop_str("Path to the .glb file to validate")),
                    ("strict_lampiao", prop_bool("Enforce LINEAR interpolation on all animation samplers (default: false)")),
                    ("clips", prop_arr("Required animation clips (exact name or the part after the last '|')", "string")),
                    ("bones", prop_arr("Required skin joint names", "string")),
                    ("min_rot_bones", prop_int("Joints whose rotation must change in each required clip (default 1 when clips are given)")),
                    (
                        "moving_groups",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Joint groups [{name, joints: [..]}]; each needs at least one rotating joint in every required clip (e.g. one group per leg)")),
                        ]),
                    ),
                    ("quadruped", prop_bool("Add the four quadruped legs (front.l, front.r, hind.l, hind.r) found from the skin joint names as moving groups, so a clip with a frozen leg fails (default: false)")),
                ],
                &["glb_path"],
            ),
        ),
        tool_def(
            "repair_loop",
            "Close the loop seam of cyclic clips in a .glb: spread the end-to-start difference over the last fraction of each channel (smoothstep), rewriting only BIN floats (LINEAR/STEP samplers). Reports the seam before repair, and warns when a rotation seam exceeds the largest key step (feet may slide in the window) or 3x it (likely not a whole cycle).",
            schema_obj(
                vec![
                    ("glb_path", prop_str("Input .glb")),
                    ("out_path", prop_str("Output .glb")),
                    ("clips", prop_arr("Clips to repair (exact name or the part after the last '|')", "string")),
                    ("fraction", prop_num("Fraction of the clip blended back, in (0, 0.5] (default 0.12)")),
                    ("translation", prop_str("keep (default; clips that travel), blend (in-place clips), or keep-travel (keep the travel along the clip's horizontal velocity, close the vertical bob and sideways drift: gallops and other bouncing gaits)")),
                    ("up", prop_vec3("Up axis in the node's parent space for keep-travel (default [0, 1, 0])")),
                ],
                &["glb_path", "out_path", "clips"],
            ),
        ),
        tool_def(
            "step_clips",
            "Re-time clips in a .glb \"on twos\" (every 2) or threes: each key takes the pose of the last hold boundary and the samplers become STEP, so the pose jumps every N frames and holds in between, the stepped look of drawn animation. Key times are kept; nodes in keep_smooth (often the root, so travel stays smooth), CUBICSPLINE samplers and keys sparser than one frame are left as they were and reported.",
            schema_obj(
                vec![
                    ("glb_path", prop_str("Input .glb")),
                    ("out_path", prop_str("Output .glb")),
                    ("clips", prop_arr("Clips to step (exact name or the part after the last '|')", "string")),
                    ("every", prop_num("Frames each pose holds, at least 2 (default 2)")),
                    ("fps", prop_num("Frame rate the holds count in (default: the clip's median key spacing)")),
                    ("keep_smooth", prop_arr("Node names left smooth", "string")),
                ],
                &["glb_path", "out_path", "clips"],
            ),
        ),
        tool_def(
            "state_machine",
            "Describe a character's clips as a neutral animation state machine JSON for a game engine (Godot AnimationTree, Unity Animator, or hand-written): states, parameters and transitions. Idle-like clips are the default, walk/run/sprint follow a speed parameter, fly/hover/glide/flap a flying flag, and one-shots (jump, wave, attack, or any clip whose end does not match its start) fire on their own trigger and return to the default. The GLB is not changed.",
            schema_obj(
                vec![
                    ("glb_path", prop_str("Input .glb")),
                    ("out_path", prop_str("Optional path to write the JSON")),
                    ("default", prop_str("Default state (clip name); default: the first idle-like clip")),
                    ("blend", prop_num("Cross-fade between loops in seconds (default 0.2; triggers use half)")),
                    ("contract", prop_str("Animation contract: an animation-contract.json path, or 'extras' for the GLB's animations[].extras. Its loop/speed_mps terms override the names and seams, and states list their events")),
                ],
                &["glb_path"],
            ),
        ),
        tool_def(
            "check_delivery",
            "Export round trip: read an exported .glb back against its sidecar manifest and animation contract (found next to it as <out>.manifest.json / <out>.animation-contract.json, or named). Checks mesh height within 1% (glTF Y up), nothing below the ground, skin joints equal to the manifest's, promised clips, contract event times and speeds, and SOCKET_<role>[.L|.R] attachment nodes: naming, joint parent, place and facing (Blender local +Y forward, +Z up).",
            schema_obj(
                vec![
                    ("glb_path", prop_str("Exported .glb")),
                    ("manifest", prop_str("Manifest JSON (default: <out>.manifest.json next to the GLB)")),
                    ("contract", prop_str("Animation contract JSON. Overrides the path relative to the manifest, or <out>.animation-contract.json when no path is declared")),
                    ("height", prop_num("Expected height in metres (default: the manifest's)")),
                    ("out_path", prop_str("Optional path to write the report")),
                ],
                &["glb_path"],
            ),
        ),
        tool_def(
            "anim_contract",
            "Check an animation contract (per clip: loop flag, authored speed_mps, named events in seconds such as hit, active_start, footstep.L) against the clips in a .glb. Reads animation-contract.json (the Blender host writes it from pose markers and the loop/speed_mps action properties) or the GLB's animations[].extras. Errors: clips missing from the file, events outside their clip; warnings: uncovered clips, lengths that disagree, loops whose end does not meet their start.",
            schema_obj(
                vec![
                    ("glb_path", prop_str("Input .glb")),
                    ("contract", prop_str("animation-contract.json path, or 'extras' (default)")),
                    ("out_path", prop_str("Optional path to write the report")),
                ],
                &["glb_path"],
            ),
        ),
        tool_def(
            "rezero_yaw",
            "Remove the frame-0 heading (twist about an axis in the parent space of one node, measured against the node's rest rotation, so a quadruped root lying along the spine works) from whole clips in a .glb, rotating that node's rotation and translation, so a clip that starts turned faces forward.",
            schema_obj(
                vec![
                    ("glb_path", prop_str("Input .glb")),
                    ("out_path", prop_str("Output .glb")),
                    ("clips", prop_arr("Clips to edit", "string")),
                    ("node", prop_str("Root/hips joint name")),
                    ("axis", prop_vec3("Up axis in the node's parent space (default [0, 1, 0])")),
                ],
                &["glb_path", "out_path", "clips", "node"],
            ),
        ),
        tool_def(
            "auto_detect_joints",
            "Zero-marker deterministic humanoid joint detector from a 3D mesh point cloud (no AI). Adapts to both realistic and stylized/chibi proportions and returns Smart markers ready for solve_smart_markers.",
            schema_obj(
                vec![(
                    "points",
                    obj(vec![
                        ("type", Json::s("array")),
                        ("description", Json::s("Array of [x, y, z] 3D mesh surface points (+Z up, facing -Y)")),
                    ]),
                )],
                &["points"],
            ),
        ),
        tool_def(
            "list_animations",
            "List all built-in one-click procedural animation presets (idle, walk, wave, jump, crouch, hero_aim, wing_flap, wing_glide, wing_fold, wing_unfold, wing_hover) supported by multi-stage motion chaining.",
            schema_obj(vec![], &[]),
        ),
        tool_def(
            "blender_auto_rig_one_click",
            "Zero-marker 1-click auto-rig pipeline via headless Blender: imports any raw .glb/.fbx/.obj, auto-orients to -Y, normalizes scale, geometrically places human reference bones, binds with UV-seam-welded diffusion skinning (100% coverage, <=4 influences), optionally chains multi-stage animations (e.g. ['idle','wave','walk']), and exports for lampiao_gltf, unity_humanoid, ue5_mannequin, godot_humanoid, vrm_humanoid, or mixamo.",
            schema_obj(
                vec![
                    ("input_mesh", prop_str("Path to input .glb, .gltf, .fbx, or .obj mesh")),
                    ("out_path", prop_str("Output .glb or .fbx file path")),
                    ("profile", prop_str("Export profile: lampiao_gltf | unity_humanoid | ue5_mannequin | godot_humanoid | vrm_humanoid | mixamo | universal (default: lampiao_gltf)")),
                    ("animations", prop_arr("Optional multi-stage animation sequence to chain & bake (idle, walk, wave, jump, crouch, hero_aim)", "string")),
                    ("target_height", prop_num("Normalized character height in meters (default: 1.75)")),
                    ("anticipation", prop_num("0..1: one-shots move a little the other way before the action (default 0; not jump/crouch)")),
                    ("overshoot", prop_num("0..1: one-shots run a little past their end pose and settle (default 0; not jump/crouch)")),
                    ("follow_through", prop_num("0..1: spine, head, forearms and wing tips trail their parents (default 0)")),
                    ("blender_bin", prop_str("Optional blender executable path (default: 'blender')")),
                ],
                &["input_mesh", "out_path"],
            ),
        ),
        tool_def(
            "audit_rig",
            "Run the pure-Rust Rig Perfection Auditor returning a 0..100 score and actionable recommendations. Always: G1 RigDef integrity, G2 skeleton derivation, G3 finite rolls, G4 L/R symmetry, G5 multi-engine GLB export. With weights: G6 weight normalization and G7 active support (no vertex without a weight >= 0.1, none with more than max_influences such weights). With mesh: G8 bone containment in the voxelized solid mesh. With mesh + weights: G9 deformation smoothness (worst LBS edge stretch under per-joint test poses). With a reference rig: G10 skeleton Chamfer J2J/J2B/B2B.",
            schema_obj(
                vec![
                    ("rig_json", obj(vec![("description", Json::s("RigDef JSON object or string"))])),
                    ("rig_path", prop_str("Path to a RigDef JSON file on disk")),
                    ("preset", prop_str("Or audit a built-in preset directly")),
                    ("character_name", prop_str("Character name when using preset")),
                    (
                        "weights",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Optional array of per-vertex [[bone_name, weight], ...] pairs to include G6 skin-weight quality gate")),
                        ]),
                    ),
                    ("mesh", metric_mesh_schema()),
                    ("reference_rig_json", obj(vec![("description", Json::s("Reference RigDef JSON object or string for G10"))])),
                    ("reference_preset", prop_str("Or a built-in preset as the G10 reference")),
                    ("thresholds", metric_thresholds_schema()),
                ],
                &[],
            ),
        ),
        tool_def(
            "transfer_weights_surface",
            "Skin a garment (jacket, armor, hair) from the body it sits on: each garment vertex takes the barycentric blend of the body triangle under its closest point, accepted only when the body normal is within max_normal_angle of the garment normal (so a sleeve does not pull torso weight); the inside of a thick garment (its normal ray meets the body, then the garment again) is tested with the flipped normal so it takes the skin it covers; vertices with no accepted donor (loose hems) are filled by a cotangent biharmonic solve over the garment surface. Parts with no donor at all fall back to the closest body point and are reported. mode=strap (belts, straps) instead blends the first and last bone of bone_chain by position along the segment between their heads.",
            schema_obj(
                vec![
                    ("body", metric_mesh_schema()),
                    ("body_weights", obj(vec![
                        ("type", Json::s("array")),
                        ("description", Json::s("Per-body-vertex [[bone, weight], ...] arrays")),
                    ])),
                    ("cloth", metric_mesh_schema()),
                    ("max_normal_angle", prop_num("Largest normal difference in degrees (default 30)")),
                    ("max_distance", prop_num("Search radius (default 5% of the body size)")),
                    ("max_influences", prop_int("Influences per vertex, 1..32 (default 4)")),
                    ("mode", prop_str("surface (default) or strap")),
                    ("bone_chain", prop_list("Strap mode: bone names from one end of the strap to the other", prop_str("Bone name"))),
                    ("bones", metric_bones_schema("Strap mode: bones with heads in mesh space")),
                ],
                &["cloth"],
            ),
        ),
        tool_def(
            "clothing_stress",
            "Stress-pose skinned garments: bend each joint that moves them by +/-angle (about the bone's local X), or play the frames of a GLB clip (glb_path + clip), skin body and garments, and count garment vertices that newly enter the posed body (generalized winding number, so open bodies work) deeper than depth_tolerance, with max and p99 depth, plus garment triangles that newly cross the body (exact triangle-triangle test: an edge cutting through with no vertex inside). With garments[].over, each garment is also checked against the garments under it. pass=false when any pose exceeds max_fraction of a garment's vertices or triangles.",
            schema_obj(
                vec![
                    ("body", metric_mesh_schema()),
                    ("body_weights", obj(vec![
                        ("type", Json::s("array")),
                        ("description", Json::s("Per-body-vertex [[bone, weight], ...] arrays")),
                    ])),
                    ("cloth", metric_mesh_schema()),
                    ("cloth_weights", obj(vec![
                        ("type", Json::s("array")),
                        ("description", Json::s("Per-garment-vertex [[bone, weight], ...] arrays")),
                    ])),
                    ("bones", metric_bones_schema("Deform bones in mesh space")),
                    ("angle", prop_num("Bend in degrees (default 45)")),
                    ("max_fraction", prop_num("Allowed fraction of crossing garment vertices per pose (default 0.002)")),
                    ("depth_tolerance", prop_num("Depth counted as touching, not crossing (default 0.2% of the body size)")),
                    ("poses", prop_list("Explicit poses instead of the generated ones", schema_obj(vec![
                        ("bone", prop_str("Bone to rotate (with its descendants)")),
                        ("axis", prop_vec3("Rotation axis")),
                        ("angle_deg", prop_num("Angle in degrees")),
                    ], &["bone", "axis", "angle_deg"]))),
                    ("garments", prop_list("Layered garments instead of cloth/cloth_weights", schema_obj(vec![
                        ("name", prop_str("Unique garment name")),
                        ("positions", obj(vec![("type", Json::s("array")), ("description", Json::s("[[x,y,z],...]"))])),
                        ("triangles", obj(vec![("type", Json::s("array")), ("description", Json::s("[[a,b,c],...]"))])),
                        ("weights", obj(vec![("type", Json::s("array")), ("description", Json::s("Per-vertex [[bone, weight], ...] arrays"))])),
                        ("over", prop_list("Garments directly under this one", prop_str("Garment name"))),
                    ], &["name", "positions", "triangles", "weights"]))),
                    ("glb_path", prop_str("GLB whose clip frames are added as test poses")),
                    ("clip", prop_str("Clip name in that GLB")),
                    ("max_frames", prop_int("Frames sampled from the clip, keeping first and last (default 24, 0 = every key time)")),
                    ("convert", prop_str("GLB to mesh coordinates: auto (default: whichever puts more joints inside the body bounds), y_to_z (standard Y-up glTF into auto-rig's Z-up space) or none (meshes already in the GLB's coordinates, as with a lampiao_gltf skeleton export)")),
                ],
                &["body", "body_weights"],
            ),
        ),
        tool_def(
            "fit_clothing",
            "Push garments out of the body and out of the garments under them (no simulation). Vertices inside the body or closer than half the gap (gap: 0.15% of the body size by default) are pinned to the closest body point plus the gap; the rest follow a smooth displacement that fades over radius_ratio of the body size, so far vertices stay. Coincident vertices (UV seams) move together. mode=rigid moves each connected part by one translation (at most 6% of its size). Garments are fitted under layers first. Reports vertices inside before and after, crossing triangles before and after, p95 edge strain and the largest move; if the fit crosses more triangles than the input, the input is returned with a warning.",
            schema_obj(
                vec![
                    ("body", metric_mesh_schema()),
                    ("cloth", metric_mesh_schema()),
                    ("garments", prop_list("Garments instead of cloth", schema_obj(vec![
                        ("name", prop_str("Unique garment name")),
                        ("positions", obj(vec![("type", Json::s("array")), ("description", Json::s("[[x,y,z],...]"))])),
                        ("triangles", obj(vec![("type", Json::s("array")), ("description", Json::s("[[a,b,c],...]"))])),
                        ("mode", prop_str("cloth (default) or rigid")),
                        ("over", prop_list("Garments directly under this one", prop_str("Garment name"))),
                    ], &["name", "positions", "triangles"]))),
                    ("gap_ratio", prop_num("Clearance as a fraction of the body size (default 0.0015)")),
                    ("radius_ratio", prop_num("Fade distance of a push as a fraction of the body size (default 0.02)")),
                    ("sweeps", prop_int("Detection rounds, 1..64 (default 8)")),
                ],
                &["body"],
            ),
        ),
        tool_def(
            "cull_hidden_faces",
            "Body faces hidden under garments: a face is listed only when rays from its centre and three near-corner samples, in a cone around its normal, all hit a garment within max_distance, at rest and (when everything is weighted and bones are given) in every +/-angle test pose of the joints that move the garments. Single-sided garments cover only with faces turned toward the viewer. Rays are samples, not a proof of visibility.",
            schema_obj(
                vec![
                    ("body", metric_mesh_schema()),
                    ("body_weights", obj(vec![
                        ("type", Json::s("array")),
                        ("description", Json::s("Optional per-body-vertex weights (enables test poses)")),
                    ])),
                    ("covers", prop_list("Garments", schema_obj(vec![
                        ("positions", prop_list("Vertices", prop_vec3("Vertex"))),
                        ("triangles", prop_list("Triangles", prop_arr("Vertex index triple", "integer"))),
                        ("weights", obj(vec![
                        ("type", Json::s("array")),
                        ("description", Json::s("Optional per-vertex weights")),
                    ])),
                        ("double_sided", prop_bool("Rendered from both sides (default false)")),
                    ], &["positions", "triangles"]))),
                    ("bones", metric_bones_schema("Deform bones, for test poses")),
                    ("angle", prop_num("Bend in degrees (default 45)")),
                    ("max_distance", prop_num("Ray range (default 4% of the body size)")),
                    ("cone", prop_num("Cone half-angle in degrees (default 35)")),
                ],
                &["body", "covers"],
            ),
        ),
        tool_def(
            "inside_mesh",
            "Inside/outside test of points against a triangle mesh by generalized winding number (works for open, non-manifold and multi-shell meshes; BVH with dipole far field). Returns inside flags, winding numbers and the mesh's open-edge count.",
            schema_obj(
                vec![
                    ("mesh", metric_mesh_schema()),
                    ("points", prop_list("Query points", prop_vec3("Point"))),
                ],
                &["mesh", "points"],
            ),
        ),
        tool_def(
            "pose_from_points",
            "Drive a skeleton from 3D joint positions per frame (pose trackers, optical mocap CSV): per bone, the swing aims its main child at the target and the twist comes in closed form from the other children or the grandchild that shows the knee/elbow bend; rotations are made continuous, optionally rate-limited and zero-phase smoothed. Returns pose-bone rotations (x,y,z,w, Blender rotation_quaternion convention), the root translation, the measured scale and the angular residual. With glb_path and out_path, writes the rig GLB with the motion added as a clip (nodes matched by bone name).",
            schema_obj(
                vec![
                    ("bones", prop_list("Rest skeleton, +Z up", schema_obj(vec![
                        ("name", prop_str("Bone name")),
                        ("parent", prop_str("Parent bone name")),
                        ("head", prop_vec3("Rest head")),
                        ("tail", prop_vec3("Rest tail")),
                        ("roll", prop_num("Roll in radians (default 0)")),
                    ], &["name", "head", "tail"]))),
                    ("frames", obj(vec![
                        ("type", Json::s("array")),
                        ("description", Json::s("One object per frame: {point_name: [x, y, z]}")),
                    ])),
                    ("map", obj(vec![
                        ("type", Json::s("object")),
                        ("description", Json::s("point_name -> bone (its head) or bone:tail; points named like bones need no entry")),
                    ])),
                    ("fps", prop_num("Frames per second (default 30)")),
                    ("up", prop_str("Up axis of the points: z (default) or y")),
                    ("smooth", prop_num("0..0.95 smoothing (default 0.3)")),
                    ("max_step", prop_num("Largest rotation per frame in degrees (default 0, off)")),
                    ("scale", prop_num("Point units to rig units for the root translation (default: measured)")),
                    ("glb_path", prop_str("Optional rig .glb to add the clip to")),
                    ("out_path", prop_str("Output .glb (with glb_path)")),
                    ("clip", prop_str("Clip name (default points)")),
                ],
                &["bones", "frames"],
            ),
        ),
        tool_def(
            "fit_template",
            "Opt-in starting rig: fit a preset's reference bones onto a mesh by similarity alignment (Umeyama least squares inside ICP) against the mesh's curve skeleton, starting from 3+ landmark pairs when given (kept in every step) or the bounding box. Rotation is about +Z unless free. Returns the moved rig JSON and the fit (scale, rotation, translation, RMS before/after, landmark RMS).",
            schema_obj(
                vec![
                    ("points", prop_arr("Mesh surface points [[x,y,z],...], +Z up", "array")),
                    ("targets", prop_arr("Centreline points to fit to instead of the extracted curve skeleton", "array")),
                    ("preset", prop_str("human (default), dog, horse or bird")),
                    ("landmarks", obj(vec![("type", Json::s("object")), ("description", Json::s("Reference bone name -> [x,y,z] (its head; 'name:tail' for its tail), e.g. head_ref.x, hand_ref.l"))])),
                    ("voxel", prop_num("Curve-skeleton voxel size (default 3% of the mesh height)")),
                    ("free", prop_bool("Allow any rotation (default: turn about +Z only)")),
                ],
                &[],
            ),
        ),
        tool_def(
            "pose_sheet",
            "Extreme-pose sheet for a skinned mesh: poses the rig family's hardest poses (human: arms overhead, elbows and knees fully bent, wrists bent, crouch, legs split; quadruped: front and hind legs folded, sit, neck down, tail curled; bird: wings folded and raised, neck down, knees bent) through linear-blend skinning and reports how much volume each bent joint keeps (loss above 0.15 thins, above 0.3 collapses), edge stretch and whole-mesh volume change. Poses whose bones are missing are listed as skipped. Complements evaluate_skinning.",
            schema_obj(
                vec![
                    ("bones", metric_bones_schema("Deform bones in mesh space (+Z up, -Y forward)")),
                    ("weights", obj(vec![
                        ("type", Json::s("array")),
                        ("description", Json::s("Per-vertex [[bone_name, weight], ...] arrays, aligned with mesh.positions")),
                    ])),
                    ("mesh", metric_mesh_schema()),
                    ("family", prop_str("human, quadruped or bird (default: from the bone names)")),
                ],
                &["bones", "weights", "mesh"],
            ),
        ),
        tool_def(
            "evaluate_skinning",
            "Deterministic SkinTokens-style rig metrics on raw data: active support (R_z: vertices without a weight >= 0.1; R_m: vertices over the influence limit), bone containment in the voxelized solid mesh, LBS deformation stretch under per-joint test poses, and skeleton Chamfer J2J/J2B/B2B against reference_bones. Each metric runs when its inputs are present; the rest are listed in 'skipped'.",
            schema_obj(
                vec![
                    ("bones", metric_bones_schema("Deform bones in mesh space")),
                    ("weights", obj(vec![
                        ("type", Json::s("array")),
                        ("description", Json::s("Per-vertex [[bone_name, weight], ...] arrays, aligned with mesh.positions")),
                    ])),
                    ("mesh", metric_mesh_schema()),
                    ("reference_bones", metric_bones_schema("Reference skeleton for Chamfer distances")),
                    ("thresholds", metric_thresholds_schema()),
                ],
                &[],
            ),
        ),
        tool_def(
            "simulate_spring_chain",
            "Simulate a spring-bone chain (hair, cape, tail) for baking: Verlet step with exact segment lengths, sphere/capsule colliders (static or per-frame) so the chain does not pass through the body, pre-roll, and loop mode (pre-roll wraps the cycle and the last loop_blend frames ease into frame 0). Returns per-frame world positions, contact count and the deepest remaining penetration.",
            schema_obj(
                vec![
                    ("root_trajectory", prop_list("Chain root world position per frame", prop_vec3("Root position"))),
                    ("rest_offsets", prop_list("Static rest segment vectors from each node to the next", prop_vec3("Segment"))),
                    ("offset_frames", prop_list("Or animated rest segments: one list of segment vectors per frame", prop_list("Segments of one frame", prop_vec3("Segment")))),
                    ("colliders", prop_list("Collision shapes", schema_obj(
                        vec![
                            ("shape", prop_str("sphere (default) | capsule")),
                            ("radius", prop_num("Collider radius")),
                            ("center", prop_vec3("Sphere center")),
                            ("a", prop_vec3("Capsule segment start")),
                            ("b", prop_vec3("Capsule segment end")),
                            ("frames", obj(vec![
                                ("type", Json::s("array")),
                                ("description", Json::s("Optional per-frame states ({center} or {a,b}, optionally radius) overriding the static fields; length must equal the frame count")),
                            ])),
                        ],
                        &["radius"],
                    ))),
                    ("stiffness", prop_num("Pull towards the rest target per step, 0..1 (default 0.2)")),
                    ("damping", prop_num("Velocity loss per step, 0..0.99 (default 0.1)")),
                    ("gravity", prop_vec3("Gravity vector (default [0,0,-9.81])")),
                    ("dt", prop_num("Time step in seconds (default 1/30)")),
                    ("node_radius", prop_num("Collision radius of every chain node (default 0)")),
                    ("friction", prop_num("Velocity kept along a contact, 0..1 (default 0.5)")),
                    ("preroll", prop_int("Frames simulated before the first recorded frame (default 0)")),
                    ("looping", prop_bool("Treat the trajectory as a cycle (default false)")),
                    ("loop_blend", prop_int("Frames at the loop end eased into frame 0 (default 0)")),
                    ("iterations", prop_int("Collision/length passes per node, 1..32 (default 3)")),
                ],
                &["root_trajectory"],
            ),
        ),
        tool_def(
            "export_skeleton_psk",
            "Write an Unreal ActorX PSK skeletal mesh from a rig's deform skeleton (unreal_psk profile: UE5 mannequin names, x100 units). With mesh + weights the mesh is bound; without, a dummy triangle on the root keeps Unreal's importer happy. Optionally also writes a rest-pose PSA next to it.",
            schema_obj(
                vec![
                    ("rig_json", obj(vec![("description", Json::s("RigDef JSON object or string"))])),
                    ("rig_path", prop_str("Path to a RigDef JSON file")),
                    ("preset", prop_str("Or a built-in preset")),
                    ("character_name", prop_str("Character name when using preset")),
                    ("out_path", prop_str("Output .psk path")),
                    ("profile", prop_str("Export profile for bone names (default unreal_psk)")),
                    ("unit_scale", prop_num("Position scale (default from profile: 100, meters to cm)")),
                    ("mesh", metric_mesh_schema()),
                    ("weights", obj(vec![
                        ("type", Json::s("array")),
                        ("description", Json::s("Per-vertex [[deform_bone, weight], ...] arrays, required with mesh")),
                    ])),
                    ("material", prop_str("Material name for the mesh (default 'material')")),
                    ("rest_psa_frames", prop_int("If set, also write <name>.psa with a rest-pose sequence of this many frames")),
                ],
                &["out_path"],
            ),
        ),
        tool_def(
            "validate_psk",
            "Parse a PSK or PSA file and report its chunks (id, TypeFlag, record size and count), bones, mesh counts or sequences; any structural problem is returned as an error.",
            schema_obj(vec![("path", prop_str("Path to a .psk or .psa file"))], &["path"]),
        ),
        tool_def(
            "classify_creature",
            "Deterministic anatomy classifier from a 3D mesh point cloud (no AI): classifies as biped, quadruped, bird, serpentine, or generic, detects ground-contact clusters, and recommends a rig preset. Quadrupeds are found at any heading from four paws in a front and a hind left/right pair, with dog or horse recommended from the back height and the measurement (paws, heading, belly/back heights) returned.",
            schema_obj(
                vec![(
                    "points",
                    obj(vec![
                        ("type", Json::s("array")),
                        ("description", Json::s("Array of [x, y, z] 3D mesh surface points (+Z up)")),
                    ]),
                )],
                &["points"],
            ),
        ),
        tool_def(
            "fit_quadruped",
            "Zero-marker quadruped auto-rig from a dense mesh point cloud (+Z up, any heading; no AI): finds the body axis, head end and four paws (ignoring a muzzle or tail touching the ground), then fits the Dog or Horse template so each leg reaches its paw and the spine sits inside the trunk. Returns the rig in the template frame (facing -Y) plus origin and heading_deg to place it on the mesh (world = origin + Rz(heading) * rig).",
            schema_obj(
                vec![
                    (
                        "points",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Array of [x, y, z] mesh surface points (+Z up, meters); a few thousand or more")),
                        ]),
                    ),
                    ("preset", prop_str("dog | horse (default: recommended from the back height; horse from 1.0 m)")),
                ],
                &["points"],
            ),
        ),
        tool_def(
            "extract_curve_skeleton",
            "Extract a deterministic 1D curve-skeleton / medial-axis tree from any arbitrary 3D mesh point cloud (26-connected voxel graph + Laplacian contraction + BFS tree + extremity detection).",
            schema_obj(
                vec![
                    (
                        "points",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Array of [x, y, z] 3D mesh surface points")),
                        ]),
                    ),
                    ("voxel_size", prop_num("Voxel grid resolution in meters (default: 0.06)")),
                ],
                &["points"],
            ),
        ),
        tool_def(
            "normalize_rig_pose",
            "Unfold an asymmetric or dynamically posed humanoid RigDef into a canonical A-Pose (default 45 deg) or T-Pose (0 deg) while preserving exact bone lengths.",
            schema_obj(
                vec![
                    ("rig_json", obj(vec![("description", Json::s("RigDef JSON object or string"))])),
                    ("rig_path", prop_str("Path to a RigDef JSON file on disk")),
                    ("preset", prop_str("Or normalize a built-in preset")),
                    ("arm_angle_deg", prop_num("Target arm abduction angle below horizontal in degrees (default: 45.0 = A-Pose; 0.0 = T-Pose)")),
                    ("out_path", prop_str("Optional file path to write the normalized RigDef JSON")),
                ],
                &[],
            ),
        ),
        tool_def(
            "solve_foot_locking",
            "Anti-foot-sliding IK grounding solver: pins foot positions that are near the ground plane with low horizontal velocity and smoothly blends out on lift-off.",
            schema_obj(
                vec![
                    (
                        "positions",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Per-frame foot world positions [[x, y, z], ...]")),
                        ]),
                    ),
                    ("ground_z", prop_num("Ground plane height in Z (default: 0.0)")),
                    ("lock_height_threshold", prop_num("Max height above ground_z to lock (default: 0.03)")),
                    ("lock_vel_threshold", prop_num("Max horizontal XY speed per frame to lock (default: 0.03)")),
                    ("blend_frames", prop_int("Smoothstep blend-out frames on lift-off (default: 3)")),
                ],
                &["positions"],
            ),
        ),
        tool_def(
            "blender_run_pipeline",
            "Optional headless Blender bridge: if 'blender' is installed on the host, builds a live rig from a preset (or optional input mesh), binds with heat/voxel skinning, and exports a full skinned GLB/FBX with optional baked animations.",
            schema_obj(
                vec![
                    ("preset", prop_str("Rig preset: human | dog | horse | bird | empty (default: human)")),
                    ("profile", prop_str("Export profile: lampiao_gltf | unity_humanoid | ue5_mannequin | godot_humanoid | universal (default: lampiao_gltf)")),
                    ("out_path", prop_str("Output .glb or .fbx file path")),
                    ("input_mesh", prop_str("Optional .glb/.gltf/.fbx/.obj mesh path to import and auto-bind (uses procedural character if omitted)")),
                    ("spine_count", prop_int("Optional spine count 1..64 for human preset")),
                    ("bake", prop_bool("Bake animation during export (default: false)")),
                    ("root_motion", prop_bool("Extract root motion onto armature object (default: false)")),
                    ("blender_bin", prop_str("Optional path to blender binary (default: 'blender' on PATH)")),
                ],
                &["out_path"],
            ),
        ),
    ];
    obj(vec![("tools", Json::Arr(tools))])
}

pub fn resources_list() -> Json {
    let mut resources = vec![obj(vec![
        ("uri", Json::s("arp://catalog")),
        ("name", Json::s("Auto-Rig Catalog")),
        (
            "description",
            Json::s("All built-in rig presets, export profiles, and remap presets"),
        ),
        ("mimeType", Json::s("application/json")),
    ])];
    for p in presets::PRESET_NAMES {
        resources.push(obj(vec![
            ("uri", Json::s(&format!("arp://preset/{p}"))),
            ("name", Json::s(&format!("Preset: {p}"))),
            (
                "description",
                Json::s(&format!("Built-in RigDef JSON (arpc.rig v1) for '{p}'")),
            ),
            ("mimeType", Json::s("application/json")),
        ]));
    }
    for prof in export_profiles::PROFILE_NAMES {
        resources.push(obj(vec![
            ("uri", Json::s(&format!("arp://profile/{prof}"))),
            ("name", Json::s(&format!("Export Profile: {prof}"))),
            (
                "description",
                Json::s(&format!("Built-in ExportProfile JSON for '{prof}'")),
            ),
            ("mimeType", Json::s("application/json")),
        ]));
    }
    for rp in remap::REMAP_PRESETS {
        resources.push(obj(vec![
            ("uri", Json::s(&format!("arp://remap-preset/{rp}"))),
            ("name", Json::s(&format!("Remap Preset: {rp}"))),
            (
                "description",
                Json::s(&format!("Built-in retarget bone map preset for '{rp}'")),
            ),
            ("mimeType", Json::s("application/json")),
        ]));
    }
    obj(vec![("resources", Json::Arr(resources))])
}

pub fn read_resource(uri: &str) -> Result<Json, String> {
    let body = if uri == "arp://catalog" {
        catalog_json()
    } else if let Some(p) = uri.strip_prefix("arp://preset/") {
        presets::by_name(p, "character1")?.to_json()
    } else if let Some(prof) = uri.strip_prefix("arp://profile/") {
        export_profiles::builtin(prof)?.to_json()
    } else if let Some(rp) = uri.strip_prefix("arp://remap-preset/") {
        remap::preset_to_json(rp)?
    } else {
        return Err(format!("unknown resource URI '{uri}'"));
    };
    Ok(obj(vec![(
        "contents",
        Json::Arr(vec![obj(vec![
            ("uri", Json::s(uri)),
            ("mimeType", Json::s("application/json")),
            ("text", Json::s(&json::stringify(&body))),
        ])]),
    )]))
}

pub fn prompts_list() -> Json {
    let prompts = vec![
        obj(vec![
            ("name", Json::s("rig_character")),
            (
                "description",
                Json::s("Guided end-to-end workflow to rig a character, derive deform/control bones, export for a target engine, and validate the GLB."),
            ),
            (
                "arguments",
                Json::Arr(vec![
                    obj(vec![
                        ("name", Json::s("preset")),
                        ("description", Json::s("human | dog | horse | bird | empty")),
                        ("required", Json::Bool(false)),
                    ]),
                    obj(vec![
                        ("name", Json::s("profile")),
                        ("description", Json::s("lampiao_gltf | unity_humanoid | ue5_mannequin | godot_humanoid | universal")),
                        ("required", Json::Bool(false)),
                    ]),
                ]),
            ),
        ]),
        obj(vec![
            ("name", Json::s("retarget_mocap")),
            (
                "description",
                Json::s("Guided workflow to map and retarget mocap animations (Mixamo, Rokoko, XSens, UE5, CC4) onto an arp-clone rig."),
            ),
            (
                "arguments",
                Json::Arr(vec![obj(vec![
                    ("name", Json::s("source")),
                    ("description", Json::s("mixamo | rokoko | xsens | ue5_mannequin | unity_humanoid | cc4")),
                    ("required", Json::Bool(false)),
                ])]),
            ),
        ]),
        obj(vec![
            ("name", Json::s("quickrig_convert")),
            (
                "description",
                Json::s("Guided workflow to analyze an external armature's bone list and convert or preserve it as an arp-clone rig."),
            ),
            ("arguments", Json::Arr(vec![])),
        ]),
    ];
    obj(vec![("prompts", Json::Arr(prompts))])
}

pub fn get_prompt(name: &str, args: &Json) -> Result<Json, String> {
    let text = match name {
        "rig_character" => {
            let preset = args
                .get("preset")
                .and_then(|x| x.as_str())
                .unwrap_or("human");
            let profile = args
                .get("profile")
                .and_then(|x| x.as_str())
                .unwrap_or(export_profiles::DEFAULT_PROFILE);
            format!(
                "Rig a '{preset}' character for export profile '{profile}' using arp-clone MCP tools:\n\
                 1. Call `generate_preset` with preset='{preset}' (and optional spine_count).\n\
                 2. If you have 3D joint coordinates, call `solve_smart_markers` (mirror=true for symmetric characters).\n\
                 3. Call `validate_rig` to verify the RigDef.\n\
                 4. Call `derive_skeleton` to inspect deform bones, controls, IK chains, and collections.\n\
                 5. Call `export_skeleton_glb` (or `blender_run_pipeline` if Blender is available for mesh skinning) with profile='{profile}'.\n\
                 6. Call `validate_glb` on the resulting .glb (set strict_lampiao=true for lampiao_gltf)."
            )
        }
        "retarget_mocap" => {
            let source = args
                .get("source")
                .and_then(|x| x.as_str())
                .unwrap_or("mixamo");
            format!(
                "Retarget '{source}' motion capture onto an arp-clone rig:\n\
                 1. Call `auto_map_retarget` with preset='{source}' (or pass `source_bones` directly for automatic namespace stripping + synonym matching).\n\
                 2. Review any unmapped bones and decide whether to treat them as `cc_` custom bones or ignore them.\n\
                 3. Export the target skeleton with `export_skeleton_glb` or `blender_run_pipeline`."
            )
        }
        "quickrig_convert" => {
            "Convert an external skeleton to arp-clone:\n\
             1. Extract the bone name list from the source armature.\n\
             2. Call `analyze_quickrig` with `bones` to inspect mapped deform bones, detected limbs, orphans, and twist scheme.\n\
             3. Use the mapping to rename vertex groups (Convert mode) or drive the existing skeleton (Preserve mode)."
                .to_string()
        }
        other => return Err(format!("unknown prompt '{other}'")),
    };
    Ok(obj(vec![
        ("description", Json::s(name)),
        (
            "messages",
            Json::Arr(vec![obj(vec![
                ("role", Json::s("user")),
                (
                    "content",
                    obj(vec![("type", Json::s("text")), ("text", Json::s(&text))]),
                ),
            ])]),
        ),
    ]))
}

fn catalog_json() -> Json {
    obj(vec![
        ("server", Json::s(SERVER_NAME)),
        ("version", Json::s(SERVER_VERSION)),
        (
            "presets",
            Json::Arr(presets::PRESET_NAMES.iter().map(|s| Json::s(s)).collect()),
        ),
        (
            "export_profiles",
            Json::Arr(
                export_profiles::PROFILE_NAMES
                    .iter()
                    .map(|s| Json::s(s))
                    .collect(),
            ),
        ),
        (
            "remap_presets",
            Json::Arr(remap::REMAP_PRESETS.iter().map(|s| Json::s(s)).collect()),
        ),
    ])
}

pub fn call_tool(name: &str, args: &Json) -> Json {
    match dispatch_tool(name, args) {
        Ok(val) => tool_ok(&val),
        Err(err) => tool_err(&err),
    }
}

fn dispatch_tool(name: &str, args: &Json) -> Result<Json, String> {
    match name {
        "list_catalog" => Ok(catalog_json()),

        "generate_preset" => {
            let preset = args
                .get("preset")
                .and_then(|x| x.as_str())
                .ok_or("missing required argument 'preset'")?;
            let char_name = args
                .get("character_name")
                .and_then(|x| x.as_str())
                .unwrap_or("character1");
            let rig = if preset == "human" {
                if let Some(sc) = args.get("spine_count").and_then(|x| x.as_f64()) {
                    presets::human_with_spine_count(char_name, (sc as usize).clamp(1, 64))
                } else {
                    presets::human(char_name)
                }
            } else {
                presets::by_name(preset, char_name)?
            };
            let errors = rig.validate();
            if !errors.is_empty() {
                return Err(format!("generated preset invalid: {}", errors.join("; ")));
            }
            if let Some(out) = args.get("out_path").and_then(|x| x.as_str()) {
                std::fs::write(out, rig.to_json_string())
                    .map_err(|e| format!("cannot write '{out}': {e}"))?;
            }
            Ok(rig.to_json())
        }

        "validate_rig" => {
            let rig = load_rig_from_args(args)?;
            let errors = rig.validate();
            Ok(obj(vec![
                ("valid", Json::Bool(errors.is_empty())),
                ("name", Json::s(&rig.name)),
                ("preset", Json::s(&rig.preset)),
                ("reference_bone_count", Json::num(rig.bones.len() as f64)),
                ("limb_count", Json::num(rig.limbs.len() as f64)),
                (
                    "errors",
                    Json::Arr(errors.iter().map(|e| Json::s(e)).collect()),
                ),
            ]))
        }

        "derive_skeleton" => {
            let rig = load_rig_from_args(args)?;
            let doc = skeleton::skeleton_json(&rig);
            if let Some(out) = args.get("out_path").and_then(|x| x.as_str()) {
                std::fs::write(out, json::stringify(&doc))
                    .map_err(|e| format!("cannot write '{out}': {e}"))?;
            }
            Ok(doc)
        }

        "solve_smart_markers" => {
            let preset_name = args
                .get("preset")
                .and_then(|x| x.as_str())
                .unwrap_or("human");
            let char_name = args
                .get("character_name")
                .and_then(|x| x.as_str())
                .unwrap_or("character1");
            let mirror = args
                .get("mirror")
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            let arr = args
                .get("markers")
                .and_then(|x| x.as_arr())
                .ok_or("missing required array 'markers'")?;
            let mut markers = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let joint = item
                    .get("joint")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| format!("markers[{i}] missing 'joint'"))?;
                let pos = item
                    .get("position")
                    .ok_or_else(|| format!("markers[{i}] missing 'position'"))?;
                let mut m = Marker::new(joint, parse_vec3(pos, "position")?);
                if let Some(n) = item.get("normal") {
                    m.normal = parse_vec3(n, "normal")?;
                }
                m.depth = item.get("depth").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
                m.locked = item
                    .get("locked")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(false);
                markers.push(m);
            }
            if mirror {
                markers = smart::mirror_markers(&markers);
            }
            let template = presets::by_name(preset_name, char_name)?;
            let solved = smart::solve_body(&template, &markers);
            if let Some(out) = args.get("out_path").and_then(|x| x.as_str()) {
                std::fs::write(out, solved.to_json_string())
                    .map_err(|e| format!("cannot write '{out}': {e}"))?;
            }
            Ok(solved.to_json())
        }

        "detect_fingers" => {
            let arr = args
                .get("points")
                .and_then(|x| x.as_arr())
                .ok_or("missing required array 'points'")?;
            let voxel = args
                .get("voxel_size")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.008) as f32;
            let origin = match args.get("origin") {
                Some(v) => parse_vec3(v, "origin")?,
                None => Vec3::new(0.0, 0.0, 0.0),
            };
            let mut pts = Vec::with_capacity(arr.len());
            for (i, p) in arr.iter().enumerate() {
                pts.push(parse_vec3(p, &format!("points[{i}]"))?);
            }
            let fingers = smart::detect_fingers(&pts, voxel, origin);
            Ok(obj(vec![
                ("finger_count", Json::num(fingers.len() as f64)),
                (
                    "fingers",
                    Json::Arr(
                        fingers
                            .iter()
                            .map(|f| {
                                obj(vec![
                                    ("centroid", vec3_json(f.centroid)),
                                    ("tip", vec3_json(f.tip)),
                                    ("direction", vec3_json(f.direction)),
                                    ("voxel_count", Json::num(f.voxel_count as f64)),
                                    ("is_thumb", Json::Bool(f.is_thumb)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]))
        }

        "derive_facial_rig" => {
            let rig = if args.get("rig_json").is_none()
                && args.get("rig_path").is_none()
                && args.get("preset").is_none()
            {
                presets::human("character1")
            } else {
                load_rig_from_args(args)?
            };
            let mode = args
                .get("mode")
                .and_then(|x| x.as_str())
                .unwrap_or("MIXED")
                .to_string();
            let features = match args.get("features").and_then(|x| x.as_arr()) {
                Some(arr) => arr
                    .iter()
                    .filter_map(|x| x.as_str().map(ToString::to_string))
                    .collect(),
                None => rig.facial.features.clone(),
            };
            let settings = FacialSettings {
                enabled: true,
                mode: mode.clone(),
                features,
            };
            let bones = facial::derive_facial_bones(&rig, &settings);
            let shape_keys = facial::facial_shape_keys(&settings);
            Ok(obj(vec![
                ("mode", Json::s(&mode)),
                ("bone_count", Json::num(bones.len() as f64)),
                (
                    "bones",
                    Json::Arr(
                        bones
                            .iter()
                            .map(|b| {
                                obj(vec![
                                    ("name", Json::s(&b.name)),
                                    (
                                        "parent",
                                        b.parent.as_deref().map(Json::s).unwrap_or(Json::Null),
                                    ),
                                    ("head", vec3_json(b.head)),
                                    ("tail", vec3_json(b.tail)),
                                    ("use_deform", Json::Bool(b.use_deform)),
                                ])
                            })
                            .collect(),
                    ),
                ),
                (
                    "shape_keys",
                    Json::Arr(shape_keys.iter().map(|s| Json::s(s)).collect()),
                ),
            ]))
        }

        "clean_skin_weights" => {
            let arr = args
                .get("weights")
                .and_then(|x| x.as_arr())
                .ok_or("missing required array 'weights'")?;
            let threshold = args
                .get("threshold")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.001) as f32;
            let max_inf = args
                .get("max_influences")
                .and_then(|x| x.as_f64())
                .unwrap_or(4.0) as usize;
            let mut out = Vec::with_capacity(arr.len());
            for (vi, vert) in arr.iter().enumerate() {
                let pairs = vert
                    .as_arr()
                    .ok_or_else(|| format!("weights[{vi}] must be an array of [bone, weight]"))?;
                let mut vw: skin::VertexWeights = Vec::with_capacity(pairs.len());
                for p in pairs {
                    let pa = p
                        .as_arr()
                        .ok_or_else(|| format!("weights[{vi}] entry must be [bone, weight]"))?;
                    if pa.len() != 2 {
                        return Err(format!("weights[{vi}] entry must have 2 items"));
                    }
                    let b = pa[0].as_str().ok_or("bone name must be string")?;
                    let w = pa[1].as_f64().ok_or("weight must be number")? as f32;
                    vw.push((b.to_string(), w));
                }
                let cleaned = skin::clean(&vw, threshold);
                let limited = skin::limit_total(&cleaned, max_inf);
                out.push(Json::Arr(
                    limited
                        .into_iter()
                        .map(|(b, w)| Json::Arr(vec![Json::s(&b), Json::num(w as f64)]))
                        .collect(),
                ));
            }
            Ok(obj(vec![
                ("vertex_count", Json::num(out.len() as f64)),
                ("max_influences", Json::num(max_inf as f64)),
                ("weights", Json::Arr(out)),
            ]))
        }

        "audit_animation" => audit::audit_animation_json(args),
        "solve_fabrik" => kinematics::solve_fabrik_json(args),
        "bind_geodesic" => skin::bind_geodesic_json(args),
        "face_shapes" => crate::face::face_shapes_json(args),
        "transfer_weights_surface" => crate::clothing::transfer_weights_surface_json(args),
        "clothing_stress" => crate::clothing::clothing_stress_json(args),
        "cull_hidden_faces" => crate::clothing::cull_hidden_faces_json(args),
        "inside_mesh" => crate::surface::inside_mesh_json(args),
        "fit_clothing" => crate::garment_fit::fit_clothing_json(args),
        "pose_from_points" => crate::pose_points::pose_from_points_json(args),

        "solve_two_bone_ik" => {
            let root = parse_vec3(args.get("root").ok_or("missing 'root'")?, "root")?;
            let target = parse_vec3(args.get("target").ok_or("missing 'target'")?, "target")?;
            let pole = parse_vec3(args.get("pole").ok_or("missing 'pole'")?, "pole")?;
            let len1 = args
                .get("len1")
                .and_then(|x| x.as_f64())
                .ok_or("missing 'len1'")? as f32;
            let len2 = args
                .get("len2")
                .and_then(|x| x.as_f64())
                .ok_or("missing 'len2'")? as f32;
            let softness = args.get("softness").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let eff_target = kinematics::soft_ik_adjust(root, target, len1 + len2, softness);
            let joint = kinematics::two_bone_ik(root, pole, eff_target, len1, len2)
                .ok_or("degenerate IK configuration")?;
            Ok(obj(vec![
                ("effective_target", vec3_json(eff_target)),
                ("joint", vec3_json(joint)),
                ("upper_length", Json::num((joint - root).length() as f64)),
                (
                    "lower_length",
                    Json::num((eff_target - joint).length() as f64),
                ),
            ]))
        }

        "auto_map_retarget" => {
            if let Some(preset) = args.get("preset").and_then(|x| x.as_str()) {
                return remap::preset_to_json(preset);
            }
            let src_arr = args
                .get("source_bones")
                .and_then(|x| x.as_arr())
                .ok_or("provide 'preset' or 'source_bones'")?;
            let mut sources: Vec<String> = src_arr
                .iter()
                .filter_map(|x| x.as_str().map(ToString::to_string))
                .collect();
            if let Some(prefix) = args.get("strip_prefix").and_then(|x| x.as_str()) {
                sources = remap::replace_namespace(&sources, prefix, "");
            }
            let targets: Vec<String> = match args.get("target_bones").and_then(|x| x.as_arr()) {
                Some(arr) => arr
                    .iter()
                    .filter_map(|x| x.as_str().map(ToString::to_string))
                    .collect(),
                None => skeleton::derive_deform_bones(&presets::human("character1"))
                    .into_iter()
                    .map(|b| b.name)
                    .collect(),
            };
            let (mapping, unmapped) = remap::auto_map(&sources, &targets);
            Ok(obj(vec![
                ("mapped_count", Json::num(mapping.len() as f64)),
                ("unmapped_count", Json::num(unmapped.len() as f64)),
                (
                    "mapping",
                    Json::Arr(
                        mapping
                            .iter()
                            .map(|e| {
                                obj(vec![
                                    ("source", Json::s(&e.source)),
                                    ("target", Json::s(&e.target)),
                                    ("heuristic", Json::Bool(e.heuristic)),
                                ])
                            })
                            .collect(),
                    ),
                ),
                (
                    "unmapped",
                    Json::Arr(unmapped.iter().map(|s| Json::s(s)).collect()),
                ),
            ]))
        }

        "analyze_quickrig" => {
            let arr = args
                .get("bones")
                .and_then(|x| x.as_arr())
                .ok_or("missing required array 'bones'")?;
            let bones: Vec<String> = arr
                .iter()
                .filter_map(|x| x.as_str().map(ToString::to_string))
                .collect();
            let report = quickrig::analyze(&bones);
            Ok(obj(vec![
                (
                    "mapped",
                    Json::Arr(
                        report
                            .mapped
                            .iter()
                            .map(|(a, b)| obj(vec![("source", Json::s(a)), ("target", Json::s(b))]))
                            .collect(),
                    ),
                ),
                (
                    "orphans",
                    Json::Arr(report.orphans.iter().map(|s| Json::s(s)).collect()),
                ),
                (
                    "limbs_detected",
                    Json::Arr(report.limbs_detected.iter().map(|s| Json::s(s)).collect()),
                ),
                (
                    "twist_scheme",
                    Json::Arr(
                        report
                            .twist_scheme
                            .iter()
                            .map(|(a, b)| obj(vec![("limb", Json::s(a)), ("scheme", Json::s(b))]))
                            .collect(),
                    ),
                ),
            ]))
        }

        "get_export_profile" => {
            let pname = args
                .get("profile")
                .and_then(|x| x.as_str())
                .ok_or("missing required argument 'profile'")?;
            let profile = export_profiles::builtin(pname)?;
            let mut pairs = vec![("profile", profile.to_json())];
            if let Some(arr) = args.get("preview_bones").and_then(|x| x.as_arr()) {
                let renamed: Vec<Json> = arr
                    .iter()
                    .filter_map(|x| x.as_str())
                    .map(|b| {
                        obj(vec![
                            ("source", Json::s(b)),
                            (
                                "exported",
                                Json::s(&export_profiles::rename_for_profile(&profile, b)),
                            ),
                        ])
                    })
                    .collect();
                pairs.push(("renamed_preview", Json::Arr(renamed)));
            }
            Ok(obj(pairs))
        }

        "export_skeleton_glb" => {
            let rig = load_rig_from_args(args)?;
            let errs = rig.validate();
            if !errs.is_empty() {
                return Err(format!("rig invalid: {}", errs.join("; ")));
            }
            let pname = args
                .get("profile")
                .and_then(|x| x.as_str())
                .unwrap_or(export_profiles::DEFAULT_PROFILE);
            let profile = export_profiles::builtin(pname)?;
            let out_path = args
                .get("out_path")
                .and_then(|x| x.as_str())
                .ok_or("missing required argument 'out_path'")?;
            let glb = skeleton_glb(&rig, &profile);
            std::fs::write(out_path, &glb)
                .map_err(|e| format!("cannot write '{out_path}': {e}"))?;
            let mut actions = Vec::new();
            if let Some(arr) = args.get("actions").and_then(|x| x.as_arr()) {
                for a in arr {
                    if let Some(aname) = a.get("name").and_then(|x| x.as_str()) {
                        actions.push(ActionRange {
                            name: aname.to_string(),
                            frame_start: a
                                .get("frame_start")
                                .and_then(|x| x.as_f64())
                                .unwrap_or(0.0) as i64,
                            frame_end: a.get("frame_end").and_then(|x| x.as_f64()).unwrap_or(0.0)
                                as i64,
                        });
                    }
                }
            }
            let file_name = out_path.rsplit('/').next().unwrap_or(out_path);
            let manifest = sidecar_manifest(&rig, &profile, &actions, file_name);
            let manifest_path = format!(
                "{}.manifest.json",
                out_path.strip_suffix(".glb").unwrap_or(out_path)
            );
            std::fs::write(&manifest_path, json::stringify(&manifest))
                .map_err(|e| format!("cannot write '{manifest_path}': {e}"))?;
            Ok(obj(vec![
                ("glb_path", Json::s(out_path)),
                ("manifest_path", Json::s(&manifest_path)),
                ("byte_length", Json::num(glb.len() as f64)),
                ("profile", Json::s(&profile.name)),
                ("manifest", manifest),
            ]))
        }

        "export_skeleton_psk" => {
            let rig = load_rig_from_args(args)?;
            let errs = rig.validate();
            if !errs.is_empty() {
                return Err(format!("rig invalid: {}", errs.join("; ")));
            }
            let profile = export_profiles::builtin(
                args.get("profile")
                    .and_then(Json::as_str)
                    .unwrap_or("unreal_psk"),
            )?;
            let out_path = args
                .get("out_path")
                .and_then(Json::as_str)
                .ok_or("missing required argument 'out_path'")?;
            let scale = args
                .get("unit_scale")
                .and_then(Json::as_f64)
                .unwrap_or_else(|| profile.setting_f64("unit_scale", 100.0))
                as f32;
            let mesh = match args.get("mesh") {
                Some(m) => {
                    let parsed = skin_metrics::parse_mesh(m)?;
                    let weights = skin_metrics::parse_weights(
                        args.get("weights")
                            .ok_or("'mesh' needs per-vertex 'weights'")?,
                    )?;
                    Some(psk::PskMeshInput {
                        positions: parsed.positions,
                        triangles: parsed.triangles,
                        uvs: None,
                        weights,
                        material: args
                            .get("material")
                            .and_then(Json::as_str)
                            .unwrap_or("material")
                            .into(),
                    })
                }
                None => None,
            };
            let data = psk::psk_from_rig(&rig, &profile, scale, mesh.as_ref())?;
            let bytes = psk::write_psk(&data)?;
            std::fs::write(out_path, &bytes)
                .map_err(|e| format!("cannot write '{out_path}': {e}"))?;
            let mut out = vec![
                ("psk_path", Json::s(out_path)),
                ("bytes", Json::num(bytes.len() as f64)),
                ("bone_count", Json::num(data.bones.len() as f64)),
                ("profile", Json::s(&profile.name)),
            ];
            if let Some(frames) = args.get("rest_psa_frames").and_then(Json::as_f64) {
                let psa = psk::Psa {
                    bones: data.bones.clone(),
                    sequences: vec![psk::rest_sequence(
                        &data.bones,
                        "rest",
                        frames.max(1.0) as usize,
                        30.0,
                    )],
                };
                let psa_path = format!("{}.psa", out_path.strip_suffix(".psk").unwrap_or(out_path));
                std::fs::write(&psa_path, psk::write_psa(&psa)?)
                    .map_err(|e| format!("cannot write '{psa_path}': {e}"))?;
                out.push(("psa_path", Json::s(&psa_path)));
            }
            Ok(obj(out))
        }

        "validate_psk" => {
            let path = args
                .get("path")
                .and_then(Json::as_str)
                .ok_or("missing required argument 'path'")?;
            let data = std::fs::read(path).map_err(|e| format!("cannot read '{path}': {e}"))?;
            psk::describe(&data)
        }

        "validate_glb" => {
            let path = args
                .get("glb_path")
                .and_then(|x| x.as_str())
                .ok_or("missing required argument 'glb_path'")?;
            let strict = args
                .get("strict_lampiao")
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            let data = std::fs::read(path).map_err(|e| format!("cannot read '{path}': {e}"))?;
            let mode = if strict {
                GlbValidationMode::StrictLampiao
            } else {
                GlbValidationMode::Standard
            };
            let report = validate_glb_bytes(&data, mode);
            let strings = |key: &str| -> Vec<String> {
                args.get(key)
                    .and_then(Json::as_arr)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(ToString::to_string))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let clips = strings("clips");
            let bones = strings("bones");
            let mut moving_groups = Vec::new();
            if let Some(groups) = args.get("moving_groups").and_then(Json::as_arr) {
                for g in groups {
                    let name = g
                        .get("name")
                        .and_then(Json::as_str)
                        .ok_or("moving_groups[].name must be a string")?;
                    let joints = g
                        .get("joints")
                        .and_then(Json::as_arr)
                        .ok_or("moving_groups[].joints must be an array")?
                        .iter()
                        .filter_map(|v| v.as_str().map(ToString::to_string))
                        .collect();
                    moving_groups.push(crate::glb_anim::JointGroup {
                        name: name.to_string(),
                        joints,
                    });
                }
            }
            if args.get("quadruped").and_then(Json::as_bool) == Some(true) {
                let joints = crate::glb_anim::skin_joint_names(&data)?;
                moving_groups.extend(crate::glb_anim::quadruped_leg_groups(&joints)?);
            }
            if clips.is_empty() && bones.is_empty() && moving_groups.is_empty() {
                return Ok(report.to_json());
            }
            let min_rot_bones = args
                .get("min_rot_bones")
                .and_then(Json::as_f64)
                .map_or(usize::from(!clips.is_empty()), |n| n.max(0.0) as usize);
            let contract = crate::glb_anim::ClipContract {
                clips,
                bones,
                min_rot_bones,
                moving_groups,
            };
            let (errors, detail) = crate::glb_anim::check_contract(&data, &contract)?;
            let mut doc = report.to_json();
            if let Json::Obj(pairs) = &mut doc {
                for (k, v) in pairs.iter_mut() {
                    if k == "valid" {
                        *v = Json::Bool(report.valid && errors.is_empty());
                    } else if k == "errors" {
                        if let Json::Arr(list) = v {
                            list.extend(errors.iter().map(|e| Json::s(e)));
                        }
                    }
                }
                pairs.push(("contract".into(), detail));
            }
            Ok(doc)
        }

        "state_machine" => {
            let path = args
                .get("glb_path")
                .and_then(Json::as_str)
                .ok_or("missing required argument 'glb_path'")?;
            let data = std::fs::read(path).map_err(|e| format!("cannot read '{path}': {e}"))?;
            let clips = crate::glb_anim::clip_summaries(&data)?;
            let name = std::path::Path::new(path)
                .file_name()
                .map_or(path.to_string(), |n| n.to_string_lossy().into_owned());
            let contract = match args.get("contract").and_then(Json::as_str) {
                Some(c) => Some(crate::anim_contract::load(c, &data)?),
                None => None,
            };
            let sm = crate::state_machine::build(
                &clips,
                &name,
                &crate::state_machine::StateMachineOpts {
                    default: args
                        .get("default")
                        .and_then(Json::as_str)
                        .map(ToString::to_string),
                    blend: args.get("blend").and_then(Json::as_f64).unwrap_or(0.2),
                    contract,
                },
            )?;
            if let Some(out) = args.get("out_path").and_then(Json::as_str) {
                std::fs::write(out, crate::json::stringify(&sm))
                    .map_err(|e| format!("cannot write '{out}': {e}"))?;
            }
            Ok(sm)
        }

        "check_delivery" => {
            let path = args
                .get("glb_path")
                .and_then(Json::as_str)
                .ok_or("missing required argument 'glb_path'")?;
            let data = std::fs::read(path).map_err(|e| format!("cannot read '{path}': {e}"))?;
            let want = crate::delivery::load_expected(
                path,
                args.get("manifest").and_then(Json::as_str),
                args.get("contract").and_then(Json::as_str),
                args.get("height").and_then(Json::as_f64),
            )?;
            let report = crate::delivery::check(&data, &want)?;
            if let Some(out) = args.get("out_path").and_then(Json::as_str) {
                std::fs::write(out, crate::json::stringify(&report))
                    .map_err(|e| format!("cannot write '{out}': {e}"))?;
            }
            Ok(report)
        }
        "anim_contract" => {
            let path = args
                .get("glb_path")
                .and_then(Json::as_str)
                .ok_or("missing required argument 'glb_path'")?;
            let data = std::fs::read(path).map_err(|e| format!("cannot read '{path}': {e}"))?;
            let spec = args
                .get("contract")
                .and_then(Json::as_str)
                .unwrap_or("extras");
            let contract = crate::anim_contract::load(spec, &data)?;
            let report =
                crate::anim_contract::check(&contract, &crate::glb_anim::clip_summaries(&data)?);
            if let Some(out) = args.get("out_path").and_then(Json::as_str) {
                std::fs::write(out, crate::json::stringify(&report))
                    .map_err(|e| format!("cannot write '{out}': {e}"))?;
            }
            Ok(report)
        }
        "step_clips" => {
            let path = args
                .get("glb_path")
                .and_then(Json::as_str)
                .ok_or("missing required argument 'glb_path'")?;
            let out_path = args
                .get("out_path")
                .and_then(Json::as_str)
                .ok_or("missing required argument 'out_path'")?;
            let names = |key: &str| -> Vec<String> {
                args.get(key)
                    .and_then(Json::as_arr)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(ToString::to_string))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let every = match args.get("every").and_then(Json::as_f64) {
                None => 2,
                Some(n) if n >= 2.0 && n.fract() == 0.0 && n <= f64::from(u32::MAX) => n as u32,
                Some(_) => return Err("every must be a whole number of at least 2".into()),
            };
            let data = std::fs::read(path).map_err(|e| format!("cannot read '{path}': {e}"))?;
            let (glb, report) = crate::glb_anim::step_clips(
                &data,
                &crate::glb_anim::Stepping {
                    clips: names("clips"),
                    every,
                    fps: args.get("fps").and_then(Json::as_f64),
                    keep_smooth: names("keep_smooth"),
                },
            )?;
            std::fs::write(out_path, &glb)
                .map_err(|e| format!("cannot write '{out_path}': {e}"))?;
            Ok(report)
        }

        "repair_loop" | "rezero_yaw" => {
            let path = args
                .get("glb_path")
                .and_then(Json::as_str)
                .ok_or("missing required argument 'glb_path'")?;
            let out_path = args
                .get("out_path")
                .and_then(Json::as_str)
                .ok_or("missing required argument 'out_path'")?;
            let clips: Vec<String> = args
                .get("clips")
                .and_then(Json::as_arr)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(ToString::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let data = std::fs::read(path).map_err(|e| format!("cannot read '{path}': {e}"))?;
            let (glb, report) = if name == "repair_loop" {
                let up = match args.get("up").and_then(Json::as_arr) {
                    None => None,
                    Some(a) if a.len() == 3 => {
                        let c = |i: usize| a[i].as_f64().ok_or("up must contain numbers");
                        Some([c(0)?, c(1)?, c(2)?])
                    }
                    Some(_) => return Err("up must be [x, y, z]".into()),
                };
                let translation = crate::glb_anim::TranslationMode::parse(
                    args.get("translation")
                        .and_then(Json::as_str)
                        .unwrap_or("keep"),
                    up,
                )?;
                let fraction = args.get("fraction").and_then(Json::as_f64).unwrap_or(0.12);
                crate::glb_anim::repair_loops(
                    &data,
                    &crate::glb_anim::LoopRepair {
                        clips,
                        fraction,
                        translation,
                    },
                )?
            } else {
                let node = args
                    .get("node")
                    .and_then(Json::as_str)
                    .ok_or("missing required argument 'node'")?
                    .to_string();
                let axis = match args.get("axis").and_then(Json::as_arr) {
                    None => [0.0, 1.0, 0.0],
                    Some(a) if a.len() == 3 => {
                        let c = |i: usize| a[i].as_f64().ok_or("axis must contain numbers");
                        [c(0)?, c(1)?, c(2)?]
                    }
                    Some(_) => return Err("axis must be [x, y, z]".into()),
                };
                crate::glb_anim::rezero_yaw(&data, &crate::glb_anim::YawZero { clips, node, axis })?
            };
            std::fs::write(out_path, &glb)
                .map_err(|e| format!("cannot write '{out_path}': {e}"))?;
            Ok(report)
        }

        "auto_detect_joints" => {
            let arr = args
                .get("points")
                .and_then(|x| x.as_arr())
                .ok_or("missing required array 'points'")?;
            let mut pts = Vec::with_capacity(arr.len());
            for (i, p) in arr.iter().enumerate() {
                pts.push(parse_vec3(p, &format!("points[{i}]"))?);
            }
            let markers = smart::auto_detect_human_joints(&pts);
            Ok(obj(vec![
                ("marker_count", Json::num(markers.len() as f64)),
                (
                    "markers",
                    Json::Arr(
                        markers
                            .iter()
                            .map(|m| {
                                obj(vec![
                                    ("joint", Json::s(&m.joint)),
                                    ("position", vec3_json(m.position)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]))
        }

        "list_animations" => Ok(obj(vec![(
            "animations",
            Json::Arr(
                [
                    "idle",
                    "walk",
                    "wave",
                    "jump",
                    "crouch",
                    "hero_aim",
                    "wing_flap",
                    "wing_glide",
                    "wing_fold",
                    "wing_unfold",
                    "wing_hover",
                ]
                .iter()
                .map(|s| Json::s(s))
                .collect(),
            ),
        )])),

        "blender_auto_rig_one_click" => run_blender_one_click(args),

        "audit_rig" => {
            let rig = load_rig_from_args(args)?;
            let weights = match args.get("weights") {
                Some(w) => Some(skin_metrics::parse_weights(w)?),
                None => None,
            };
            let mesh = match args.get("mesh") {
                Some(m) => Some(skin_metrics::parse_mesh(m)?),
                None => None,
            };
            let reference = match args.get("reference_rig_json") {
                Some(r) => Some(match r.as_str() {
                    Some(text) => RigDef::from_json_str(text)?,
                    None => RigDef::from_json(r)?,
                }),
                None => match args.get("reference_preset").and_then(Json::as_str) {
                    Some(p) => Some(presets::by_name(p, "reference")?),
                    None => None,
                },
            };
            let inputs = audit::AuditInputs {
                weights: weights.as_deref(),
                mesh: mesh.as_ref(),
                reference: reference.as_ref(),
                thresholds: skin_metrics::MetricThresholds::from_json(args.get("thresholds"))?,
            };
            Ok(audit::audit_rig_with(&rig, &inputs).to_json())
        }

        "evaluate_skinning" => skin_metrics::evaluate_skinning_json(args),
        "pose_sheet" => crate::pose_sheet::sheet_json(args),
        "fit_template" => crate::template_fit::fit_json(args),
        "simulate_spring_chain" => spring::simulate_spring_chain_json(args),

        "classify_creature" => {
            let arr = args
                .get("points")
                .and_then(|x| x.as_arr())
                .ok_or("missing required array 'points'")?;
            let mut pts = Vec::with_capacity(arr.len());
            for (i, p) in arr.iter().enumerate() {
                pts.push(parse_vec3(p, &format!("points[{i}]"))?);
            }
            Ok(skeletonize::classify_creature(&pts).to_json())
        }

        "fit_quadruped" => {
            let arr = args
                .get("points")
                .and_then(|x| x.as_arr())
                .ok_or("missing required array 'points'")?;
            let mut pts = Vec::with_capacity(arr.len());
            for (i, p) in arr.iter().enumerate() {
                pts.push(parse_vec3(p, &format!("points[{i}]"))?);
            }
            let preset = args.get("preset").and_then(Json::as_str);
            Ok(crate::quadruped::fit_quadruped(&pts, preset)?.to_json())
        }

        "extract_curve_skeleton" => {
            let arr = args
                .get("points")
                .and_then(|x| x.as_arr())
                .ok_or("missing required array 'points'")?;
            let voxel = args
                .get("voxel_size")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.06) as f32;
            let mut pts = Vec::with_capacity(arr.len());
            for (i, p) in arr.iter().enumerate() {
                pts.push(parse_vec3(p, &format!("points[{i}]"))?);
            }
            Ok(skeletonize::extract_curve_skeleton(&pts, voxel).to_json())
        }

        "normalize_rig_pose" => {
            let rig = load_rig_from_args(args)?;
            let angle = args
                .get("arm_angle_deg")
                .and_then(|x| x.as_f64())
                .unwrap_or(45.0) as f32;
            let res = skeletonize::normalize_to_a_pose(&rig, angle);
            if let Some(out) = args.get("out_path").and_then(|x| x.as_str()) {
                std::fs::write(out, res.rig.to_json_string())
                    .map_err(|e| format!("cannot write '{out}': {e}"))?;
            }
            Ok(obj(vec![
                ("arm_angle_deg", Json::num(res.arm_angle_deg as f64)),
                ("adjusted_bone_count", Json::num(res.deltas.len() as f64)),
                ("rig", res.rig.to_json()),
            ]))
        }

        "solve_foot_locking" => {
            let arr = args
                .get("positions")
                .and_then(|x| x.as_arr())
                .ok_or("missing required array 'positions'")?;
            let ground_z = args.get("ground_z").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let h_thr = args
                .get("lock_height_threshold")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.03) as f32;
            let v_thr = args
                .get("lock_vel_threshold")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.03) as f32;
            let blend = args
                .get("blend_frames")
                .and_then(|x| x.as_f64())
                .unwrap_or(3.0) as usize;
            let mut positions = Vec::with_capacity(arr.len());
            for (i, p) in arr.iter().enumerate() {
                positions.push(parse_vec3(p, &format!("positions[{i}]"))?);
            }
            let (out_pos, locked) =
                kinematics::solve_foot_locking(&positions, ground_z, h_thr, v_thr, blend);
            let locked_count = locked.iter().filter(|&&b| b).count();
            Ok(obj(vec![
                ("locked_frame_count", Json::num(locked_count as f64)),
                (
                    "locked",
                    Json::Arr(locked.iter().map(|&b| Json::Bool(b)).collect()),
                ),
                (
                    "positions",
                    Json::Arr(out_pos.iter().map(|&p| vec3_json(p)).collect()),
                ),
            ]))
        }

        "blender_run_pipeline" => run_blender_pipeline(args),

        other => Err(format!("unknown tool '{other}'")),
    }
}

fn run_blender_one_click(args: &Json) -> Result<Json, String> {
    let input_mesh = args
        .get("input_mesh")
        .and_then(|x| x.as_str())
        .ok_or("missing required argument 'input_mesh'")?;
    let out_path = args
        .get("out_path")
        .and_then(|x| x.as_str())
        .ok_or("missing required argument 'out_path'")?;
    let profile = args
        .get("profile")
        .and_then(|x| x.as_str())
        .unwrap_or(export_profiles::DEFAULT_PROFILE);
    let target_height = args
        .get("target_height")
        .and_then(|x| x.as_f64())
        .unwrap_or(1.75);
    let blender_bin = args
        .get("blender_bin")
        .and_then(|x| x.as_str())
        .unwrap_or("blender");
    let anims: Vec<String> = args
        .get("animations")
        .and_then(|x| x.as_arr())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();

    export_profiles::builtin(profile)?;
    let blender_dir = find_blender_addon_dir().ok_or(
        "could not locate 'blender/arp_host' directory relative to current working directory or binary",
    )?;
    let anims_py = format!("{anims:?}");
    let knob = |k: &str| -> Result<f64, String> {
        match args.get(k) {
            None | Some(Json::Null) => Ok(0.0),
            Some(x) => match x.as_f64() {
                Some(v) if (0.0..=1.0).contains(&v) => Ok(v),
                _ => Err(format!("{k} must be a number between 0 and 1")),
            },
        }
    };
    let (anticipation, overshoot, follow_through) = (
        knob("anticipation")?,
        knob("overshoot")?,
        knob("follow_through")?,
    );
    let py = format!(
        r#"import json, sys
sys.path.insert(0, {blender_dir:?})
import arp_host
from arp_host import anim_library
arp_host.register()
res = anim_library.one_click_auto_rig(
    {input_mesh:?}, {out_path:?}, profile={profile:?},
    animations={anims_py} or None, target_height={target_height},
    anticipation={anticipation:?}, overshoot={overshoot:?}, follow_through={follow_through:?}
)
print("ARP_ONE_CLICK_JSON:" + json.dumps(res))
"#,
    );
    let output = Command::new(blender_bin)
        .args(["--background", "--factory-startup", "--python-expr", &py])
        .output()
        .map_err(|e| format!("failed to launch '{blender_bin}': {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        return Err(format!("blender one-click failed:\n{stderr}\n{stdout}"));
    }
    if let Some(line) = stdout
        .lines()
        .find_map(|l| l.strip_prefix("ARP_ONE_CLICK_JSON:"))
    {
        return json::parse(line);
    }
    Err(format!(
        "blender one-click produced no JSON output:\n{stdout}"
    ))
}

fn run_blender_pipeline(args: &Json) -> Result<Json, String> {
    let preset = args
        .get("preset")
        .and_then(|x| x.as_str())
        .unwrap_or("human");
    let profile = args
        .get("profile")
        .and_then(|x| x.as_str())
        .unwrap_or(export_profiles::DEFAULT_PROFILE);
    let out_path = args
        .get("out_path")
        .and_then(|x| x.as_str())
        .ok_or("missing required argument 'out_path'")?;
    let input_mesh = args
        .get("input_mesh")
        .and_then(|x| x.as_str())
        .unwrap_or("");
    let spine_count = args
        .get("spine_count")
        .and_then(|x| x.as_f64())
        .map(|n| (n as usize).clamp(1, 64))
        .unwrap_or(3);
    let bake = args.get("bake").and_then(|x| x.as_bool()).unwrap_or(false);
    let root_motion = args
        .get("root_motion")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let blender_bin = args
        .get("blender_bin")
        .and_then(|x| x.as_str())
        .unwrap_or("blender");

    // Validate preset & profile upfront.
    presets::by_name(preset, "character1")?;
    let prof = export_profiles::builtin(profile)?;

    // Locate the `blender/` directory relative to cwd or executable.
    let blender_dir = find_blender_addon_dir().ok_or(
        "could not locate 'blender/arp_host' directory relative to current working directory or binary",
    )?;

    let py = format!(
        r#"import os, sys, bpy
sys.path.insert(0, {blender_dir:?})
import arp_host
from arp_host import build, skin_ops, export_ops

bpy.ops.wm.read_factory_settings(use_empty=True)
preset = {preset:?}
if preset == "human" and {spine_count} != 3:
    arm = build.create_reference_armature(f"human_spine{{{spine_count}}}")
else:
    arm = build.create_reference_armature(preset)
build.match_to_rig(arm)

meshes = []
inp = {input_mesh:?}
if inp:
    ext = os.path.splitext(inp)[1].lower()
    before = set(bpy.data.objects)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=inp)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=inp)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=inp)
    meshes = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
else:
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(0.0, 0.0, 1.0))
    m = bpy.context.active_object
    m.name = "character_mesh"
    meshes = [m]

if meshes:
    skin_ops.bind_heat(arm, meshes)

export_ops.export_character(
    arm, meshes, {profile:?}, {rig_type:?}, {out_path:?},
    bake={bake_py}, root_motion={rm_py}
)
print("ARP_MCP_BLENDER_OK")
"#,
        blender_dir = blender_dir,
        preset = preset,
        spine_count = spine_count,
        input_mesh = input_mesh,
        profile = profile,
        rig_type = prof.rig_type,
        out_path = out_path,
        bake_py = if bake { "True" } else { "False" },
        rm_py = if root_motion { "True" } else { "False" },
    );

    let output = Command::new(blender_bin)
        .args(["--background", "--factory-startup", "--python-expr", &py])
        .output()
        .map_err(|e| {
            format!(
                "failed to launch '{blender_bin}': {e}. Install Blender 4.2+ or pass 'blender_bin'."
            )
        })?;

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    if !output.status.success() || !stdout.contains("ARP_MCP_BLENDER_OK") {
        return Err(format!(
            "blender pipeline failed (status {:?}):\nstderr: {}\nstdout: {}",
            output.status.code(),
            stderr,
            stdout
        ));
    }
    Ok(obj(vec![
        ("status", Json::s("ok")),
        ("out_path", Json::s(out_path)),
        ("preset", Json::s(preset)),
        ("profile", Json::s(profile)),
    ]))
}

fn find_blender_addon_dir() -> Option<String> {
    if let Ok(cwd) = std::env::current_dir() {
        let candidate = cwd.join("blender");
        if candidate.join("arp_host").is_dir() {
            return Some(candidate.to_string_lossy().to_string());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            let candidate = ancestor.join("blender");
            if candidate.join("arp_host").is_dir() {
                return Some(candidate.to_string_lossy().to_string());
            }
        }
    }
    None
}

/// Handle a single decoded JSON-RPC 2.0 request. Returns `None` for
/// notifications (requests without an `id`).
pub fn handle_request(req: &Json) -> Option<Json> {
    let id = req.get("id").cloned();
    let method = match req.get("method").and_then(|x| x.as_str()) {
        Some(m) => m,
        None => {
            return id.map(|i| json_rpc_error(i, -32600, "Invalid Request: missing 'method'"));
        }
    };
    let params = req
        .get("params")
        .cloned()
        .unwrap_or_else(|| Json::obj(vec![]));

    // Notifications (no id) must not produce a response.
    let id = id?;

    let response = match method {
        "initialize" => {
            let client_ver = params
                .get("protocolVersion")
                .and_then(|x| x.as_str())
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            let proto = match client_ver {
                "2025-03-26" | "2024-11-05" => client_ver,
                _ => DEFAULT_PROTOCOL_VERSION,
            };
            json_rpc_result(
                id,
                obj(vec![
                    ("protocolVersion", Json::s(proto)),
                    (
                        "capabilities",
                        obj(vec![
                            ("tools", obj(vec![("listChanged", Json::Bool(false))])),
                            (
                                "resources",
                                obj(vec![
                                    ("subscribe", Json::Bool(false)),
                                    ("listChanged", Json::Bool(false)),
                                ]),
                            ),
                            ("prompts", obj(vec![("listChanged", Json::Bool(false))])),
                        ]),
                    ),
                    (
                        "serverInfo",
                        obj(vec![
                            ("name", Json::s(SERVER_NAME)),
                            ("version", Json::s(SERVER_VERSION)),
                        ]),
                    ),
                    (
                        "instructions",
                        Json::s(
                            "Clean-room Auto-Rig Pro compatible core (Rust, std-only). Use list_catalog, generate_preset, solve_smart_markers, derive_skeleton, auto_map_retarget, analyze_quickrig, export_skeleton_glb, validate_glb, and optional blender_run_pipeline.",
                        ),
                    ),
                ]),
            )
        }
        "ping" => json_rpc_result(id, obj(vec![])),
        "tools/list" => json_rpc_result(id, tools_list()),
        "tools/call" => {
            let tname = match params.get("name").and_then(|x| x.as_str()) {
                Some(n) => n,
                None => return Some(json_rpc_error(id, -32602, "missing tool 'name'")),
            };
            let targs = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| Json::obj(vec![]));
            json_rpc_result(id, call_tool(tname, &targs))
        }
        "resources/list" => json_rpc_result(id, resources_list()),
        "resources/read" => {
            let uri = match params.get("uri").and_then(|x| x.as_str()) {
                Some(u) => u,
                None => return Some(json_rpc_error(id, -32602, "missing resource 'uri'")),
            };
            match read_resource(uri) {
                Ok(res) => json_rpc_result(id, res),
                Err(e) => json_rpc_error(id, -32002, &e),
            }
        }
        "prompts/list" => json_rpc_result(id, prompts_list()),
        "prompts/get" => {
            let pname = match params.get("name").and_then(|x| x.as_str()) {
                Some(n) => n,
                None => return Some(json_rpc_error(id, -32602, "missing prompt 'name'")),
            };
            let pargs = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| Json::obj(vec![]));
            match get_prompt(pname, &pargs) {
                Ok(res) => json_rpc_result(id, res),
                Err(e) => json_rpc_error(id, -32602, &e),
            }
        }
        other => json_rpc_error(id, -32601, &format!("method not found: '{other}'")),
    };
    Some(response)
}

/// Run the MCP server on stdin/stdout until EOF.
pub fn run_stdio() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = io::BufReader::new(stdin.lock());
    let mut writer = io::BufWriter::new(stdout.lock());
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Support optional LSP-style Content-Length framing in addition to NDJSON.
        let payload = if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
            let len: usize = rest.trim().parse().unwrap_or(0);
            // Consume remaining headers up to blank line.
            loop {
                line.clear();
                let hn = reader.read_line(&mut line)?;
                if hn == 0 || line.trim().is_empty() {
                    break;
                }
            }
            let mut buf = vec![0u8; len];
            io::Read::read_exact(&mut reader, &mut buf)?;
            String::from_utf8_lossy(&buf).to_string()
        } else {
            trimmed.to_string()
        };

        let response = match json::parse(&payload) {
            Ok(req) => handle_request(&req),
            Err(e) => Some(json_rpc_error(
                Json::Null,
                -32700,
                &format!("Parse error: {e}"),
            )),
        };

        if let Some(resp) = response {
            let encoded = json::stringify_compact(&resp);
            writeln!(writer, "{encoded}")?;
            writer.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rpc(id: i64, method: &str, params: Json) -> Json {
        obj(vec![
            ("jsonrpc", Json::s("2.0")),
            ("id", Json::num(id as f64)),
            ("method", Json::s(method)),
            ("params", params),
        ])
    }

    #[test]
    fn initialize_and_ping() {
        let resp = handle_request(&rpc(
            1,
            "initialize",
            obj(vec![("protocolVersion", Json::s("2025-03-26"))]),
        ))
        .unwrap();
        let res = resp.get("result").unwrap();
        assert_eq!(
            res.get("protocolVersion").and_then(|x| x.as_str()),
            Some("2025-03-26")
        );
        assert_eq!(
            res.get("serverInfo")
                .and_then(|s| s.get("name"))
                .and_then(|x| x.as_str()),
            Some("arp-clone")
        );
        // Notification produces no response.
        let notif = obj(vec![
            ("jsonrpc", Json::s("2.0")),
            ("method", Json::s("notifications/initialized")),
        ]);
        assert!(handle_request(&notif).is_none());

        let pong = handle_request(&rpc(2, "ping", obj(vec![]))).unwrap();
        assert!(pong.get("result").is_some());
    }

    #[test]
    fn tools_list_and_core_calls() {
        let list = handle_request(&rpc(1, "tools/list", obj(vec![]))).unwrap();
        let tools = list
            .get("result")
            .and_then(|r| r.get("tools"))
            .and_then(|t| t.as_arr())
            .unwrap();
        assert!(tools.len() >= 15);

        // list_catalog
        let cat = call_tool("list_catalog", &obj(vec![]));
        assert_eq!(cat.get("isError").and_then(|x| x.as_bool()), Some(false));

        // generate_preset -> validate_rig -> derive_skeleton
        let gen = call_tool(
            "generate_preset",
            &obj(vec![
                ("preset", Json::s("human")),
                ("spine_count", Json::num(5.0)),
            ]),
        );
        assert_eq!(gen.get("isError").and_then(|x| x.as_bool()), Some(false));
        let rig_text = gen
            .get("content")
            .and_then(|c| c.as_arr())
            .and_then(|a| a.first())
            .and_then(|x| x.get("text"))
            .and_then(|x| x.as_str())
            .unwrap();
        let val = call_tool("validate_rig", &obj(vec![("rig_json", Json::s(rig_text))]));
        assert_eq!(val.get("isError").and_then(|x| x.as_bool()), Some(false));

        // auto_map_retarget with preset
        let rm = call_tool(
            "auto_map_retarget",
            &obj(vec![("preset", Json::s("mixamo"))]),
        );
        assert_eq!(rm.get("isError").and_then(|x| x.as_bool()), Some(false));

        // clean_skin_weights
        let sw = call_tool(
            "clean_skin_weights",
            &obj(vec![(
                "weights",
                Json::Arr(vec![Json::Arr(vec![
                    Json::Arr(vec![Json::s("a"), Json::num(0.5)]),
                    Json::Arr(vec![Json::s("b"), Json::num(0.3)]),
                    Json::Arr(vec![Json::s("c"), Json::num(0.1)]),
                    Json::Arr(vec![Json::s("d"), Json::num(0.05)]),
                    Json::Arr(vec![Json::s("e"), Json::num(0.05)]),
                ])]),
            )]),
        );
        assert_eq!(sw.get("isError").and_then(|x| x.as_bool()), Some(false));

        // solve_two_bone_ik
        let ik = call_tool(
            "solve_two_bone_ik",
            &obj(vec![
                ("root", vec3_json(Vec3::new(0.0, 0.0, 0.0))),
                ("target", vec3_json(Vec3::new(0.0, 0.0, 0.9))),
                ("pole", vec3_json(Vec3::new(0.0, -1.0, 0.45))),
                ("len1", Json::num(0.5)),
                ("len2", Json::num(0.5)),
                ("softness", Json::num(0.1)),
            ]),
        );
        assert_eq!(ik.get("isError").and_then(|x| x.as_bool()), Some(false));

        // audit_rig
        let aud = call_tool("audit_rig", &obj(vec![("preset", Json::s("human"))]));
        assert_eq!(aud.get("isError").and_then(|x| x.as_bool()), Some(false));

        // classify_creature & extract_curve_skeleton
        let pts = Json::Arr(vec![
            vec3_json(Vec3::new(-0.1, 0.0, 0.0)),
            vec3_json(Vec3::new(0.1, 0.0, 0.0)),
            vec3_json(Vec3::new(0.0, 0.0, 0.9)),
            vec3_json(Vec3::new(0.0, 0.0, 1.75)),
            vec3_json(Vec3::new(-0.6, 0.0, 1.4)),
            vec3_json(Vec3::new(0.6, 0.0, 1.4)),
        ]);
        let cls = call_tool("classify_creature", &obj(vec![("points", pts.clone())]));
        assert_eq!(cls.get("isError").and_then(|x| x.as_bool()), Some(false));
        let sk = call_tool(
            "extract_curve_skeleton",
            &obj(vec![("points", pts.clone())]),
        );
        assert_eq!(sk.get("isError").and_then(|x| x.as_bool()), Some(false));

        // fit_quadruped: a box trunk on four leg columns, facing +X; the biped cloud above is refused.
        let mut quad = Vec::new();
        for i in 0..40 {
            for j in 0..8 {
                for k in 0..6 {
                    let p = Vec3::new(
                        -0.4 + i as f32 * 0.02,
                        -0.12 + j as f32 * 0.035,
                        0.32 + k as f32 * 0.05,
                    );
                    quad.push(vec3_json(p));
                }
            }
        }
        for (x, y) in [(0.3, 0.09), (0.3, -0.09), (-0.3, 0.09), (-0.3, -0.09)] {
            for k in 0..16 {
                for (dx, dy) in [(0.0, 0.0), (0.02, 0.0), (0.0, 0.02), (0.02, 0.02)] {
                    quad.push(vec3_json(Vec3::new(x + dx, y + dy, k as f32 * 0.02)));
                }
            }
        }
        // Head end: a neck and head block beyond the front legs (+X).
        for i in 0..10 {
            for k in 0..8 {
                quad.push(vec3_json(Vec3::new(
                    0.4 + i as f32 * 0.02,
                    0.0,
                    0.5 + k as f32 * 0.03,
                )));
            }
        }
        let fit = call_tool("fit_quadruped", &obj(vec![("points", Json::Arr(quad))]));
        assert_eq!(
            fit.get("isError").and_then(|x| x.as_bool()),
            Some(false),
            "{fit:?}"
        );
        let refused = call_tool("fit_quadruped", &obj(vec![("points", pts)]));
        assert_eq!(refused.get("isError").and_then(|x| x.as_bool()), Some(true));

        // normalize_rig_pose
        let np = call_tool(
            "normalize_rig_pose",
            &obj(vec![
                ("preset", Json::s("human")),
                ("arm_angle_deg", Json::num(0.0)),
            ]),
        );
        assert_eq!(np.get("isError").and_then(|x| x.as_bool()), Some(false));

        // solve_foot_locking
        let fl = call_tool(
            "solve_foot_locking",
            &obj(vec![(
                "positions",
                Json::Arr(vec![
                    vec3_json(Vec3::new(0.0, 0.0, 0.01)),
                    vec3_json(Vec3::new(0.005, 0.002, 0.005)),
                    vec3_json(Vec3::new(0.01, 0.005, 0.002)),
                    vec3_json(Vec3::new(0.05, 0.10, 0.15)),
                ]),
            )]),
        );
        assert_eq!(fl.get("isError").and_then(|x| x.as_bool()), Some(false));
    }

    #[test]
    fn resources_and_prompts() {
        let rlist = handle_request(&rpc(1, "resources/list", obj(vec![]))).unwrap();
        let arr = rlist
            .get("result")
            .and_then(|r| r.get("resources"))
            .and_then(|a| a.as_arr())
            .unwrap();
        assert!(arr.len() >= 15);

        let rread = handle_request(&rpc(
            2,
            "resources/read",
            obj(vec![("uri", Json::s("arp://profile/lampiao_gltf"))]),
        ))
        .unwrap();
        assert!(rread.get("result").is_some());

        let plist = handle_request(&rpc(3, "prompts/list", obj(vec![]))).unwrap();
        assert!(plist.get("result").is_some());

        let pget = handle_request(&rpc(
            4,
            "prompts/get",
            obj(vec![
                ("name", Json::s("rig_character")),
                (
                    "arguments",
                    obj(vec![
                        ("preset", Json::s("human")),
                        ("profile", Json::s("lampiao_gltf")),
                    ]),
                ),
            ]),
        ))
        .unwrap();
        assert!(pget.get("result").is_some());
    }

    fn tool_json(result: &Json) -> Json {
        assert_eq!(
            result.get("isError").and_then(Json::as_bool),
            Some(false),
            "{result:?}"
        );
        let text = result
            .get("content")
            .and_then(Json::as_arr)
            .and_then(|a| a.first())
            .and_then(|x| x.get("text"))
            .and_then(Json::as_str)
            .unwrap();
        json::parse(text).unwrap()
    }

    #[test]
    fn new_tools_are_listed_and_callable() {
        let list = tools_list();
        let names: Vec<&str> = list
            .get("tools")
            .and_then(Json::as_arr)
            .unwrap()
            .iter()
            .filter_map(|t| t.get("name").and_then(Json::as_str))
            .collect();
        for n in [
            "evaluate_skinning",
            "simulate_spring_chain",
            "export_skeleton_psk",
            "validate_psk",
        ] {
            assert!(names.contains(&n), "{n} missing");
        }

        // audit_rig with a reference preset adds G10.
        let audit = tool_json(&call_tool(
            "audit_rig",
            &obj(vec![
                ("preset", Json::s("human")),
                ("reference_preset", Json::s("human")),
            ]),
        ));
        let gates = audit.get("gates").and_then(Json::as_arr).unwrap();
        assert!(gates.iter().any(|g| g.get("id").and_then(Json::as_str)
            == Some("G10_reference_chamfer")
            && g.get("pass").and_then(Json::as_bool) == Some(true)));

        let eval = tool_json(&call_tool(
            "evaluate_skinning",
            &json::parse(r#"{"weights": [[["a", 0.05]]]}"#).unwrap(),
        ));
        assert_eq!(
            eval.get("active_support")
                .and_then(|a| a.get("uncovered_count"))
                .and_then(Json::as_f64),
            Some(1.0)
        );

        let spring = tool_json(&call_tool(
            "simulate_spring_chain",
            &json::parse(
                r#"{"rest_offsets": [[0,0,-0.2]], "root_trajectory": [[0,0,1],[0,0,1]],
                    "colliders": [{"center": [0,0,0.85], "radius": 0.1}]}"#,
            )
            .unwrap(),
        ));
        assert_eq!(spring.get("frame_count").and_then(Json::as_f64), Some(2.0));

        let dir = std::env::temp_dir().join(format!("arpc_psk_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("hero.psk");
        let exported = tool_json(&call_tool(
            "export_skeleton_psk",
            &obj(vec![
                ("preset", Json::s("human")),
                ("out_path", Json::s(out.to_str().unwrap())),
                ("rest_psa_frames", Json::num(2.0)),
            ]),
        ));
        let psa_path = exported
            .get("psa_path")
            .and_then(Json::as_str)
            .unwrap()
            .to_string();
        let checked = tool_json(&call_tool(
            "validate_psk",
            &obj(vec![("path", Json::s(out.to_str().unwrap()))]),
        ));
        assert_eq!(checked.get("kind").and_then(Json::as_str), Some("psk"));
        let checked = tool_json(&call_tool(
            "validate_psk",
            &obj(vec![("path", Json::s(&psa_path))]),
        ));
        assert_eq!(checked.get("kind").and_then(Json::as_str), Some("psa"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
