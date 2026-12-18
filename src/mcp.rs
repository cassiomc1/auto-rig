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
    validate_glb_bytes, write_skeleton_with_foot_plants, ActionRange, GlbValidationMode,
};
use crate::json::{self, Json};
use crate::kinematics;
use crate::mathx::parse_vec3;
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
use crate::smart;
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

#[derive(Debug, Clone, PartialEq, Eq)]
struct ToolError {
    code: &'static str,
    message: String,
    fix: String,
}

impl ToolError {
    fn new(code: &'static str, message: impl Into<String>, fix: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            fix: fix.into(),
        }
    }

    fn to_json(&self) -> Json {
        obj(vec![
            ("ok", Json::Bool(false)),
            ("code", Json::s(self.code)),
            ("message", Json::s(&self.message)),
            ("fix", Json::s(&self.fix)),
        ])
    }
}

#[derive(Debug, Clone, Copy)]
enum IoOp {
    Read,
    Write,
}

fn missing_arg(name: &str) -> ToolError {
    ToolError::new(
        "mcp.missing_argument",
        format!("missing required argument '{name}'"),
        format!("Pass the required '{name}' argument matching the tool's inputSchema."),
    )
}

fn missing_array(name: &str) -> ToolError {
    ToolError::new(
        "mcp.missing_argument",
        format!("missing required array '{name}'"),
        format!("Pass a JSON array for '{name}' matching the tool's inputSchema."),
    )
}

fn invalid_arg(message: impl Into<String>, fix: impl Into<String>) -> ToolError {
    ToolError::new("mcp.invalid_argument", message, fix)
}

fn io_err(op: IoOp, path: &str, err: &io::Error) -> ToolError {
    let verb = match op {
        IoOp::Read => "read",
        IoOp::Write => "write",
    };
    let msg = format!("cannot {verb} '{path}': {err}");
    match (op, err.kind()) {
        (IoOp::Read, io::ErrorKind::NotFound) => ToolError::new(
            "io.file_not_found",
            msg,
            format!("Verify that '{path}' exists and pass a readable file path."),
        ),
        (_, io::ErrorKind::PermissionDenied) => ToolError::new(
            "io.permission_denied",
            msg,
            format!("Check filesystem permissions for '{path}' or choose another path."),
        ),
        (IoOp::Read, _) => ToolError::new(
            "io.read_failed",
            msg,
            format!("Ensure '{path}' is a readable regular file."),
        ),
        (IoOp::Write, _) => ToolError::new(
            "io.write_failed",
            msg,
            format!("Ensure the parent directory of '{path}' exists and is writable."),
        ),
    }
}

fn read_bytes(path: &str) -> Result<Vec<u8>, ToolError> {
    std::fs::read(path).map_err(|e| io_err(IoOp::Read, path, &e))
}

fn read_text(path: &str) -> Result<String, ToolError> {
    std::fs::read_to_string(path).map_err(|e| io_err(IoOp::Read, path, &e))
}

fn write_bytes(path: &str, data: &[u8]) -> Result<(), ToolError> {
    std::fs::write(path, data).map_err(|e| io_err(IoOp::Write, path, &e))
}

fn classify_module_error(module: &'static str, msg: String) -> ToolError {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("no such file")
        || lower.contains("os error 2")
        || (lower.contains("cannot read") && lower.contains("not found"))
    {
        return ToolError::new(
            "io.file_not_found",
            msg,
            "Verify that the referenced input file exists and pass a valid path.",
        );
    }
    if lower.starts_with("cannot read") {
        return ToolError::new(
            "io.read_failed",
            msg,
            "Verify that the referenced input file exists and is readable.",
        );
    }
    if lower.starts_with("cannot write") {
        return ToolError::new(
            "io.write_failed",
            msg,
            "Ensure the output directory exists and is writable.",
        );
    }
    // "missing 'bones'" names an argument; "missing action name" is a fault in the input file, which keeps the
    // module's code below
    if lower.starts_with("missing '") || lower.contains("missing required") {
        return ToolError::new(
            "mcp.missing_argument",
            msg,
            "Provide all required arguments as described by tools/list.",
        );
    }
    let (code, fix) = match module {
        "glb" => (
            "glb.invalid_input",
            "Validate the file with validate_glb and ensure it is a valid binary glTF 2.0 (.glb) containing the referenced clips and joints.",
        ),
        "state_machine" => (
            "state_machine.build_failed",
            "Ensure the GLB contains at least one animation clip, 'blend' is >= 0, and 'default' matches a clip name.",
        ),
        "contract" => (
            "contract.invalid",
            "Pass a valid animation-contract.json path or 'extras' for a GLB whose animations[].extras define loop, speed_mps, or events.",
        ),
        "delivery" => (
            "delivery.check_failed",
            "Ensure the exported GLB and its sidecar <out>.manifest.json and <out>.animation-contract.json exist and are valid.",
        ),
        "psk" => (
            "psk.invalid_input",
            "Provide a valid Unreal PSK/PSA binary file or valid rig and mesh inputs.",
        ),
        "rig" => (
            "rig.invalid_definition",
            "Pass a valid arpc.rig JSON object/string (generate one with generate_preset or inspect with validate_rig).",
        ),
        "ik" => (
            "ik.invalid_input",
            "Provide finite 3D positions, a target vector, and positive bone lengths or iteration limits.",
        ),
        "skin" => (
            "skin.invalid_input",
            "Check that mesh vertices, faces/edges, bones, and per-vertex weight arrays match the inputSchema.",
        ),
        "face" => (
            "face.invalid_input",
            "Provide a valid +Z-up, -Y-facing head mesh with finite vertices and triangle indices.",
        ),
        "clothing" => (
            "clothing.invalid_input",
            "Provide valid body and garment meshes, weights, and bone definitions matching the inputSchema.",
        ),
        "surface" => (
            "surface.invalid_input",
            "Provide a mesh with finite vertices, valid triangle indices, and finite query points.",
        ),
        "pose" => (
            "pose.invalid_input",
            "Provide valid bones, 3D point frames, and mapping parameters matching the inputSchema.",
        ),
        "quadruped" => (
            "quadruped.fit_failed",
            "Supply a dense +Z-up quadruped surface point cloud with four distinct legs, or run classify_creature first.",
        ),
        "audit" => (
            "audit.invalid_input",
            "Provide valid animation tracks/timestamps or rig/mesh inputs matching the inputSchema.",
        ),
        "spring" => (
            "spring.invalid_input",
            "Provide finite rest_offsets, root_trajectory, and optional colliders matching the inputSchema.",
        ),
        "template" => (
            "template.fit_failed",
            "Provide a dense +Z-up mesh point cloud and a valid preset or landmark mapping.",
        ),
        "export" => (
            "export.failed",
            "Verify the rig definition, export profile, action ranges, and output path.",
        ),
        "smart" => (
            "smart.invalid_markers",
            "Provide markers as [{joint, position: [x, y, z]}] with finite coordinates.",
        ),
        _ => (
            "mcp.invalid_argument",
            "Inspect the tool's inputSchema via tools/list and fix the invalid argument.",
        ),
    };
    ToolError::new(code, msg, fix)
}

fn load_rig_from_args(args: &Json) -> Result<RigDef, ToolError> {
    if let Some(rig_json) = args.get("rig_json") {
        let res = if let Some(s) = rig_json.as_str() {
            RigDef::from_json_str(s)
        } else {
            RigDef::from_json(rig_json)
        };
        return res.map_err(|e| classify_module_error("rig", e));
    }
    if let Some(path) = args.get("rig_path").and_then(|x| x.as_str()) {
        let content = read_text(path).map_err(|mut e| {
            e.message = e
                .message
                .replacen("cannot read '", "cannot read rig_path '", 1);
            e
        })?;
        return RigDef::from_json_str(&content).map_err(|e| classify_module_error("rig", e));
    }
    if let Some(preset) = args.get("preset").and_then(|x| x.as_str()) {
        let name = args
            .get("character_name")
            .and_then(|x| x.as_str())
            .unwrap_or("character1");
        return presets::by_name(preset, name).map_err(|e| {
            ToolError::new(
                "rig.unknown_preset",
                e,
                "Call list_catalog to see supported preset names (human, dog, horse, bird, stickman_2d, empty).",
            )
        });
    }
    Err(ToolError::new(
        "mcp.missing_argument",
        "provide one of 'rig_json', 'rig_path', or 'preset'",
        "Pass 'rig_json', 'rig_path', or a built-in 'preset' (e.g. 'human').",
    ))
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

fn tool_err(err: &ToolError) -> Json {
    obj(vec![
        (
            "content",
            Json::Arr(vec![obj(vec![
                ("type", Json::s("text")),
                ("text", Json::s(&json::stringify(&err.to_json()))),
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
            "List all built-in rig presets (human, dog, horse, bird, stickman_2d, empty), export profiles (lampiao_gltf, unity_humanoid, ue5_mannequin, godot_humanoid, vrm_humanoid, mixamo, universal, unreal_psk), and retarget/remap presets (mixamo, rokoko, xsens, ue5_mannequin, unity_humanoid, cc4).",
            schema_obj(vec![], &[]),
        ),
        tool_def(
            "generate_preset",
            "Generate a validated RigDef JSON (schema arpc.rig v1) for a preset. Supports parameterized spine counts (1-64) for human rigs and optional saving to disk.",
            schema_obj(
                vec![
                    ("preset", prop_str("Preset name: human | dog | horse | bird | stickman_2d | empty")),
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
                    (
                        "foot_plants",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Optional footstep contact timestamps [{time, frame, side: 'l'|'r', pos: [x,y,z]}] for the sidecar manifest")),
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
            "split_clip",
            "Cut one clip of a .glb that holds several motions back to back (a one-click bake of idle, wave and jump) into named clips that each start at 0 s. Boundaries count keys on the channel with the most keys (keys per clip, default equal parts); channels with fewer keys are sampled at each clip's ends. CUBICSPLINE samplers are refused.",
            schema_obj(
                vec![
                    ("glb_path", prop_str("Input .glb")),
                    ("out_path", prop_str("Output .glb")),
                    ("clip", prop_str("Clip to cut (exact name or the part after the last '|')")),
                    ("names", prop_arr("One name per new clip, in time order", "string")),
                    ("keys", prop_num("Keys per new clip (default: equal parts)")),
                ],
                &["glb_path", "out_path", "clip", "names"],
            ),
        ),
        tool_def(
            "state_machine",
            "Describe a character's clips as a neutral animation state machine JSON or Mermaid stateDiagram-v2 for a game engine (Godot AnimationTree, Unity Animator, or hand-written): states, parameters and transitions. Idle-like clips are the default, walk/run/sprint follow a speed parameter, fly/hover/glide/flap a flying flag, and one-shots (jump, wave, attack, or any clip whose end does not match its start) fire on their own trigger and return to the default. The GLB is not changed.",
            schema_obj(
                vec![
                    ("glb_path", prop_str("Input .glb")),
                    ("out_path", prop_str("Optional path to write the JSON or Mermaid diagram")),
                    ("default", prop_str("Default state (clip name); default: the first idle-like clip")),
                    ("blend", prop_num("Cross-fade between loops in seconds (default 0.2; triggers use half)")),
                    ("contract", prop_str("Animation contract: an animation-contract.json path, or 'extras' for the GLB's animations[].extras. Its loop/speed_mps terms override the names and seams, and states list their events")),
                    (
                        "format",
                        obj(vec![
                            ("type", Json::s("string")),
                            (
                                "enum",
                                Json::Arr(vec![Json::s("json"), Json::s("mermaid")]),
                            ),
                            (
                                "description",
                                Json::s("Output format: 'json' (default) or 'mermaid' (Mermaid stateDiagram-v2 diagram)"),
                            ),
                        ]),
                    ),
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
                    ("split_clips", prop_bool("Export one clip per chained animation, named after it, instead of one strip (default false)")),
                    ("prepare_face", prop_bool("Run Prepare Face before skinning: fill the mouth and brow shape keys from the head geometry instead of leaving them empty (default false)")),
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
                    ("preset", prop_str("Rig preset: human | dog | horse | bird | stickman_2d | empty (default: human)")),
                    ("profile", prop_str("Export profile: lampiao_gltf | unity_humanoid | ue5_mannequin | godot_humanoid | universal (default: lampiao_gltf)")),
                    ("out_path", prop_str("Output .glb or .fbx file path")),
                    ("input_mesh", prop_str("Optional .glb/.gltf/.fbx/.obj mesh path to import and auto-bind (uses procedural character if omitted)")),
                    ("spine_count", prop_int("Human spine count 1..64, snapped to the nearest bundled Blender preset. The result reports the actual count")),
                    ("bake", prop_bool("Bake animation during export (default: false)")),
                    ("root_motion", prop_bool("Extract root motion onto armature object (default: false)")),
                    ("blender_bin", prop_str("Optional path to blender binary (default: 'blender' on PATH)")),
                ],
                &["out_path"],
            ),
        ),
        tool_def(
            "audit_clip",
            "Kinematic clip auditor for evaluated/retargeted animation frames: detects foot sliding during stance (> foot_slide_threshold m/frame), pole-vector / joint inversion (elbow/knee backward flip), IK over-reach (hyperextension past upper_len + lower_len + tolerance), and end-effector velocity jumps on non-cut frames. Returns structured issues and overall ok flag.",
            schema_obj(
                vec![
                    (
                        "frames",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Per-frame bone world positions: [{bone_name: [x,y,z], ...}, ...]")),
                        ]),
                    ),
                    ("fps", prop_num("Clip frame rate in frames per second (default: 30)")),
                    ("ground_z", prop_num("Ground plane height in Z (default: 0.0)")),
                    ("cut_frames", prop_arr("Shot cut frame indices where frame-to-frame checks are skipped", "integer")),
                    ("feet", prop_arr("Foot bone names checked for stance sliding (default: inferred from leg limbs)", "string")),
                    ("end_effectors", prop_arr("Hand/foot bone names checked for velocity jumps (default: feet + limb end bones)", "string")),
                    (
                        "limbs",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Limb chains [{name, kind?: 'leg'|'arm', root_bone, mid_bone, end_bone, target_bone?, upper_len, lower_len, bend_hint?: [x,y,z]}]")),
                        ]),
                    ),
                    ("stance_height_threshold", prop_num("Max Z height above ground_z counted as stance contact (default: 0.05)")),
                    ("foot_slide_threshold", prop_num("Max horizontal XY displacement per frame during stance in meters (default: 0.025)")),
                    ("over_reach_tolerance", prop_num("Allowed hyperextension beyond upper_len + lower_len in meters (default: 0.015)")),
                    ("inversion_dot_threshold", prop_num("Bend direction dot-product threshold below which joint flip is flagged (default: -0.05)")),
                    ("max_end_effector_speed", prop_num("Max end-effector speed on non-cut frames in m/s (default: 12.0)")),
                    ("max_jump_distance", prop_num("Optional explicit per-frame distance cap in meters, overriding max_end_effector_speed / fps")),
                ],
                &["frames"],
            ),
        ),
        tool_def(
            "generate_cycle",
            "Deterministic procedural walk/run/idle/wave/talk cycle generator coupled to a RigDef's actual limb lengths. Uses a trapezoidal velocity ramp and path-position-clocked planted-foot walking (zero stance sliding), emits exact foot_plants timestamps [{time, frame, side, pos}] for Lampiao/Imaginai SFX sync, and optionally writes a skeleton GLB + manifest.json with foot_plants.",
            schema_obj(
                vec![
                    ("cycle", prop_str("Cycle kind: walk | run | idle | wave | talk (default: walk)")),
                    ("rig_json", obj(vec![("description", Json::s("RigDef JSON object or string"))])),
                    ("rig_path", prop_str("Path to a RigDef JSON file on disk")),
                    ("preset", prop_str("Built-in rig preset: human | stickman_2d | dog | horse | bird | empty (default: human)")),
                    ("character_name", prop_str("Character name when using preset")),
                    ("duration", prop_num("Clip duration in seconds (default: 2.0)")),
                    ("fps", prop_num("Sampling frame rate (default: 30.0)")),
                    ("speed", prop_num("Optional target cruise speed in m/s (defaults coupled to leg length)")),
                    ("stride", prop_num("Optional full stride length in meters (defaults coupled to leg length)")),
                    ("seed", prop_int("Deterministic PRNG seed (default: 42)")),
                    ("ground_z", prop_num("Ground plane Z height (default: 0.0)")),
                    ("accel_frac", prop_num("Fraction of duration spent accelerating (default: 0.2)")),
                    ("decel_frac", prop_num("Fraction of duration spent decelerating (default: 0.2)")),
                    ("glb_out_path", prop_str("Optional .glb output path; also writes sidecar .manifest.json with foot_plants")),
                    ("profile", prop_str("Export profile when glb_out_path is set (default: lampiao_gltf)")),
                ],
                &[],
            ),
        ),
        tool_def(
            "morph_rig_skin",
            "Pure-data 2D planar MorphRig & 2D linear blend skinning (LBS) helper for stickman_2d and 2D cutout meshes. Enforces parent_index < bone_index for deterministic single-pass subtree FK, binds 2D vertices with radial falloff weights (max 4 influences), evaluates 2D LBS deformation, and optionally exports a lampiao_gltf-compatible skinned .glb.",
            schema_obj(
                vec![
                    ("morph_rig", obj(vec![("description", Json::s("Optional explicit MorphRig JSON object ({name, plane, bones:[...]})"))])),
                    ("rig_json", obj(vec![("description", Json::s("RigDef JSON object or string"))])),
                    ("rig_path", prop_str("Path to a RigDef JSON file on disk")),
                    ("preset", prop_str("Built-in preset (default: stickman_2d)")),
                    ("character_name", prop_str("Character name when using preset")),
                    ("plane", prop_str("Planar projection: xz | xy (default: xz)")),
                    ("radius", prop_num("Optional uniform bone influence radius in meters (default: 0.65 * bone_len)")),
                    ("max_influences", prop_int("Max bone influences per vertex, 1..=4 (default: 4)")),
                    (
                        "local_angles_rad",
                        prop_arr("Optional per-bone local 2D rotation deltas in radians for single-pass FK", "number"),
                    ),
                    (
                        "root_translation",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Optional 2D root translation offset [u, v]")),
                        ]),
                    ),
                    (
                        "vertices",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("2D mesh vertices [[u, v], ...]")),
                        ]),
                    ),
                    (
                        "triangles",
                        obj(vec![
                            ("type", Json::s("array")),
                            ("description", Json::s("Triangle vertex index triples [[a, b, c], ...], required when out_path is set")),
                        ]),
                    ),
                    ("out_path", prop_str("Optional .glb output path to write the skinned 2D cutout GLB")),
                    ("profile", prop_str("Export profile when out_path is set (default: lampiao_gltf)")),
                ],
                &["vertices"],
            ),
        ),
        tool_def(
            "bind_voxel_geodesic",
            "Interior voxel-grid geodesic skinning (26-neighbor Dijkstra strictly inside solid voxels): prevents weight bleed across air gaps between adjacent limbs/fingers, bridges disconnected shells (clothes, armor, buttons) within link_dis, supports 'square' and 'exp' falloff, C0 top-K sparsification (max 4), and normalization.",
            schema_obj(
                vec![
                    ("mesh", metric_mesh_schema()),
                    ("positions", prop_list("Or flat mesh vertices [[x,y,z], ...]", prop_vec3("Vertex position"))),
                    ("triangles", obj(vec![("type", Json::s("array")), ("description", Json::s("Or flat triangle indices [[a,b,c], ...]"))])),
                    ("bones", obj(vec![("type", Json::s("array")), ("description", Json::s("Bone segments [{name, head:[x,y,z], tail:[x,y,z]}]"))])),
                    ("rig", obj(vec![("description", Json::s("Or inline RigDef JSON object"))])),
                    ("preset", prop_str("Or built-in preset name")),
                    ("resolution", prop_int("Solid voxel grid resolution 8..=256 (default: 48)")),
                    ("max_influences", prop_int("Max bone influences per vertex 1..=32 (default: 4)")),
                    ("falloff", prop_str("Weight falloff kernel: square | exp (default: square)")),
                    ("alpha", prop_num("Falloff exponent/rate (default: 2.0)")),
                    ("clean_threshold", prop_num("Small-weight cleanup threshold (default: 0.01)")),
                    ("link_dis", prop_num("Distance threshold in meters to bridge disconnected shells (default: 0.05)")),
                ],
                &[],
            ),
        ),
        tool_def(
            "bind_volumetric_geodesic",
            "Visibility-gated volumetric geodesic skinning: casts BVH ray_triangle visibility checks from each bone segment to each vertex; directly visible vertices take direct interior Euclidean distance while occluded vertices follow shortest surface geodesic paths from the bone's visible set, converted to C0 top-K normalized weights.",
            schema_obj(
                vec![
                    ("mesh", metric_mesh_schema()),
                    ("positions", prop_list("Or flat mesh vertices [[x,y,z], ...]", prop_vec3("Vertex position"))),
                    ("triangles", obj(vec![("type", Json::s("array")), ("description", Json::s("Or flat triangle indices [[a,b,c], ...]"))])),
                    ("bones", obj(vec![("type", Json::s("array")), ("description", Json::s("Bone segments [{name, head:[x,y,z], tail:[x,y,z]}]"))])),
                    ("rig", obj(vec![("description", Json::s("Or inline RigDef JSON object"))])),
                    ("preset", prop_str("Or built-in preset name")),
                    ("max_influences", prop_int("Max bone influences per vertex 1..=32 (default: 4)")),
                    ("falloff", prop_str("Weight falloff kernel: square | exp (default: square)")),
                    ("alpha", prop_num("Falloff exponent/rate (default: 2.0)")),
                    ("clean_threshold", prop_num("Small-weight cleanup threshold (default: 0.01)")),
                    ("link_dis", prop_num("Maximum gap to a fully occluded shell, in meters (default 0.05, 0 disables)")),
                ],
                &[],
            ),
        ),
        tool_def(
            "refine_rig",
            "Deterministic metric-guided rig and skin refiner (no ML): iteratively pulls outside-mesh joints into the solid voxel interior while preserving parent-child connectivity, and applies localized graph-Laplacian weight smoothing around high-stretch edges under default test poses. Returns before/after containment, worst stretch, active support, and refined bones/weights.",
            schema_obj(
                vec![
                    ("mesh", metric_mesh_schema()),
                    ("bones", obj(vec![("type", Json::s("array")), ("description", Json::s("Bones [{name, parent?, head:[x,y,z], tail:[x,y,z]}]"))])),
                    ("rig", obj(vec![("description", Json::s("Or inline RigDef JSON object"))])),
                    ("preset", prop_str("Or built-in preset name")),
                    ("weights", obj(vec![("type", Json::s("array")), ("description", Json::s("Optional per-vertex [[bone, weight], ...] arrays to refine"))])),
                    ("voxel_resolution", prop_int("Solid voxel resolution 8..=256 (default: 48)")),
                    ("max_containment_iters", prop_int("Max containment iterations 0..=64 (default: 8)")),
                    ("min_bone_inside", prop_num("Target minimum inside fraction per bone (default: 0.95)")),
                    ("pull_step", prop_num("Line-search pull step in (0, 1] (default: 0.5)")),
                    ("max_skin_iters", prop_int("Max skin smoothness iterations 0..=64 (default: 12)")),
                    ("max_stretch", prop_num("Target maximum edge stretch ratio >= 1.0 (default: 1.35)")),
                    ("pose_angle", prop_num("Test pose bend angle in radians (default: pi/4)")),
                    ("smooth_strength", prop_num("Localized Laplacian smoothing blend 0..1 (default: 0.5)")),
                    ("max_influences", prop_int("Max influences per vertex 1..=32 (default: 4)")),
                ],
                &["mesh"],
            ),
        ),
        tool_def(
            "extract_mst_skeleton",
            "Extract a topologically ordered hierarchical RigDef for arbitrary/Generic creatures via Prim's Minimum Spanning Tree with an outside-mesh edge penalty, volumetric clearance + graph centrality root selection, and interior-clipped leaf bone tails.",
            schema_obj(
                vec![
                    ("mesh", metric_mesh_schema()),
                    ("positions", prop_list("Or flat mesh vertices [[x,y,z], ...]", prop_vec3("Vertex position"))),
                    ("triangles", obj(vec![("type", Json::s("array")), ("description", Json::s("Or flat triangle indices [[a,b,c], ...]"))])),
                    ("nodes", prop_list("Optional candidate skeleton joint positions [[x,y,z], ...] (extracted automatically from curve skeleton if omitted)", prop_vec3("Node position"))),
                    ("name", prop_str("Output RigDef name (default: creature)")),
                    ("voxel_size", prop_num("Curve-skeleton voxel size in meters (default: 0.08)")),
                    ("voxel_resolution", prop_int("Solid voxel grid resolution 8..=256 (default: 40)")),
                    ("outside_penalty", prop_num("Penalty multiplier for edges leaving the mesh interior (default: 12.0)")),
                    ("edge_samples", prop_int("Interior sample count along each candidate edge 1..=64 (default: 8)")),
                ],
                &[],
            ),
        ),
        tool_def(
            "classify_rig_parts",
            "Classify rig bones (ARP, Mixamo, UE5, Unity, VRM/VRoid, or generic) into canonical anatomical parts (body, head, left/right arm/hand/leg, hair, skirt, cape, tail, accessory, other), check per-part L/R symmetry, emit deterministic canonical part ordering, and report detected secondary spring chains.",
            schema_obj(
                vec![
                    ("bones", obj(vec![("type", Json::s("array")), ("description", Json::s("Bone names [\"name\", ...] or [{name, parent?}, ...]"))])),
                    ("rig", obj(vec![("description", Json::s("Or inline RigDef JSON object"))])),
                    ("preset", prop_str("Or built-in preset name")),
                ],
                &[],
            ),
        ),
        tool_def(
            "generate_hair_bones",
            "Create ordered hair bones and normalized guide bindings from root-to-tip paths, with optional HairDeck chain predictions.",
            schema_obj(vec![
                ("anchor_parent", prop_str("Name of the existing head bone")),
                ("guides", obj(vec![("type", Json::s("array")), ("description", Json::s("Objects with path: xyz points, optional segments, fringe and normalized samples"))])),
                ("predictions", obj(vec![("type", Json::s("array")), ("description", Json::s("Optional chains in the same rest space"))])),
            ], &["anchor_parent", "guides"]),
        ),
        tool_def(
            "detect_spring_chains",
            "Automatically detect secondary spring-bone chains (hair, skirt, cape, tail, ear, ribbon, breast, coat) across VRoid, VRM, Mixamo, ARP, and generic naming conventions, ordered root-to-tip with per-category Verlet physics defaults (stiffness, damping, gravity, node_radius).",
            schema_obj(
                vec![
                    ("bones", obj(vec![("type", Json::s("array")), ("description", Json::s("Bone names [\"name\", ...] or [{name, parent?}, ...]"))])),
                    ("rig", obj(vec![("description", Json::s("Or inline RigDef JSON object"))])),
                    ("preset", prop_str("Or built-in preset name")),
                ],
                &[],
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
                        ("description", Json::s("human | dog | horse | bird | stickman_2d | empty")),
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

fn dispatch_tool(name: &str, args: &Json) -> Result<Json, ToolError> {
    let parse_v3 = |v: &Json, field: &str| {
        parse_vec3(v, field).map_err(|e| {
            invalid_arg(
                e,
                format!("Pass '{field}' as a 3-element array of finite numbers [x, y, z]."),
            )
        })
    };
    match name {
        "list_catalog" => Ok(catalog_json()),

        "generate_preset" => {
            let preset = args
                .get("preset")
                .and_then(|x| x.as_str())
                .ok_or_else(|| missing_arg("preset"))?;
            let char_name = args
                .get("character_name")
                .and_then(|x| x.as_str())
                .unwrap_or("character1");
            let rig = if preset == "human" {
                presets::human_with_spine_count(char_name, spine_count(args)?)
            } else {
                presets::by_name(preset, char_name).map_err(|e| {
                    ToolError::new(
                        "rig.unknown_preset",
                        e,
                        "Call list_catalog to inspect supported presets (human, dog, horse, bird, stickman_2d, empty).",
                    )
                })?
            };
            let errors = rig.validate();
            if !errors.is_empty() {
                return Err(ToolError::new(
                    "rig.validation_failed",
                    format!("generated preset invalid: {}", errors.join("; ")),
                    "Adjust the preset options (such as spine_count) or inspect the rig with validate_rig.",
                ));
            }
            if let Some(out) = args.get("out_path").and_then(|x| x.as_str()) {
                write_bytes(out, rig.to_json_string().as_bytes())?;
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
                write_bytes(out, json::stringify(&doc).as_bytes())?;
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
                .ok_or_else(|| missing_array("markers"))?;
            let mut markers =
                smart::parse_markers(arr).map_err(|e| classify_module_error("smart", e))?;
            if mirror {
                markers = smart::mirror_markers(&markers);
            }
            let template = presets::by_name(preset_name, char_name).map_err(|e| {
                ToolError::new(
                    "rig.unknown_preset",
                    e,
                    "Call list_catalog to inspect supported presets (human, dog, horse, bird, empty).",
                )
            })?;
            let solved = smart::solve_body(&template, &markers);
            if let Some(out) = args.get("out_path").and_then(|x| x.as_str()) {
                write_bytes(out, solved.to_json_string().as_bytes())?;
            }
            Ok(solved.to_json())
        }

        "detect_fingers" => {
            let arr = args
                .get("points")
                .and_then(|x| x.as_arr())
                .ok_or_else(|| missing_array("points"))?;
            let voxel = voxel_size(args, 0.008)?;
            let origin = match args.get("origin") {
                Some(v) => parse_v3(v, "origin")?,
                None => Vec3::new(0.0, 0.0, 0.0),
            };
            let mut pts = Vec::with_capacity(arr.len());
            for (i, p) in arr.iter().enumerate() {
                pts.push(parse_v3(p, &format!("points[{i}]"))?);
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
                .ok_or_else(|| missing_array("weights"))?;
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
                let pairs = vert.as_arr().ok_or_else(|| {
                    invalid_arg(
                        format!("weights[{vi}] must be an array of [bone, weight]"),
                        "Format each vertex entry in 'weights' as [[bone_name, weight], ...].",
                    )
                })?;
                let mut vw: skin::VertexWeights = Vec::with_capacity(pairs.len());
                for p in pairs {
                    let pa = p.as_arr().ok_or_else(|| {
                        invalid_arg(
                            format!("weights[{vi}] entry must be [bone, weight]"),
                            "Format each influence pair as [bone_name, numeric_weight].",
                        )
                    })?;
                    if pa.len() != 2 {
                        return Err(invalid_arg(
                            format!("weights[{vi}] entry must have 2 items"),
                            "Each influence entry must have exactly 2 elements: [bone_name, weight].",
                        ));
                    }
                    let b = pa[0].as_str().ok_or_else(|| {
                        invalid_arg(
                            "bone name must be string",
                            "Use a string bone name as the first item of each [bone, weight] pair.",
                        )
                    })?;
                    let w = pa[1].as_f64().ok_or_else(|| {
                        invalid_arg(
                            "weight must be number",
                            "Use a finite numeric weight as the second item of each [bone, weight] pair.",
                        )
                    })? as f32;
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

        "audit_animation" => {
            audit::audit_animation_json(args).map_err(|e| classify_module_error("audit", e))
        }
        "solve_fabrik" => {
            kinematics::solve_fabrik_json(args).map_err(|e| classify_module_error("ik", e))
        }
        "bind_geodesic" => {
            skin::bind_geodesic_json(args).map_err(|e| classify_module_error("skin", e))
        }
        "face_shapes" => {
            crate::face::face_shapes_json(args).map_err(|e| classify_module_error("face", e))
        }
        "transfer_weights_surface" => crate::clothing::transfer_weights_surface_json(args)
            .map_err(|e| classify_module_error("clothing", e)),
        "clothing_stress" => crate::clothing::clothing_stress_json(args)
            .map_err(|e| classify_module_error("clothing", e)),
        "cull_hidden_faces" => crate::clothing::cull_hidden_faces_json(args)
            .map_err(|e| classify_module_error("clothing", e)),
        "inside_mesh" => {
            crate::surface::inside_mesh_json(args).map_err(|e| classify_module_error("surface", e))
        }
        "fit_clothing" => crate::garment_fit::fit_clothing_json(args)
            .map_err(|e| classify_module_error("clothing", e)),
        "pose_from_points" => crate::pose_points::pose_from_points_json(args)
            .map_err(|e| classify_module_error("pose", e)),

        "solve_two_bone_ik" => {
            let root = parse_v3(args.get("root").ok_or_else(|| missing_arg("root"))?, "root")?;
            let target = parse_v3(
                args.get("target").ok_or_else(|| missing_arg("target"))?,
                "target",
            )?;
            let pole = parse_v3(args.get("pole").ok_or_else(|| missing_arg("pole"))?, "pole")?;
            let len1 = args
                .get("len1")
                .and_then(|x| x.as_f64())
                .ok_or_else(|| missing_arg("len1"))? as f32;
            let len2 = args
                .get("len2")
                .and_then(|x| x.as_f64())
                .ok_or_else(|| missing_arg("len2"))? as f32;
            let softness = args.get("softness").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            if !(len1 > 0.0 && len2 > 0.0 && (len1 + len2).is_finite() && softness.is_finite()) {
                return Err(invalid_arg(
                    "IK requires positive finite lengths and finite softness",
                    "Pass positive finite numbers for 'len1' and 'len2' and a finite 'softness'.",
                ));
            }
            let mut eff_target = kinematics::soft_ik_adjust(root, target, len1 + len2, softness);
            // Unequal bones cannot fold closer than their length difference.
            let delta = eff_target - root;
            let min_reach = (len1 - len2).abs();
            let distance = delta.length();
            if distance > 0.0 && distance < min_reach {
                eff_target = root + delta * (min_reach / distance);
            }
            let joint = kinematics::two_bone_ik(root, pole, eff_target, len1, len2).ok_or_else(
                || {
                    ToolError::new(
                        "ik.degenerate",
                        "degenerate IK configuration",
                        "Ensure 'root', 'target', and 'pole' are not degenerate/coincident so the IK plane is well-defined.",
                    )
                },
            )?;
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
                return remap::preset_to_json(preset).map_err(|e| {
                    ToolError::new(
                        "remap.unknown_preset",
                        e,
                        "Call list_catalog to inspect supported remap_presets (mixamo, rokoko, xsens, ue5_mannequin, unity_humanoid, cc4).",
                    )
                });
            }
            let src_arr = args
                .get("source_bones")
                .and_then(|x| x.as_arr())
                .ok_or_else(|| {
                    ToolError::new(
                    "mcp.missing_argument",
                    "provide 'preset' or 'source_bones'",
                    "Pass either a built-in remap 'preset' name or a 'source_bones' string array.",
                )
                })?;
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
                .ok_or_else(|| missing_array("bones"))?;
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
                .ok_or_else(|| missing_arg("profile"))?;
            let profile = export_profiles::builtin(pname).map_err(|e| {
                ToolError::new(
                    "export.unknown_profile",
                    e,
                    "Call list_catalog to see supported export_profiles (lampiao_gltf, unity_humanoid, ue5_mannequin, godot_humanoid, universal).",
                )
            })?;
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
            let pname = args
                .get("profile")
                .and_then(|x| x.as_str())
                .unwrap_or(export_profiles::DEFAULT_PROFILE);
            let profile = export_profiles::builtin(pname).map_err(|e| {
                ToolError::new(
                    "export.unknown_profile",
                    e,
                    "Call list_catalog to inspect supported export_profiles.",
                )
            })?;
            let out_path = args
                .get("out_path")
                .and_then(|x| x.as_str())
                .ok_or_else(|| missing_arg("out_path"))?;
            let actions = match args.get("actions") {
                None => Vec::new(),
                Some(Json::Arr(items)) => items
                    .iter()
                    .map(ActionRange::from_json)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| {
                        invalid_arg(
                            e,
                            "Format each action as {name, frame_start, frame_end} with integer frames and frame_start <= frame_end.",
                        )
                    })?,
                _ => {
                    return Err(invalid_arg(
                        "actions must be an array",
                        "Pass 'actions' as an array of {name, frame_start, frame_end} objects.",
                    ))
                }
            };
            let foot_plants = match args.get("foot_plants") {
                None | Some(Json::Null) => Vec::new(),
                Some(Json::Arr(items)) => items
                    .iter()
                    .map(kinematics::FootPlant::from_json)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| {
                        invalid_arg(
                            e,
                            "Format each foot_plant as {time, frame, side: 'l'|'r', pos: [x,y,z]}.",
                        )
                    })?,
                _ => {
                    return Err(invalid_arg(
                        "foot_plants must be an array",
                        "Pass 'foot_plants' as an array of {time, frame, side, pos} objects.",
                    ))
                }
            };
            let result =
                write_skeleton_with_foot_plants(&rig, &profile, &actions, &foot_plants, out_path)
                    .map_err(|e| classify_module_error("export", e))?;
            Ok(obj(vec![
                ("glb_path", Json::s(out_path)),
                ("manifest_path", Json::Str(result.manifest_path)),
                ("byte_length", Json::num(result.byte_length as f64)),
                ("profile", Json::s(&profile.name)),
                ("manifest", result.manifest),
            ]))
        }

        "export_skeleton_psk" => {
            let rig = load_rig_from_args(args)?;
            let errs = rig.validate();
            if !errs.is_empty() {
                return Err(ToolError::new(
                    "rig.validation_failed",
                    format!("rig invalid: {}", errs.join("; ")),
                    "Fix the reported rig validation errors using validate_rig before exporting.",
                ));
            }
            let profile = export_profiles::builtin(
                args.get("profile")
                    .and_then(Json::as_str)
                    .unwrap_or("unreal_psk"),
            )
            .map_err(|e| {
                ToolError::new(
                    "export.unknown_profile",
                    e,
                    "Call list_catalog to inspect supported export_profiles.",
                )
            })?;
            let out_path = args
                .get("out_path")
                .and_then(Json::as_str)
                .ok_or_else(|| missing_arg("out_path"))?;
            let scale = args
                .get("unit_scale")
                .and_then(Json::as_f64)
                .unwrap_or_else(|| profile.setting_f64("unit_scale", 100.0))
                as f32;
            let mesh = match args.get("mesh") {
                Some(m) => {
                    let parsed = skin_metrics::parse_mesh(m)
                        .map_err(|e| classify_module_error("skin", e))?;
                    let weights = skin_metrics::parse_weights(args.get("weights").ok_or_else(
                        || {
                            ToolError::new(
                                "mcp.missing_argument",
                                "'mesh' needs per-vertex 'weights'",
                                "Pass a 'weights' array with one influence list per mesh vertex when 'mesh' is provided.",
                            )
                        },
                    )?)
                    .map_err(|e| classify_module_error("skin", e))?;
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
            let data = psk::psk_from_rig(&rig, &profile, scale, mesh.as_ref())
                .map_err(|e| classify_module_error("psk", e))?;
            let bytes = psk::write_psk(&data).map_err(|e| classify_module_error("psk", e))?;
            write_bytes(out_path, &bytes)?;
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
                let psa_bytes =
                    psk::write_psa(&psa).map_err(|e| classify_module_error("psk", e))?;
                write_bytes(&psa_path, &psa_bytes)?;
                out.push(("psa_path", Json::s(&psa_path)));
            }
            Ok(obj(out))
        }

        "validate_psk" => {
            let path = args
                .get("path")
                .and_then(Json::as_str)
                .ok_or_else(|| missing_arg("path"))?;
            let data = read_bytes(path)?;
            psk::describe(&data).map_err(|e| classify_module_error("psk", e))
        }

        "validate_glb" => {
            let path = args
                .get("glb_path")
                .and_then(|x| x.as_str())
                .ok_or_else(|| missing_arg("glb_path"))?;
            let strict = args
                .get("strict_lampiao")
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            let data = read_bytes(path)?;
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
                    let name = g.get("name").and_then(Json::as_str).ok_or_else(|| {
                        invalid_arg(
                            "moving_groups[].name must be a string",
                            "Set a string 'name' on every entry of 'moving_groups'.",
                        )
                    })?;
                    let joints = g
                        .get("joints")
                        .and_then(Json::as_arr)
                        .ok_or_else(|| {
                            invalid_arg(
                                "moving_groups[].joints must be an array",
                                "Set a string array 'joints' on every entry of 'moving_groups'.",
                            )
                        })?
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
                let joints = crate::glb_anim::skin_joint_names(&data)
                    .map_err(|e| classify_module_error("glb", e))?;
                moving_groups.extend(
                    crate::glb_anim::quadruped_leg_groups(&joints)
                        .map_err(|e| classify_module_error("glb", e))?,
                );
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
            let (errors, detail) = crate::glb_anim::check_contract(&data, &contract)
                .map_err(|e| classify_module_error("glb", e))?;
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
                .ok_or_else(|| missing_arg("glb_path"))?;
            let format = match args.get("format") {
                None | Some(Json::Null) => "json",
                Some(Json::Str(s)) if matches!(s.as_str(), "json" | "mermaid") => s.as_str(),
                Some(_) => {
                    return Err(invalid_arg(
                        "format must be 'json' or 'mermaid'",
                        "Set 'format' to 'json' (default) or 'mermaid'.",
                    ))
                }
            };
            let blend = match args.get("blend") {
                None | Some(Json::Null) => 0.2,
                Some(Json::Num(n)) => *n,
                Some(_) => {
                    return Err(invalid_arg(
                        "blend must be a non-negative number of seconds",
                        "Pass a finite non-negative number for 'blend' (e.g. 0.2).",
                    ))
                }
            };
            let data = read_bytes(path)?;
            let clips = crate::glb_anim::clip_summaries(&data)
                .map_err(|e| classify_module_error("glb", e))?;
            let name = std::path::Path::new(path)
                .file_name()
                .map_or(path.to_string(), |n| n.to_string_lossy().into_owned());
            let contract = match args.get("contract").and_then(Json::as_str) {
                Some(c) => Some(
                    crate::anim_contract::load(c, &data)
                        .map_err(|e| classify_module_error("contract", e))?,
                ),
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
                    blend,
                    contract,
                },
            )
            .map_err(|e| classify_module_error("state_machine", e))?;
            if format == "mermaid" {
                let diagram = crate::state_machine::to_mermaid(&sm);
                if let Some(out) = args.get("out_path").and_then(Json::as_str) {
                    write_bytes(out, diagram.as_bytes())?;
                }
                let default_state = sm
                    .get("default")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_string();
                Ok(obj(vec![
                    ("format", Json::s("mermaid")),
                    ("glb", Json::s(&name)),
                    ("default", Json::s(&default_state)),
                    ("mermaid", Json::s(&diagram)),
                ]))
            } else {
                if let Some(out) = args.get("out_path").and_then(Json::as_str) {
                    write_bytes(out, crate::json::stringify(&sm).as_bytes())?;
                }
                Ok(sm)
            }
        }

        "check_delivery" => {
            let path = args
                .get("glb_path")
                .and_then(Json::as_str)
                .ok_or_else(|| missing_arg("glb_path"))?;
            let data = read_bytes(path)?;
            let want = crate::delivery::load_expected(
                path,
                args.get("manifest").and_then(Json::as_str),
                args.get("contract").and_then(Json::as_str),
                args.get("height").and_then(Json::as_f64),
            )
            .map_err(|e| classify_module_error("delivery", e))?;
            let report = crate::delivery::check(&data, &want)
                .map_err(|e| classify_module_error("delivery", e))?;
            if let Some(out) = args.get("out_path").and_then(Json::as_str) {
                write_bytes(out, crate::json::stringify(&report).as_bytes())?;
            }
            Ok(report)
        }
        "anim_contract" => {
            let path = args
                .get("glb_path")
                .and_then(Json::as_str)
                .ok_or_else(|| missing_arg("glb_path"))?;
            let data = read_bytes(path)?;
            let spec = args
                .get("contract")
                .and_then(Json::as_str)
                .unwrap_or("extras");
            let contract = crate::anim_contract::load(spec, &data)
                .map_err(|e| classify_module_error("contract", e))?;
            let clips = crate::glb_anim::clip_summaries(&data)
                .map_err(|e| classify_module_error("glb", e))?;
            let report = crate::anim_contract::check(&contract, &clips);
            if let Some(out) = args.get("out_path").and_then(Json::as_str) {
                write_bytes(out, crate::json::stringify(&report).as_bytes())?;
            }
            Ok(report)
        }
        "step_clips" => {
            let path = args
                .get("glb_path")
                .and_then(Json::as_str)
                .ok_or_else(|| missing_arg("glb_path"))?;
            let out_path = args
                .get("out_path")
                .and_then(Json::as_str)
                .ok_or_else(|| missing_arg("out_path"))?;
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
                Some(_) => {
                    return Err(invalid_arg(
                        "every must be a whole number of at least 2",
                        "Pass an integer >= 2 for 'every' (e.g. 2 for twos, 3 for threes).",
                    ))
                }
            };
            let data = read_bytes(path)?;
            let (glb, report) = crate::glb_anim::step_clips(
                &data,
                &crate::glb_anim::Stepping {
                    clips: names("clips"),
                    every,
                    fps: args.get("fps").and_then(Json::as_f64),
                    keep_smooth: names("keep_smooth"),
                },
            )
            .map_err(|e| classify_module_error("glb", e))?;
            write_bytes(out_path, &glb)?;
            Ok(report)
        }

        "split_clip" => {
            let get = |k: &str| args.get(k).and_then(Json::as_str);
            let path = get("glb_path").ok_or_else(|| missing_arg("glb_path"))?;
            let out_path = get("out_path").ok_or_else(|| missing_arg("out_path"))?;
            let clip = get("clip").ok_or_else(|| missing_arg("clip"))?;
            let names: Vec<String> = args
                .get("names")
                .and_then(Json::as_arr)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(ToString::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let keys = match args.get("keys").and_then(Json::as_f64) {
                None => None,
                Some(n) if n >= 2.0 && n.fract() == 0.0 && n <= 1e9 => Some(n as usize),
                Some(_) => {
                    return Err(invalid_arg(
                        "keys must be a whole number of at least 2",
                        "Pass an integer >= 2 for 'keys' or omit it to split into equal parts.",
                    ))
                }
            };
            let data = read_bytes(path)?;
            let (glb, report) = crate::glb_anim::split_clip(
                &data,
                &crate::glb_anim::ClipSplit {
                    clip: clip.to_string(),
                    names,
                    keys,
                },
            )
            .map_err(|e| classify_module_error("glb", e))?;
            write_bytes(out_path, &glb)?;
            Ok(report)
        }

        "repair_loop" | "rezero_yaw" => {
            let path = args
                .get("glb_path")
                .and_then(Json::as_str)
                .ok_or_else(|| missing_arg("glb_path"))?;
            let out_path = args
                .get("out_path")
                .and_then(Json::as_str)
                .ok_or_else(|| missing_arg("out_path"))?;
            let clips: Vec<String> = args
                .get("clips")
                .and_then(Json::as_arr)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(ToString::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let data = read_bytes(path)?;
            let (glb, report) = if name == "repair_loop" {
                let up = match args.get("up").and_then(Json::as_arr) {
                    None => None,
                    Some(a) if a.len() == 3 => {
                        let c = |i: usize| {
                            a[i].as_f64().ok_or_else(|| {
                                invalid_arg(
                                    "up must contain numbers",
                                    "Pass 'up' as a 3-number array [x, y, z] (e.g. [0, 1, 0]).",
                                )
                            })
                        };
                        Some([c(0)?, c(1)?, c(2)?])
                    }
                    Some(_) => {
                        return Err(invalid_arg(
                            "up must be [x, y, z]",
                            "Pass 'up' as a 3-number array [x, y, z] (e.g. [0, 1, 0]).",
                        ))
                    }
                };
                let translation = crate::glb_anim::TranslationMode::parse(
                    args.get("translation")
                        .and_then(Json::as_str)
                        .unwrap_or("keep"),
                    up,
                )
                .map_err(|e| {
                    invalid_arg(e, "Set 'translation' to 'keep', 'blend', or 'keep-travel'.")
                })?;
                let fraction = args.get("fraction").and_then(Json::as_f64).unwrap_or(0.12);
                crate::glb_anim::repair_loops(
                    &data,
                    &crate::glb_anim::LoopRepair {
                        clips,
                        fraction,
                        translation,
                    },
                )
                .map_err(|e| classify_module_error("glb", e))?
            } else {
                let node = args
                    .get("node")
                    .and_then(Json::as_str)
                    .ok_or_else(|| missing_arg("node"))?
                    .to_string();
                let axis = match args.get("axis").and_then(Json::as_arr) {
                    None => [0.0, 1.0, 0.0],
                    Some(a) if a.len() == 3 => {
                        let c = |i: usize| {
                            a[i].as_f64().ok_or_else(|| {
                                invalid_arg(
                                    "axis must contain numbers",
                                    "Pass 'axis' as a 3-number array [x, y, z] (e.g. [0, 1, 0]).",
                                )
                            })
                        };
                        [c(0)?, c(1)?, c(2)?]
                    }
                    Some(_) => {
                        return Err(invalid_arg(
                            "axis must be [x, y, z]",
                            "Pass 'axis' as a 3-number array [x, y, z] (e.g. [0, 1, 0]).",
                        ))
                    }
                };
                crate::glb_anim::rezero_yaw(&data, &crate::glb_anim::YawZero { clips, node, axis })
                    .map_err(|e| classify_module_error("glb", e))?
            };
            write_bytes(out_path, &glb)?;
            Ok(report)
        }

        "auto_detect_joints" => {
            let arr = args
                .get("points")
                .and_then(|x| x.as_arr())
                .ok_or_else(|| missing_array("points"))?;
            let mut pts = Vec::with_capacity(arr.len());
            for (i, p) in arr.iter().enumerate() {
                pts.push(parse_v3(p, &format!("points[{i}]"))?);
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

        "blender_auto_rig_one_click" | "blender_run_pipeline" => run_blender(name, args),

        "audit_rig" => {
            let rig = load_rig_from_args(args)?;
            let weights = match args.get("weights") {
                Some(w) => Some(
                    skin_metrics::parse_weights(w).map_err(|e| classify_module_error("skin", e))?,
                ),
                None => None,
            };
            let mesh = match args.get("mesh") {
                Some(m) => Some(
                    skin_metrics::parse_mesh(m).map_err(|e| classify_module_error("skin", e))?,
                ),
                None => None,
            };
            let reference = match args.get("reference_rig_json") {
                Some(r) => Some(
                    match r.as_str() {
                        Some(text) => RigDef::from_json_str(text),
                        None => RigDef::from_json(r),
                    }
                    .map_err(|e| classify_module_error("rig", e))?,
                ),
                None => match args.get("reference_preset").and_then(Json::as_str) {
                    Some(p) => Some(presets::by_name(p, "reference").map_err(|e| {
                        ToolError::new(
                            "rig.unknown_preset",
                            e,
                            "Call list_catalog to inspect supported preset names.",
                        )
                    })?),
                    None => None,
                },
            };
            let inputs = audit::AuditInputs {
                weights: weights.as_deref(),
                mesh: mesh.as_ref(),
                reference: reference.as_ref(),
                thresholds: skin_metrics::MetricThresholds::from_json(args.get("thresholds"))
                    .map_err(|e| {
                        invalid_arg(
                            e,
                            "Check 'thresholds' numeric fields against the audit_rig schema.",
                        )
                    })?,
            };
            Ok(audit::audit_rig_with(&rig, &inputs).to_json())
        }

        "evaluate_skinning" => {
            skin_metrics::evaluate_skinning_json(args).map_err(|e| classify_module_error("skin", e))
        }
        "pose_sheet" => {
            crate::pose_sheet::sheet_json(args).map_err(|e| classify_module_error("skin", e))
        }
        "fit_template" => {
            crate::template_fit::fit_json(args).map_err(|e| classify_module_error("template", e))
        }
        "simulate_spring_chain" => {
            spring::simulate_spring_chain_json(args).map_err(|e| classify_module_error("spring", e))
        }

        "classify_creature" => {
            let arr = args
                .get("points")
                .and_then(|x| x.as_arr())
                .ok_or_else(|| missing_array("points"))?;
            let mut pts = Vec::with_capacity(arr.len());
            for (i, p) in arr.iter().enumerate() {
                pts.push(parse_v3(p, &format!("points[{i}]"))?);
            }
            Ok(skeletonize::classify_creature(&pts).to_json())
        }

        "fit_quadruped" => {
            let arr = args
                .get("points")
                .and_then(|x| x.as_arr())
                .ok_or_else(|| missing_array("points"))?;
            let mut pts = Vec::with_capacity(arr.len());
            for (i, p) in arr.iter().enumerate() {
                pts.push(parse_v3(p, &format!("points[{i}]"))?);
            }
            let preset = args.get("preset").and_then(Json::as_str);
            Ok(crate::quadruped::fit_quadruped(&pts, preset)
                .map_err(|e| classify_module_error("quadruped", e))?
                .to_json())
        }

        "extract_curve_skeleton" => {
            let arr = args
                .get("points")
                .and_then(|x| x.as_arr())
                .ok_or_else(|| missing_array("points"))?;
            let voxel = voxel_size(args, 0.06)?;
            let mut pts = Vec::with_capacity(arr.len());
            for (i, p) in arr.iter().enumerate() {
                pts.push(parse_v3(p, &format!("points[{i}]"))?);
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
                write_bytes(out, res.rig.to_json_string().as_bytes())?;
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
                .ok_or_else(|| missing_array("positions"))?;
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
                positions.push(parse_v3(p, &format!("positions[{i}]"))?);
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

        "audit_clip" => audit::audit_clip_json(args).map_err(|e| classify_module_error("audit", e)),

        "generate_cycle" => {
            let rig = if args.get("rig_json").is_none()
                && args.get("rig_path").is_none()
                && args.get("preset").is_none()
            {
                let cname = args
                    .get("character_name")
                    .and_then(Json::as_str)
                    .unwrap_or("character1");
                presets::human(cname)
            } else {
                load_rig_from_args(args)?
            };
            let cycle = kinematics::generate_cycle_json(&rig, args)
                .map_err(|e| classify_module_error("ik", e))?;
            let mut doc = cycle.to_json();
            if let Some(glb_out) = args.get("glb_out_path").and_then(Json::as_str) {
                let pname = args
                    .get("profile")
                    .and_then(Json::as_str)
                    .unwrap_or(export_profiles::DEFAULT_PROFILE);
                let profile = export_profiles::builtin(pname).map_err(|e| {
                    ToolError::new(
                        "export.unknown_profile",
                        e,
                        "Call list_catalog to inspect supported export_profiles.",
                    )
                })?;
                let action = ActionRange {
                    name: cycle.cycle.as_str().to_string(),
                    frame_start: 0,
                    frame_end: cycle.frames.len().saturating_sub(1) as i64,
                };
                let exported = write_skeleton_with_foot_plants(
                    &rig,
                    &profile,
                    &[action],
                    &cycle.foot_plants,
                    glb_out,
                )
                .map_err(|e| classify_module_error("export", e))?;
                if let Json::Obj(pairs) = &mut doc {
                    pairs.push(("glb_path".into(), Json::s(glb_out)));
                    pairs.push(("manifest_path".into(), Json::Str(exported.manifest_path)));
                    pairs.push(("byte_length".into(), Json::num(exported.byte_length as f64)));
                    pairs.push(("manifest".into(), exported.manifest));
                }
            }
            Ok(doc)
        }

        "morph_rig_skin" => {
            let plane = match args.get("plane").and_then(Json::as_str) {
                None => skin::PlanarPlane::Xz,
                Some(p) => skin::PlanarPlane::parse(p)
                    .map_err(|e| invalid_arg(e, "Pass 'plane' as 'xz' or 'xy'."))?,
            };
            let radius = args.get("radius").and_then(Json::as_f64).unwrap_or(0.0) as f32;
            let mut morph = if let Some(mr) = args.get("morph_rig") {
                skin::MorphRig::from_json(mr).map_err(|e| classify_module_error("skin", e))?
            } else {
                let rig = if args.get("rig_json").is_none()
                    && args.get("rig_path").is_none()
                    && args.get("preset").is_none()
                {
                    let cname = args
                        .get("character_name")
                        .and_then(Json::as_str)
                        .unwrap_or("stickman");
                    presets::stickman_2d(cname)
                } else {
                    load_rig_from_args(args)?
                };
                skin::MorphRig::from_rig_def(&rig, plane, radius)
                    .map_err(|e| classify_module_error("skin", e))?
            };

            if let Some(angles_val) = args.get("local_angles_rad") {
                let angles_arr = angles_val.as_arr().ok_or_else(|| {
                    invalid_arg(
                        "local_angles_rad must be an array of numbers",
                        "Pass one radian angle per bone in 'local_angles_rad'.",
                    )
                })?;
                let mut angles = Vec::with_capacity(angles_arr.len());
                for (i, v) in angles_arr.iter().enumerate() {
                    let n = v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
                        invalid_arg(
                            format!("local_angles_rad[{i}] must be a finite number"),
                            "Pass finite radian numbers in 'local_angles_rad'.",
                        )
                    })?;
                    angles.push(n as f32);
                }
                let root_t = match args.get("root_translation") {
                    None | Some(Json::Null) => [0.0, 0.0],
                    Some(Json::Arr(a)) if a.len() == 2 => {
                        let x = a[0].as_f64().filter(|n| n.is_finite()).ok_or_else(|| {
                            invalid_arg(
                                "root_translation[0] must be finite",
                                "Pass 'root_translation' as [u, v].",
                            )
                        })? as f32;
                        let y = a[1].as_f64().filter(|n| n.is_finite()).ok_or_else(|| {
                            invalid_arg(
                                "root_translation[1] must be finite",
                                "Pass 'root_translation' as [u, v].",
                            )
                        })? as f32;
                        [x, y]
                    }
                    _ => {
                        return Err(invalid_arg(
                            "root_translation must be [u, v]",
                            "Pass 'root_translation' as a 2-number array [u, v].",
                        ))
                    }
                };
                morph
                    .apply_local_rotations(&angles, root_t)
                    .map_err(|e| classify_module_error("skin", e))?;
            }

            let verts_arr = args
                .get("vertices")
                .and_then(Json::as_arr)
                .ok_or_else(|| missing_array("vertices"))?;
            let mut vertices = Vec::with_capacity(verts_arr.len());
            for (i, v) in verts_arr.iter().enumerate() {
                let pair = v.as_arr().filter(|a| a.len() == 2).ok_or_else(|| {
                    invalid_arg(
                        format!("vertices[{i}] must be [u, v]"),
                        "Pass each vertex as a 2-number array [u, v].",
                    )
                })?;
                let x = pair[0].as_f64().filter(|n| n.is_finite()).ok_or_else(|| {
                    invalid_arg(
                        format!("vertices[{i}][0] must be finite"),
                        "Pass finite 2D coordinates in 'vertices'.",
                    )
                })? as f32;
                let y = pair[1].as_f64().filter(|n| n.is_finite()).ok_or_else(|| {
                    invalid_arg(
                        format!("vertices[{i}][1] must be finite"),
                        "Pass finite 2D coordinates in 'vertices'.",
                    )
                })? as f32;
                vertices.push([x, y]);
            }
            let max_inf = match args.get("max_influences") {
                None | Some(Json::Null) => 4,
                Some(Json::Num(n))
                    if n.is_finite() && n.fract() == 0.0 && (1.0..=4.0).contains(n) =>
                {
                    *n as usize
                }
                _ => {
                    return Err(invalid_arg(
                        "max_influences must be an integer in 1..=4",
                        "Pass an integer between 1 and 4 for 'max_influences'.",
                    ))
                }
            };
            let weights = morph
                .bind_2d_lbs(&vertices, max_inf)
                .map_err(|e| classify_module_error("skin", e))?;
            let deformed = morph
                .deform_2d_lbs(&vertices, &weights)
                .map_err(|e| classify_module_error("skin", e))?;

            let mut out_pairs = vec![
                ("morph_rig", morph.to_json()),
                (
                    "weights",
                    Json::Arr(
                        weights
                            .iter()
                            .map(|vw| {
                                Json::Arr(
                                    vw.iter()
                                        .map(|(bn, w)| {
                                            Json::Arr(vec![Json::s(bn), Json::num(*w as f64)])
                                        })
                                        .collect(),
                                )
                            })
                            .collect(),
                    ),
                ),
                (
                    "deformed_vertices",
                    Json::Arr(
                        deformed
                            .iter()
                            .map(|p| {
                                Json::Arr(vec![Json::num(p[0] as f64), Json::num(p[1] as f64)])
                            })
                            .collect(),
                    ),
                ),
            ];
            if let Some(out_path) = args.get("out_path").and_then(Json::as_str) {
                let tris_arr = args
                    .get("triangles")
                    .and_then(Json::as_arr)
                    .ok_or_else(|| missing_array("triangles"))?;
                let mut triangles = Vec::with_capacity(tris_arr.len());
                for (i, t) in tris_arr.iter().enumerate() {
                    let a = t.as_arr().filter(|x| x.len() == 3).ok_or_else(|| {
                        invalid_arg(
                            format!("triangles[{i}] must be [a, b, c]"),
                            "Pass each triangle as 3 non-negative integer vertex indices.",
                        )
                    })?;
                    let mut tri = [0u32; 3];
                    for (j, idx_v) in a.iter().enumerate() {
                        let n = idx_v
                            .as_f64()
                            .filter(|x| x.is_finite() && x.fract() == 0.0 && *x >= 0.0)
                            .ok_or_else(|| {
                                invalid_arg(
                                    format!("triangles[{i}][{j}] must be a non-negative integer"),
                                    "Pass non-negative integer indices in 'triangles'.",
                                )
                            })?;
                        tri[j] = n as u32;
                    }
                    triangles.push(tri);
                }
                let pname = args
                    .get("profile")
                    .and_then(Json::as_str)
                    .unwrap_or(export_profiles::DEFAULT_PROFILE);
                let profile = export_profiles::builtin(pname).map_err(|e| {
                    ToolError::new(
                        "export.unknown_profile",
                        e,
                        "Call list_catalog to inspect supported export_profiles.",
                    )
                })?;
                let glb =
                    crate::gltf::morph_rig_glb(&morph, &vertices, &triangles, &weights, &profile)
                        .map_err(|e| classify_module_error("export", e))?;
                write_bytes(out_path, &glb)?;
                out_pairs.push(("glb_path", Json::s(out_path)));
                out_pairs.push(("byte_length", Json::num(glb.len() as f64)));
                out_pairs.push(("profile", Json::s(&profile.name)));
            }
            Ok(obj(out_pairs))
        }

        "bind_voxel_geodesic" => {
            skin::bind_voxel_geodesic_json(args).map_err(|e| classify_module_error("skin", e))
        }

        "bind_volumetric_geodesic" => {
            skin::bind_volumetric_geodesic_json(args).map_err(|e| classify_module_error("skin", e))
        }

        "refine_rig" => {
            skin_metrics::refine_rig_json(args).map_err(|e| classify_module_error("skin", e))
        }

        "extract_mst_skeleton" => skeletonize::extract_mst_skeleton_json(args)
            .map_err(|e| classify_module_error("rig", e)),

        "classify_rig_parts" => {
            audit::classify_parts_json(args).map_err(|e| classify_module_error("audit", e))
        }

        "generate_hair_bones" => {
            crate::hair::generate(args).map_err(|e| classify_module_error("hair", e))
        }
        "detect_spring_chains" => {
            spring::detect_spring_chains_json(args).map_err(|e| classify_module_error("spring", e))
        }

        other => Err(ToolError::new(
            "mcp.unknown_tool",
            format!("unknown tool '{other}'"),
            "Call tools/list to inspect available tool names and retry with a supported tool.",
        )),
    }
}

fn voxel_size(args: &Json, default: f32) -> Result<f32, ToolError> {
    match args.get("voxel_size") {
        None => Ok(default),
        Some(Json::Num(n)) if (*n as f32).is_finite() && (*n as f32) > 0.0 => Ok(*n as f32),
        _ => Err(invalid_arg(
            "voxel_size must be a positive finite number",
            "Pass a positive finite number for 'voxel_size' (e.g. 0.008 or 0.06).",
        )),
    }
}

fn spine_count(args: &Json) -> Result<usize, ToolError> {
    match args.get("spine_count") {
        None => Ok(3),
        Some(Json::Num(n)) if n.fract() == 0.0 && (1.0..=64.0).contains(n) => Ok(*n as usize),
        _ => Err(invalid_arg(
            "spine_count must be an integer between 1 and 64",
            "Pass an integer 'spine_count' between 1 and 64 (default 3).",
        )),
    }
}

fn run_blender(tool: &str, args: &Json) -> Result<Json, ToolError> {
    let required_string = |key: &str| {
        args.get(key)
            .and_then(Json::as_str)
            .filter(|path| !path.trim().is_empty())
            .ok_or_else(|| missing_arg(key))
    };
    required_string("out_path")?;
    for key in ["input_mesh", "blender_bin", "profile", "preset"] {
        if args.get(key).is_some() {
            required_string(key)?;
        }
    }
    let profile = args
        .get("profile")
        .and_then(Json::as_str)
        .unwrap_or(export_profiles::DEFAULT_PROFILE);
    export_profiles::builtin(profile).map_err(|e| {
        ToolError::new(
            "export.unknown_profile",
            e,
            "Call list_catalog to inspect supported export_profiles.",
        )
    })?;
    if tool == "blender_run_pipeline" {
        let preset = args.get("preset").and_then(Json::as_str).unwrap_or("human");
        presets::by_name(preset, "character1").map_err(|e| {
            ToolError::new(
                "rig.unknown_preset",
                e,
                "Call list_catalog to inspect supported preset names.",
            )
        })?;
        spine_count(args)?;
        for key in ["bake", "root_motion"] {
            if args.get(key).is_some_and(|v| v.as_bool().is_none()) {
                return Err(invalid_arg(
                    format!("{key} must be a boolean"),
                    format!("Pass true or false for '{key}'."),
                ));
            }
        }
    } else {
        required_string("input_mesh")?;
        if let Some(height) = args.get("target_height") {
            if !height
                .as_f64()
                .is_some_and(|n| (n as f32) > 0.0 && (n as f32).is_finite())
            {
                return Err(invalid_arg(
                    "target_height must be a positive finite number",
                    "Pass a positive finite height in meters for 'target_height' (e.g. 1.75).",
                ));
            }
        }
        if let Some(anims) = args.get("animations") {
            if !anims
                .as_arr()
                .is_some_and(|a| a.iter().all(|v| v.as_str().is_some()))
            {
                return Err(invalid_arg(
                    "animations must be a list of names",
                    "Pass 'animations' as an array of animation name strings (call list_animations for supported names).",
                ));
            }
        }
        for key in ["split_clips", "prepare_face"] {
            if args.get(key).is_some_and(|v| v.as_bool().is_none()) {
                return Err(invalid_arg(
                    format!("{key} must be a boolean"),
                    format!("Pass true or false for '{key}'."),
                ));
            }
        }
        for key in ["anticipation", "overshoot", "follow_through"] {
            match args.get(key) {
                None | Some(Json::Null) => {}
                Some(Json::Num(v)) if (0.0..=1.0).contains(v) => {}
                _ => {
                    return Err(invalid_arg(
                        format!("{key} must be a number between 0 and 1"),
                        format!("Pass a number in [0, 1] for '{key}'."),
                    ))
                }
            }
        }
    }

    let blender_bin = args
        .get("blender_bin")
        .and_then(Json::as_str)
        .unwrap_or("blender");
    let dir = find_blender_addon_dir().ok_or_else(|| {
        ToolError::new(
            "blender.unavailable",
            "could not locate 'blender/arp_host' relative to the working directory or executable",
            "Run arp-clone from a repository directory containing 'blender/arp_host/mcp_bridge.py'.",
        )
    })?;
    let output = Command::new(blender_bin)
        .args([
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
        ])
        .arg(dir.join("arp_host/mcp_bridge.py"))
        .args(["--", tool, &json::stringify_compact(&with_core_bin(args))])
        .output()
        .map_err(|e| {
            ToolError::new(
                "blender.unavailable",
                format!("failed to launch '{blender_bin}': {e}"),
                "Install Blender and ensure it is on PATH, or pass an explicit 'blender_bin' path.",
            )
        })?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    if output.status.success() {
        if let Some(line) = stdout
            .lines()
            .find_map(|line| line.strip_prefix("ARP_MCP_RESULT:"))
        {
            return json::parse(line).map_err(|e| {
                ToolError::new(
                    "blender.invalid_response",
                    format!("invalid JSON from Blender bridge: {e}"),
                    "Verify 'blender/arp_host/mcp_bridge.py' matches this arp-clone binary version.",
                )
            });
        }
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    Err(ToolError::new(
        "blender.execution_failed",
        format!("{tool} failed ({}):\n{stderr}\n{stdout}", output.status),
        "Inspect the Blender stderr/stdout in 'message', fix the mesh or arguments, and retry.",
    ))
}

/// The Blender host calls back into this core (`split_clips`): hand it this executable's path.
fn with_core_bin(args: &Json) -> Json {
    let mut out = args.clone();
    if let (Json::Obj(pairs), Ok(exe)) = (&mut out, std::env::current_exe()) {
        if !pairs.iter().any(|(k, _)| k == "core_bin") {
            pairs.push(("core_bin".into(), Json::s(&exe.to_string_lossy())));
        }
    }
    out
}

fn find_blender_addon_dir() -> Option<std::path::PathBuf> {
    if let Ok(cwd) = std::env::current_dir() {
        let candidate = cwd.join("blender");
        if candidate.join("arp_host/mcp_bridge.py").is_file() {
            return Some(candidate);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            let candidate = ancestor.join("blender");
            if candidate.join("arp_host/mcp_bridge.py").is_file() {
                return Some(candidate);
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
    // Mesh and animation arrays can be large. Borrow them throughout dispatch.
    let empty = Json::obj(vec![]);
    let params = req.get("params").unwrap_or(&empty);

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
            let targs = params.get("arguments").unwrap_or(&empty);
            json_rpc_result(id, call_tool(tname, targs))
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
            let pargs = params.get("arguments").unwrap_or(&empty);
            match get_prompt(pname, pargs) {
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
        let framed;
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
            framed = String::from_utf8(buf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            framed.as_str()
        } else {
            trimmed
        };

        let response = match json::parse(payload) {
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
    fn mcp_rejects_invalid_geometry_before_invoking_the_host() {
        for (tool, input) in [
            (
                "solve_smart_markers",
                r#"{"markers":[{"joint":"elbow.l","position":[1,2,1e50]}]}"#,
            ),
            ("generate_preset", r#"{"preset":"human","spine_count":2.5}"#),
            ("detect_fingers", r#"{"points":[],"voxel_size":0}"#),
            (
                "blender_run_pipeline",
                r#"{"out_path":"unused.glb","spine_count":65}"#,
            ),
            (
                "blender_run_pipeline",
                r#"{"out_path":"unused.glb","input_mesh":""}"#,
            ),
            (
                "blender_auto_rig_one_click",
                r#"{"input_mesh":"mesh.obj","out_path":"unused.glb","target_height":-1}"#,
            ),
        ] {
            assert!(
                dispatch_tool(tool, &json::parse(input).unwrap()).is_err(),
                "{tool}"
            );
        }
    }

    #[test]
    fn effective_ik_target_respects_the_minimum_reach() {
        let input =
            json::parse(r#"{"root":[0,0,0],"pole":[0,1,0],"target":[0,0,0.1],"len1":2,"len2":1}"#)
                .unwrap();
        let out = dispatch_tool("solve_two_bone_ik", &input).unwrap();
        assert_eq!(out.get("lower_length"), Some(&Json::num(1.0)));
        assert_eq!(out.get("upper_length"), Some(&Json::num(2.0)));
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

    fn tool_err_json(result: &Json) -> Json {
        assert_eq!(
            result.get("isError").and_then(Json::as_bool),
            Some(true),
            "{result:?}"
        );
        let text = result
            .get("content")
            .and_then(Json::as_arr)
            .and_then(|a| a.first())
            .and_then(|x| x.get("text"))
            .and_then(Json::as_str)
            .unwrap();
        let parsed = json::parse(text).expect("tool error text must be valid JSON");
        assert_eq!(
            parsed.get("ok").and_then(Json::as_bool),
            Some(false),
            "{text}"
        );
        let code = parsed
            .get("code")
            .and_then(Json::as_str)
            .expect("code string");
        let (module, reason) = code
            .split_once('.')
            .expect("code must be <module>.<reason>");
        assert!(!module.is_empty() && !reason.is_empty(), "code='{code}'");
        let message = parsed
            .get("message")
            .and_then(Json::as_str)
            .expect("message string");
        assert!(!message.trim().is_empty(), "{text}");
        let fix = parsed
            .get("fix")
            .and_then(Json::as_str)
            .expect("fix string");
        assert!(!fix.trim().is_empty(), "{text}");
        parsed
    }

    fn minimal_animated_glb() -> Vec<u8> {
        let times: [f32; 2] = [0.0, 1.0];
        let rots: [[f32; 4]; 2] = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]];
        let mut bin = Vec::new();
        for t in times {
            bin.extend_from_slice(&t.to_le_bytes());
        }
        let rot_off = bin.len();
        for q in rots {
            for v in q {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"name":"root"}}],"skins":[{{"joints":[0]}}],"buffers":[{{"byteLength":{bl}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":8}},{{"buffer":0,"byteOffset":{ro},"byteLength":32}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR"}},{{"bufferView":1,"componentType":5126,"count":2,"type":"VEC4"}}],"animations":[{{"name":"Armature|Idle","samplers":[{{"input":0,"output":1}}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"rotation"}}}}]}},{{"name":"Armature|Walk","samplers":[{{"input":0,"output":1}}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"rotation"}}}}]}},{{"name":"Armature|Jump","samplers":[{{"input":0,"output":1}}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"rotation"}}}}]}}]}}"#,
            bl = bin.len(),
            ro = rot_off,
        );
        let mut j = json.into_bytes();
        while !j.len().is_multiple_of(4) {
            j.push(b' ');
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let total = 12 + 8 + j.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(j.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&j);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\x00");
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn structured_tool_errors_cover_all_categories() {
        let dir = std::env::temp_dir().join(format!("arpc_err_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bad_glb = dir.join("corrupt.glb");
        std::fs::write(&bad_glb, b"not a glb").unwrap();
        let missing_path = dir.join("does_not_exist.glb");
        let mut invalid_rig = presets::empty("bad");
        invalid_rig.bones[0].tail = invalid_rig.bones[0].head;
        let bad_rig_json = invalid_rig.to_json_string();

        let cases: [(&str, Json, &str); 11] = [
            ("no_such_tool", obj(vec![]), "mcp.unknown_tool"),
            ("generate_preset", obj(vec![]), "mcp.missing_argument"),
            (
                "generate_preset",
                obj(vec![
                    ("preset", Json::s("human")),
                    ("spine_count", Json::num(99.0)),
                ]),
                "mcp.invalid_argument",
            ),
            (
                "generate_preset",
                obj(vec![("preset", Json::s("dragon"))]),
                "rig.unknown_preset",
            ),
            (
                "get_export_profile",
                obj(vec![("profile", Json::s("unknown_engine"))]),
                "export.unknown_profile",
            ),
            (
                "state_machine",
                obj(vec![("glb_path", Json::s(missing_path.to_str().unwrap()))]),
                "io.file_not_found",
            ),
            (
                "state_machine",
                obj(vec![("glb_path", Json::s(bad_glb.to_str().unwrap()))]),
                "glb.invalid_input",
            ),
            (
                "state_machine",
                obj(vec![
                    ("glb_path", Json::s(bad_glb.to_str().unwrap())),
                    ("format", Json::s("yaml")),
                ]),
                "mcp.invalid_argument",
            ),
            (
                "export_skeleton_psk",
                obj(vec![
                    ("rig_json", Json::s(&bad_rig_json)),
                    ("out_path", Json::s(dir.join("out.psk").to_str().unwrap())),
                ]),
                "rig.validation_failed",
            ),
            (
                "solve_two_bone_ik",
                obj(vec![
                    ("root", vec3_json(Vec3::new(0.0, 0.0, 0.0))),
                    ("target", vec3_json(Vec3::new(0.0, 0.0, 0.0))),
                    ("pole", vec3_json(Vec3::new(0.0, 0.0, 0.0))),
                    ("len1", Json::num(1.0)),
                    ("len2", Json::num(1.0)),
                ]),
                "ik.degenerate",
            ),
            (
                "blender_run_pipeline",
                obj(vec![
                    ("out_path", Json::s(dir.join("out.glb").to_str().unwrap())),
                    ("blender_bin", Json::s("arpc_nonexistent_blender_binary")),
                ]),
                "blender.unavailable",
            ),
        ];

        for (tool, args, expected_code) in cases {
            let err = tool_err_json(&call_tool(tool, &args));
            assert_eq!(
                err.get("code").and_then(Json::as_str),
                Some(expected_code),
                "tool={tool} err={err:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn state_machine_tool_supports_json_and_mermaid_formats() {
        let dir = std::env::temp_dir().join(format!("arpc_sm_mcp_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let glb_path = dir.join("hero.glb");
        let mmd_out = dir.join("hero.mmd");
        std::fs::write(&glb_path, minimal_animated_glb()).unwrap();

        // Default format remains JSON
        let json_res = tool_json(&call_tool(
            "state_machine",
            &obj(vec![("glb_path", Json::s(glb_path.to_str().unwrap()))]),
        ));
        assert_eq!(
            json_res.get("format").and_then(Json::as_str),
            Some("arp-clone.state-machine/1")
        );
        assert_eq!(json_res.get("default").and_then(Json::as_str), Some("Idle"));

        // Mermaid format returns diagram and writes raw Mermaid to out_path
        let mmd_res = tool_json(&call_tool(
            "state_machine",
            &obj(vec![
                ("glb_path", Json::s(glb_path.to_str().unwrap())),
                ("format", Json::s("mermaid")),
                ("out_path", Json::s(mmd_out.to_str().unwrap())),
            ]),
        ));
        assert_eq!(
            mmd_res.get("format").and_then(Json::as_str),
            Some("mermaid")
        );
        assert_eq!(mmd_res.get("default").and_then(Json::as_str), Some("Idle"));
        let diagram = mmd_res.get("mermaid").and_then(Json::as_str).unwrap();
        assert!(diagram.starts_with("stateDiagram-v2\n"), "{diagram}");
        assert!(diagram.contains("[*] --> Idle\n"), "{diagram}");
        assert!(diagram.contains("Idle --> Walk : speed > 0.1"), "{diagram}");
        assert!(diagram.contains("Jump --> Idle : on_end"), "{diagram}");
        assert_eq!(std::fs::read_to_string(&mmd_out).unwrap(), diagram);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn module_errors_keep_their_module_code_unless_an_argument_is_named() {
        assert_eq!(
            classify_module_error("glb", "missing action name".into()).code,
            "glb.invalid_input"
        );
        assert_eq!(
            classify_module_error(
                "clothing",
                "missing 'bones' (or give 'glb_path' and 'clip')".into()
            )
            .code,
            "mcp.missing_argument"
        );
        let err = load_rig_from_args(&obj(vec![("rig_path", Json::s("/nonexistent/rig.json"))]))
            .unwrap_err();
        assert_eq!(err.code, "io.file_not_found");
        assert!(
            err.message
                .starts_with("cannot read rig_path '/nonexistent/rig.json'"),
            "{}",
            err.message
        );
    }

    #[test]
    fn kinematic_audit_procedural_cycle_and_stickman_morph_tools_work_end_to_end() {
        let list = tools_list();
        let names: Vec<&str> = list
            .get("tools")
            .and_then(Json::as_arr)
            .unwrap()
            .iter()
            .filter_map(|t| t.get("name").and_then(Json::as_str))
            .collect();
        for tool in ["audit_clip", "generate_cycle", "morph_rig_skin"] {
            assert!(names.contains(&tool), "{tool} missing from tools/list");
        }

        // Catalog lists stickman_2d and generate_preset builds it cleanly.
        let cat = tool_json(&call_tool("list_catalog", &obj(vec![])));
        let preset_names: Vec<&str> = cat
            .get("presets")
            .and_then(Json::as_arr)
            .unwrap()
            .iter()
            .filter_map(Json::as_str)
            .collect();
        assert!(preset_names.contains(&"stickman_2d"));
        let stick = tool_json(&call_tool(
            "generate_preset",
            &obj(vec![("preset", Json::s("stickman_2d"))]),
        ));
        assert_eq!(
            stick.get("bones").and_then(Json::as_arr).map(Vec::len),
            Some(14)
        );

        let dir = std::env::temp_dir().join(format!("arpc_new3_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let walk_glb = dir.join("walker.glb");
        let stick_glb = dir.join("stick_cutout.glb");

        // generate_cycle -> foot_plants in manifest -> audit_clip passes ok=true.
        let walk = tool_json(&call_tool(
            "generate_cycle",
            &obj(vec![
                ("cycle", Json::s("walk")),
                ("preset", Json::s("human")),
                ("duration", Json::num(2.0)),
                ("fps", Json::num(30.0)),
                ("seed", Json::num(7.0)),
                ("glb_out_path", Json::s(walk_glb.to_str().unwrap())),
            ]),
        ));
        let foot_plants = walk.get("foot_plants").and_then(Json::as_arr).unwrap();
        assert!(foot_plants.len() >= 2, "{foot_plants:?}");
        let manifest_fp = walk
            .get("manifest")
            .and_then(|m| m.get("foot_plants"))
            .and_then(Json::as_arr)
            .unwrap();
        assert_eq!(manifest_fp.len(), foot_plants.len());

        let audit = tool_json(&call_tool("audit_clip", &walk));
        assert_eq!(audit.get("ok"), Some(&Json::Bool(true)), "{audit:?}");
        assert_eq!(audit.get("issue_count").and_then(Json::as_f64), Some(0.0));

        // morph_rig_skin -> 2D LBS + Lampiao GLB export -> validate_glb strict_lampiao passes.
        let skinned = tool_json(&call_tool(
            "morph_rig_skin",
            &json::parse(&format!(
                r#"{{
                    "preset": "stickman_2d",
                    "plane": "xz",
                    "vertices": [[-0.2, 0.0], [0.2, 0.0], [0.2, 1.78], [-0.2, 1.78]],
                    "triangles": [[0, 1, 2], [0, 2, 3]],
                    "out_path": "{}"
                }}"#,
                stick_glb.to_string_lossy().replace('\\', "\\\\")
            ))
            .unwrap(),
        ));
        assert_eq!(
            skinned.get("weights").and_then(Json::as_arr).map(Vec::len),
            Some(4)
        );
        let validated = tool_json(&call_tool(
            "validate_glb",
            &obj(vec![
                ("glb_path", Json::s(stick_glb.to_str().unwrap())),
                ("strict_lampiao", Json::Bool(true)),
            ]),
        ));
        assert_eq!(
            validated.get("valid"),
            Some(&Json::Bool(true)),
            "{validated:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch2_voxel_volumetric_refine_mst_parts_and_springs_mcp_tools_work() {
        let list = tools_list();
        let names: Vec<&str> = list
            .get("tools")
            .and_then(Json::as_arr)
            .unwrap()
            .iter()
            .filter_map(|t| t.get("name").and_then(Json::as_str))
            .collect();
        for tool in [
            "bind_voxel_geodesic",
            "bind_volumetric_geodesic",
            "refine_rig",
            "extract_mst_skeleton",
            "classify_rig_parts",
            "detect_spring_chains",
        ] {
            assert!(names.contains(&tool), "{tool} missing from tools/list");
        }

        let box_spec = r#"{
            "mesh": {
                "positions": [
                    [-0.4,-0.4,0.0],[0.4,-0.4,0.0],[0.4,0.4,0.0],[-0.4,0.4,0.0],
                    [-0.4,-0.4,2.0],[0.4,-0.4,2.0],[0.4,0.4,2.0],[-0.4,0.4,2.0]
                ],
                "triangles": [
                    [0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                    [2,3,7],[2,7,6],[1,2,6],[1,6,5],[0,4,7],[0,7,3]
                ]
            },
            "bones": [
                {"name": "lower", "head": [0,0,0.2], "tail": [0,0,1.0]},
                {"name": "upper", "parent": "lower", "head": [0,0,1.0], "tail": [0.9,0,1.6]}
            ],
            "resolution": 24,
            "voxel_resolution": 24
        }"#;
        let parsed = json::parse(box_spec).unwrap();

        let vox = tool_json(&call_tool("bind_voxel_geodesic", &parsed));
        assert_eq!(vox.get("method"), Some(&Json::s("voxel_geodesic")));
        assert_eq!(vox.get("vertex_count"), Some(&Json::num(8.0)));

        let vol = tool_json(&call_tool("bind_volumetric_geodesic", &parsed));
        assert_eq!(vol.get("method"), Some(&Json::s("volumetric_geodesic")));
        assert_eq!(vol.get("vertex_count"), Some(&Json::num(8.0)));

        let ref_res = tool_json(&call_tool("refine_rig", &parsed));
        let before = ref_res
            .get("containment_before")
            .and_then(|c| c.get("mean_inside"))
            .and_then(Json::as_f64)
            .unwrap();
        let after = ref_res
            .get("containment_after")
            .and_then(|c| c.get("mean_inside"))
            .and_then(Json::as_f64)
            .unwrap();
        assert!(after > before, "before={before} after={after}");

        let mst_in = json::parse(
            r#"{
                "mesh": {
                    "positions": [
                        [-0.4,-0.4,0.0],[0.4,-0.4,0.0],[0.4,0.4,0.0],[-0.4,0.4,0.0],
                        [-0.4,-0.4,2.0],[0.4,-0.4,2.0],[0.4,0.4,2.0],[-0.4,0.4,2.0]
                    ],
                    "triangles": [
                        [0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                        [2,3,7],[2,7,6],[1,2,6],[1,6,5],[0,4,7],[0,7,3]
                    ]
                },
                "nodes": [[0,0,0.3],[0,0,1.0],[0,0,1.7]],
                "voxel_resolution": 24
            }"#,
        )
        .unwrap();
        let mst = tool_json(&call_tool("extract_mst_skeleton", &mst_in));
        assert_eq!(mst.get("topologically_ordered"), Some(&Json::Bool(true)));
        assert_eq!(mst.get("bone_count"), Some(&Json::num(3.0)));

        let parts = tool_json(&call_tool(
            "classify_rig_parts",
            &obj(vec![("preset", Json::s("human"))]),
        ));
        assert_eq!(parts.get("all_parts_symmetric"), Some(&Json::Bool(true)));

        let springs = tool_json(&call_tool(
            "detect_spring_chains",
            &json::parse(
                r#"{"bones":[
                    {"name":"J_Bip_C_Head"},
                    {"name":"J_Sec_Hair1_01","parent":"J_Bip_C_Head"},
                    {"name":"J_Sec_Hair1_02","parent":"J_Sec_Hair1_01"}
                ]}"#,
            )
            .unwrap(),
        ));
        assert_eq!(springs.get("chain_count"), Some(&Json::num(1.0)));
    }
}
