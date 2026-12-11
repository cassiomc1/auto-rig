// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! End-to-end integration tests for the full pipeline:
//! preset -> Smart solve -> deform/control derivation -> skin weight
//! processing -> remap -> lampiao_gltf export artifacts.

use arp_clone::export_profiles;
use arp_clone::gltf::{sidecar_manifest, skeleton_glb, ActionRange};
use arp_clone::mathx::{Mat4, Vec3};
use arp_clone::presets;
use arp_clone::remap::{apply_retarget, auto_map};
use arp_clone::rigdef::RigDef;
use arp_clone::skeleton::{bone_collections, derive_control_bones, derive_deform_bones};
use arp_clone::skin::{limit_mesh, transfer_weights_nearest, SkinnedMesh, VertexWeights};
use arp_clone::smart::{solve_body, Marker};
use std::collections::HashMap;

const ANIMATION_INPUT: &str = r#"{"times":[0,0.5,1],"tracks":[{"name":"root","positions":[[0,0,0],[0,0,0],[0,0,0]],"rotations":[[0,0,0,1],[0,0,0,1],[0,0,0,1]]}],"looping":true}"#;
const FABRIK_INPUT: &str = r#"{"positions":[[0,0,0],[1,0,0],[2,0,0],[3,0,0]],"target":[1,1,0]}"#;
const GEODESIC_INPUT: &str = r#"{"positions":[[0,0,0],[1,0,0],[2,0,0]],"edges":[[0,1],[1,2]],"bones":[{"name":"left","head":[0,0,0],"tail":[0,0,1]},{"name":"right","head":[2,0,0],"tail":[2,0,1]}]}"#;

fn run_json_cli(
    command: &str,
    input: &str,
    output_name: Option<&str>,
) -> Result<(bool, String, String), Box<dyn std::error::Error>> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "arpc-feature-test-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&dir)?;
    let input_path = dir.join("input.json");
    let output_path = dir.join(output_name.unwrap_or("output.json"));
    std::fs::write(&input_path, input)?;
    let mut process = std::process::Command::new(env!("CARGO_BIN_EXE_arp-clone"));
    process.arg(command).arg(&input_path);
    if output_name.is_some() {
        process.arg("--out").arg(&output_path);
    }
    let output = process.output()?;
    let text = if output_name.is_some() && output_path.exists() {
        assert!(output.stdout.is_empty());
        std::fs::read_to_string(&output_path)?
    } else {
        String::from_utf8(output.stdout)?
    };
    std::fs::remove_file(&input_path)?;
    if output_path.exists() {
        std::fs::remove_file(&output_path)?;
    }
    std::fs::remove_dir(&dir)?;
    Ok((
        output.status.success(),
        text,
        String::from_utf8(output.stderr)?,
    ))
}

#[test]
fn headless_features_cli_success_and_file_output() {
    for (command, input) in [
        ("audit-animation", ANIMATION_INPUT),
        ("fabrik", FABRIK_INPUT),
        ("bind-geodesic", GEODESIC_INPUT),
    ] {
        for write_output in [None, Some("output.json")] {
            let (success, text, stderr) = run_json_cli(command, input, write_output).unwrap();
            assert!(success, "{command}: {stderr}");
            let result = arp_clone::json::parse(&text).unwrap();
            match command {
                "audit-animation" => {
                    assert_eq!(result.get("valid").and_then(|v| v.as_bool()), Some(true));
                    assert!(result.get("issues").unwrap().as_arr().unwrap().is_empty());
                }
                "fabrik" => {
                    assert_eq!(
                        result.get("converged").and_then(|v| v.as_bool()),
                        Some(true)
                    );
                    assert!(result.get("error").unwrap().as_f64().unwrap() <= 0.0001);
                    assert_eq!(result.get("positions").unwrap().as_arr().unwrap().len(), 4);
                }
                _ => {
                    assert_eq!(
                        result.get("method").and_then(|v| v.as_str()),
                        Some("surface_geodesic")
                    );
                    assert!(result
                        .get("unweighted_vertices")
                        .unwrap()
                        .as_arr()
                        .unwrap()
                        .is_empty());
                    for vertex in result.get("weights").unwrap().as_arr().unwrap() {
                        let pairs = vertex.as_arr().unwrap();
                        let sum: f64 = pairs
                            .iter()
                            .map(|p| p.as_arr().unwrap()[1].as_f64().unwrap())
                            .sum();
                        assert!((sum - 1.0).abs() < 1e-6);
                        assert!(pairs.len() <= 4);
                    }
                }
            }
        }
    }
}

#[test]
fn headless_features_cli_reject_bad_requests() {
    for (command, input) in [
        ("audit-animation", "{}"),
        (
            "fabrik",
            r#"{"positions":[[0,0,0],[1,0,0]],"target":[0,1,0],"max_iterations":1.5}"#,
        ),
        ("bind-geodesic", &GEODESIC_INPUT.replace("[1,2]", "[1,99]")),
    ] {
        let (success, _, stderr) = run_json_cli(command, input, None).unwrap();
        assert!(!success, "{command} accepted malformed input");
        assert!(stderr.contains("error:"), "{stderr}");
    }
}

#[test]
fn headless_features_cli_reports_audit_and_coverage_failures() {
    let bad_clip = ANIMATION_INPUT.replace("[0,0,0,1]", "[0,0,0,0]");
    let (success, text, _) =
        run_json_cli("audit-animation", &bad_clip, Some("report.json")).unwrap();
    assert!(!success);
    let report = arp_clone::json::parse(&text).unwrap();
    assert_eq!(report.get("valid").and_then(|v| v.as_bool()), Some(false));
    assert!(!report.get("issues").unwrap().as_arr().unwrap().is_empty());
    let disconnected = GEODESIC_INPUT.replace("[[0,1],[1,2]]", "[]");
    let (success, text, _) =
        run_json_cli("bind-geodesic", &disconnected, Some("weights.json")).unwrap();
    assert!(!success);
    let report = arp_clone::json::parse(&text).unwrap();
    assert_eq!(
        report
            .get("unweighted_vertices")
            .unwrap()
            .as_arr()
            .unwrap()
            .len(),
        1
    );
    let far_target = FABRIK_INPUT.replace("[1,1,0]", "[10,0,0]");
    let (success, text, stderr) = run_json_cli("fabrik", &far_target, None).unwrap();
    assert!(success, "{stderr}");
    let report = arp_clone::json::parse(&text).unwrap();
    assert_eq!(
        report.get("converged").and_then(|v| v.as_bool()),
        Some(false)
    );
    assert!((report.get("error").unwrap().as_f64().unwrap() - 7.0).abs() < 1e-5);
}

#[test]
fn face_shapes_cli_and_facial_fit() {
    // a cube has no face: reported, not guessed, and the command fails
    let cube = r#"{"vertices":[[0,0,0],[1,0,0],[1,0,1],[0,0,1],[0,1,0],[1,1,0],[1,1,1],[0,1,1]],
        "triangles":[[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],[3,2,6],[3,6,7],[1,5,6],[1,6,2],[0,3,7],[0,7,4]]}"#;
    let (ok, text, _) = run_json_cli("face-shapes", cube, None).unwrap();
    assert!(!ok);
    let out = arp_clone::json::parse(&text).unwrap();
    assert_eq!(
        out.get("found").and_then(|v| v.as_bool()),
        Some(false),
        "{text}"
    );
    // `facial --face` moves the bones the face output places and lists them
    let dir = std::env::temp_dir().join(format!("arpc-face-fit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let rig = dir.join("rig.json");
    let face = dir.join("face.json");
    let bin = env!("CARGO_BIN_EXE_arp-clone");
    let made = std::process::Command::new(bin)
        .args(["preset", "human", "--out"])
        .arg(&rig)
        .output()
        .unwrap();
    assert!(made.status.success());
    std::fs::write(
        &face,
        r#"{"found":true,"bones":{"jawbone.x":{"head":[0,0.01,1.6],"tail":[0,-0.08,1.5]}}}"#,
    )
    .unwrap();
    let fit = std::process::Command::new(bin)
        .arg("facial")
        .arg(&rig)
        .arg("--face")
        .arg(&face)
        .output()
        .unwrap();
    assert!(fit.status.success());
    let out = arp_clone::json::parse(&String::from_utf8(fit.stdout).unwrap()).unwrap();
    let fitted = out.get("fitted").and_then(|v| v.as_arr()).unwrap();
    assert_eq!(fitted.len(), 1);
    let jaw = out
        .get("placements")
        .and_then(|p| p.get("jawbone.x"))
        .unwrap();
    let head = jaw.get("head").and_then(|v| v.as_arr()).unwrap();
    assert!((head[2].as_f64().unwrap() - 1.6).abs() < 1e-6);
    // without --face the output is the plain bone list
    let plain = std::process::Command::new(bin)
        .arg("facial")
        .arg(&rig)
        .output()
        .unwrap();
    let out = arp_clone::json::parse(&String::from_utf8(plain.stdout).unwrap()).unwrap();
    assert!(out.get("fitted").is_none() && out.get("bones").is_some());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn headless_features_mcp_stdio() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new(env!("CARGO_BIN_EXE_arp-clone"))
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":0,"method":"tools/list","params":{{}}}}"#
        )
        .unwrap();
        for (i, (name, input)) in [
            ("audit_animation", ANIMATION_INPUT),
            ("solve_fabrik", FABRIK_INPUT),
            ("bind_geodesic", GEODESIC_INPUT),
            ("solve_fabrik", "{}"),
        ]
        .iter()
        .enumerate()
        {
            writeln!(stdin, r#"{{"jsonrpc":"2.0","id":{},"method":"tools/call","params":{{"name":"{}","arguments":{}}}}}"#, i+1, name, input).unwrap();
        }
    }
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let responses: Vec<_> = stdout
        .lines()
        .map(|line| arp_clone::json::parse(line).unwrap())
        .collect();
    assert_eq!(responses.len(), 5, "{stdout}");
    let tools = responses[0]
        .get("result")
        .unwrap()
        .get("tools")
        .unwrap()
        .as_arr()
        .unwrap();
    for name in [
        "audit_animation",
        "solve_fabrik",
        "bind_geodesic",
        "face_shapes",
    ] {
        assert!(tools
            .iter()
            .any(|t| t.get("name").and_then(|v| v.as_str()) == Some(name)));
    }
    for (index, response) in responses.iter().enumerate().skip(1) {
        let result = response.get("result").unwrap();
        assert_eq!(
            result.get("isError").and_then(|v| v.as_bool()),
            Some(index == 4)
        );
        if index < 4 {
            let text = result.get("content").unwrap().as_arr().unwrap()[0]
                .get("text")
                .unwrap()
                .as_str()
                .unwrap();
            let payload = arp_clone::json::parse(text).unwrap();
            let field = ["valid", "converged", "weights"][index - 1];
            assert!(payload.get(field).is_some(), "{text}");
        }
    }
}

#[allow(
    clippy::unwrap_used,
    reason = "Test helper intentionally panics on malformed GLB fixture"
)]
fn parse_glb_json(glb: &[u8]) -> arp_clone::json::Json {
    assert_eq!(&glb[0..4], b"glTF");
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let text = String::from_utf8_lossy(&glb[20..20 + json_len]);
    arp_clone::json::parse(&text).unwrap()
}

#[test]
fn full_pipeline_human_to_lampiao() {
    // 1. Preset + Smart solve with a few user-placed markers.
    let template = presets::human("character1");
    let mut elbow = Marker::new("elbow.l", Vec3::new(0.42, 0.04, 1.02));
    elbow.depth = 0.0;
    let mut knee = Marker::new("knee.l", Vec3::new(0.13, -0.06, 0.48));
    knee.depth = 0.0;
    let solved = solve_body(&template, &[elbow, knee]);
    assert!(solved.validate().is_empty(), "{:?}", solved.validate());
    assert_eq!(
        solved.bone("arm_ref.l").unwrap().tail,
        Vec3::new(0.42, 0.04, 1.02)
    );

    // JSON round-trip (the on-disk RigDef format).
    let rig = RigDef::from_json_str(&solved.to_json_string()).unwrap();

    // 2. Deform + control derivation, collections.
    let deform = derive_deform_bones(&rig);
    let controls = derive_control_bones(&rig, &deform);
    assert!(deform.iter().any(|b| b.name == "arm_stretch.l"));
    assert!(controls.iter().any(|b| b.name == "c_hand_ik.l"));
    let cols = bone_collections(&rig, &deform, &controls);
    assert!(cols.iter().any(|c| c.name == "Deform" && !c.visible));

    // 3. Skin processing: voxel transfer + limit to 4 influences.
    let src_pos = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.1, 0.0, 0.0)];
    let src_w: Vec<VertexWeights> = vec![
        vec![("arm_stretch.l".into(), 0.6), ("shoulder.l".into(), 0.4)],
        vec![
            ("a".into(), 0.3),
            ("b".into(), 0.25),
            ("c".into(), 0.2),
            ("d".into(), 0.15),
            ("e".into(), 0.1),
        ],
    ];
    let dst_pos = vec![Vec3::new(0.01, 0.0, 0.0), Vec3::new(0.09, 0.05, 0.0)];
    let transferred = transfer_weights_nearest(&src_pos, &src_w, &dst_pos);
    let mut mesh = SkinnedMesh {
        positions: dst_pos,
        weights: transferred,
    };
    limit_mesh(&mut mesh, 4);
    for w in &mesh.weights {
        assert!(w.len() <= 4);
        let sum: f32 = w.iter().map(|(_, v)| *v).sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
    }

    // 4. Remap: Mixamo-style source onto the human deform skeleton, identity pose.
    let deform_names: Vec<String> = deform.iter().map(|b| b.name.clone()).collect();
    let source_names: Vec<String> = [
        "Hips",
        "Spine",
        "Chest",
        "Neck",
        "Head",
        "LeftArm",
        "LeftForeArm",
        "LeftHand",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let (mapping, unmapped) = auto_map(&source_names, &deform_names);
    assert!(unmapped.is_empty(), "unmapped: {unmapped:?}");
    assert_eq!(mapping.len(), source_names.len());

    let ident = Mat4::IDENTITY;
    let source_rest: HashMap<String, Mat4> =
        source_names.iter().map(|s| (s.clone(), ident)).collect();
    let source_pose = source_rest.clone();
    let target_rest: HashMap<String, Mat4> =
        deform_names.iter().map(|s| (s.clone(), ident)).collect();
    let posed = apply_retarget(&mapping, &source_pose, &source_rest, &target_rest);
    assert_eq!(posed.len(), mapping.len());
    for (_, m) in &posed {
        assert_eq!(*m, Mat4::IDENTITY);
    }

    // 5a. The retired `dumal_gltf` name (DuMalEngine is discontinued) still
    // resolves, to the lampiao profile.
    assert_eq!(
        export_profiles::builtin("dumal_gltf").unwrap(),
        export_profiles::lampiao_gltf()
    );

    // 5b. lampiao_gltf export: same skeleton, lampiao manifest fields.
    let lampiao = export_profiles::lampiao_gltf();
    let glb2 = skeleton_glb(&rig, &lampiao);
    let doc2 = parse_glb_json(&glb2);
    assert_eq!(
        doc2.get("asset")
            .and_then(|a| a.get("extras"))
            .and_then(|e| e.get("arpc_profile"))
            .and_then(|v| v.as_str()),
        Some("lampiao_gltf")
    );
    let manifest2 = sidecar_manifest(
        &rig,
        &lampiao,
        &[ActionRange {
            name: "Walk".into(),
            frame_start: 0,
            frame_end: 24,
        }],
        "character1.glb",
    );
    assert_eq!(
        manifest2.get("engine").and_then(|v| v.as_str()),
        Some("LAMPIAO")
    );
    assert_eq!(
        manifest2.get("max_influences").and_then(|v| v.as_f64()),
        Some(4.0)
    );
}

#[test]
fn all_presets_export_skeletons() {
    for preset in presets::PRESET_NAMES {
        let rig = presets::by_name(preset, "t").unwrap();
        assert!(rig.validate().is_empty(), "{preset}");
        let glb = skeleton_glb(&rig, &export_profiles::universal());
        let doc = parse_glb_json(&glb);
        let nodes = doc.get("nodes").and_then(|x| x.as_arr()).unwrap();
        assert!(!nodes.is_empty(), "{preset} produced no nodes");
    }
}

#[test]
fn mcp_stdio_end_to_end() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let bin = env!("CARGO_BIN_EXE_arp-clone");
    let tmp_glb = std::env::temp_dir().join("arp_clone_mcp_e2e.glb");
    let tmp_manifest = std::env::temp_dir().join("arp_clone_mcp_e2e.manifest.json");
    let _ = std::fs::remove_file(&tmp_glb);
    let _ = std::fs::remove_file(&tmp_manifest);

    let mut child = Command::new(bin)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn arp-clone mcp");

    {
        let stdin = child.stdin.as_mut().expect("stdin");
        let requests = [
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"integration-test","version":"1.0"}}}"#.to_string(),
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#.to_string(),
            format!(
                r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"export_skeleton_glb","arguments":{{"preset":"human","profile":"lampiao_gltf","out_path":"{}"}}}}}}"#,
                tmp_glb.to_string_lossy().replace('\\', "\\\\")
            ),
            format!(
                r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"validate_glb","arguments":{{"glb_path":"{}","strict_lampiao":true}}}}}}"#,
                tmp_glb.to_string_lossy().replace('\\', "\\\\")
            ),
            r#"{"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"arp://remap-preset/mixamo"}}"#.to_string(),
        ];
        for r in &requests {
            writeln!(stdin, "{r}").unwrap();
        }
    }

    let output = child.wait_with_output().expect("wait mcp");
    assert!(
        output.status.success(),
        "mcp exited non-zero: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    // 5 responses (notification produces none).
    assert_eq!(lines.len(), 5, "stdout:\n{stdout}");

    let r1 = arp_clone::json::parse(lines[0]).unwrap();
    assert_eq!(
        r1.get("result")
            .and_then(|r| r.get("serverInfo"))
            .and_then(|s| s.get("name"))
            .and_then(|x| x.as_str()),
        Some("arp-clone")
    );
    let r2 = arp_clone::json::parse(lines[1]).unwrap();
    assert!(
        r2.get("result")
            .and_then(|r| r.get("tools"))
            .and_then(|t| t.as_arr())
            .unwrap()
            .len()
            >= 15
    );
    let r3 = arp_clone::json::parse(lines[2]).unwrap();
    assert_eq!(
        r3.get("result")
            .and_then(|r| r.get("isError"))
            .and_then(|x| x.as_bool()),
        Some(false)
    );
    let r4 = arp_clone::json::parse(lines[3]).unwrap();
    let val_text = r4
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|x| x.as_str())
        .unwrap();
    let val_doc = arp_clone::json::parse(val_text).unwrap();
    assert_eq!(val_doc.get("valid").and_then(|x| x.as_bool()), Some(true));

    let r5 = arp_clone::json::parse(lines[4]).unwrap();
    assert!(r5.get("result").and_then(|r| r.get("contents")).is_some());

    let _ = std::fs::remove_file(&tmp_glb);
    let _ = std::fs::remove_file(&tmp_manifest);
}
