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
fn cli_rejects_invalid_geometry_and_option_typos() {
    for (command, input) in [
        ("solve", r#"[{"joint":"elbow.l","position":[1,"x",0]}]"#),
        ("skeletonize", "[[0,0,1e50]]"),
        ("foot-lock", "[[0,null,1]]"),
    ] {
        let (ok, _, stderr) = run_json_cli(command, input, None).unwrap();
        assert!(!ok && stderr.contains("must be"), "{command}: {stderr}");
    }
    for options in [
        vec!["preset", "human", "--spine-count", "0"],
        vec!["preset", "human", "--name", "--out"],
        vec!["list", "--ouut"],
        vec!["list", "--out"],
    ] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_arp-clone"))
            .args(options)
            .output()
            .unwrap();
        assert!(!out.status.success() && out.stdout.is_empty());
    }
}

#[test]
fn invalid_action_ranges_leave_existing_export_untouched() {
    use arp_clone::{json, mcp};
    let dir = std::env::temp_dir().join(format!("arpc-range-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("hero.GLB");
    let rig = dir.join("rig.json");
    std::fs::write(&rig, presets::human("hero").to_json_string()).unwrap();
    std::fs::write(&path, b"original").unwrap();
    let export = |range: &str| {
        std::process::Command::new(env!("CARGO_BIN_EXE_arp-clone"))
            .arg("export-skeleton")
            .arg(&rig)
            .arg("--out")
            .arg(&path)
            .arg("--action")
            .arg(range)
            .output()
            .unwrap()
    };
    for range in ["Walk:bad:10", ":0:4", "Walk:9:2"] {
        assert!(!export(range).status.success());
    }
    let args = json::Json::obj(vec![
        ("preset".into(), json::Json::s("human")),
        ("out_path".into(), json::Json::s(path.to_str().unwrap())),
        (
            "actions".into(),
            json::parse(r#"[{"name":"Walk","frame_start":0.5,"frame_end":10}]"#).unwrap(),
        ),
    ]);
    assert_eq!(
        mcp::call_tool("export_skeleton_glb", &args).get("isError"),
        Some(&json::Json::Bool(true))
    );
    assert_eq!(std::fs::read(&path).unwrap(), b"original");
    assert!(export("Rig:Walk:-1:10").status.success());
    let manifest = dir.join("hero.manifest.json");
    let doc = json::parse(&std::fs::read_to_string(&manifest).unwrap()).unwrap();
    let action = &doc.get("actions").unwrap().as_arr().unwrap()[0];
    assert_eq!(action.get("name"), Some(&json::Json::s("Rig:Walk")));
    for file in [path, rig, manifest] {
        std::fs::remove_file(file).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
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

#[derive(Clone, Copy, PartialEq)]
enum Ends {
    Open,
    Capped,
}

/// Tube along +X with outward faces, optionally capped (JSON arrays).
fn tube_json(
    x0: f64,
    x1: f64,
    r: f64,
    rings: usize,
    segs: usize,
    ends: Ends,
) -> (String, String, Vec<f64>) {
    let mut p = Vec::new();
    let mut xs = Vec::new();
    for i in 0..=rings {
        let x = x0 + (x1 - x0) * i as f64 / rings as f64;
        for j in 0..segs {
            let a = 2.0 * std::f64::consts::PI * j as f64 / segs as f64;
            p.push(format!("[{x},{},{}]", r * a.cos(), r * a.sin()));
            xs.push(x);
        }
    }
    let mut t = Vec::new();
    for i in 0..rings {
        for j in 0..segs {
            let (a, b) = (i * segs + j, i * segs + (j + 1) % segs);
            let (c, d) = ((i + 1) * segs + j, (i + 1) * segs + (j + 1) % segs);
            t.push(format!("[{a},{b},{c}]"));
            t.push(format!("[{b},{d},{c}]"));
        }
    }
    if ends == Ends::Capped {
        let c0 = p.len();
        p.push(format!("[{x0},0,0]"));
        p.push(format!("[{x1},0,0]"));
        xs.push(x0);
        xs.push(x1);
        let last = rings * segs;
        for j in 0..segs {
            let (a, b) = (j, (j + 1) % segs);
            t.push(format!("[{c0},{b},{a}]"));
            t.push(format!("[{},{},{}]", c0 + 1, last + a, last + b));
        }
    }
    (p.join(","), t.join(","), xs)
}

fn arm_weights_json(xs: &[f64], rigid: Option<&str>) -> String {
    xs.iter()
        .map(|&x| match rigid {
            Some(b) => format!("[[\"{b}\",1]]"),
            None => {
                let t = ((x - 0.4) / 0.2).clamp(0.0, 1.0);
                format!("[[\"upper\",{}],[\"lower\",{t}]]", 1.0 - t)
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

const ARM_BONES: &str = r#"[{"name":"root","head":[-1,0,0],"tail":[0,0,0]},
    {"name":"upper","parent":"root","head":[0,0,0],"tail":[0.5,0,0]},
    {"name":"lower","parent":"upper","head":[0.5,0,0],"tail":[1,0,0]}]"#;

#[test]
fn clothing_cli_tools() {
    let (bp, bt, bx) = tube_json(-1.0, 1.0, 0.05, 40, 16, Ends::Capped);
    let (sp, st, sx) = tube_json(0.15, 0.95, 0.056, 32, 16, Ends::Open);
    let body = format!(r#"{{"positions":[{bp}],"triangles":[{bt}]}}"#);
    let cloth = format!(r#"{{"positions":[{sp}],"triangles":[{st}]}}"#);
    let bw = arm_weights_json(&bx, None);
    // transfer: every sleeve vertex gets weights, the forearm end follows "lower"
    let input = format!(r#"{{"body":{body},"body_weights":[{bw}],"cloth":{cloth}}}"#);
    let (ok, text, err) = run_json_cli("transfer-weights", &input, None).unwrap();
    assert!(ok, "{err}");
    let out = arp_clone::json::parse(&text).unwrap();
    let weights = out.get("weights").and_then(|w| w.as_arr()).unwrap();
    assert_eq!(weights.len(), sx.len());
    assert!(weights.iter().all(|w| !w.as_arr().unwrap().is_empty()));
    // stress: a sleeve weighted only to the upper arm goes into the bent forearm (exit 1)
    let rigid = arm_weights_json(&sx, Some("upper"));
    let input = format!(
        r#"{{"body":{body},"body_weights":[{bw}],"cloth":{cloth},"cloth_weights":[{rigid}],"bones":{ARM_BONES}}}"#
    );
    let (ok, text, _) = run_json_cli("clothing-stress", &input, None).unwrap();
    assert!(!ok);
    let out = arp_clone::json::parse(&text).unwrap();
    assert_eq!(out.get("pass").and_then(|v| v.as_bool()), Some(false));
    let worst = out.get("worst").unwrap();
    assert_eq!(worst.get("bone").and_then(|v| v.as_str()), Some("lower"));
    // a properly skinned sleeve passes
    let good = arm_weights_json(&sx, None);
    let input = format!(
        r#"{{"body":{body},"body_weights":[{bw}],"cloth":{cloth},"cloth_weights":[{good}],"bones":{ARM_BONES}}}"#
    );
    let (ok, text, _) = run_json_cli("clothing-stress", &input, None).unwrap();
    assert!(ok, "{text}");
    // cull: faces under the sleeve are hidden, faces past its ends are not
    let input = format!(r#"{{"body":{body},"covers":[{cloth}]}}"#);
    let (ok, text, err) = run_json_cli("cull-hidden", &input, None).unwrap();
    assert!(ok, "{err}");
    let out = arp_clone::json::parse(&text).unwrap();
    assert!(out.get("hidden_count").and_then(|v| v.as_f64()).unwrap() > 0.0);
    // inside-mesh: winding number of an inside and an outside point
    let input = format!(r#"{{"mesh":{body},"points":[[0,0,0],[0,0.2,0]]}}"#);
    let (ok, text, _) = run_json_cli("inside-mesh", &input, None).unwrap();
    assert!(ok);
    let out = arp_clone::json::parse(&text).unwrap();
    let inside: Vec<bool> = out
        .get("inside")
        .and_then(|v| v.as_arr())
        .unwrap()
        .iter()
        .filter_map(|v| v.as_bool())
        .collect();
    assert_eq!(inside, vec![true, false]);
    // strap: weights blend the first and last bone of the chain
    let input = format!(
        r#"{{"cloth":{cloth},"mode":"strap","bone_chain":["upper","lower"],"bones":{ARM_BONES}}}"#
    );
    let (ok, text, err) = run_json_cli("transfer-weights", &input, None).unwrap();
    assert!(ok, "{err}");
    let out = arp_clone::json::parse(&text).unwrap();
    assert_eq!(out.get("method").and_then(|v| v.as_str()), Some("strap"));
    // layers: a jacket worn over the sleeve but sitting under it at rest is reported
    let (jp, jt, jx) = tube_json(0.2, 0.9, 0.053, 28, 16, Ends::Open);
    let jw = arm_weights_json(&jx, None);
    let input = format!(
        r#"{{"body":{body},"body_weights":[{bw}],"bones":{ARM_BONES},"poses":[],"garments":[
        {{"name":"sleeve","positions":[{sp}],"triangles":[{st}],"weights":[{good}]}},
        {{"name":"jacket","positions":[{jp}],"triangles":[{jt}],"weights":[{jw}],"over":["sleeve"]}}]}}"#
    );
    let (ok, text, err) = run_json_cli("clothing-stress", &input, None).unwrap();
    assert!(ok, "{text}{err}");
    let out = arp_clone::json::parse(&text).unwrap();
    assert!(out.get("rest_under").and_then(|v| v.as_f64()).unwrap() > 100.0);
    assert!(text.contains("under 'sleeve' at rest"), "{text}");
    // fit: a sleeve sunk into the arm comes out
    let (fp, ft, _) = tube_json(0.15, 0.95, 0.046, 32, 16, Ends::Open);
    let input = format!(r#"{{"body":{body},"cloth":{{"positions":[{fp}],"triangles":[{ft}]}}}}"#);
    let (ok, text, err) = run_json_cli("fit-clothing", &input, None).unwrap();
    assert!(ok, "{text}{err}");
    let out = arp_clone::json::parse(&text).unwrap();
    let g = &out.get("garments").and_then(|v| v.as_arr()).unwrap()[0];
    assert!(g.get("inside_before").and_then(|v| v.as_f64()).unwrap() > 100.0);
    assert_eq!(g.get("inside_after").and_then(|v| v.as_f64()), Some(0.0));
}

#[test]
fn pose_from_points_cli_writes_a_valid_clip() {
    let dir = std::env::temp_dir().join(format!("arpc-points-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bin = env!("CARGO_BIN_EXE_arp-clone");
    let rig = dir.join("rig.json");
    let glb = dir.join("rig.glb");
    let out_glb = dir.join("anim.glb");
    let made = std::process::Command::new(bin)
        .args(["preset", "human", "--out"])
        .arg(&rig)
        .output()
        .unwrap();
    assert!(made.status.success());
    let exported = std::process::Command::new(bin)
        .arg("export-skeleton")
        .arg(&rig)
        .args(["--profile", "lampiao_gltf", "--out"])
        .arg(&glb)
        .output()
        .unwrap();
    assert!(
        exported.status.success(),
        "{}",
        String::from_utf8_lossy(&exported.stderr)
    );
    // the GLB's own joints as a rest skeleton (names, parents, heads)
    let report = std::process::Command::new(bin)
        .arg("validate-glb")
        .arg(&glb)
        .output()
        .unwrap();
    let report = arp_clone::json::parse(&String::from_utf8(report.stdout).unwrap()).unwrap();
    let joints: Vec<String> = report
        .get("joint_names")
        .and_then(|v| v.as_arr())
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    assert!(joints.len() > 3);
    // a two-bone chain named like the first two joints, swinging over 3 frames
    let (a, b) = (&joints[0], &joints[1]);
    let input = format!(
        r#"{{"bones":[{{"name":"{a}","head":[0,0,1],"tail":[0,0,1.2]}},{{"name":"{b}","parent":"{a}","head":[0,0,1.2],"tail":[0,0,1.4]}}],
        "smooth":0,
        "frames":[{{"{a}":[0,0,1],"{b}":[0,0,1.2],"{b}:tail":[0,0,1.4]}},
                  {{"{a}":[0,0,1],"{b}":[0,0.05,1.19],"{b}:tail":[0,0.15,1.37]}},
                  {{"{a}":[0,0,1],"{b}":[0,0.1,1.17],"{b}:tail":[0,0.25,1.3]}}]}}"#
    );
    let points = dir.join("points.json");
    std::fs::write(&points, input).unwrap();
    let run = std::process::Command::new(bin)
        .arg("pose-from-points")
        .arg(&points)
        .arg("--glb")
        .arg(&glb)
        .arg("--glb-out")
        .arg(&out_glb)
        .args(["--clip", "swing"])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let out = arp_clone::json::parse(&String::from_utf8(run.stdout).unwrap()).unwrap();
    assert!(
        out.get("residual_deg")
            .and_then(|r| r.get("max"))
            .and_then(|v| v.as_f64())
            .unwrap()
            < 2.0
    );
    let check = std::process::Command::new(bin)
        .arg("validate-glb")
        .arg(&out_glb)
        .args(["--clips", "swing", "--min-rot-bones", "1"])
        .output()
        .unwrap();
    assert!(
        check.status.success(),
        "{}",
        String::from_utf8_lossy(&check.stdout)
    );
    // the clip as stress poses: a body part skinned to the swinging joint
    // pokes through a garment skinned to its parent (Z-up rig space)
    let tube = |r: f64, z0: f64, z1: f64| {
        let (mut p, mut t) = (Vec::new(), Vec::new());
        for i in 0..=12 {
            let z = z0 + (z1 - z0) * f64::from(i) / 12.0;
            for j in 0..16 {
                let a = std::f64::consts::TAU * f64::from(j) / 16.0;
                p.push(format!("[{},{},{z}]", r * a.cos(), r * a.sin()));
            }
        }
        for i in 0..12 {
            for j in 0..16 {
                let (a, b) = (i * 16 + j, i * 16 + (j + 1) % 16);
                t.push(format!("[{a},{b},{}]", b + 16));
                t.push(format!("[{a},{},{}]", b + 16, a + 16));
            }
        }
        let n = p.len();
        p.push(format!("[0,0,{z0}]"));
        p.push(format!("[0,0,{z1}]"));
        for j in 0..16 {
            let k = (j + 1) % 16;
            t.push(format!("[{n},{k},{j}]"));
            t.push(format!("[{},{},{}]", n + 1, 192 + j, 192 + k));
        }
        (p.join(","), t.join(","), n + 2)
    };
    let (bp, bt, bn) = tube(0.08, 1.06, 1.6);
    let (gp, gt, gn) = tube(0.09, 0.95, 1.35);
    let weights = |bone: &str, n: usize| vec![format!(r#"[["{bone}",1]]"#); n].join(",");
    let stress = |b: &str, g: &str| {
        format!(
            r#"{{"body":{{"positions":[{bp}],"triangles":[{bt}]}},"body_weights":[{}],
            "cloth":{{"positions":[{gp}],"triangles":[{gt}]}},"cloth_weights":[{}]}}"#,
            weights(b, bn),
            weights(g, gn)
        )
    };
    let path = dir.join("clip_stress.json");
    std::fs::write(&path, stress(b, a)).unwrap();
    let run = std::process::Command::new(bin)
        .arg("clothing-stress")
        .arg(&path)
        .arg("--glb")
        .arg(&out_glb)
        .args(["--clip", "swing"])
        .output()
        .unwrap();
    let out = arp_clone::json::parse(&String::from_utf8(run.stdout).unwrap()).unwrap();
    let clip = out.get("clip").unwrap();
    // a lampiao_gltf skeleton keeps Z-up numbers: no conversion is picked
    assert_eq!(clip.get("convert").and_then(|v| v.as_str()), Some("none"));
    assert_eq!(clip.get("sampled").and_then(|v| v.as_f64()), Some(3.0));
    let poses = out.get("poses").and_then(|v| v.as_arr()).unwrap();
    assert_eq!(poses.len(), 3);
    assert!(poses[0]
        .get("pose")
        .and_then(|v| v.as_str())
        .unwrap()
        .starts_with("swing @"));
    assert_eq!(
        poses[0].get("new_inside").and_then(|v| v.as_f64()),
        Some(0.0)
    );
    assert_eq!(out.get("pass").and_then(|v| v.as_bool()), Some(false));
    assert!(!run.status.success());
    // weights that name no joint of the GLB are refused
    std::fs::write(&path, stress("nope", "nada")).unwrap();
    let run = std::process::Command::new(bin)
        .arg("clothing-stress")
        .arg(&path)
        .arg("--glb")
        .arg(&out_glb)
        .args(["--clip", "swing"])
        .output()
        .unwrap();
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("no weighted bone is a joint"));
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
        "transfer_weights_surface",
        "clothing_stress",
        "cull_hidden_faces",
        "inside_mesh",
        "pose_from_points",
        "fit_clothing",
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

fn minimal_multi_clip_glb() -> Vec<u8> {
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
        r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"name":"root"}}],"skins":[{{"joints":[0]}}],"buffers":[{{"byteLength":{bl}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":8}},{{"buffer":0,"byteOffset":{ro},"byteLength":32}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR"}},{{"bufferView":1,"componentType":5126,"count":2,"type":"VEC4"}}],"animations":[{{"name":"Armature|Idle","samplers":[{{"input":0,"output":1}}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"rotation"}}}}]}},{{"name":"Armature|Walk","samplers":[{{"input":0,"output":1}}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"rotation"}}}}]}},{{"name":"Armature|Hover","samplers":[{{"input":0,"output":1}}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"rotation"}}}}]}},{{"name":"Armature|Attack","samplers":[{{"input":0,"output":1}}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"rotation"}}}}]}}]}}"#,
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
fn state_machine_cli_mermaid_and_mcp_structured_errors() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let bin = env!("CARGO_BIN_EXE_arp-clone");
    let dir = std::env::temp_dir().join(format!("arpc_sm_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let glb_path = dir.join("hero.glb");
    let contract_path = dir.join("contract.json");
    let mmd_path = dir.join("hero.mmd");
    std::fs::write(&glb_path, minimal_multi_clip_glb()).unwrap();
    std::fs::write(
        &contract_path,
        r#"{"clips":[
            {"name":"Walk","loop":true,"speed_mps":1.5,"events":[{"name":"footstep.L","t":0.0},{"name":"footstep.R","t":0.5}]},
            {"name":"Attack","loop":false,"events":{"hit":0.3}}
        ]}"#,
    )
    .unwrap();

    // 1. CLI default output remains JSON
    let json_out = Command::new(bin)
        .args(["state-machine", glb_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        json_out.status.success(),
        "{}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let sm_doc = arp_clone::json::parse(&String::from_utf8(json_out.stdout).unwrap()).unwrap();
    assert_eq!(
        sm_doc.get("format").and_then(arp_clone::json::Json::as_str),
        Some("arp-clone.state-machine/1")
    );

    // 2. CLI --mermaid prints valid stateDiagram-v2 to stdout
    let mmd_stdout = Command::new(bin)
        .args(["state-machine", glb_path.to_str().unwrap(), "--mermaid"])
        .output()
        .unwrap();
    assert!(
        mmd_stdout.status.success(),
        "{}",
        String::from_utf8_lossy(&mmd_stdout.stderr)
    );
    let mmd_text = String::from_utf8(mmd_stdout.stdout).unwrap();
    assert!(mmd_text.starts_with("stateDiagram-v2\n"), "{mmd_text}");
    assert!(mmd_text.contains("[*] --> Idle\n"), "{mmd_text}");
    assert!(mmd_text.contains("Idle --> Hover : flying"), "{mmd_text}");

    // 3. CLI --mermaid with --contract and --out writes to file
    let mmd_file_out = Command::new(bin)
        .args([
            "state-machine",
            glb_path.to_str().unwrap(),
            "--mermaid",
            "--contract",
            contract_path.to_str().unwrap(),
            "--out",
            mmd_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        mmd_file_out.status.success(),
        "{}",
        String::from_utf8_lossy(&mmd_file_out.stderr)
    );
    assert!(mmd_file_out.stdout.is_empty());
    let file_mmd = std::fs::read_to_string(&mmd_path).unwrap();
    assert!(file_mmd.contains("1.5 m/s"), "{file_mmd}");
    assert!(file_mmd.contains("note right of Walk"), "{file_mmd}");
    assert!(file_mmd.contains("footstep.L @ 0s"), "{file_mmd}");
    assert!(file_mmd.contains("hit @ 0.3s"), "{file_mmd}");

    // 4. MCP stdio: state_machine Mermaid + structured errors
    let mut child = Command::new(bin)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        let g = glb_path.to_string_lossy().replace('\\', "\\\\");
        let c = contract_path.to_string_lossy().replace('\\', "\\\\");
        for line in [
            format!(
                r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"state_machine","arguments":{{"glb_path":"{g}","contract":"{c}","format":"mermaid"}}}}}}"#
            ),
            format!(
                r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"state_machine","arguments":{{"glb_path":"{g}","format":"xml"}}}}}}"#
            ),
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"unknown_tool_xyz","arguments":{}}}"#.to_string(),
        ] {
            writeln!(stdin, "{line}").unwrap();
        }
    }
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let responses: Vec<_> = stdout
        .lines()
        .map(|l| arp_clone::json::parse(l).unwrap())
        .collect();
    assert_eq!(responses.len(), 3, "{stdout}");

    let r1 = responses[0].get("result").unwrap();
    assert_eq!(
        r1.get("isError").and_then(arp_clone::json::Json::as_bool),
        Some(false)
    );
    let r1_payload = arp_clone::json::parse(
        r1.get("content").unwrap().as_arr().unwrap()[0]
            .get("text")
            .unwrap()
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        r1_payload
            .get("format")
            .and_then(arp_clone::json::Json::as_str),
        Some("mermaid")
    );
    let diagram = r1_payload
        .get("mermaid")
        .and_then(arp_clone::json::Json::as_str)
        .unwrap();
    assert!(diagram.starts_with("stateDiagram-v2\n"), "{diagram}");
    assert!(diagram.contains("footstep.R @ 0.5s"), "{diagram}");

    for (resp, expected_code) in [
        (&responses[1], "mcp.invalid_argument"),
        (&responses[2], "mcp.unknown_tool"),
    ] {
        let res = resp.get("result").unwrap();
        assert_eq!(
            res.get("isError").and_then(arp_clone::json::Json::as_bool),
            Some(true)
        );
        let err = arp_clone::json::parse(
            res.get("content").unwrap().as_arr().unwrap()[0]
                .get("text")
                .unwrap()
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            err.get("ok").and_then(arp_clone::json::Json::as_bool),
            Some(false)
        );
        assert_eq!(
            err.get("code").and_then(arp_clone::json::Json::as_str),
            Some(expected_code)
        );
        assert!(!err
            .get("message")
            .and_then(arp_clone::json::Json::as_str)
            .unwrap()
            .is_empty());
        assert!(!err
            .get("fix")
            .and_then(arp_clone::json::Json::as_str)
            .unwrap()
            .is_empty());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn export_skeleton_cli_writes_a_real_psk_for_a_psk_target() {
    use std::process::Command;
    let bin = env!("CARGO_BIN_EXE_arp-clone");
    let dir = std::env::temp_dir().join(format!("arpc_psk_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let rig = dir.join("human.json");
    let psk = dir.join("hero.psk");
    let ok = Command::new(bin)
        .args(["preset", "human", "--out", rig.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ok.status.success());
    let out = Command::new(bin)
        .args([
            "export-skeleton",
            rig.to_str().unwrap(),
            "--profile",
            "unreal_psk",
            "--out",
            psk.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = std::fs::read(&psk).unwrap();
    assert_eq!(&bytes[..8], b"ACTRHEAD", "a .psk target must not be a GLB");
    let check = Command::new(bin)
        .args(["validate-psk", psk.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        check.status.success(),
        "{}",
        String::from_utf8_lossy(&check.stderr)
    );
    let with_clip = Command::new(bin)
        .args([
            "export-skeleton",
            rig.to_str().unwrap(),
            "--out",
            psk.to_str().unwrap(),
            "--action",
            "Walk:0:24",
        ])
        .output()
        .unwrap();
    assert!(!with_clip.status.success(), "clips cannot go in a PSK");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_stickman_2d_generate_cycle_audit_clip_and_morph_rig_roundtrip() {
    use std::process::Command;
    let bin = env!("CARGO_BIN_EXE_arp-clone");
    let dir = std::env::temp_dir().join(format!("arpc-cli-new3-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let rig_path = dir.join("stick.json");
    let cycle_path = dir.join("walk.json");
    let walk_glb = dir.join("walk.glb");
    let spec_path = dir.join("morph_spec.json");
    let morph_glb = dir.join("morph.glb");

    // 1. Generate stickman_2d preset via CLI.
    let out = Command::new(bin)
        .args([
            "preset",
            "stickman_2d",
            "--name",
            "cutout1",
            "--out",
            rig_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. Generate procedural walk cycle + GLB + manifest with foot_plants.
    let out = Command::new(bin)
        .args([
            "generate-cycle",
            "walk",
            "--rig",
            rig_path.to_str().unwrap(),
            "--duration",
            "2.0",
            "--fps",
            "30",
            "--seed",
            "11",
            "--glb-out",
            walk_glb.to_str().unwrap(),
            "--out",
            cycle_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let manifest =
        arp_clone::json::parse(&std::fs::read_to_string(dir.join("walk.manifest.json")).unwrap())
            .unwrap();
    assert!(
        manifest
            .get("foot_plants")
            .and_then(|v| v.as_arr())
            .is_some_and(|a| a.len() >= 2),
        "manifest missing foot_plants: {manifest:?}"
    );

    // 3. Pipe generated cycle straight into audit-clip and expect exit 0 + ok=true.
    let audit_out = Command::new(bin)
        .args(["audit-clip", cycle_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        audit_out.status.success(),
        "{}",
        String::from_utf8_lossy(&audit_out.stderr)
    );
    let audit_doc = arp_clone::json::parse(&String::from_utf8(audit_out.stdout).unwrap()).unwrap();
    assert_eq!(
        audit_doc.get("ok"),
        Some(&arp_clone::json::Json::Bool(true))
    );

    // 4. MorphRig 2D LBS + Lampiao GLB export via CLI.
    std::fs::write(
        &spec_path,
        r#"{
            "preset": "stickman_2d",
            "plane": "xz",
            "vertices": [[-0.2, 0.0], [0.2, 0.0], [0.2, 1.78], [-0.2, 1.78]],
            "triangles": [[0, 1, 2], [0, 2, 3]]
        }"#,
    )
    .unwrap();
    let morph_out = Command::new(bin)
        .args([
            "morph-rig",
            spec_path.to_str().unwrap(),
            "--glb-out",
            morph_glb.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        morph_out.status.success(),
        "{}",
        String::from_utf8_lossy(&morph_out.stderr)
    );
    let val_out = Command::new(bin)
        .args(["validate-glb", morph_glb.to_str().unwrap(), "--lampiao"])
        .output()
        .unwrap();
    assert!(
        val_out.status.success(),
        "{}",
        String::from_utf8_lossy(&val_out.stderr)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_batch2_voxel_volumetric_refine_mst_parts_and_springs() {
    use std::process::Command;
    let bin = env!("CARGO_BIN_EXE_arp-clone");
    let dir = std::env::temp_dir().join(format!("arpc-cli-batch2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let box_spec = dir.join("box_spec.json");
    std::fs::write(
        &box_spec,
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
            "bones": [
                {"name": "lower", "head": [0,0,0.2], "tail": [0,0,1.0]},
                {"name": "upper", "parent": "lower", "head": [0,0,1.0], "tail": [0.9,0,1.6]}
            ],
            "nodes": [[0,0,0.3],[0,0,1.0],[0,0,1.7]],
            "resolution": 24,
            "voxel_resolution": 24
        }"#,
    )
    .unwrap();

    for cmd in [
        "bind-voxel-geodesic",
        "bind-volumetric-geodesic",
        "refine-rig",
        "mst-skeleton",
    ] {
        let out = Command::new(bin)
            .args([cmd, box_spec.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{cmd} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed = arp_clone::json::parse(&String::from_utf8(out.stdout).unwrap()).unwrap();
        assert!(parsed.as_obj().is_some(), "{cmd} returned non-object");
    }

    let parts_out = Command::new(bin)
        .args(["classify-parts", "--preset", "human"])
        .output()
        .unwrap();
    assert!(parts_out.status.success());
    let parts = arp_clone::json::parse(&String::from_utf8(parts_out.stdout).unwrap()).unwrap();
    assert_eq!(
        parts.get("all_parts_symmetric"),
        Some(&arp_clone::json::Json::Bool(true))
    );

    let springs_out = Command::new(bin)
        .args(["detect-springs", "--preset", "dog"])
        .output()
        .unwrap();
    assert!(springs_out.status.success());
    let springs = arp_clone::json::parse(&String::from_utf8(springs_out.stdout).unwrap()).unwrap();
    assert!(
        springs
            .get("chain_count")
            .and_then(|v| v.as_f64())
            .is_some_and(|n| n >= 3.0),
        "{springs:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
