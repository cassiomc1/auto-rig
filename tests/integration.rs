// SPDX-License-Identifier: GPL-3.0-or-later
//! End-to-end integration tests for the full pipeline:
//! preset -> Smart solve -> deform/control derivation -> skin weight
//! processing -> remap -> dumal_gltf / lampiao_gltf export artifacts.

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

fn parse_glb_json(glb: &[u8]) -> arp_clone::json::Json {
    assert_eq!(&glb[0..4], b"glTF");
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let text = String::from_utf8_lossy(&glb[20..20 + json_len]);
    arp_clone::json::parse(&text).unwrap()
}

#[test]
fn full_pipeline_human_to_dumal_and_lampiao() {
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

    // 5a. dumal_gltf export: GLB skeleton + manifest.
    let dumal = export_profiles::dumal_gltf();
    let glb = skeleton_glb(&rig, &dumal);
    let doc = parse_glb_json(&glb);
    assert_eq!(
        doc.get("asset")
            .and_then(|a| a.get("extras"))
            .and_then(|e| e.get("arpc_profile"))
            .and_then(|v| v.as_str()),
        Some("dumal_gltf")
    );
    let manifest = sidecar_manifest(
        &rig,
        &dumal,
        &[ActionRange {
            name: "Walk".into(),
            frame_start: 0,
            frame_end: 24,
        }],
        "character1.glb",
    );
    assert_eq!(
        manifest.get("engine").and_then(|v| v.as_str()),
        Some("DUMAL")
    );
    assert_eq!(
        manifest.get("max_influences").and_then(|v| v.as_f64()),
        Some(4.0)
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
    let manifest2 = sidecar_manifest(&rig, &lampiao, &[], "character1.glb");
    assert_eq!(
        manifest2.get("engine").and_then(|v| v.as_str()),
        Some("LAMPIAO")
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
