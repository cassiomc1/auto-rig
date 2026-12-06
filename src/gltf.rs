// SPDX-License-Identifier: GPL-3.0-or-later
//! Minimal glTF 2.0 skeleton export: GLB writer + ecosystem sidecar manifest.
//!
//! Meshes, materials, and animation channels are produced by the host
//! application (Blender's glTF exporter, or DuMalEngine/lampiao tooling).
//! What this crate emits headlessly — and what both ecosystem consumers
//! key off — is the deform skeleton: named nodes with rest transforms, a
//! skin with inverse bind matrices, profile metadata in `asset.extras`,
//! and (for `lampiao_gltf`) a JSON sidecar manifest with action ranges.

use crate::export_profiles::{rename_for_profile, ExportProfile};
use crate::json::Json;
use crate::mathx::{bone_frame, bone_world_matrix, frame_to_quat, Quat, Vec3};
use crate::rigdef::RigDef;
use crate::skeleton::{derive_deform_bones, SkeletonBone};

#[derive(Debug, Clone, PartialEq)]
pub struct ActionRange {
    pub name: String,
    pub frame_start: i64,
    pub frame_end: i64,
}

fn vec3_json(p: Vec3) -> Json {
    Json::Arr(vec![
        Json::num(p.x as f64),
        Json::num(p.y as f64),
        Json::num(p.z as f64),
    ])
}

/// Rest world bounds over all deform-bone endpoints.
pub fn skeleton_bounds(bones: &[SkeletonBone]) -> (Vec3, Vec3) {
    let mut min = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
    let mut max = Vec3::new(f32::MIN, f32::MIN, f32::MIN);
    for b in bones {
        for p in [b.head, b.tail] {
            min.x = min.x.min(p.x);
            min.y = min.y.min(p.y);
            min.z = min.z.min(p.z);
            max.x = max.x.max(p.x);
            max.y = max.y.max(p.y);
            max.z = max.z.max(p.z);
        }
    }
    if bones.is_empty() {
        return (Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0));
    }
    (min, max)
}

/// Build the glTF JSON document (without buffer payload) for a skeleton.
pub fn skeleton_gltf_json(rig: &RigDef, profile: &ExportProfile, buffer_length: usize) -> Json {
    let bones = derive_deform_bones(rig);
    let index_of: std::collections::HashMap<&str, usize> = bones
        .iter()
        .enumerate()
        .map(|(i, b)| (b.name.as_str(), i))
        .collect();

    let mut world_quats: Vec<Quat> = Vec::with_capacity(bones.len());
    for b in &bones {
        let (x, y, z) = bone_frame(b.head, b.tail, crate::mathx::FORWARD);
        world_quats.push(frame_to_quat(x, y, z));
    }

    let mut nodes: Vec<Json> = Vec::with_capacity(bones.len());
    let mut roots: Vec<Json> = Vec::new();
    for (i, b) in bones.iter().enumerate() {
        let (translation, rotation) = match &b.parent {
            Some(parent) => {
                let pi = index_of[parent.as_str()];
                let p = &bones[pi];
                let t = b.head - p.head;
                let local_q = world_quats[pi].conjugate().mul(world_quats[i]).normalized();
                (t, local_q)
            }
            None => (b.head, world_quats[i]),
        };
        let mut node_pairs = vec![
            (
                "name".to_string(),
                Json::s(&rename_for_profile(profile, &b.name)),
            ),
            ("translation".to_string(), vec3_json(translation)),
            (
                "rotation".to_string(),
                Json::Arr(
                    rotation
                        .to_array()
                        .iter()
                        .map(|v| Json::num(*v as f64))
                        .collect(),
                ),
            ),
            (
                "scale".to_string(),
                Json::Arr(vec![Json::num(1.0), Json::num(1.0), Json::num(1.0)]),
            ),
        ];
        let children: Vec<Json> = bones
            .iter()
            .enumerate()
            .filter(|(_, c)| c.parent.as_deref() == Some(b.name.as_str()))
            .map(|(ci, _)| Json::num(ci as f64))
            .collect();
        if !children.is_empty() {
            node_pairs.push(("children".to_string(), Json::Arr(children)));
        }
        if b.parent.is_none() {
            roots.push(Json::num(i as f64));
        }
        nodes.push(Json::obj(node_pairs));
    }

    let joints: Vec<Json> = (0..bones.len()).map(|i| Json::num(i as f64)).collect();
    let skeleton_root = roots.first().cloned().unwrap_or(Json::num(0.0));
    Json::obj(vec![
        (
            "asset".to_string(),
            Json::obj(vec![
                ("version".to_string(), Json::s("2.0")),
                ("generator".to_string(), Json::s("arp-clone (Rust)")),
                (
                    "extras".to_string(),
                    Json::obj(vec![
                        ("arpc_profile".to_string(), Json::s(&profile.name)),
                        ("arpc_engine".to_string(), Json::s(&profile.engine)),
                        ("arpc_rig_type".to_string(), Json::s(&profile.rig_type)),
                        ("arpc_preset".to_string(), Json::s(&rig.preset)),
                        ("arpc_rig_name".to_string(), Json::s(&rig.name)),
                    ]),
                ),
            ]),
        ),
        ("scene".to_string(), Json::num(0.0)),
        (
            "scenes".to_string(),
            Json::Arr(vec![Json::obj(vec![
                ("nodes".to_string(), Json::Arr(roots)),
                ("name".to_string(), Json::s(&rig.name)),
            ])]),
        ),
        ("nodes".to_string(), Json::Arr(nodes)),
        (
            "skins".to_string(),
            Json::Arr(vec![Json::obj(vec![
                ("name".to_string(), Json::s(&rig.name)),
                ("joints".to_string(), Json::Arr(joints)),
                ("skeleton".to_string(), skeleton_root),
                ("inverseBindMatrices".to_string(), Json::num(0.0)),
            ])]),
        ),
        (
            "accessors".to_string(),
            Json::Arr(vec![Json::obj(vec![
                ("bufferView".to_string(), Json::num(0.0)),
                ("componentType".to_string(), Json::num(5126.0)),
                ("count".to_string(), Json::num(bones.len() as f64)),
                ("type".to_string(), Json::s("MAT4")),
            ])]),
        ),
        (
            "bufferViews".to_string(),
            Json::Arr(vec![Json::obj(vec![
                ("buffer".to_string(), Json::num(0.0)),
                ("byteOffset".to_string(), Json::num(0.0)),
                ("byteLength".to_string(), Json::num(buffer_length as f64)),
            ])]),
        ),
        (
            "buffers".to_string(),
            Json::Arr(vec![Json::obj(vec![(
                "byteLength".to_string(),
                Json::num(buffer_length as f64),
            )])]),
        ),
    ])
}

/// Serialize the GLB binary: header + JSON chunk + BIN chunk (inverse bind
/// matrices, column-major f32).
pub fn skeleton_glb(rig: &RigDef, profile: &ExportProfile) -> Vec<u8> {
    let bones = derive_deform_bones(rig);
    let mut bin: Vec<u8> = Vec::with_capacity(bones.len() * 64);
    for b in &bones {
        let world = bone_world_matrix(b.head, b.tail, 0.0);
        let ibm = world.inverse();
        for v in ibm.to_column_major_array() {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let json = skeleton_gltf_json(rig, profile, bin.len());
    let mut json_bytes = crate::json::stringify(&json).into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let mut bin_padded = bin.clone();
    while !bin_padded.len().is_multiple_of(4) {
        bin_padded.push(0);
    }

    let total = 12 + 8 + json_bytes.len() + 8 + bin_padded.len();
    let mut out: Vec<u8> = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\x00");
    out.extend_from_slice(&bin_padded);
    out
}

/// Ecosystem sidecar manifest (lampiao bridge / DuMalEngine Studio):
/// profile, bone count, rest bounds, and animation ranges. The lampiao
/// bridge hook (`py/lampiao_blender.py`) consumes exactly this shape.
pub fn sidecar_manifest(
    rig: &RigDef,
    profile: &ExportProfile,
    actions: &[ActionRange],
    glb_file_name: &str,
) -> Json {
    let bones = derive_deform_bones(rig);
    let (min, max) = skeleton_bounds(&bones);
    Json::obj(vec![
        ("schema".to_string(), Json::s("arpc.manifest")),
        ("version".to_string(), Json::num(1.0)),
        ("profile".to_string(), Json::s(&profile.name)),
        ("engine".to_string(), Json::s(&profile.engine)),
        ("rig_type".to_string(), Json::s(&profile.rig_type)),
        ("preset".to_string(), Json::s(&rig.preset)),
        ("rig_name".to_string(), Json::s(&rig.name)),
        ("glb".to_string(), Json::s(glb_file_name)),
        ("bone_count".to_string(), Json::num(bones.len() as f64)),
        (
            "max_influences".to_string(),
            Json::num(profile.setting_f64("max_influences", 4.0)),
        ),
        (
            "bounds".to_string(),
            Json::obj(vec![
                ("min".to_string(), vec3_json(min)),
                ("max".to_string(), vec3_json(max)),
            ]),
        ),
        (
            "actions".to_string(),
            Json::Arr(
                actions
                    .iter()
                    .map(|a| {
                        Json::obj(vec![
                            ("name".to_string(), Json::s(&a.name)),
                            ("frame_start".to_string(), Json::num(a.frame_start as f64)),
                            ("frame_end".to_string(), Json::num(a.frame_end as f64)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "joints".to_string(),
            Json::Arr(
                bones
                    .iter()
                    .map(|b| Json::s(&rename_for_profile(profile, &b.name)))
                    .collect(),
            ),
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export_profiles;
    use crate::presets;

    #[test]
    fn glb_header_and_chunks() {
        let rig = presets::human("character1");
        let glb = skeleton_glb(&rig, &export_profiles::dumal_gltf());
        assert_eq!(&glb[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes(glb[4..8].try_into().unwrap()), 2);
        let total = u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize;
        assert_eq!(total, glb.len());
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        assert_eq!(&glb[16..20], b"JSON");
        let json_text = String::from_utf8_lossy(&glb[20..20 + json_len]);
        let parsed = crate::json::parse(&json_text).unwrap();
        let nodes = parsed.get("nodes").and_then(|x| x.as_arr()).unwrap();
        let deform = derive_deform_bones(&rig);
        assert_eq!(nodes.len(), deform.len());
        let node_names: Vec<&str> = nodes
            .iter()
            .filter_map(|n| n.get("name").and_then(|x| x.as_str()))
            .collect();
        assert!(node_names.contains(&"arm_stretch.l"));
        assert!(node_names.contains(&"root.x"));
        assert_eq!(&glb[20 + json_len + 4..20 + json_len + 8], b"BIN\x00");
    }

    #[test]
    fn ue_profile_renames_joints_in_glb() {
        let rig = presets::human("c");
        let json = skeleton_gltf_json(&rig, &export_profiles::ue5_mannequin(), 0);
        let text = crate::json::stringify(&json);
        assert!(text.contains("upperarm_l"));
        assert!(text.contains("pelvis"));
    }

    #[test]
    fn manifest_shape() {
        let rig = presets::human("c");
        let m = sidecar_manifest(
            &rig,
            &export_profiles::lampiao_gltf(),
            &[ActionRange {
                name: "Walk".into(),
                frame_start: 0,
                frame_end: 24,
            }],
            "character1.glb",
        );
        assert_eq!(
            m.get("profile").and_then(|x| x.as_str()),
            Some("lampiao_gltf")
        );
        assert_eq!(
            m.get("glb").and_then(|x| x.as_str()),
            Some("character1.glb")
        );
        let actions = m.get("actions").and_then(|x| x.as_arr()).unwrap();
        assert_eq!(actions.len(), 1);
        assert_eq!(
            actions[0].get("name").and_then(|x| x.as_str()),
            Some("Walk")
        );
        let joints = m.get("joints").and_then(|x| x.as_arr()).unwrap();
        assert!(joints.len() > 30);
    }
}
