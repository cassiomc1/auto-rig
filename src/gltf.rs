// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Minimal glTF 2.0 skeleton export: GLB writer + ecosystem sidecar manifest.
//!
//! Meshes, materials, and animation channels are produced by the host
//! application (Blender's glTF exporter, or lampiao tooling).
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

impl ActionRange {
    pub fn from_json(action: &Json) -> Result<Self, String> {
        let name = action
            .get("name")
            .and_then(Json::as_str)
            .ok_or("missing action name")?;
        let frame = |key: &str| {
            action
                .get(key)
                .and_then(Json::as_f64)
                .filter(|v| v.fract() == 0.0 && v.abs() < (1u64 << 53) as f64)
                .map(|v| v as i64)
                .ok_or_else(|| format!("action '{name}': {key} must be an integer"))
        };
        Ok(Self {
            name: name.into(),
            frame_start: frame("frame_start")?,
            frame_end: frame("frame_end")?,
        })
    }
}

impl std::str::FromStr for ActionRange {
    type Err = String;

    fn from_str(spec: &str) -> Result<Self, String> {
        // Split from the end so namespaced action names can contain colons.
        let invalid =
            || format!("invalid --action '{spec}', expected name:start:end with integer frames");
        let (prefix, end) = spec.rsplit_once(':').ok_or_else(invalid)?;
        let (name, start) = prefix.rsplit_once(':').ok_or_else(invalid)?;
        Ok(Self {
            name: name.into(),
            frame_start: start.parse().map_err(|_| invalid())?,
            frame_end: end.parse().map_err(|_| invalid())?,
        })
    }
}

/// A GLB and its sidecar, written together by the CLI and MCP exporter.
pub struct SkeletonExport {
    pub manifest_path: String,
    pub manifest: Json,
    pub byte_length: usize,
}

pub fn write_skeleton(
    rig: &RigDef,
    profile: &ExportProfile,
    actions: &[ActionRange],
    out: &str,
) -> Result<SkeletonExport, String> {
    write_skeleton_with_foot_plants(rig, profile, actions, &[], out)
}

/// Write a skeleton GLB and its sidecar manifest including optional `foot_plants`
/// contact timestamps for footstep SFX synchronization in Lampiao / Imaginai.
pub fn write_skeleton_with_foot_plants(
    rig: &RigDef,
    profile: &ExportProfile,
    actions: &[ActionRange],
    foot_plants: &[crate::kinematics::FootPlant],
    out: &str,
) -> Result<SkeletonExport, String> {
    let errors = rig.validate();
    if !errors.is_empty() {
        return Err(format!("rig invalid: {}", errors.join("; ")));
    }
    for action in actions {
        if action.name.trim().is_empty()
            || action.frame_start > action.frame_end
            || [action.frame_start, action.frame_end]
                .iter()
                .any(|v| v.unsigned_abs() >= 1u64 << 53)
        {
            return Err(format!(
                "invalid action range '{}': {}..{}",
                action.name, action.frame_start, action.frame_end
            ));
        }
    }
    let path = std::path::Path::new(out);
    let file = path
        .file_name()
        .and_then(|f| f.to_str())
        .ok_or("missing GLB file name")?;
    let manifest_path = if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
    {
        path.with_extension("manifest.json")
            .to_string_lossy()
            .into_owned()
    } else {
        format!("{out}.manifest.json")
    };
    let bones = derive_deform_bones(rig);
    if bones.is_empty() {
        return Err("skeleton export needs at least one deform bone".into());
    }
    let glb = encode_skeleton(rig, profile, &bones);
    let manifest = manifest_for_bones(rig, profile, actions, foot_plants, file, &bones);
    std::fs::write(path, &glb).map_err(|e| format!("cannot write '{out}': {e}"))?;
    std::fs::write(&manifest_path, crate::json::stringify(&manifest))
        .map_err(|e| format!("cannot write '{manifest_path}': {e}"))?;
    Ok(SkeletonExport {
        manifest_path,
        manifest,
        byte_length: glb.len(),
    })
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
    document_for_bones(rig, profile, buffer_length, &derive_deform_bones(rig))
}

fn document_for_bones(
    rig: &RigDef,
    profile: &ExportProfile,
    buffer_length: usize,
    bones: &[SkeletonBone],
) -> Json {
    let index_of: std::collections::HashMap<&str, usize> = bones
        .iter()
        .enumerate()
        .map(|(i, b)| (b.name.as_str(), i))
        .collect();

    let mut children = vec![Vec::new(); bones.len()];
    let mut world_quats: Vec<Quat> = Vec::with_capacity(bones.len());
    for (i, b) in bones.iter().enumerate() {
        if let Some(parent) = b.parent.as_deref() {
            children[index_of[parent]].push(Json::num(i as f64));
        }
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
                // glTF node translations live in the parent's local frame, so the
                // world-space head offset is rotated by the inverse parent rotation.
                let t = world_quats[pi]
                    .conjugate()
                    .to_mat4()
                    .mul_vec3(b.head - p.head);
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
        if !children[i].is_empty() {
            node_pairs.push((
                "children".to_string(),
                Json::Arr(std::mem::take(&mut children[i])),
            ));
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
    encode_skeleton(rig, profile, &derive_deform_bones(rig))
}

fn encode_skeleton(rig: &RigDef, profile: &ExportProfile, bones: &[SkeletonBone]) -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::with_capacity(bones.len() * 64);
    for b in bones {
        let world = bone_world_matrix(b.head, b.tail, 0.0);
        let ibm = world.inverse();
        for v in ibm.to_column_major_array() {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let json = document_for_bones(rig, profile, bin.len(), bones);
    let mut json_bytes = crate::json::stringify(&json).into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    // Each inverse bind matrix already occupies 64 aligned bytes.

    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out: Vec<u8> = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\x00");
    out.extend_from_slice(&bin);
    out
}

/// Ecosystem sidecar manifest (lampiao bridge):
/// profile, bone count, rest bounds, animation ranges, and optional `foot_plants`.
pub fn sidecar_manifest(
    rig: &RigDef,
    profile: &ExportProfile,
    actions: &[ActionRange],
    glb_file_name: &str,
) -> Json {
    sidecar_manifest_with_foot_plants(rig, profile, actions, &[], glb_file_name)
}

/// Sidecar manifest carrying exact `foot_plants` timestamps for SFX synchronization.
pub fn sidecar_manifest_with_foot_plants(
    rig: &RigDef,
    profile: &ExportProfile,
    actions: &[ActionRange],
    foot_plants: &[crate::kinematics::FootPlant],
    glb_file_name: &str,
) -> Json {
    manifest_for_bones(
        rig,
        profile,
        actions,
        foot_plants,
        glb_file_name,
        &derive_deform_bones(rig),
    )
}

fn manifest_for_bones(
    rig: &RigDef,
    profile: &ExportProfile,
    actions: &[ActionRange],
    foot_plants: &[crate::kinematics::FootPlant],
    glb_file_name: &str,
    bones: &[SkeletonBone],
) -> Json {
    let (min, max) = skeleton_bounds(bones);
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
            "foot_plants".to_string(),
            Json::Arr(
                foot_plants
                    .iter()
                    .map(crate::kinematics::FootPlant::to_json)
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

/// Export a planar 2D [`crate::skin::MorphRig`] together with a skinned 2D stickman/cutout mesh
/// to a self-contained glTF 2.0 `.glb` compatible with `lampiao_gltf`.
///
/// The mesh vertices are embedded into glTF Y-up space (`(u, v, 0)` where `v` is vertical)
/// with `POSITION` (`min`/`max`), `JOINTS_0` (`UNSIGNED_SHORT` VEC4), `WEIGHTS_0` (`FLOAT` VEC4),
/// triangle `indices`, and a single skin with inverse bind matrices in topological bone order.
pub fn morph_rig_glb(
    rig: &crate::skin::MorphRig,
    vertices_2d: &[[f32; 2]],
    triangles: &[[u32; 3]],
    weights: &[crate::skin::VertexWeights],
    profile: &ExportProfile,
) -> Result<Vec<u8>, String> {
    rig.validate()?;
    if vertices_2d.is_empty() {
        return Err("morph_rig_glb requires at least one vertex".into());
    }
    if triangles.is_empty() {
        return Err("morph_rig_glb requires at least one triangle".into());
    }
    if vertices_2d.len() != weights.len() {
        return Err(format!(
            "vertex count ({}) does not match weights count ({})",
            vertices_2d.len(),
            weights.len()
        ));
    }
    for (ti, tri) in triangles.iter().enumerate() {
        for &idx in tri {
            if idx as usize >= vertices_2d.len() {
                return Err(format!(
                    "triangles[{ti}] vertex index {idx} out of range (len {})",
                    vertices_2d.len()
                ));
            }
        }
    }

    let to_gltf_pos = |p: [f32; 2]| Vec3::new(p[0], p[1], 0.0);
    let bone_count = rig.bones.len();
    let idx_of: std::collections::HashMap<&str, u16> = rig
        .bones
        .iter()
        .enumerate()
        .map(|(i, b)| (b.name.as_str(), i as u16))
        .collect();

    // Build joint nodes in strict topological order (parent < i).
    let mut children = vec![Vec::new(); bone_count];
    let mut world_quats = Vec::with_capacity(bone_count);
    let mut world_heads = Vec::with_capacity(bone_count);
    for (i, b) in rig.bones.iter().enumerate() {
        if let Some(p) = b.parent {
            children[p].push(Json::num(i as f64));
        }
        let h = to_gltf_pos(b.rest_head);
        let t = to_gltf_pos(b.rest_tail);
        let (x, y, z) = bone_frame(h, t, Vec3::new(0.0, 0.0, 1.0));
        world_quats.push(frame_to_quat(x, y, z));
        world_heads.push(h);
    }

    let mut nodes: Vec<Json> = Vec::with_capacity(bone_count + 1);
    let mut scene_roots: Vec<Json> = Vec::new();
    for (i, b) in rig.bones.iter().enumerate() {
        let (translation, rotation) = match b.parent {
            Some(pi) => {
                let t = world_quats[pi]
                    .conjugate()
                    .to_mat4()
                    .mul_vec3(world_heads[i] - world_heads[pi]);
                let local_q = world_quats[pi].conjugate().mul(world_quats[i]).normalized();
                (t, local_q)
            }
            None => (world_heads[i], world_quats[i]),
        };
        let clean_name = rename_for_profile(profile, &b.name);
        let mut node_pairs = vec![
            ("name".to_string(), Json::s(&clean_name)),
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
        if !children[i].is_empty() {
            node_pairs.push((
                "children".to_string(),
                Json::Arr(std::mem::take(&mut children[i])),
            ));
        }
        if b.parent.is_none() {
            scene_roots.push(Json::num(i as f64));
        }
        nodes.push(Json::obj(node_pairs));
    }

    // Skinned mesh node sits at scene root with skin 0.
    let mesh_node_idx = bone_count;
    nodes.push(Json::obj(vec![
        ("name".to_string(), Json::s(&format!("{}_mesh", rig.name))),
        ("mesh".to_string(), Json::num(0.0)),
        ("skin".to_string(), Json::num(0.0)),
    ]));
    scene_roots.push(Json::num(mesh_node_idx as f64));

    // Pack binary buffer views (all 4-byte aligned):
    // 0: inverseBindMatrices (MAT4 f32 * bone_count)
    // 1: POSITION (VEC3 f32 * v_count)
    // 2: JOINTS_0 (VEC4 u16 * v_count)
    // 3: WEIGHTS_0 (VEC4 f32 * v_count)
    // 4: indices (SCALAR u32 * tri_count * 3)
    let mut bin: Vec<u8> = Vec::new();

    // View 0: IBMs
    let ibm_off = bin.len();
    for (i, b) in rig.bones.iter().enumerate() {
        let h = world_heads[i];
        let t = to_gltf_pos(b.rest_tail);
        let (x, y, z) = bone_frame(h, t, Vec3::new(0.0, 0.0, 1.0));
        let world = crate::mathx::Mat4::from_rows([
            [x.x, y.x, z.x, h.x],
            [x.y, y.y, z.y, h.y],
            [x.z, y.z, z.z, h.z],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        let ibm = world.inverse();
        for v in ibm.to_column_major_array() {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let ibm_len = bin.len() - ibm_off;

    // View 1: POSITION
    let pos_off = bin.len();
    let mut pos_min = [f32::INFINITY; 3];
    let mut pos_max = [f32::NEG_INFINITY; 3];
    for (vi, &[x, y]) in vertices_2d.iter().enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(format!("vertices[{vi}] must be finite"));
        }
        let p = [x, y, 0.0f32];
        for d in 0..3 {
            pos_min[d] = pos_min[d].min(p[d]);
            pos_max[d] = pos_max[d].max(p[d]);
            bin.extend_from_slice(&p[d].to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_off;

    // View 2 & 3: JOINTS_0 and WEIGHTS_0
    let mut joints_bytes: Vec<u8> = Vec::with_capacity(vertices_2d.len() * 8);
    let mut weights_bytes: Vec<u8> = Vec::with_capacity(vertices_2d.len() * 16);
    for (vi, vw) in weights.iter().enumerate() {
        let limited = crate::skin::limit_total(vw, 4);
        let mut j4 = [0u16; 4];
        let mut w4 = [0.0f32; 4];
        for (slot, (bname, w)) in limited.iter().take(4).enumerate() {
            let &ji = idx_of
                .get(bname.as_str())
                .ok_or_else(|| format!("vertex {vi} weight references unknown bone '{bname}'"))?;
            j4[slot] = ji;
            w4[slot] = *w;
        }
        if w4.iter().sum::<f32>() <= 0.0 {
            w4[0] = 1.0;
        }
        for j in j4 {
            joints_bytes.extend_from_slice(&j.to_le_bytes());
        }
        for w in w4 {
            weights_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }
    let joints_off = bin.len();
    bin.extend_from_slice(&joints_bytes);
    let joints_len = joints_bytes.len();
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let weights_off = bin.len();
    bin.extend_from_slice(&weights_bytes);
    let weights_len = weights_bytes.len();

    // View 4: indices
    let idx_off = bin.len();
    for tri in triangles {
        for &idx in tri {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
    }
    let idx_len = bin.len() - idx_off;
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let joints_arr: Vec<Json> = (0..bone_count).map(|i| Json::num(i as f64)).collect();
    let skeleton_root = scene_roots.first().cloned().unwrap_or(Json::num(0.0));
    let v_count = vertices_2d.len() as f64;
    let i_count = (triangles.len() * 3) as f64;

    let doc = Json::obj(vec![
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
                        ("arpc_preset".to_string(), Json::s("stickman_2d")),
                        ("arpc_rig_name".to_string(), Json::s(&rig.name)),
                        ("arpc_planar".to_string(), Json::s(rig.plane.as_str())),
                    ]),
                ),
            ]),
        ),
        ("scene".to_string(), Json::num(0.0)),
        (
            "scenes".to_string(),
            Json::Arr(vec![Json::obj(vec![
                ("nodes".to_string(), Json::Arr(scene_roots)),
                ("name".to_string(), Json::s(&rig.name)),
            ])]),
        ),
        ("nodes".to_string(), Json::Arr(nodes)),
        (
            "meshes".to_string(),
            Json::Arr(vec![Json::obj(vec![
                ("name".to_string(), Json::s(&format!("{}_mesh", rig.name))),
                (
                    "primitives".to_string(),
                    Json::Arr(vec![Json::obj(vec![
                        (
                            "attributes".to_string(),
                            Json::obj(vec![
                                ("POSITION".to_string(), Json::num(1.0)),
                                ("JOINTS_0".to_string(), Json::num(2.0)),
                                ("WEIGHTS_0".to_string(), Json::num(3.0)),
                            ]),
                        ),
                        ("indices".to_string(), Json::num(4.0)),
                    ])]),
                ),
            ])]),
        ),
        (
            "skins".to_string(),
            Json::Arr(vec![Json::obj(vec![
                ("name".to_string(), Json::s(&rig.name)),
                ("joints".to_string(), Json::Arr(joints_arr)),
                ("skeleton".to_string(), skeleton_root),
                ("inverseBindMatrices".to_string(), Json::num(0.0)),
            ])]),
        ),
        (
            "accessors".to_string(),
            Json::Arr(vec![
                Json::obj(vec![
                    ("bufferView".to_string(), Json::num(0.0)),
                    ("componentType".to_string(), Json::num(5126.0)),
                    ("count".to_string(), Json::num(bone_count as f64)),
                    ("type".to_string(), Json::s("MAT4")),
                ]),
                Json::obj(vec![
                    ("bufferView".to_string(), Json::num(1.0)),
                    ("componentType".to_string(), Json::num(5126.0)),
                    ("count".to_string(), Json::num(v_count)),
                    ("type".to_string(), Json::s("VEC3")),
                    (
                        "min".to_string(),
                        Json::Arr(pos_min.iter().map(|&x| Json::num(x as f64)).collect()),
                    ),
                    (
                        "max".to_string(),
                        Json::Arr(pos_max.iter().map(|&x| Json::num(x as f64)).collect()),
                    ),
                ]),
                Json::obj(vec![
                    ("bufferView".to_string(), Json::num(2.0)),
                    ("componentType".to_string(), Json::num(5123.0)),
                    ("count".to_string(), Json::num(v_count)),
                    ("type".to_string(), Json::s("VEC4")),
                ]),
                Json::obj(vec![
                    ("bufferView".to_string(), Json::num(3.0)),
                    ("componentType".to_string(), Json::num(5126.0)),
                    ("count".to_string(), Json::num(v_count)),
                    ("type".to_string(), Json::s("VEC4")),
                ]),
                Json::obj(vec![
                    ("bufferView".to_string(), Json::num(4.0)),
                    ("componentType".to_string(), Json::num(5125.0)),
                    ("count".to_string(), Json::num(i_count)),
                    ("type".to_string(), Json::s("SCALAR")),
                ]),
            ]),
        ),
        (
            "bufferViews".to_string(),
            Json::Arr(vec![
                Json::obj(vec![
                    ("buffer".to_string(), Json::num(0.0)),
                    ("byteOffset".to_string(), Json::num(ibm_off as f64)),
                    ("byteLength".to_string(), Json::num(ibm_len as f64)),
                ]),
                Json::obj(vec![
                    ("buffer".to_string(), Json::num(0.0)),
                    ("byteOffset".to_string(), Json::num(pos_off as f64)),
                    ("byteLength".to_string(), Json::num(pos_len as f64)),
                ]),
                Json::obj(vec![
                    ("buffer".to_string(), Json::num(0.0)),
                    ("byteOffset".to_string(), Json::num(joints_off as f64)),
                    ("byteLength".to_string(), Json::num(joints_len as f64)),
                ]),
                Json::obj(vec![
                    ("buffer".to_string(), Json::num(0.0)),
                    ("byteOffset".to_string(), Json::num(weights_off as f64)),
                    ("byteLength".to_string(), Json::num(weights_len as f64)),
                ]),
                Json::obj(vec![
                    ("buffer".to_string(), Json::num(0.0)),
                    ("byteOffset".to_string(), Json::num(idx_off as f64)),
                    ("byteLength".to_string(), Json::num(idx_len as f64)),
                ]),
            ]),
        ),
        (
            "buffers".to_string(),
            Json::Arr(vec![Json::obj(vec![(
                "byteLength".to_string(),
                Json::num(bin.len() as f64),
            )])]),
        ),
    ]);

    let mut json_bytes = crate::json::stringify(&doc).into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out: Vec<u8> = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\x00");
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Structural validation report for a GLB 2.0 binary.
#[derive(Debug, Clone)]
pub struct GlbValidationReport {
    pub valid: bool,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub byte_length: usize,
    pub node_count: usize,
    pub skin_count: usize,
    pub mesh_count: usize,
    pub animation_count: usize,
    pub profile: Option<String>,
    pub joint_names: Vec<String>,
}

impl GlbValidationReport {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("valid".into(), Json::Bool(self.valid)),
            (
                "errors".into(),
                Json::Arr(self.errors.iter().map(|s| Json::s(s)).collect()),
            ),
            (
                "warnings".into(),
                Json::Arr(self.warnings.iter().map(|s| Json::s(s)).collect()),
            ),
            ("byte_length".into(), Json::num(self.byte_length as f64)),
            ("node_count".into(), Json::num(self.node_count as f64)),
            ("skin_count".into(), Json::num(self.skin_count as f64)),
            ("mesh_count".into(), Json::num(self.mesh_count as f64)),
            (
                "animation_count".into(),
                Json::num(self.animation_count as f64),
            ),
            (
                "profile".into(),
                match &self.profile {
                    Some(p) => Json::s(p),
                    None => Json::Null,
                },
            ),
            (
                "joint_names".into(),
                Json::Arr(self.joint_names.iter().map(|s| Json::s(s)).collect()),
            ),
        ])
    }
}

/// Size in bytes of one accessor component, or `None` for an unknown `componentType`.
fn component_size(component_type: usize) -> Option<usize> {
    match component_type {
        5120 | 5121 => Some(1),
        5122 | 5123 => Some(2),
        5125 | 5126 => Some(4),
        _ => None,
    }
}

/// Components per element of an accessor `type`, or `None` when unknown.
fn type_components(ty: &str) -> Option<usize> {
    match ty {
        "SCALAR" => Some(1),
        "VEC2" => Some(2),
        "VEC3" => Some(3),
        "VEC4" | "MAT2" => Some(4),
        "MAT3" => Some(9),
        "MAT4" => Some(16),
        _ => None,
    }
}

/// Check that every bufferView of buffer 0 fits in the BIN chunk and every accessor fits in its bufferView.
/// Matrix column padding is ignored, so the element size is a lower bound and no valid file is rejected.
/// All arithmetic is checked: a corrupt `count` or offset is reported, never allocated or overflowed.
fn buffer_bounds_errors(doc: &Json, bin_len: Option<usize>) -> Vec<String> {
    let idx = |v: Option<&Json>| {
        v.and_then(Json::as_f64)
            .filter(|f| *f >= 0.0 && f.fract() == 0.0 && *f <= usize::MAX as f64)
            .map(|f| f as usize)
    };
    let list = |key: &str| {
        doc.get(key)
            .and_then(Json::as_arr)
            .map_or(&[][..], Vec::as_slice)
    };
    let views = list("bufferViews");
    let mut errors = Vec::new();
    for (vi, view) in views.iter().enumerate() {
        let (Some(len), Some(bin)) = (idx(view.get("byteLength")), bin_len) else {
            continue;
        };
        if idx(view.get("buffer")) != Some(0) {
            continue;
        }
        let end = idx(view.get("byteOffset")).unwrap_or(0).checked_add(len);
        if end.is_none_or(|e| e > bin) {
            errors.push(format!("bufferView {vi} extends past the BIN chunk"));
        }
    }
    for (ai, acc) in list("accessors").iter().enumerate() {
        let Some(view) = idx(acc.get("bufferView")).and_then(|v| views.get(v)) else {
            continue;
        };
        let (Some(count), Some(view_len)) = (idx(acc.get("count")), idx(view.get("byteLength")))
        else {
            continue;
        };
        let elem = idx(acc.get("componentType"))
            .and_then(component_size)
            .zip(
                acc.get("type")
                    .and_then(Json::as_str)
                    .and_then(type_components),
            )
            .map(|(size, comps)| size * comps);
        let Some(elem) = elem else {
            errors.push(format!(
                "accessor {ai} has an unknown componentType or type"
            ));
            continue;
        };
        let stride = idx(view.get("byteStride")).unwrap_or(elem).max(elem);
        let span = match count.checked_sub(1) {
            None => Some(0),
            Some(k) => k
                .checked_mul(stride)
                .and_then(|b| b.checked_add(idx(acc.get("byteOffset")).unwrap_or(0)))
                .and_then(|b| b.checked_add(elem)),
        };
        if span.is_none_or(|s| s > view_len) {
            errors.push(format!(
                "accessor {ai} (count {count}) extends past its bufferView"
            ));
        }
    }
    errors
}

/// Validation strictness for [`validate_glb_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlbValidationMode {
    Standard,
    StrictLampiao,
}

/// Structurally validate a GLB 2.0 binary in pure Rust (header, chunks, JSON,
/// skins, leaked control/ref bones, and optional strict lampiao LINEAR/STEP check).
pub fn validate_glb_bytes(data: &[u8], mode: GlbValidationMode) -> GlbValidationReport {
    let mut report = GlbValidationReport {
        valid: false,
        errors: Vec::new(),
        warnings: Vec::new(),
        byte_length: data.len(),
        node_count: 0,
        skin_count: 0,
        mesh_count: 0,
        animation_count: 0,
        profile: None,
        joint_names: Vec::new(),
    };
    if data.len() < 20 {
        report.errors.push(format!(
            "file too small for GLB header ({} bytes)",
            data.len()
        ));
        return report;
    }
    if &data[0..4] != b"glTF" {
        report
            .errors
            .push("invalid GLB magic (expected 'glTF')".into());
        return report;
    }
    let version = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    if version != 2 {
        report
            .errors
            .push(format!("unsupported GLB version {version} (expected 2)"));
    }
    let declared_len = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
    if declared_len != data.len() {
        report.errors.push(format!(
            "GLB header length {declared_len} does not match actual size {}",
            data.len()
        ));
    }
    let json_len = u32::from_le_bytes([data[12], data[13], data[14], data[15]]) as usize;
    if &data[16..20] != b"JSON" {
        report.errors.push("first chunk is not 'JSON'".into());
        return report;
    }
    if 20 + json_len > data.len() {
        report.errors.push("JSON chunk extends past EOF".into());
        return report;
    }
    let json_text = match std::str::from_utf8(&data[20..20 + json_len]) {
        Ok(s) => s,
        Err(e) => {
            report.errors.push(format!("JSON chunk is not UTF-8: {e}"));
            return report;
        }
    };
    let doc = match crate::json::parse(json_text) {
        Ok(v) => v,
        Err(e) => {
            report.errors.push(format!("JSON chunk parse error: {e}"));
            return report;
        }
    };
    // Optional BIN chunk verification.
    let bin_off = 20 + json_len;
    let mut bin_chunk_len = None;
    if bin_off + 8 <= data.len() {
        let bin_len = u32::from_le_bytes([
            data[bin_off],
            data[bin_off + 1],
            data[bin_off + 2],
            data[bin_off + 3],
        ]) as usize;
        if &data[bin_off + 4..bin_off + 8] != b"BIN\x00" {
            report.warnings.push("second chunk is not 'BIN\\0'".into());
        } else if bin_off + 8 + bin_len > data.len() {
            report.errors.push("BIN chunk extends past EOF".into());
        } else {
            bin_chunk_len = Some(bin_len);
        }
    }
    report
        .errors
        .extend(buffer_bounds_errors(&doc, bin_chunk_len));

    let asset_ver = doc
        .get("asset")
        .and_then(|a| a.get("version"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if asset_ver != "2.0" {
        report
            .errors
            .push(format!("asset.version must be '2.0', got '{asset_ver}'"));
    }
    report.profile = doc
        .get("asset")
        .and_then(|a| a.get("extras"))
        .and_then(|e| e.get("arpc_profile"))
        .and_then(|p| p.as_str())
        .map(ToString::to_string);

    let nodes = doc.get("nodes").and_then(|x| x.as_arr());
    if let Some(arr) = nodes {
        report.node_count = arr.len();
        for n in arr {
            if let Some(name) = n.get("name").and_then(|x| x.as_str()) {
                if (name.starts_with("c_") && !name.starts_with("cc_"))
                    || name.ends_with("_ref")
                    || name.contains("_ref.")
                    || name.starts_with("mch_")
                {
                    report.errors.push(format!(
                        "non-deform bone leaked into exported GLB: '{name}'"
                    ));
                }
            }
        }
    }
    if let Some(skins) = doc.get("skins").and_then(|x| x.as_arr()) {
        report.skin_count = skins.len();
        if let Some(first) = skins.first() {
            if let Some(joints) = first.get("joints").and_then(|x| x.as_arr()) {
                if let Some(node_arr) = nodes {
                    for j in joints {
                        if let Some(idx) = j.as_f64().map(|f| f as usize) {
                            if let Some(name) = node_arr
                                .get(idx)
                                .and_then(|n| n.get("name"))
                                .and_then(|s| s.as_str())
                            {
                                report.joint_names.push(name.to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(meshes) = doc.get("meshes").and_then(|x| x.as_arr()) {
        report.mesh_count = meshes.len();
    }
    if let Some(anims) = doc.get("animations").and_then(|x| x.as_arr()) {
        report.animation_count = anims.len();
        if mode == GlbValidationMode::StrictLampiao {
            for (ai, anim) in anims.iter().enumerate() {
                if let Some(samplers) = anim.get("samplers").and_then(|x| x.as_arr()) {
                    for (si, s) in samplers.iter().enumerate() {
                        let interp = s
                            .get("interpolation")
                            .and_then(|x| x.as_str())
                            .unwrap_or("LINEAR");
                        // STEP is the held ("on twos") look of `step-clips`; lampiao reads it as such
                        if interp != "LINEAR" && interp != "STEP" {
                            report.errors.push(format!(
                                "lampiao requires LINEAR or STEP animation interpolation (animation[{ai}].sampler[{si}] is '{interp}')"
                            ));
                        }
                    }
                }
            }
        }
    }

    report.valid = report.errors.is_empty();
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export_profiles;
    use crate::presets;

    #[test]
    fn glb_header_and_chunks() {
        let rig = presets::human("character1");
        let glb = skeleton_glb(&rig, &export_profiles::lampiao_gltf());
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
    fn node_hierarchy_reproduces_bone_heads_and_bind_pose() {
        use crate::mathx::{Mat4, Quat, Vec3};
        let rig = presets::human("c");
        let glb = skeleton_glb(&rig, &export_profiles::lampiao_gltf());
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let parsed = crate::json::parse(&String::from_utf8_lossy(&glb[20..20 + json_len])).unwrap();
        let nodes = parsed.get("nodes").and_then(|x| x.as_arr()).unwrap();
        let nums = |n: &crate::json::Json, key: &str| -> Vec<f32> {
            n.get(key)
                .and_then(|x| x.as_arr())
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        };
        let mut parent = vec![None; nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            if let Some(children) = n.get("children").and_then(|x| x.as_arr()) {
                for c in children {
                    parent[c.as_f64().unwrap() as usize] = Some(i);
                }
            }
        }
        let local: Vec<Mat4> = nodes
            .iter()
            .map(|n| {
                let t = nums(n, "translation");
                let r = nums(n, "rotation");
                let q = Quat {
                    x: r[0],
                    y: r[1],
                    z: r[2],
                    w: r[3],
                };
                Mat4::translation(Vec3::new(t[0], t[1], t[2])).mul(q.to_mat4())
            })
            .collect();
        fn global(i: usize, parent: &[Option<usize>], local: &[Mat4]) -> Mat4 {
            match parent[i] {
                Some(p) => global(p, parent, local).mul(local[i]),
                None => local[i],
            }
        }
        let bin_start = 20 + json_len + 8;
        let deform = derive_deform_bones(&rig);
        for (i, b) in deform.iter().enumerate() {
            let g = global(i, &parent, &local);
            let head = g.mul_point(Vec3::new(0.0, 0.0, 0.0));
            assert!(
                (head - b.head).length() < 1e-4,
                "{}: FK head {:?} != bone head {:?}",
                b.name,
                head,
                b.head
            );
            let off = bin_start + i * 64;
            let ibm: Vec<f32> = (0..16)
                .map(|k| f32::from_le_bytes(glb[off + k * 4..off + k * 4 + 4].try_into().unwrap()))
                .collect();
            let mut rows = [[0.0f32; 4]; 4];
            for (c, col) in ibm.chunks(4).enumerate() {
                for (r, v) in col.iter().enumerate() {
                    rows[r][c] = *v;
                }
            }
            let id = g.mul(Mat4::from_rows(rows));
            let p = id.mul_point(Vec3::new(0.3, -0.2, 0.5));
            assert!(
                (p - Vec3::new(0.3, -0.2, 0.5)).length() < 1e-3,
                "{}: node global x inverse bind matrix is not identity",
                b.name
            );
        }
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

    #[test]
    fn validate_glb_bytes_accepts_valid_and_rejects_corrupt() {
        let rig = presets::human("hero");
        let glb = skeleton_glb(&rig, &export_profiles::lampiao_gltf());
        let ok = validate_glb_bytes(&glb, GlbValidationMode::StrictLampiao);
        assert!(ok.valid, "errors: {:?}", ok.errors);
        assert_eq!(ok.profile.as_deref(), Some("lampiao_gltf"));
        assert!(ok.node_count > 30);
        assert_eq!(ok.skin_count, 1);

        // An accessor whose count runs past its bufferView is reported, without allocating it.
        let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
        let text = String::from_utf8_lossy(&glb[20..20 + json_len]).into_owned();
        // First digit of the first accessor count (the serializer may put spaces after the colon).
        let at = text
            .find("\"count\":")
            .and_then(|i| text[i..].find(|c: char| c.is_ascii_digit()).map(|d| i + d));
        let corrupt_text = at.map(|i| {
            let end = i + text[i..].find(|c: char| !c.is_ascii_digit()).unwrap_or(0);
            format!("{}1000000000000000{}", &text[..i], &text[end..])
        });
        let corrupt_text =
            corrupt_text.unwrap_or_else(|| unreachable!("skeleton GLB has an accessor"));
        let mut j = corrupt_text.into_bytes();
        while !j.len().is_multiple_of(4) {
            j.push(b' ');
        }
        let bin = &glb[20 + json_len..];
        let mut corrupt = Vec::new();
        corrupt.extend_from_slice(&glb[0..8]);
        corrupt.extend_from_slice(&((20 + j.len() + bin.len()) as u32).to_le_bytes());
        corrupt.extend_from_slice(&(j.len() as u32).to_le_bytes());
        corrupt.extend_from_slice(b"JSON");
        corrupt.extend_from_slice(&j);
        corrupt.extend_from_slice(bin);
        let report = validate_glb_bytes(&corrupt, GlbValidationMode::Standard);
        assert!(!report.valid);
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("extends past its bufferView")),
            "{:?}",
            report.errors
        );
        let bad = validate_glb_bytes(b"not a glb", GlbValidationMode::Standard);
        assert!(!bad.valid);
        assert!(!bad.errors.is_empty());
    }

    #[test]
    fn manifest_includes_foot_plants_for_sfx_sync() {
        let rig = presets::human("walker");
        let cycle = crate::kinematics::generate_procedural_cycle(
            &rig,
            &crate::kinematics::CycleConfig::default(),
        )
        .unwrap();
        assert!(!cycle.foot_plants.is_empty());
        let m = sidecar_manifest_with_foot_plants(
            &rig,
            &export_profiles::lampiao_gltf(),
            &[ActionRange {
                name: "Walk".into(),
                frame_start: 0,
                frame_end: 60,
            }],
            &cycle.foot_plants,
            "walker.glb",
        );
        let fp = m.get("foot_plants").and_then(Json::as_arr).unwrap();
        assert_eq!(fp.len(), cycle.foot_plants.len());
        let back = crate::kinematics::FootPlant::from_json(&fp[0]).unwrap();
        assert_eq!(back, cycle.foot_plants[0]);
    }

    #[test]
    fn morph_rig_glb_exports_valid_lampiao_skinned_cutout() {
        let rig_def = presets::stickman_2d("stick_hero");
        let morph =
            crate::skin::MorphRig::from_rig_def(&rig_def, crate::skin::PlanarPlane::Xz, 0.25)
                .unwrap();
        let verts = vec![
            [-0.2, 0.0],
            [0.2, 0.0],
            [0.2, 1.78],
            [-0.2, 1.78],
        ];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        let weights = morph.bind_2d_lbs(&verts, 4).unwrap();
        let glb = morph_rig_glb(
            &morph,
            &verts,
            &tris,
            &weights,
            &export_profiles::lampiao_gltf(),
        )
        .unwrap();
        let report = validate_glb_bytes(&glb, GlbValidationMode::StrictLampiao);
        assert!(report.valid, "errors: {:?}", report.errors);
        assert_eq!(report.profile.as_deref(), Some("lampiao_gltf"));
        assert_eq!(report.mesh_count, 1);
        assert_eq!(report.skin_count, 1);
        assert_eq!(report.joint_names.len(), 14);
    }
}
