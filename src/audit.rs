// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Pure-Rust Rig Perfection Auditor (`arp-clone audit` & MCP `audit_rig`).
//!
//! Runs quantitative quality gates on a `RigDef` (and optional skinned weights)
//! before export: schema/hierarchy integrity, bone-roll finiteness, `.l`/`.r`
//! symmetry error, deform/control collision check, and multi-engine GLB export
//! validation across all built-in profiles.

use crate::export_profiles;
use crate::gltf::{skeleton_glb, validate_glb_bytes, GlbValidationMode};
use crate::json::Json;
use crate::mathx::{mirror_point, roll_from_direction, Vec3};
use crate::naming::mirror_name;
use crate::rigdef::RigDef;
use crate::skeleton::{derive_control_bones, derive_deform_bones};
use crate::skin::{sum_weights, VertexWeights};
use crate::skin_metrics::{
    active_support, bone_containment, default_test_poses, deformation_stretch, skeleton_chamfer,
    triangle_edges, voxelize_solid, MetricBone, MetricMesh, MetricThresholds, ACTIVE_WEIGHT,
};
use std::collections::HashSet;

/// Left/right count balance for a paired anatomical region (arms, hands, legs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartSymmetry {
    pub pair: String,
    pub left_count: usize,
    pub right_count: usize,
    pub symmetric: bool,
}

/// Per-part anatomical coverage breakdown, L/R symmetry per part, canonical ordering,
/// and detected secondary spring chains.
#[derive(Debug, Clone)]
pub struct PartCoverageReport {
    pub total_bones: usize,
    pub counts_by_part: std::collections::BTreeMap<String, usize>,
    pub bones_by_part: std::collections::BTreeMap<String, Vec<String>>,
    pub symmetry: Vec<PartSymmetry>,
    pub all_parts_symmetric: bool,
    pub canonical_order: Vec<String>,
    pub spring_chains: Vec<crate::spring::DetectedSpringChain>,
}

impl PartCoverageReport {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("total_bones".into(), Json::num(self.total_bones as f64)),
            (
                "counts_by_part".into(),
                Json::obj(
                    self.counts_by_part
                        .iter()
                        .map(|(k, &v)| (k.clone(), Json::num(v as f64)))
                        .collect(),
                ),
            ),
            (
                "bones_by_part".into(),
                Json::obj(
                    self.bones_by_part
                        .iter()
                        .map(|(k, list)| {
                            (
                                k.clone(),
                                Json::Arr(list.iter().map(|s| Json::s(s)).collect()),
                            )
                        })
                        .collect(),
                ),
            ),
            (
                "symmetry".into(),
                Json::Arr(
                    self.symmetry
                        .iter()
                        .map(|s| {
                            Json::obj(vec![
                                ("pair".into(), Json::s(&s.pair)),
                                ("left_count".into(), Json::num(s.left_count as f64)),
                                ("right_count".into(), Json::num(s.right_count as f64)),
                                ("symmetric".into(), Json::Bool(s.symmetric)),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "all_parts_symmetric".into(),
                Json::Bool(self.all_parts_symmetric),
            ),
            (
                "canonical_order".into(),
                Json::Arr(self.canonical_order.iter().map(|s| Json::s(s)).collect()),
            ),
            (
                "spring_chain_count".into(),
                Json::num(self.spring_chains.len() as f64),
            ),
            (
                "spring_chains".into(),
                Json::Arr(
                    self.spring_chains
                        .iter()
                        .map(crate::spring::DetectedSpringChain::to_json)
                        .collect(),
                ),
            ),
        ])
    }
}

/// Compute anatomical part coverage, per-part L/R symmetry, canonical ordering, and
/// detected secondary spring chains for any bone list.
pub fn audit_part_coverage(bones: &[crate::spring::SpringBoneInput]) -> PartCoverageReport {
    use crate::naming::{canonical_part_order_with_parents, part_coverage, AnatomicalPart};
    let names: Vec<String> = bones.iter().map(|b| b.name.clone()).collect();
    let grouped = part_coverage(&names);
    let mut counts_by_part = std::collections::BTreeMap::new();
    let mut bones_by_part = std::collections::BTreeMap::new();
    for part in AnatomicalPart::ALL {
        let list = grouped.get(&part).cloned().unwrap_or_default();
        counts_by_part.insert(part.as_str().to_string(), list.len());
        if !list.is_empty() {
            bones_by_part.insert(part.as_str().to_string(), list);
        }
    }
    let count_of = |part: AnatomicalPart| grouped.get(&part).map_or(0, Vec::len);
    let symmetry = [
        ("arm", AnatomicalPart::LeftArm, AnatomicalPart::RightArm),
        ("hand", AnatomicalPart::LeftHand, AnatomicalPart::RightHand),
        ("leg", AnatomicalPart::LeftLeg, AnatomicalPart::RightLeg),
    ]
    .into_iter()
    .map(|(pair, l, r)| {
        let lc = count_of(l);
        let rc = count_of(r);
        PartSymmetry {
            pair: pair.to_string(),
            left_count: lc,
            right_count: rc,
            symmetric: lc == rc,
        }
    })
    .collect::<Vec<_>>();
    let all_parts_symmetric = symmetry.iter().all(|s| s.symmetric);
    let pairs: Vec<(String, Option<String>)> = bones
        .iter()
        .map(|b| (b.name.clone(), b.parent.clone()))
        .collect();
    let canonical_order = canonical_part_order_with_parents(&pairs);
    let spring_chains = crate::spring::detect_secondary_spring_chains(bones);
    PartCoverageReport {
        total_bones: bones.len(),
        counts_by_part,
        bones_by_part,
        symmetry,
        all_parts_symmetric,
        canonical_order,
        spring_chains,
    }
}

/// Convenience helper: run [`audit_part_coverage`] on a `RigDef`'s derived deform bones.
pub fn audit_rig_parts(rig: &RigDef) -> PartCoverageReport {
    let inputs: Vec<crate::spring::SpringBoneInput> = derive_deform_bones(rig)
        .into_iter()
        .map(|b| crate::spring::SpringBoneInput {
            name: b.name,
            parent: b.parent,
        })
        .collect();
    audit_part_coverage(&inputs)
}

/// JSON adapter for CLI `classify-parts` and MCP `classify_rig_parts`.
pub fn classify_parts_json(args: &Json) -> Result<Json, String> {
    let inputs = crate::spring::parse_spring_bone_inputs(args)?;
    Ok(audit_part_coverage(&inputs).to_json())
}

#[derive(Debug, Clone)]
pub struct AuditGate {
    pub id: String,
    pub pass: bool,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct AuditReport {
    pub score: u32,
    pub passed: usize,
    pub total: usize,
    pub gates: Vec<AuditGate>,
    pub recommendations: Vec<String>,
    pub part_coverage: PartCoverageReport,
}

impl AuditReport {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("score".into(), Json::num(self.score as f64)),
            ("passed".into(), Json::num(self.passed as f64)),
            ("total".into(), Json::num(self.total as f64)),
            (
                "gates".into(),
                Json::Arr(
                    self.gates
                        .iter()
                        .map(|g| {
                            Json::obj(vec![
                                ("id".into(), Json::s(&g.id)),
                                ("pass".into(), Json::Bool(g.pass)),
                                ("detail".into(), Json::s(&g.detail)),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "recommendations".into(),
                Json::Arr(self.recommendations.iter().map(|s| Json::s(s)).collect()),
            ),
            ("part_coverage".into(), self.part_coverage.to_json()),
        ])
    }
}

/// Optional evidence for the SkinTokens-style gates G7..G10.
#[derive(Debug, Clone, Default)]
pub struct AuditInputs<'a> {
    /// Per-vertex weights keyed by deform bone name (enables G6, G7).
    pub weights: Option<&'a [VertexWeights]>,
    /// Bound mesh in rig space (enables G8; with weights, G9).
    pub mesh: Option<&'a MetricMesh>,
    /// Reference rig for skeleton Chamfer distances (enables G10).
    pub reference: Option<&'a RigDef>,
    pub thresholds: MetricThresholds,
}

/// Deform bones of a rig as metric segments.
pub fn metric_bones(rig: &RigDef) -> Vec<MetricBone> {
    derive_deform_bones(rig)
        .into_iter()
        .filter(|b| b.use_deform)
        .map(|b| MetricBone {
            name: b.name,
            parent: b.parent,
            head: b.head,
            tail: b.tail,
        })
        .collect()
}

/// Audit a `RigDef` (and optional per-vertex weights) against production quality gates.
pub fn audit_rig(rig: &RigDef, weights: Option<&[VertexWeights]>) -> AuditReport {
    audit_rig_with(
        rig,
        &AuditInputs {
            weights,
            ..AuditInputs::default()
        },
    )
}

/// Full audit: G1..G6 plus the evidence-dependent gates G7..G10.
pub fn audit_rig_with(rig: &RigDef, inputs: &AuditInputs) -> AuditReport {
    let weights = inputs.weights;
    let mut gates = Vec::new();
    let mut recs = Vec::new();

    // G1: RigDef schema, bone lengths, and parent hierarchy
    let val_errors = rig.validate();
    let g1 = val_errors.is_empty();
    if !g1 {
        recs.push(format!(
            "Fix RigDef validation errors: {}",
            val_errors.join("; ")
        ));
    }
    gates.push(AuditGate {
        id: "G1_rigdef_integrity".into(),
        pass: g1,
        detail: if g1 {
            format!("valid ({} ref bones)", rig.bones.len())
        } else {
            val_errors.join("; ")
        },
    });

    // G2: Deform/Control derivation & zero name collisions
    let deform = derive_deform_bones(rig);
    let controls = derive_control_bones(rig, &deform);
    let def_set: HashSet<&str> = deform.iter().map(|b| b.name.as_str()).collect();
    let collisions: Vec<&str> = controls
        .iter()
        .filter(|c| def_set.contains(c.name.as_str()))
        .map(|c| c.name.as_str())
        .collect();
    let g2 = !deform.is_empty() && collisions.is_empty();
    if !g2 {
        recs.push(format!(
            "Resolve deform/control bone collisions: {collisions:?}"
        ));
    }
    gates.push(AuditGate {
        id: "G2_skeleton_derivation".into(),
        pass: g2,
        detail: format!(
            "{} deform bones, {} controls, {} collisions",
            deform.len(),
            controls.len(),
            collisions.len()
        ),
    });

    // G3: Finite bone rolls
    let mut bad_rolls = 0usize;
    for b in &deform {
        let r = roll_from_direction(b.head, b.tail, Vec3::new(0.0, -1.0, 0.0));
        if !r.is_finite() {
            bad_rolls += 1;
        }
    }
    let g3 = bad_rolls == 0;
    gates.push(AuditGate {
        id: "G3_finite_rolls".into(),
        pass: g3,
        detail: format!("{bad_rolls} non-finite deform bone rolls"),
    });

    // G4: Left/Right symmetry report (informational pass if symmetric or single-sided)
    let mut max_sym_err = 0.0f32;
    let mut pairs = 0usize;
    for b in &rig.bones {
        if b.name.ends_with(".l") {
            let rname = mirror_name(&b.name);
            if let Some(rb) = rig.bone(&rname) {
                pairs += 1;
                let mh = mirror_point(b.head);
                let mt = mirror_point(b.tail);
                max_sym_err = max_sym_err
                    .max((mh - rb.head).length())
                    .max((mt - rb.tail).length());
            }
        }
    }
    let g4 = max_sym_err < 0.05 || pairs == 0;
    if !g4 {
        recs.push(format!(
            "Asymmetric rig detected (max L/R mirror delta = {max_sym_err:.3}m); run `normalize-pose` before retargeting."
        ));
    }
    gates.push(AuditGate {
        id: "G4_lr_symmetry".into(),
        pass: g4,
        detail: format!("{pairs} L/R pairs, max mirror error = {max_sym_err:.4} m"),
    });

    // G5: Multi-engine GLB export validation (lampiao_gltf, vrm_humanoid, universal)
    let mut export_errors = Vec::new();
    for pname in ["lampiao_gltf", "vrm_humanoid", "universal"] {
        if let Ok(prof) = export_profiles::builtin(pname) {
            let glb = skeleton_glb(rig, &prof);
            let mode = if pname == "lampiao_gltf" {
                GlbValidationMode::StrictLampiao
            } else {
                GlbValidationMode::Standard
            };
            let rep = validate_glb_bytes(&glb, mode);
            if !rep.valid {
                export_errors.push(format!("{pname}: {}", rep.errors.join(", ")));
            }
        }
    }
    let g5 = export_errors.is_empty();
    if !g5 {
        recs.push(format!(
            "Fix GLB export issues: {}",
            export_errors.join(" | ")
        ));
    }
    gates.push(AuditGate {
        id: "G5_multi_engine_glb_export".into(),
        pass: g5,
        detail: if g5 {
            "lampiao_gltf, vrm_humanoid, universal valid (0 errors)".into()
        } else {
            export_errors.join(" | ")
        },
    });

    // G6 (optional): Skinning weight audit
    if let Some(ws) = weights {
        let mut weighted = 0usize;
        let mut max_inf = 0usize;
        let mut max_norm_err = 0.0f32;
        for v in ws {
            if v.len() > max_inf {
                max_inf = v.len();
            }
            let s = sum_weights(v);
            if s > 0.99 {
                weighted += 1;
            }
            if s > 0.0 {
                max_norm_err = max_norm_err.max((s - 1.0).abs());
            }
        }
        let cov = if ws.is_empty() {
            100.0
        } else {
            100.0 * weighted as f32 / ws.len() as f32
        };
        let g6 = cov >= 99.99 && max_inf <= 4 && max_norm_err < 1e-3;
        if !g6 {
            recs.push(format!(
                "Run clean/limit_total_continuous(4): coverage={cov:.2}%, max_inf={max_inf}, norm_err={max_norm_err:.5}"
            ));
        }
        gates.push(AuditGate {
            id: "G6_skin_weights_quality".into(),
            pass: g6,
            detail: format!(
                "coverage={cov:.2}%, max_influences={max_inf}, max_norm_err={max_norm_err:.6}"
            ),
        });
    }

    extra_gates(rig, inputs, &mut gates, &mut recs);

    let total = gates.len();
    let passed = gates.iter().filter(|g| g.pass).count();
    let score = if total == 0 {
        100
    } else {
        ((100.0 * passed as f32 / total as f32).round()) as u32
    };
    let part_coverage = audit_rig_parts(rig);
    AuditReport {
        score,
        passed,
        total,
        gates,
        recommendations: recs,
        part_coverage,
    }
}

/// SkinTokens-style gates. Each runs only when its evidence is supplied; a
/// metric that fails to compute is a failed gate with the error as detail.
fn extra_gates(
    rig: &RigDef,
    inputs: &AuditInputs,
    gates: &mut Vec<AuditGate>,
    recs: &mut Vec<String>,
) {
    let t = &inputs.thresholds;
    let bones = metric_bones(rig);
    // G7: active support (R_z / R_m at weight >= 0.1)
    if let Some(ws) = inputs.weights {
        let s = active_support(ws, ACTIVE_WEIGHT, t.max_influences);
        let pass = s.uncovered_fraction() <= t.max_uncovered_fraction
            && s.over_limit_fraction() <= t.max_over_limit_fraction;
        if !pass {
            recs.push(format!(
                "Skin support: {} vertices lack any weight >= {ACTIVE_WEIGHT} and {} carry more than {} such weights; re-bind or run limit_total_continuous + normalize",
                s.uncovered.len(),
                s.over_limit.len(),
                t.max_influences
            ));
        }
        gates.push(AuditGate {
            id: "G7_skin_active_support".into(),
            pass,
            detail: format!(
                "uncovered={:.4}% over_limit={:.4}% (threshold {ACTIVE_WEIGHT}, max {} influences)",
                100.0 * s.uncovered_fraction(),
                100.0 * s.over_limit_fraction(),
                t.max_influences
            ),
        });
    }
    // G8: bone containment inside the solid mesh
    if let Some(mesh) = inputs.mesh {
        match voxelize_solid(&mesh.positions, &mesh.triangles, t.voxel_resolution) {
            Ok(grid) => {
                let r = bone_containment(&grid, t.voxel_resolution, &bones);
                let outside = r.bones_below(t.min_bone_inside);
                let pass = r.watertight && outside.is_empty();
                if !r.watertight {
                    recs.push("Bone containment: mesh is not watertight at this voxel resolution; close holes or raise voxel_resolution".into());
                } else if !outside.is_empty() {
                    recs.push(format!(
                        "Bones outside the mesh volume: {}; re-run Smart markers or move the reference bones inward",
                        outside.iter().take(8).map(|b| b.name.as_str()).collect::<Vec<_>>().join(", ")
                    ));
                }
                gates.push(AuditGate {
                    id: "G8_bone_containment".into(),
                    pass,
                    detail: format!(
                        "watertight={} mean_inside={:.3} min_inside={:.3} bones_below_{:.2}={}",
                        r.watertight,
                        r.mean_inside,
                        r.min_inside,
                        t.min_bone_inside,
                        outside.len()
                    ),
                });
            }
            Err(e) => gates.push(AuditGate {
                id: "G8_bone_containment".into(),
                pass: false,
                detail: e,
            }),
        }
    }
    // G9: deformation smoothness under per-joint test poses
    if let (Some(mesh), Some(ws)) = (inputs.mesh, inputs.weights) {
        let poses = default_test_poses(&bones, t.pose_angle);
        let edges = triangle_edges(&mesh.triangles);
        match deformation_stretch(&mesh.positions, &edges, ws, &bones, &poses) {
            Ok(r) => {
                let pass = r.max_stretch <= t.max_edge_stretch && r.unknown_bones.is_empty();
                if r.max_stretch > t.max_edge_stretch {
                    recs.push(format!(
                        "Deformation: edges stretch {:.2}x when posing '{}'; smooth the weights around that joint",
                        r.max_stretch,
                        r.worst_pose.as_deref().unwrap_or("?")
                    ));
                }
                if !r.unknown_bones.is_empty() {
                    recs.push(format!(
                        "Weights reference bones missing from the deform skeleton: {}",
                        r.unknown_bones
                            .iter()
                            .take(8)
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
                gates.push(AuditGate {
                    id: "G9_deformation_smoothness".into(),
                    pass,
                    detail: format!(
                        "max_edge_stretch={:.3} (limit {:.2}) worst_pose={} poses={} unknown_bones={}",
                        r.max_stretch,
                        t.max_edge_stretch,
                        r.worst_pose.as_deref().unwrap_or("-"),
                        r.poses.len(),
                        r.unknown_bones.len()
                    ),
                });
            }
            Err(e) => gates.push(AuditGate {
                id: "G9_deformation_smoothness".into(),
                pass: false,
                detail: e,
            }),
        }
    }
    // G10: skeleton Chamfer distances against a reference rig
    if let Some(reference) = inputs.reference {
        match skeleton_chamfer(&bones, &metric_bones(reference)) {
            Ok(c) => {
                let pass = c.j2j_normalized() <= t.max_j2j_normalized;
                if !pass {
                    recs.push(format!(
                        "Skeleton drifts from the reference: J2J {:.2}% of its size; re-check marker placement",
                        100.0 * c.j2j_normalized()
                    ));
                }
                gates.push(AuditGate {
                    id: "G10_reference_chamfer".into(),
                    pass,
                    detail: format!(
                        "j2j={:.5} j2b={:.5} b2b={:.5} j2j_normalized={:.4} (limit {:.4})",
                        c.j2j,
                        c.j2b,
                        c.b2b,
                        c.j2j_normalized(),
                        t.max_j2j_normalized
                    ),
                });
            }
            Err(e) => gates.push(AuditGate {
                id: "G10_reference_chamfer".into(),
                pass: false,
                detail: e,
            }),
        }
    }
}

/// Audit f32-compatible samples; loops include a duplicate endpoint and quaternion norm tolerance is 1e-3.
pub fn audit_animation_json(args: &Json) -> Result<Json, String> {
    if args.as_obj().is_none() {
        return Err("animation audit expects an object".into());
    }
    let tolerance = |key: &str, default: f64| -> Result<f64, String> {
        match args.get(key) {
            None => Ok(default),
            Some(Json::Num(n)) if animation_finite(*n) && *n >= 0.0 => Ok(*n),
            _ => Err(format!("{key} must be a finite non-negative f32 number")),
        }
    };
    let pt = tolerance("position_tolerance", 0.001)?;
    let rt = tolerance("rotation_tolerance", 0.01)?;
    let vt = tolerance("velocity_tolerance", 0.1)?;
    let looping = match args.get("looping") {
        None => false,
        Some(Json::Bool(b)) => *b,
        _ => return Err("looping must be a boolean".into()),
    };
    let style = match args.get("style") {
        None => false,
        Some(Json::Bool(b)) => *b,
        _ => return Err("style must be a boolean".into()),
    };
    let mut style_tracks: Vec<StyleTrack> = Vec::new();
    let times = args
        .get("times")
        .and_then(Json::as_arr)
        .ok_or("times must be an array")?;
    if times.len() < 2 {
        return Err("at least two frames are required".into());
    }
    let times: Vec<f64> = times
        .iter()
        .map(|v| {
            v.as_f64()
                .map(|n| (n as f32) as f64)
                .ok_or_else(|| "times must contain numbers".into())
        })
        .collect::<Result<_, String>>()?;
    let tracks = args
        .get("tracks")
        .and_then(Json::as_arr)
        .ok_or("tracks must be an array")?;
    if tracks.is_empty() {
        return Err("at least one track is required".into());
    }
    let mut issues = Vec::new();
    let mut valid_times = true;
    for (i, &t) in times.iter().enumerate() {
        if !animation_finite(t) {
            animation_issue(
                &mut issues,
                "TIME_NONFINITE",
                "error",
                None,
                Some(i),
                "Time must be finite and within f32 range",
            );
            valid_times = false;
        } else if i > 0 && animation_finite(times[i - 1]) && t <= times[i - 1] {
            animation_issue(
                &mut issues,
                "TIME_NOT_INCREASING",
                "error",
                None,
                Some(i),
                "Times must be strictly increasing",
            );
            valid_times = false;
        }
    }
    let last = times.len() - 1;
    for track in tracks {
        if track.as_obj().is_none() {
            return Err("each track must be an object".into());
        }
        let name = track
            .get("name")
            .and_then(Json::as_str)
            .ok_or("track name must be a string")?;
        if track.get("positions").is_none() && track.get("rotations").is_none() {
            return Err(format!("track {name} requires positions or rotations"));
        }
        let positions = animation_channel::<3>(track, "positions", times.len())?;
        let rotations = animation_channel::<4>(track, "rotations", times.len())?;
        if style {
            style_tracks.push(StyleTrack {
                name: name.to_string(),
                positions: positions.clone(),
                rotations: rotations.clone(),
            });
        }
        if let Some(p) = positions {
            let p: Vec<_> = p
                .into_iter()
                .enumerate()
                .map(|(i, p)| {
                    if p.iter().all(|v| animation_finite(*v)) {
                        Some(p)
                    } else {
                        animation_issue(
                            &mut issues,
                            "POSITION_NONFINITE",
                            "error",
                            Some(name),
                            Some(i),
                            "Position must contain finite f32 numbers",
                        );
                        None
                    }
                })
                .collect();
            if looping {
                if let (Some(a), Some(b)) = (p[0], p[last]) {
                    if animation_distance(a, b) > pt {
                        animation_issue(
                            &mut issues,
                            "LOOP_POSITION",
                            "error",
                            Some(name),
                            Some(last),
                            "Loop endpoint positions differ beyond tolerance",
                        );
                    }
                }
                if valid_times {
                    if let (Some(a), Some(b), Some(c), Some(d)) = (p[0], p[1], p[last - 1], p[last])
                    {
                        let start = std::array::from_fn(|i| (b[i] - a[i]) / (times[1] - times[0]));
                        let end = std::array::from_fn(|i| {
                            (d[i] - c[i]) / (times[last] - times[last - 1])
                        });
                        if animation_distance(start, end) > vt {
                            animation_issue(
                                &mut issues,
                                "LOOP_LINEAR_VELOCITY",
                                "warning",
                                Some(name),
                                Some(last),
                                "Linear velocities differ at the loop seam",
                            );
                        }
                    }
                }
            }
        }
        if let Some(q) = rotations {
            let q: Vec<_> = q
                .into_iter()
                .enumerate()
                .map(|(i, q)| {
                    if !q.iter().all(|v| animation_finite(*v)) {
                        animation_issue(
                            &mut issues,
                            "QUATERNION_NONFINITE",
                            "error",
                            Some(name),
                            Some(i),
                            "Quaternion must contain finite f32 numbers",
                        );
                        return None;
                    }
                    let norm = q.iter().fold(0.0_f64, |norm, v| norm.hypot(*v));
                    if norm == 0.0 {
                        animation_issue(
                            &mut issues,
                            "QUATERNION_ZERO",
                            "error",
                            Some(name),
                            Some(i),
                            "Quaternion has zero norm",
                        );
                        return None;
                    }
                    if (norm - 1.0).abs() > 0.001 {
                        animation_issue(
                            &mut issues,
                            "QUATERNION_UNNORMALIZED",
                            "error",
                            Some(name),
                            Some(i),
                            "Quaternion norm differs from one by more than 0.001",
                        );
                    }
                    Some(q.map(|v| v / norm))
                })
                .collect();
            for i in 1..q.len() {
                if let (Some(a), Some(b)) = (q[i - 1], q[i]) {
                    if animation_dot(a, b) < 0.0 {
                        animation_issue(
                            &mut issues,
                            "QUATERNION_SIGN_FLIP",
                            "warning",
                            Some(name),
                            Some(i),
                            "Adjacent quaternion signs flip; orientations may still be continuous",
                        );
                    }
                }
            }
            if looping {
                if let (Some(a), Some(b)) = (q[0], q[last]) {
                    let cosine = animation_dot(a, b).abs()
                        / (animation_dot(a, a) * animation_dot(b, b)).sqrt();
                    let angle = 2.0 * cosine.clamp(0.0, 1.0).acos();
                    if angle > rt {
                        animation_issue(
                            &mut issues,
                            "LOOP_ROTATION",
                            "error",
                            Some(name),
                            Some(last),
                            "Loop endpoint rotations differ beyond tolerance",
                        );
                    }
                }
                if valid_times {
                    if let (Some(a), Some(b), Some(c), Some(d)) = (q[0], q[1], q[last - 1], q[last])
                    {
                        let start = animation_angular_velocity(a, b, times[1] - times[0]);
                        let end = animation_angular_velocity(c, d, times[last] - times[last - 1]);
                        if animation_distance(start, end) > vt {
                            animation_issue(
                                &mut issues,
                                "LOOP_ANGULAR_VELOCITY",
                                "warning",
                                Some(name),
                                Some(last),
                                "Angular velocities differ at the loop seam",
                            );
                        }
                    }
                }
            }
        }
    }
    let valid = !issues
        .iter()
        .any(|v| v.get("severity").and_then(Json::as_str) == Some("error"));
    let mut fields = vec![
        ("valid".into(), Json::Bool(valid)),
        ("frame_count".into(), Json::num(times.len() as f64)),
        ("track_count".into(), Json::num(tracks.len() as f64)),
        ("issues".into(), Json::Arr(issues)),
    ];
    if style {
        let notes = if valid_times {
            motion_style_notes(&times, &style_tracks)
        } else {
            Vec::new()
        };
        fields.push(("style".into(), Json::Arr(notes)));
    }
    Ok(Json::obj(fields))
}

/// One track as given, kept for the motion-craft notes.
struct StyleTrack {
    name: String,
    positions: Option<Vec<[f64; 3]>>,
    rotations: Option<Vec<[f64; 4]>>,
}

/// Below this a track is at rest (units/s or rad/s).
const STYLE_STILL: f64 = 2.5e-3;
/// A rest this long between two moves reads as a dead hold (seconds).
const STYLE_DEAD_HOLD_S: f64 = 0.5;
/// Samples at one constant velocity before a move reads mechanical.
const STYLE_LINEAR_SAMPLES: usize = 8;

fn style_note(code: &str, track: &str, channel: &str, frame: usize, hint: &str) -> Json {
    Json::obj(vec![
        ("code".into(), Json::s(code)),
        ("track".into(), Json::s(track)),
        ("channel".into(), Json::s(channel)),
        ("frame".into(), Json::num(frame as f64)),
        ("hint".into(), Json::s(hint)),
    ])
}

/// Motion-craft notes (never errors, never change `valid`), the animation principles a clip can be read for from its
/// samples alone: `DEAD_HOLD` (a rest of 0.5 s or more between two moves), `ABRUPT_START` / `ABRUPT_STOP` (rest to
/// full speed, or back, within one sample), `POP` (one sample step far larger than both neighbours) and, for
/// positions, `LINEAR_MOTION` (8+ samples at one constant velocity). Speeds are per second, so uneven sampling is
/// fine. A note's `frame` is the sample index.
fn motion_style_notes(times: &[f64], tracks: &[StyleTrack]) -> Vec<Json> {
    let mut out = Vec::new();
    let n = times.len();
    if n < 3 {
        return out;
    }
    for tr in tracks {
        // per-sample step size into sample k (distance, or angle in radians), and its speed
        let mut channels: Vec<(&str, Vec<f64>)> = Vec::new();
        if let Some(p) = &tr.positions {
            if p.iter().all(|v| v.iter().all(|x| animation_finite(*x))) {
                channels.push((
                    "position",
                    (0..n)
                        .map(|k| {
                            if k == 0 {
                                0.0
                            } else {
                                animation_distance(p[k - 1], p[k])
                            }
                        })
                        .collect(),
                ));
            }
        }
        if let Some(q) = &tr.rotations {
            let unit: Option<Vec<[f64; 4]>> = q
                .iter()
                .map(|v| {
                    let norm = v.iter().fold(0.0_f64, |a, x| a.hypot(*x));
                    (v.iter().all(|x| animation_finite(*x)) && norm > 0.0)
                        .then(|| v.map(|x| x / norm))
                })
                .collect();
            if let Some(u) = unit {
                channels.push((
                    "rotation",
                    (0..n)
                        .map(|k| {
                            if k == 0 {
                                0.0
                            } else {
                                2.0 * animation_dot(u[k - 1], u[k]).abs().clamp(0.0, 1.0).acos()
                            }
                        })
                        .collect(),
                ));
            }
        }
        let moving_any: Vec<bool> = (0..n)
            .map(|k| {
                k > 0
                    && channels
                        .iter()
                        .any(|(_, d)| d[k] / (times[k] - times[k - 1]) > STYLE_STILL)
            })
            .collect();
        if !moving_any.iter().any(|m| *m) {
            continue;
        }
        // DEAD_HOLD on the track as a whole
        let mut k = 1;
        while k < n {
            if moving_any[k] {
                k += 1;
                continue;
            }
            let a = k;
            while k < n && !moving_any[k] {
                k += 1;
            }
            let held = times[(k - 1).max(a)] - times[a - 1];
            if held >= STYLE_DEAD_HOLD_S && moving_any[1..a].iter().any(|m| *m) && k < n {
                out.push(style_note("DEAD_HOLD", &tr.name, "all", a, "nothing moves for this long between two moves: keep the pose alive (a slow drift, breath or small settle) or cut the hold"));
            }
        }
        for (channel, d) in &channels {
            let sp: Vec<f64> = (0..n)
                .map(|k| {
                    if k == 0 {
                        0.0
                    } else {
                        d[k] / (times[k] - times[k - 1])
                    }
                })
                .collect();
            let moving: Vec<bool> = sp
                .iter()
                .enumerate()
                .map(|(k, v)| k > 0 && *v > STYLE_STILL)
                .collect();
            let peak = sp.iter().copied().fold(0.0, f64::max);
            let floor = if *channel == "position" { 0.25 } else { 1.0 };
            let fast = (peak * 0.5).max(floor);
            for k in 2..n {
                if sp[k - 1] >= fast && sp[k] < sp[k - 1] * 0.1 && !moving[k] {
                    out.push(style_note("ABRUPT_STOP", &tr.name, channel, k, "it stops dead: ease out, or let it overshoot and settle, so the stop has a tail"));
                }
                if sp[k] >= fast && !moving[k - 1] && k + 1 < n && sp[k + 1] <= sp[k] * 1.5 {
                    out.push(style_note("ABRUPT_START", &tr.name, channel, k, "it starts at full speed: ease in, or add a short anticipation the other way first"));
                }
            }
            let pop_min = if *channel == "position" { 0.05 } else { 0.35 };
            for k in 2..n - 1 {
                if d[k] > pop_min && sp[k] > 4.0 * sp[k - 1].max(sp[k + 1]) {
                    out.push(style_note(
                        "POP",
                        &tr.name,
                        channel,
                        k,
                        "a one-sample jump: a missing in-between or a stray key",
                    ));
                }
            }
        }
        if let Some(p) = &tr.positions {
            if p.iter().all(|v| v.iter().all(|x| animation_finite(*x))) {
                let vel = |k: usize| -> [f64; 3] {
                    std::array::from_fn(|i| (p[k][i] - p[k - 1][i]) / (times[k] - times[k - 1]))
                };
                // a run keeps the velocity of its first step within 1% (a slow ease drifts out of it)
                let mut run = 0usize;
                let mut v0 = [0.0; 3];
                for k in 2..=n {
                    if run == 0 {
                        v0 = vel(k - 1);
                    }
                    let same = k < n && {
                        let (a, l0) = (vel(k), animation_distance(v0, [0.0; 3]));
                        l0 > 0.024 && animation_distance(a, v0) <= 0.01 * l0
                    };
                    if same {
                        run += 1;
                    } else {
                        if run + 2 >= STYLE_LINEAR_SAMPLES {
                            out.push(style_note(
                                "LINEAR_MOTION",
                                &tr.name,
                                "position",
                                k - run - 2,
                                "constant speed reads mechanical: ease in and out, or arc the path",
                            ));
                        }
                        run = 0;
                    }
                }
            }
        }
    }
    out
}

fn animation_finite(n: f64) -> bool {
    n.is_finite() && (n as f32).is_finite()
}

fn animation_channel<const N: usize>(
    track: &Json,
    key: &str,
    count: usize,
) -> Result<Option<Vec<[f64; N]>>, String> {
    let Some(value) = track.get(key) else {
        return Ok(None);
    };
    let rows = value
        .as_arr()
        .ok_or_else(|| format!("{key} must be an array"))?;
    if rows.len() != count {
        return Err(format!("{key} length must equal times length"));
    }
    rows.iter()
        .map(|row| {
            let row = row
                .as_arr()
                .ok_or_else(|| format!("{key} samples must be arrays"))?;
            if row.len() != N {
                return Err(format!("{key} samples must contain {N} numbers"));
            }
            let mut sample = [0.0; N];
            for (i, v) in row.iter().enumerate() {
                sample[i] = v
                    .as_f64()
                    .ok_or_else(|| format!("{key} samples must contain numbers"))?;
            }
            Ok(sample)
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

fn animation_issue(
    issues: &mut Vec<Json>,
    code: &str,
    severity: &str,
    track: Option<&str>,
    frame: Option<usize>,
    message: &str,
) {
    let mut fields = vec![
        ("code".into(), Json::s(code)),
        ("severity".into(), Json::s(severity)),
        ("message".into(), Json::s(message)),
    ];
    if let Some(track) = track {
        fields.push(("track".into(), Json::s(track)));
    }
    if let Some(frame) = frame {
        fields.push(("frame".into(), Json::num(frame as f64)));
    }
    issues.push(Json::obj(fields));
}

fn animation_distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2])
}

fn animation_dot(a: [f64; 4], b: [f64; 4]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

// Shortest-arc log of b * conjugate(a) keeps angular velocity sign-invariant in parent space.
fn animation_angular_velocity(a: [f64; 4], b: [f64; 4], dt: f64) -> [f64; 3] {
    let mut d = [
        -b[3] * a[0] + b[0] * a[3] - b[1] * a[2] + b[2] * a[1],
        -b[3] * a[1] + b[1] * a[3] - b[2] * a[0] + b[0] * a[2],
        -b[3] * a[2] + b[2] * a[3] - b[0] * a[1] + b[1] * a[0],
        animation_dot(a, b),
    ];
    // At exactly pi, choose a deterministic axis for q/-q invariance.
    if d[3] < 0.0 || (d[3] == 0.0 && d[..3].iter().find(|v| **v != 0.0).is_some_and(|v| *v < 0.0)) {
        d = d.map(|v| -v);
    }
    let len = d[0].hypot(d[1]).hypot(d[2]);
    if len == 0.0 {
        return [0.0; 3];
    }
    let angle = 2.0 * len.atan2(d[3]);
    std::array::from_fn(|i| (d[i] / len) * angle / dt)
}

// ---------------------------------------------------------------------------
// Kinematic Clip Auditor (foot sliding, joint inversion, IK over-reach, jumps)
// ---------------------------------------------------------------------------

/// Category of physical anomaly detected in an evaluated/retargeted clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum KinematicIssueKind {
    FootSliding,
    JointInversion,
    IkOverReach,
    VelocityJump,
}

impl KinematicIssueKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FootSliding => "foot_sliding",
            Self::JointInversion => "joint_inversion",
            Self::IkOverReach => "ik_over_reach",
            Self::VelocityJump => "velocity_jump",
        }
    }
}

/// Severity of a kinematic clip issue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IssueSeverity {
    Warning,
    Error,
}

impl IssueSeverity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// Limb anatomical role (leg vs arm).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimbKind {
    Leg,
    Arm,
}

impl LimbKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "leg" => Ok(Self::Leg),
            "arm" => Ok(Self::Arm),
            other => Err(format!("unknown limb kind '{other}' (expected leg|arm)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Leg => "leg",
            Self::Arm => "arm",
        }
    }
}

/// Metadata for a two-bone limb chain (hip->knee->foot or shoulder->elbow->hand).
#[derive(Debug, Clone, PartialEq)]
pub struct LimbChainMeta {
    pub name: String,
    pub kind: LimbKind,
    pub root_bone: String,
    pub mid_bone: String,
    pub end_bone: String,
    /// Optional explicit IK target bone name; falls back to `end_bone` when `None`.
    pub target_bone: Option<String>,
    pub upper_len: f64,
    pub lower_len: f64,
    /// Expected bend direction (world space or facing plane); e.g. `[0, -1, 0]` for knees, `[0, 1, 0]` for elbows.
    pub bend_hint: Vec3,
}

impl LimbChainMeta {
    pub fn to_json(&self) -> Json {
        let mut fields = vec![
            ("name".into(), Json::s(&self.name)),
            ("kind".into(), Json::s(self.kind.as_str())),
            ("root_bone".into(), Json::s(&self.root_bone)),
            ("mid_bone".into(), Json::s(&self.mid_bone)),
            ("end_bone".into(), Json::s(&self.end_bone)),
            ("upper_len".into(), Json::num(self.upper_len)),
            ("lower_len".into(), Json::num(self.lower_len)),
            (
                "bend_hint".into(),
                Json::Arr(vec![
                    Json::num(self.bend_hint.x as f64),
                    Json::num(self.bend_hint.y as f64),
                    Json::num(self.bend_hint.z as f64),
                ]),
            ),
        ];
        if let Some(t) = &self.target_bone {
            fields.push(("target_bone".into(), Json::s(t)));
        }
        Json::obj(fields)
    }
}

/// Thresholds and timing configuration for [`audit_kinematic_clip`].
#[derive(Debug, Clone, PartialEq)]
pub struct KinematicAuditConfig {
    pub fps: f64,
    pub ground_z: f64,
    /// Height above `ground_z` within which a foot is considered in stance contact (meters).
    pub stance_height_threshold: f64,
    /// Maximum allowed horizontal XY displacement per frame during stance (meters/frame).
    pub foot_slide_threshold: f64,
    /// Maximum allowed reach beyond `upper_len + lower_len` (meters).
    pub over_reach_tolerance: f64,
    /// Dot product threshold between actual bend direction and `bend_hint` below which inversion is reported.
    pub inversion_dot_threshold: f64,
    /// Maximum allowed end-effector speed on non-cut frames (meters/second).
    pub max_end_effector_speed: f64,
    /// Optional explicit per-frame distance cap (meters/frame), overriding `max_end_effector_speed / fps`.
    pub max_jump_distance: Option<f64>,
    /// Frame indices representing hard camera/shot cuts; frame-to-frame checks into these frames are skipped.
    pub cut_frames: Vec<usize>,
}

impl Default for KinematicAuditConfig {
    fn default() -> Self {
        Self {
            fps: 30.0,
            ground_z: 0.0,
            stance_height_threshold: 0.05,
            foot_slide_threshold: 0.025,
            over_reach_tolerance: 0.015,
            inversion_dot_threshold: -0.05,
            max_end_effector_speed: 12.0,
            max_jump_distance: None,
            cut_frames: Vec::new(),
        }
    }
}

/// Input clip for [`audit_kinematic_clip`].
#[derive(Debug, Clone)]
pub struct KinematicClipInput {
    pub frames: Vec<std::collections::BTreeMap<String, Vec3>>,
    pub feet: Vec<String>,
    pub end_effectors: Vec<String>,
    pub limbs: Vec<LimbChainMeta>,
    pub config: KinematicAuditConfig,
}

/// One detected physical anomaly in a kinematic clip.
#[derive(Debug, Clone, PartialEq)]
pub struct KinematicIssue {
    pub kind: KinematicIssueKind,
    pub frame: usize,
    pub bone: String,
    pub measured: f64,
    pub threshold: f64,
    pub severity: IssueSeverity,
    pub detail: String,
}

impl KinematicIssue {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("kind".into(), Json::s(self.kind.as_str())),
            ("frame".into(), Json::num(self.frame as f64)),
            ("bone".into(), Json::s(&self.bone)),
            ("measured".into(), Json::num(self.measured)),
            ("threshold".into(), Json::num(self.threshold)),
            ("severity".into(), Json::s(self.severity.as_str())),
            ("detail".into(), Json::s(&self.detail)),
        ])
    }
}

/// Structured report from [`audit_kinematic_clip`].
#[derive(Debug, Clone, PartialEq)]
pub struct KinematicAuditReport {
    pub ok: bool,
    pub frame_count: usize,
    pub fps: f64,
    pub issue_count: usize,
    pub error_count: usize,
    pub warning_count: usize,
    pub issues: Vec<KinematicIssue>,
    pub counts_by_kind: std::collections::BTreeMap<String, usize>,
}

impl KinematicAuditReport {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("ok".into(), Json::Bool(self.ok)),
            ("frame_count".into(), Json::num(self.frame_count as f64)),
            ("fps".into(), Json::num(self.fps)),
            ("issue_count".into(), Json::num(self.issue_count as f64)),
            ("error_count".into(), Json::num(self.error_count as f64)),
            ("warning_count".into(), Json::num(self.warning_count as f64)),
            (
                "summary".into(),
                Json::obj(
                    self.counts_by_kind
                        .iter()
                        .map(|(k, v)| (k.clone(), Json::num(*v as f64)))
                        .collect(),
                ),
            ),
            (
                "issues".into(),
                Json::Arr(self.issues.iter().map(KinematicIssue::to_json).collect()),
            ),
        ])
    }
}

fn dist3_f64(a: Vec3, b: Vec3) -> f64 {
    let dx = f64::from(a.x) - f64::from(b.x);
    let dy = f64::from(a.y) - f64::from(b.y);
    let dz = f64::from(a.z) - f64::from(b.z);
    dx.hypot(dy).hypot(dz)
}

/// Audit an evaluated/retargeted clip of per-frame bone world positions for foot sliding,
/// pole-vector / joint inversion (elbow/knee flips), IK over-reach, and end-effector
/// velocity jumps (teleports on non-cut frames).
pub fn audit_kinematic_clip(input: &KinematicClipInput) -> Result<KinematicAuditReport, String> {
    let cfg = &input.config;
    if !cfg.fps.is_finite() || cfg.fps <= 0.0 {
        return Err("fps must be finite and positive".into());
    }
    if !cfg.ground_z.is_finite()
        || !cfg.stance_height_threshold.is_finite()
        || cfg.stance_height_threshold < 0.0
        || !cfg.foot_slide_threshold.is_finite()
        || cfg.foot_slide_threshold < 0.0
        || !cfg.over_reach_tolerance.is_finite()
        || cfg.over_reach_tolerance < 0.0
        || !cfg.inversion_dot_threshold.is_finite()
        || !cfg.max_end_effector_speed.is_finite()
        || cfg.max_end_effector_speed <= 0.0
    {
        return Err("kinematic audit thresholds must be finite and valid".into());
    }
    if let Some(mj) = cfg.max_jump_distance {
        if !mj.is_finite() || mj <= 0.0 {
            return Err("max_jump_distance must be finite and positive".into());
        }
    }
    if input.frames.is_empty() {
        return Err("at least one frame is required".into());
    }
    for limb in &input.limbs {
        if !limb.upper_len.is_finite()
            || limb.upper_len <= 0.0
            || !limb.lower_len.is_finite()
            || limb.lower_len <= 0.0
        {
            return Err(format!(
                "limb '{}' upper_len and lower_len must be finite and positive",
                limb.name
            ));
        }
        if !limb.bend_hint.is_finite() || limb.bend_hint.length() < 1e-6 {
            return Err(format!(
                "limb '{}' bend_hint must be finite and non-zero",
                limb.name
            ));
        }
    }

    let cuts: HashSet<usize> = cfg.cut_frames.iter().copied().collect();
    let feet: Vec<String> = if input.feet.is_empty() {
        input
            .limbs
            .iter()
            .filter(|l| l.kind == LimbKind::Leg)
            .map(|l| l.end_bone.clone())
            .collect()
    } else {
        input.feet.clone()
    };
    let end_effectors: Vec<String> = if input.end_effectors.is_empty() {
        let mut set = std::collections::BTreeSet::new();
        for f in &feet {
            set.insert(f.clone());
        }
        for l in &input.limbs {
            set.insert(l.end_bone.clone());
        }
        set.into_iter().collect()
    } else {
        input.end_effectors.clone()
    };

    let max_step = cfg
        .max_jump_distance
        .unwrap_or(cfg.max_end_effector_speed / cfg.fps);
    let mut issues: Vec<KinematicIssue> = Vec::new();

    for (frame_idx, frame) in input.frames.iter().enumerate() {
        // 1 & 2. Per-frame limb checks: joint inversion & IK over-reach.
        for limb in &input.limbs {
            let (Some(&root), Some(&mid), Some(&end)) = (
                frame.get(&limb.root_bone),
                frame.get(&limb.mid_bone),
                frame.get(&limb.end_bone),
            ) else {
                continue;
            };
            if !root.is_finite() || !mid.is_finite() || !end.is_finite() {
                continue;
            }
            let target = limb
                .target_bone
                .as_ref()
                .and_then(|t| frame.get(t).copied())
                .filter(|v| v.is_finite())
                .unwrap_or(end);

            // IK over-reach (hyperextension).
            let max_reach = limb.upper_len + limb.lower_len;
            let reach_dist = dist3_f64(target, root);
            if reach_dist > max_reach + cfg.over_reach_tolerance {
                issues.push(KinematicIssue {
                    kind: KinematicIssueKind::IkOverReach,
                    frame: frame_idx,
                    bone: limb.name.clone(),
                    measured: reach_dist,
                    threshold: max_reach + cfg.over_reach_tolerance,
                    severity: IssueSeverity::Error,
                    detail: format!(
                        "reach {reach_dist:.4} m exceeds upper+lower ({max_reach:.4} m) + tol ({:.4} m)",
                        cfg.over_reach_tolerance
                    ),
                });
            }

            // Pole-vector / joint inversion (elbow/knee flip).
            let chord = end - root;
            let chord_len = f64::from(chord.length());
            if chord_len > 1e-5 {
                let chord_dir = [
                    f64::from(chord.x) / chord_len,
                    f64::from(chord.y) / chord_len,
                    f64::from(chord.z) / chord_len,
                ];
                let rm = [
                    f64::from(mid.x) - f64::from(root.x),
                    f64::from(mid.y) - f64::from(root.y),
                    f64::from(mid.z) - f64::from(root.z),
                ];
                let proj = rm[0] * chord_dir[0] + rm[1] * chord_dir[1] + rm[2] * chord_dir[2];
                let bend = [
                    rm[0] - proj * chord_dir[0],
                    rm[1] - proj * chord_dir[1],
                    rm[2] - proj * chord_dir[2],
                ];
                let bend_len = bend[0].hypot(bend[1]).hypot(bend[2]);
                let min_bend = 0.015 * max_reach.max(0.1);
                if bend_len >= min_bend {
                    let bend_dir = [bend[0] / bend_len, bend[1] / bend_len, bend[2] / bend_len];
                    let h_raw = [
                        f64::from(limb.bend_hint.x),
                        f64::from(limb.bend_hint.y),
                        f64::from(limb.bend_hint.z),
                    ];
                    let h_proj =
                        h_raw[0] * chord_dir[0] + h_raw[1] * chord_dir[1] + h_raw[2] * chord_dir[2];
                    let h_perp = [
                        h_raw[0] - h_proj * chord_dir[0],
                        h_raw[1] - h_proj * chord_dir[1],
                        h_raw[2] - h_proj * chord_dir[2],
                    ];
                    let h_perp_len = h_perp[0].hypot(h_perp[1]).hypot(h_perp[2]);
                    let hint_dir = if h_perp_len > 1e-5 {
                        [
                            h_perp[0] / h_perp_len,
                            h_perp[1] / h_perp_len,
                            h_perp[2] / h_perp_len,
                        ]
                    } else {
                        let hl = h_raw[0].hypot(h_raw[1]).hypot(h_raw[2]).max(1e-12);
                        [h_raw[0] / hl, h_raw[1] / hl, h_raw[2] / hl]
                    };
                    let alignment = bend_dir[0] * hint_dir[0]
                        + bend_dir[1] * hint_dir[1]
                        + bend_dir[2] * hint_dir[2];
                    if alignment < cfg.inversion_dot_threshold {
                        issues.push(KinematicIssue {
                            kind: KinematicIssueKind::JointInversion,
                            frame: frame_idx,
                            bone: limb.mid_bone.clone(),
                            measured: alignment,
                            threshold: cfg.inversion_dot_threshold,
                            severity: IssueSeverity::Error,
                            detail: format!(
                                "limb '{}' joint '{}' bends backward (dot {alignment:.3} < {:.3})",
                                limb.name, limb.mid_bone, cfg.inversion_dot_threshold
                            ),
                        });
                    }
                }
            }
        }

        // Frame-to-frame checks (skipped on frame 0 and declared shot cut frames).
        if frame_idx == 0 || cuts.contains(&frame_idx) {
            continue;
        }
        let prev = &input.frames[frame_idx - 1];

        // 3. Foot sliding during stance phase.
        let stance_ceil = cfg.ground_z + cfg.stance_height_threshold;
        for foot in &feet {
            let (Some(&p0), Some(&p1)) = (prev.get(foot), frame.get(foot)) else {
                continue;
            };
            if !p0.is_finite() || !p1.is_finite() {
                continue;
            }
            if f64::from(p0.z) <= stance_ceil && f64::from(p1.z) <= stance_ceil {
                let dx = f64::from(p1.x) - f64::from(p0.x);
                let dy = f64::from(p1.y) - f64::from(p0.y);
                let slide_xy = dx.hypot(dy);
                if slide_xy > cfg.foot_slide_threshold {
                    issues.push(KinematicIssue {
                        kind: KinematicIssueKind::FootSliding,
                        frame: frame_idx,
                        bone: foot.clone(),
                        measured: slide_xy,
                        threshold: cfg.foot_slide_threshold,
                        severity: IssueSeverity::Error,
                        detail: format!(
                            "planted foot '{foot}' slid {slide_xy:.4} m in XY (> {:.4} m/frame)",
                            cfg.foot_slide_threshold
                        ),
                    });
                }
            }
        }

        // 4. End-effector velocity jump (hand/foot teleport).
        for eff in &end_effectors {
            let (Some(&p0), Some(&p1)) = (prev.get(eff), frame.get(eff)) else {
                continue;
            };
            if !p0.is_finite() || !p1.is_finite() {
                continue;
            }
            let step = dist3_f64(p0, p1);
            if step > max_step {
                let speed = step * cfg.fps;
                issues.push(KinematicIssue {
                    kind: KinematicIssueKind::VelocityJump,
                    frame: frame_idx,
                    bone: eff.clone(),
                    measured: step,
                    threshold: max_step,
                    severity: IssueSeverity::Error,
                    detail: format!(
                        "end-effector '{eff}' jumped {step:.4} m ({speed:.2} m/s) on non-cut frame (> {max_step:.4} m/frame)"
                    ),
                });
            }
        }
    }

    let mut counts_by_kind = std::collections::BTreeMap::new();
    for kind in [
        KinematicIssueKind::FootSliding,
        KinematicIssueKind::JointInversion,
        KinematicIssueKind::IkOverReach,
        KinematicIssueKind::VelocityJump,
    ] {
        counts_by_kind.insert(kind.as_str().to_string(), 0usize);
    }
    let mut error_count = 0usize;
    let mut warning_count = 0usize;
    for issue in &issues {
        *counts_by_kind
            .entry(issue.kind.as_str().to_string())
            .or_insert(0) += 1;
        match issue.severity {
            IssueSeverity::Error => error_count += 1,
            IssueSeverity::Warning => warning_count += 1,
        }
    }
    Ok(KinematicAuditReport {
        ok: error_count == 0,
        frame_count: input.frames.len(),
        fps: cfg.fps,
        issue_count: issues.len(),
        error_count,
        warning_count,
        issues,
        counts_by_kind,
    })
}

/// JSON adapter for [`audit_kinematic_clip`] (shared by CLI `audit-clip` and MCP `audit_clip`).
pub fn audit_clip_json(args: &Json) -> Result<Json, String> {
    if args.as_obj().is_none() {
        return Err("kinematic clip audit expects a JSON object".into());
    }
    let opt_f64 = |key: &str, default: f64| -> Result<f64, String> {
        match args.get(key) {
            None | Some(Json::Null) => Ok(default),
            Some(Json::Num(n)) if n.is_finite() => Ok(*n),
            _ => Err(format!("{key} must be a finite number")),
        }
    };
    let mut config = KinematicAuditConfig {
        fps: opt_f64("fps", 30.0)?,
        ground_z: opt_f64("ground_z", 0.0)?,
        stance_height_threshold: opt_f64("stance_height_threshold", 0.05)?,
        foot_slide_threshold: opt_f64("foot_slide_threshold", 0.025)?,
        over_reach_tolerance: opt_f64("over_reach_tolerance", 0.015)?,
        inversion_dot_threshold: opt_f64("inversion_dot_threshold", -0.05)?,
        max_end_effector_speed: opt_f64("max_end_effector_speed", 12.0)?,
        max_jump_distance: match args.get("max_jump_distance") {
            None | Some(Json::Null) => None,
            Some(Json::Num(n)) if n.is_finite() => Some(*n),
            _ => return Err("max_jump_distance must be a finite number".into()),
        },
        cut_frames: Vec::new(),
    };
    if let Some(cuts) = args.get("cut_frames") {
        let arr = cuts
            .as_arr()
            .ok_or("cut_frames must be an array of frame indices")?;
        for (i, v) in arr.iter().enumerate() {
            let n = v
                .as_f64()
                .filter(|x| x.is_finite() && x.fract() == 0.0 && *x >= 0.0)
                .ok_or_else(|| format!("cut_frames[{i}] must be a non-negative integer"))?;
            config.cut_frames.push(n as usize);
        }
    }

    let str_list = |key: &str| -> Result<Vec<String>, String> {
        match args.get(key) {
            None | Some(Json::Null) => Ok(Vec::new()),
            Some(Json::Arr(items)) => items
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    v.as_str()
                        .map(ToString::to_string)
                        .ok_or_else(|| format!("{key}[{i}] must be a string"))
                })
                .collect(),
            _ => Err(format!("{key} must be an array of bone names")),
        }
    };
    let feet = str_list("feet")?;
    let end_effectors = str_list("end_effectors")?;

    let mut limbs = Vec::new();
    if let Some(raw_limbs) = args.get("limbs") {
        let arr = raw_limbs
            .as_arr()
            .ok_or("limbs must be an array of limb metadata objects")?;
        for (i, item) in arr.iter().enumerate() {
            let req_str = |k: &str| -> Result<String, String> {
                item.get(k)
                    .and_then(Json::as_str)
                    .map(ToString::to_string)
                    .ok_or_else(|| format!("limbs[{i}].{k} must be a string"))
            };
            let req_f64 = |k: &str| -> Result<f64, String> {
                item.get(k)
                    .and_then(Json::as_f64)
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("limbs[{i}].{k} must be a finite number"))
            };
            let kind = match item.get("kind").and_then(Json::as_str) {
                None => LimbKind::Leg,
                Some(k) => LimbKind::parse(k)?,
            };
            let default_hint = match kind {
                LimbKind::Leg => Vec3::new(0.0, -1.0, 0.0),
                LimbKind::Arm => Vec3::new(0.0, 1.0, 0.0),
            };
            let bend_hint = match item.get("bend_hint") {
                None | Some(Json::Null) => default_hint,
                Some(v) => crate::mathx::parse_vec3(v, &format!("limbs[{i}].bend_hint"))?,
            };
            let target_bone = match item.get("target_bone") {
                None | Some(Json::Null) => None,
                Some(Json::Str(s)) => Some(s.clone()),
                _ => return Err(format!("limbs[{i}].target_bone must be a string")),
            };
            limbs.push(LimbChainMeta {
                name: req_str("name")?,
                kind,
                root_bone: req_str("root_bone")?,
                mid_bone: req_str("mid_bone")?,
                end_bone: req_str("end_bone")?,
                target_bone,
                upper_len: req_f64("upper_len")?,
                lower_len: req_f64("lower_len")?,
                bend_hint,
            });
        }
    }

    let raw_frames = args
        .get("frames")
        .and_then(Json::as_arr)
        .ok_or("frames must be a non-empty array of bone position maps")?;
    let mut frames = Vec::with_capacity(raw_frames.len());
    for (fi, f) in raw_frames.iter().enumerate() {
        let map_obj = f.get("bones").unwrap_or(f).as_obj().ok_or_else(|| {
            format!("frames[{fi}] must be an object mapping bone names to [x,y,z]")
        })?;
        let mut bones = std::collections::BTreeMap::new();
        for (bname, pos) in map_obj {
            bones.insert(
                bname.clone(),
                crate::mathx::parse_vec3(pos, &format!("frames[{fi}].{bname}"))?,
            );
        }
        frames.push(bones);
    }

    let report = audit_kinematic_clip(&KinematicClipInput {
        frames,
        feet,
        end_effectors,
        limbs,
        config,
    })?;
    Ok(report.to_json())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets;

    fn animation_input(
        times: &[f64],
        positions: Option<&[[f64; 3]]>,
        rotations: Option<&[[f64; 4]]>,
        looping: Json,
    ) -> Json {
        let mut track = vec![("name".into(), Json::s("bone"))];
        if let Some(p) = positions {
            track.push((
                "positions".into(),
                Json::Arr(
                    p.iter()
                        .map(|p| Json::Arr(p.iter().copied().map(Json::num).collect()))
                        .collect(),
                ),
            ));
        }
        if let Some(q) = rotations {
            track.push((
                "rotations".into(),
                Json::Arr(
                    q.iter()
                        .map(|q| Json::Arr(q.iter().copied().map(Json::num).collect()))
                        .collect(),
                ),
            ));
        }
        Json::obj(vec![
            (
                "times".into(),
                Json::Arr(times.iter().copied().map(Json::num).collect()),
            ),
            ("tracks".into(), Json::Arr(vec![Json::obj(track)])),
            ("looping".into(), looping),
        ])
    }
    fn has_issue(report: &Json, code: &str) -> bool {
        report
            .get("issues")
            .unwrap()
            .as_arr()
            .unwrap()
            .iter()
            .any(|i| i.get("code").and_then(Json::as_str) == Some(code))
    }
    fn option(input: &mut Json, key: &str, value: Json) {
        if let Json::Obj(fields) = input {
            fields.retain(|(k, _)| k != key);
            fields.push((key.into(), value));
        }
    }
    fn z_rotation(angle: f64) -> [f64; 4] {
        [0.0, 0.0, (angle / 2.0).sin(), (angle / 2.0).cos()]
    }

    fn style_codes(report: &Json) -> Vec<String> {
        report
            .get("style")
            .and_then(Json::as_arr)
            .map(|a| {
                a.iter()
                    .filter_map(|n| {
                        n.get("code")
                            .and_then(Json::as_str)
                            .map(ToString::to_string)
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    #[test]
    fn style_notes_flag_mechanical_motion_and_only_when_asked() {
        // 30 fps: rest 4 samples, 12 samples at 1 m/s, dead stop, rest 1 s, then an eased move
        let times: Vec<f64> = (0..60).map(|i| f64::from(i) / 30.0).collect();
        let positions: Vec<[f64; 3]> = (0..60)
            .map(|i| {
                let x = match i {
                    0..=3 => 0.0,
                    4..=15 => f64::from(i - 3) / 30.0,
                    16..=45 => 0.4,
                    _ => {
                        let u = f64::from(i - 45) / 14.0;
                        0.4 + 0.4 * u * u * (3.0 - 2.0 * u)
                    }
                };
                [x, 0.0, 0.0]
            })
            .collect();
        let plain = animation_input(&times, Some(&positions), None, Json::Bool(false));
        let report = audit_animation_json(&plain).unwrap();
        assert!(report.get("style").is_none(), "style notes are opt-in");
        let mut asked = plain.clone();
        option(&mut asked, "style", Json::Bool(true));
        let report = audit_animation_json(&asked).unwrap();
        let codes = style_codes(&report);
        for want in ["LINEAR_MOTION", "ABRUPT_START", "ABRUPT_STOP", "DEAD_HOLD"] {
            assert!(
                codes.iter().any(|c| c == want),
                "{want} missing from {codes:?}"
            );
        }
        assert_eq!(
            report.get("valid"),
            Some(&Json::Bool(true)),
            "notes never fail the audit"
        );
        // one smooth eased move: no notes
        let eased: Vec<[f64; 3]> = times
            .iter()
            .map(|t| {
                let u = (t / times[59]).clamp(0.0, 1.0);
                [u * u * (3.0 - 2.0 * u), 0.0, 0.0]
            })
            .collect();
        let mut smooth = animation_input(&times, Some(&eased), None, Json::Bool(false));
        option(&mut smooth, "style", Json::Bool(true));
        let codes = style_codes(&audit_animation_json(&smooth).unwrap());
        assert!(codes.is_empty(), "{codes:?}");
    }

    #[test]
    fn animation_normal_and_sign_equivalence() {
        let a = z_rotation(0.5);
        let report = audit_animation_json(&animation_input(
            &[0.0, 1.0],
            Some(&[[0.0; 3]; 2]),
            Some(&[a, a.map(|v| -v)]),
            Json::Bool(true),
        ))
        .unwrap();
        assert_eq!(report.get("valid"), Some(&Json::Bool(true)));
        assert!(has_issue(&report, "QUATERNION_SIGN_FLIP"));
        assert!(!has_issue(&report, "LOOP_ROTATION"));
        assert!(!has_issue(&report, "LOOP_ANGULAR_VELOCITY"));
        assert_eq!(report.get("frame_count"), Some(&Json::num(2.0)));
        assert_eq!(report.get("track_count"), Some(&Json::num(1.0)));
    }

    #[test]
    fn animation_bad_numeric_samples_are_safe() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
            let report = audit_animation_json(&animation_input(
                &[0.0, bad],
                Some(&[[bad, 0.0, 0.0], [0.0; 3]]),
                Some(&[[bad, 0.0, 0.0, 1.0], [0.0; 4]]),
                Json::Bool(true),
            ))
            .unwrap();
            for code in [
                "TIME_NONFINITE",
                "POSITION_NONFINITE",
                "QUATERNION_NONFINITE",
                "QUATERNION_ZERO",
            ] {
                assert!(has_issue(&report, code), "{code}");
            }
            assert_eq!(report.get("valid"), Some(&Json::Bool(false)));
            assert!(!has_issue(&report, "LOOP_ANGULAR_VELOCITY"));
        }
        let report = audit_animation_json(&animation_input(
            &[0.0, 1.0],
            None,
            Some(&[[0.0, 0.0, 0.0, 2.0]; 2]),
            Json::Bool(true),
        ))
        .unwrap();
        assert!(has_issue(&report, "QUATERNION_UNNORMALIZED"));
        assert!(!has_issue(&report, "LOOP_ROTATION"));
    }

    #[test]
    fn animation_rejects_shapes_types_and_options() {
        let base = animation_input(&[0.0, 1.0], Some(&[[0.0; 3]; 2]), None, Json::Bool(false));
        for value in [
            Json::Null,
            Json::Bool(true),
            Json::s("x"),
            Json::Arr(vec![]),
        ] {
            assert!(audit_animation_json(&value).is_err());
        }
        for (key, value) in [
            ("tracks", Json::Arr(vec![])),
            ("tracks", Json::Arr(vec![Json::Null])),
            (
                "tracks",
                Json::Arr(vec![Json::obj(vec![("name".into(), Json::s("x"))])]),
            ),
            ("times", Json::Arr(vec![Json::num(0.0)])),
            ("times", Json::Arr(vec![Json::num(0.0), Json::s("1")])),
            ("looping", Json::num(1.0)),
        ] {
            let mut input = base.clone();
            option(&mut input, key, value);
            assert!(audit_animation_json(&input).is_err());
        }
        for key in [
            "position_tolerance",
            "rotation_tolerance",
            "velocity_tolerance",
        ] {
            for value in [
                Json::Null,
                Json::Bool(false),
                Json::s("0"),
                Json::num(-1.0),
                Json::num(f64::NAN),
                Json::num(f64::INFINITY),
                Json::num(f64::MAX),
            ] {
                let mut input = base.clone();
                option(&mut input, key, value);
                assert!(audit_animation_json(&input).is_err(), "{key}");
            }
        }
        assert!(audit_animation_json(&animation_input(
            &[0.0, 1.0],
            Some(&[[0.0; 3]]),
            None,
            Json::Bool(false)
        ))
        .is_err());
        assert!(audit_animation_json(&animation_input(
            &[0.0, 1.0],
            None,
            Some(&[[0.0; 4]; 3]),
            Json::Bool(false)
        ))
        .is_err());
        for channel in ["positions", "rotations"] {
            for value in [
                Json::Null,
                Json::Arr(vec![Json::Arr(vec![]); 2]),
                Json::Arr(vec![Json::s("bad"); 2]),
                Json::Arr(vec![
                    Json::Arr(vec![
                        Json::Bool(true);
                        if channel == "positions" {
                            3
                        } else {
                            4
                        }
                    ]);
                    2
                ]),
            ] {
                let mut input = base.clone();
                option(
                    &mut input,
                    "tracks",
                    Json::Arr(vec![Json::obj(vec![
                        ("name".into(), Json::s("x")),
                        (channel.into(), value),
                    ])]),
                );
                assert!(audit_animation_json(&input).is_err());
            }
        }
    }

    #[test]
    fn animation_times_and_endpoint_limits() {
        for times in [[1.0, 1.0], [1.0, 0.0]] {
            let report = audit_animation_json(&animation_input(
                &times,
                Some(&[[0.0; 3]; 2]),
                None,
                Json::Bool(true),
            ))
            .unwrap();
            assert!(has_issue(&report, "TIME_NOT_INCREASING"));
        }
        let mut input = animation_input(
            &[0.0, 1.0],
            Some(&[[0.0; 3], [0.001, 0.0, 0.0]]),
            Some(&[z_rotation(0.0), z_rotation(0.5)]),
            Json::Bool(true),
        );
        let report = audit_animation_json(&input).unwrap();
        assert!(!has_issue(&report, "LOOP_POSITION"));
        assert!(has_issue(&report, "LOOP_ROTATION"));
        option(&mut input, "position_tolerance", Json::num(0.0));
        option(&mut input, "rotation_tolerance", Json::num(1.0));
        let report = audit_animation_json(&input).unwrap();
        assert!(has_issue(&report, "LOOP_POSITION"));
        assert!(!has_issue(&report, "LOOP_ROTATION"));
        option(&mut input, "looping", Json::Bool(false));
        assert_eq!(
            audit_animation_json(&input).unwrap().get("valid"),
            Some(&Json::Bool(true))
        );
    }

    #[test]
    fn animation_velocity_seams_use_dt_and_direction() {
        let p = [[0.0; 3], [1.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0; 3]];
        let q = [
            z_rotation(0.0),
            z_rotation(0.2),
            z_rotation(-0.4),
            z_rotation(0.0),
        ];
        let mut input =
            animation_input(&[0.0, 1.0, 2.0, 4.0], Some(&p), Some(&q), Json::Bool(true));
        let report = audit_animation_json(&input).unwrap();
        assert!(!has_issue(&report, "LOOP_LINEAR_VELOCITY"));
        assert!(!has_issue(&report, "LOOP_ANGULAR_VELOCITY"));
        // Independently changing every other quaternion sign preserves seam results.
        let flipped = [q[0], q[1].map(|v| -v), q[2], q[3].map(|v| -v)];
        let report = audit_animation_json(&animation_input(
            &[0.0, 1.0, 2.0, 4.0],
            Some(&p),
            Some(&flipped),
            Json::Bool(true),
        ))
        .unwrap();
        assert!(!has_issue(&report, "LOOP_ANGULAR_VELOCITY"));
        option(
            &mut input,
            "times",
            Json::Arr([0.0, 1.0, 2.0, 3.0].into_iter().map(Json::num).collect()),
        );
        let report = audit_animation_json(&input).unwrap();
        assert!(has_issue(&report, "LOOP_LINEAR_VELOCITY"));
        assert!(has_issue(&report, "LOOP_ANGULAR_VELOCITY"));
        assert_eq!(report.get("valid"), Some(&Json::Bool(true)));
        option(&mut input, "velocity_tolerance", Json::num(1.0));
        assert!(!has_issue(
            &audit_animation_json(&input).unwrap(),
            "LOOP_LINEAR_VELOCITY"
        ));
        let opposite = [
            z_rotation(0.0),
            z_rotation(0.2),
            z_rotation(0.4),
            z_rotation(0.0),
        ];
        let report = audit_animation_json(&animation_input(
            &[0.0, 1.0, 2.0, 4.0],
            None,
            Some(&opposite),
            Json::Bool(true),
        ))
        .unwrap();
        assert!(has_issue(&report, "LOOP_ANGULAR_VELOCITY"));
        let a = animation_angular_velocity(z_rotation(0.0), [1.0, 0.0, 0.0, 0.0], 1.0);
        let b = animation_angular_velocity(z_rotation(0.0), [-1.0, 0.0, 0.0, 0.0], 1.0);
        assert_eq!(a, b);
    }

    #[test]
    fn human_preset_scores_100() {
        let rig = presets::human("hero");
        let rep = audit_rig(&rig, None);
        assert_eq!(rep.score, 100, "{:?}", rep.gates);
        assert_eq!(rep.passed, rep.total);
    }

    #[test]
    fn audit_catches_over_four_influences() {
        let rig = presets::human("hero");
        let bad_w = vec![vec![
            ("a".into(), 0.2),
            ("b".into(), 0.2),
            ("c".into(), 0.2),
            ("d".into(), 0.2),
            ("e".into(), 0.2),
        ]];
        let rep = audit_rig(&rig, Some(&bad_w));
        assert!(rep.score < 100);
        assert!(!rep.recommendations.is_empty());
    }

    fn bounding_box_mesh(rig: &RigDef, pad: f32) -> MetricMesh {
        let bones = metric_bones(rig);
        let mut lo = bones[0].head;
        let mut hi = bones[0].head;
        for b in &bones {
            for p in [b.head, b.tail] {
                lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
                hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
            }
        }
        let pad = Vec3::new(pad, pad, pad);
        let (lo, hi) = (lo - pad, hi + pad);
        let c = |x: bool, y: bool, z: bool| {
            Vec3::new(
                if x { hi.x } else { lo.x },
                if y { hi.y } else { lo.y },
                if z { hi.z } else { lo.z },
            )
        };
        MetricMesh {
            positions: vec![
                c(false, false, false),
                c(true, false, false),
                c(true, true, false),
                c(false, true, false),
                c(false, false, true),
                c(true, false, true),
                c(true, true, true),
                c(false, true, true),
            ],
            triangles: vec![
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [2, 3, 7],
                [2, 7, 6],
                [1, 2, 6],
                [1, 6, 5],
                [0, 4, 7],
                [0, 7, 3],
            ],
        }
    }

    #[test]
    fn skintokens_gates_pass_on_enclosing_mesh_and_same_reference() {
        let rig = presets::human("hero");
        let mesh = bounding_box_mesh(&rig, 0.05);
        let root = metric_bones(&rig)
            .into_iter()
            .find(|b| b.parent.is_none())
            .unwrap()
            .name;
        let weights: Vec<VertexWeights> = mesh
            .positions
            .iter()
            .map(|_| vec![(root.clone(), 1.0)])
            .collect();
        let rep = audit_rig_with(
            &rig,
            &AuditInputs {
                weights: Some(&weights),
                mesh: Some(&mesh),
                reference: Some(&rig),
                thresholds: MetricThresholds::default(),
            },
        );
        for id in [
            "G7_skin_active_support",
            "G8_bone_containment",
            "G9_deformation_smoothness",
            "G10_reference_chamfer",
        ] {
            let g = rep.gates.iter().find(|g| g.id == id).unwrap();
            assert!(g.pass, "{id}: {}", g.detail);
        }
        assert_eq!(rep.score, 100, "{:?}", rep.gates);
    }

    #[test]
    fn skintokens_gates_flag_bad_evidence() {
        let rig = presets::human("hero");
        // A tiny box far from the skeleton: bones are outside.
        let mut mesh = bounding_box_mesh(&rig, 0.05);
        for p in &mut mesh.positions {
            *p = *p * 0.01 + Vec3::new(50.0, 0.0, 0.0);
        }
        let weights: Vec<VertexWeights> = mesh
            .positions
            .iter()
            .map(|_| vec![("ghost".to_string(), 0.05)])
            .collect();
        let mut moved = rig.clone();
        for b in &mut moved.bones {
            b.head = b.head + Vec3::new(1.0, 0.0, 0.0);
            b.tail = b.tail + Vec3::new(1.0, 0.0, 0.0);
        }
        let rep = audit_rig_with(
            &rig,
            &AuditInputs {
                weights: Some(&weights),
                mesh: Some(&mesh),
                reference: Some(&moved),
                thresholds: MetricThresholds::default(),
            },
        );
        for id in [
            "G7_skin_active_support",
            "G8_bone_containment",
            "G9_deformation_smoothness",
            "G10_reference_chamfer",
        ] {
            let g = rep.gates.iter().find(|g| g.id == id).unwrap();
            assert!(!g.pass, "{id} should fail: {}", g.detail);
        }
        assert!(rep.recommendations.len() >= 4);
    }

    #[test]
    fn kinematic_clip_auditor_detects_all_four_anomalies_and_respects_cuts() {
        let limb = LimbChainMeta {
            name: "leg.l".into(),
            kind: LimbKind::Leg,
            root_bone: "hip.l".into(),
            mid_bone: "knee.l".into(),
            end_bone: "foot.l".into(),
            target_bone: None,
            upper_len: 0.45,
            lower_len: 0.45,
            bend_hint: Vec3::new(0.0, -1.0, 0.0), // knee bends forward (-Y)
        };
        let frame = |hip: Vec3, knee: Vec3, foot: Vec3, hand: Vec3| {
            let mut m = std::collections::BTreeMap::new();
            m.insert("hip.l".to_string(), hip);
            m.insert("knee.l".to_string(), knee);
            m.insert("foot.l".to_string(), foot);
            m.insert("hand.l".to_string(), hand);
            m
        };
        // Clean clip: planted foot, knee forward (-Y), within reach, smooth hand.
        let clean_frames = vec![
            frame(
                Vec3::new(0.1, 0.0, 0.85),
                Vec3::new(0.1, -0.08, 0.43),
                Vec3::new(0.1, 0.0, 0.0),
                Vec3::new(0.3, 0.0, 1.0),
            ),
            frame(
                Vec3::new(0.1, -0.02, 0.85),
                Vec3::new(0.1, -0.09, 0.43),
                Vec3::new(0.1, 0.0, 0.0),
                Vec3::new(0.3, -0.02, 1.01),
            ),
        ];
        let clean = audit_kinematic_clip(&KinematicClipInput {
            frames: clean_frames.clone(),
            feet: vec!["foot.l".into()],
            end_effectors: vec!["foot.l".into(), "hand.l".into()],
            limbs: vec![limb.clone()],
            config: KinematicAuditConfig::default(),
        })
        .unwrap();
        assert!(clean.ok, "{:?}", clean.issues);
        assert_eq!(clean.issue_count, 0);

        // Anomalous clip:
        // Frame 1: foot slides 0.08m in XY while on ground.
        // Frame 2: knee flips backward (+Y).
        // Frame 3: IK over-reach (hip-to-foot = 1.10m > 0.90 + 0.015).
        // Frame 4: hand teleports 0.80m on non-cut frame.
        // Frame 5: hand teleports 0.80m on a declared cut frame -> must NOT be flagged!
        let bad_frames = vec![
            clean_frames[0].clone(),
            frame(
                Vec3::new(0.1, -0.05, 0.85),
                Vec3::new(0.1, -0.10, 0.43),
                Vec3::new(0.1, -0.08, 0.01), // foot slide 0.08m
                Vec3::new(0.3, -0.02, 1.0),
            ),
            frame(
                Vec3::new(0.1, -0.05, 0.85),
                Vec3::new(0.1, 0.12, 0.43), // knee bends +Y (backward flip!)
                Vec3::new(0.1, -0.08, 0.01),
                Vec3::new(0.3, -0.03, 1.0),
            ),
            frame(
                Vec3::new(0.1, -0.05, 1.15), // hip raised -> 1.14m > 0.915m over-reach
                Vec3::new(0.1, -0.08, 0.60),
                Vec3::new(0.1, -0.08, 0.01),
                Vec3::new(0.3, -0.04, 1.0),
            ),
            frame(
                Vec3::new(0.1, -0.05, 0.85),
                Vec3::new(0.1, -0.10, 0.43),
                Vec3::new(0.1, -0.08, 0.01),
                Vec3::new(0.3, -0.84, 1.0), // hand teleport 0.80m on non-cut frame
            ),
            frame(
                Vec3::new(0.1, -0.05, 0.85),
                Vec3::new(0.1, -0.10, 0.43),
                Vec3::new(0.1, -0.08, 0.01),
                Vec3::new(0.3, 0.0, 1.0), // hand teleport on cut frame 5 -> ignored
            ),
        ];
        let cfg = KinematicAuditConfig {
            cut_frames: vec![5],
            ..KinematicAuditConfig::default()
        };
        let report = audit_kinematic_clip(&KinematicClipInput {
            frames: bad_frames,
            feet: vec!["foot.l".into()],
            end_effectors: vec!["foot.l".into(), "hand.l".into()],
            limbs: vec![limb],
            config: cfg,
        })
        .unwrap();
        assert!(!report.ok);
        assert!(report
            .issues
            .iter()
            .any(|i| i.kind == KinematicIssueKind::FootSliding && i.frame == 1));
        assert!(report
            .issues
            .iter()
            .any(|i| i.kind == KinematicIssueKind::JointInversion && i.frame == 2));
        assert!(report
            .issues
            .iter()
            .any(|i| i.kind == KinematicIssueKind::IkOverReach && i.frame == 3));
        assert!(report
            .issues
            .iter()
            .any(|i| i.kind == KinematicIssueKind::VelocityJump
                && i.frame == 4
                && i.bone == "hand.l"));
        assert!(
            !report
                .issues
                .iter()
                .any(|i| i.kind == KinematicIssueKind::VelocityJump && i.frame == 5),
            "cut frame 5 must skip frame-to-frame jump checks"
        );

        // JSON adapter roundtrip.
        let j = crate::json::parse(
            r#"{
                "fps": 30,
                "ground_z": 0.0,
                "feet": ["foot.l"],
                "frames": [
                    {"foot.l": [0.1, 0.0, 0.0]},
                    {"foot.l": [0.1, -0.06, 0.0]}
                ]
            }"#,
        )
        .unwrap();
        let jr = audit_clip_json(&j).unwrap();
        assert_eq!(jr.get("ok"), Some(&Json::Bool(false)));
        assert_eq!(
            jr.get("summary")
                .and_then(|s| s.get("foot_sliding"))
                .and_then(Json::as_f64),
            Some(1.0)
        );
    }

    #[test]
    fn part_coverage_audits_symmetry_and_secondary_springs() {
        let human = presets::human("hero");
        let rep = audit_rig(&human, None);
        assert!(rep.part_coverage.all_parts_symmetric);
        assert!(rep.part_coverage.counts_by_part["left_arm"] > 0);
        assert_eq!(
            rep.part_coverage.counts_by_part["left_arm"],
            rep.part_coverage.counts_by_part["right_arm"]
        );
        assert_eq!(
            rep.part_coverage.counts_by_part["left_leg"],
            rep.part_coverage.counts_by_part["right_leg"]
        );

        let dog = presets::dog("rex");
        let dog_parts = audit_rig_parts(&dog);
        assert!(dog_parts.counts_by_part["tail"] == 4);
        assert!(!dog_parts.spring_chains.is_empty());

        // Asymmetric custom bone list flags asymmetry in symmetry breakdown.
        let asym = classify_parts_json(
            &crate::json::parse(
                r#"["root.x", "arm_stretch.l", "J_Sec_Hair1_01", "J_Sec_Hair1_02"]"#,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(asym.get("all_parts_symmetric"), Some(&Json::Bool(false)));
        assert_eq!(asym.get("spring_chain_count"), Some(&Json::num(1.0)));
    }
}
