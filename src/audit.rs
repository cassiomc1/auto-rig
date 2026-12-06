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
use std::collections::HashSet;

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
        ])
    }
}

/// Audit a `RigDef` (and optional per-vertex weights) against production quality gates.
pub fn audit_rig(rig: &RigDef, weights: Option<&[VertexWeights]>) -> AuditReport {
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

    // G5: Multi-engine GLB export validation (dumal_gltf, lampiao_gltf, vrm_humanoid)
    let mut export_errors = Vec::new();
    for pname in ["dumal_gltf", "lampiao_gltf", "vrm_humanoid"] {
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
            "dumal_gltf, lampiao_gltf, vrm_humanoid valid (0 errors)".into()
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

    let total = gates.len();
    let passed = gates.iter().filter(|g| g.pass).count();
    let score = if total == 0 {
        100
    } else {
        ((100.0 * passed as f32 / total as f32).round()) as u32
    };
    AuditReport {
        score,
        passed,
        total,
        gates,
        recommendations: recs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets;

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
}
