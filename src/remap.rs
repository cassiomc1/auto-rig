// SPDX-License-Identifier: GPL-3.0-or-later
//! Remap / retarget (SPEC section 7).
//!
//! Flow: validate target at rest -> Build Bones List (name heuristics +
//! presets) -> Auto-Scale -> In Place -> Redefine Rest Pose -> retarget by
//! world-space delta per bone in topological order:
//! `P_t = (P_s · R_s⁻¹) · R_t` where P is pose world matrix and R is rest.

use crate::mathx::Mat4;
use crate::naming::{normalize_for_mapping, split_side};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub struct BoneMapEntry {
    pub source: String,
    pub target: String,
    /// True when matched by heuristic/synonym table rather than exact name.
    pub heuristic: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoleMode {
    Absolute,
    RelativeTarget,
    RelativeChain,
    IkWorldSpace,
}

impl PoleMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            PoleMode::Absolute => "Absolute",
            PoleMode::RelativeTarget => "Relative: Target",
            PoleMode::RelativeChain => "Relative: Chain",
            PoleMode::IkWorldSpace => "IK World Space",
        }
    }
    pub fn parse(s: &str) -> Option<PoleMode> {
        match s {
            "Absolute" => Some(PoleMode::Absolute),
            "Relative: Target" => Some(PoleMode::RelativeTarget),
            "Relative: Chain" => Some(PoleMode::RelativeChain),
            "IK World Space" => Some(PoleMode::IkWorldSpace),
            _ => None,
        }
    }
}

/// Synonym groups keyed by canonical normalized name. Covers common
/// retarget sources (Mixamo-style `Hips`, `LeftArm`, UE `pelvis`, ...).
fn synonym_of(normalized: &str) -> Option<&'static str> {
    Some(match normalized {
        "hips" | "pelvis" => "root",
        "spine" | "spine1" => "spine01",
        "spine2" | "chest" => "spine02",
        "spine3" => "spine03",
        "upperchest" => "spine03",
        "neck1" => "neck",
        "leftuparm" | "leftarm" | "upperarm" => "arm",
        "leftforearm" | "lowerarm" | "forearm" => "forearm",
        "lefthand" | "hand" => "hand",
        "leftupleg" | "leftthigh" | "upperleg" => "thigh",
        "leftleg" | "lowerleg" | "calf" | "shin" => "leg",
        "leftfoot" | "foot" => "foot",
        "lefttoe" | "lefttoes" | "toes" | "ball" => "toes01",
        _ => return None,
    })
}

fn side_key(name: &str) -> String {
    let (base, _side) = split_side(name);
    let lowered = base.to_lowercase();
    let side = if lowered.starts_with("left") || lowered.contains("_l") || name.ends_with(".l") {
        "l"
    } else if lowered.starts_with("right") || lowered.contains("_r") || name.ends_with(".r") {
        "r"
    } else {
        "x"
    };
    let norm = normalize_for_mapping(name);
    format!("{norm}.{side}")
}

fn canonical_key(name: &str) -> String {
    let (base, _side) = split_side(name);
    let lowered = base.to_lowercase();
    let side = if lowered.starts_with("left") || lowered.contains("_l") || name.ends_with(".l") {
        "l"
    } else if lowered.starts_with("right") || lowered.contains("_r") || name.ends_with(".r") {
        "r"
    } else {
        "x"
    };
    let norm = normalize_for_mapping(name);
    // Strip Left/Right prefixes before synonym lookup (side is in the key):
    // "rightarm.r" and "leftarm.l" canonicalize to "arm.r" / "arm.l".
    let stripped = norm
        .strip_prefix("left")
        .or_else(|| norm.strip_prefix("right"))
        .unwrap_or(norm.as_str());
    let canon = synonym_of(stripped).unwrap_or(stripped);
    format!("{canon}.{side}")
}

/// Auto-map source bones onto target bones by normalized name + synonyms.
/// Returns (mapping, unmapped source bones) in source order.
pub fn auto_map(
    source_bones: &[String],
    target_bones: &[String],
) -> (Vec<BoneMapEntry>, Vec<String>) {
    let mut targets: HashMap<String, String> = HashMap::new();
    for t in target_bones {
        targets.entry(canonical_key(t)).or_insert_with(|| t.clone());
        targets.entry(side_key(t)).or_insert_with(|| t.clone());
    }
    let mut mapping = Vec::new();
    let mut unmapped = Vec::new();
    for s in source_bones {
        if target_bones.contains(s) {
            mapping.push(BoneMapEntry {
                source: s.clone(),
                target: s.clone(),
                heuristic: false,
            });
            continue;
        }
        let key = canonical_key(s);
        let key2 = side_key(s);
        if let Some(t) = targets.get(&key).or_else(|| targets.get(&key2)) {
            mapping.push(BoneMapEntry {
                source: s.clone(),
                target: t.clone(),
                heuristic: true,
            });
        } else {
            unmapped.push(s.clone());
        }
    }
    (mapping, unmapped)
}

/// World-delta retarget for one bone: `P_t = (P_s · R_s⁻¹) · R_t`.
pub fn retarget_matrix(source_pose: Mat4, source_rest: Mat4, target_rest: Mat4) -> Mat4 {
    source_pose.mul(source_rest.inverse()).mul(target_rest)
}

/// Uniform auto-scale factor between source and target rest heights
/// (hip/root world Y-or-Z extent). Uses the root translation delta:
/// `scale = |target_root| / |source_root|` on the dominant axis.
pub fn auto_scale(source_root_rest: Mat4, target_root_rest: Mat4) -> f32 {
    let s = translation_of(source_root_rest);
    let t = translation_of(target_root_rest);
    let dominant = |v: crate::mathx::Vec3| v.x.abs().max(v.y.abs()).max(v.z.abs());
    let (sd, td) = (dominant(s), dominant(t));
    if sd < 1e-6 {
        1.0
    } else {
        td / sd
    }
}

pub fn translation_of(m: Mat4) -> crate::mathx::Vec3 {
    crate::mathx::Vec3::new(m.m[3], m.m[7], m.m[11])
}

/// Apply a bone mapping to posed source world matrices.
/// `sources` are processed in the given (topological) order; results are
/// (target bone, target pose world matrix) in the same order.
pub fn apply_retarget(
    mapping: &[BoneMapEntry],
    source_pose: &HashMap<String, Mat4>,
    source_rest: &HashMap<String, Mat4>,
    target_rest: &HashMap<String, Mat4>,
) -> Vec<(String, Mat4)> {
    let mut out = Vec::new();
    for entry in mapping {
        if let (Some(p), Some(rs), Some(rt)) = (
            source_pose.get(&entry.source),
            source_rest.get(&entry.source),
            target_rest.get(&entry.target),
        ) {
            out.push((entry.target.clone(), retarget_matrix(*p, *rs, *rt)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mathx::Vec3;

    #[test]
    fn auto_map_matches_synonyms_and_sides() {
        let targets: Vec<String> = [
            "root.x",
            "spine_01.x",
            "arm_stretch.l",
            "forearm_stretch.l",
            "hand.l",
            "arm_stretch.r",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let sources: Vec<String> = [
            "Hips",
            "Spine",
            "LeftArm",
            "LeftForeArm",
            "LeftHand",
            "RightArm",
            "UnknownBone",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let (map, unmapped) = auto_map(&sources, &targets);
        let get = |s: &str| {
            map.iter()
                .find(|e| e.source == s)
                .map(|e| e.target.as_str())
        };
        assert_eq!(get("Hips"), Some("root.x"));
        assert_eq!(get("Spine"), Some("spine_01.x"));
        assert_eq!(get("LeftArm"), Some("arm_stretch.l"));
        assert_eq!(get("RightArm"), Some("arm_stretch.r"));
        assert_eq!(get("LeftHand"), Some("hand.l"));
        assert_eq!(unmapped, vec!["UnknownBone".to_string()]);
    }

    #[test]
    fn auto_map_exact_names_not_heuristic() {
        let (map, _) = auto_map(&["root.x".into()], &["root.x".into()]);
        assert_eq!(map.len(), 1);
        assert!(!map[0].heuristic);
    }

    #[test]
    fn identity_retarget_returns_target_rest() {
        let rest_s = Mat4::translation(Vec3::new(0.0, 0.0, 1.0));
        let rest_t = Mat4::translation(Vec3::new(0.0, 0.0, 2.0));
        // Source posed exactly at its rest pose -> target at its rest pose.
        let out = retarget_matrix(rest_s, rest_s, rest_t);
        for i in 0..16 {
            assert!((out.m[i] - rest_t.m[i]).abs() < 1e-5, "idx {i}");
        }
    }

    #[test]
    fn retarget_transfers_translation_delta() {
        let rest_s = Mat4::translation(Vec3::new(0.0, 0.0, 1.0));
        let pose_s = Mat4::translation(Vec3::new(0.5, 0.0, 1.2));
        let rest_t = Mat4::translation(Vec3::new(0.0, 0.0, 2.0));
        let out = retarget_matrix(pose_s, rest_s, rest_t);
        let t = translation_of(out);
        assert!(
            (t.x - 0.5).abs() < 1e-5 && (t.z - 2.2).abs() < 1e-5,
            "{t:?}"
        );
    }

    #[test]
    fn pole_modes_roundtrip() {
        for mode in [
            PoleMode::Absolute,
            PoleMode::RelativeTarget,
            PoleMode::RelativeChain,
            PoleMode::IkWorldSpace,
        ] {
            assert_eq!(PoleMode::parse(mode.as_str()), Some(mode));
        }
    }
}
