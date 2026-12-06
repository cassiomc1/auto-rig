// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Quick Rig (SPEC section 10): detect limbs in an existing skinned
//! skeleton and convert it to this addon's naming/rig conventions.
//!
//! Modes: Convert (rename skeleton bones + vertex groups), Preserve (keep
//! the base skeleton, add a control rig on top — host-side), Animation
//! (bake existing animation), Bind Only / Remap. This module implements the
//! host-independent detection and name conversion used by all modes.

use crate::naming::{normalize_for_mapping, split_side};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuickRigMode {
    Convert,
    Preserve,
    Animation,
    RemapOnly,
}

impl QuickRigMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            QuickRigMode::Convert => "Convert",
            QuickRigMode::Preserve => "Preserve",
            QuickRigMode::Animation => "Animation",
            QuickRigMode::RemapOnly => "Bind Only (Remap)",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct QuickRigReport {
    /// (existing bone name, addon deform bone name)
    pub mapped: Vec<(String, String)>,
    /// Existing bones with no addon equivalent (kept as orphans in hosts).
    pub orphans: Vec<String>,
    /// Limb kinds detected (arm, leg, spine, head, fingers, tail, ...).
    pub limbs_detected: Vec<String>,
    /// Twist scheme recommendation per limb (proximal/distal) — SPEC §10.
    pub twist_scheme: Vec<(String, String)>,
}

fn detect_side(name: &str) -> Option<char> {
    let lower = name.to_lowercase();
    if lower.starts_with("left")
        || lower.ends_with("_l")
        || lower.ends_with(".l")
        || lower.contains("left")
    {
        Some('l')
    } else if lower.starts_with("right")
        || lower.ends_with("_r")
        || lower.ends_with(".r")
        || lower.contains("right")
    {
        Some('r')
    } else if name.ends_with(".x") {
        Some('x')
    } else {
        None
    }
}

/// Convert an existing skeleton bone name to addon deform naming.
/// Returns None when there is no known equivalent (orphan bone).
pub fn convert_name(existing: &str) -> Option<String> {
    let norm = normalize_for_mapping(existing);
    let side = detect_side(existing);
    let suffix = match side {
        Some('l') => ".l",
        Some('r') => ".r",
        Some('x') => ".x",
        None => "",
        _ => "",
    };
    let with_side = |base: &str| -> String { format!("{base}{suffix}") };
    let finger_norm = finger_match_name(&norm);
    // Core name with Left/Right stripped (side is re-applied via suffix):
    // "leftupleg" -> "upleg", "lefthand" -> "hand", "leftarm" -> "arm".
    let core = norm
        .strip_prefix("left")
        .or_else(|| norm.strip_prefix("right"))
        .unwrap_or(norm.as_str())
        .to_string();
    Some(match core.as_str() {
        "hips" | "pelvis" | "root" => with_side_center("root"),
        "spine" | "spine1" => with_side_center("spine_01"),
        "spine2" | "chest" => with_side_center("spine_02"),
        "spine3" | "upperchest" => with_side_center("spine_03"),
        "neck" | "neck1" => with_side_center("neck"),
        "head" => with_side_center("head"),
        "clavicle" | "shoulder" => with_side("shoulder"),
        "upperarm" | "arm" | "armstretch" => with_side("arm_stretch"),
        "lowerarm" | "forearm" | "forearmstretch" => with_side("forearm_stretch"),
        "hand" => with_side("hand"),
        "upperleg" | "upleg" | "thigh" | "thighstretch" => with_side("thigh_stretch"),
        "lowerleg" | "leg" | "calf" | "legstretch" => with_side("leg_stretch"),
        "foot" => with_side("foot"),
        "toes" | "toe" | "ball" => with_side("toes_01"),
        // Fingers: thumb/index/middle/ring/pinky + digit.
        _ if finger_norm.starts_with("thumb") => with_side(&finger_name(
            "thumb",
            finger_norm.strip_prefix("thumb").unwrap_or(""),
        )),
        _ if finger_norm.starts_with("index") => with_side(&finger_name(
            "index",
            finger_norm.strip_prefix("index").unwrap_or(""),
        )),
        _ if finger_norm.starts_with("middle") => with_side(&finger_name(
            "middle",
            finger_norm.strip_prefix("middle").unwrap_or(""),
        )),
        _ if finger_norm.starts_with("ring") => with_side(&finger_name(
            "ring",
            finger_norm.strip_prefix("ring").unwrap_or(""),
        )),
        _ if finger_norm.starts_with("pinky") || finger_norm.starts_with("little") => {
            let rest = finger_norm
                .strip_prefix("pinky")
                .or_else(|| finger_norm.strip_prefix("little"))
                .unwrap_or("");
            with_side(&finger_name("pinky", rest))
        }
        // Tail chains.
        n if n.starts_with("tail") => {
            let digits: String = n[4..].chars().filter(|c| c.is_ascii_digit()).collect();
            let idx: u32 = digits.parse().unwrap_or(1);
            format!("tail_{idx:02}.x")
        }
        "jaw" | "jawbone" => with_side_center("jawbone"),
        "eye" | "eyeball" => with_side("eye"),
        _ => return None,
    })
}

fn with_side_center(base: &str) -> String {
    format!("{base}.x")
}

fn finger_name(finger: &str, rest: &str) -> String {
    // Parse the full digit run ("02" -> 2, "1" -> 1), defaulting to 1.
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let idx: u32 = digits.parse().unwrap_or(1);
    format!("{finger}{}", if idx == 0 { 1 } else { idx })
}

/// Strip "left"/"right"/"hand" prefixes before finger matching, so
/// `LeftHandThumb1` and `index_02_r` both resolve.
fn finger_match_name(norm: &str) -> String {
    let mut s = norm
        .strip_prefix("left")
        .or_else(|| norm.strip_prefix("right"))
        .unwrap_or(norm)
        .to_string();
    if let Some(r) = s.strip_prefix("hand") {
        s = r.to_string();
    }
    s
}

/// Classify a (converted) deform bone into a limb kind.
pub fn limb_kind(deform_name: &str) -> Option<&'static str> {
    let (mut base, _) = split_side(deform_name);
    if let Some(rest) = base.strip_prefix("c_") {
        base = rest.to_string();
    }
    let b = base.as_str();
    if b.starts_with("spine") || b == "root" {
        Some("spine")
    } else if b == "neck" || b == "head" || b == "jawbone" || b == "eye" {
        Some("head")
    } else if b.starts_with("thumb")
        || b.starts_with("index")
        || b.starts_with("middle")
        || b.starts_with("ring")
        || b.starts_with("pinky")
    {
        Some("fingers")
    } else if b.starts_with("arm") || b.starts_with("forearm") || b == "hand" || b == "shoulder" {
        Some("arm")
    } else if b.starts_with("thigh")
        || b.starts_with("leg_")
        || b == "leg"
        || b == "foot"
        || b.starts_with("toes")
    {
        Some("leg")
    } else if b.starts_with("tail") {
        Some("tail")
    } else if b.starts_with("wing") || b.starts_with("feather") {
        Some("wings")
    } else if b.starts_with("ear") {
        Some("ears")
    } else {
        None
    }
}

/// Analyze an existing skeleton: map every bone, collect orphans, detect
/// limbs, and recommend a twist scheme (proximal at shoulder/hip for arms
/// and legs; distal extras are named by SPEC §10).
pub fn analyze(bones: &[String]) -> QuickRigReport {
    let mut report = QuickRigReport::default();
    for bone in bones {
        match convert_name(bone) {
            Some(converted) => {
                if let Some(kind) = limb_kind(&converted) {
                    if !report.limbs_detected.iter().any(|k| k == kind) {
                        report.limbs_detected.push(kind.to_string());
                    }
                }
                report.mapped.push((bone.clone(), converted));
            }
            None => report.orphans.push(bone.clone()),
        }
    }
    if report.limbs_detected.iter().any(|k| k == "arm") {
        report
            .twist_scheme
            .push(("arm".into(), "proximal+distal".into()));
    }
    if report.limbs_detected.iter().any(|k| k == "leg") {
        report
            .twist_scheme
            .push(("leg".into(), "proximal+distal".into()));
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_mixamo_style_names() {
        // Hosts strip namespace prefixes (e.g. "mixamorig:") before calling;
        // the bare Mixamo names convert as follows.
        assert_eq!(convert_name("Hips").unwrap(), "root.x");
        assert_eq!(convert_name("Spine").unwrap(), "spine_01.x");
        assert_eq!(convert_name("LeftUpLeg").unwrap(), "thigh_stretch.l");
        assert_eq!(convert_name("LeftFoot").unwrap(), "foot.l");
    }

    #[test]
    fn converts_ue_style_names() {
        assert_eq!(convert_name("upperarm_l").unwrap(), "arm_stretch.l");
        assert_eq!(convert_name("lowerarm_r").unwrap(), "forearm_stretch.r");
        assert_eq!(convert_name("thigh_l").unwrap(), "thigh_stretch.l");
        assert_eq!(convert_name("calf_r").unwrap(), "leg_stretch.r");
        assert_eq!(convert_name("ball_l").unwrap(), "toes_01.l");
        assert_eq!(convert_name("pelvis").unwrap(), "root.x");
    }

    #[test]
    fn converts_fingers_and_tail() {
        assert_eq!(convert_name("LeftHandThumb1").unwrap(), "thumb1.l");
        assert_eq!(convert_name("index_02_r").unwrap(), "index2.r");
        assert_eq!(convert_name("tail_03").unwrap(), "tail_03.x");
    }

    #[test]
    fn orphans_are_reported() {
        let bones: Vec<String> = [
            "Hips",
            "LeftArm",
            "LeftForeArm",
            "LeftHand",
            "WeaponSocket",
            "ponytail_01",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let report = analyze(&bones);
        assert!(report
            .mapped
            .iter()
            .any(|(a, b)| a == "LeftArm" && b == "arm_stretch.l"));
        assert!(
            report.orphans.contains(&"WeaponSocket".to_string()),
            "{:?}",
            report.orphans
        );
        assert!(report.limbs_detected.contains(&"arm".to_string()));
        assert!(report.limbs_detected.contains(&"spine".to_string()));
        assert!(!report.twist_scheme.is_empty());
        assert_eq!(convert_name("ponytail_01"), None);
    }

    #[test]
    fn limb_kinds() {
        assert_eq!(limb_kind("arm_stretch.l"), Some("arm"));
        assert_eq!(limb_kind("thigh_stretch.r"), Some("leg"));
        assert_eq!(limb_kind("index2.l"), Some("fingers"));
        assert_eq!(limb_kind("spine_02.x"), Some("spine"));
    }
}
