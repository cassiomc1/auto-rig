// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Facial rig derivation (SPEC section 8).
//!
//! Modes: Bones, Shape Keys, or Mixed; features are individually
//! toggleable (Eyebrows, Eyes, Ears, Nose, Lips, Tongue, Teeth, Chin).
//! This module derives the bone set and the shape-key/driver names a host
//! realizes; blink is a pose over the eyelid bones (host-side).

use crate::mathx::Vec3;
use crate::rigdef::{FacialSettings, RigDef};
use crate::skeleton::{BoneKind, SkeletonBone};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FacialMode {
    Bones,
    ShapeKeys,
    Mixed,
}

impl FacialMode {
    pub fn parse(s: &str) -> Option<FacialMode> {
        match s {
            "BONES" => Some(FacialMode::Bones),
            "SHAPE_KEYS" => Some(FacialMode::ShapeKeys),
            "MIXED" => Some(FacialMode::Mixed),
            _ => None,
        }
    }
}

fn has(settings: &FacialSettings, feature: &str) -> bool {
    settings.features.iter().any(|f| f == feature)
}

fn bone(name: &str, parent: &str, head: Vec3, tail: Vec3, kind: BoneKind) -> SkeletonBone {
    SkeletonBone {
        name: name.to_string(),
        parent: Some(parent.to_string()),
        head,
        tail,
        use_deform: kind == BoneKind::Deform,
        kind,
    }
}

/// Derive facial bones (deform + controls) from the head reference bone.
/// Positions are interpolated along the head segment with -Y offsets
/// (face front), so the layout follows the head bone of any RigDef.
pub fn derive_facial_bones(rig: &RigDef, settings: &FacialSettings) -> Vec<SkeletonBone> {
    if !settings.enabled {
        return Vec::new();
    }
    let mode = FacialMode::parse(&settings.mode).unwrap_or(FacialMode::Bones);
    if mode == FacialMode::ShapeKeys {
        return Vec::new();
    }
    let head = match rig.bone("head_ref.x") {
        Some(h) => h.clone(),
        None => return Vec::new(),
    };
    let seg = head.tail - head.head;
    let at = |t: f32, x: f32, y: f32| -> Vec3 { head.head + seg * t + Vec3::new(x, y, 0.0) };
    let mut out = Vec::new();

    // Skull block controls (mandible/mouth, mid-face, crown).
    out.push(bone(
        "c_skull_01.x",
        "c_head.x",
        at(0.05, 0.0, -0.04),
        at(0.18, 0.0, -0.06),
        BoneKind::Control,
    ));
    out.push(bone(
        "c_skull_02.x",
        "c_skull_01.x",
        at(0.35, 0.0, -0.05),
        at(0.55, 0.0, -0.05),
        BoneKind::Control,
    ));
    out.push(bone(
        "c_skull_03.x",
        "c_skull_02.x",
        at(0.65, 0.0, -0.02),
        at(0.95, 0.0, 0.0),
        BoneKind::Control,
    ));

    if has(settings, "Chin") || has(settings, "Lips") {
        out.push(bone(
            "jawbone.x",
            "head.x",
            at(0.02, 0.0, -0.01),
            at(0.10, 0.0, -0.07),
            BoneKind::Deform,
        ));
        out.push(bone(
            "c_jawbone.x",
            "c_skull_01.x",
            at(0.02, 0.0, -0.01),
            at(0.10, 0.0, -0.07),
            BoneKind::Control,
        ));
    }
    if has(settings, "Eyes") {
        for side in ['l', 'r'] {
            let sgn = if side == 'l' { 1.0 } else { -1.0 };
            let s = format!(".{side}");
            out.push(bone(
                &format!("eye{s}"),
                "head.x",
                at(0.50, 0.035 * sgn, -0.06),
                at(0.50, 0.035 * sgn, -0.10),
                BoneKind::Deform,
            ));
            out.push(bone(
                &format!("c_eye{s}"),
                "c_skull_02.x",
                at(0.50, 0.035 * sgn, -0.06),
                at(0.50, 0.035 * sgn, -0.10),
                BoneKind::Control,
            ));
            out.push(bone(
                &format!("eyelid_top{s}"),
                "eye",
                at(0.58, 0.035 * sgn, -0.085),
                at(0.60, 0.035 * sgn, -0.070),
                BoneKind::Deform,
            ));
            // Fix parent (name interpolation above used a literal).
            if let Some(b) = out.last_mut() {
                if b.name.starts_with("eyelid_top") {
                    b.parent = Some(format!("eye{s}"));
                }
            }
            out.push(bone(
                &format!("eyelid_bot{s}"),
                &format!("eye{s}"),
                at(0.42, 0.035 * sgn, -0.085),
                at(0.40, 0.035 * sgn, -0.070),
                BoneKind::Deform,
            ));
            out.push(bone(
                &format!("c_eyelid_top{s}"),
                "c_skull_02.x",
                at(0.58, 0.035 * sgn, -0.085),
                at(0.60, 0.035 * sgn, -0.070),
                BoneKind::Control,
            ));
        }
        out.push(bone(
            "c_eye_target.x",
            "c_head.x",
            at(0.50, 0.0, -0.06),
            at(0.50, 0.0, -0.30),
            BoneKind::Control,
        ));
    }
    if has(settings, "Eyebrows") {
        for side in ['l', 'r'] {
            let sgn = if side == 'l' { 1.0 } else { -1.0 };
            let s = format!(".{side}");
            out.push(bone(
                &format!("brow{s}"),
                "head.x",
                at(0.72, 0.020 * sgn, -0.080),
                at(0.72, 0.065 * sgn, -0.075),
                BoneKind::Deform,
            ));
            out.push(bone(
                &format!("c_brow{s}"),
                "c_skull_02.x",
                at(0.72, 0.020 * sgn, -0.080),
                at(0.72, 0.065 * sgn, -0.075),
                BoneKind::Control,
            ));
        }
    }
    if has(settings, "Lips") {
        out.push(bone(
            "lips_top.x",
            "head.x",
            at(0.16, -0.030, -0.090),
            at(0.16, 0.030, -0.090),
            BoneKind::Deform,
        ));
        out.push(bone(
            "lips_bottom.x",
            "jawbone.x",
            at(0.08, -0.030, -0.085),
            at(0.08, 0.030, -0.085),
            BoneKind::Deform,
        ));
        out.push(bone(
            "c_lips_top.x",
            "c_skull_01.x",
            at(0.16, -0.030, -0.090),
            at(0.16, 0.030, -0.090),
            BoneKind::Control,
        ));
        out.push(bone(
            "c_lips_bottom.x",
            "c_jawbone.x",
            at(0.08, -0.030, -0.085),
            at(0.08, 0.030, -0.085),
            BoneKind::Control,
        ));
    }
    if has(settings, "Tongue") {
        out.push(bone(
            "tongue.x",
            "jawbone.x",
            at(0.10, 0.0, -0.05),
            at(0.16, 0.0, -0.10),
            BoneKind::Deform,
        ));
    }
    if has(settings, "Teeth") {
        out.push(bone(
            "teeth_upper.x",
            "head.x",
            at(0.20, -0.025, -0.080),
            at(0.20, 0.025, -0.080),
            BoneKind::Deform,
        ));
        out.push(bone(
            "teeth_lower.x",
            "jawbone.x",
            at(0.12, -0.025, -0.075),
            at(0.12, 0.025, -0.075),
            BoneKind::Deform,
        ));
    }
    if has(settings, "Nose") {
        out.push(bone(
            "nose.x",
            "head.x",
            at(0.38, 0.0, -0.095),
            at(0.30, 0.0, -0.075),
            BoneKind::Deform,
        ));
    }
    if has(settings, "Ears") {
        for side in ['l', 'r'] {
            let sgn = if side == 'l' { 1.0 } else { -1.0 };
            let s = format!(".{side}");
            out.push(bone(
                &format!("ear{s}"),
                "head.x",
                at(0.48, 0.085 * sgn, 0.0),
                at(0.42, 0.095 * sgn, 0.0),
                BoneKind::Deform,
            ));
        }
    }
    out
}

/// Vowel mouth shapes for lip sync (Lips feature, Shape-Keys / Mixed modes), in the order a, i, u, e, o:
/// open "ah", spread "ee", rounded "oo", half-open "eh", rounded-open "oh". They match VRM 1.0's aa/ih/ou/ee/oh
/// visemes and the keys lampiao's `lipsync` writes by default (with `jaw_open`), so a sculpted head can be
/// driven from a voice recording and its English or Portuguese transcript without renaming.
pub const VISEME_SHAPE_KEYS: [&str; 5] = [
    "viseme_aa",
    "viseme_ih",
    "viseme_ou",
    "viseme_ee",
    "viseme_oh",
];

/// Shape-key names for Shape-Keys / Mixed modes (hosts create the keys and
/// TRANSFORMS drivers; corrective keys are keyed by relative bone angle).
pub fn facial_shape_keys(settings: &FacialSettings) -> Vec<String> {
    if !settings.enabled {
        return Vec::new();
    }
    let mode = FacialMode::parse(&settings.mode).unwrap_or(FacialMode::Bones);
    if mode == FacialMode::Bones {
        return Vec::new();
    }
    let mut keys = Vec::new();
    if has(settings, "Eyes") {
        keys.push("blink_l".into());
        keys.push("blink_r".into());
        keys.push("eye_look_up".into());
        keys.push("eye_look_down".into());
    }
    if has(settings, "Eyebrows") {
        keys.push("brow_raise".into());
        keys.push("brow_lower".into());
    }
    if has(settings, "Lips") {
        keys.push("jaw_open".into());
        keys.push("mouth_smile".into());
        keys.push("mouth_pout".into());
        keys.extend(VISEME_SHAPE_KEYS.iter().map(|k| k.to_string()));
    }
    if has(settings, "Chin") {
        keys.push("chin_raise".into());
    }
    if has(settings, "Tongue") {
        keys.push("tongue_out".into());
    }
    keys
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets;

    #[test]
    fn bones_mode_derives_skull_and_jaw() {
        let rig = presets::human("t");
        let bones = derive_facial_bones(&rig, &FacialSettings::default());
        let names: Vec<&str> = bones.iter().map(|b| b.name.as_str()).collect();
        for expected in [
            "c_skull_01.x",
            "c_skull_03.x",
            "jawbone.x",
            "c_jawbone.x",
            "eye.l",
            "eyelid_top.r",
            "brow.l",
            "lips_top.x",
            "c_eye_target.x",
        ] {
            assert!(names.contains(&expected), "missing {expected}");
        }
        assert!(facial_shape_keys(&FacialSettings::default()).is_empty());
    }

    #[test]
    fn shape_keys_mode_has_no_bones() {
        let rig = presets::human("t");
        let settings = FacialSettings {
            mode: "SHAPE_KEYS".into(),
            ..FacialSettings::default()
        };
        assert!(derive_facial_bones(&rig, &settings).is_empty());
        let keys = facial_shape_keys(&settings);
        assert!(keys.contains(&"blink_l".to_string()));
        assert!(keys.contains(&"jaw_open".to_string()));
        for v in VISEME_SHAPE_KEYS {
            assert!(keys.contains(&v.to_string()), "missing {v}");
        }
    }

    #[test]
    fn visemes_follow_the_lips_feature() {
        let lips_only = FacialSettings {
            enabled: true,
            mode: "SHAPE_KEYS".into(),
            features: vec!["Lips".into()],
        };
        let keys = facial_shape_keys(&lips_only);
        assert_eq!(&keys[3..], VISEME_SHAPE_KEYS.map(String::from).as_slice());
        let eyes_only = FacialSettings {
            features: vec!["Eyes".into()],
            ..lips_only
        };
        assert!(!facial_shape_keys(&eyes_only)
            .iter()
            .any(|k| k.starts_with("viseme_")));
    }

    #[test]
    fn disabled_features_are_skipped() {
        let rig = presets::human("t");
        let settings = FacialSettings {
            enabled: true,
            mode: "BONES".into(),
            features: vec!["Lips".into()],
        };
        let bones = derive_facial_bones(&rig, &settings);
        assert!(bones.iter().any(|b| b.name == "lips_top.x"));
        assert!(!bones.iter().any(|b| b.name.starts_with("brow")));
        assert!(!bones.iter().any(|b| b.name.starts_with("eye")));
    }

    #[test]
    fn mixed_mode_has_both() {
        let rig = presets::human("t");
        let settings = FacialSettings {
            mode: "MIXED".into(),
            ..FacialSettings::default()
        };
        assert!(!derive_facial_bones(&rig, &settings).is_empty());
        assert!(!facial_shape_keys(&settings).is_empty());
    }
}
