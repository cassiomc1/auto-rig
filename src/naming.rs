// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Bone naming conventions, sanitization, and name mapping helpers.
//!
//! Conventions (SPEC section 2.2):
//!   c_*          control bone (selectable, made for animating)
//!   *_ref        reference bone (alignment guide, never deforms)
//!   _stretch     deform bone receiving the IK/FK blend and stretch
//!   _twist       deform bone distributing twist
//!   _bend        secondary curvature control
//!   _pole        IK pole control
//!   _ik / _fk    the two kinematic-mode controls
//!   .l / .r      left (+X) / right (-X); .x = center
//!   cc_*         custom controller that must be exported
//!   mch_*        internal mechanics bone
//!
//! Golden rule: never rename bones outside this namespace.

pub const SIDES: [&str; 3] = [".l", ".r", ".x"];

pub fn sanitize_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "bone".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Returns (base without side suffix, side) where side is ".l"/".r"/".x"/"".
pub fn split_side(name: &str) -> (String, String) {
    for side in SIDES {
        if let Some(base) = name.strip_suffix(side) {
            return (base.to_string(), side.to_string());
        }
    }
    (name.to_string(), String::new())
}

pub fn side_of(name: &str) -> char {
    if name.ends_with(".l") {
        'l'
    } else if name.ends_with(".r") {
        'r'
    } else if name.ends_with(".x") {
        'x'
    } else {
        '\0'
    }
}

pub fn mirror_name(name: &str) -> String {
    if let Some(b) = name.strip_suffix(".l") {
        format!("{b}.r")
    } else if let Some(b) = name.strip_suffix(".r") {
        format!("{b}.l")
    } else {
        name.to_string()
    }
}

pub fn is_reference(name: &str) -> bool {
    let (base, _) = split_side(name);
    base.ends_with("_ref")
}

pub fn is_control(name: &str) -> bool {
    name.starts_with("c_")
}

pub fn is_custom(name: &str) -> bool {
    name.starts_with("cc_")
}

pub fn is_internal(name: &str) -> bool {
    name.starts_with("mch_")
}

/// Names owned by this addon; tooling must not rename them.
pub fn is_reserved(name: &str) -> bool {
    let (base, _) = split_side(name);
    is_control(name)
        || base.ends_with("_ref")
        || base.ends_with("_stretch")
        || base.ends_with("_twist")
        || base.ends_with("_bend")
        || base.ends_with("_pole")
        || name.starts_with("mch_")
}

/// `root_ref.x -> root.x`, `arm_ref.l -> arm.l`
pub fn strip_ref(name: &str) -> String {
    let (base, side) = split_side(name);
    let base = base.strip_suffix("_ref").unwrap_or(&base).to_string();
    format!("{base}{side}")
}

/// `c_hand_ik.l -> hand_ik.l`; `cc_` names are kept (exported custom bones).
pub fn strip_control(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("c_") {
        rest.to_string()
    } else {
        name.to_string()
    }
}

/// `hand.l -> c_hand.l` (idempotent; keeps `cc_`/`mch_` prefixes).
pub fn control_name(deform_name: &str) -> String {
    if is_control(deform_name) || is_custom(deform_name) || is_internal(deform_name) {
        deform_name.to_string()
    } else {
        format!("c_{deform_name}")
    }
}

/// Aggressive normalization used by Remap auto-mapping:
/// `c_arm_stretch.l -> arm`, `hand_ik.r -> hand`, `spine_01.x -> spine01`.
pub fn normalize_for_mapping(name: &str) -> String {
    let (mut base, _) = split_side(name);
    base = strip_control(&base);
    if let Some(rest) = base.strip_prefix("cc_") {
        base = rest.to_string();
    }
    // UE-style side suffixes (`upperarm_l`, `ball_r`) carry no name meaning
    // here; side is tracked separately by callers.
    for suf in ["_l", "_r", "_L", "_R"] {
        if let Some(b) = base.strip_suffix(suf) {
            base = b.to_string();
            break;
        }
    }
    for suffix in ["_stretch", "_twist", "_bend", "_pole", "_ik", "_fk", "_ref"] {
        if let Some(b) = base.strip_suffix(suffix) {
            base = b.to_string();
            break;
        }
    }
    base.replace('_', "").to_lowercase()
}

// ---------------------------------------------------------------------------
// Canonical humanoid deform-bone -> engine template names (SPEC section 9.3)
// Keys are the left-side deform base names without the `.l` suffix.
// ---------------------------------------------------------------------------

pub fn unity_humanoid_name(deform_base: &str, side: char) -> Option<String> {
    let left = match deform_base {
        "root" => "Hips",
        "spine_01" => "Spine",
        "spine_02" => "Chest",
        "spine_03" => "UpperChest",
        "neck" => "Neck",
        "head" => "Head",
        "shoulder" => "LeftShoulder",
        "arm" | "arm_stretch" => "LeftUpperArm",
        "forearm" | "forearm_stretch" => "LeftLowerArm",
        "hand" => "LeftHand",
        "thigh" | "thigh_stretch" => "LeftUpperLeg",
        "leg" | "leg_stretch" => "LeftLowerLeg",
        "foot" => "LeftFoot",
        "toes_01" | "toes" => "LeftToes",
        "thumb1" => "LeftThumbProximal",
        "thumb2" => "LeftThumbIntermediate",
        "thumb3" => "LeftThumbDistal",
        "index1" => "LeftIndexProximal",
        "index2" => "LeftIndexIntermediate",
        "index3" => "LeftIndexDistal",
        "middle1" => "LeftMiddleProximal",
        "middle2" => "LeftMiddleIntermediate",
        "middle3" => "LeftMiddleDistal",
        "ring1" => "LeftRingProximal",
        "ring2" => "LeftRingIntermediate",
        "ring3" => "LeftRingDistal",
        "pinky1" => "LeftLittleProximal",
        "pinky2" => "LeftLittleIntermediate",
        "pinky3" => "LeftLittleDistal",
        _ => return None,
    };
    Some(if side == 'r' {
        left.replacen("Left", "Right", 1)
    } else {
        left.to_string()
    })
}

pub fn ue_mannequin_name(deform_base: &str, side: char) -> Option<String> {
    let suffix = match side {
        'l' => "_l",
        'r' => "_r",
        _ => "",
    };
    let name = match deform_base {
        "root" => "pelvis".to_string(),
        "spine_01" => "spine_01".to_string(),
        "spine_02" => "spine_02".to_string(),
        "spine_03" => "spine_03".to_string(),
        "neck" => "neck_01".to_string(),
        "head" => "head".to_string(),
        "shoulder" => format!("clavicle{suffix}"),
        "arm" | "arm_stretch" => format!("upperarm{suffix}"),
        "forearm" | "forearm_stretch" => format!("lowerarm{suffix}"),
        "hand" => format!("hand{suffix}"),
        "thigh" | "thigh_stretch" => format!("thigh{suffix}"),
        "leg" | "leg_stretch" => format!("calf{suffix}"),
        "foot" => format!("foot{suffix}"),
        "toes_01" | "toes" => format!("ball{suffix}"),
        "thumb1" => format!("thumb_01{suffix}"),
        "thumb2" => format!("thumb_02{suffix}"),
        "thumb3" => format!("thumb_03{suffix}"),
        "index1" => format!("index_01{suffix}"),
        "index2" => format!("index_02{suffix}"),
        "index3" => format!("index_03{suffix}"),
        "middle1" => format!("middle_01{suffix}"),
        "middle2" => format!("middle_02{suffix}"),
        "middle3" => format!("middle_03{suffix}"),
        "ring1" => format!("ring_01{suffix}"),
        "ring2" => format!("ring_02{suffix}"),
        "ring3" => format!("ring_03{suffix}"),
        "pinky1" => format!("pinky_01{suffix}"),
        "pinky2" => format!("pinky_02{suffix}"),
        "pinky3" => format!("pinky_03{suffix}"),
        _ => return None,
    };
    Some(name)
}

pub fn godot_humanoid_name(deform_base: &str, side: char) -> Option<String> {
    // Godot SkeletonProfileHumanoid (Joints) naming.
    let left = match deform_base {
        "root" => "Hips",
        "spine_01" => "Spine",
        "spine_02" => "Chest",
        "neck" => "Neck",
        "head" => "Head",
        "shoulder" => "LeftShoulder",
        "arm" | "arm_stretch" => "LeftUpperArm",
        "forearm" | "forearm_stretch" => "LeftLowerArm",
        "hand" => "LeftHand",
        "thigh" | "thigh_stretch" => "LeftUpperLeg",
        "leg" | "leg_stretch" => "LeftLowerLeg",
        "foot" => "LeftFoot",
        "toes_01" | "toes" => "LeftToes",
        "thumb1" => "LeftThumbProximal",
        "thumb2" => "LeftThumbIntermediate",
        "thumb3" => "LeftThumbDistal",
        "index1" => "LeftIndexProximal",
        "index2" => "LeftIndexIntermediate",
        "index3" => "LeftIndexDistal",
        "middle1" => "LeftMiddleProximal",
        "middle2" => "LeftMiddleIntermediate",
        "middle3" => "LeftMiddleDistal",
        "ring1" => "LeftRingProximal",
        "ring2" => "LeftRingIntermediate",
        "ring3" => "LeftRingDistal",
        "pinky1" => "LeftLittleProximal",
        "pinky2" => "LeftLittleIntermediate",
        "pinky3" => "LeftLittleDistal",
        _ => return None,
    };
    Some(if side == 'r' {
        left.replacen("Left", "Right", 1)
    } else {
        left.to_string()
    })
}

/// VRM 1.0 Humanoid bone names (camelCase, used by VTuber/VRChat/WebXR/Three-VRM).
pub fn vrm_humanoid_name(deform_base: &str, side: char) -> Option<String> {
    let left = match deform_base {
        "root" => "hips",
        "spine_01" => "spine",
        "spine_02" => "chest",
        "spine_03" => "upperChest",
        "neck" => "neck",
        "head" => "head",
        "jawbone" => "jaw",
        "eye" => "leftEye",
        "shoulder" => "leftShoulder",
        "arm" | "arm_stretch" => "leftUpperArm",
        "forearm" | "forearm_stretch" => "leftLowerArm",
        "hand" => "leftHand",
        "thigh" | "thigh_stretch" => "leftUpperLeg",
        "leg" | "leg_stretch" => "leftLowerLeg",
        "foot" => "leftFoot",
        "toes_01" | "toes" => "leftToes",
        "thumb1" => "leftThumbMetacarpal",
        "thumb2" => "leftThumbProximal",
        "thumb3" => "leftThumbDistal",
        "index1" => "leftIndexProximal",
        "index2" => "leftIndexIntermediate",
        "index3" => "leftIndexDistal",
        "middle1" => "leftMiddleProximal",
        "middle2" => "leftMiddleIntermediate",
        "middle3" => "leftMiddleDistal",
        "ring1" => "leftRingProximal",
        "ring2" => "leftRingIntermediate",
        "ring3" => "leftRingDistal",
        "pinky1" => "leftLittleProximal",
        "pinky2" => "leftLittleIntermediate",
        "pinky3" => "leftLittleDistal",
        _ => return None,
    };
    Some(if side == 'r' {
        left.replacen("left", "right", 1)
    } else {
        left.to_string()
    })
}

/// Mixamo bone naming (`mixamorig:Hips`, `mixamorig:LeftArm`, ...).
pub fn mixamo_name(deform_base: &str, side: char) -> Option<String> {
    let left = match deform_base {
        "root" => "mixamorig:Hips",
        "spine_01" => "mixamorig:Spine",
        "spine_02" => "mixamorig:Spine1",
        "spine_03" => "mixamorig:Spine2",
        "neck" => "mixamorig:Neck",
        "head" => "mixamorig:Head",
        "shoulder" => "mixamorig:LeftShoulder",
        "arm" | "arm_stretch" => "mixamorig:LeftArm",
        "forearm" | "forearm_stretch" => "mixamorig:LeftForeArm",
        "hand" => "mixamorig:LeftHand",
        "thigh" | "thigh_stretch" => "mixamorig:LeftUpLeg",
        "leg" | "leg_stretch" => "mixamorig:LeftLeg",
        "foot" => "mixamorig:LeftFoot",
        "toes_01" | "toes" => "mixamorig:LeftToeBase",
        "thumb1" => "mixamorig:LeftHandThumb1",
        "thumb2" => "mixamorig:LeftHandThumb2",
        "thumb3" => "mixamorig:LeftHandThumb3",
        "index1" => "mixamorig:LeftHandIndex1",
        "index2" => "mixamorig:LeftHandIndex2",
        "index3" => "mixamorig:LeftHandIndex3",
        "middle1" => "mixamorig:LeftHandMiddle1",
        "middle2" => "mixamorig:LeftHandMiddle2",
        "middle3" => "mixamorig:LeftHandMiddle3",
        "ring1" => "mixamorig:LeftHandRing1",
        "ring2" => "mixamorig:LeftHandRing2",
        "ring3" => "mixamorig:LeftHandRing3",
        "pinky1" => "mixamorig:LeftHandPinky1",
        "pinky2" => "mixamorig:LeftHandPinky2",
        "pinky3" => "mixamorig:LeftHandPinky3",
        _ => return None,
    };
    Some(if side == 'r' {
        left.replacen("Left", "Right", 1)
    } else {
        left.to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn side_handling() {
        assert_eq!(
            split_side("c_arm_stretch.l"),
            ("c_arm_stretch".into(), ".l".into())
        );
        assert_eq!(mirror_name("hand.l"), "hand.r");
        assert_eq!(mirror_name("root.x"), "root.x");
        assert_eq!(side_of("foot.r"), 'r');
    }

    #[test]
    fn strip_helpers() {
        assert_eq!(strip_ref("arm_ref.l"), "arm.l");
        assert_eq!(strip_ref("root_ref.x"), "root.x");
        assert_eq!(strip_control("c_hand_ik.l"), "hand_ik.l");
        assert_eq!(control_name("hand.l"), "c_hand.l");
        assert_eq!(control_name("c_hand.l"), "c_hand.l");
        assert_eq!(control_name("cc_sword"), "cc_sword");
    }

    #[test]
    fn normalize_for_mapping_cases() {
        assert_eq!(normalize_for_mapping("c_arm_stretch.l"), "arm");
        assert_eq!(normalize_for_mapping("hand_ik.r"), "hand");
        assert_eq!(normalize_for_mapping("spine_01.x"), "spine01");
        assert_eq!(normalize_for_mapping("c_leg_fk.l"), "leg");
    }

    #[test]
    fn sanitize_cases() {
        assert_eq!(sanitize_name("my bone!"), "my_bone");
        assert_eq!(sanitize_name(""), "bone");
    }

    #[test]
    fn engine_names() {
        assert_eq!(ue_mannequin_name("arm", 'l').unwrap(), "upperarm_l");
        assert_eq!(ue_mannequin_name("arm", 'r').unwrap(), "upperarm_r");
        assert_eq!(unity_humanoid_name("thigh", 'r').unwrap(), "RightUpperLeg");
        assert_eq!(godot_humanoid_name("root", 'x').unwrap(), "Hips");
        assert!(ue_mannequin_name("tail_01", 'l').is_none());
    }
}
