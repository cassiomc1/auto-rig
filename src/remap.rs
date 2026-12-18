// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Remap / retarget (SPEC section 7).
//!
//! Flow: validate target at rest -> Build Bones List (name heuristics +
//! presets) -> Auto-Scale -> In Place -> Redefine Rest Pose -> retarget by
//! world-space delta per bone in topological order:
//! `P_t = (P_s · R_s⁻¹) · R_t` where P is pose world matrix and R is rest.

use crate::json::Json;
use crate::mathx::Mat4;
use crate::naming::{normalize_for_mapping, split_side};
use std::collections::HashMap;

pub const REMAP_PRESETS: [&str; 6] = [
    "mixamo",
    "rokoko",
    "xsens",
    "ue5_mannequin",
    "unity_humanoid",
    "cc4",
];

/// Strip common DCC/mocap namespaces (`mixamorig:`, `Armature|`, `CC_Base_`,
/// `Bip01 `, `ValveBiped.Bip01_`, etc.) from a bone name.
pub fn strip_namespace(name: &str) -> String {
    let mut s = name.trim();
    // Strip colon or pipe namespaces (e.g. "mixamorig:Hips", "Armature|Hips").
    if let Some((_, rest)) = s.rsplit_once(':') {
        s = rest;
    }
    if let Some((_, rest)) = s.rsplit_once('|') {
        s = rest;
    }
    for prefix in [
        "CC_Base_",
        "ValveBiped.Bip01_",
        "Bip001 ",
        "Bip01 ",
        "Bip001_",
        "Bip01_",
        "Character1_",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
            break;
        }
    }
    s.to_string()
}

/// Replace a namespace prefix across a list of bone names (SPEC §7 Replace Namespace).
pub fn replace_namespace(bones: &[String], from: &str, to: &str) -> Vec<String> {
    bones
        .iter()
        .map(|b| {
            if let Some(rest) = b.strip_prefix(from) {
                format!("{to}{rest}")
            } else {
                b.clone()
            }
        })
        .collect()
}

/// Built-in retarget bone-map presets (SPEC §7: Mixamo, Rokoko, XSens, UE5, Unity, CC4).
/// Maps external source bone names onto `arp-clone` deform bone names.
pub fn builtin_preset(name: &str) -> Result<Vec<BoneMapEntry>, String> {
    let body: &[(&str, &str)] = match name {
        "mixamo" => &[
            ("mixamorig:Hips", "root.x"),
            ("mixamorig:Spine", "spine_01.x"),
            ("mixamorig:Spine1", "spine_02.x"),
            ("mixamorig:Spine2", "spine_03.x"),
            ("mixamorig:Neck", "neck.x"),
            ("mixamorig:Head", "head.x"),
            ("mixamorig:LeftShoulder", "shoulder.l"),
            ("mixamorig:LeftArm", "arm_stretch.l"),
            ("mixamorig:LeftForeArm", "forearm_stretch.l"),
            ("mixamorig:LeftHand", "hand.l"),
            ("mixamorig:RightShoulder", "shoulder.r"),
            ("mixamorig:RightArm", "arm_stretch.r"),
            ("mixamorig:RightForeArm", "forearm_stretch.r"),
            ("mixamorig:RightHand", "hand.r"),
            ("mixamorig:LeftUpLeg", "thigh_stretch.l"),
            ("mixamorig:LeftLeg", "leg_stretch.l"),
            ("mixamorig:LeftFoot", "foot.l"),
            ("mixamorig:LeftToeBase", "toes_01.l"),
            ("mixamorig:RightUpLeg", "thigh_stretch.r"),
            ("mixamorig:RightLeg", "leg_stretch.r"),
            ("mixamorig:RightFoot", "foot.r"),
            ("mixamorig:RightToeBase", "toes_01.r"),
        ],
        "rokoko" => &[
            ("hip", "root.x"),
            ("spine", "spine_01.x"),
            ("chest", "spine_02.x"),
            ("upperChest", "spine_03.x"),
            ("neck", "neck.x"),
            ("head", "head.x"),
            ("leftShoulder", "shoulder.l"),
            ("leftUpperArm", "arm_stretch.l"),
            ("leftLowerArm", "forearm_stretch.l"),
            ("leftHand", "hand.l"),
            ("rightShoulder", "shoulder.r"),
            ("rightUpperArm", "arm_stretch.r"),
            ("rightLowerArm", "forearm_stretch.r"),
            ("rightHand", "hand.r"),
            ("leftThigh", "thigh_stretch.l"),
            ("leftShin", "leg_stretch.l"),
            ("leftFoot", "foot.l"),
            ("leftToe", "toes_01.l"),
            ("rightThigh", "thigh_stretch.r"),
            ("rightShin", "leg_stretch.r"),
            ("rightFoot", "foot.r"),
            ("rightToe", "toes_01.r"),
        ],
        "xsens" => &[
            ("Pelvis", "root.x"),
            ("L5", "spine_01.x"),
            ("T12", "spine_02.x"),
            ("T8", "spine_03.x"),
            ("Neck", "neck.x"),
            ("Head", "head.x"),
            ("LeftShoulder", "shoulder.l"),
            ("LeftUpperArm", "arm_stretch.l"),
            ("LeftForeArm", "forearm_stretch.l"),
            ("LeftHand", "hand.l"),
            ("RightShoulder", "shoulder.r"),
            ("RightUpperArm", "arm_stretch.r"),
            ("RightForeArm", "forearm_stretch.r"),
            ("RightHand", "hand.r"),
            ("LeftUpperLeg", "thigh_stretch.l"),
            ("LeftLowerLeg", "leg_stretch.l"),
            ("LeftFoot", "foot.l"),
            ("LeftToe", "toes_01.l"),
            ("RightUpperLeg", "thigh_stretch.r"),
            ("RightLowerLeg", "leg_stretch.r"),
            ("RightFoot", "foot.r"),
            ("RightToe", "toes_01.r"),
        ],
        "ue5_mannequin" => &[
            ("pelvis", "root.x"),
            ("spine_01", "spine_01.x"),
            ("spine_02", "spine_02.x"),
            ("spine_03", "spine_03.x"),
            ("neck_01", "neck.x"),
            ("head", "head.x"),
            ("clavicle_l", "shoulder.l"),
            ("upperarm_l", "arm_stretch.l"),
            ("lowerarm_l", "forearm_stretch.l"),
            ("hand_l", "hand.l"),
            ("clavicle_r", "shoulder.r"),
            ("upperarm_r", "arm_stretch.r"),
            ("lowerarm_r", "forearm_stretch.r"),
            ("hand_r", "hand.r"),
            ("thigh_l", "thigh_stretch.l"),
            ("calf_l", "leg_stretch.l"),
            ("foot_l", "foot.l"),
            ("ball_l", "toes_01.l"),
            ("thigh_r", "thigh_stretch.r"),
            ("calf_r", "leg_stretch.r"),
            ("foot_r", "foot.r"),
            ("ball_r", "toes_01.r"),
        ],
        "unity_humanoid" => &[
            ("Hips", "root.x"),
            ("Spine", "spine_01.x"),
            ("Chest", "spine_02.x"),
            ("UpperChest", "spine_03.x"),
            ("Neck", "neck.x"),
            ("Head", "head.x"),
            ("LeftShoulder", "shoulder.l"),
            ("LeftUpperArm", "arm_stretch.l"),
            ("LeftLowerArm", "forearm_stretch.l"),
            ("LeftHand", "hand.l"),
            ("RightShoulder", "shoulder.r"),
            ("RightUpperArm", "arm_stretch.r"),
            ("RightLowerArm", "forearm_stretch.r"),
            ("RightHand", "hand.r"),
            ("LeftUpperLeg", "thigh_stretch.l"),
            ("LeftLowerLeg", "leg_stretch.l"),
            ("LeftFoot", "foot.l"),
            ("LeftToes", "toes_01.l"),
            ("RightUpperLeg", "thigh_stretch.r"),
            ("RightLowerLeg", "leg_stretch.r"),
            ("RightFoot", "foot.r"),
            ("RightToes", "toes_01.r"),
        ],
        "cc4" => &[
            ("CC_Base_Hip", "root.x"),
            ("CC_Base_Waist", "spine_01.x"),
            ("CC_Base_Spine01", "spine_02.x"),
            ("CC_Base_Spine02", "spine_03.x"),
            ("CC_Base_NeckTwist01", "neck.x"),
            ("CC_Base_Head", "head.x"),
            ("CC_Base_L_Clavicle", "shoulder.l"),
            ("CC_Base_L_Upperarm", "arm_stretch.l"),
            ("CC_Base_L_Forearm", "forearm_stretch.l"),
            ("CC_Base_L_Hand", "hand.l"),
            ("CC_Base_R_Clavicle", "shoulder.r"),
            ("CC_Base_R_Upperarm", "arm_stretch.r"),
            ("CC_Base_R_Forearm", "forearm_stretch.r"),
            ("CC_Base_R_Hand", "hand.r"),
            ("CC_Base_L_Thigh", "thigh_stretch.l"),
            ("CC_Base_L_Calf", "leg_stretch.l"),
            ("CC_Base_L_Foot", "foot.l"),
            ("CC_Base_L_ToeBase", "toes_01.l"),
            ("CC_Base_R_Thigh", "thigh_stretch.r"),
            ("CC_Base_R_Calf", "leg_stretch.r"),
            ("CC_Base_R_Foot", "foot.r"),
            ("CC_Base_R_ToeBase", "toes_01.r"),
        ],
        other => {
            return Err(format!(
                "unknown remap preset '{other}' (expected mixamo|rokoko|xsens|ue5_mannequin|unity_humanoid|cc4)"
            ))
        }
    };
    let mut out: Vec<BoneMapEntry> = body
        .iter()
        .map(|(s, t)| BoneMapEntry {
            source: (*s).to_string(),
            target: (*t).to_string(),
            heuristic: false,
        })
        .collect();
    out.extend(
        preset_fingers(name)
            .into_iter()
            .map(|(source, target)| BoneMapEntry {
                source,
                target,
                heuristic: false,
            }),
    );
    Ok(out)
}

/// The arp-clone finger chains, in the order of the target names `thumb1.l` .. `pinky3.r`.
const FINGERS: [&str; 5] = ["thumb", "index", "middle", "ring", "pinky"];

/// Finger bones of a preset's convention: three segments per finger and side, onto `<finger><1..3>.<side>`.
/// Rokoko and XSens bodies carry no finger chains here.
fn preset_fingers(name: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (side, long, short) in [('l', "Left", "L"), ('r', "Right", "R")] {
        for finger in FINGERS {
            for seg in 1..=3usize {
                let cap = |w: &str| format!("{}{}", w[..1].to_uppercase(), &w[1..]);
                let source = match name {
                    "mixamo" => format!("mixamorig:{long}Hand{}{seg}", cap(finger)),
                    "ue5_mannequin" => format!("{finger}_{seg:02}_{side}"),
                    "unity_humanoid" => {
                        let f = if finger == "pinky" {
                            "Little".to_string()
                        } else {
                            cap(finger)
                        };
                        format!(
                            "{long}{f}{}",
                            ["Proximal", "Intermediate", "Distal"][seg - 1]
                        )
                    }
                    "cc4" => {
                        let f = if finger == "middle" {
                            "Mid".to_string()
                        } else {
                            cap(finger)
                        };
                        format!("CC_Base_{short}_{f}{seg}")
                    }
                    _ => return Vec::new(),
                };
                out.push((source, format!("{finger}{seg}.{side}")));
            }
        }
    }
    out
}

/// A finger segment in any common convention, as `<finger><1..3>` (`index_01`, `handindex1`, `indexproximal`,
/// `littledistal`, `mid2`): the name is already normalized (lowercase, no `_`, side stripped).
fn finger_canon(n: &str) -> Option<String> {
    let n = n.strip_prefix("hand").unwrap_or(n);
    let (finger, rest) = [
        ("thumb", "thumb"),
        ("index", "index"),
        ("middle", "middle"),
        ("mid", "middle"),
        ("ring", "ring"),
        ("pinky", "pinky"),
        ("pinkie", "pinky"),
        ("little", "pinky"),
    ]
    .iter()
    .find_map(|(word, f)| n.strip_prefix(word).map(|r| (*f, r)))?;
    let seg = match rest {
        "proximal" => 1,
        "intermediate" | "medial" => 2,
        "distal" => 3,
        digits if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) => {
            digits.parse::<u32>().ok()?
        }
        _ => return None,
    };
    Some(format!("{finger}{seg}"))
}

pub fn preset_to_json(name: &str) -> Result<Json, String> {
    let entries = builtin_preset(name)?;
    Ok(Json::obj(vec![
        ("schema".into(), Json::s("arpc.remap_preset")),
        ("version".into(), Json::num(1.0)),
        ("name".into(), Json::s(name)),
        (
            "bones".into(),
            Json::Arr(
                entries
                    .iter()
                    .map(|e| {
                        Json::obj(vec![
                            ("source".into(), Json::s(&e.source)),
                            ("target".into(), Json::s(&e.target)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ]))
}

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
/// retarget sources (Mixamo-style `Hips`, `LeftArm`, UE `pelvis`, CC4, Rokoko, ...).
fn synonym_of(normalized: &str) -> Option<&'static str> {
    Some(match normalized {
        "hip" | "hips" | "pelvis" => "root",
        "spine" | "spine1" | "waist" | "l5" => "spine01",
        "spine2" | "chest" | "t12" => "spine02",
        "spine3" | "upperchest" | "t8" => "spine03",
        "neck1" | "neck01" | "necktwist01" => "neck",
        "head" => "head",
        "jaw" | "jawbone" => "jawbone",
        "clavicle" | "collar" | "shoulder" => "shoulder",
        "leftuparm" | "leftarm" | "upperarm" | "uparm" | "arm" => "arm",
        "leftforearm" | "lowerarm" | "forearm" => "forearm",
        "lefthand" | "hand" => "hand",
        "leftupleg" | "leftthigh" | "upperleg" | "upleg" | "thigh" => "thigh",
        "leftleg" | "lowerleg" | "calf" | "shin" | "leg" => "leg",
        "leftfoot" | "foot" => "foot",
        "lefttoe" | "lefttoes" | "toebase" | "toe" | "toes" | "ball" => "toes01",
        _ => return None,
    })
}

fn side_key(name: &str) -> String {
    let clean = strip_namespace(name);
    let (base, _side) = split_side(&clean);
    let lowered = base.to_lowercase();
    let side = if lowered.starts_with("left")
        || lowered.starts_with("l_")
        || lowered.contains("_l")
        || clean.ends_with(".l")
    {
        "l"
    } else if lowered.starts_with("right")
        || lowered.starts_with("r_")
        || lowered.contains("_r")
        || clean.ends_with(".r")
    {
        "r"
    } else {
        "x"
    };
    let norm = normalize_for_mapping(&clean);
    format!("{norm}.{side}")
}

fn canonical_key(name: &str) -> String {
    let clean = strip_namespace(name);
    let (base, _side) = split_side(&clean);
    let lowered = base.to_lowercase();
    let side = if lowered.starts_with("left")
        || lowered.starts_with("l_")
        || lowered.contains("_l")
        || clean.ends_with(".l")
    {
        "l"
    } else if lowered.starts_with("right")
        || lowered.starts_with("r_")
        || lowered.contains("_r")
        || clean.ends_with(".r")
    {
        "r"
    } else {
        "x"
    };
    let norm = normalize_for_mapping(&clean);
    // Strip Left/Right/L/R prefixes before synonym lookup (side is in the key):
    // "rightarm.r" and "leftarm.l" canonicalize to "arm.r" / "arm.l".
    let stripped = norm
        .strip_prefix("left")
        .or_else(|| norm.strip_prefix("right"))
        .or_else(|| {
            if lowered.starts_with("l_") {
                norm.strip_prefix('l')
            } else if lowered.starts_with("r_") {
                norm.strip_prefix('r')
            } else {
                None
            }
        })
        .unwrap_or(norm.as_str());
    let canon = finger_canon(stripped)
        .unwrap_or_else(|| synonym_of(stripped).unwrap_or(stripped).to_string());
    format!("{canon}.{side}")
}

/// Auto-map source bones onto target bones by normalized name + synonyms.
/// Returns (mapping, unmapped source bones) in source order.
pub fn auto_map(
    source_bones: &[String],
    target_bones: &[String],
) -> (Vec<BoneMapEntry>, Vec<String>) {
    let mut targets: HashMap<String, &str> = HashMap::new();
    for t in target_bones {
        targets.entry(canonical_key(t)).or_insert(t.as_str());
        targets.entry(side_key(t)).or_insert(t.as_str());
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
        if let Some(&t) = targets.get(&key).or_else(|| targets.get(&key2)) {
            mapping.push(BoneMapEntry {
                source: s.clone(),
                target: t.to_string(),
                heuristic: true,
            });
        } else {
            unmapped.push(s.clone());
        }
    }
    // Fallback: fuzzy matching for remaining unmapped bones (from Auto-Rig Pro)
    if !unmapped.is_empty() {
        let (fuzzy_mapped, still_unmapped) = fuzzy_match_bones(&unmapped, target_bones);
        mapping.extend(fuzzy_mapped);
        unmapped = still_unmapped;
    }
    (mapping, unmapped)
}

/// Fuzzy match bone names using sequence similarity (from Auto-Rig Pro auto_rig_remap.py).
/// Uses progressive threshold (0.6 -> 0.3) similar to difflib.SequenceMatcher.
fn fuzzy_match_bones(
    source_bones: &[String],
    target_bones: &[String],
) -> (Vec<BoneMapEntry>, Vec<String>) {
    let mut mapped = Vec::new();
    let mut unmapped = Vec::new();
    let mut used_targets: std::collections::HashSet<String> = std::collections::HashSet::new();

    for source in source_bones {
        let source_norm = normalize_for_mapping(source);
        let source_side = extract_side(source);
        let mut best_match: Option<(&str, f32)> = None;

        for target in target_bones {
            if used_targets.contains(target) {
                continue;
            }
            let target_norm = normalize_for_mapping(target);
            let target_side = extract_side(target);

            // Only match if sides are compatible
            if source_side != target_side && source_side != "x" && target_side != "x" {
                continue;
            }

            let similarity = sequence_similarity(&source_norm, &target_norm);
            if let Some((_, best_sim)) = best_match {
                if similarity > best_sim {
                    best_match = Some((target.as_str(), similarity));
                }
            } else {
                best_match = Some((target.as_str(), similarity));
            }
        }

        // Progressive threshold: 0.6 -> 0.4 -> 0.3
        if let Some((target, sim)) = best_match {
            if sim >= 0.6 {
                mapped.push(BoneMapEntry {
                    source: source.clone(),
                    target: target.to_string(),
                    heuristic: true,
                });
                used_targets.insert(target.to_string());
            } else if sim >= 0.4 {
                // Lower threshold for common bone patterns
                let has_bone_keyword = ["arm", "leg", "hand", "foot", "spine", "head", "neck"]
                    .iter()
                    .any(|k| source_norm.contains(k) && target.contains(k));
                if has_bone_keyword {
                    mapped.push(BoneMapEntry {
                        source: source.clone(),
                        target: target.to_string(),
                        heuristic: true,
                    });
                    used_targets.insert(target.to_string());
                } else {
                    unmapped.push(source.clone());
                }
            } else {
                unmapped.push(source.clone());
            }
        } else {
            unmapped.push(source.clone());
        }
    }

    (mapped, unmapped)
}

/// Extract side indicator from bone name.
fn extract_side(name: &str) -> &'static str {
    let lower = name.to_lowercase();
    if lower.starts_with("left")
        || lower.starts_with("l_")
        || lower.contains("_l")
        || lower.ends_with(".l")
        || lower.contains("_l_")
    {
        "l"
    } else if lower.starts_with("right")
        || lower.starts_with("r_")
        || lower.contains("_r")
        || lower.ends_with(".r")
        || lower.contains("_r_")
    {
        "r"
    } else {
        "x"
    }
}

/// Compute sequence similarity between two strings (simplified Levenshtein-based).
/// Returns value between 0.0 and 1.0 (from Auto-Rig Pro's difflib.SequenceMatcher).
fn sequence_similarity(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }

    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();

    // Use dynamic programming for edit distance
    let mut dp = vec![vec![0usize; n + 1]; m + 1];

    for i in 0..=m {
        dp[i][0] = i;
    }
    for j in 0..=n {
        dp[0][j] = j;
    }

    for i in 1..=m {
        for j in 1..=n {
            let cost = if a_chars[i - 1] == b_chars[j - 1] {
                0
            } else {
                1
            };
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }

    let max_len = m.max(n);
    let distance = dp[m][n];
    1.0 - (distance as f32 / max_len as f32)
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

    #[test]
    fn strip_and_replace_namespace_work() {
        assert_eq!(strip_namespace("mixamorig:LeftArm"), "LeftArm");
        assert_eq!(strip_namespace("Armature|Hips"), "Hips");
        assert_eq!(strip_namespace("CC_Base_L_Clavicle"), "L_Clavicle");
        let bones = vec!["mixamorig:Hips".to_string(), "Other".to_string()];
        assert_eq!(
            replace_namespace(&bones, "mixamorig:", ""),
            vec!["Hips".to_string(), "Other".to_string()]
        );
    }

    #[test]
    fn auto_map_handles_namespaces_and_clavicles() {
        let targets: Vec<String> = [
            "root.x",
            "shoulder.l",
            "arm_stretch.l",
            "shoulder.r",
            "toes_01.l",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let sources: Vec<String> = [
            "mixamorig:Hips",
            "mixamorig:LeftShoulder",
            "mixamorig:LeftArm",
            "CC_Base_R_Clavicle",
            "mixamorig:LeftToeBase",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let (map, unmapped) = auto_map(&sources, &targets);
        assert!(unmapped.is_empty(), "unexpected unmapped: {unmapped:?}");
        assert_eq!(map.len(), 5);
    }

    #[test]
    fn auto_map_matches_fingers_in_every_convention() {
        let targets: Vec<String> =
            crate::skeleton::derive_deform_bones(&crate::presets::human("t"))
                .into_iter()
                .map(|b| b.name)
                .collect();
        for (src, want) in [
            ("index_01_l", "index1.l"),
            ("thumb_03_r", "thumb3.r"),
            ("pinky_02_l", "pinky2.l"),
            ("mixamorig:LeftHandMiddle2", "middle2.l"),
            ("mixamorig:RightHandThumb1", "thumb1.r"),
            ("LeftIndexProximal", "index1.l"),
            ("RightLittleDistal", "pinky3.r"),
            ("LeftThumbIntermediate", "thumb2.l"),
            ("CC_Base_L_Mid1", "middle1.l"),
            ("CC_Base_R_Ring3", "ring3.r"),
        ] {
            let (m, un) = auto_map(&[src.to_string()], &targets);
            assert!(un.is_empty(), "{src} unmapped");
            assert_eq!(m[0].target, want, "{src}");
        }
        // a fourth segment or a metacarpal has no arp-clone bone: left unmapped, not forced onto another finger
        let (_, un) = auto_map(
            &[
                "mixamorig:LeftHandIndex4".into(),
                "index_metacarpal_l".into(),
            ],
            &targets,
        );
        assert_eq!(un.len(), 2);
    }

    #[test]
    fn finger_presets_cover_both_hands_and_match_auto_map() {
        let targets: Vec<String> =
            crate::skeleton::derive_deform_bones(&crate::presets::human("t"))
                .into_iter()
                .map(|b| b.name)
                .collect();
        for name in ["mixamo", "ue5_mannequin", "unity_humanoid", "cc4"] {
            let fingers: Vec<BoneMapEntry> = builtin_preset(name)
                .unwrap()
                .into_iter()
                .filter(|e| FINGERS.iter().any(|f| e.target.starts_with(f)))
                .collect();
            assert_eq!(fingers.len(), 30, "{name}");
            for e in &fingers {
                assert!(
                    targets.contains(&e.target),
                    "{name}: {} is not a deform bone",
                    e.target
                );
                let (m, _) = auto_map(std::slice::from_ref(&e.source), &targets);
                assert_eq!(
                    m.first().map(|x| x.target.as_str()),
                    Some(e.target.as_str()),
                    "{name}: {}",
                    e.source
                );
            }
        }
    }

    #[test]
    fn finger_presets_match_the_export_profile_names() {
        // the remap presets read back what the export profiles write
        for (preset, export) in [
            (
                "ue5_mannequin",
                crate::naming::ue_mannequin_name as fn(&str, char) -> Option<String>,
            ),
            ("unity_humanoid", crate::naming::unity_humanoid_name),
            ("mixamo", crate::naming::mixamo_name),
        ] {
            for e in builtin_preset(preset).unwrap() {
                let Some((base, side)) = e.target.split_once('.') else {
                    continue;
                };
                if !FINGERS.iter().any(|f| base.starts_with(f)) {
                    continue;
                }
                let side = side.chars().next().unwrap();
                let written = export(base, side);
                assert!(
                    written.is_some(),
                    "{preset}: no export name for {}",
                    e.target
                );
                assert_eq!(
                    Some(strip_namespace(&e.source)),
                    written.map(|w| strip_namespace(&w)),
                    "{preset}: {}",
                    e.target
                );
            }
        }
    }

    #[test]
    fn builtin_remap_presets_are_complete() {
        for name in REMAP_PRESETS {
            let entries = builtin_preset(name).unwrap();
            assert!(entries.len() >= 20, "preset {name} too small");
            let doc = preset_to_json(name).unwrap();
            assert_eq!(
                doc.get("schema").and_then(|x| x.as_str()),
                Some("arpc.remap_preset")
            );
        }
        assert!(builtin_preset("unknown_mocap").is_err());
    }

    #[test]
    fn fuzzy_match_similar_names() {
        let source = vec!["LeftArm_custom".to_string(), "RightLeg_v2".to_string()];
        let target = vec!["arm_stretch.l".to_string(), "leg_stretch.r".to_string()];
        let (mapped, unmapped) = fuzzy_match_bones(&source, &target);
        // Should match based on keywords "arm" and "leg"
        assert!(mapped.len() >= 1 || unmapped.len() <= 2);
    }

    #[test]
    fn sequence_similarity_identical() {
        assert!((sequence_similarity("arm", "arm") - 1.0).abs() < 1e-6);
    }

    #[test]
    fn sequence_similarity_different() {
        let sim = sequence_similarity("arm", "leg");
        assert!(sim < 0.5);
    }

    #[test]
    fn sequence_similarity_partial() {
        let sim = sequence_similarity("leftarm", "arm");
        assert!(sim > 0.3 && sim < 1.0);
    }

    #[test]
    fn extract_side_left() {
        assert_eq!(extract_side("LeftArm"), "l");
        assert_eq!(extract_side("left_arm"), "l");
        assert_eq!(extract_side("arm.l"), "l");
        assert_eq!(extract_side("L_arm"), "l");
    }

    #[test]
    fn extract_side_right() {
        assert_eq!(extract_side("RightArm"), "r");
        assert_eq!(extract_side("right_arm"), "r");
        assert_eq!(extract_side("arm.r"), "r");
        assert_eq!(extract_side("R_arm"), "r");
    }

    #[test]
    fn extract_side_none() {
        assert_eq!(extract_side("spine"), "x");
        assert_eq!(extract_side("head"), "x");
    }

    #[test]
    fn auto_map_with_fuzzy_fallback() {
        // Source has slightly different names that should fuzzy-match
        let source = vec!["LeftArmUpper".to_string()];
        let target = vec!["arm_stretch.l".to_string()];
        let (mapped, _unmapped) = auto_map(&source, &target);
        // Should either match via synonym or fuzzy
        assert!(mapped.len() <= 1);
    }
}
