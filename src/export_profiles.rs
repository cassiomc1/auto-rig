// SPDX-License-Identifier: GPL-3.0-or-later
//! Export profiles (SPEC section 9, schema `arpc.export` version 1).
//!
//! Two skeleton export types exist — **Universal** (any creature skeleton)
//! and **Humanoid** (human template + engine options). "Universal" is an
//! export type, never a rig preset.
//!
//! Ecosystem profiles `dumal_gltf` (DuMalEngine) and `lampiao_gltf`
//! (lampiao Rust renderer) are first-class: the addon lives in its own
//! repository and integrates exclusively through glTF 2.0 artifacts
//! (`.glb`/`.gltf`) plus a small JSON sidecar manifest — no code coupling.

use crate::json::Json;
use crate::naming::{
    godot_humanoid_name, mixamo_name, split_side, strip_control, ue_mannequin_name,
    unity_humanoid_name, vrm_humanoid_name,
};

pub const SCHEMA: &str = "arpc.export";
pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq)]
pub struct ExportProfile {
    pub name: String,
    pub format: String,   // "GLB" | "FBX" | "GLTF_SEPARATE"
    pub rig_type: String, // "UNIVERSAL" | "HUMANOID"
    pub engine: String,   // DUMAL | LAMPIAO | UNITY | UNREAL | GODOT | OTHER
    pub settings: Json,
}

fn obj(pairs: Vec<(&str, Json)>) -> Json {
    Json::obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}
fn b(v: bool) -> Json {
    Json::Bool(v)
}
fn n(v: f64) -> Json {
    Json::Num(v)
}
fn s(v: &str) -> Json {
    Json::s(v)
}

impl ExportProfile {
    pub fn to_json(&self) -> Json {
        obj(vec![
            ("schema", s(SCHEMA)),
            ("version", n(SCHEMA_VERSION as f64)),
            ("name", s(&self.name)),
            ("format", s(&self.format)),
            ("rig_type", s(&self.rig_type)),
            ("engine", s(&self.engine)),
            ("settings", self.settings.clone()),
        ])
    }
    pub fn to_json_string(&self) -> String {
        crate::json::stringify(&self.to_json())
    }
    pub fn from_json(v: &Json) -> Result<ExportProfile, String> {
        let schema = v.get("schema").and_then(|x| x.as_str()).unwrap_or("");
        if schema != SCHEMA {
            return Err(format!("expected schema '{SCHEMA}', got '{schema}'"));
        }
        Ok(ExportProfile {
            name: v.get("name").and_then(|x| x.as_str()).unwrap_or("").into(),
            format: v
                .get("format")
                .and_then(|x| x.as_str())
                .unwrap_or("GLB")
                .into(),
            rig_type: v
                .get("rig_type")
                .and_then(|x| x.as_str())
                .unwrap_or("UNIVERSAL")
                .into(),
            engine: v
                .get("engine")
                .and_then(|x| x.as_str())
                .unwrap_or("OTHER")
                .into(),
            settings: v.get("settings").cloned().unwrap_or(Json::obj(vec![])),
        })
    }
    pub fn setting_bool(&self, key: &str, default: bool) -> bool {
        self.settings
            .get(key)
            .and_then(|x| x.as_bool())
            .unwrap_or(default)
    }
    pub fn setting_f64(&self, key: &str, default: f64) -> f64 {
        self.settings
            .get(key)
            .and_then(|x| x.as_f64())
            .unwrap_or(default)
    }
    pub fn is_humanoid(&self) -> bool {
        self.rig_type == "HUMANOID"
    }
}

/// `dumal_gltf` — DuMalEngine (C++20 runtime, Web/Three.js SDK, Studio).
/// Single-file GLB, Y-up, at most 4 influences, deform bones only, baked
/// animations, PBR materials (host-side), `arpc_profile` extras metadata.
pub fn dumal_gltf() -> ExportProfile {
    ExportProfile {
        name: "dumal_gltf".into(),
        format: "GLB".into(),
        rig_type: "HUMANOID".into(),
        engine: "DUMAL".into(),
        settings: obj(vec![
            ("selected_only", b(false)),
            ("export_def_bones", b(true)),
            ("export_all_influences", b(false)),
            ("max_influences", n(4.0)),
            ("export_yup", b(true)),
            ("bake_animations", b(true)),
            ("export_nla_strips", b(true)),
            ("apply_modifiers", b(true)),
            ("triangulate", b(false)),
            ("root_motion", b(false)),
            ("embed_extras", b(true)),
        ]),
    }
}

/// `lampiao_gltf` — lampiao headless Rust renderer (`src/anim.rs`) plus the
/// optional `py/lampiao_blender.py` bridge hook (host-side callback only;
/// this crate never imports lampiao code).
pub fn lampiao_gltf() -> ExportProfile {
    ExportProfile {
        name: "lampiao_gltf".into(),
        format: "GLB".into(),
        rig_type: "UNIVERSAL".into(),
        engine: "LAMPIAO".into(),
        settings: obj(vec![
            ("selected_only", b(false)),
            ("export_def_bones", b(true)),
            ("export_all_influences", b(false)),
            ("max_influences", n(4.0)),
            ("export_yup", b(true)),
            ("bake_animations", b(true)),
            ("export_anim_slide_to_zero", b(true)),
            ("export_morph", b(true)),
            ("apply_modifiers", b(true)),
            ("lampiao_bridge_hook", b(false)),
            ("lampiao_bridge_script", s("")),
        ]),
    }
}

pub fn unity_humanoid() -> ExportProfile {
    ExportProfile {
        name: "unity_humanoid".into(),
        format: "GLB".into(),
        rig_type: "HUMANOID".into(),
        engine: "UNITY".into(),
        settings: obj(vec![
            ("export_def_bones", b(true)),
            ("export_all_influences", b(false)),
            ("max_influences", n(4.0)),
            ("export_yup", b(true)),
            ("bake_animations", b(true)),
            ("units_scale_100", b(false)),
        ]),
    }
}

pub fn ue5_mannequin() -> ExportProfile {
    ExportProfile {
        name: "ue5_mannequin".into(),
        format: "FBX".into(),
        rig_type: "HUMANOID".into(),
        engine: "UNREAL".into(),
        settings: obj(vec![
            ("export_def_bones", b(true)),
            ("export_all_influences", b(false)),
            ("max_influences", n(4.0)),
            ("units_scale_100", b(true)),
            ("add_ik_bones", b(true)),
            ("smoothing_edge", b(true)),
            ("dummy_mesh", b(true)),
            ("bake_animations", b(true)),
        ]),
    }
}

pub fn godot_humanoid() -> ExportProfile {
    ExportProfile {
        name: "godot_humanoid".into(),
        format: "GLB".into(),
        rig_type: "HUMANOID".into(),
        engine: "GODOT".into(),
        settings: obj(vec![
            ("export_def_bones", b(true)),
            ("export_all_influences", b(false)),
            ("max_influences", n(4.0)),
            ("export_yup", b(true)),
            ("bake_animations", b(true)),
            ("forward_plus_z", b(true)),
        ]),
    }
}

pub fn vrm_humanoid() -> ExportProfile {
    ExportProfile {
        name: "vrm_humanoid".into(),
        format: "GLB".into(),
        rig_type: "HUMANOID".into(),
        engine: "VRM".into(),
        settings: obj(vec![
            ("export_def_bones", b(true)),
            ("export_all_influences", b(false)),
            ("max_influences", n(4.0)),
            ("export_yup", b(true)),
            ("bake_animations", b(true)),
            ("export_morph", b(true)),
        ]),
    }
}

pub fn mixamo() -> ExportProfile {
    ExportProfile {
        name: "mixamo".into(),
        format: "FBX".into(),
        rig_type: "HUMANOID".into(),
        engine: "MIXAMO".into(),
        settings: obj(vec![
            ("export_def_bones", b(true)),
            ("export_all_influences", b(false)),
            ("max_influences", n(4.0)),
            ("bake_animations", b(true)),
        ]),
    }
}

pub fn universal() -> ExportProfile {
    ExportProfile {
        name: "universal".into(),
        format: "GLTF_SEPARATE".into(),
        rig_type: "UNIVERSAL".into(),
        engine: "OTHER".into(),
        settings: obj(vec![
            ("export_def_bones", b(true)),
            ("export_all_influences", b(false)),
            ("max_influences", n(4.0)),
            ("export_yup", b(true)),
            ("bake_animations", b(true)),
        ]),
    }
}

pub fn builtin(name: &str) -> Result<ExportProfile, String> {
    match name {
        "dumal_gltf" => Ok(dumal_gltf()),
        "lampiao_gltf" => Ok(lampiao_gltf()),
        "unity_humanoid" => Ok(unity_humanoid()),
        "ue5_mannequin" => Ok(ue5_mannequin()),
        "godot_humanoid" => Ok(godot_humanoid()),
        "vrm_humanoid" => Ok(vrm_humanoid()),
        "mixamo" => Ok(mixamo()),
        "universal" => Ok(universal()),
        other => Err(format!(
            "unknown export profile '{other}' (expected dumal_gltf|lampiao_gltf|unity_humanoid|ue5_mannequin|godot_humanoid|vrm_humanoid|mixamo|universal)"
        )),
    }
}

pub const PROFILE_NAMES: [&str; 8] = [
    "dumal_gltf",
    "lampiao_gltf",
    "unity_humanoid",
    "ue5_mannequin",
    "godot_humanoid",
    "vrm_humanoid",
    "mixamo",
    "universal",
];

/// Rename a deform bone for export under a profile.
///
/// Humanoid engine profiles apply their template names; everything else
/// (Universal, Dumal, Lampiao) keeps clean addon names without the `c_`
/// control prefix. Unmapped bones (twist extras, creature bones, `cc_*`
/// custom bones) keep their cleaned name in every profile.
pub fn rename_for_profile(profile: &ExportProfile, deform_name: &str) -> String {
    let (base, side) = split_side(deform_name);
    let side_char = side.chars().nth(1).unwrap_or('x');
    if profile.is_humanoid() {
        let mapped = match profile.engine.as_str() {
            "UNITY" => unity_humanoid_name(&base, side_char),
            "UNREAL" => ue_mannequin_name(&base, side_char),
            "GODOT" => godot_humanoid_name(&base, side_char),
            "VRM" => vrm_humanoid_name(&base, side_char),
            "MIXAMO" => mixamo_name(&base, side_char),
            _ => None,
        };
        if let Some(m) = mapped {
            return m;
        }
    }
    strip_control(deform_name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_profiles_exist_and_roundtrip() {
        for name in PROFILE_NAMES {
            let p = builtin(name).unwrap();
            assert_eq!(p.name, name);
            let back = ExportProfile::from_json(&p.to_json()).unwrap();
            assert_eq!(back, p);
            assert_eq!(back.setting_f64("max_influences", 4.0), 4.0);
        }
        assert!(builtin("nope").is_err());
    }

    #[test]
    fn dumal_and_lampiao_matches_spec() {
        let d = dumal_gltf();
        assert_eq!(d.format, "GLB");
        assert!(d.setting_bool("export_def_bones", false));
        assert!(!d.setting_bool("export_all_influences", true));
        assert!(d.setting_bool("export_yup", false));
        assert!(d.setting_bool("bake_animations", false));
        let l = lampiao_gltf();
        assert!(l.setting_bool("export_anim_slide_to_zero", false));
        assert!(l.setting_bool("export_morph", false));
        assert!(!l.setting_bool("lampiao_bridge_hook", true));
    }

    #[test]
    fn renames_follow_profile() {
        assert_eq!(
            rename_for_profile(&ue5_mannequin(), "arm_stretch.l"),
            "upperarm_l"
        );
        assert_eq!(rename_for_profile(&ue5_mannequin(), "root.x"), "pelvis");
        assert_eq!(
            rename_for_profile(&unity_humanoid(), "thigh_stretch.r"),
            "RightUpperLeg"
        );
        // Universal ecosystem profiles keep clean names.
        assert_eq!(
            rename_for_profile(&dumal_gltf(), "arm_stretch.l"),
            "arm_stretch.l"
        );
        assert_eq!(
            rename_for_profile(&lampiao_gltf(), "c_arm_twist_offset.l"),
            "arm_twist_offset.l"
        );
        assert_eq!(rename_for_profile(&universal(), "cc_sword"), "cc_sword");
        // Unmapped humanoid bones keep cleaned names.
        assert_eq!(
            rename_for_profile(&unity_humanoid(), "forearm_twist.l"),
            "forearm_twist.l"
        );
    }
}
