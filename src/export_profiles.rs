// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Export profiles (SPEC section 9, schema `arpc.export` version 1).
//!
//! Two skeleton export types exist — **Universal** (any creature skeleton)
//! and **Humanoid** (human template + engine options). "Universal" is an
//! export type, never a rig preset.
//!
//! The ecosystem profile `lampiao_gltf` (lampiao Rust renderer) is
//! first-class: the addon lives in its own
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
    pub format: String,   // "GLB" | "FBX" | "GLTF_SEPARATE" | "PSK"
    pub rig_type: String, // "UNIVERSAL" | "HUMANOID"
    pub engine: String,   // LAMPIAO | UNITY | UNREAL | GODOT | OTHER
    pub settings: Json,
}

fn obj(pairs: Vec<(&str, Json)>) -> Json {
    Json::obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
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
    pub fn setting_bool(&self, key: &str) -> Option<bool> {
        self.settings.get(key).and_then(|x| x.as_bool())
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
            ("selected_only", Json::Bool(false)),
            ("export_def_bones", Json::Bool(true)),
            ("export_all_influences", Json::Bool(false)),
            ("max_influences", n(4.0)),
            ("export_yup", Json::Bool(true)),
            ("bake_animations", Json::Bool(true)),
            ("export_anim_slide_to_zero", Json::Bool(true)),
            ("export_morph", Json::Bool(true)),
            ("apply_modifiers", Json::Bool(true)),
            ("lampiao_bridge_hook", Json::Bool(false)),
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
            ("export_def_bones", Json::Bool(true)),
            ("export_all_influences", Json::Bool(false)),
            ("max_influences", n(4.0)),
            ("export_yup", Json::Bool(true)),
            ("bake_animations", Json::Bool(true)),
            ("units_scale_100", Json::Bool(false)),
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
            ("export_def_bones", Json::Bool(true)),
            ("export_all_influences", Json::Bool(false)),
            ("max_influences", n(4.0)),
            ("units_scale_100", Json::Bool(true)),
            ("add_ik_bones", Json::Bool(true)),
            ("smoothing_edge", Json::Bool(true)),
            ("dummy_mesh", Json::Bool(true)),
            ("bake_animations", Json::Bool(true)),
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
            ("export_def_bones", Json::Bool(true)),
            ("export_all_influences", Json::Bool(false)),
            ("max_influences", n(4.0)),
            ("export_yup", Json::Bool(true)),
            ("bake_animations", Json::Bool(true)),
            ("forward_plus_z", Json::Bool(true)),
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
            ("export_def_bones", Json::Bool(true)),
            ("export_all_influences", Json::Bool(false)),
            ("max_influences", n(4.0)),
            ("export_yup", Json::Bool(true)),
            ("bake_animations", Json::Bool(true)),
            ("export_morph", Json::Bool(true)),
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
            ("export_def_bones", Json::Bool(true)),
            ("export_all_influences", Json::Bool(false)),
            ("max_influences", n(4.0)),
            ("bake_animations", Json::Bool(true)),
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
            ("export_def_bones", Json::Bool(true)),
            ("export_all_influences", Json::Bool(false)),
            ("max_influences", n(4.0)),
            ("export_yup", Json::Bool(true)),
            ("bake_animations", Json::Bool(true)),
        ]),
    }
}

/// `unreal_psk` — Unreal ActorX PSK skeletal mesh + PSA animations, UE5
/// mannequin names, meters -> centimeters (x100), 16-bit indices.
pub fn unreal_psk() -> ExportProfile {
    ExportProfile {
        name: "unreal_psk".into(),
        format: "PSK".into(),
        rig_type: "HUMANOID".into(),
        engine: "UNREAL".into(),
        settings: obj(vec![
            ("export_def_bones", Json::Bool(true)),
            ("export_all_influences", Json::Bool(false)),
            ("max_influences", n(4.0)),
            ("units_scale_100", Json::Bool(true)),
            ("unit_scale", n(100.0)),
            ("bake_animations", Json::Bool(true)),
            ("export_psa", Json::Bool(true)),
            ("dummy_mesh", Json::Bool(true)),
        ]),
    }
}

/// Retired profile names that still resolve, so old RigDefs, scripts and MCP
/// calls keep working. `dumal_gltf` targeted DuMalEngine, which is
/// discontinued; it now resolves to `lampiao_gltf`.
pub const DEPRECATED_ALIASES: [(&str, &str); 1] = [("dumal_gltf", "lampiao_gltf")];

/// Default export profile for the CLI, MCP tools and new RigDefs.
pub const DEFAULT_PROFILE: &str = "lampiao_gltf";

/// The profile a name resolves to: itself, or the replacement of a
/// deprecated alias.
pub fn canonical_name(name: &str) -> &str {
    DEPRECATED_ALIASES
        .iter()
        .find(|(old, _)| *old == name)
        .map_or(name, |(_, new)| new)
}

/// Whether `name` is a deprecated alias.
pub fn is_deprecated(name: &str) -> bool {
    DEPRECATED_ALIASES.iter().any(|(old, _)| *old == name)
}

pub fn builtin(name: &str) -> Result<ExportProfile, String> {
    match canonical_name(name) {
        "lampiao_gltf" => Ok(lampiao_gltf()),
        "unity_humanoid" => Ok(unity_humanoid()),
        "ue5_mannequin" => Ok(ue5_mannequin()),
        "godot_humanoid" => Ok(godot_humanoid()),
        "vrm_humanoid" => Ok(vrm_humanoid()),
        "mixamo" => Ok(mixamo()),
        "universal" => Ok(universal()),
        "unreal_psk" => Ok(unreal_psk()),
        other => Err(format!(
            "unknown export profile '{other}' (expected lampiao_gltf|unity_humanoid|ue5_mannequin|godot_humanoid|vrm_humanoid|mixamo|universal|unreal_psk)"
        )),
    }
}

pub const PROFILE_NAMES: [&str; 8] = [
    "lampiao_gltf",
    "unity_humanoid",
    "ue5_mannequin",
    "godot_humanoid",
    "vrm_humanoid",
    "mixamo",
    "universal",
    "unreal_psk",
];

/// Rename a deform bone for export under a profile.
///
/// Humanoid engine profiles apply their template names; everything else
/// (Universal, Lampiao) keeps clean addon names without the `c_`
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
    fn lampiao_matches_spec() {
        let l = lampiao_gltf();
        assert_eq!(l.format, "GLB");
        assert_eq!(l.setting_bool("export_def_bones"), Some(true));
        assert_eq!(l.setting_bool("export_all_influences"), Some(false));
        assert_eq!(l.setting_bool("export_yup"), Some(true));
        assert_eq!(l.setting_bool("bake_animations"), Some(true));
        assert_eq!(l.setting_bool("export_anim_slide_to_zero"), Some(true));
        assert_eq!(l.setting_bool("export_morph"), Some(true));
        assert_eq!(l.setting_bool("lampiao_bridge_hook"), Some(false));
    }

    #[test]
    fn deprecated_dumal_alias_resolves_to_lampiao() {
        assert!(is_deprecated("dumal_gltf"));
        assert!(!is_deprecated("lampiao_gltf"));
        assert_eq!(canonical_name("dumal_gltf"), "lampiao_gltf");
        assert_eq!(builtin("dumal_gltf").unwrap(), lampiao_gltf());
        assert!(!PROFILE_NAMES.contains(&"dumal_gltf"));
        assert!(PROFILE_NAMES.contains(&DEFAULT_PROFILE));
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
            rename_for_profile(&universal(), "arm_stretch.l"),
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
