// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! `RigDef` data model and JSON schema (`arpc.rig`, version 1) — SPEC §11.
//!
//! `RigDef` is the single source of truth before Match-to-Rig; afterwards a
//! host (e.g. Blender) stores a snapshot of the same JSON on the armature
//! to allow "Edit Reference Bones" without losing options.

use crate::json::Json;
use crate::mathx::{self, Vec3};
use std::collections::HashSet;

pub const SCHEMA: &str = "arpc.rig";
pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq)]
pub struct RefBone {
    pub name: String,
    pub head: Vec3,
    pub tail: Vec3,
    pub parent: Option<String>,
    pub limb: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LimbDef {
    pub name: String,
    pub kind: String,
    pub enabled: bool,
    /// Free-form per-limb options as a JSON object (count, twist bones, ...).
    pub options: Json,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BindSettings {
    pub engine: String, // "HEAT" | "VOXEL"
    pub split_parts: bool,
    pub preserve_volume: bool,
    pub max_influences: u32,
}

impl Default for BindSettings {
    fn default() -> Self {
        BindSettings {
            engine: "HEAT".to_string(),
            split_parts: true,
            preserve_volume: false,
            max_influences: 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FacialSettings {
    pub enabled: bool,
    pub mode: String, // "BONES" | "SHAPE_KEYS" | "MIXED"
    pub features: Vec<String>,
}

impl Default for FacialSettings {
    fn default() -> Self {
        FacialSettings {
            enabled: true,
            mode: "BONES".to_string(),
            features: vec![
                "Eyebrows".into(),
                "Eyes".into(),
                "Nose".into(),
                "Lips".into(),
                "Tongue".into(),
                "Teeth".into(),
                "Chin".into(),
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RigDef {
    pub name: String,
    pub preset: String, // human | dog | horse | bird | empty
    pub forward: String,
    pub up: String,
    pub unit_scale: f32,
    pub bones: Vec<RefBone>,
    pub limbs: Vec<LimbDef>,
    pub facial: FacialSettings,
    pub custom_bones: Vec<String>,
    pub bind: BindSettings,
    pub export_profiles: Vec<String>,
}

impl RigDef {
    pub fn new(name: &str, preset: &str) -> RigDef {
        RigDef {
            name: name.to_string(),
            preset: preset.to_string(),
            forward: "-Y".to_string(),
            up: "Z".to_string(),
            unit_scale: 1.0,
            bones: Vec::new(),
            limbs: Vec::new(),
            facial: FacialSettings::default(),
            custom_bones: Vec::new(),
            bind: BindSettings::default(),
            export_profiles: vec![
                "dumal_gltf".into(),
                "lampiao_gltf".into(),
                "unity_humanoid".into(),
                "ue5_mannequin".into(),
                "godot_humanoid".into(),
            ],
        }
    }

    pub fn bone(&self, name: &str) -> Option<&RefBone> {
        self.bones.iter().find(|b| b.name == name)
    }

    /// Validation errors (empty = valid). Checks: duplicate names, missing
    /// parents, zero-length bones, non-finite coordinates.
    pub fn validate(&self) -> Vec<String> {
        let mut errors = Vec::new();
        let mut seen: HashSet<&str> = HashSet::new();
        for b in &self.bones {
            if !seen.insert(b.name.as_str()) {
                errors.push(format!("duplicate reference bone '{}'", b.name));
            }
            if !b.head.is_finite() || !b.tail.is_finite() {
                errors.push(format!("bone '{}' has non-finite coordinates", b.name));
                continue;
            }
            if (b.tail - b.head).length() < mathx::MIN_BONE_LENGTH {
                errors.push(format!("bone '{}' has (near-)zero length", b.name));
            }
            if let Some(parent) = &b.parent {
                if !seen.contains(parent.as_str()) && !self.bones.iter().any(|x| &x.name == parent)
                {
                    errors.push(format!(
                        "bone '{}' references missing parent '{}'",
                        b.name, parent
                    ));
                }
            }
        }
        errors
    }

    pub fn to_json(&self) -> Json {
        let bones: Vec<Json> = self
            .bones
            .iter()
            .map(|b| {
                Json::obj(vec![
                    ("name".into(), Json::s(&b.name)),
                    (
                        "head".into(),
                        Json::Arr(
                            b.head
                                .to_array()
                                .iter()
                                .map(|v| Json::num(*v as f64))
                                .collect(),
                        ),
                    ),
                    (
                        "tail".into(),
                        Json::Arr(
                            b.tail
                                .to_array()
                                .iter()
                                .map(|v| Json::num(*v as f64))
                                .collect(),
                        ),
                    ),
                    (
                        "parent".into(),
                        match &b.parent {
                            Some(p) => Json::s(p),
                            None => Json::Null,
                        },
                    ),
                    ("limb".into(), Json::s(&b.limb)),
                ])
            })
            .collect();
        let limbs: Vec<Json> = self
            .limbs
            .iter()
            .map(|l| {
                Json::obj(vec![
                    ("name".into(), Json::s(&l.name)),
                    ("kind".into(), Json::s(&l.kind)),
                    ("enabled".into(), Json::Bool(l.enabled)),
                    ("options".into(), l.options.clone()),
                ])
            })
            .collect();
        Json::obj(vec![
            ("schema".into(), Json::s(SCHEMA)),
            ("version".into(), Json::num(SCHEMA_VERSION as f64)),
            ("name".into(), Json::s(&self.name)),
            ("preset".into(), Json::s(&self.preset)),
            ("forward".into(), Json::s(&self.forward)),
            ("up".into(), Json::s(&self.up)),
            ("unit_scale".into(), Json::num(self.unit_scale as f64)),
            ("bones".into(), Json::Arr(bones)),
            ("limbs".into(), Json::Arr(limbs)),
            (
                "facial".into(),
                Json::obj(vec![
                    ("enabled".into(), Json::Bool(self.facial.enabled)),
                    ("mode".into(), Json::s(&self.facial.mode)),
                    (
                        "features".into(),
                        Json::Arr(self.facial.features.iter().map(|f| Json::s(f)).collect()),
                    ),
                ]),
            ),
            (
                "custom_bones".into(),
                Json::Arr(self.custom_bones.iter().map(|c| Json::s(c)).collect()),
            ),
            (
                "bind".into(),
                Json::obj(vec![
                    ("engine".into(), Json::s(&self.bind.engine)),
                    ("split_parts".into(), Json::Bool(self.bind.split_parts)),
                    (
                        "preserve_volume".into(),
                        Json::Bool(self.bind.preserve_volume),
                    ),
                    (
                        "max_influences".into(),
                        Json::num(self.bind.max_influences as f64),
                    ),
                ]),
            ),
            (
                "export_profiles".into(),
                Json::Arr(self.export_profiles.iter().map(|p| Json::s(p)).collect()),
            ),
        ])
    }

    pub fn to_json_string(&self) -> String {
        crate::json::stringify(&self.to_json())
    }

    pub fn from_json(v: &Json) -> Result<RigDef, String> {
        let schema = v.get("schema").and_then(|x| x.as_str()).unwrap_or("");
        if schema != SCHEMA {
            return Err(format!("expected schema '{SCHEMA}', got '{schema}'"));
        }
        let version = v.get("version").and_then(|x| x.as_f64()).unwrap_or(0.0) as i64;
        if version != SCHEMA_VERSION as i64 {
            return Err(format!("unsupported {SCHEMA} version {version}"));
        }
        let get_str = |key: &str| -> String {
            v.get(key)
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string()
        };
        let parse_vec3 = |j: Option<&Json>, field: &str, bone_name: &str| -> Result<Vec3, String> {
            let arr = j
                .and_then(|x| x.as_arr())
                .ok_or_else(|| format!("bone '{bone_name}' field '{field}' must be [x,y,z]"))?;
            if arr.len() != 3 {
                return Err(format!(
                    "bone '{bone_name}' field '{field}' must have 3 components"
                ));
            }
            let mut c = [0.0f32; 3];
            for i in 0..3 {
                c[i] = arr[i].as_f64().ok_or_else(|| {
                    format!("bone '{bone_name}' field '{field}' component {i} not a number")
                })? as f32;
            }
            Ok(Vec3::new(c[0], c[1], c[2]))
        };

        let mut bones = Vec::new();
        if let Some(arr) = v.get("bones").and_then(|x| x.as_arr()) {
            for item in arr {
                let name = item
                    .get("name")
                    .and_then(|x| x.as_str())
                    .ok_or("bone without name")?
                    .to_string();
                bones.push(RefBone {
                    head: parse_vec3(item.get("head"), "head", &name)?,
                    tail: parse_vec3(item.get("tail"), "tail", &name)?,
                    parent: item
                        .get("parent")
                        .and_then(|x| x.as_str())
                        .map(|s| s.to_string()),
                    limb: item
                        .get("limb")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string(),
                    name,
                });
            }
        }
        let mut limbs = Vec::new();
        if let Some(arr) = v.get("limbs").and_then(|x| x.as_arr()) {
            for item in arr {
                limbs.push(LimbDef {
                    name: item
                        .get("name")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .into(),
                    kind: item
                        .get("kind")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .into(),
                    enabled: item
                        .get("enabled")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(true),
                    options: item.get("options").cloned().unwrap_or(Json::obj(vec![])),
                });
            }
        }
        let facial = match v.get("facial") {
            Some(f) => FacialSettings {
                enabled: f.get("enabled").and_then(|x| x.as_bool()).unwrap_or(true),
                mode: f
                    .get("mode")
                    .and_then(|x| x.as_str())
                    .unwrap_or("BONES")
                    .into(),
                features: f
                    .get("features")
                    .and_then(|x| x.as_arr())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default(),
            },
            None => FacialSettings::default(),
        };
        let bind = match v.get("bind") {
            Some(b) => BindSettings {
                engine: b
                    .get("engine")
                    .and_then(|x| x.as_str())
                    .unwrap_or("HEAT")
                    .into(),
                split_parts: b
                    .get("split_parts")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(true),
                preserve_volume: b
                    .get("preserve_volume")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(false),
                max_influences: b
                    .get("max_influences")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(4.0) as u32,
            },
            None => BindSettings::default(),
        };
        let custom_bones = v
            .get("custom_bones")
            .and_then(|x| x.as_arr())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let export_profiles = v
            .get("export_profiles")
            .and_then(|x| x.as_arr())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        Ok(RigDef {
            name: get_str("name"),
            preset: get_str("preset"),
            forward: {
                let f = get_str("forward");
                if f.is_empty() {
                    "-Y".into()
                } else {
                    f
                }
            },
            up: {
                let u = get_str("up");
                if u.is_empty() {
                    "Z".into()
                } else {
                    u
                }
            },
            unit_scale: v.get("unit_scale").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
            bones,
            limbs,
            facial,
            custom_bones,
            bind,
            export_profiles,
        })
    }

    pub fn from_json_str(text: &str) -> Result<RigDef, String> {
        let v = crate::json::parse(text)?;
        RigDef::from_json(&v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets;

    #[test]
    fn json_roundtrip_human() {
        let rig = presets::human("character1");
        let text = rig.to_json_string();
        let back = RigDef::from_json_str(&text).unwrap();
        assert_eq!(back.name, "character1");
        assert_eq!(back.bones.len(), rig.bones.len());
        assert_eq!(back.bones[0].name, rig.bones[0].name);
        assert!(back.validate().is_empty(), "{:?}", back.validate());
    }

    #[test]
    fn wrong_schema_rejected() {
        assert!(RigDef::from_json_str(r#"{"schema":"nope","version":1}"#).is_err());
    }

    #[test]
    fn zero_length_bone_detected() {
        let mut rig = RigDef::new("t", "empty");
        rig.bones.push(RefBone {
            name: "root_ref.x".into(),
            head: Vec3::new(0.0, 0.0, 0.0),
            tail: Vec3::new(0.0, 0.0, 0.0),
            parent: None,
            limb: "spine".into(),
        });
        assert!(!rig.validate().is_empty());
    }
}
