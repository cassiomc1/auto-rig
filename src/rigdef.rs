// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! `RigDef` data model and JSON schema (`arpc.rig`, version 1) — SPEC §11.
//!
//! `RigDef` is the single source of truth before Match-to-Rig; afterwards a
//! host (e.g. Blender) stores a snapshot of the same JSON on the armature
//! to allow "Edit Reference Bones" without losing options.

use crate::json::Json;
use crate::mathx::{self, Vec3};
use std::collections::HashMap;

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

    /// True when every bone with a parent appears strictly after its parent (`parent_index < bone_index`),
    /// enabling deterministic single-pass forward traversal.
    pub fn is_topologically_ordered(&self) -> bool {
        let index_of: HashMap<&str, usize> = self
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        for (i, b) in self.bones.iter().enumerate() {
            if let Some(parent) = &b.parent {
                match index_of.get(parent.as_str()) {
                    Some(&pi) if pi < i => {}
                    _ => return false,
                }
            }
        }
        true
    }

    /// Validate hierarchy, bone geometry, and unit scale; an empty list means valid.
    pub fn validate(&self) -> Vec<String> {
        let mut errors = Vec::new();
        if !self.unit_scale.is_finite() || self.unit_scale <= 0.0 {
            errors.push("unit_scale must be finite and positive".into());
        }
        let mut indices: HashMap<&str, usize> = HashMap::new();
        for (i, b) in self.bones.iter().enumerate() {
            if b.name.trim().is_empty() {
                errors.push(format!("reference bone {i} needs a name"));
            }
            if indices.insert(b.name.as_str(), i).is_some() {
                errors.push(format!("duplicate reference bone '{}'", b.name));
            }
        }
        let mut parents = vec![None; self.bones.len()];
        for (i, b) in self.bones.iter().enumerate() {
            if !b.head.is_finite() || !b.tail.is_finite() {
                errors.push(format!("bone '{}' has non-finite coordinates", b.name));
            } else if (b.tail - b.head).length() < mathx::MIN_BONE_LENGTH {
                errors.push(format!("bone '{}' has (near-)zero length", b.name));
            }
            if let Some(parent) = &b.parent {
                parents[i] = indices.get(parent.as_str()).copied();
                if parents[i].is_none() {
                    errors.push(format!(
                        "bone '{}' references missing parent '{}'",
                        b.name, parent
                    ));
                }
            }
        }

        // 0 = unvisited, 1 = on the current path, 2 = finished.
        let mut states = vec![0u8; self.bones.len()];
        for start in 0..self.bones.len() {
            let mut current = Some(start);
            while let Some(i) = current {
                if states[i] != 0 {
                    if states[i] == 1 {
                        errors.push(format!(
                            "parent cycle involving bone '{}'",
                            self.bones[i].name
                        ));
                    }
                    break;
                }
                states[i] = 1;
                current = parents[i];
            }
            current = Some(start);
            while let Some(i) = current {
                if states[i] != 1 {
                    break;
                }
                states[i] = 2;
                current = parents[i];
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
        let version = v.get("version").and_then(|x| x.as_f64()).unwrap_or(0.0);
        if version != SCHEMA_VERSION as f64 {
            return Err(format!("unsupported {SCHEMA} version {version}"));
        }
        let get_str = |key: &str| -> String {
            v.get(key)
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string()
        };
        let parse_vec3 = |j: Option<&Json>, field: &str, bone_name: &str| {
            mathx::parse_vec3(
                j.unwrap_or(&Json::Null),
                &format!("bone '{bone_name}' {field}"),
            )
        };

        let mut bones = Vec::new();
        let items = match v.get("bones") {
            None => &[][..],
            Some(Json::Arr(items)) => items.as_slice(),
            _ => return Err("rig.bones must be an array".into()),
        };
        for item in items {
            let name = item
                .get("name")
                .and_then(|x| x.as_str())
                .ok_or("bone without name")?
                .to_string();
            bones.push(RefBone {
                head: parse_vec3(item.get("head"), "head", &name)?,
                tail: parse_vec3(item.get("tail"), "tail", &name)?,
                parent: match item.get("parent") {
                    None | Some(Json::Null) => None,
                    Some(Json::Str(parent)) => Some(parent.clone()),
                    _ => return Err(format!("bone '{name}' parent must be a name or null")),
                },
                limb: item
                    .get("limb")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string(),
                name,
            });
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
            unit_scale: match v.get("unit_scale") {
                None => 1.0,
                Some(v) => v.as_f64().ok_or("unit_scale must be a number")? as f32,
            },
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

    fn bone(name: &str, parent: Option<&str>) -> RefBone {
        RefBone {
            name: name.into(),
            head: Vec3::new(0.0, 0.0, 0.0),
            tail: Vec3::new(0.0, 0.0, 1.0),
            parent: parent.map(str::to_string),
            limb: "spine".into(),
        }
    }

    #[test]
    fn self_parent_detected() {
        let mut rig = RigDef::new("t", "empty");
        rig.bones = vec![bone("root", Some("root"))];
        assert!(rig.validate().iter().any(|e| e.contains("parent cycle")));
    }

    #[test]
    fn multi_node_cycle_detected() {
        let mut rig = RigDef::new("t", "empty");
        rig.bones = vec![
            bone("child", Some("a")),
            bone("a", Some("b")),
            bone("b", Some("c")),
            bone("c", Some("a")),
        ];
        let errors = rig.validate();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("parent cycle"));
    }

    #[test]
    fn out_of_order_parents_valid() {
        let mut rig = RigDef::new("t", "empty");
        rig.bones = vec![
            bone("child", Some("middle")),
            bone("sibling", Some("middle")),
            bone("middle", Some("root")),
            bone("root", None),
        ];
        assert!(rig.validate().is_empty(), "{:?}", rig.validate());
    }

    #[test]
    fn missing_parent_and_invalid_coordinates_reported() {
        let mut rig = RigDef::new("t", "empty");
        let mut b = bone("child", Some("missing"));
        b.head = Vec3::new(f32::NAN, 0.0, 0.0);
        rig.bones.push(b);
        let errors = rig.validate();
        assert_eq!(errors.len(), 2, "{errors:?}");
        assert!(errors.iter().any(|e| e.contains("non-finite coordinates")));
        assert!(errors.iter().any(|e| e.contains("missing parent")));
    }

    #[test]
    fn unit_scale_must_be_finite_and_positive() {
        let mut rig = RigDef::new("t", "empty");
        for scale in [0.0, -0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            rig.unit_scale = scale;
            assert!(rig.validate().iter().any(|e| e.contains("unit_scale")));
        }
        rig.unit_scale = 0.01;
        assert!(rig.validate().is_empty());
    }

    #[test]
    fn empty_preset_valid() {
        assert!(RigDef::new("t", "empty").validate().is_empty());
    }

    #[test]
    fn only_exact_schema_version_accepted() {
        for version in ["1.5", "1.0000001", "0", "-1", "2", "null", "\"1\""] {
            let text = format!(r#"{{"schema":"arpc.rig","version":{version}}}"#);
            assert!(RigDef::from_json_str(&text).is_err(), "{text}");
        }
        assert!(RigDef::from_json_str(r#"{"schema":"arpc.rig"}"#).is_err());
        for version in ["1", "1.0"] {
            let text = format!(r#"{{"schema":"arpc.rig","version":{version}}}"#);
            assert!(RigDef::from_json_str(&text).is_ok(), "{text}");
        }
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
