// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Animation contract: what each clip of a character means to a game, written down instead of guessed from clip
//! names. Per clip: a loop flag, the authored ground speed (`speed_mps`, for in-place locomotion), named events in
//! seconds from the clip start (`hit`, `active_start`, `active_end`, `footstep.L`, `release`, `cancel_ok`, …), and
//! optional `blend_direction` / `root_motion` notes passed through untouched.
//!
//! A contract comes from a sidecar `animation-contract.json` (the Blender host writes one from each action's pose
//! markers and its `loop` / `speed_mps` custom properties) or from `animations[].extras` in the GLB (keys `loop`,
//! `speed_mps`, `events`). [`check`] holds it against the clips actually in the file; the state machine reads it
//! before the clip names and the loop seams.
//!
//! ```json
//! {"format": "arp-clone.animation-contract/1", "fps": 30,
//!  "clips": [{"name": "Walk", "loop": true, "speed_mps": 1.4, "length_s": 1.0,
//!             "events": [{"name": "footstep.L", "t": 0.0}, {"name": "footstep.R", "t": 0.5}]},
//!            {"name": "Attack", "loop": false, "events": {"active_start": 0.2, "hit": 0.3, "active_end": 0.45}}]}
//! ```
//! `events` may also be an object of `name: seconds` (or `name: [seconds, …]`).

use crate::glb_anim::ClipSummary;
use crate::json::Json;

pub const FORMAT: &str = "arp-clone.animation-contract/1";

/// One named moment of a clip, seconds from its first key.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub name: String,
    pub t: f64,
}

/// What a clip means to the game.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ClipTerms {
    pub name: String,
    pub looping: Option<bool>,
    pub speed_mps: Option<f64>,
    pub length_s: Option<f64>,
    pub events: Vec<Event>,
    /// Other keys of the clip entry (`blend_direction`, `root_motion`, `frame_range`, …), kept as written.
    pub extra: Vec<(String, Json)>,
}

/// A character's animation contract.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Contract {
    pub fps: Option<f64>,
    pub clips: Vec<ClipTerms>,
}

impl Contract {
    /// Exact names take precedence. A bare clip name can match a qualified one,
    /// but an entry for A|Walk must never supply B|Walk's events.
    pub fn terms(&self, glb_name: &str) -> Option<&ClipTerms> {
        self.term_index(glb_name).map(|i| &self.clips[i])
    }

    fn term_index(&self, name: &str) -> Option<usize> {
        self.clips.iter().position(|c| c.name == name).or_else(|| {
            let mut matches = self.clips.iter().enumerate().filter(|(_, c)| {
                crate::glb_anim::clip_matches(name, &c.name)
                    || crate::glb_anim::clip_matches(&c.name, name)
            });
            let (index, _) = matches.next()?;
            matches.next().is_none().then_some(index)
        })
    }
}

fn parse_events(v: &Json, clip: &str) -> Result<Vec<Event>, String> {
    let bad = |what: &str| format!("clip '{clip}': {what}");
    let mut out = Vec::new();
    match v {
        Json::Null => {}
        Json::Arr(items) => {
            for (i, e) in items.iter().enumerate() {
                let name = e
                    .get("name")
                    .and_then(Json::as_str)
                    .ok_or_else(|| bad(&format!("events[{i}] needs a \"name\"")))?;
                let t = e
                    .get("t")
                    .or_else(|| e.get("time"))
                    .and_then(Json::as_f64)
                    .ok_or_else(|| bad(&format!("events[{i}] needs \"t\" (seconds)")))?;
                out.push(Event {
                    name: name.to_string(),
                    t,
                });
            }
        }
        Json::Obj(pairs) => {
            for (name, t) in pairs {
                match t {
                    Json::Num(t) => out.push(Event {
                        name: name.clone(),
                        t: *t,
                    }),
                    Json::Arr(ts) => {
                        for t in ts {
                            let t = t
                                .as_f64()
                                .ok_or_else(|| bad(&format!("event '{name}' times are seconds")))?;
                            out.push(Event {
                                name: name.clone(),
                                t,
                            });
                        }
                    }
                    _ => return Err(bad(&format!("event '{name}' must be seconds or a list"))),
                }
            }
        }
        _ => return Err(bad("\"events\" must be a list or an object")),
    }
    out.sort_by(|a, b| a.t.total_cmp(&b.t).then_with(|| a.name.cmp(&b.name)));
    Ok(out)
}

fn parse_terms(name: &str, v: &Json) -> Result<ClipTerms, String> {
    if name.trim().is_empty() {
        return Err("clip names must not be empty".into());
    }
    let mut t = ClipTerms {
        name: name.to_string(),
        ..ClipTerms::default()
    };
    let Some(pairs) = v.as_obj() else {
        return Err(format!("clip '{name}' must be an object"));
    };
    for (k, val) in pairs {
        match k.as_str() {
            "name" => {}
            "loop" => {
                t.looping = Some(
                    val.as_bool()
                        .or_else(|| val.as_f64().map(|x| x != 0.0))
                        .ok_or(format!("clip '{name}': \"loop\" must be true or false"))?,
                )
            }
            "speed_mps" => {
                t.speed_mps = Some(
                    val.as_f64()
                        .ok_or(format!("clip '{name}': \"speed_mps\" must be a number"))?,
                )
            }
            "length_s" => {
                t.length_s = Some(
                    val.as_f64()
                        .ok_or(format!("clip '{name}': \"length_s\" must be a number"))?,
                )
            }
            "events" => t.events = parse_events(val, name)?,
            _ => t.extra.push((k.clone(), val.clone())),
        }
    }
    Ok(t)
}

/// A contract from its JSON (see the module docs).
pub fn parse(v: &Json) -> Result<Contract, String> {
    if let Some(f) = v.get("format").and_then(Json::as_str) {
        if f != FORMAT {
            return Err(format!("unknown contract format '{f}' (expected {FORMAT})"));
        }
    }
    let clips = v
        .get("clips")
        .ok_or("an animation contract needs \"clips\"")?;
    let mut out = Contract {
        fps: v
            .get("fps")
            .map(|v| {
                v.as_f64()
                    .filter(|f| f.is_finite() && *f > 0.0)
                    .ok_or("contract fps must be a positive number")
            })
            .transpose()?,
        clips: Vec::new(),
    };
    match clips {
        Json::Arr(items) => {
            for (i, c) in items.iter().enumerate() {
                let name = c
                    .get("name")
                    .and_then(Json::as_str)
                    .ok_or(format!("clips[{i}] needs a \"name\""))?;
                out.clips.push(parse_terms(name, c)?);
            }
        }
        Json::Obj(pairs) => {
            for (name, c) in pairs {
                out.clips.push(parse_terms(name, c)?);
            }
        }
        _ => return Err("\"clips\" must be a list or an object".into()),
    }
    let mut names = std::collections::HashSet::new();
    for clip in &out.clips {
        if !names.insert(&clip.name) {
            return Err(format!("duplicate contract clip '{}'", clip.name));
        }
    }
    Ok(out)
}

/// The contract a GLB carries in `animations[].extras` (keys `loop`, `speed_mps`, `events`, `length_s`); `None`
/// when no animation has any of them.
pub fn from_extras(extras: &[(String, Json)]) -> Result<Option<Contract>, String> {
    let mut out = Contract::default();
    for (name, ex) in extras {
        let Some(pairs) = ex.as_obj() else { continue };
        let keys = ["loop", "speed_mps", "events", "length_s"];
        let picked: Vec<(String, Json)> = pairs
            .iter()
            .filter(|(k, _)| keys.contains(&k.as_str()))
            .cloned()
            .collect();
        if picked.is_empty() {
            continue;
        }
        let mut terms = parse_terms(name, &Json::Obj(picked))?;
        for key in [
            "blend_direction",
            "root_motion",
            "interruptible",
            "cancel_window",
        ] {
            if let Some(value) = ex.get(key) {
                terms.extra.push((key.to_owned(), value.clone()));
            }
        }
        out.clips.push(terms);
    }
    Ok((!out.clips.is_empty()).then_some(out))
}

/// Loop seams under which a clip counts as closed (same as the state machine's).
pub const LOOP_ROT_DEG: f64 = 0.5;
pub const LOOP_TRANSLATION: f64 = 0.01;

/// Holds a contract against the clips in a GLB. Errors: a contract clip missing from the file, an event outside
/// the clip, a negative or non-finite speed. Warnings:
/// a clip the contract does not cover, a length that disagrees with the file by more than a frame and 2%, a loop
/// flag on a clip whose end does not meet its start, locomotion (`speed_mps` > 0) that does not loop.
pub fn check(contract: &Contract, clips: &[ClipSummary]) -> Json {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let rows = validate(contract, clips, &mut errors, &mut warnings)
        .into_iter()
        .map(|(c, clip)| {
            Json::obj(vec![
                ("name".into(), Json::s(&c.name)),
                ("glb_clip".into(), Json::s(&clip.name)),
                ("duration".into(), Json::num(clip.duration)),
                ("loop".into(), c.looping.map_or(Json::Null, Json::Bool)),
                ("closed_seam".into(), Json::Bool(closed_seam(clip))),
                (
                    "speed_mps".into(),
                    c.speed_mps.map_or(Json::Null, Json::num),
                ),
                ("events".into(), events_json(&c.events)),
            ])
        })
        .collect();
    Json::obj(vec![
        ("format".into(), Json::s(FORMAT)),
        ("ok".into(), Json::Bool(errors.is_empty())),
        ("clips".into(), Json::Arr(rows)),
        (
            "errors".into(),
            Json::Arr(errors.into_iter().map(Json::Str).collect()),
        ),
        (
            "warnings".into(),
            Json::Arr(warnings.into_iter().map(Json::Str).collect()),
        ),
    ])
}

pub(crate) fn closed_seam(clip: &ClipSummary) -> bool {
    clip.rotation_seam_deg < LOOP_ROT_DEG && clip.translation_seam < LOOP_TRANSLATION
}

/// Return all matched pairs in contract order. Delivery only needs the diagnostics.
pub(crate) fn validate<'a>(
    contract: &'a Contract,
    clips: &'a [ClipSummary],
    errors: &mut Vec<String>,
    warnings: &mut Vec<String>,
) -> Vec<(&'a ClipTerms, &'a ClipSummary)> {
    let frame = 1.0 / contract.fps.filter(|f| *f > 0.0).unwrap_or(30.0);
    let mut rows = Vec::new();
    // Resolve once per GLB clip. A shared short name can cover multiple rigs,
    // whose actual durations and loop seams can differ.
    let mut matched = vec![Vec::new(); contract.clips.len()];
    for clip in clips {
        if let Some(i) = contract.term_index(&clip.name) {
            matched[i].push(clip);
        } else {
            warnings.push(format!("GLB clip '{}' has no contract entry", clip.name));
        }
    }
    for (c, matches) in contract.clips.iter().zip(matched) {
        if matches.is_empty() {
            errors.push(format!(
                "clip '{}' is in the contract but not in the GLB",
                c.name
            ));
        }
        if let Some(v) = c.speed_mps {
            if !(v.is_finite() && v >= 0.0) {
                errors.push(format!(
                    "clip '{}': speed_mps must be a non-negative number",
                    c.name
                ));
            } else if v > 0.0 && c.looping == Some(false) {
                warnings.push(format!(
                    "clip '{}': speed_mps {v} on a clip that does not loop",
                    c.name
                ));
            }
        }
        let shared = matches.len() > 1;
        for clip in matches {
            let name = if shared { &clip.name } else { &c.name };
            let tol = 1e-3_f64.max(frame * 0.5);
            for e in &c.events {
                if !(e.t.is_finite() && e.t >= -tol && e.t <= clip.duration + tol) {
                    errors.push(format!(
                        "clip '{name}': event '{}' at {:.3} s is outside the clip (0..{:.3} s)",
                        e.name, e.t, clip.duration
                    ));
                }
            }
            if let Some(l) = c.length_s {
                if (l - clip.duration).abs() > frame.max(0.02 * clip.duration) {
                    warnings.push(format!(
                        "clip '{name}': length_s {l:.3} but the GLB clip lasts {:.3} s",
                        clip.duration
                    ));
                }
            }
            if c.looping == Some(true) && !closed_seam(clip) {
                warnings.push(format!(
                    "clip '{name}': marked loop but its end does not meet its start (rotation seam {:.2} deg, translation seam {:.4}); try repair-loop",
                    clip.rotation_seam_deg, clip.translation_seam
                ));
            }
            rows.push((c, clip));
        }
    }
    rows
}

pub fn events_json(events: &[Event]) -> Json {
    Json::Arr(
        events
            .iter()
            .map(|e| {
                Json::obj(vec![
                    ("name".into(), Json::s(&e.name)),
                    ("t".into(), Json::num(e.t)),
                ])
            })
            .collect(),
    )
}

/// Reads `--contract`: a JSON file, or `extras` for the GLB's own `animations[].extras`.
pub fn load(spec: &str, glb: &[u8]) -> Result<Contract, String> {
    if spec == "extras" {
        let ex = crate::glb_anim::animation_extras(glb)?;
        return from_extras(&ex)?
            .ok_or_else(|| "the GLB's animations carry no loop/speed_mps/events extras".into());
    }
    let text = std::fs::read_to_string(spec).map_err(|e| format!("cannot read {spec}: {e}"))?;
    parse(&crate::json::parse(&text)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(name: &str, duration: f64, rot: f64) -> ClipSummary {
        ClipSummary {
            name: name.into(),
            duration,
            rotation_seam_deg: rot,
            translation_seam: 0.0,
        }
    }

    #[test]
    fn contract_parses_both_event_forms_and_checks_against_the_file() {
        let v = crate::json::parse(
            r#"{"format": "arp-clone.animation-contract/1", "fps": 30, "clips": [
                {"name": "Walk", "loop": true, "speed_mps": 1.4, "events": [{"name": "footstep.R", "t": 0.5}, {"name": "footstep.L", "t": 0}]},
                {"name": "Attack", "loop": false, "events": {"hit": 0.3, "active_start": 0.2}, "blend_direction": "forward"},
                {"name": "Missing", "loop": true}]}"#,
        )
        .unwrap();
        let c = parse(&v).unwrap();
        assert_eq!(c.clips[0].events[0].name, "footstep.L");
        assert_eq!(c.clips[1].events[0].name, "active_start");
        assert_eq!(c.clips[1].extra[0].0, "blend_direction");
        let clips = [
            clip("Armature|Walk", 1.0, 3.0),
            clip("Armature|Attack", 0.25, 9.0),
            clip("Armature|Idle", 2.0, 0.0),
        ];
        let rep = check(&c, &clips);
        let errs: Vec<&str> = rep
            .get("errors")
            .unwrap()
            .as_arr()
            .unwrap()
            .iter()
            .filter_map(Json::as_str)
            .collect();
        let warns: Vec<&str> = rep
            .get("warnings")
            .unwrap()
            .as_arr()
            .unwrap()
            .iter()
            .filter_map(Json::as_str)
            .collect();
        assert!(errs.iter().any(|e| e.contains("'Missing'")), "{errs:?}");
        assert!(
            errs.iter().any(|e| e.contains("'hit'")),
            "hit at 0.3 s is past a 0.25 s clip: {errs:?}"
        );
        assert!(
            warns.iter().any(|w| w.contains("'Walk': marked loop")),
            "{warns:?}"
        );
        assert!(
            warns.iter().any(|w| w.contains("Armature|Idle")),
            "{warns:?}"
        );
        assert_eq!(rep.get("ok"), Some(&Json::Bool(false)));
    }

    #[test]
    fn short_names_check_every_rig_and_qualified_names_stay_local() {
        let contract =
            parse(&crate::json::parse(r#"{"clips":{"Walk":{"events":{"step":0.8}}}}"#).unwrap())
                .unwrap();
        let clips = [clip("A|Walk", 1.0, 0.0), clip("B|Walk", 0.5, 0.0)];
        let report = check(&contract, &clips);
        assert_eq!(report.get("ok"), Some(&Json::Bool(false)));
        assert_eq!(report.get("clips").unwrap().as_arr().unwrap().len(), 2);
        assert!(report.get("errors").unwrap().as_arr().unwrap()[0]
            .as_str()
            .unwrap()
            .contains("B|Walk"));
        let qualified = parse(&crate::json::parse(r#"{"clips":{"A|Walk":{}}}"#).unwrap()).unwrap();
        assert!(qualified.terms("Walk").is_some());
        assert!(qualified.terms("B|Walk").is_none());
        for input in [
            r#"{"clips":[{"name":"Walk"},{"name":"Walk"}]}"#,
            r#"{"fps":0,"clips":[]}"#,
        ] {
            assert!(parse(&crate::json::parse(input).unwrap()).is_err());
        }
    }

    #[test]
    fn extras_become_a_contract_only_when_present() {
        let ex = vec![
            (
                "Run".to_string(),
                crate::json::parse(
                    r#"{"speed_mps": 4, "loop": 1, "other": 2, "root_motion": true}"#,
                )
                .unwrap(),
            ),
            ("Idle".to_string(), Json::Null),
        ];
        let c = from_extras(&ex).unwrap().unwrap();
        assert_eq!(c.clips.len(), 1);
        assert_eq!(c.clips[0].speed_mps, Some(4.0));
        assert_eq!(c.clips[0].looping, Some(true));
        assert_eq!(c.clips[0].extra, [("root_motion".into(), Json::Bool(true))]);
        assert!(from_extras(&[("Idle".to_string(), Json::Null)])
            .unwrap()
            .is_none());
    }
}
