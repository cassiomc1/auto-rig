//! Animation state machine sidecar: a neutral JSON graph of a character's clips — states, the parameters that
//! drive them and the transitions between them — for a game engine to build its own controller from (a Godot
//! `AnimationTree`, a Unity Animator, a hand-written one). The file only describes; nothing in the GLB changes.
//!
//! Clips are classified by name first (the part after the last `|`): idle-like names are the default state,
//! walk/jog/run/sprint are locomotion ordered by a `speed` parameter, fly/hover/glide/flap are flight loops
//! behind a `flying` flag, and jump/wave/attack/… are one-shots fired by a trigger of their own that return to the
//! default when they end. A clip whose name says nothing is a loop when its end matches its start (rotation seam
//! under 0.5° and translation seam under 1 cm), else a one-shot. Each state says where its kind came from.
//!
//! With an animation contract ([`crate::anim_contract`]) its terms come first: a clip with `speed_mps` > 0 is
//! locomotion whose threshold sits halfway between its speed and the next slower one's, `loop: false` is a one-shot,
//! `loop: true` keeps the name's kind unless the name says one-shot, and each state carries its `events` and
//! `speed_mps` (`kind_from: "contract"`). Without one the output is unchanged.

use crate::glb_anim::ClipSummary;
use crate::json::Json;
use std::collections::HashMap;
use std::fmt::Write as _;

/// Options for [`build`].
#[derive(Debug, Clone)]
pub struct StateMachineOpts {
    /// Default (entry) state; else the first idle-like clip, else the first loop, else the first clip.
    pub default: Option<String>,
    /// Cross-fade between loops, seconds.
    pub blend: f64,
    /// Terms per clip that override the names and seams.
    pub contract: Option<crate::anim_contract::Contract>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Idle,
    /// Locomotion with the speed (units/s) above which it plays.
    Move(f64),
    Flight,
    OneShot,
    Loop,
}

const ONE_SHOT_WORDS: [&str; 16] = [
    "jump", "wave", "attack", "hit", "fold", "unfold", "land", "aim", "shoot", "die", "death",
    "emote", "punch", "kick", "dodge", "crouch",
];

fn short(name: &str) -> &str {
    name.rsplit('|').next().unwrap_or(name)
}

fn kind_of(c: &ClipSummary) -> (Kind, &'static str) {
    let n = short(&c.name).to_ascii_lowercase();
    let has = |w: &str| n.contains(w);
    if has("idle") || has("breath") || has("stand") {
        (Kind::Idle, "name")
    } else if has("sprint") {
        (Kind::Move(4.0), "name")
    } else if has("run") || has("jog") {
        (Kind::Move(2.0), "name")
    } else if has("walk") {
        (Kind::Move(0.1), "name")
    } else if has("hover") || has("fly") || has("glide") || has("flap") {
        (Kind::Flight, "name")
    } else if ONE_SHOT_WORDS.iter().any(|w| has(w)) {
        (Kind::OneShot, "name")
    } else if crate::anim_contract::closed_seam(c) {
        (Kind::Loop, "seam")
    } else {
        (Kind::OneShot, "seam")
    }
}

/// `Armature|Wave Hello` → `wave_hello`.
fn trigger_name(name: &str) -> String {
    let mut out = String::new();
    for ch in short(name).chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    out.trim_end_matches('_').to_string()
}

/// Makes names unique by appending `_2`, `_3`, … to repeats.
fn unique(names: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(names.len());
    for n in names {
        let mut t = n.clone();
        let mut k = 2;
        while out.contains(&t) {
            t = format!("{n}_{k}");
            k += 1;
        }
        out.push(t);
    }
    out
}

fn transition(from: &str, to: &str, when: &str, blend: f64) -> Json {
    Json::obj(vec![
        ("from".into(), Json::s(from)),
        ("to".into(), Json::s(to)),
        ("when".into(), Json::s(when)),
        ("blend".into(), Json::num(blend)),
    ])
}

/// The state machine of `clips` (see the module docs). `glb` names the file the clips come from.
pub fn build(clips: &[ClipSummary], glb: &str, opts: &StateMachineOpts) -> Result<Json, String> {
    if clips.is_empty() {
        return Err("the GLB has no animations".into());
    }
    if !(opts.blend.is_finite() && opts.blend >= 0.0) {
        return Err("blend must be a non-negative number of seconds".into());
    }
    let mut kinds: Vec<(Kind, &str)> = clips.iter().map(kind_of).collect();
    if let Some(contract) = &opts.contract {
        // locomotion speeds from the contract: each threshold halfway to the next slower clip (0 for the slowest)
        let mut speeds: Vec<f64> = clips
            .iter()
            .filter_map(|c| contract.terms(&c.name))
            .filter(|t| t.looping != Some(false))
            .filter_map(|t| t.speed_mps)
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        speeds.sort_by(f64::total_cmp);
        speeds.dedup();
        for (c, k) in clips.iter().zip(kinds.iter_mut()) {
            let Some(t) = contract.terms(&c.name) else {
                continue;
            };
            if t.looping == Some(false) {
                *k = (Kind::OneShot, "contract");
            } else if let Some(v) = t.speed_mps.filter(|v| v.is_finite() && *v > 0.0) {
                let i = speeds.iter().position(|s| *s == v).unwrap_or(0);
                let below = if i == 0 { 0.0 } else { speeds[i - 1] };
                *k = (Kind::Move((below + v) * 0.5), "contract");
            } else if t.looping == Some(true) {
                *k = match k.0 {
                    Kind::OneShot => (Kind::Loop, "contract"),
                    other => (other, "contract"),
                };
            }
        }
    }
    // state names: the short clip name, or the full one when two clips share it (`A|Walk`, `B|Walk`)
    let names = unique(
        clips
            .iter()
            .map(|c| {
                let s = short(&c.name);
                if clips.iter().filter(|o| short(&o.name) == s).count() > 1 {
                    c.name.clone()
                } else {
                    s.to_string()
                }
            })
            .collect(),
    );
    let default = match &opts.default {
        Some(d) => clips
            .iter()
            .position(|c| c.name == *d || short(&c.name) == d)
            .map(|i| names[i].clone())
            .ok_or_else(|| format!("default state '{d}' is not a clip of the GLB"))?,
        None => {
            let first = |f: &dyn Fn(Kind) -> bool| kinds.iter().position(|k| f(k.0));
            let i = first(&|k| k == Kind::Idle)
                .or_else(|| first(&|k| matches!(k, Kind::Loop | Kind::Flight)))
                .unwrap_or(0);
            names[i].clone()
        }
    };
    let mut triggers: Vec<String> = vec!["speed".into(), "flying".into()];
    let mut trigger_for = |clip: &str| -> String {
        let base = trigger_name(clip);
        let base = if base.is_empty() {
            "clip".to_string()
        } else {
            base
        };
        let mut t = base.clone();
        let mut k = 2;
        while triggers.contains(&t) {
            t = format!("{base}_{k}");
            k += 1;
        }
        triggers.push(t.clone());
        t
    };
    let mut states = Vec::new();
    let mut params: Vec<Json> = Vec::new();
    let mut transitions = Vec::new();
    let mut moves: Vec<(f64, String)> = Vec::new();
    let mut flights: Vec<String> = Vec::new();
    for ((c, (k, source)), name) in clips.iter().zip(&kinds).zip(&names) {
        let name = name.clone();
        let looping = !matches!(k, Kind::OneShot);
        let kind = match k {
            Kind::Idle => "idle",
            Kind::Move(_) => "locomotion",
            Kind::Flight => "flight",
            Kind::OneShot => "one_shot",
            Kind::Loop => "loop",
        };
        let mut state = vec![
            ("name".into(), Json::s(&name)),
            ("clip".into(), Json::s(&c.name)),
            ("kind".into(), Json::s(kind)),
            ("kind_from".into(), Json::s(source)),
            ("loop".into(), Json::Bool(looping)),
            ("duration".into(), Json::num(c.duration)),
        ];
        if let Some(t) = opts.contract.as_ref().and_then(|ct| ct.terms(&c.name)) {
            if let Some(v) = t.speed_mps {
                state.push(("speed_mps".into(), Json::num(v)));
            }
            state.push((
                "events".into(),
                crate::anim_contract::events_json(&t.events),
            ));
            // A custom property must never shadow a generated state field in JSON.
            for (key, value) in &t.extra {
                if !state.iter().any(|(k, _)| k == key) {
                    state.push((key.clone(), value.clone()));
                }
            }
        }
        states.push(Json::obj(state));
        match k {
            Kind::Move(v) => moves.push((*v, name)),
            Kind::Flight => flights.push(name),
            Kind::OneShot | Kind::Loop if name != default => {
                let trig = trigger_for(&c.name);
                params.push(Json::obj(vec![
                    ("name".into(), Json::s(&trig)),
                    ("type".into(), Json::s("trigger")),
                ]));
                transitions.push(transition(
                    "*",
                    &name,
                    &format!("trigger:{trig}"),
                    opts.blend * 0.5,
                ));
                transitions.push(transition(&name, &default, "end", opts.blend));
            }
            _ => {}
        }
    }
    if !moves.is_empty() {
        params.insert(
            0,
            Json::obj(vec![
                ("name".into(), Json::s("speed")),
                ("type".into(), Json::s("float")),
                ("unit".into(), Json::s("m/s")),
            ]),
        );
        moves.sort_by(|a, b| a.0.total_cmp(&b.0));
        // slowest to fastest, each a step above the one before; the default (idle) sits below the slowest, unless
        // the default is itself a locomotion clip (no idle), when the slowest clip is the bottom of the ladder
        let mut below = if moves.iter().any(|m| m.1 == default) {
            None
        } else {
            Some(default.clone())
        };
        for (v, name) in &moves {
            if let Some(b) = &below {
                transitions.push(transition(b, name, &format!("speed > {v}"), opts.blend));
                transitions.push(transition(name, b, &format!("speed <= {v}"), opts.blend));
            }
            below = Some(name.clone());
        }
    }
    if let Some(hub) = flights.first() {
        params.push(Json::obj(vec![
            ("name".into(), Json::s("flying")),
            ("type".into(), Json::s("bool")),
        ]));
        if *hub != default {
            transitions.push(transition(&default, hub, "flying", opts.blend));
            transitions.push(transition(hub, &default, "!flying", opts.blend));
        }
        for other in &flights[1..] {
            let trig = trigger_for(other);
            params.push(Json::obj(vec![
                ("name".into(), Json::s(&trig)),
                ("type".into(), Json::s("trigger")),
            ]));
            transitions.push(transition(
                hub,
                other,
                &format!("trigger:{trig}"),
                opts.blend,
            ));
            transitions.push(transition(other, hub, "end", opts.blend));
        }
    }
    Ok(Json::obj(vec![
        ("format".into(), Json::s("arp-clone.state-machine/1")),
        ("glb".into(), Json::s(glb)),
        ("default".into(), Json::s(&default)),
        ("parameters".into(), Json::Arr(params)),
        ("states".into(), Json::Arr(states)),
        ("transitions".into(), Json::Arr(transitions)),
        (
            "notes".into(),
            Json::s("when: a condition on the parameters, trigger:<name>, or end (the clip finished; for a loop, one full cycle). from \"*\" is any state. blend in seconds."),
        ),
    ]))
}

const MERMAID_RESERVED: [&str; 12] = [
    "state",
    "note",
    "end",
    "as",
    "direction",
    "classdef",
    "class",
    "style",
    "linkstyle",
    "click",
    "accdescr",
    "acctitle",
];

fn sanitize_mermaid_id(name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
        } else if !out.is_empty() && !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_end_matches('_');
    let base = if trimmed.is_empty() {
        "state".to_string()
    } else if trimmed.as_bytes()[0].is_ascii_digit() {
        format!("s_{trimmed}")
    } else {
        trimmed.to_string()
    };
    if MERMAID_RESERVED
        .iter()
        .any(|kw| base.eq_ignore_ascii_case(kw))
    {
        format!("s_{base}")
    } else {
        base
    }
}

fn allocate_id(used: &mut Vec<String>, candidate: &str) -> String {
    let base = sanitize_mermaid_id(candidate);
    let mut id = base.clone();
    let mut suffix = 2usize;
    while used.iter().any(|existing| existing == &id) {
        id = format!("{base}_{suffix}");
        suffix += 1;
    }
    used.push(id.clone());
    id
}

fn sanitize_label(text: &str) -> String {
    text.chars()
        .map(|ch| match ch {
            '"' => '\'',
            '\r' | '\n' => ' ',
            other => other,
        })
        .collect()
}

fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return "0".into();
    }
    let rounded = (v * 10_000.0).round() / 10_000.0;
    if rounded == 0.0 {
        return "0".into();
    }
    let s = format!("{rounded:.4}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn format_transition_label(when: &str, blend: Option<f64>) -> String {
    let cond = match when {
        "end" => "on_end".to_string(),
        other => sanitize_label(other),
    };
    match blend.filter(|b| b.is_finite() && *b > 0.0) {
        Some(b) if !cond.is_empty() => format!("{cond} (blend {}s)", fmt_num(b)),
        Some(b) => format!("blend {}s", fmt_num(b)),
        None => cond,
    }
}

/// Renders a state machine JSON (produced by [`build`]) as a valid Mermaid `stateDiagram-v2`.
pub fn to_mermaid(sm: &Json) -> String {
    let states = sm
        .get("states")
        .and_then(Json::as_arr)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let transitions = sm
        .get("transitions")
        .and_then(Json::as_arr)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut used_ids: Vec<String> = Vec::with_capacity(states.len() + 1);
    let mut ids: HashMap<String, String> = HashMap::with_capacity(states.len());
    for state in states {
        if let Some(name) = state.get("name").and_then(Json::as_str) {
            let id = allocate_id(&mut used_ids, name);
            ids.insert(name.to_string(), id);
        }
    }

    let has_wildcard = transitions
        .iter()
        .any(|t| t.get("from").and_then(Json::as_str) == Some("*"));
    let any_id = if has_wildcard {
        Some(allocate_id(&mut used_ids, "Any"))
    } else {
        None
    };

    let mut out = String::from("stateDiagram-v2\n");
    if let Some(default_name) = sm.get("default").and_then(Json::as_str) {
        let default_id = ids
            .get(default_name)
            .cloned()
            .unwrap_or_else(|| sanitize_mermaid_id(default_name));
        let _ = writeln!(out, "    [*] --> {default_id}");
    }

    for state in states {
        let Some(name) = state.get("name").and_then(Json::as_str) else {
            continue;
        };
        let id = ids
            .get(name)
            .cloned()
            .unwrap_or_else(|| sanitize_mermaid_id(name));
        let clip = state.get("clip").and_then(Json::as_str).unwrap_or(name);
        let kind = state.get("kind").and_then(Json::as_str).unwrap_or("loop");
        let looping = state.get("loop").and_then(Json::as_bool).unwrap_or(true);
        let mut meta = vec![kind.to_string()];
        let mode = if looping { "loop" } else { "one-shot" };
        if kind != mode && !(kind == "one_shot" && !looping) {
            meta.push(mode.to_string());
        }
        if let Some(speed) = state
            .get("speed_mps")
            .and_then(Json::as_f64)
            .filter(|v| v.is_finite())
        {
            meta.push(format!("{} m/s", fmt_num(speed)));
        }
        let label = format!("{} [{}]", sanitize_label(clip), meta.join(", "));
        let _ = writeln!(out, "    state \"{label}\" as {id}");

        if let Some(events) = state.get("events").and_then(Json::as_arr) {
            let entries: Vec<String> = events
                .iter()
                .filter_map(|e| {
                    let ev_name = e.get("name").and_then(Json::as_str)?;
                    let t = e.get("t").and_then(Json::as_f64)?;
                    Some(format!("{} @ {}s", sanitize_label(ev_name), fmt_num(t)))
                })
                .collect();
            if !entries.is_empty() {
                let _ = writeln!(out, "    note right of {id}");
                for entry in entries {
                    let _ = writeln!(out, "        {entry}");
                }
                let _ = writeln!(out, "    end note");
            }
        }
    }

    if let Some(ref wildcard) = any_id {
        let _ = writeln!(out, "    state \"Any state (*)\" as {wildcard}");
    }

    for tr in transitions {
        let Some(from_name) = tr.get("from").and_then(Json::as_str) else {
            continue;
        };
        let Some(to_name) = tr.get("to").and_then(Json::as_str) else {
            continue;
        };
        let from_id = if from_name == "*" {
            any_id.clone().unwrap_or_else(|| sanitize_mermaid_id("Any"))
        } else {
            ids.get(from_name)
                .cloned()
                .unwrap_or_else(|| sanitize_mermaid_id(from_name))
        };
        let to_id = ids
            .get(to_name)
            .cloned()
            .unwrap_or_else(|| sanitize_mermaid_id(to_name));
        let when = tr.get("when").and_then(Json::as_str).unwrap_or("");
        let blend = tr.get("blend").and_then(Json::as_f64);
        let label = format_transition_label(when, blend);
        if label.is_empty() {
            let _ = writeln!(out, "    {from_id} --> {to_id}");
        } else {
            let _ = writeln!(out, "    {from_id} --> {to_id} : {label}");
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(name: &str, rot: f64) -> ClipSummary {
        ClipSummary {
            name: name.into(),
            duration: 1.0,
            rotation_seam_deg: rot,
            translation_seam: 0.0,
        }
    }

    fn whens(sm: &Json, from: &str) -> Vec<(String, String)> {
        sm.get("transitions")
            .and_then(Json::as_arr)
            .map(|a| {
                a.iter()
                    .filter(|t| t.get("from").and_then(Json::as_str) == Some(from))
                    .map(|t| {
                        let g = |k: &str| t.get(k).and_then(Json::as_str).unwrap_or("").to_string();
                        (g("to"), g("when"))
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    #[test]
    fn clips_become_states_with_speed_flight_and_triggers() {
        let clips = [
            clip("Armature|Walk", 0.0),
            clip("Armature|Idle", 0.0),
            clip("Armature|Run", 0.0),
            clip("Armature|Jump", 0.0),
            clip("Armature|Hover", 0.0),
            clip("Armature|Glide", 0.0),
            clip("Armature|Spin Around", 0.1),
            clip("Armature|Stumble", 40.0),
        ];
        let opts = StateMachineOpts {
            default: None,
            blend: 0.2,
            contract: None,
        };
        let sm = build(&clips, "hero.glb", &opts).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(sm.get("default").and_then(Json::as_str), Some("Idle"));
        let idle = whens(&sm, "Idle");
        assert!(
            idle.contains(&("Walk".into(), "speed > 0.1".into())),
            "{idle:?}"
        );
        assert!(
            idle.contains(&("Hover".into(), "flying".into())),
            "{idle:?}"
        );
        assert!(whens(&sm, "Walk").contains(&("Run".into(), "speed > 2".into())));
        assert!(whens(&sm, "Run").contains(&("Walk".into(), "speed <= 2".into())));
        let any = whens(&sm, "*");
        assert!(
            any.contains(&("Jump".into(), "trigger:jump".into())),
            "{any:?}"
        );
        assert!(
            any.contains(&("Stumble".into(), "trigger:stumble".into())),
            "{any:?}"
        );
        assert!(whens(&sm, "Jump").contains(&("Idle".into(), "end".into())));
        assert!(whens(&sm, "Hover").contains(&("Glide".into(), "trigger:glide".into())));
        let states = sm
            .get("states")
            .and_then(Json::as_arr)
            .cloned()
            .unwrap_or_default();
        let kind = |n: &str| {
            states
                .iter()
                .find(|s| s.get("name").and_then(Json::as_str) == Some(n))
                .and_then(|s| {
                    s.get("kind")
                        .and_then(Json::as_str)
                        .map(ToString::to_string)
                })
        };
        assert_eq!(
            kind("Spin Around").as_deref(),
            Some("loop"),
            "closed seam reads as a loop"
        );
        assert_eq!(
            kind("Stumble").as_deref(),
            Some("one_shot"),
            "open seam reads as a one-shot"
        );
        assert_eq!(trigger_name("Armature|Spin Around"), "spin_around");
        // two rigs' clips with one short name stay two states; a walk-only character starts from Walk
        let twins = [clip("A|Walk", 0.0), clip("B|Walk", 0.0), clip("A|Run", 0.0)];
        let sm = build(&twins, "x.glb", &opts).unwrap_or_else(|e| unreachable!("{e}"));
        let names: Vec<String> = sm
            .get("states")
            .and_then(Json::as_arr)
            .map(|a| {
                a.iter()
                    .filter_map(|s| {
                        s.get("name")
                            .and_then(Json::as_str)
                            .map(ToString::to_string)
                    })
                    .collect()
            })
            .unwrap_or_default();
        assert_eq!(names, ["A|Walk", "B|Walk", "Run"]);
        let walk = StateMachineOpts {
            default: Some("A|Walk".into()),
            blend: 0.2,
            contract: None,
        };
        let sm = build(&twins, "x.glb", &walk).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(
            whens(&sm, "A|Walk").iter().all(|(to, _)| to != "A|Walk"),
            "no self-transition"
        );
        assert!(whens(&sm, "A|Walk").contains(&("B|Walk".into(), "speed > 0.1".into())));
        // a faster default still sits in the ladder by speed: Run drops to a walk at speed <= 2
        let run = StateMachineOpts {
            default: Some("Run".into()),
            blend: 0.2,
            contract: None,
        };
        let sm = build(&twins, "x.glb", &run).unwrap_or_else(|e| unreachable!("{e}"));
        let from_run = whens(&sm, "Run");
        assert!(
            from_run.iter().all(|(_, w)| w == "speed <= 2"),
            "{from_run:?}"
        );
        assert!(whens(&sm, "B|Walk").contains(&("Run".into(), "speed > 2".into())));
        let bad = StateMachineOpts {
            default: Some("Nope".into()),
            blend: 0.2,
            contract: None,
        };
        assert!(build(&clips, "hero.glb", &bad).is_err());
    }

    #[test]
    fn contract_terms_override_names_and_set_speed_thresholds() {
        let clips = [
            clip("Armature|Idle", 0.0),
            clip("Armature|Stroll", 0.0),
            clip("Armature|Dash", 0.0),
            clip("Armature|Attack", 0.0),
            clip("Armature|Spin", 0.0),
        ];
        let contract = crate::anim_contract::parse(
            &crate::json::parse(
                r#"{"clips": [{"name": "Stroll", "loop": true, "speed_mps": 1.2},
                    {"name": "Dash", "loop": true, "speed_mps": 6.0},
                    {"name": "Attack", "loop": true, "events": {"hit": 0.3}},
                    {"name": "Spin", "loop": false, "speed_mps": 3, "kind": "loop", "root_motion": true}]}"#,
            )
            .unwrap(),
        )
        .unwrap();
        let opts = StateMachineOpts {
            default: None,
            blend: 0.2,
            contract: Some(contract),
        };
        let sm = build(&clips, "hero.glb", &opts).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(whens(&sm, "Idle").contains(&("Stroll".into(), "speed > 0.6".into())));
        assert!(whens(&sm, "Stroll").contains(&("Dash".into(), "speed > 3.6".into())));
        let state = |n: &str| {
            sm.get("states")
                .and_then(Json::as_arr)
                .unwrap()
                .iter()
                .find(|s| s.get("name").and_then(Json::as_str) == Some(n))
                .unwrap()
                .clone()
        };
        // a loop by contract even though the name says one-shot; a one-shot by contract though its seam is closed
        assert_eq!(
            state("Attack").get("kind").and_then(Json::as_str),
            Some("loop")
        );
        assert_eq!(
            state("Attack").get("kind_from").and_then(Json::as_str),
            Some("contract")
        );
        assert_eq!(
            state("Spin").get("kind").and_then(Json::as_str),
            Some("one_shot")
        );
        assert!(whens(&sm, "*").contains(&("Spin".into(), "trigger:spin".into())));
        assert_eq!(state("Spin").get("root_motion"), Some(&Json::Bool(true)));
        assert_eq!(
            state("Spin")
                .as_obj()
                .unwrap()
                .iter()
                .filter(|(k, _)| k == "kind")
                .count(),
            1
        );
        let ev = state("Attack")
            .get("events")
            .and_then(Json::as_arr)
            .unwrap()
            .clone();
        assert_eq!(ev[0].get("name").and_then(Json::as_str), Some("hit"));
        assert_eq!(
            state("Dash").get("speed_mps").and_then(Json::as_f64),
            Some(6.0)
        );
        // without a contract a state has no contract fields
        let plain = build(
            &clips,
            "hero.glb",
            &StateMachineOpts {
                default: None,
                blend: 0.2,
                contract: None,
            },
        )
        .unwrap();
        assert!(crate::json::stringify(&plain).find("speed_mps").is_none());
    }

    #[test]
    fn to_mermaid_renders_states_events_transitions_and_sanitizes_ids() {
        let clips = [
            clip("Armature|Idle", 0.0),
            clip("Armature|Walk", 0.0),
            clip("Armature|Run", 0.0),
            clip("Armature|Hover", 0.0),
            clip("Armature|Attack", 0.0),
            clip("A|Spin Around.01", 0.1),
            clip("B|Spin Around.01", 0.1),
            clip("Armature|end", 40.0),
        ];
        let contract = crate::anim_contract::parse(
            &crate::json::parse(
                r#"{"clips": [
                    {"name": "Walk", "loop": true, "speed_mps": 1.4, "events": [{"name": "footstep.L", "t": 0.0}, {"name": "footstep.R", "t": 0.5}]},
                    {"name": "Run", "loop": true, "speed_mps": 4.2},
                    {"name": "Attack", "loop": false, "events": {"active_start": 0.2, "hit": 0.35}}
                ]}"#,
            )
            .unwrap(),
        )
        .unwrap();
        let opts = StateMachineOpts {
            default: None,
            blend: 0.2,
            contract: Some(contract),
        };
        let sm = build(&clips, "hero.glb", &opts).unwrap();
        let mmd = to_mermaid(&sm);

        assert!(mmd.starts_with("stateDiagram-v2\n"), "{mmd}");
        assert!(mmd.contains("    [*] --> Idle\n"), "{mmd}");
        assert!(
            mmd.contains(r#"state "Armature|Idle [idle, loop]" as Idle"#),
            "{mmd}"
        );
        assert!(
            mmd.contains(r#"state "Armature|Walk [locomotion, loop, 1.4 m/s]" as Walk"#),
            "{mmd}"
        );
        assert!(
            mmd.contains(r#"state "Armature|Hover [flight, loop]" as Hover"#),
            "{mmd}"
        );
        assert!(
            mmd.contains(r#"state "Armature|Attack [one_shot]" as Attack"#),
            "{mmd}"
        );
        assert!(
            mmd.contains("note right of Walk\n        footstep.L @ 0s\n        footstep.R @ 0.5s\n    end note"),
            "{mmd}"
        );
        assert!(
            mmd.contains("note right of Attack\n        active_start @ 0.2s\n        hit @ 0.35s\n    end note"),
            "{mmd}"
        );
        // Transitions: speed thresholds, flying flag, trigger, on_end, blend times
        assert!(
            mmd.contains("Idle --> Walk : speed > 0.7 (blend 0.2s)"),
            "{mmd}"
        );
        assert!(
            mmd.contains("Walk --> Run : speed > 2.8 (blend 0.2s)"),
            "{mmd}"
        );
        assert!(
            mmd.contains("Idle --> Hover : flying (blend 0.2s)"),
            "{mmd}"
        );
        assert!(
            mmd.contains("Hover --> Idle : !flying (blend 0.2s)"),
            "{mmd}"
        );
        assert!(
            mmd.contains("Any --> Attack : trigger:attack (blend 0.1s)"),
            "{mmd}"
        );
        assert!(
            mmd.contains("Attack --> Idle : on_end (blend 0.2s)"),
            "{mmd}"
        );
        // Sanitized IDs: pipes/spaces/dots stripped; reserved Mermaid keywords prefixed
        assert!(
            mmd.contains("as A_Spin_Around_01\n"),
            "pipes/spaces/dots sanitized: {mmd}"
        );
        assert!(
            mmd.contains("as B_Spin_Around_01\n"),
            "distinct sanitized IDs: {mmd}"
        );
        assert!(
            mmd.contains("as s_end\n"),
            "reserved Mermaid keyword 'end' escaped: {mmd}"
        );
        // Zero blend omits blend suffix
        let zero_blend = build(
            &[clip("Armature|Idle", 0.0), clip("Armature|Jump", 40.0)],
            "hero.glb",
            &StateMachineOpts {
                default: None,
                blend: 0.0,
                contract: None,
            },
        )
        .unwrap();
        let zero_mmd = to_mermaid(&zero_blend);
        assert!(
            zero_mmd.contains("Any --> Jump : trigger:jump\n"),
            "{zero_mmd}"
        );
        assert!(zero_mmd.contains("Jump --> Idle : on_end\n"), "{zero_mmd}");
        assert!(!zero_mmd.contains("blend"), "{zero_mmd}");
    }

    #[test]
    fn to_mermaid_deduplicates_colliding_sanitized_ids_and_numeric_prefixes() {
        let clips = [
            clip("123.Start", 0.0),
            clip("A Walk", 0.0),
            clip("A.Walk", 0.0),
            clip("Any", 40.0),
        ];
        let sm = build(
            &clips,
            "edge.glb",
            &StateMachineOpts {
                default: None,
                blend: 0.2,
                contract: None,
            },
        )
        .unwrap();
        let mmd = to_mermaid(&sm);
        assert!(mmd.contains("[*] --> s_123_Start\n"), "{mmd}");
        assert!(mmd.contains("as A_Walk\n"), "{mmd}");
        assert!(mmd.contains("as A_Walk_2\n"), "{mmd}");
        // Wildcard Any must not collide with a clip named "Any"
        assert!(mmd.contains(r#"state "Any [one_shot]" as Any"#), "{mmd}");
        assert!(mmd.contains(r#"state "Any state (*)" as Any_2"#), "{mmd}");
        assert!(mmd.contains("Any_2 --> Any : trigger:any"), "{mmd}");
    }
}
