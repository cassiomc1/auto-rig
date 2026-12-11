//! Animation state machine sidecar: a neutral JSON graph of a character's clips — states, the parameters that
//! drive them and the transitions between them — for a game engine to build its own controller from (a Godot
//! `AnimationTree`, a Unity Animator, a hand-written one). The file only describes; nothing in the GLB changes.
//!
//! Clips are classified by name first (the part after the last `|`): idle-like names are the default state,
//! walk/jog/run/sprint are locomotion ordered by a `speed` parameter, fly/hover/glide/flap are flight loops
//! behind a `flying` flag, and jump/wave/attack/… are one-shots fired by a trigger of their own that return to the
//! default when they end. A clip whose name says nothing is a loop when its end matches its start (rotation seam
//! under 0.5° and translation seam under 1 cm), else a one-shot. Each state says where its kind came from.

use crate::glb_anim::ClipSummary;
use crate::json::Json;

/// Options for [`build`].
#[derive(Debug, Clone)]
pub struct StateMachineOpts {
    /// Default (entry) state; else the first idle-like clip, else the first loop, else the first clip.
    pub default: Option<String>,
    /// Cross-fade between loops, seconds.
    pub blend: f64,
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
    } else if c.rotation_seam_deg < 0.5 && c.translation_seam < 0.01 {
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
    let kinds: Vec<(Kind, &str)> = clips.iter().map(kind_of).collect();
    let state = |c: &ClipSummary| short(&c.name).to_string();
    let default = match &opts.default {
        Some(d) => clips
            .iter()
            .find(|c| c.name == *d || short(&c.name) == d)
            .map(state)
            .ok_or_else(|| format!("default state '{d}' is not a clip of the GLB"))?,
        None => clips
            .iter()
            .zip(&kinds)
            .find(|(_, k)| k.0 == Kind::Idle)
            .or_else(|| {
                clips
                    .iter()
                    .zip(&kinds)
                    .find(|(_, k)| matches!(k.0, Kind::Loop | Kind::Flight))
            })
            .map_or_else(|| state(&clips[0]), |(c, _)| state(c)),
    };
    let mut states = Vec::new();
    let mut params: Vec<Json> = Vec::new();
    let mut transitions = Vec::new();
    let mut moves: Vec<(f64, String)> = Vec::new();
    let mut flights: Vec<String> = Vec::new();
    for (c, (k, source)) in clips.iter().zip(&kinds) {
        let name = state(c);
        let looping = !matches!(k, Kind::OneShot);
        let kind = match k {
            Kind::Idle => "idle",
            Kind::Move(_) => "locomotion",
            Kind::Flight => "flight",
            Kind::OneShot => "one_shot",
            Kind::Loop => "loop",
        };
        states.push(Json::obj(vec![
            ("name".into(), Json::s(&name)),
            ("clip".into(), Json::s(&c.name)),
            ("kind".into(), Json::s(kind)),
            ("kind_from".into(), Json::s(source)),
            ("loop".into(), Json::Bool(looping)),
            ("duration".into(), Json::num(c.duration)),
        ]));
        match k {
            Kind::Move(v) => moves.push((*v, name)),
            Kind::Flight => flights.push(name),
            Kind::OneShot | Kind::Loop if name != default => {
                let trig = trigger_name(&c.name);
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
        let mut below = default.clone();
        for (v, name) in &moves {
            transitions.push(transition(
                &below,
                name,
                &format!("speed > {v}"),
                opts.blend,
            ));
            transitions.push(transition(
                name,
                &below,
                &format!("speed <= {v}"),
                opts.blend,
            ));
            below = name.clone();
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
            let trig = trigger_name(other);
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
            Json::s("when: a condition on the parameters, trigger:<name>, or end (the clip finished). from \"*\" is any state. blend in seconds."),
        ),
    ]))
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
        let bad = StateMachineOpts {
            default: Some("Nope".into()),
            blend: 0.2,
        };
        assert!(build(&clips, "hero.glb", &bad).is_err());
    }
}
