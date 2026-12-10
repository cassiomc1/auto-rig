// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Spring-bone chains with sphere/capsule colliders, pre-roll and loop baking.
//!
//! Extends [`crate::kinematics::simulate_spring_chain`] (same Verlet step and
//! exact segment-length projection) with what a production bake needs:
//!
//! - **Colliders**: spheres and capsules, static or animated per frame, so
//!   hair, capes and tails do not pass through the body. Each chain node has
//!   a radius; contacts push the node out along the shortest direction and
//!   bleed its velocity by `friction`.
//! - **Animated rest offsets**: the spring target of node `j` is
//!   `node[j-1] + offset[frame][j-1]`, so the chain follows the animated pose
//!   instead of a frozen rest direction.
//! - **Pre-roll**: simulate frames before the first recorded one so the bake
//!   does not start from a jolt. With `looping`, pre-roll replays the end of
//!   the cycle, which lands the simulation in its periodic state.
//! - **Loop seam blend**: the last `loop_blend` frames ease towards frame 0
//!   (lengths re-projected), closing the seam of a cyclic action.
//!
//! The Blender host (`accessory_ops.bake_spring`) runs the same model on
//! posed bones and keys the result into an action.

use crate::json::Json;
use crate::mathx::Vec3;

/// A collision primitive in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpringCollider {
    Sphere { center: Vec3, radius: f32 },
    Capsule { a: Vec3, b: Vec3, radius: f32 },
}

impl SpringCollider {
    /// Closest point on the collider's core (center or capsule segment).
    fn core_point(&self, p: Vec3) -> (Vec3, f32) {
        match *self {
            SpringCollider::Sphere { center, radius } => (center, radius),
            SpringCollider::Capsule { a, b, radius } => {
                let ab = b - a;
                let len2 = ab.length_squared();
                let t = if len2 <= 0.0 {
                    0.0
                } else {
                    ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
                };
                (a + ab * t, radius)
            }
        }
    }

    /// Push `p` (a node of radius `node_radius`) out of the collider.
    /// Returns `None` when there is no penetration.
    pub fn push_out(&self, p: Vec3, node_radius: f32) -> Option<Vec3> {
        let (core, radius) = self.core_point(p);
        let reach = radius + node_radius;
        let d = p - core;
        let dist = d.length();
        if dist >= reach {
            return None;
        }
        // A node exactly on the core has no direction: push straight up (+Z).
        let dir = if dist > 1e-7 {
            d * (1.0 / dist)
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        Some(core + dir * reach)
    }

    /// Resolve a contact for a node hanging at distance `length` from
    /// `anchor`: the closest point to `p` that is both outside the collider
    /// and on the length sphere (the intersection circle of the two spheres).
    /// Falls back to a plain push-out when the spheres do not intersect.
    pub fn resolve(&self, p: Vec3, anchor: Vec3, length: f32, node_radius: f32) -> Option<Vec3> {
        let pushed = self.push_out(p, node_radius)?;
        let (core, radius) = self.core_point(p);
        let reach = radius + node_radius;
        let axis = core - anchor;
        let d = axis.length();
        if d < 1e-7 || d > length + reach || d < (length - reach).abs() {
            return Some(pushed);
        }
        let n = axis * (1.0 / d);
        let a = (length * length - reach * reach + d * d) / (2.0 * d);
        let h = (length * length - a * a).max(0.0).sqrt();
        let center = anchor + n * a;
        let mut q = p - center;
        q = q - n * q.dot(n);
        if q.length() < 1e-7 {
            // Degenerate (p on the axis): pick a deterministic perpendicular.
            let helper = if n.x.abs() < 0.9 {
                Vec3::new(1.0, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            q = helper - n * helper.dot(n);
        }
        Some(center + q.normalized() * h)
    }

    fn is_valid(&self) -> bool {
        match *self {
            SpringCollider::Sphere { center, radius } => {
                center.is_finite() && radius.is_finite() && radius >= 0.0
            }
            SpringCollider::Capsule { a, b, radius } => {
                a.is_finite() && b.is_finite() && radius.is_finite() && radius >= 0.0
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpringSettings {
    /// Pull towards the animated rest target per step, 0..1.
    pub stiffness: f32,
    /// Velocity loss per step, 0..0.99.
    pub damping: f32,
    pub gravity: Vec3,
    pub dt: f32,
    /// Collision radius of every chain node.
    pub node_radius: f32,
    /// Velocity kept along a contact, 0..1 (0 = sticky, 1 = frictionless).
    pub friction: f32,
    /// Frames simulated before the first recorded frame.
    pub preroll: usize,
    /// The trajectory is a cycle: pre-roll wraps and the seam is blended.
    pub looping: bool,
    /// Frames at the end of a loop eased towards frame 0.
    pub loop_blend: usize,
    /// Collision/length relaxation passes per node and step.
    pub iterations: usize,
}

impl Default for SpringSettings {
    fn default() -> Self {
        SpringSettings {
            stiffness: 0.2,
            damping: 0.1,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            dt: 1.0 / 30.0,
            node_radius: 0.0,
            friction: 0.5,
            preroll: 0,
            looping: false,
            loop_blend: 0,
            iterations: 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpringBake {
    /// One entry per trajectory frame: `M + 1` world positions (root first).
    pub frames: Vec<Vec<Vec3>>,
    /// Node-collider contacts resolved during recorded frames.
    pub contacts: usize,
    /// Deepest remaining penetration over recorded frames (0 when clean).
    pub max_penetration: f32,
}

fn per_frame<T>(track: &[T], frame: usize) -> &T {
    &track[if track.len() == 1 { 0 } else { frame }]
}

fn reproject(chain: &mut [Vec3], lengths: &[f32]) {
    for j in 1..chain.len() {
        let seg = chain[j] - chain[j - 1];
        let len = seg.length();
        if len > 1e-6 {
            chain[j] = chain[j - 1] + seg * (lengths[j - 1] / len);
        }
    }
}

/// Simulate a spring chain against colliders.
///
/// - `offsets`: rest segment vectors, either one set (static) or one per
///   trajectory frame (animated); every set has `M` vectors.
/// - `root_trajectory`: root world position per frame (`F` frames).
/// - `colliders`: each collider is one state (static) or `F` states.
pub fn simulate_spring_chain_ext(
    offsets: &[Vec<Vec3>],
    root_trajectory: &[Vec3],
    colliders: &[Vec<SpringCollider>],
    settings: &SpringSettings,
) -> Result<SpringBake, String> {
    let f = root_trajectory.len();
    if f == 0 {
        return Err("root_trajectory needs at least one frame".into());
    }
    if offsets.len() != 1 && offsets.len() != f {
        return Err(format!(
            "offsets must have 1 or {f} frames, got {}",
            offsets.len()
        ));
    }
    let m = offsets[0].len();
    if m == 0 {
        return Err("offsets need at least one segment".into());
    }
    for (i, set) in offsets.iter().enumerate() {
        if set.len() != m {
            return Err(format!("offsets[{i}] must have {m} segments"));
        }
        if set.iter().any(|o| !o.is_finite() || o.length() < 1e-6) {
            return Err(format!("offsets[{i}] must be finite and non-zero"));
        }
    }
    if root_trajectory.iter().any(|p| !p.is_finite()) {
        return Err("root_trajectory must be finite".into());
    }
    for (i, c) in colliders.iter().enumerate() {
        if c.len() != 1 && c.len() != f {
            return Err(format!("colliders[{i}] must have 1 or {f} states"));
        }
        if !c.iter().all(SpringCollider::is_valid) {
            return Err(format!(
                "colliders[{i}] must be finite with non-negative radius"
            ));
        }
    }
    let s = settings;
    let scalars = [s.stiffness, s.damping, s.dt, s.node_radius, s.friction];
    if !scalars.iter().all(|v| v.is_finite()) || !s.gravity.is_finite() || s.dt <= 0.0 {
        return Err("settings must be finite with dt > 0".into());
    }
    if s.node_radius < 0.0 || s.iterations == 0 || s.iterations > 32 {
        return Err("node_radius must be >= 0 and iterations in 1..=32".into());
    }
    if s.loop_blend >= f {
        return Err("loop_blend must be smaller than the frame count".into());
    }

    let lengths: Vec<f32> = offsets[0].iter().map(|v| v.length().max(1e-4)).collect();
    let damp = (1.0 - s.damping.clamp(0.0, 0.99)).clamp(0.01, 1.0);
    let stiff = s.stiffness.clamp(0.0, 1.0);
    let friction = s.friction.clamp(0.0, 1.0);
    let dt2 = s.dt * s.dt;

    // Frame schedule: pre-roll (wrapping for loops) then the recorded frames.
    let mut schedule: Vec<usize> = (0..s.preroll)
        .map(|k| {
            if s.looping {
                (f - s.preroll % f + k) % f
            } else {
                0
            }
        })
        .collect();
    schedule.extend(0..f);

    let start = schedule[0];
    let mut cur = Vec::with_capacity(m + 1);
    cur.push(root_trajectory[start]);
    for j in 0..m {
        let next = cur[j] + per_frame(offsets, start)[j];
        cur.push(next);
    }
    let mut prev = cur.clone();
    let mut frames = Vec::with_capacity(f);
    let mut contacts = 0usize;
    let mut max_penetration = 0.0f32;

    for (step, &fi) in schedule.iter().enumerate() {
        let recording = step >= s.preroll;
        let off = per_frame(offsets, fi);
        cur[0] = root_trajectory[fi];
        prev[0] = cur[0];
        for j in 1..=m {
            let vel = (cur[j] - prev[j]) * damp;
            let target = cur[j - 1] + off[j - 1];
            let next = cur[j] + vel + (target - cur[j]) * stiff + s.gravity * dt2;
            prev[j] = cur[j];
            cur[j] = next;
            let mut touched = false;
            for _ in 0..s.iterations {
                let seg = cur[j] - cur[j - 1];
                let len = seg.length();
                if len > 1e-6 {
                    cur[j] = cur[j - 1] + seg * (lengths[j - 1] / len);
                }
                for c in colliders {
                    let anchor = cur[j - 1];
                    if let Some(p) =
                        per_frame(c, fi).resolve(cur[j], anchor, lengths[j - 1], s.node_radius)
                    {
                        cur[j] = p;
                        touched = true;
                    }
                }
            }
            if touched {
                // Keep only `friction` of the velocity the contact implies.
                prev[j] = cur[j] - (cur[j] - prev[j]) * friction;
                if recording {
                    contacts += 1;
                }
            }
            if recording {
                for c in colliders {
                    if let Some(p) = per_frame(c, fi).push_out(cur[j], s.node_radius) {
                        max_penetration = max_penetration.max((p - cur[j]).length());
                    }
                }
            }
        }
        if recording {
            frames.push(cur.clone());
        }
    }

    if s.looping && s.loop_blend > 0 {
        let first = frames[0].clone();
        for k in 0..s.loop_blend {
            let idx = f - s.loop_blend + k;
            let t = (k + 1) as f32 / (s.loop_blend + 1) as f32;
            let frame = &mut frames[idx];
            for j in 1..=m {
                // Blend in the root's frame so the seam ease does not drag the chain.
                let local = frame[j] - frame[0];
                let target = first[j] - first[0];
                frame[j] = frame[0] + local.lerp(target, t);
            }
            reproject(frame, &lengths);
        }
    }

    Ok(SpringBake {
        frames,
        contacts,
        max_penetration,
    })
}

// ---------------------------------------------------------------------------
// JSON adapter (MCP `simulate_spring_chain`)
// ---------------------------------------------------------------------------

fn number(v: &Json, label: &str) -> Result<f32, String> {
    let n = v
        .as_f64()
        .ok_or_else(|| format!("{label} must be a number"))?;
    let x = n as f32;
    if !n.is_finite() || !x.is_finite() {
        return Err(format!("{label} must be finite and within f32 range"));
    }
    Ok(x)
}

fn vec3(v: &Json, label: &str) -> Result<Vec3, String> {
    let a = v
        .as_arr()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("{label} must be [x,y,z]"))?;
    Ok(Vec3::new(
        number(&a[0], label)?,
        number(&a[1], label)?,
        number(&a[2], label)?,
    ))
}

fn vec3_list(v: Option<&Json>, label: &str) -> Result<Vec<Vec3>, String> {
    v.and_then(Json::as_arr)
        .ok_or_else(|| format!("{label} must be an array"))?
        .iter()
        .enumerate()
        .map(|(i, p)| vec3(p, &format!("{label}[{i}]")))
        .collect()
}

fn collider(v: &Json, label: &str) -> Result<SpringCollider, String> {
    let radius = number(
        v.get("radius")
            .ok_or_else(|| format!("{label}.radius is required"))?,
        &format!("{label}.radius"),
    )?;
    match v.get("shape").and_then(Json::as_str).unwrap_or("sphere") {
        "sphere" => Ok(SpringCollider::Sphere {
            center: vec3(
                v.get("center").unwrap_or(&Json::Null),
                &format!("{label}.center"),
            )?,
            radius,
        }),
        "capsule" => Ok(SpringCollider::Capsule {
            a: vec3(v.get("a").unwrap_or(&Json::Null), &format!("{label}.a"))?,
            b: vec3(v.get("b").unwrap_or(&Json::Null), &format!("{label}.b"))?,
            radius,
        }),
        other => Err(format!(
            "{label}.shape must be 'sphere' or 'capsule', got '{other}'"
        )),
    }
}

/// MCP adapter.
pub fn simulate_spring_chain_json(args: &Json) -> Result<Json, String> {
    if args.as_obj().is_none() {
        return Err("spring simulation expects an object".into());
    }
    let root = vec3_list(args.get("root_trajectory"), "root_trajectory")?;
    let offsets = match (args.get("rest_offsets"), args.get("offset_frames")) {
        (Some(o), None) => vec![vec3_list(Some(o), "rest_offsets")?],
        (None, Some(frames)) => frames
            .as_arr()
            .ok_or("offset_frames must be an array")?
            .iter()
            .enumerate()
            .map(|(i, fr)| vec3_list(Some(fr), &format!("offset_frames[{i}]")))
            .collect::<Result<_, _>>()?,
        _ => return Err("provide exactly one of rest_offsets or offset_frames".into()),
    };
    let mut colliders = Vec::new();
    if let Some(list) = args.get("colliders") {
        for (i, c) in list
            .as_arr()
            .ok_or("colliders must be an array")?
            .iter()
            .enumerate()
        {
            let label = format!("colliders[{i}]");
            let states = match c.get("frames") {
                Some(fr) => fr
                    .as_arr()
                    .ok_or_else(|| format!("{label}.frames must be an array"))?
                    .iter()
                    .enumerate()
                    .map(|(k, st)| {
                        // Frame states inherit shape and radius from the collider.
                        let mut merged = c.as_obj().cloned().unwrap_or_default();
                        merged.retain(|(key, _)| key != "frames");
                        for (key, value) in st.as_obj().cloned().unwrap_or_default() {
                            merged.retain(|(k2, _)| *k2 != key);
                            merged.push((key, value));
                        }
                        collider(&Json::Obj(merged), &format!("{label}.frames[{k}]"))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                None => vec![collider(c, &label)?],
            };
            colliders.push(states);
        }
    }
    let mut s = SpringSettings::default();
    let opt = |key: &str| args.get(key);
    if let Some(v) = opt("stiffness") {
        s.stiffness = number(v, "stiffness")?;
    }
    if let Some(v) = opt("damping") {
        s.damping = number(v, "damping")?;
    }
    if let Some(v) = opt("gravity") {
        s.gravity = vec3(v, "gravity")?;
    }
    if let Some(v) = opt("dt") {
        s.dt = number(v, "dt")?;
    }
    if let Some(v) = opt("node_radius") {
        s.node_radius = number(v, "node_radius")?;
    }
    if let Some(v) = opt("friction") {
        s.friction = number(v, "friction")?;
    }
    let count = |key: &str, max: f64| -> Result<Option<usize>, String> {
        match args.get(key) {
            None => Ok(None),
            Some(Json::Num(n)) if n.fract() == 0.0 && (0.0..=max).contains(n) => {
                Ok(Some(*n as usize))
            }
            _ => Err(format!("{key} must be an integer in 0..={max}")),
        }
    };
    if let Some(n) = count("preroll", 100_000.0)? {
        s.preroll = n;
    }
    if let Some(n) = count("loop_blend", 100_000.0)? {
        s.loop_blend = n;
    }
    if let Some(n) = count("iterations", 32.0)? {
        s.iterations = n;
    }
    match args.get("looping") {
        None => {}
        Some(Json::Bool(b)) => s.looping = *b,
        _ => return Err("looping must be a boolean".into()),
    }
    let bake = simulate_spring_chain_ext(&offsets, &root, &colliders, &s)?;
    let p = |v: Vec3| {
        Json::Arr(
            v.to_array()
                .iter()
                .map(|x| Json::num(f64::from(*x)))
                .collect(),
        )
    };
    Ok(Json::obj(vec![
        ("frame_count".into(), Json::num(bake.frames.len() as f64)),
        ("contacts".into(), Json::num(bake.contacts as f64)),
        (
            "max_penetration".into(),
            Json::num(f64::from(bake.max_penetration)),
        ),
        (
            "frames".into(),
            Json::Arr(
                bake.frames
                    .into_iter()
                    .map(|fr| Json::Arr(fr.into_iter().map(p).collect()))
                    .collect(),
            ),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinematics::simulate_spring_chain;

    fn hanging_chain() -> (Vec<Vec<Vec3>>, Vec<Vec3>) {
        let offsets = vec![vec![Vec3::new(0.0, 0.0, -0.2); 4]];
        let root = (0..40)
            .map(|i| Vec3::new((i as f32 * 0.3).sin() * 0.2, 0.0, 1.0))
            .collect();
        (offsets, root)
    }

    #[test]
    fn matches_base_simulator_without_extras() {
        let (offsets, root) = hanging_chain();
        let s = SpringSettings {
            iterations: 1,
            ..SpringSettings::default()
        };
        let ext = simulate_spring_chain_ext(&offsets, &root, &[], &s).unwrap();
        let base =
            simulate_spring_chain(&offsets[0], &root, s.stiffness, s.damping, s.gravity, s.dt);
        assert_eq!(ext.frames, base);
        assert_eq!(ext.contacts, 0);
    }

    #[test]
    fn sphere_collider_keeps_nodes_outside() {
        let (offsets, root) = hanging_chain();
        // A ball right under the root: the chain must drape over it.
        let ball = SpringCollider::Sphere {
            center: Vec3::new(0.0, 0.0, 0.55),
            radius: 0.25,
        };
        let s = SpringSettings {
            node_radius: 0.02,
            ..SpringSettings::default()
        };
        let bake = simulate_spring_chain_ext(&offsets, &root, &[vec![ball]], &s).unwrap();
        assert!(bake.contacts > 0);
        for frame in &bake.frames {
            for p in &frame[1..] {
                assert!(
                    (*p - Vec3::new(0.0, 0.0, 0.55)).length() >= 0.27 - 1e-4,
                    "node inside the sphere: {p:?}"
                );
            }
            for w in frame.windows(2) {
                assert!(((w[1] - w[0]).length() - 0.2).abs() < 2e-3);
            }
        }
        assert!(bake.max_penetration < 1e-4);
    }

    #[test]
    fn animated_capsule_pushes_chain() {
        let offsets = vec![vec![Vec3::new(0.0, 0.0, -0.25); 3]];
        let root = vec![Vec3::new(0.0, 0.0, 1.0); 30];
        let capsule: Vec<SpringCollider> = (0..30)
            .map(|i| {
                let x = -0.5 + i as f32 * 0.03;
                SpringCollider::Capsule {
                    a: Vec3::new(x, -1.0, 0.5),
                    b: Vec3::new(x, 1.0, 0.5),
                    radius: 0.1,
                }
            })
            .collect();
        let s = SpringSettings {
            gravity: Vec3::new(0.0, 0.0, 0.0),
            ..SpringSettings::default()
        };
        let bake =
            simulate_spring_chain_ext(&offsets, &root, std::slice::from_ref(&capsule), &s).unwrap();
        assert!(bake.contacts > 0);
        for (fi, frame) in bake.frames.iter().enumerate() {
            for p in &frame[1..] {
                assert!(
                    capsule[fi]
                        .push_out(*p, 0.0)
                        .map_or(0.0, |q| (q - *p).length())
                        < 1e-3
                );
            }
        }
    }

    #[test]
    fn looping_preroll_and_blend_close_the_seam() {
        let offsets = vec![vec![Vec3::new(0.0, 0.0, -0.2); 3]];
        let root: Vec<Vec3> = (0..24)
            .map(|i| {
                let a = i as f32 / 24.0 * std::f32::consts::TAU;
                Vec3::new(0.3 * a.sin(), 0.0, 1.0)
            })
            .collect();
        // Velocity mismatch across the seam (frame 23 -> frame 0).
        let seam = |b: &SpringBake| {
            let f = &b.frames;
            ((f[0][3] - f[23][3]) - (f[23][3] - f[22][3])).length()
        };
        let cold =
            simulate_spring_chain_ext(&offsets, &root, &[], &SpringSettings::default()).unwrap();
        let warm = simulate_spring_chain_ext(
            &offsets,
            &root,
            &[],
            &SpringSettings {
                preroll: 48,
                looping: true,
                loop_blend: 4,
                ..SpringSettings::default()
            },
        )
        .unwrap();
        assert_eq!(warm.frames.len(), 24);
        assert!(
            seam(&warm) < seam(&cold),
            "warm {} cold {}",
            seam(&warm),
            seam(&cold)
        );
        for w in warm.frames[23].windows(2) {
            assert!(((w[1] - w[0]).length() - 0.2).abs() < 1e-4);
        }
    }

    #[test]
    fn json_contract_and_validation() {
        let args = crate::json::parse(
            r#"{"rest_offsets": [[0,0,-0.2],[0,0,-0.2]], "root_trajectory": [[0,0,1],[0.1,0,1],[0.2,0,1]],
                "colliders": [{"shape":"sphere","center":[0,0,0.7],"radius":0.1},
                              {"shape":"capsule","radius":0.05,"frames":[{"a":[0,-1,0.5],"b":[0,1,0.5]},{"a":[0.1,-1,0.5],"b":[0.1,1,0.5]},{"a":[0.2,-1,0.5],"b":[0.2,1,0.5]}]}],
                "preroll": 5, "node_radius": 0.01}"#,
        )
        .unwrap();
        let out = simulate_spring_chain_json(&args).unwrap();
        assert_eq!(out.get("frame_count").and_then(Json::as_f64), Some(3.0));
        for bad in [
            r#"{"root_trajectory": [[0,0,1]]}"#,
            r#"{"rest_offsets": [[0,0,0]], "root_trajectory": [[0,0,1]]}"#,
            r#"{"rest_offsets": [[0,0,-1]], "root_trajectory": [[0,0,1]], "colliders": [{"shape":"box","radius":1}]}"#,
            r#"{"rest_offsets": [[0,0,-1]], "root_trajectory": [[0,0,1]], "loop_blend": 1}"#,
        ] {
            assert!(
                simulate_spring_chain_json(&crate::json::parse(bad).unwrap()).is_err(),
                "{bad}"
            );
        }
    }
}
