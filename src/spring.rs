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

// ---------------------------------------------------------------------------
// Secondary Spring-Chain Detection (VRoid / VRM / Mixamo / ARP / Generic)
// ---------------------------------------------------------------------------

/// Secondary physics chain category with tailored default Verlet parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpringCategory {
    Hair,
    Skirt,
    Cape,
    Tail,
    Ear,
    Ribbon,
    Breast,
    Coat,
}

impl SpringCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hair => "hair",
            Self::Skirt => "skirt",
            Self::Cape => "cape",
            Self::Tail => "tail",
            Self::Ear => "ear",
            Self::Ribbon => "ribbon",
            Self::Breast => "breast",
            Self::Coat => "coat",
        }
    }

    /// Recommended physical defaults `(stiffness, damping, gravity, node_radius)` for this category.
    pub fn default_physics(self) -> SpringPhysicsDefaults {
        match self {
            Self::Hair => SpringPhysicsDefaults {
                stiffness: 0.18,
                damping: 0.14,
                gravity: Vec3::new(0.0, 0.0, -9.81),
                node_radius: 0.025,
            },
            Self::Skirt => SpringPhysicsDefaults {
                stiffness: 0.28,
                damping: 0.18,
                gravity: Vec3::new(0.0, 0.0, -9.81),
                node_radius: 0.04,
            },
            Self::Cape => SpringPhysicsDefaults {
                stiffness: 0.12,
                damping: 0.10,
                gravity: Vec3::new(0.0, 0.0, -9.81),
                node_radius: 0.035,
            },
            Self::Tail => SpringPhysicsDefaults {
                stiffness: 0.32,
                damping: 0.15,
                gravity: Vec3::new(0.0, 0.0, -6.5),
                node_radius: 0.03,
            },
            Self::Ear => SpringPhysicsDefaults {
                stiffness: 0.40,
                damping: 0.20,
                gravity: Vec3::new(0.0, 0.0, -5.0),
                node_radius: 0.02,
            },
            Self::Ribbon => SpringPhysicsDefaults {
                stiffness: 0.10,
                damping: 0.08,
                gravity: Vec3::new(0.0, 0.0, -8.0),
                node_radius: 0.015,
            },
            Self::Breast => SpringPhysicsDefaults {
                stiffness: 0.55,
                damping: 0.28,
                gravity: Vec3::new(0.0, 0.0, -4.5),
                node_radius: 0.045,
            },
            Self::Coat => SpringPhysicsDefaults {
                stiffness: 0.24,
                damping: 0.16,
                gravity: Vec3::new(0.0, 0.0, -9.81),
                node_radius: 0.035,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpringPhysicsDefaults {
    pub stiffness: f32,
    pub damping: f32,
    pub gravity: Vec3,
    pub node_radius: f32,
}

/// Minimal bone descriptor for part classification and spring-chain detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpringBoneInput {
    pub name: String,
    pub parent: Option<String>,
}

/// One detected root-to-tip secondary spring-bone chain with category physics defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectedSpringChain {
    pub name: String,
    pub category: SpringCategory,
    pub side: String,
    pub anchor_parent: Option<String>,
    pub bones: Vec<String>,
    pub stiffness: f32,
    pub damping: f32,
    pub gravity: Vec3,
    pub node_radius: f32,
}

impl DetectedSpringChain {
    /// Secondary rotation envelope. A guide's first joint stays with the
    /// skull. Short fringe must not swing through the face like a long braid.
    pub fn hair_flex(&self) -> Vec<f32> {
        if self.category != SpringCategory::Hair {
            return vec![];
        }
        let short = ["bang", "fringe", "franja", "front"]
            .iter()
            .any(|s| self.name.contains(s));
        let limit = if short { 0.36 } else { 1.0 };
        let n = self.bones.len();
        (0..n)
            .map(|index| {
                let t = index as f32 / n.saturating_sub(1).max(1) as f32;
                limit * t * t * (3.0 - 2.0 * t)
            })
            .collect()
    }

    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("name".into(), Json::s(&self.name)),
            ("category".into(), Json::s(self.category.as_str())),
            ("side".into(), Json::s(&self.side)),
            (
                "anchor_parent".into(),
                self.anchor_parent
                    .as_deref()
                    .map(Json::s)
                    .unwrap_or(Json::Null),
            ),
            (
                "bones".into(),
                Json::Arr(self.bones.iter().map(|b| Json::s(b)).collect()),
            ),
            ("bone_count".into(), Json::num(self.bones.len() as f64)),
            (
                "hair_flex".into(),
                Json::Arr(
                    self.hair_flex()
                        .into_iter()
                        .map(|v| Json::num(f64::from(v)))
                        .collect(),
                ),
            ),
            ("stiffness".into(), Json::num(f64::from(self.stiffness))),
            ("damping".into(), Json::num(f64::from(self.damping))),
            (
                "gravity".into(),
                Json::Arr(vec![
                    Json::num(f64::from(self.gravity.x)),
                    Json::num(f64::from(self.gravity.y)),
                    Json::num(f64::from(self.gravity.z)),
                ]),
            ),
            ("node_radius".into(), Json::num(f64::from(self.node_radius))),
        ])
    }
}

/// Classify a bone name into a secondary [`SpringCategory`], or `None` for primary rigid skeleton bones.
pub fn classify_spring_category(bone_name: &str) -> Option<SpringCategory> {
    let lower = bone_name.to_lowercase();
    let local = lower.rsplit(':').next().unwrap_or(&lower);
    if [
        "hair",
        "cabelo",
        "franja",
        "tranca",
        "trança", // pt-ok: accented rig label
        "mecha",
        "fringe",
        "bang",
        "ponytail",
        "ahoge",
        "braid",
        "twin",
        "sidehair",
        "backhair",
        "fronthair",
    ]
    .iter()
    .any(|k| local.contains(k))
        && !local.contains("chair")
        && !local.contains("mechan")
    {
        return Some(SpringCategory::Hair);
    }
    if ["skirt", "dress", "kilt"].iter().any(|k| local.contains(k)) {
        return Some(SpringCategory::Skirt);
    }
    if ["cape", "cloak", "mantle", "scarf"]
        .iter()
        .any(|k| local.contains(k))
    {
        return Some(SpringCategory::Cape);
    }
    if local.contains("tail") {
        return Some(SpringCategory::Tail);
    }
    if ["ribbon", "tassel", "necktie", "bow_tie", "tie_"]
        .iter()
        .any(|k| local.contains(k))
        || local.ends_with("_tie")
        || local == "tie"
    {
        return Some(SpringCategory::Ribbon);
    }
    if ["breast", "bust", "boob", "oppai", "chest_sec"]
        .iter()
        .any(|k| local.contains(k))
    {
        return Some(SpringCategory::Breast);
    }
    if ["coat", "jacket", "robe", "sleeve_flap", "trench"]
        .iter()
        .any(|k| local.contains(k))
    {
        return Some(SpringCategory::Coat);
    }
    // Check `ear` after excluding `forearm`, `heart`, `bear`, `gear`, `wear`.
    let ear_false_positive = ["forearm", "heart", "gear", "wear", "bear", "shear"]
        .iter()
        .any(|k| local.contains(k));
    if !ear_false_positive
        && (local.starts_with("ear")
            || local.contains("_ear")
            || local.contains(".ear")
            || local.contains("cat_ear")
            || local.contains("kemono_ear"))
    {
        return Some(SpringCategory::Ear);
    }
    // Fallback for VRoid `J_Sec_*` bones with custom names.
    if local.starts_with("j_sec_") {
        return Some(SpringCategory::Ribbon);
    }
    None
}

fn split_numeric_suffix(name: &str) -> (String, u32) {
    let (base, side) = crate::naming::split_side(name);
    let trimmed = base.trim_end_matches(|c: char| c.is_ascii_digit());
    let digits = &base[trimmed.len()..];
    let num = digits.parse::<u32>().unwrap_or(0);
    let stem = trimmed.trim_end_matches(['_', '-', '.']);
    (format!("{stem}{side}"), num)
}

fn build_chain_record(
    category: SpringCategory,
    anchor_parent: Option<String>,
    bones: Vec<String>,
) -> DetectedSpringChain {
    let phys = category.default_physics();
    let root_name = bones
        .first()
        .cloned()
        .unwrap_or_else(|| category.as_str().into());
    let side = crate::naming::infer_side(&root_name).to_string();
    DetectedSpringChain {
        name: crate::naming::sanitize_name(&root_name).to_ascii_lowercase(),
        category,
        side,
        anchor_parent,
        bones,
        stiffness: phys.stiffness,
        damping: phys.damping,
        gravity: phys.gravity,
        node_radius: phys.node_radius,
    }
}

/// Automatically detect VRoid, VRM, Mixamo, ARP, and generic secondary spring-bone chains
/// (`hair`, `skirt`, `cape`, `tail`, `ear`, `ribbon`, `breast`, `coat`), grouped in strict
/// root-to-tip order with per-category physics defaults.
pub fn detect_secondary_spring_chains(bones: &[SpringBoneInput]) -> Vec<DetectedSpringChain> {
    use std::collections::{BTreeMap, HashMap, HashSet};
    let mut sec_cat: HashMap<&str, SpringCategory> = HashMap::new();
    let mut parent_of: HashMap<&str, Option<&str>> = HashMap::new();
    let mut has_any_parent = false;
    for b in bones {
        parent_of.insert(b.name.as_str(), b.parent.as_deref());
        if b.parent.is_some() {
            has_any_parent = true;
        }
        if let Some(cat) = classify_spring_category(&b.name) {
            sec_cat.insert(b.name.as_str(), cat);
        }
    }
    if sec_cat.is_empty() {
        return Vec::new();
    }

    let mut chains: Vec<DetectedSpringChain> = Vec::new();

    if has_any_parent {
        // Hierarchy-based grouping: walk root->tip and split branches into individual chains.
        let mut sec_children: HashMap<&str, Vec<&str>> = HashMap::new();
        let mut roots: Vec<&str> = Vec::new();
        for b in bones {
            if !sec_cat.contains_key(b.name.as_str()) {
                continue;
            }
            match b.parent.as_deref() {
                Some(p) if sec_cat.get(p) == sec_cat.get(b.name.as_str()) => {
                    sec_children.entry(p).or_default().push(b.name.as_str());
                }
                _ => roots.push(b.name.as_str()),
            }
        }
        for list in sec_children.values_mut() {
            list.sort_unstable();
        }
        roots.sort_unstable();

        let mut visited: HashSet<&str> = HashSet::new();
        for root in roots {
            if !visited.insert(root) {
                continue;
            }
            let cat = sec_cat[root];
            let anchor = parent_of
                .get(root)
                .and_then(|p| *p)
                .map(ToString::to_string);
            // Traverse down; if a node branches, keep the first child on this chain and start
            // new chains for sibling branches anchored at the branch point.
            let mut work: Vec<(Option<String>, Vec<String>, &str)> =
                vec![(anchor, vec![root.to_string()], root)];
            while let Some((anc, mut path, mut cur)) = work.pop() {
                loop {
                    let nexts: Vec<&str> = sec_children
                        .get(cur)
                        .map(|v| v.iter().copied().filter(|c| !visited.contains(c)).collect())
                        .unwrap_or_default();
                    if nexts.is_empty() {
                        break;
                    }
                    let first = nexts[0];
                    for &branch in nexts.iter().skip(1) {
                        if visited.insert(branch) {
                            work.push((Some(cur.to_string()), vec![branch.to_string()], branch));
                        }
                    }
                    if visited.insert(first) {
                        path.push(first.to_string());
                        cur = first;
                    } else {
                        break;
                    }
                }
                chains.push(build_chain_record(cat, anc, path));
            }
        }
    } else {
        // Flat bone-name list without parents: group by (category, stem) and order by numeric suffix.
        let mut groups: BTreeMap<(SpringCategory, String), Vec<(u32, String)>> = BTreeMap::new();
        for b in bones {
            if let Some(&cat) = sec_cat.get(b.name.as_str()) {
                let (stem, num) = split_numeric_suffix(&b.name);
                groups
                    .entry((cat, stem))
                    .or_default()
                    .push((num, b.name.clone()));
            }
        }
        for ((cat, _), mut items) in groups {
            items.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let names: Vec<String> = items.into_iter().map(|(_, n)| n).collect();
            chains.push(build_chain_record(cat, None, names));
        }
    }

    chains.sort_by(|a, b| {
        a.category
            .cmp(&b.category)
            .then_with(|| a.name.cmp(&b.name))
    });
    chains
}

/// Convenience helper: detect secondary spring chains directly from a `RigDef`'s deform bones.
pub fn detect_secondary_spring_chains_from_rig(
    rig: &crate::rigdef::RigDef,
) -> Vec<DetectedSpringChain> {
    let inputs: Vec<SpringBoneInput> = crate::skeleton::derive_deform_bones(rig)
        .into_iter()
        .map(|b| SpringBoneInput {
            name: b.name,
            parent: b.parent,
        })
        .collect();
    detect_secondary_spring_chains(&inputs)
}

/// Parse bone descriptors from `bones` (`["name", ...]` or `[{name, parent?}, ...]`), `rig`, or `preset`.
pub fn parse_spring_bone_inputs(args: &Json) -> Result<Vec<SpringBoneInput>, String> {
    if let Some(bones_v) = args.get("bones") {
        let arr = bones_v
            .as_arr()
            .ok_or("bones must be an array of bone names or {name, parent?} objects")?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            if let Some(s) = item.as_str() {
                out.push(SpringBoneInput {
                    name: s.to_string(),
                    parent: None,
                });
            } else if item.as_obj().is_some() {
                let name = item
                    .get("name")
                    .and_then(Json::as_str)
                    .ok_or_else(|| format!("bones[{i}].name must be a string"))?
                    .to_string();
                let parent = item
                    .get("parent")
                    .and_then(Json::as_str)
                    .map(ToString::to_string);
                out.push(SpringBoneInput { name, parent });
            } else {
                return Err(format!("bones[{i}] must be a string or {{name, parent?}}"));
            }
        }
        return Ok(out);
    }
    if let Some(rig_v) = args.get("rig") {
        let rig = crate::rigdef::RigDef::from_json(rig_v)?;
        return Ok(crate::skeleton::derive_deform_bones(&rig)
            .into_iter()
            .map(|b| SpringBoneInput {
                name: b.name,
                parent: b.parent,
            })
            .collect());
    }
    if let Some(preset) = args.get("preset").and_then(Json::as_str) {
        let rig = crate::presets::by_name(preset, "character1")?;
        return Ok(crate::skeleton::derive_deform_bones(&rig)
            .into_iter()
            .map(|b| SpringBoneInput {
                name: b.name,
                parent: b.parent,
            })
            .collect());
    }
    if let Some(arr) = args.as_arr() {
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            if let Some(s) = item.as_str() {
                out.push(SpringBoneInput {
                    name: s.to_string(),
                    parent: None,
                });
            } else if item.as_obj().is_some() {
                let name = item
                    .get("name")
                    .and_then(Json::as_str)
                    .ok_or_else(|| format!("bones[{i}].name must be a string"))?
                    .to_string();
                let parent = item
                    .get("parent")
                    .and_then(Json::as_str)
                    .map(ToString::to_string);
                out.push(SpringBoneInput { name, parent });
            } else {
                return Err(format!("item[{i}] must be a string or {{name, parent?}}"));
            }
        }
        return Ok(out);
    }
    Err("provide 'bones', 'rig', or 'preset'".into())
}

/// JSON adapter for CLI `detect-springs` and MCP `detect_spring_chains`.
pub fn detect_spring_chains_json(args: &Json) -> Result<Json, String> {
    let inputs = parse_spring_bone_inputs(args)?;
    let chains = detect_secondary_spring_chains(&inputs);
    let mut by_category: std::collections::BTreeMap<&'static str, usize> =
        std::collections::BTreeMap::new();
    for c in &chains {
        *by_category.entry(c.category.as_str()).or_insert(0) += 1;
    }
    Ok(Json::obj(vec![
        ("bone_count".into(), Json::num(inputs.len() as f64)),
        ("chain_count".into(), Json::num(chains.len() as f64)),
        (
            "by_category".into(),
            Json::obj(
                by_category
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), Json::num(v as f64)))
                    .collect(),
            ),
        ),
        (
            "chains".into(),
            Json::Arr(chains.iter().map(DetectedSpringChain::to_json).collect()),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinematics::simulate_spring_chain;

    #[test]
    fn hair_pins_roots_and_limits_fringe() {
        assert_eq!(classify_spring_category("DeskChair"), None);
        assert_eq!(classify_spring_category("MechanicalArm"), None);
        use crate::naming::{classify_anatomical_part, AnatomicalPart};
        assert_ne!(classify_anatomical_part("DeskChair"), AnatomicalPart::Hair);
        assert_eq!(
            classify_anatomical_part("Rig:TRANÇA_02"), // pt-ok: imported bone name
            AnatomicalPart::Hair
        );
        assert_eq!(
            classify_spring_category("Head:Mecha.L.003"),
            Some(SpringCategory::Hair)
        );
        let bones: Vec<_> = ["Head", "Franja_1", "Franja_2", "Franja_3", "Ribbon_1"]
            .iter()
            .enumerate()
            .map(|(i, n)| SpringBoneInput {
                name: n.to_string(),
                parent: if i == 0 {
                    None
                } else {
                    Some(["Head", "Franja_1", "Franja_2", "Franja_3"][i - 1].to_string())
                },
            })
            .collect();
        let chains = detect_secondary_spring_chains(&bones);
        let fringe = chains
            .iter()
            .find(|c| c.category == SpringCategory::Hair)
            .unwrap();
        assert_eq!(fringe.hair_flex(), vec![0., 0.18, 0.36]);
        assert!(chains
            .iter()
            .any(|c| c.anchor_parent.as_deref() == Some("Franja_3")));
    }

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
    fn detects_vroid_and_arp_secondary_spring_chains_root_to_tip() {
        let bones = vec![
            SpringBoneInput {
                name: "J_Bip_C_Hips".into(),
                parent: None,
            },
            SpringBoneInput {
                name: "J_Bip_C_Head".into(),
                parent: Some("J_Bip_C_Hips".into()),
            },
            SpringBoneInput {
                name: "J_Sec_Hair1_01".into(),
                parent: Some("J_Bip_C_Head".into()),
            },
            SpringBoneInput {
                name: "J_Sec_Hair1_02".into(),
                parent: Some("J_Sec_Hair1_01".into()),
            },
            SpringBoneInput {
                name: "J_Sec_Hair1_03".into(),
                parent: Some("J_Sec_Hair1_02".into()),
            },
            SpringBoneInput {
                name: "J_Sec_L_SkirtBack_01".into(),
                parent: Some("J_Bip_C_Hips".into()),
            },
            SpringBoneInput {
                name: "J_Sec_L_SkirtBack_02".into(),
                parent: Some("J_Sec_L_SkirtBack_01".into()),
            },
            SpringBoneInput {
                name: "J_Sec_R_Bust1".into(),
                parent: Some("J_Bip_C_Hips".into()),
            },
            SpringBoneInput {
                name: "Cape_01".into(),
                parent: Some("J_Bip_C_Hips".into()),
            },
            SpringBoneInput {
                name: "Cape_02".into(),
                parent: Some("Cape_01".into()),
            },
        ];
        let chains = detect_secondary_spring_chains(&bones);
        assert_eq!(chains.len(), 4, "{chains:?}");
        let hair = chains
            .iter()
            .find(|c| c.category == SpringCategory::Hair)
            .unwrap();
        assert_eq!(hair.anchor_parent.as_deref(), Some("J_Bip_C_Head"));
        assert_eq!(
            hair.bones,
            vec!["J_Sec_Hair1_01", "J_Sec_Hair1_02", "J_Sec_Hair1_03"]
        );
        let skirt = chains
            .iter()
            .find(|c| c.category == SpringCategory::Skirt)
            .unwrap();
        assert_eq!(skirt.side, "l");
        assert_eq!(
            skirt.bones,
            vec!["J_Sec_L_SkirtBack_01", "J_Sec_L_SkirtBack_02"]
        );
        let bust = chains
            .iter()
            .find(|c| c.category == SpringCategory::Breast)
            .unwrap();
        assert!(bust.stiffness > hair.stiffness);

        // ARP dog preset has tail + ears.
        let dog_chains = detect_secondary_spring_chains_from_rig(&crate::presets::dog("rex"));
        assert!(dog_chains
            .iter()
            .any(|c| c.category == SpringCategory::Tail && c.bones.len() == 4));
        assert!(
            dog_chains
                .iter()
                .filter(|c| c.category == SpringCategory::Ear)
                .count()
                == 2
        );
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
