// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Kinematic helpers shared by advanced rig systems (SPEC §6, §9.5).
//!
//! - Soft IK: pull the IK target back before the chain fully straightens.
//! - Two-bone IK: analytic joint position (law of cosines) for pole
//!   calibration and host evaluators.
//! - Root-motion / bake helpers: per-frame delta extraction and keyframe
//!   simplification by translation epsilon while preserving rotation and scale.

use crate::mathx::{Mat4, Vec3};

/// Distance the target is allowed to reach under Soft IK.
///
/// With `softness = 0` this is a hard clamp to `max_length`. With
/// `softness = s > 0` the last portion of the reach is compressed by the
/// factor `(1 - s)`, so the chain never fully straightens:
/// at full extension the effective distance is `max_length * (1 - s^2)`.
pub fn soft_ik_distance(distance: f32, max_length: f32, softness: f32) -> f32 {
    if max_length <= 0.0 || distance <= 0.0 {
        return 0.0;
    }
    let s = softness.clamp(0.0, 0.95);
    let reach = distance.min(max_length);
    if s <= 0.0 {
        return reach;
    }
    let hinge = (1.0 - s) * max_length;
    if reach <= hinge {
        reach
    } else {
        hinge + (reach - hinge) * (1.0 - s)
    }
}

/// Fraction of the root->target distance retained after Soft IK (1 = hard IK).
pub fn soft_ik_factor(distance: f32, max_length: f32, softness: f32) -> f32 {
    if distance <= 1e-8 {
        return 1.0;
    }
    (soft_ik_distance(distance, max_length, softness) / distance).clamp(0.0, 1.0)
}

/// Move `target` toward `root` so its distance obeys Soft IK limits.
pub fn soft_ik_adjust(root: Vec3, target: Vec3, max_length: f32, softness: f32) -> Vec3 {
    let delta = target - root;
    let distance = delta.length();
    if distance < 1e-8 {
        return root;
    }
    let adjusted = soft_ik_distance(distance, max_length, softness);
    root + delta * (adjusted / distance)
}

/// Analytic two-bone IK joint position.
///
/// `root` is the chain origin, `target` the requested end position,
/// `len1`/`len2` the bone lengths, and `pole` a point the joint should
/// bend toward. Returns `None` when the target is degenerate (at the root).
pub fn two_bone_ik(root: Vec3, pole: Vec3, target: Vec3, len1: f32, len2: f32) -> Option<Vec3> {
    let to_target = target - root;
    let raw_dist = to_target.length();
    if !raw_dist.is_finite()
        || raw_dist < 1e-8
        || !pole.is_finite()
        || !len1.is_finite()
        || !len2.is_finite()
        || len1 <= 0.0
        || len2 <= 0.0
    {
        return None;
    }
    // The exact reachable interval also works for tiny chains. Keep the
    // projection in f64 when the two lengths almost cancel.
    let (upper, lower) = (f64::from(len1), f64::from(len2));
    let dist = f64::from(raw_dist).clamp((upper - lower).abs(), upper + lower);
    let dir = to_target * raw_dist.recip();
    let a = ((upper - lower) * (upper + lower) + dist * dist) / (2.0 * dist);
    let height = (upper * upper - a * a).max(0.0).sqrt();
    // Cross twice to recover the in-plane bend direction without subtracting
    // nearly equal projections when the pole is close to the target axis.
    let normal = dir.cross(pole - root);
    let normal_len = normal.length();
    let bend = if normal_len < 1e-8 {
        let helper = if dir.z.abs() < 0.9 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        dir.cross(helper).normalized()
    } else {
        (normal * normal_len.recip()).cross(dir)
    };
    let joint = root + dir * a as f32 + bend * height as f32;
    joint.is_finite().then_some(joint)
}

/// Result of a fixed-root FABRIK solve; `error` is the final endpoint distance.
#[derive(Debug, Clone, PartialEq)]
pub struct FabrikResult {
    pub positions: Vec<Vec3>,
    pub converged: bool,
    pub iterations: usize,
    pub error: f32,
}

// Double precision avoids overflow and cancellation during projection of f32 coordinates.
type FabrikPoint = [f64; 3];
fn fabrik_sub(a: FabrikPoint, b: FabrikPoint) -> FabrikPoint {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn fabrik_offset(a: FabrikPoint, d: FabrikPoint, scale: f64) -> FabrikPoint {
    [
        a[0] + d[0] * scale,
        a[1] + d[1] * scale,
        a[2] + d[2] * scale,
    ]
}
fn fabrik_norm(a: FabrikPoint) -> f64 {
    a[0].hypot(a[1]).hypot(a[2])
}
fn fabrik_unit(a: FabrikPoint, fallback: FabrikPoint) -> FabrikPoint {
    let length = fabrik_norm(a);
    if length == 0.0 {
        fallback
    } else {
        [a[0] / length, a[1] / length, a[2] / length]
    }
}
fn fabrik_point(v: Vec3) -> FabrikPoint {
    [v.x as f64, v.y as f64, v.z as f64]
}
fn fabrik_distance_ok(distance: f64) -> bool {
    distance.is_finite() && distance <= f32::MAX as f64
}

/// Fixed-root, constant-length FABRIK without angular limits or branches; iterations count full passes.
pub fn solve_fabrik(
    positions: &[Vec3],
    target: Vec3,
    tolerance: f32,
    max_iterations: usize,
) -> Result<FabrikResult, String> {
    if positions.len() < 2 {
        return Err("FABRIK requires at least two joints".into());
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err("tolerance must be positive and finite".into());
    }
    if !(1..=10_000).contains(&max_iterations) {
        return Err("max_iterations must be in 1..=10000".into());
    }
    let mut p: Vec<_> = positions.iter().copied().map(fabrik_point).collect();
    let target = fabrik_point(target);
    if p.iter()
        .chain(std::iter::once(&target))
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err("joint and target coordinates must be finite".into());
    }
    let lengths: Vec<_> = p
        .windows(2)
        .map(|w| fabrik_norm(fabrik_sub(w[1], w[0])))
        .collect();
    if lengths.iter().any(|&l| l == 0.0 || !fabrik_distance_ok(l)) {
        return Err("segments must be nonzero with finite f32 distances".into());
    }
    let total: f64 = lengths.iter().sum();
    let root = p[0];
    let distance = fabrik_norm(fabrik_sub(target, root));
    if !fabrik_distance_ok(total)
        || !fabrik_distance_ok(distance)
        || p.iter()
            .any(|&v| !fabrik_distance_ok(fabrik_norm(fabrik_sub(v, target))))
    {
        return Err("chain or target distance exceeds f32 range".into());
    }
    let n = p.len() - 1;
    let axis = fabrik_unit(
        fabrik_sub(target, root),
        fabrik_unit(fabrik_sub(p[1], root), [1.0, 0.0, 0.0]),
    );
    // Cross with the least aligned coordinate axis for a stable perpendicular.
    let helper = if axis[0].abs() <= axis[1].abs() && axis[0].abs() <= axis[2].abs() {
        [1.0, 0.0, 0.0]
    } else if axis[1].abs() <= axis[2].abs() {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let perpendicular = fabrik_unit(
        [
            axis[1] * helper[2] - axis[2] * helper[1],
            axis[2] * helper[0] - axis[0] * helper[2],
            axis[0] * helper[1] - axis[1] * helper[0],
        ],
        [0.0, 1.0, 0.0],
    );
    let mut iterations = 0;
    let mut error = fabrik_norm(fabrik_sub(p[n], target));
    let longest = (1..lengths.len()).fold(0, |longest, i| {
        if lengths[i] >= lengths[longest] {
            i
        } else {
            longest
        }
    });
    let min_reach = (2.0 * lengths[longest] - total).max(0.0);
    if error > tolerance as f64 && (distance >= total || distance <= min_reach && min_reach > 0.0) {
        // Inner-unreachable targets require folding against the dominant segment.
        for i in 0..n {
            let sign = if distance < total && i != longest {
                -1.0
            } else {
                1.0
            };
            p[i + 1] = fabrik_offset(p[i], axis, sign * lengths[i]);
        }
    } else {
        let mut seeded = false;
        while error > tolerance as f64 && iterations < max_iterations {
            if !seeded && n > 1 && distance < total {
                let collinear = p.iter().skip(1).all(|&point| {
                    let d = fabrik_sub(point, root);
                    let dot = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2];
                    fabrik_norm(fabrik_offset(d, axis, -dot)) <= total * 1e-12
                });
                if collinear {
                    // A deterministic bend escapes collinear stalls without stretching.
                    let arc = std::f64::consts::TAU * (1.0 - distance / total);
                    for i in 0..n {
                        let angle = arc * (i as f64 + 0.5) / n as f64;
                        let direction = fabrik_offset(
                            [
                                axis[0] * angle.cos(),
                                axis[1] * angle.cos(),
                                axis[2] * angle.cos(),
                            ],
                            perpendicular,
                            angle.sin(),
                        );
                        p[i + 1] = fabrik_offset(p[i], direction, lengths[i]);
                    }
                    seeded = true;
                }
            }
            p[n] = target;
            for i in (0..n).rev() {
                let direction = fabrik_unit(fabrik_sub(p[i], p[i + 1]), perpendicular);
                p[i] = fabrik_offset(p[i + 1], direction, lengths[i]);
            }
            p[0] = root;
            for i in 0..n {
                let direction = fabrik_unit(fabrik_sub(p[i + 1], p[i]), perpendicular);
                p[i + 1] = fabrik_offset(p[i], direction, lengths[i]);
            }
            iterations += 1;
            error = fabrik_norm(fabrik_sub(p[n], target));
        }
    }
    if p.iter()
        .flatten()
        .any(|v| !v.is_finite() || v.abs() > f32::MAX as f64)
    {
        return Err("solved coordinates exceed f32 range".into());
    }
    let positions: Vec<_> = p
        .iter()
        .map(|v| Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32))
        .collect();
    if positions.windows(2).any(|w| w[0] == w[1]) {
        return Err("solved segment collapses at f32 precision".into());
    }
    // Report the error of the returned (rounded) coordinates, not the workspace.
    error = fabrik_norm(fabrik_sub(fabrik_point(positions[n]), target));
    if !fabrik_distance_ok(error) {
        return Err("solved error exceeds f32 range".into());
    }
    Ok(FabrikResult {
        positions,
        converged: error <= tolerance as f64,
        iterations,
        error: error as f32,
    })
}

/// JSON adapter with default tolerance 0.0001 and iteration budget 64.
pub fn solve_fabrik_json(args: &crate::json::Json) -> Result<crate::json::Json, String> {
    use crate::json::Json;
    fn number(value: &Json) -> Result<f32, String> {
        let n = value.as_f64().ok_or("expected a number")?;
        if !n.is_finite() || n.abs() > f32::MAX as f64 {
            return Err("number must be finite and within f32 range".into());
        }
        Ok(n as f32)
    }
    fn point(value: &Json) -> Result<Vec3, String> {
        let a = value.as_arr().ok_or("expected [x,y,z]")?;
        if a.len() != 3 {
            return Err("expected exactly three coordinates".into());
        }
        Ok(Vec3::new(number(&a[0])?, number(&a[1])?, number(&a[2])?))
    }
    let input = args
        .get("positions")
        .and_then(Json::as_arr)
        .ok_or("positions must be an array")?;
    let positions = input.iter().map(point).collect::<Result<Vec<_>, _>>()?;
    let target = point(args.get("target").ok_or("target is required")?)?;
    let tolerance = args
        .get("tolerance")
        .map(number)
        .transpose()?
        .unwrap_or(0.0001);
    let max_iterations = match args.get("max_iterations") {
        None => 64,
        Some(v) => {
            let n = v.as_f64().ok_or("max_iterations must be an integer")?;
            if !n.is_finite() || n.fract() != 0.0 || !(1.0..=10_000.0).contains(&n) {
                return Err("max_iterations must be an integer in 1..=10000".into());
            }
            n as usize
        }
    };
    let result = solve_fabrik(&positions, target, tolerance, max_iterations)?;
    Ok(Json::obj(vec![
        (
            "positions".into(),
            Json::Arr(
                result
                    .positions
                    .iter()
                    .map(|p| {
                        Json::Arr(vec![
                            Json::num(p.x as f64),
                            Json::num(p.y as f64),
                            Json::num(p.z as f64),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("converged".into(), Json::Bool(result.converged)),
        ("iterations".into(), Json::num(result.iterations as f64)),
        ("error".into(), Json::num(result.error as f64)),
    ]))
}

/// Per-frame root-motion delta: how the trajectory transform moved since
/// the previous sample (`cur * prev^-1`, applied at the parent level).
pub fn root_motion_delta(previous: Mat4, current: Mat4) -> Mat4 {
    current.mul(previous.inverse())
}

/// Cumulative root motion from absolute trajectory samples:
/// returns one delta per sample (first is identity if `samples` is empty-safe).
pub fn root_motion_deltas(samples: &[Mat4]) -> Vec<Mat4> {
    let mut out = Vec::with_capacity(samples.len());
    for pair in samples.windows(2) {
        out.push(root_motion_delta(pair[0], pair[1]));
    }
    out
}

/// Translation-only reduction; rotation/scale transitions retain both adjacent samples.
pub fn simplify_keys(samples: &[Mat4], epsilon: f32) -> Vec<usize> {
    if samples.is_empty() {
        return Vec::new();
    }
    let translation = |m: &Mat4| Vec3::new(m.m[3], m.m[7], m.m[11]);
    let mut kept = vec![0usize];
    let mut last = translation(&samples[0]);
    for (i, m) in samples.iter().enumerate().skip(1) {
        let t = translation(m);
        let basis_changed = [0, 1, 2, 4, 5, 6, 8, 9, 10]
            .iter()
            .any(|&j| m.m[j] != samples[i - 1].m[j]);
        if basis_changed {
            // Retain the start of a rotation/scale transition, not just its end.
            if kept.last().copied() != Some(i - 1) {
                kept.push(i - 1);
            }
        }
        if basis_changed || (t - last).length() > epsilon {
            kept.push(i);
            last = t;
        }
    }
    let last_idx = samples.len() - 1;
    if kept.last().copied() != Some(last_idx) {
        kept.push(last_idx);
    }
    kept
}

/// Foot-locking (IK grounding) over a sequence of per-frame foot world positions.
///
/// Detects stance intervals where `z <= ground_z + lock_height_threshold` and
/// horizontal speed `hypot(dx, dy) <= lock_vel_threshold`, anchors XY to the
/// contact centroid during stance, blends smoothly across `blend_frames` on
/// lock release, and clamps `z >= ground_z` to prevent ground penetration.
pub fn solve_foot_locking(
    positions: &[Vec3],
    ground_z: f32,
    lock_height_threshold: f32,
    lock_vel_threshold: f32,
    blend_frames: usize,
) -> (Vec<Vec3>, Vec<bool>) {
    let n = positions.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut locked = vec![false; n];
    for i in 0..n {
        let p = positions[i];
        let near_ground = p.z <= ground_z + lock_height_threshold;
        let horiz_vel = if i == 0 {
            if n > 1 {
                let d = positions[1] - p;
                (d.x * d.x + d.y * d.y).sqrt()
            } else {
                0.0
            }
        } else {
            let d = p - positions[i - 1];
            (d.x * d.x + d.y * d.y).sqrt()
        };
        if near_ground && horiz_vel <= lock_vel_threshold {
            locked[i] = true;
        }
    }

    let mut out = positions.to_vec();
    let mut i = 0;
    while i < n {
        if !locked[i] {
            out[i].z = out[i].z.max(ground_z);
            i += 1;
            continue;
        }
        let start = i;
        while i < n && locked[i] {
            i += 1;
        }
        let end = i; // exclusive
                     // Compute contact anchor XY as mean over stance window.
        let mut ax = 0.0f32;
        let mut ay = 0.0f32;
        for p in &positions[start..end] {
            ax += p.x;
            ay += p.y;
        }
        let count = (end - start) as f32;
        ax /= count;
        ay /= count;
        for p in &mut out[start..end] {
            p.x = ax;
            p.y = ay;
            p.z = ground_z;
        }
        // Smooth blend-out after stance release to avoid foot pop.
        let blend = blend_frames;
        for k in 0..blend {
            let idx = end + k;
            if idx >= n || locked[idx] {
                break;
            }
            let t = (k as f32 + 1.0) / (blend as f32 + 1.0);
            // Quintic easing has zero first and second derivatives at both endpoints.
            let s = t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
            out[idx].x = ax * (1.0 - s) + positions[idx].x * s;
            out[idx].y = ay * (1.0 - s) + positions[idx].y * s;
            out[idx].z = (ground_z * (1.0 - s) + positions[idx].z * s).max(ground_z);
        }
    }
    (out, locked)
}

/// Deterministic Verlet/XPBD spring-bone chain simulator for secondary motion
/// (capes, braids, tails, skirts).
///
/// `rest_offsets` are the rest-pose segment vectors from each node to the next
/// (length `M` -> `M + 1` nodes including the animated root).
/// `root_trajectory` gives the root world position per frame (`F` frames).
/// Returns `F` frames of `M + 1` world positions preserving segment lengths.
pub fn simulate_spring_chain(
    rest_offsets: &[Vec3],
    root_trajectory: &[Vec3],
    stiffness: f32,
    damping: f32,
    gravity: Vec3,
    dt: f32,
) -> Vec<Vec<Vec3>> {
    let m = rest_offsets.len();
    if root_trajectory.is_empty() {
        return Vec::new();
    }
    let lengths: Vec<f32> = rest_offsets.iter().map(|v| v.length().max(1e-4)).collect();
    let mut cur = Vec::with_capacity(m + 1);
    let mut prev = root_trajectory[0];
    cur.push(prev);
    for off in rest_offsets {
        prev = prev + *off;
        cur.push(prev);
    }
    let mut prev_pos = cur.clone();
    let damp = (1.0 - damping.clamp(0.0, 0.99)).clamp(0.01, 1.0);
    let stiff = stiffness.clamp(0.0, 1.0);
    let dt2 = dt * dt;

    let mut frames = Vec::with_capacity(root_trajectory.len());
    for &root in root_trajectory {
        cur[0] = root;
        prev_pos[0] = root;
        for j in 1..=m {
            let vel = (cur[j] - prev_pos[j]) * damp;
            let rest_target = cur[j - 1] + rest_offsets[j - 1];
            let spring_pull = (rest_target - cur[j]) * stiff;
            let next = cur[j] + vel + spring_pull + gravity * dt2;
            prev_pos[j] = cur[j];
            cur[j] = next;
            // Distance constraint (XPBD projection) to preserve exact bone length.
            let seg = cur[j] - cur[j - 1];
            let len = seg.length();
            if len > 1e-6 {
                cur[j] = cur[j - 1] + seg * (lengths[j - 1] / len);
            }
        }
        frames.push(cur.clone());
    }
    frames
}

// ---------------------------------------------------------------------------
// Procedural Locomotion & Acting Cycle Generator + exact foot_plants export
// ---------------------------------------------------------------------------

/// Supported procedural animation cycles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CycleKind {
    Walk,
    Run,
    Idle,
    Wave,
    Talk,
}

impl CycleKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "walk" => Ok(Self::Walk),
            "run" => Ok(Self::Run),
            "idle" => Ok(Self::Idle),
            "wave" => Ok(Self::Wave),
            "talk" => Ok(Self::Talk),
            other => Err(format!(
                "unknown cycle '{other}' (expected walk|run|idle|wave|talk)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Walk => "walk",
            Self::Run => "run",
            Self::Idle => "idle",
            Self::Wave => "wave",
            Self::Talk => "talk",
        }
    }
}

/// Exact footstep contact timestamp emitted whenever a foot enters stance contact.
#[derive(Debug, Clone, PartialEq)]
pub struct FootPlant {
    pub time: f64,
    pub frame: u32,
    pub side: String,
    pub pos: [f64; 3],
}

impl FootPlant {
    pub fn to_json(&self) -> crate::json::Json {
        use crate::json::Json;
        Json::obj(vec![
            ("time".into(), Json::num(self.time)),
            ("frame".into(), Json::num(f64::from(self.frame))),
            ("side".into(), Json::s(&self.side)),
            (
                "pos".into(),
                Json::Arr(self.pos.iter().map(|&v| Json::num(v)).collect()),
            ),
        ])
    }

    pub fn from_json(v: &crate::json::Json) -> Result<Self, String> {
        use crate::json::Json;
        let time = v
            .get("time")
            .and_then(Json::as_f64)
            .filter(|t| t.is_finite() && *t >= 0.0)
            .ok_or("foot_plant.time must be a non-negative finite number")?;
        let frame = v
            .get("frame")
            .and_then(Json::as_f64)
            .filter(|f| f.is_finite() && f.fract() == 0.0 && *f >= 0.0 && *f <= f64::from(u32::MAX))
            .ok_or("foot_plant.frame must be a non-negative integer")? as u32;
        let side = v
            .get("side")
            .and_then(Json::as_str)
            .filter(|s| *s == "l" || *s == "r")
            .ok_or("foot_plant.side must be 'l' or 'r'")?
            .to_string();
        let pos_arr = v
            .get("pos")
            .and_then(Json::as_arr)
            .filter(|a| a.len() == 3)
            .ok_or("foot_plant.pos must be [x, y, z]")?;
        let mut pos = [0.0f64; 3];
        for (i, item) in pos_arr.iter().enumerate() {
            let n = item
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("foot_plant.pos[{i}] must be a finite number"))?;
            pos[i] = n;
        }
        Ok(FootPlant {
            time,
            frame,
            side,
            pos,
        })
    }
}

/// Configuration for [`generate_procedural_cycle`].
#[derive(Debug, Clone, PartialEq)]
pub struct CycleConfig {
    pub kind: CycleKind,
    pub duration: f64,
    pub fps: f64,
    /// Optional target cruise speed in m/s (defaults coupled to leg length for walk/run).
    pub speed: Option<f64>,
    /// Optional full stride length (2 steps) in meters (defaults coupled to leg length).
    pub stride: Option<f64>,
    pub seed: u64,
    pub ground_z: f64,
    /// Fraction of duration spent accelerating (0..0.45, default 0.2).
    pub accel_frac: f64,
    /// Fraction of duration spent decelerating (0..0.45, default 0.2).
    pub decel_frac: f64,
}

impl Default for CycleConfig {
    fn default() -> Self {
        Self {
            kind: CycleKind::Walk,
            duration: 2.0,
            fps: 30.0,
            speed: None,
            stride: None,
            seed: 42,
            ground_z: 0.0,
            accel_frac: 0.2,
            decel_frac: 0.2,
        }
    }
}

/// Result of [`generate_procedural_cycle`].
///
/// Directly compatible with [`crate::audit::audit_kinematic_clip`] and Lampiao/Imaginai
/// footstep audio synchronization via `foot_plants`.
#[derive(Debug, Clone)]
pub struct ProceduralCycle {
    pub cycle: CycleKind,
    pub rig_name: String,
    pub duration: f64,
    pub fps: f64,
    pub seed: u64,
    pub cruise_speed: f64,
    pub stride_length: f64,
    pub total_distance: f64,
    pub ground_z: f64,
    pub upper_leg_len: f64,
    pub lower_leg_len: f64,
    pub upper_arm_len: f64,
    pub lower_arm_len: f64,
    pub frames: Vec<std::collections::BTreeMap<String, Vec3>>,
    pub limbs: Vec<crate::audit::LimbChainMeta>,
    pub feet: Vec<String>,
    pub end_effectors: Vec<String>,
    pub foot_plants: Vec<FootPlant>,
}

impl ProceduralCycle {
    /// Convert directly into a [`crate::audit::KinematicClipInput`] for physical auditing.
    pub fn to_audit_input(&self) -> crate::audit::KinematicClipInput {
        crate::audit::KinematicClipInput {
            frames: self.frames.clone(),
            feet: self.feet.clone(),
            end_effectors: self.end_effectors.clone(),
            limbs: self.limbs.clone(),
            config: crate::audit::KinematicAuditConfig {
                fps: self.fps,
                ground_z: self.ground_z,
                ..crate::audit::KinematicAuditConfig::default()
            },
        }
    }

    pub fn to_json(&self) -> crate::json::Json {
        use crate::json::Json;
        let v3 = |p: Vec3| {
            Json::Arr(vec![
                Json::num(p.x as f64),
                Json::num(p.y as f64),
                Json::num(p.z as f64),
            ])
        };
        Json::obj(vec![
            ("cycle".into(), Json::s(self.cycle.as_str())),
            ("rig_name".into(), Json::s(&self.rig_name)),
            ("duration".into(), Json::num(self.duration)),
            ("fps".into(), Json::num(self.fps)),
            ("frame_count".into(), Json::num(self.frames.len() as f64)),
            ("seed".into(), Json::num(self.seed as f64)),
            ("cruise_speed".into(), Json::num(self.cruise_speed)),
            ("stride_length".into(), Json::num(self.stride_length)),
            ("total_distance".into(), Json::num(self.total_distance)),
            ("ground_z".into(), Json::num(self.ground_z)),
            (
                "limb_lengths".into(),
                Json::obj(vec![
                    ("upper_leg".into(), Json::num(self.upper_leg_len)),
                    ("lower_leg".into(), Json::num(self.lower_leg_len)),
                    ("upper_arm".into(), Json::num(self.upper_arm_len)),
                    ("lower_arm".into(), Json::num(self.lower_arm_len)),
                ]),
            ),
            (
                "feet".into(),
                Json::Arr(self.feet.iter().map(|s| Json::s(s)).collect()),
            ),
            (
                "end_effectors".into(),
                Json::Arr(self.end_effectors.iter().map(|s| Json::s(s)).collect()),
            ),
            (
                "limbs".into(),
                Json::Arr(
                    self.limbs
                        .iter()
                        .map(crate::audit::LimbChainMeta::to_json)
                        .collect(),
                ),
            ),
            (
                "foot_plants".into(),
                Json::Arr(self.foot_plants.iter().map(FootPlant::to_json).collect()),
            ),
            (
                "frames".into(),
                Json::Arr(
                    self.frames
                        .iter()
                        .map(|f| Json::obj(f.iter().map(|(k, p)| (k.clone(), v3(*p))).collect()))
                        .collect(),
                ),
            ),
        ])
    }
}

/// Evaluate an exact C1 trapezoidal velocity ramp (accelerate -> cruise -> decelerate).
///
/// Returns `(distance_traveled, instantaneous_speed)` at time `t` in `[0, duration]`.
pub fn trapezoidal_velocity_sample(
    t: f64,
    duration: f64,
    cruise_speed: f64,
    accel_frac: f64,
    decel_frac: f64,
) -> (f64, f64) {
    if duration <= 0.0 || cruise_speed <= 0.0 {
        return (0.0, 0.0);
    }
    let tc = t.clamp(0.0, duration);
    let af = accel_frac.clamp(0.0, 0.49);
    let df = decel_frac.clamp(0.0, 0.49);
    let t_acc = duration * af;
    let t_dec = duration * df;
    let t_cruise_end = (duration - t_dec).max(t_acc);

    let s_acc = 0.5 * cruise_speed * t_acc;
    let s_cruise = cruise_speed * (t_cruise_end - t_acc);

    if t_acc > 0.0 && tc < t_acc {
        let speed = cruise_speed * (tc / t_acc);
        let dist = 0.5 * speed * tc;
        (dist, speed)
    } else if tc <= t_cruise_end {
        let dist = s_acc + cruise_speed * (tc - t_acc);
        (dist, cruise_speed)
    } else if t_dec > 0.0 {
        let u = (tc - t_cruise_end).min(t_dec);
        let speed = cruise_speed * (1.0 - u / t_dec).max(0.0);
        let dist = s_acc + s_cruise + cruise_speed * u - 0.5 * (cruise_speed / t_dec) * u * u;
        (dist, speed)
    } else {
        (s_acc + s_cruise, cruise_speed)
    }
}

fn quintic(t: f64) -> f64 {
    let x = t.clamp(0.0, 1.0);
    x * x * x * (10.0 + x * (-15.0 + 6.0 * x))
}

/// Deterministic splitmix64 PRNG for repeatable acting nuances.
fn splitmix64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
}

struct RigDimensions {
    upper_leg: f64,
    lower_leg: f64,
    upper_arm: f64,
    lower_arm: f64,
    hip_half_w: f64,
    shoulder_half_w: f64,
    pelvis_to_chest: f64,
    chest_to_neck: f64,
    neck_to_head: f64,
}

fn measure_rig(rig: &crate::rigdef::RigDef) -> RigDimensions {
    let find_bone = |candidates: &[&str]| candidates.iter().find_map(|&n| rig.bone(n));
    let bone_len = |b: Option<&crate::rigdef::RefBone>, fallback: f64| -> f64 {
        b.map(|r| f64::from((r.tail - r.head).length()))
            .filter(|l| l.is_finite() && *l > 0.02)
            .unwrap_or(fallback)
    };

    let thigh_l = find_bone(&["thigh_ref.l", "leg_u_ref.l", "hind_thigh_ref.l"]);
    let shin_l = find_bone(&["leg_ref.l", "leg_l_ref.l", "hind_leg_ref.l"]);
    let arm_u_l = find_bone(&["arm_ref.l", "arm_u_ref.l", "wing_arm_ref.l"]);
    let arm_l_l = find_bone(&["forearm_ref.l", "arm_l_ref.l", "wing_forearm_ref.l"]);
    let pelvis = find_bone(&["pelvis_ref.x", "root_ref.x"]);
    let neck = find_bone(&["neck_ref.x", "neck_01_ref.x"]);
    let head = find_bone(&["head_ref.x"]);

    let upper_leg = bone_len(thigh_l, 0.45);
    let lower_leg = bone_len(shin_l, 0.42);
    let upper_arm = bone_len(arm_u_l, 0.30);
    let lower_arm = bone_len(arm_l_l, 0.27);

    let hip_half_w = thigh_l
        .map(|b| f64::from(b.head.x.abs()))
        .filter(|x| *x > 0.02)
        .unwrap_or(0.10);
    let shoulder_half_w = arm_u_l
        .map(|b| f64::from(b.head.x.abs()))
        .filter(|x| *x > 0.04)
        .unwrap_or(0.19);
    let pelvis_z = pelvis.map(|b| f64::from(b.head.z)).unwrap_or(0.95);
    let neck_z = neck.map(|b| f64::from(b.head.z)).unwrap_or(pelvis_z + 0.48);
    let pelvis_to_chest = (neck_z - pelvis_z - 0.04).clamp(0.20, 0.90);
    let chest_to_neck = neck
        .map(|b| f64::from((b.tail - b.head).length()))
        .filter(|l| *l > 0.02)
        .unwrap_or(0.08);
    let neck_to_head = bone_len(head, 0.25);

    RigDimensions {
        upper_leg,
        lower_leg,
        upper_arm,
        lower_arm,
        hip_half_w,
        shoulder_half_w,
        pelvis_to_chest,
        chest_to_neck,
        neck_to_head,
    }
}

/// Deterministic procedural walk/run/idle/wave/talk cycle generator coupled to `rig`'s
/// actual limb lengths.
///
/// Locomotion (`walk`, `run`) uses a C1 trapezoidal velocity ramp and path-position-clocked
/// planted-foot stepping so stance feet remain mathematically locked without sliding, and
/// emits exact [`FootPlant`] contact timestamps for footstep SFX synchronization.
pub fn generate_procedural_cycle(
    rig: &crate::rigdef::RigDef,
    cfg: &CycleConfig,
) -> Result<ProceduralCycle, String> {
    if !cfg.duration.is_finite() || cfg.duration <= 0.0 {
        return Err("duration must be finite and positive".into());
    }
    if !cfg.fps.is_finite() || cfg.fps <= 0.0 {
        return Err("fps must be finite and positive".into());
    }
    if !cfg.ground_z.is_finite() {
        return Err("ground_z must be finite".into());
    }
    if !cfg.accel_frac.is_finite()
        || !cfg.decel_frac.is_finite()
        || cfg.accel_frac < 0.0
        || cfg.decel_frac < 0.0
        || cfg.accel_frac + cfg.decel_frac > 0.98
    {
        return Err("accel_frac and decel_frac must be non-negative and sum to <= 0.98".into());
    }
    if let Some(sp) = cfg.speed {
        if !sp.is_finite() || sp < 0.0 {
            return Err("speed must be finite and non-negative".into());
        }
    }
    if let Some(st) = cfg.stride {
        if !st.is_finite() || st <= 0.0 {
            return Err("stride must be finite and positive".into());
        }
    }

    let dim = measure_rig(rig);
    let leg_len = dim.upper_leg + dim.lower_leg;
    let arm_len = dim.upper_arm + dim.lower_arm;
    let scale = leg_len / 0.87;

    let (stance_ratio, default_speed, default_stride, step_height_ratio) = match cfg.kind {
        CycleKind::Walk => (0.60_f64, 1.35 * scale, 0.72 * leg_len, 0.14_f64),
        CycleKind::Run => (0.38_f64, 2.85 * scale, 1.02 * leg_len, 0.22_f64),
        CycleKind::Idle | CycleKind::Wave | CycleKind::Talk => (1.0_f64, 0.0, 0.72 * leg_len, 0.0),
    };

    let cruise_speed = match cfg.kind {
        CycleKind::Walk | CycleKind::Run => cfg.speed.unwrap_or(default_speed),
        CycleKind::Idle | CycleKind::Wave | CycleKind::Talk => 0.0,
    };
    // Cap stride relative to leg length & stance_ratio so planted feet remain comfortably reachable.
    let max_safe_stride = (1.35 * leg_len) / stance_ratio.max(0.25);
    let stride_length = cfg
        .stride
        .unwrap_or(default_stride)
        .min(max_safe_stride)
        .max(0.15 * leg_len);
    let step_height = step_height_ratio * leg_len;

    let mut rng = cfg.seed ^ 0xA5A5_5A5A_1234_5678;
    let phase_jitter = splitmix64(&mut rng) * std::f64::consts::TAU;
    let talk_rate_l = 1.6 + splitmix64(&mut rng) * 0.6;
    let talk_rate_r = 1.3 + splitmix64(&mut rng) * 0.6;
    let head_rate = 0.8 + splitmix64(&mut rng) * 0.5;

    let frame_count = ((cfg.duration * cfg.fps).round() as usize).max(2) + 1;
    let mut frames = Vec::with_capacity(frame_count);
    let mut foot_plants = Vec::new();
    let mut prev_stance = [true, true]; // [left, right]

    let max_stance_horiz = 0.5 * stance_ratio * stride_length;
    let max_pelvis_z_for_stance = ((0.95 * leg_len).powi(2) - max_stance_horiz.powi(2))
        .max(0.15 * leg_len * leg_len)
        .sqrt();
    let base_pelvis_z = match cfg.kind {
        CycleKind::Walk => (0.91 * leg_len).min(max_pelvis_z_for_stance),
        CycleKind::Run => (0.86 * leg_len).min(max_pelvis_z_for_stance),
        CycleKind::Idle | CycleKind::Wave | CycleKind::Talk => 0.93 * leg_len,
    };

    let mut total_distance = 0.0f64;

    for fi in 0..frame_count {
        let t = (fi as f64 / cfg.fps).min(cfg.duration);
        let (dist, speed) = trapezoidal_velocity_sample(
            t,
            cfg.duration,
            cruise_speed,
            cfg.accel_frac,
            cfg.decel_frac,
        );
        total_distance = dist;
        let speed_ratio = if cruise_speed > 1e-6 {
            (speed / cruise_speed).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let u = if stride_length > 1e-6 {
            dist / stride_length
        } else {
            0.0
        };
        let tau_u = u * std::f64::consts::TAU;

        // Pelvis world position (+Z up, forward travel along -Y).
        let (pelvis_x, pelvis_y, pelvis_z, torso_lean_y) = match cfg.kind {
            CycleKind::Walk => {
                let bob = -0.022 * leg_len * (2.0 * tau_u).cos() * speed_ratio;
                let sway = 0.025 * dim.hip_half_w * tau_u.sin() * speed_ratio;
                (
                    sway,
                    -dist,
                    cfg.ground_z + base_pelvis_z + bob,
                    -0.03 * speed_ratio,
                )
            }
            CycleKind::Run => {
                let bob = 0.045 * leg_len * (2.0 * tau_u).sin().abs() * speed_ratio;
                let sway = 0.02 * dim.hip_half_w * tau_u.sin() * speed_ratio;
                (
                    sway,
                    -dist,
                    cfg.ground_z + (base_pelvis_z + bob).min(0.95 * leg_len),
                    -0.09 * speed_ratio,
                )
            }
            CycleKind::Idle => {
                let sway = 0.012 * (t * 1.4 + phase_jitter).sin();
                let breath = 0.006 * (t * 2.1).sin();
                (sway, 0.0, cfg.ground_z + base_pelvis_z + breath, 0.0)
            }
            CycleKind::Wave => {
                let sway = 0.018 * (t * 1.8).sin();
                let lift = 0.008 * (t * 3.6).sin();
                (sway, 0.0, cfg.ground_z + base_pelvis_z + lift, -0.01)
            }
            CycleKind::Talk => {
                let sway = 0.016 * (t * 1.2 + phase_jitter).sin();
                let bob = 0.009 * (t * 2.4).sin();
                (sway, 0.0, cfg.ground_z + base_pelvis_z + bob, -0.02)
            }
        };

        let pelvis = Vec3::new(pelvis_x as f32, pelvis_y as f32, pelvis_z as f32);
        let root = Vec3::new(pelvis.x, pelvis.y, cfg.ground_z as f32);
        let spine = pelvis
            + Vec3::new(
                0.0,
                (torso_lean_y * 0.4) as f32,
                (dim.pelvis_to_chest * 0.45) as f32,
            );
        let chest = pelvis + Vec3::new(0.0, torso_lean_y as f32, dim.pelvis_to_chest as f32);
        let neck = chest + Vec3::new(0.0, (torso_lean_y * 0.2) as f32, dim.chest_to_neck as f32);
        let head_nod_y = match cfg.kind {
            CycleKind::Talk => 0.025 * (t * head_rate * std::f64::consts::TAU).sin(),
            CycleKind::Wave => 0.015 * (t * 3.0).sin(),
            CycleKind::Idle => 0.008 * (t * 1.1 + phase_jitter).sin(),
            _ => 0.0,
        };
        let head_tilt_x = match cfg.kind {
            CycleKind::Wave => 0.025,
            CycleKind::Talk => 0.018 * (t * head_rate * 2.1 + 0.7).cos(),
            _ => 0.0,
        };
        let head = neck
            + Vec3::new(
                head_tilt_x as f32,
                (torso_lean_y * 0.1 + head_nod_y) as f32,
                dim.neck_to_head as f32,
            );

        // Compute left (0) and right (1) legs with path-position-clocked planted-foot stance.
        let mut hip_pos = [Vec3::default(); 2];
        let mut knee_pos = [Vec3::default(); 2];
        let mut foot_pos = [Vec3::default(); 2];

        for side_idx in 0..2usize {
            let sgn = if side_idx == 0 { 1.0_f64 } else { -1.0_f64 };
            let phase_shift = if side_idx == 0 { 0.0_f64 } else { 0.5_f64 };
            let hip = Vec3::new(
                (pelvis_x + sgn * dim.hip_half_w) as f32,
                pelvis_y as f32,
                pelvis_z as f32,
            );
            hip_pos[side_idx] = hip;

            let (foot, in_stance) = match cfg.kind {
                CycleKind::Walk | CycleKind::Run => {
                    let us = u + phase_shift;
                    let k = us.floor();
                    let f = us - k;
                    let anchor_s = (k - phase_shift + 0.5 * stance_ratio) * stride_length;
                    let next_anchor_s =
                        (k + 1.0 - phase_shift + 0.5 * stance_ratio) * stride_length;
                    if f < stance_ratio {
                        // Mathematically planted: anchor_s depends only on integer k, zero XY slide.
                        (
                            Vec3::new(
                                (sgn * dim.hip_half_w) as f32,
                                -anchor_s as f32,
                                cfg.ground_z as f32,
                            ),
                            true,
                        )
                    } else {
                        let swing_t = (f - stance_ratio) / (1.0 - stance_ratio).max(1e-6);
                        let alpha = quintic(swing_t);
                        let s_foot = anchor_s + (next_anchor_s - anchor_s) * alpha;
                        // Fast toe-off and crisp heel-strike clearance avoids ground scuffing.
                        let lift = step_height
                            * (std::f64::consts::PI * swing_t).sin().max(0.0).powf(0.55);
                        let raw_foot = Vec3::new(
                            (sgn * dim.hip_half_w) as f32,
                            -s_foot as f32,
                            (cfg.ground_z + lift) as f32,
                        );
                        let safe_foot =
                            soft_ik_adjust(hip, raw_foot, (0.96 * leg_len) as f32, 0.05);
                        (safe_foot, false)
                    }
                }
                CycleKind::Idle | CycleKind::Wave | CycleKind::Talk => (
                    Vec3::new((sgn * dim.hip_half_w) as f32, 0.0, cfg.ground_z as f32),
                    true,
                ),
            };

            if fi > 0 && !prev_stance[side_idx] && in_stance {
                foot_plants.push(FootPlant {
                    time: t,
                    frame: fi as u32,
                    side: if side_idx == 0 {
                        "l".into()
                    } else {
                        "r".into()
                    },
                    pos: [f64::from(foot.x), f64::from(foot.y), f64::from(foot.z)],
                });
            }
            prev_stance[side_idx] = in_stance;

            let pole = hip + Vec3::new(0.0, -0.8, -0.2);
            let knee = two_bone_ik(hip, pole, foot, dim.upper_leg as f32, dim.lower_leg as f32)
                .unwrap_or_else(|| hip.lerp(foot, 0.5) + Vec3::new(0.0, -0.05, 0.0));
            knee_pos[side_idx] = knee;
            foot_pos[side_idx] = foot;
        }

        // Compute left (0) and right (1) arms with two-bone IK (elbow bends backward +Y).
        let mut shoulder_pos = [Vec3::default(); 2];
        let mut elbow_pos = [Vec3::default(); 2];
        let mut hand_pos = [Vec3::default(); 2];

        for side_idx in 0..2usize {
            let sgn = if side_idx == 0 { 1.0_f64 } else { -1.0_f64 };
            let shoulder = chest + Vec3::new((sgn * dim.shoulder_half_w) as f32, 0.0, -0.02);
            shoulder_pos[side_idx] = shoulder;

            let raw_hand = match cfg.kind {
                CycleKind::Walk => {
                    // Counter-phase arm swing relative to ipsilateral leg.
                    let swing = (tau_u
                        + if side_idx == 0 {
                            std::f64::consts::PI
                        } else {
                            0.0
                        })
                    .sin()
                        * speed_ratio;
                    shoulder
                        + Vec3::new(
                            (sgn * 0.06) as f32,
                            (-0.28 * arm_len * swing) as f32,
                            (-0.84 * arm_len + 0.05 * arm_len * swing.abs()) as f32,
                        )
                }
                CycleKind::Run => {
                    let swing = (tau_u
                        + if side_idx == 0 {
                            std::f64::consts::PI
                        } else {
                            0.0
                        })
                    .sin()
                        * speed_ratio;
                    shoulder
                        + Vec3::new(
                            (sgn * 0.04) as f32,
                            (-0.42 * arm_len * swing - 0.14 * arm_len) as f32,
                            (-0.48 * arm_len + 0.16 * arm_len * swing) as f32,
                        )
                }
                CycleKind::Idle => {
                    let sway = 0.015 * (t * 1.6 + phase_jitter + side_idx as f64).sin();
                    shoulder
                        + Vec3::new(
                            (sgn * 0.06) as f32,
                            (-0.04 * arm_len + sway) as f32,
                            (-0.86 * arm_len) as f32,
                        )
                }
                CycleKind::Wave => {
                    if side_idx == 1 {
                        // Raised right hand waving cleanly side-to-side.
                        let wave = (t * 2.5 * std::f64::consts::TAU).sin();
                        shoulder
                            + Vec3::new(
                                (-0.28 * arm_len + 0.18 * arm_len * wave) as f32,
                                (-0.24 * arm_len) as f32,
                                (0.48 * arm_len + 0.05 * arm_len * wave.cos()) as f32,
                            )
                    } else {
                        shoulder
                            + Vec3::new(
                                0.06_f32,
                                (-0.04 * arm_len) as f32,
                                (-0.86 * arm_len) as f32,
                            )
                    }
                }
                CycleKind::Talk => {
                    let rate = if side_idx == 0 {
                        talk_rate_l
                    } else {
                        talk_rate_r
                    };
                    let p = t * rate * std::f64::consts::TAU + phase_jitter + side_idx as f64 * 1.1;
                    shoulder
                        + Vec3::new(
                            (sgn * (0.06 + 0.08 * p.cos())) as f32,
                            (-0.34 * arm_len - 0.10 * arm_len * p.sin()) as f32,
                            (-0.44 * arm_len + 0.11 * arm_len * (2.0 * p).sin()) as f32,
                        )
                }
            };
            let hand = soft_ik_adjust(shoulder, raw_hand, (0.94 * arm_len) as f32, 0.06);
            let elbow_pole = shoulder + Vec3::new((sgn * 0.08) as f32, 0.85, -0.15);
            let elbow = two_bone_ik(
                shoulder,
                elbow_pole,
                hand,
                dim.upper_arm as f32,
                dim.lower_arm as f32,
            )
            .unwrap_or_else(|| shoulder.lerp(hand, 0.5) + Vec3::new(0.0, 0.05, 0.0));
            elbow_pos[side_idx] = elbow;
            hand_pos[side_idx] = hand;
        }

        let mut map = std::collections::BTreeMap::new();
        map.insert("root.x".into(), root);
        map.insert("pelvis.x".into(), pelvis);
        map.insert("spine.x".into(), spine);
        map.insert("chest.x".into(), chest);
        map.insert("neck.x".into(), neck);
        map.insert("head.x".into(), head);
        map.insert("hip.l".into(), hip_pos[0]);
        map.insert("hip.r".into(), hip_pos[1]);
        map.insert("knee.l".into(), knee_pos[0]);
        map.insert("knee.r".into(), knee_pos[1]);
        map.insert("foot.l".into(), foot_pos[0]);
        map.insert("foot.r".into(), foot_pos[1]);
        map.insert("shoulder.l".into(), shoulder_pos[0]);
        map.insert("shoulder.r".into(), shoulder_pos[1]);
        map.insert("elbow.l".into(), elbow_pos[0]);
        map.insert("elbow.r".into(), elbow_pos[1]);
        map.insert("hand.l".into(), hand_pos[0]);
        map.insert("hand.r".into(), hand_pos[1]);
        frames.push(map);
    }

    let limbs = vec![
        crate::audit::LimbChainMeta {
            name: "leg.l".into(),
            kind: crate::audit::LimbKind::Leg,
            root_bone: "hip.l".into(),
            mid_bone: "knee.l".into(),
            end_bone: "foot.l".into(),
            target_bone: None,
            upper_len: dim.upper_leg,
            lower_len: dim.lower_leg,
            bend_hint: Vec3::new(0.0, -1.0, 0.0),
        },
        crate::audit::LimbChainMeta {
            name: "leg.r".into(),
            kind: crate::audit::LimbKind::Leg,
            root_bone: "hip.r".into(),
            mid_bone: "knee.r".into(),
            end_bone: "foot.r".into(),
            target_bone: None,
            upper_len: dim.upper_leg,
            lower_len: dim.lower_leg,
            bend_hint: Vec3::new(0.0, -1.0, 0.0),
        },
        crate::audit::LimbChainMeta {
            name: "arm.l".into(),
            kind: crate::audit::LimbKind::Arm,
            root_bone: "shoulder.l".into(),
            mid_bone: "elbow.l".into(),
            end_bone: "hand.l".into(),
            target_bone: None,
            upper_len: dim.upper_arm,
            lower_len: dim.lower_arm,
            bend_hint: Vec3::new(0.0, 1.0, 0.0),
        },
        crate::audit::LimbChainMeta {
            name: "arm.r".into(),
            kind: crate::audit::LimbKind::Arm,
            root_bone: "shoulder.r".into(),
            mid_bone: "elbow.r".into(),
            end_bone: "hand.r".into(),
            target_bone: None,
            upper_len: dim.upper_arm,
            lower_len: dim.lower_arm,
            bend_hint: Vec3::new(0.0, 1.0, 0.0),
        },
    ];

    Ok(ProceduralCycle {
        cycle: cfg.kind,
        rig_name: rig.name.clone(),
        duration: cfg.duration,
        fps: cfg.fps,
        seed: cfg.seed,
        cruise_speed,
        stride_length,
        total_distance,
        ground_z: cfg.ground_z,
        upper_leg_len: dim.upper_leg,
        lower_leg_len: dim.lower_leg,
        upper_arm_len: dim.upper_arm,
        lower_arm_len: dim.lower_arm,
        frames,
        limbs,
        feet: vec!["foot.l".into(), "foot.r".into()],
        end_effectors: vec![
            "foot.l".into(),
            "foot.r".into(),
            "hand.l".into(),
            "hand.r".into(),
        ],
        foot_plants,
    })
}

/// JSON adapter for [`generate_procedural_cycle`].
pub fn generate_cycle_json(
    rig: &crate::rigdef::RigDef,
    args: &crate::json::Json,
) -> Result<ProceduralCycle, String> {
    use crate::json::Json;
    let kind = match args.get("cycle").and_then(Json::as_str) {
        Some(s) => CycleKind::parse(s)?,
        None => CycleKind::Walk,
    };
    let opt_f64 = |key: &str, default: f64| -> Result<f64, String> {
        match args.get(key) {
            None | Some(Json::Null) => Ok(default),
            Some(Json::Num(n)) if n.is_finite() => Ok(*n),
            _ => Err(format!("{key} must be a finite number")),
        }
    };
    let duration = opt_f64("duration", 2.0)?;
    let fps = opt_f64("fps", 30.0)?;
    let speed = match args.get("speed") {
        None | Some(Json::Null) => None,
        Some(Json::Num(n)) if n.is_finite() => Some(*n),
        _ => return Err("speed must be a finite number".into()),
    };
    let stride = match args.get("stride") {
        None | Some(Json::Null) => None,
        Some(Json::Num(n)) if n.is_finite() => Some(*n),
        _ => return Err("stride must be a finite number".into()),
    };
    let seed = match args.get("seed") {
        None | Some(Json::Null) => 42u64,
        Some(Json::Num(n)) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 => *n as u64,
        _ => return Err("seed must be a non-negative integer".into()),
    };
    let ground_z = opt_f64("ground_z", 0.0)?;
    let accel_frac = opt_f64("accel_frac", 0.2)?;
    let decel_frac = opt_f64("decel_frac", 0.2)?;

    generate_procedural_cycle(
        rig,
        &CycleConfig {
            kind,
            duration,
            fps,
            speed,
            stride,
            seed,
            ground_z,
            accel_frac,
            decel_frac,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_fabrik_invariants(input: &[Vec3], result: &FabrikResult, target: Vec3) {
        assert_eq!(input[0], result.positions[0]);
        assert_eq!(input.len(), result.positions.len());
        for (before, after) in input.windows(2).zip(result.positions.windows(2)) {
            assert!(
                ((before[1] - before[0]).length() - (after[1] - after[0]).length()).abs() < 2e-5
            );
        }
        assert!(
            ((result.positions.last().copied().unwrap() - target).length() - result.error).abs()
                < 2e-5
        );
        assert!(result.iterations <= 64);
    }

    #[test]
    fn fabrik_reachable_curved_and_long_chain() {
        let curved = vec![
            Vec3::new(2.0, 3.0, 4.0),
            Vec3::new(3.0, 3.0, 4.0),
            Vec3::new(3.0, 4.0, 4.0),
            Vec3::new(4.0, 4.0, 4.0),
        ];
        let long: Vec<_> = (0..=32).map(|i| Vec3::new(i as f32, 0.0, 0.0)).collect();
        for (chain, target) in [
            (curved, Vec3::new(3.0, 3.5, 5.0)),
            (long, Vec3::new(16.0, 8.0, 3.0)),
        ] {
            let result = solve_fabrik(&chain, target, 0.0001, 64).unwrap();
            assert!(result.converged, "{result:?}");
            check_fabrik_invariants(&chain, &result, target);
        }
    }

    #[test]
    fn fabrik_straight_interior_root_and_determinism() {
        for bones in [2, 3, 4, 32] {
            let chain: Vec<_> = (0..=bones).map(|i| Vec3::new(i as f32, 0.0, 0.0)).collect();
            for target in [Vec3::new(0.5, 0.0, 0.0), chain[0]] {
                let result = solve_fabrik(&chain, target, 0.0001, 64).unwrap();
                assert!(
                    result.converged,
                    "bones={bones} target={target:?} {result:?}"
                );
                check_fabrik_invariants(&chain, &result, target);
                assert_eq!(result, solve_fabrik(&chain, target, 0.0001, 64).unwrap());
            }
        }
    }

    #[test]
    fn fabrik_unreachable_and_already_solved() {
        let chain = [
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(2.0, 2.0, 3.0),
            Vec3::new(2.0, 3.0, 3.0),
        ];
        let target = Vec3::new(1.0, 7.0, 3.0);
        let result = solve_fabrik(&chain, target, 0.0001, 64).unwrap();
        assert!(!result.converged);
        assert_eq!(result.error, 3.0);
        assert_eq!(result.positions[2], Vec3::new(1.0, 4.0, 3.0));
        check_fabrik_invariants(&chain, &result, target);
        let result = solve_fabrik(&chain, chain[2], 0.0001, 64).unwrap();
        assert!(result.converged);
        assert_eq!(result.iterations, 0);
        assert_eq!(result.positions, chain);
        let near = solve_fabrik(&chain, Vec3::new(1.0, 4.00001, 3.0), 0.0001, 64).unwrap();
        assert!(near.converged);
        let unequal = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
        ];
        let result = solve_fabrik(&unequal, unequal[0], 0.0001, 64).unwrap();
        assert!(!result.converged);
        assert_eq!(result.error, 2.0);
        check_fabrik_invariants(&unequal, &result, unequal[0]);
    }

    #[test]
    fn fabrik_invalid_geometry_and_options() {
        let zero = Vec3::new(0.0, 0.0, 0.0);
        let chain = [zero, Vec3::new(1.0, 0.0, 0.0)];
        for points in [
            &[][..],
            &chain[..1],
            &[zero, zero][..],
            &[zero, Vec3::new(f32::NAN, 0.0, 0.0)][..],
            &[
                Vec3::new(-f32::MAX, 0.0, 0.0),
                Vec3::new(f32::MAX, 0.0, 0.0),
            ][..],
        ] {
            assert!(solve_fabrik(points, zero, 0.0001, 64).is_err());
        }
        for tolerance in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(solve_fabrik(&chain, zero, tolerance, 64).is_err());
        }
        for iterations in [0, 10001, usize::MAX] {
            assert!(solve_fabrik(&chain, zero, 0.0001, iterations).is_err());
        }
        assert!(solve_fabrik(&chain, Vec3::new(f32::INFINITY, 0.0, 0.0), 0.0001, 64).is_err());
        let huge = [zero, Vec3::new(f32::MAX, 0.0, 0.0), zero];
        assert!(solve_fabrik(&huge, zero, 0.0001, 64).is_err());
    }

    #[test]
    fn fabrik_json_contract_and_validation() {
        use crate::json::{parse, Json};
        let valid = parse(r#"{"positions":[[0,0,0],[1,0,0],[2,0,0]],"target":[0.5,0,0]}"#).unwrap();
        let output = solve_fabrik_json(&valid).unwrap();
        assert_eq!(output.get("converged"), Some(&Json::Bool(true)));
        assert_eq!(output.get("positions").unwrap().as_arr().unwrap().len(), 3);
        assert!(output.get("error").unwrap().as_f64().unwrap() <= 0.0001);
        assert!(output.get("iterations").unwrap().as_f64().unwrap() <= 64.0);
        for (key, value) in [
            ("max_iterations", Json::num(1.5)),
            ("max_iterations", Json::num(0.0)),
            ("max_iterations", Json::num(10001.0)),
            ("max_iterations", Json::num(f64::INFINITY)),
            ("max_iterations", Json::s("64")),
            ("max_iterations", Json::Null),
            ("tolerance", Json::num(0.0)),
            ("tolerance", Json::num(1e-100)),
            ("tolerance", Json::num(f64::NAN)),
            ("tolerance", Json::Null),
            ("target", Json::Arr(vec![Json::num(1e100); 3])),
            ("target", Json::Arr(vec![Json::num(0.0); 2])),
            ("positions", Json::Arr(vec![])),
        ] {
            let mut args = valid.clone();
            if let Json::Obj(ref mut pairs) = args {
                pairs.retain(|(k, _)| k != key);
                pairs.push((key.into(), value));
            }
            assert!(solve_fabrik_json(&args).is_err(), "{args:?}");
        }
        assert!(solve_fabrik_json(&Json::Null).is_err());
    }

    #[test]
    fn soft_ik_hard_when_zero() {
        assert_eq!(soft_ik_distance(0.5, 1.0, 0.0), 0.5);
        assert_eq!(soft_ik_distance(2.0, 1.0, 0.0), 1.0);
    }

    #[test]
    fn soft_ik_compresses_full_extension() {
        let full = soft_ik_distance(1.0, 1.0, 0.3);
        // max * (1 - s^2) = 0.91
        assert!((full - 0.91).abs() < 1e-6, "{full}");
        assert!(full < 1.0);
    }

    #[test]
    fn soft_ik_identity_below_hinge() {
        // hinge at s=0.3 is 0.7
        assert_eq!(soft_ik_distance(0.5, 1.0, 0.3), 0.5);
        let f = soft_ik_factor(0.5, 1.0, 0.3);
        assert_eq!(f, 1.0);
    }

    #[test]
    fn soft_ik_adjust_moves_toward_root() {
        let root = Vec3::new(0.0, 0.0, 0.0);
        let target = Vec3::new(0.0, 0.0, 2.0);
        let adjusted = soft_ik_adjust(root, target, 1.0, 0.0);
        assert_eq!(adjusted, Vec3::new(0.0, 0.0, 1.0));
        let soft = soft_ik_adjust(root, target, 1.0, 0.3);
        assert!(soft.z < 1.0 && soft.z > 0.8, "{soft:?}");
    }

    #[test]
    fn two_bone_ik_reaches_target_lengths() {
        let root = Vec3::new(0.0, 0.0, 0.0);
        let target = Vec3::new(0.0, 0.0, 0.8);
        let pole = Vec3::new(0.0, 1.0, 0.4);
        let joint = two_bone_ik(root, pole, target, 0.6, 0.6).unwrap();
        assert!(
            ((joint - root).length() - 0.6).abs() < 1e-4,
            "len1 {}",
            (joint - root).length()
        );
        assert!(
            ((joint - target).length() - 0.6).abs() < 1e-4,
            "len2 {}",
            (joint - target).length()
        );
        // Joint bends toward the pole (+Y side).
        assert!(joint.y > 0.1, "joint y={}", joint.y);
    }

    #[test]
    fn short_reach_and_nearly_collinear_poles_keep_link_lengths() {
        let root = Vec3::default();
        let pole = Vec3::new(0.0, 1e-5, 0.4);
        for d in [0.00002, 0.8, 1.2] {
            let target = Vec3::new(0.0, 0.0, d);
            let adjusted = soft_ik_adjust(root, target, 1.2, 0.0);
            assert_eq!(adjusted, target);
            let joint = two_bone_ik(root, pole, adjusted, 0.6, 0.6).unwrap();
            assert!((joint.length() - 0.6).abs() < 1e-6);
            assert!(((joint - target).length() - 0.6).abs() < 1e-6);
        }
    }

    #[test]
    fn two_bone_ik_clamps_overreach() {
        let root = Vec3::new(0.0, 0.0, 0.0);
        let target = Vec3::new(0.0, 0.0, 5.0);
        let joint = two_bone_ik(root, Vec3::new(0.0, 1.0, 0.0), target, 0.5, 0.5).unwrap();
        assert!((joint - root).length() <= 0.5001);
        assert!(two_bone_ik(root, Vec3::new(0.0, 1.0, 0.0), root, 0.5, 0.5).is_none());
    }

    #[test]
    fn root_motion_delta_identity_for_static() {
        let m = Mat4::translation(Vec3::new(1.0, 2.0, 3.0));
        let d = root_motion_delta(m, m);
        for r in 0..4 {
            for c in 0..4 {
                let expect = if r == c { 1.0 } else { 0.0 };
                assert!((d.m[r * 4 + c] - expect).abs() < 1e-5);
            }
        }
        let moved = Mat4::translation(Vec3::new(2.0, 2.0, 3.0));
        let d2 = root_motion_delta(m, moved);
        assert!((d2.mul_point(Vec3::new(0.0, 0.0, 0.0)).x - 1.0).abs() < 1e-5);
    }

    #[test]
    fn simplify_keys_keeps_endpoints_and_motion() {
        let samples: Vec<Mat4> = (0..10)
            .map(|i| Mat4::translation(Vec3::new(i as f32 * 0.01, 0.0, 0.0)))
            .collect();
        let kept = simplify_keys(&samples, 0.05);
        assert_eq!(kept.first(), Some(&0));
        assert_eq!(kept.last(), Some(&9));
        assert!(kept.len() < 10 && kept.len() >= 2, "{kept:?}");
        assert!(simplify_keys(&[], 0.1).is_empty());
        assert_eq!(simplify_keys(&samples[..1], 0.1), vec![0]);
    }

    #[test]
    fn simplify_keys_preserves_rotation_and_scale_transitions() {
        let rotated = crate::mathx::Quat::from_axis_angle(
            Vec3::new(0.0, 0.0, 1.0),
            std::f32::consts::FRAC_PI_2,
        )
        .to_mat4();
        let mut scaled = Mat4::IDENTITY;
        scaled.m[0] = 2.0;
        for changed in [rotated, scaled] {
            let samples = [Mat4::IDENTITY, Mat4::IDENTITY, changed, Mat4::IDENTITY];
            assert_eq!(simplify_keys(&samples, 0.1), vec![0, 1, 2, 3]);
        }
        assert_eq!(simplify_keys(&[rotated; 5], 0.1), vec![0, 4]);
    }

    #[test]
    fn foot_locking_zero_blend_preserves_released_samples() {
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.5),
        ];
        let (out, locked) = solve_foot_locking(&positions, 0.0, 0.03, 0.03, 0);
        assert_eq!(locked, vec![true, true, false]);
        assert_eq!(out, positions);
    }

    #[test]
    fn foot_locking_quintic_release_stays_between_anchor_and_motion() {
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.5),
            Vec3::new(2.0, 0.0, 0.5),
            Vec3::new(3.0, 0.0, 0.5),
            Vec3::new(4.0, 0.0, 0.5),
        ];
        let (out, locked) = solve_foot_locking(&positions, 0.0, 0.03, 0.03, 3);
        assert_eq!(locked, vec![true, true, false, false, false, false]);
        for (i, factor) in [(2, 53.0 / 512.0), (3, 0.5), (4, 459.0 / 512.0)] {
            assert!((out[i].x - positions[i].x * factor).abs() < 1e-6);
            assert!((out[i].z - positions[i].z * factor).abs() < 1e-6);
        }
        assert_eq!(out[5], positions[5]);
    }

    #[test]
    fn foot_locking_anchors_stance_and_clamps_ground() {
        let traj = vec![
            Vec3::new(0.0, 0.0, 0.20),
            Vec3::new(0.10, 0.0, 0.01),
            Vec3::new(0.11, 0.01, -0.02), // penetrating ground + slight slide
            Vec3::new(0.12, 0.0, 0.01),
            Vec3::new(0.25, 0.0, 0.18),
        ];
        let (fixed, locked) = solve_foot_locking(&traj, 0.0, 0.03, 0.03, 2);
        assert_eq!(locked, vec![false, false, true, true, false]);
        // Locked frames share identical XY and sit exactly on ground_z = 0.0
        assert!((fixed[2].x - fixed[3].x).abs() < 1e-6);
        assert!((fixed[2].y - fixed[3].y).abs() < 1e-6);
        assert_eq!(fixed[2].z, 0.0);
        assert_eq!(fixed[3].z, 0.0);
        for p in &fixed {
            assert!(p.z >= 0.0);
        }
    }

    #[test]
    fn spring_chain_preserves_segment_lengths() {
        let offsets = vec![Vec3::new(0.0, 0.2, -0.1), Vec3::new(0.0, 0.2, -0.1)];
        let root_traj: Vec<Vec3> = (0..10)
            .map(|i| Vec3::new((i as f32) * 0.05, 0.0, 1.0))
            .collect();
        let sim = simulate_spring_chain(
            &offsets,
            &root_traj,
            0.2,
            0.1,
            Vec3::new(0.0, 0.0, -9.81),
            1.0 / 30.0,
        );
        assert_eq!(sim.len(), 10);
        let expect_len = offsets[0].length();
        for frame in &sim {
            assert_eq!(frame.len(), 3);
            let l1 = (frame[1] - frame[0]).length();
            let l2 = (frame[2] - frame[1]).length();
            assert!((l1 - expect_len).abs() < 1e-4, "l1={l1}");
            assert!((l2 - expect_len).abs() < 1e-4, "l2={l2}");
        }
    }

    #[test]
    fn trapezoidal_velocity_ramp_accelerates_cruises_and_decelerates() {
        let (d0, v0) = trapezoidal_velocity_sample(0.0, 2.0, 2.0, 0.25, 0.25);
        assert_eq!(d0, 0.0);
        assert_eq!(v0, 0.0);
        let (d_acc, v_acc) = trapezoidal_velocity_sample(0.5, 2.0, 2.0, 0.25, 0.25);
        assert!((v_acc - 2.0).abs() < 1e-9);
        assert!((d_acc - 0.5).abs() < 1e-9);
        let (d_mid, v_mid) = trapezoidal_velocity_sample(1.0, 2.0, 2.0, 0.25, 0.25);
        assert!((v_mid - 2.0).abs() < 1e-9);
        assert!((d_mid - 1.5).abs() < 1e-9);
        let (d_end, v_end) = trapezoidal_velocity_sample(2.0, 2.0, 2.0, 0.25, 0.25);
        assert!(v_end.abs() < 1e-9);
        // Area of trapezoid: 0.5 * 2 * 0.5 + 2 * 1.0 + 0.5 * 2 * 0.5 = 3.0 m
        assert!((d_end - 3.0).abs() < 1e-9);
    }

    #[test]
    fn all_procedural_cycles_pass_kinematic_clip_audit_with_zero_anomalies() {
        let rig = crate::presets::human("walker");
        for kind in [
            CycleKind::Walk,
            CycleKind::Run,
            CycleKind::Idle,
            CycleKind::Wave,
            CycleKind::Talk,
        ] {
            let cfg = CycleConfig {
                kind,
                duration: 2.0,
                fps: 30.0,
                seed: 123,
                ..CycleConfig::default()
            };
            let cycle = generate_procedural_cycle(&rig, &cfg).unwrap();
            assert_eq!(cycle.frames.len(), 61);
            let audit_in = cycle.to_audit_input();
            let report = crate::audit::audit_kinematic_clip(&audit_in).unwrap();
            assert!(
                report.ok,
                "cycle {} failed kinematic audit: {:?}",
                kind.as_str(),
                report.issues
            );
            assert_eq!(report.issue_count, 0, "cycle {}", kind.as_str());
            // Determinism check: identical seed gives identical foot_plants & frames.
            let again = generate_procedural_cycle(&rig, &cfg).unwrap();
            assert_eq!(cycle.foot_plants, again.foot_plants);
            assert_eq!(cycle.frames, again.frames);

            if matches!(kind, CycleKind::Walk | CycleKind::Run) {
                assert!(
                    cycle.foot_plants.len() >= 2,
                    "cycle {} should emit alternating foot_plants: {:?}",
                    kind.as_str(),
                    cycle.foot_plants
                );
                // Alternating sides and strictly increasing timestamps.
                for w in cycle.foot_plants.windows(2) {
                    assert!(w[1].time > w[0].time);
                    assert!(w[1].frame > w[0].frame);
                    assert_ne!(w[0].side, w[1].side);
                }
            } else {
                assert!(cycle.foot_plants.is_empty());
            }
        }
    }

    #[test]
    fn procedural_walk_couples_to_stickman_2d_leg_lengths() {
        let rig = crate::presets::stickman_2d("stick");
        let cycle = generate_procedural_cycle(
            &rig,
            &CycleConfig {
                kind: CycleKind::Walk,
                duration: 2.5,
                fps: 30.0,
                ..CycleConfig::default()
            },
        )
        .unwrap();
        assert!((cycle.upper_leg_len - 0.420476).abs() < 0.01);
        assert!((cycle.lower_leg_len - 0.46).abs() < 0.01);
        let report = crate::audit::audit_kinematic_clip(&cycle.to_audit_input()).unwrap();
        assert!(report.ok, "{:?}", report.issues);
    }
}
