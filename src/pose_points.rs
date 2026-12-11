// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Joint positions per frame -> bone rotations (no ML, std only).
//!
//! Motion that arrives only as 3D points (pose trackers, optical mocap
//! exported as CSV, other tools) drives any auto-rig skeleton. The read-out
//! follows the closed-form step described in "Ani4D: Animatable 4D Mesh
//! Reconstruction from Monocular Video" (He, Vedaldi and Jiang, arXiv
//! 2612.06393): joint rotations are recovered in closed form from
//! the joint positions and smoothed over time; the network that produces
//! those positions there is not part of this module.
//!
//! Per frame and per bone, parents first:
//! - **Swing**: the bone keeps its parent's rotation, then turns by the
//!   shortest arc that points its main child (the child closest to the bone's
//!   own direction) at the target.
//! - **Twist** about that direction comes from the other targets (other
//!   children, or the grandchild that shows a knee or elbow bend) in closed
//!   form (`atan2` of the summed cross and dot products of their components
//!   perpendicular to the axis). A straight rest limb uses its rest Z axis as
//!   the bend direction, with the smaller of the two twists; the correction
//!   fades out as the target limb straightens, so it never flips.
//! - Leaves without a tail point, and bones without points, keep their rest
//!   rotation relative to the parent.
//!
//! Rotations are then made hemisphere-continuous, optionally rate-limited,
//! and smoothed with a zero-phase (forward and backward) exponential filter.
//! The root also gets a translation: its point's motion from the first frame,
//! scaled to the rig by the ratio of rest to target segment lengths.

use crate::json::Json;
use crate::mathx::{bone_world_matrix, mat4_to_quat, Mat4, Quat, Vec3};
use crate::surface::unit;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq)]
pub struct PointBone {
    pub name: String,
    pub parent: Option<String>,
    pub head: Vec3,
    pub tail: Vec3,
    pub roll: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpAxis {
    Z,
    Y,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PoseOptions {
    pub fps: f32,
    pub up: UpAxis,
    /// 0 (off) .. 0.95: weight of the previous frame in the exponential filter.
    pub smooth: f32,
    /// Largest rotation step per frame and bone (degrees); 0 is off.
    pub max_step_deg: f32,
    /// Point units -> rig units for the root translation; `None` measures it.
    pub scale: Option<f32>,
}

impl Default for PoseOptions {
    fn default() -> Self {
        PoseOptions {
            fps: 30.0,
            up: UpAxis::Z,
            smooth: 0.3,
            max_step_deg: 0.0,
            scale: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PoseSolution {
    /// Bones, parents first.
    pub bones: Vec<PointBone>,
    pub root: usize,
    /// Pose-bone rotations (relative to the rest pose, in each bone's own
    /// rest frame, as Blender's `rotation_quaternion`), `[bone][frame]`.
    pub rotations: Vec<Vec<Quat>>,
    /// World-space rotation of each bone relative to its rest, `[bone][frame]`.
    pub world: Vec<Vec<Quat>>,
    /// Root head offset from rest, rig axes (+Z up), per frame.
    pub root_translation: Vec<Vec3>,
    pub scale: f32,
    pub residual_mean_deg: f64,
    pub residual_max_deg: f64,
    /// Frames in which each bone had no head point.
    pub missing: BTreeMap<String, usize>,
    pub warnings: Vec<String>,
    pub fps: f32,
}

fn rot(q: Quat, v: Vec3) -> Vec3 {
    q.to_mat4().mul_vec3(v)
}

fn qdot(a: Quat, b: Quat) -> f32 {
    a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
}

fn qneg(q: Quat) -> Quat {
    Quat {
        x: -q.x,
        y: -q.y,
        z: -q.z,
        w: -q.w,
    }
}

fn qangle(a: Quat, b: Quat) -> f32 {
    2.0 * qdot(a, b).abs().clamp(0.0, 1.0).acos()
}

/// Shortest-arc rotation taking unit `v` onto unit `u`.
fn arc(v: Vec3, u: Vec3) -> Quat {
    let d = v.dot(u).clamp(-1.0, 1.0);
    if d < -0.9999 {
        let helper = if v.x.abs() < 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        return Quat::from_axis_angle(v.cross(helper), std::f32::consts::PI);
    }
    let a = v.cross(u);
    Quat {
        x: a.x,
        y: a.y,
        z: a.z,
        w: 1.0 + d,
    }
    .normalized()
}

fn perp(v: Vec3, axis: Vec3) -> Vec3 {
    v - axis * axis.dot(v)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn rest_rotation(b: &PointBone) -> Quat {
    mat4_to_quat(&bone_world_matrix(b.head, b.tail, b.roll))
}

/// Sort bones parents-first; error on unknown parents or cycles.
fn ordered(bones: &[PointBone]) -> Result<Vec<PointBone>, String> {
    let names: BTreeSet<&str> = bones.iter().map(|b| b.name.as_str()).collect();
    if names.len() != bones.len() {
        return Err("bone names must be unique".into());
    }
    for b in bones {
        if let Some(p) = &b.parent {
            if !names.contains(p.as_str()) {
                return Err(format!("bone '{}' has unknown parent '{p}'", b.name));
            }
        }
        if (b.tail - b.head).length() < 1e-6 {
            return Err(format!("bone '{}' has zero length", b.name));
        }
    }
    let mut out: Vec<PointBone> = Vec::with_capacity(bones.len());
    let mut placed: BTreeSet<String> = BTreeSet::new();
    while out.len() < bones.len() {
        let before = out.len();
        for b in bones {
            if placed.contains(&b.name) {
                continue;
            }
            if b.parent.as_ref().is_none_or(|p| placed.contains(p)) {
                placed.insert(b.name.clone());
                out.push(b.clone());
            }
        }
        if out.len() == before {
            return Err("bone parents form a cycle".into());
        }
    }
    Ok(out)
}

struct Targets<'a> {
    head: Vec<Option<&'a str>>,
    tail: Vec<Option<&'a str>>,
}

fn to_rig(p: Vec3, up: UpAxis) -> Vec3 {
    match up {
        UpAxis::Z => p,
        UpAxis::Y => Vec3::new(p.x, -p.z, p.y),
    }
}

/// Solve bone rotations from named points per frame. `map` sends a point
/// name to `bone` (its head) or `bone:tail`; with no entry, a point named
/// like a bone is its head.
#[allow(
    clippy::needless_range_loop,
    reason = "the frame index addresses several parallel per-bone tracks"
)]
pub fn solve(
    bones: &[PointBone],
    frames: &[BTreeMap<String, Vec3>],
    map: &BTreeMap<String, String>,
    opts: &PoseOptions,
) -> Result<PoseSolution, String> {
    if frames.is_empty() {
        return Err("no frames".into());
    }
    if !(opts.fps.is_finite() && opts.fps > 0.0) {
        return Err("fps must be a positive number".into());
    }
    if !(0.0..=0.95).contains(&opts.smooth) {
        return Err("smooth must be in 0..0.95".into());
    }
    if !(opts.max_step_deg.is_finite() && opts.max_step_deg >= 0.0) {
        return Err("max_step must be a nonnegative number of degrees".into());
    }
    let bones = ordered(bones)?;
    let n = bones.len();
    let index: BTreeMap<&str, usize> = bones
        .iter()
        .enumerate()
        .map(|(i, b)| (b.name.as_str(), i))
        .collect();
    let parent: Vec<Option<usize>> = bones
        .iter()
        .map(|b| b.parent.as_deref().and_then(|p| index.get(p).copied()))
        .collect();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, p) in parent.iter().enumerate() {
        if let Some(p) = p {
            children[*p].push(i);
        }
    }
    // Point name for each bone head and tail.
    let mut targets = Targets {
        head: vec![None; n],
        tail: vec![None; n],
    };
    let mut point_names: BTreeSet<&str> = BTreeSet::new();
    for f in frames {
        point_names.extend(f.keys().map(String::as_str));
    }
    let mut unmapped = Vec::new();
    for &p in &point_names {
        let dest = map.get(p).map_or(p, String::as_str);
        let (bone, is_tail) = match dest.strip_suffix(":tail") {
            Some(b) => (b, true),
            None => (dest, false),
        };
        match index.get(bone) {
            Some(&i) if is_tail => targets.tail[i] = Some(p),
            Some(&i) => targets.head[i] = Some(p),
            None => unmapped.push(p.to_string()),
        }
    }
    let mut warnings = Vec::new();
    if !unmapped.is_empty() {
        warnings.push(format!(
            "{} points match no bone and were ignored: {}",
            unmapped.len(),
            unmapped
                .iter()
                .take(8)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if targets.head.iter().all(Option::is_none) {
        return Err("no point names a bone head (use 'map' to name them)".into());
    }
    let root = (0..n)
        .filter(|&i| parent[i].is_none())
        .max_by_key(|&i| (descendant_count(&children, i), std::cmp::Reverse(i)))
        .unwrap_or(0);
    let get = |f: usize, name: Option<&str>| -> Option<Vec3> {
        name.and_then(|k| frames[f].get(k))
            .map(|&p| to_rig(p, opts.up))
    };
    // Rest vectors from each bone's head.
    let rest_to = |b: usize, other: Vec3| other - bones[b].head;
    let rests: Vec<Quat> = bones.iter().map(rest_rotation).collect();
    let mut world = vec![vec![Quat::IDENTITY; frames.len()]; n];
    let mut missing: BTreeMap<String, usize> = BTreeMap::new();
    for f in 0..frames.len() {
        for b in 0..n {
            let dp = parent[b].map_or(Quat::IDENTITY, |p| world[p][f]);
            let Some(h) = get(f, targets.head[b]) else {
                *missing.entry(bones[b].name.clone()).or_insert(0) += 1;
                world[b][f] = dp;
                continue;
            };
            // (rest vector, target vector, child index if from a child)
            let mut list: Vec<(Vec3, Vec3, Option<usize>)> = Vec::new();
            for &c in &children[b] {
                if let Some(pc) = get(f, targets.head[c]) {
                    list.push((rest_to(b, bones[c].head), pc - h, Some(c)));
                }
            }
            if let Some(pt) = get(f, targets.tail[b]) {
                list.push((rest_to(b, bones[b].tail), pt - h, None));
            }
            list.retain(|(r, t, _)| r.length() > 1e-6 && t.length() > 1e-6);
            if list.is_empty() {
                world[b][f] = dp;
                continue;
            }
            let dir = unit(bones[b].tail - bones[b].head);
            let mut primary = 0usize;
            let mut best = f32::MIN;
            for (k, (r, _, _)) in list.iter().enumerate() {
                let c = unit(*r).dot(dir);
                if c > best + 1e-6 {
                    best = c;
                    primary = k;
                }
            }
            let (rp, tp, pc) = list[primary];
            let axis = unit(tp);
            let mut d = arc(unit(rot(dp, rp)), axis).mul(dp);
            // Secondary targets fix the twist about the main direction.
            let mut secondary: Vec<(Vec3, Vec3)> = list
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != primary)
                .map(|(_, &(r, t, _))| (r, t))
                .collect();
            if secondary.is_empty() {
                if let Some(c) = pc {
                    for &g in &children[c] {
                        if let Some(pg) = get(f, targets.head[g]) {
                            secondary.push((rest_to(b, bones[g].head), pg - h));
                        }
                    }
                    if let Some(pt) = get(f, targets.tail[c]) {
                        secondary.push((rest_to(b, bones[c].tail), pt - h));
                    }
                }
            }
            if !secondary.is_empty() {
                let (mut s, mut cdot, mut rest_perp, mut target_perp, mut total) =
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut tsum = Vec3::new(0.0, 0.0, 0.0);
                for &(r, t) in &secondary {
                    let p = perp(rot(d, r), axis);
                    let q = perp(t, axis);
                    s += axis.dot(p.cross(q));
                    cdot += p.dot(q);
                    rest_perp += p.length() * q.length();
                    target_perp += q.length();
                    total += t.length();
                    tsum = tsum + q;
                }
                let bend = smoothstep(0.02, 0.10, target_perp / total.max(1e-12));
                let theta = if rest_perp > 0.05 * target_perp * total / secondary.len() as f32 {
                    s.atan2(cdot)
                } else {
                    // Straight rest limb: bend toward +/- the rest Z axis,
                    // whichever needs less twist.
                    let z = perp(rot(d.mul(rests[b]), Vec3::new(0.0, 0.0, 1.0)), axis);
                    if z.length() < 1e-6 || tsum.length() < 1e-9 {
                        0.0
                    } else {
                        let a1 = axis.dot(z.cross(tsum)).atan2(z.dot(tsum));
                        let a2 = axis.dot((-z).cross(tsum)).atan2((-z).dot(tsum));
                        if a1.abs() <= a2.abs() {
                            a1
                        } else {
                            a2
                        }
                    }
                };
                d = Quat::from_axis_angle(axis, theta * bend).mul(d);
            }
            world[b][f] = d.normalized();
        }
    }
    // World deltas -> pose-bone rotations.
    let mut rotations = vec![vec![Quat::IDENTITY; frames.len()]; n];
    for b in 0..n {
        for f in 0..frames.len() {
            let dp = parent[b].map_or(Quat::IDENTITY, |p| world[p][f]);
            rotations[b][f] = rests[b]
                .conjugate()
                .mul(dp.conjugate())
                .mul(world[b][f])
                .mul(rests[b])
                .normalized();
        }
    }
    // Root translation and scale.
    let root_points: Vec<Option<Vec3>> = (0..frames.len())
        .map(|f| get(f, targets.head[root]))
        .collect();
    let scale = match opts.scale {
        Some(s) if s.is_finite() && s > 0.0 => s,
        Some(_) => return Err("scale must be a positive number".into()),
        None => measure_scale(&bones, &children, &targets, frames.len(), &get).unwrap_or(1.0),
    };
    let first = root_points.iter().flatten().next().copied();
    let mut root_translation = Vec::with_capacity(frames.len());
    let mut last = Vec3::new(0.0, 0.0, 0.0);
    for p in &root_points {
        if let (Some(p), Some(f0)) = (p, first) {
            last = (*p - f0) * scale;
        }
        root_translation.push(last);
    }
    // Temporal clean-up.
    for track in &mut rotations {
        for f in 1..track.len() {
            if qdot(track[f - 1], track[f]) < 0.0 {
                track[f] = qneg(track[f]);
            }
            if opts.max_step_deg > 0.0 {
                let step = qangle(track[f - 1], track[f]);
                let max = opts.max_step_deg.to_radians();
                if step > max {
                    track[f] = track[f - 1].slerp(track[f], max / step);
                }
            }
        }
        if opts.smooth > 0.0 {
            *track = smooth_quats(track, opts.smooth);
        }
    }
    if opts.smooth > 0.0 {
        root_translation = smooth_vecs(&root_translation, opts.smooth);
    }
    // Forward kinematics of the cleaned rotations.
    for f in 0..frames.len() {
        for b in 0..n {
            let dp = parent[b].map_or(Quat::IDENTITY, |p| world[p][f]);
            world[b][f] = dp
                .mul(rests[b])
                .mul(rotations[b][f])
                .mul(rests[b].conjugate())
                .normalized();
        }
    }
    // Residual: angle between posed and target segment directions.
    let (mut sum, mut count, mut max) = (0.0f64, 0usize, 0.0f64);
    for f in 0..frames.len() {
        for b in 0..n {
            let Some(h) = get(f, targets.head[b]) else {
                continue;
            };
            let mut pairs: Vec<(Vec3, Vec3)> = Vec::new();
            for &c in &children[b] {
                if let Some(pc) = get(f, targets.head[c]) {
                    pairs.push((rest_to(b, bones[c].head), pc - h));
                }
            }
            if let Some(pt) = get(f, targets.tail[b]) {
                pairs.push((rest_to(b, bones[b].tail), pt - h));
            }
            for (r, t) in pairs {
                if r.length() < 1e-6 || t.length() < 1e-6 {
                    continue;
                }
                let a = f64::from(
                    unit(rot(world[b][f], r))
                        .dot(unit(t))
                        .clamp(-1.0, 1.0)
                        .acos()
                        .to_degrees(),
                );
                sum += a;
                count += 1;
                max = max.max(a);
            }
        }
    }
    for (name, frames_missing) in &missing {
        if *frames_missing == frames.len() {
            warnings.push(format!(
                "bone '{name}' has no point in any frame: it keeps its rest rotation"
            ));
        }
    }
    Ok(PoseSolution {
        root,
        rotations,
        world,
        root_translation,
        scale,
        residual_mean_deg: if count > 0 { sum / count as f64 } else { 0.0 },
        residual_max_deg: max,
        missing,
        warnings,
        fps: opts.fps,
        bones,
    })
}

fn descendant_count(children: &[Vec<usize>], b: usize) -> usize {
    children[b]
        .iter()
        .map(|&c| 1 + descendant_count(children, c))
        .sum()
}

fn measure_scale<F>(
    bones: &[PointBone],
    children: &[Vec<usize>],
    targets: &Targets,
    frame_count: usize,
    get: &F,
) -> Option<f32>
where
    F: Fn(usize, Option<&str>) -> Option<Vec3>,
{
    let mut ratios = Vec::new();
    for f in 0..frame_count {
        let (mut rest, mut target) = (0.0f32, 0.0f32);
        for (b, kids) in children.iter().enumerate() {
            let Some(h) = get(f, targets.head[b]) else {
                continue;
            };
            for &c in kids {
                if let Some(pc) = get(f, targets.head[c]) {
                    rest += (bones[c].head - bones[b].head).length();
                    target += (pc - h).length();
                }
            }
        }
        if target > 1e-9 && rest > 0.0 {
            ratios.push(rest / target);
        }
    }
    if ratios.is_empty() {
        return None;
    }
    ratios.sort_by(f32::total_cmp);
    Some(ratios[ratios.len() / 2])
}

fn smooth_quats(q: &[Quat], s: f32) -> Vec<Quat> {
    let n = q.len();
    if n < 3 {
        return q.to_vec();
    }
    let mut fwd = q.to_vec();
    for i in 1..n {
        fwd[i] = fwd[i - 1].slerp(q[i], 1.0 - s);
    }
    let mut bwd = q.to_vec();
    for i in (0..n - 1).rev() {
        bwd[i] = bwd[i + 1].slerp(q[i], 1.0 - s);
    }
    (0..n)
        .map(|i| {
            let mut b = bwd[i];
            if qdot(fwd[i], b) < 0.0 {
                b = qneg(b);
            }
            let mut r = fwd[i].slerp(b, 0.5).normalized();
            if qdot(r, q[i]) < 0.0 {
                r = qneg(r);
            }
            r
        })
        .collect()
}

fn smooth_vecs(v: &[Vec3], s: f32) -> Vec<Vec3> {
    let n = v.len();
    if n < 3 {
        return v.to_vec();
    }
    let mut fwd = v.to_vec();
    for i in 1..n {
        fwd[i] = fwd[i - 1].lerp(v[i], 1.0 - s);
    }
    let mut bwd = v.to_vec();
    for i in (0..n - 1).rev() {
        bwd[i] = bwd[i + 1].lerp(v[i], 1.0 - s);
    }
    (0..n).map(|i| fwd[i].lerp(bwd[i], 0.5)).collect()
}

// ---------------------------------------------------------------------------
// GLB animation output
// ---------------------------------------------------------------------------

fn u32_at(data: &[u8], at: usize) -> Result<usize, String> {
    data.get(at..at + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        .ok_or_else(|| "truncated GLB".to_string())
}

fn split_glb(data: &[u8]) -> Result<(Json, Vec<u8>), String> {
    if data.len() < 20 || &data[0..4] != b"glTF" {
        return Err("not a GLB file".into());
    }
    let json_len = u32_at(data, 12)?;
    if data.get(16..20) != Some(b"JSON".as_slice()) {
        return Err("GLB has no JSON chunk".into());
    }
    let json_bytes = data
        .get(20..20 + json_len)
        .ok_or("truncated GLB JSON chunk")?;
    let text = std::str::from_utf8(json_bytes).map_err(|_| "GLB JSON is not UTF-8")?;
    let doc = crate::json::parse(text.trim_end_matches(['\0', ' ']))?;
    let mut bin = Vec::new();
    let at = 20 + json_len;
    if data.len() >= at + 8 {
        let bin_len = u32_at(data, at)?;
        if data.get(at + 4..at + 8) == Some(b"BIN\0".as_slice()) {
            bin = data
                .get(at + 8..at + 8 + bin_len)
                .ok_or("truncated GLB BIN chunk")?
                .to_vec();
        }
    }
    Ok((doc, bin))
}

fn join_glb(doc: &Json, bin: &[u8]) -> Vec<u8> {
    let mut json = crate::json::stringify_compact(doc).into_bytes();
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    let mut bin = bin.to_vec();
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}

fn nums(v: Option<&Json>, n: usize) -> Option<Vec<f32>> {
    let a = v?.as_arr()?;
    if a.len() != n {
        return None;
    }
    a.iter().map(|x| x.as_f64().map(|f| f as f32)).collect()
}

fn local_matrix(node: &Json) -> Mat4 {
    if let Some(m) = nums(node.get("matrix"), 16) {
        // glTF matrices are column-major.
        let mut rows = [[0.0f32; 4]; 4];
        for (c, col) in m.chunks(4).enumerate() {
            for (r, v) in col.iter().enumerate() {
                rows[r][c] = *v;
            }
        }
        return Mat4::from_rows(rows);
    }
    let t = nums(node.get("translation"), 3).unwrap_or(vec![0.0; 3]);
    let r = nums(node.get("rotation"), 4).unwrap_or(vec![0.0, 0.0, 0.0, 1.0]);
    let s = nums(node.get("scale"), 3).unwrap_or(vec![1.0; 3]);
    let q = Quat {
        x: r[0],
        y: r[1],
        z: r[2],
        w: r[3],
    };
    let scale = Mat4::from_rows([
        [s[0], 0.0, 0.0, 0.0],
        [0.0, s[1], 0.0, 0.0],
        [0.0, 0.0, s[2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    Mat4::translation(Vec3::new(t[0], t[1], t[2]))
        .mul(q.to_mat4())
        .mul(scale)
}

/// Rotation part of a matrix with (positive) scale removed.
fn rotation_of(m: &Mat4) -> Quat {
    let col = |c: usize| unit(Vec3::new(m.m[c], m.m[4 + c], m.m[8 + c]));
    let (x, y, z) = (col(0), col(1), col(2));
    mat4_to_quat(&Mat4::from_rows([
        [x.x, y.x, z.x, 0.0],
        [x.y, y.y, z.y, 0.0],
        [x.z, y.z, z.z, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]))
}

fn obj_mut(v: &mut Json) -> Option<&mut Vec<(String, Json)>> {
    match v {
        Json::Obj(pairs) => Some(pairs),
        _ => None,
    }
}

/// The array under `key`, created when missing.
fn array_mut<'a>(doc: &'a mut Json, key: &str) -> Result<&'a mut Vec<Json>, String> {
    let pairs = obj_mut(doc).ok_or("GLB JSON is not an object")?;
    if !pairs.iter().any(|(k, _)| k == key) {
        pairs.push((key.to_string(), Json::Arr(Vec::new())));
    }
    match pairs.iter_mut().find(|(k, _)| k == key) {
        Some((_, Json::Arr(a))) => Ok(a),
        _ => Err(format!("GLB '{key}' is not an array")),
    }
}

fn set(v: &mut Json, key: &str, value: Json) {
    if let Some(pairs) = obj_mut(v) {
        match pairs.iter_mut().find(|(k, _)| k == key) {
            Some((_, slot)) => *slot = value,
            None => pairs.push((key.to_string(), value)),
        }
    }
}

/// Append one accessor (FLOAT, `kind` = SCALAR/VEC3/VEC4) and return its index.
fn push_accessor(
    doc: &mut Json,
    bin: &mut Vec<u8>,
    kind: &str,
    values: &[f32],
    count: usize,
    min_max: Option<(f32, f32)>,
) -> Result<usize, String> {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let offset = bin.len();
    for v in values {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    let views = array_mut(doc, "bufferViews")?;
    views.push(Json::obj(vec![
        ("buffer".into(), Json::num(0.0)),
        ("byteOffset".into(), Json::num(offset as f64)),
        ("byteLength".into(), Json::num((values.len() * 4) as f64)),
    ]));
    let view = views.len() - 1;
    let mut acc = vec![
        ("bufferView".to_string(), Json::num(view as f64)),
        ("componentType".to_string(), Json::num(5126.0)),
        ("count".to_string(), Json::num(count as f64)),
        ("type".to_string(), Json::s(kind)),
    ];
    if let Some((lo, hi)) = min_max {
        acc.push(("min".into(), Json::Arr(vec![Json::num(f64::from(lo))])));
        acc.push(("max".into(), Json::Arr(vec![Json::num(f64::from(hi))])));
    }
    let accessors = array_mut(doc, "accessors")?;
    accessors.push(Json::Obj(acc));
    Ok(accessors.len() - 1)
}

/// Add the solved motion to a rigged GLB as a new animation clip. Nodes are
/// matched to bones by name; the root also gets a translation channel.
pub fn add_glb_animation(
    data: &[u8],
    sol: &PoseSolution,
    clip: &str,
) -> Result<(Vec<u8>, Json), String> {
    let (mut doc, mut bin) = split_glb(data)?;
    let nodes: Vec<Json> = doc
        .get("nodes")
        .and_then(Json::as_arr)
        .cloned()
        .ok_or("GLB has no nodes")?;
    let mut parent: Vec<Option<usize>> = vec![None; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        for c in n
            .get("children")
            .and_then(Json::as_arr)
            .into_iter()
            .flatten()
        {
            if let Some(c) = c.as_f64().map(|c| c as usize).filter(|&c| c < nodes.len()) {
                parent[c] = Some(i);
            }
        }
    }
    let mut global: Vec<Option<Mat4>> = vec![None; nodes.len()];
    fn resolve(
        i: usize,
        nodes: &[Json],
        parent: &[Option<usize>],
        global: &mut [Option<Mat4>],
        depth: usize,
    ) -> Mat4 {
        if let Some(m) = global[i] {
            return m;
        }
        let local = local_matrix(&nodes[i]);
        let m = match parent[i] {
            Some(p) if depth < nodes.len() => {
                resolve(p, nodes, parent, global, depth + 1).mul(local)
            }
            _ => local,
        };
        global[i] = Some(m);
        m
    }
    let globals: Vec<Mat4> = (0..nodes.len())
        .map(|i| resolve(i, &nodes, &parent, &mut global, 0))
        .collect();
    let by_name: BTreeMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| n.get("name").and_then(Json::as_str).map(|s| (s, i)))
        .collect();
    // bone index for each animated node
    let mut bone_of: BTreeMap<usize, usize> = BTreeMap::new();
    let mut unmatched = Vec::new();
    for (b, bone) in sol.bones.iter().enumerate() {
        match by_name.get(bone.name.as_str()) {
            Some(&n) => {
                bone_of.insert(n, b);
            }
            None => unmatched.push(bone.name.clone()),
        }
    }
    if bone_of.is_empty() {
        return Err("no GLB node is named like a solved bone".into());
    }
    // Standard glTF is Y-up; a lampiao_gltf skeleton export keeps the rig's
    // Z-up numbers. Pick the one whose bone directions match the GLB's rest.
    let y_up = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), -std::f32::consts::FRAC_PI_2);
    let head_of = |n: usize| Vec3::new(globals[n].m[3], globals[n].m[7], globals[n].m[11]);
    let (mut as_y, mut as_is, mut pairs) = (0.0f32, 0.0f32, 0usize);
    for (&n, &b) in &bone_of {
        let Some(parent_name) = sol.bones[b].parent.as_deref() else {
            continue;
        };
        let Some((&pn, &pb)) = bone_of
            .iter()
            .find(|(_, &x)| sol.bones[x].name == parent_name)
        else {
            continue;
        };
        let node_dir = head_of(n) - head_of(pn);
        let bone_dir = sol.bones[b].head - sol.bones[pb].head;
        if node_dir.length() < 1e-6 || bone_dir.length() < 1e-6 {
            continue;
        }
        let node_dir = crate::surface::unit(node_dir);
        as_y += rot(y_up, crate::surface::unit(bone_dir)).dot(node_dir);
        as_is += crate::surface::unit(bone_dir).dot(node_dir);
        pairs += 1;
    }
    let z_up_glb = pairs > 0 && as_is > as_y;
    let to_gltf = if z_up_glb { Quat::IDENTITY } else { y_up };
    let frames = sol.root_translation.len();
    let animated_ancestor = |n: usize| -> Option<usize> {
        let mut p = parent[n];
        let mut guard = 0;
        while let Some(i) = p {
            if bone_of.contains_key(&i) {
                return Some(i);
            }
            p = parent[i];
            guard += 1;
            if guard > nodes.len() {
                break;
            }
        }
        None
    };
    let delta = |node: Option<usize>, f: usize| -> Quat {
        match node.and_then(|n| bone_of.get(&n)) {
            Some(&b) => to_gltf.mul(sol.world[b][f]).mul(to_gltf.conjugate()),
            None => Quat::IDENTITY,
        }
    };
    let times: Vec<f32> = (0..frames).map(|f| f as f32 / sol.fps).collect();
    let t_end = times.last().copied().unwrap_or(0.0);
    let input = push_accessor(
        &mut doc,
        &mut bin,
        "SCALAR",
        &times,
        frames,
        Some((0.0, t_end)),
    )?;
    let mut samplers = Vec::new();
    let mut channels = Vec::new();
    for (&node, &b) in &bone_of {
        let g0 = rotation_of(&globals[node]);
        let anc = animated_ancestor(node);
        let gp0 = parent[node].map_or(Quat::IDENTITY, |p| rotation_of(&globals[p]));
        let mut values = Vec::with_capacity(frames * 4);
        let mut prev: Option<Quat> = None;
        for f in 0..frames {
            let gp = delta(anc, f).mul(gp0);
            let mut l = gp
                .conjugate()
                .mul(delta(Some(node), f))
                .mul(g0)
                .normalized();
            if prev.is_some_and(|p| qdot(p, l) < 0.0) {
                l = qneg(l);
            }
            prev = Some(l);
            values.extend_from_slice(&[l.x, l.y, l.z, l.w]);
        }
        let output = push_accessor(&mut doc, &mut bin, "VEC4", &values, frames, None)?;
        samplers.push(sampler(input, output));
        channels.push(channel(samplers.len() - 1, node, "rotation"));
        if b == sol.root {
            if anc.is_some() {
                continue;
            }
            let parent_inv = parent[node].map_or(Mat4::IDENTITY, |p| globals[p].inverse());
            let head = Vec3::new(globals[node].m[3], globals[node].m[7], globals[node].m[11]);
            let mut values = Vec::with_capacity(frames * 3);
            for t in &sol.root_translation {
                let w = head + rot(to_gltf, *t);
                let l = parent_inv.mul_point(w);
                values.extend_from_slice(&[l.x, l.y, l.z]);
            }
            let output = push_accessor(&mut doc, &mut bin, "VEC3", &values, frames, None)?;
            samplers.push(sampler(input, output));
            channels.push(channel(samplers.len() - 1, node, "translation"));
        }
    }
    let channel_count = channels.len();
    let animations = array_mut(&mut doc, "animations")?;
    let replaced = animations
        .iter()
        .position(|a| a.get("name").and_then(Json::as_str) == Some(clip));
    let anim = Json::obj(vec![
        ("name".into(), Json::s(clip)),
        ("samplers".into(), Json::Arr(samplers)),
        ("channels".into(), Json::Arr(channels)),
    ]);
    match replaced {
        // Same name: the new motion replaces the old clip (its buffer data stays unused).
        Some(i) => animations[i] = anim,
        None => animations.push(anim),
    }
    let buffers = array_mut(&mut doc, "buffers")?;
    if buffers.is_empty() {
        buffers.push(Json::obj(vec![]));
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    set(&mut buffers[0], "byteLength", Json::num(bin.len() as f64));
    let out = join_glb(&doc, &bin);
    let report = Json::obj(vec![
        ("clip".into(), Json::s(clip)),
        ("frames".into(), Json::num(frames as f64)),
        ("channels".into(), Json::num(channel_count as f64)),
        ("animated_nodes".into(), Json::num(bone_of.len() as f64)),
        ("replaced".into(), Json::Bool(replaced.is_some())),
        ("glb_up".into(), Json::s(if z_up_glb { "z" } else { "y" })),
        (
            "unmatched_bones".into(),
            Json::Arr(unmatched.iter().map(|s| Json::s(s)).collect()),
        ),
    ]);
    Ok((out, report))
}

fn sampler(input: usize, output: usize) -> Json {
    Json::obj(vec![
        ("input".into(), Json::num(input as f64)),
        ("output".into(), Json::num(output as f64)),
        ("interpolation".into(), Json::s("LINEAR")),
    ])
}

fn channel(sampler: usize, node: usize, path: &str) -> Json {
    Json::obj(vec![
        ("sampler".into(), Json::num(sampler as f64)),
        (
            "target".into(),
            Json::obj(vec![
                ("node".into(), Json::num(node as f64)),
                ("path".into(), Json::s(path)),
            ]),
        ),
    ])
}

// ---------------------------------------------------------------------------
// JSON adapter
// ---------------------------------------------------------------------------

type ParsedInput = (
    Vec<PointBone>,
    Vec<BTreeMap<String, Vec3>>,
    BTreeMap<String, String>,
    PoseOptions,
);

fn parse_input(args: &Json) -> Result<ParsedInput, String> {
    use crate::surface::parse_point;
    let list = args
        .get("bones")
        .and_then(Json::as_arr)
        .ok_or("'bones' must be an array of {name, parent?, head, tail, roll?}")?;
    let mut bones = Vec::with_capacity(list.len());
    for (i, b) in list.iter().enumerate() {
        bones.push(PointBone {
            name: b
                .get("name")
                .and_then(Json::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("bones[{i}].name must be a nonempty string"))?
                .to_string(),
            parent: b.get("parent").and_then(Json::as_str).map(str::to_string),
            head: parse_point(
                b.get("head").unwrap_or(&Json::Null),
                &format!("bones[{i}].head"),
            )?,
            tail: parse_point(
                b.get("tail").unwrap_or(&Json::Null),
                &format!("bones[{i}].tail"),
            )?,
            roll: b.get("roll").and_then(Json::as_f64).unwrap_or(0.0) as f32,
        });
    }
    let frames_json = args
        .get("frames")
        .and_then(Json::as_arr)
        .ok_or("'frames' must be an array of {point_name: [x,y,z], ...}")?;
    let mut frames = Vec::with_capacity(frames_json.len());
    for (f, fr) in frames_json.iter().enumerate() {
        let pairs = fr
            .as_obj()
            .ok_or_else(|| format!("frames[{f}] must be an object of named points"))?;
        let mut m = BTreeMap::new();
        for (k, v) in pairs {
            if matches!(v, Json::Null) {
                continue;
            }
            m.insert(k.clone(), parse_point(v, &format!("frames[{f}].{k}"))?);
        }
        frames.push(m);
    }
    let mut map = BTreeMap::new();
    if let Some(m) = args.get("map") {
        for (k, v) in m
            .as_obj()
            .ok_or("'map' must be an object {point: bone or bone:tail}")?
        {
            map.insert(
                k.clone(),
                v.as_str()
                    .ok_or_else(|| format!("map.{k} must be a bone name"))?
                    .to_string(),
            );
        }
    }
    let mut opts = PoseOptions::default();
    let num = |key: &str| -> Result<Option<f32>, String> {
        match args.get(key) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::Num(n)) if n.is_finite() => Ok(Some(*n as f32)),
            _ => Err(format!("'{key}' must be a number")),
        }
    };
    if let Some(v) = num("fps")? {
        opts.fps = v;
    }
    if let Some(v) = num("smooth")? {
        opts.smooth = v;
    }
    if let Some(v) = num("max_step")? {
        opts.max_step_deg = v;
    }
    opts.scale = num("scale")?;
    opts.up = match args.get("up").and_then(Json::as_str) {
        None | Some("z") | Some("Z") => UpAxis::Z,
        Some("y") | Some("Y") => UpAxis::Y,
        Some(other) => return Err(format!("'up' must be 'z' or 'y', not '{other}'")),
    };
    Ok((bones, frames, map, opts))
}

pub fn solution_json(sol: &PoseSolution) -> Json {
    let q = |q: &Quat| {
        Json::Arr(
            [q.x, q.y, q.z, q.w]
                .iter()
                .map(|v| Json::num((f64::from(*v) * 1e6).round() / 1e6))
                .collect(),
        )
    };
    let v = |p: &Vec3| {
        Json::Arr(
            [p.x, p.y, p.z]
                .iter()
                .map(|v| Json::num((f64::from(*v) * 1e6).round() / 1e6))
                .collect(),
        )
    };
    Json::obj(vec![
        ("fps".into(), Json::num(f64::from(sol.fps))),
        (
            "frame_count".into(),
            Json::num(sol.root_translation.len() as f64),
        ),
        ("root".into(), Json::s(&sol.bones[sol.root].name)),
        ("scale".into(), Json::num(f64::from(sol.scale))),
        (
            "bones".into(),
            Json::Arr(sol.bones.iter().map(|b| Json::s(&b.name)).collect()),
        ),
        (
            "rotations_xyzw".into(),
            Json::obj(
                sol.bones
                    .iter()
                    .zip(&sol.rotations)
                    .map(|(b, track)| (b.name.clone(), Json::Arr(track.iter().map(q).collect())))
                    .collect(),
            ),
        ),
        (
            "root_translation".into(),
            Json::Arr(sol.root_translation.iter().map(v).collect()),
        ),
        (
            "residual_deg".into(),
            Json::obj(vec![
                (
                    "mean".into(),
                    Json::num((sol.residual_mean_deg * 1e3).round() / 1e3),
                ),
                (
                    "max".into(),
                    Json::num((sol.residual_max_deg * 1e3).round() / 1e3),
                ),
            ]),
        ),
        (
            "missing_frames".into(),
            Json::obj(
                sol.missing
                    .iter()
                    .map(|(k, n)| (k.clone(), Json::num(*n as f64)))
                    .collect(),
            ),
        ),
        (
            "warnings".into(),
            Json::Arr(sol.warnings.iter().map(|w| Json::s(w)).collect()),
        ),
    ])
}

/// `pose_from_points` tool. With `glb_path` and `out_path`, also writes the
/// rig GLB with the motion added as clip `clip` (default "points").
pub fn pose_from_points_json(args: &Json) -> Result<Json, String> {
    let (bones, frames, map, opts) = parse_input(args)?;
    let sol = solve(&bones, &frames, &map, &opts)?;
    let mut out = solution_json(&sol);
    let glb = args.get("glb_path").and_then(Json::as_str);
    let dest = args.get("out_path").and_then(Json::as_str);
    match (glb, dest) {
        (Some(src), Some(dst)) => {
            let data = std::fs::read(src).map_err(|e| format!("{src}: {e}"))?;
            let clip = args.get("clip").and_then(Json::as_str).unwrap_or("points");
            let (bytes, report) = add_glb_animation(&data, &sol, clip)?;
            std::fs::write(dst, bytes).map_err(|e| format!("{dst}: {e}"))?;
            set(&mut out, "glb", report);
        }
        (None, None) => {}
        _ => return Err("glb_path and out_path go together".into()),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(name: &str, parent: Option<&str>, head: [f32; 3], tail: [f32; 3]) -> PointBone {
        PointBone {
            name: name.into(),
            parent: parent.map(str::to_string),
            head: Vec3::new(head[0], head[1], head[2]),
            tail: Vec3::new(tail[0], tail[1], tail[2]),
            roll: 0.0,
        }
    }

    fn skeleton() -> Vec<PointBone> {
        vec![
            b("hips", None, [0.0, 0.0, 1.0], [0.0, 0.0, 1.1]),
            b("spine", Some("hips"), [0.0, 0.0, 1.1], [0.0, 0.0, 1.4]),
            b("neck", Some("spine"), [0.0, 0.0, 1.4], [0.0, 0.0, 1.55]),
            b(
                "upperarm.l",
                Some("spine"),
                [0.2, 0.0, 1.4],
                [0.45, 0.0, 1.4],
            ),
            b(
                "forearm.l",
                Some("upperarm.l"),
                [0.45, 0.0, 1.4],
                [0.7, 0.0, 1.4],
            ),
            b(
                "hand.l",
                Some("forearm.l"),
                [0.7, 0.0, 1.4],
                [0.8, 0.0, 1.4],
            ),
            b("thigh.l", Some("hips"), [0.1, 0.0, 1.0], [0.1, 0.0, 0.55]),
            b("shin.l", Some("thigh.l"), [0.1, 0.0, 0.55], [0.1, 0.0, 0.1]),
            b("thigh.r", Some("hips"), [-0.1, 0.0, 1.0], [-0.1, 0.0, 0.55]),
            b(
                "shin.r",
                Some("thigh.r"),
                [-0.1, 0.0, 0.55],
                [-0.1, 0.0, 0.1],
            ),
        ]
    }

    /// Forward kinematics: points (heads + leaf tails) for given pose rotations.
    fn points_for(
        bones: &[PointBone],
        pose: &BTreeMap<&str, Quat>,
        offset: Vec3,
    ) -> BTreeMap<String, Vec3> {
        let mut world: BTreeMap<String, Quat> = BTreeMap::new();
        let mut head: BTreeMap<String, Vec3> = BTreeMap::new();
        let mut out = BTreeMap::new();
        for bone in bones {
            let rest = rest_rotation(bone);
            let local = pose
                .get(bone.name.as_str())
                .copied()
                .unwrap_or(Quat::IDENTITY);
            let (dp, ph, prest_head) = match &bone.parent {
                Some(p) => {
                    let pb = bones.iter().find(|x| &x.name == p).unwrap();
                    (world[p], head[p], pb.head)
                }
                None => (Quat::IDENTITY, bone.head + offset, bone.head),
            };
            let d = dp.mul(rest).mul(local).mul(rest.conjugate());
            let h = if bone.parent.is_some() {
                ph + rot(dp, bone.head - prest_head)
            } else {
                ph
            };
            world.insert(bone.name.clone(), d);
            head.insert(bone.name.clone(), h);
            out.insert(bone.name.clone(), h);
            if !bones
                .iter()
                .any(|c| c.parent.as_deref() == Some(bone.name.as_str()))
            {
                out.insert(
                    format!("{}:tail", bone.name),
                    h + rot(d, bone.tail - bone.head),
                );
            }
        }
        out
    }

    fn q(axis: [f32; 3], deg: f32) -> Quat {
        Quat::from_axis_angle(Vec3::new(axis[0], axis[1], axis[2]), deg.to_radians())
    }

    #[test]
    fn known_rotations_are_recovered_from_their_points() {
        let bones = skeleton();
        let mut frames = Vec::new();
        let mut truths = Vec::new();
        for f in 0..12 {
            let t = f as f32;
            let mut pose: BTreeMap<&str, Quat> = BTreeMap::new();
            pose.insert("hips", q([0.0, 1.0, 0.3], 10.0 + 2.0 * t));
            pose.insert("spine", q([1.0, 0.2, 0.0], 15.0 - t));
            pose.insert("upperarm.l", q([0.3, 1.0, 0.2], 25.0 + t));
            pose.insert("forearm.l", q([1.0, 0.0, 0.0], 40.0 + 2.0 * t));
            pose.insert("thigh.l", q([1.0, 0.1, 0.4], -30.0 + t));
            pose.insert("shin.l", q([1.0, 0.0, 0.0], 50.0));
            pose.insert("thigh.r", q([1.0, -0.2, 0.0], 20.0));
            pose.insert("shin.r", q([1.0, 0.0, 0.0], 35.0 - t));
            frames.push(points_for(&bones, &pose, Vec3::new(0.01 * t, 0.0, 0.0)));
            truths.push(pose);
        }
        let opts = PoseOptions {
            smooth: 0.0,
            ..PoseOptions::default()
        };
        let sol = solve(&bones, &frames, &BTreeMap::new(), &opts).unwrap();
        assert!(sol.residual_mean_deg < 0.05, "{}", sol.residual_mean_deg);
        assert!(sol.residual_max_deg < 0.5, "{}", sol.residual_max_deg);
        for name in ["hips", "spine", "upperarm.l", "thigh.l", "thigh.r"] {
            let i = sol.bones.iter().position(|b| b.name == name).unwrap();
            for (f, truth) in truths.iter().enumerate() {
                let err = qangle(sol.rotations[i][f], truth[name]).to_degrees();
                assert!(err < 0.5, "{name} frame {f}: {err} degrees off");
            }
        }
        // Root moves 1 cm per frame; scale is 1 (same skeleton).
        assert!((sol.scale - 1.0).abs() < 1e-3);
        assert!((sol.root_translation[11].x - 0.11).abs() < 1e-3);
    }

    #[test]
    fn y_up_points_a_map_and_a_scale_are_handled() {
        let bones = skeleton();
        let mut pose: BTreeMap<&str, Quat> = BTreeMap::new();
        pose.insert("forearm.l", q([1.0, 0.0, 0.0], 60.0));
        let pts = points_for(&bones, &pose, Vec3::new(0.0, 0.0, 0.0));
        // Twice as big, Y up, renamed elbow.
        let frame: BTreeMap<String, Vec3> = pts
            .into_iter()
            .map(|(k, p)| {
                let k = if k == "forearm.l" {
                    "elbow_l".to_string()
                } else {
                    k
                };
                (k, Vec3::new(2.0 * p.x, 2.0 * p.z, -2.0 * p.y))
            })
            .collect();
        let mut map = BTreeMap::new();
        map.insert("elbow_l".to_string(), "forearm.l".to_string());
        let opts = PoseOptions {
            up: UpAxis::Y,
            smooth: 0.0,
            ..PoseOptions::default()
        };
        let sol = solve(&bones, &[frame.clone(), frame], &map, &opts).unwrap();
        assert!((sol.scale - 0.5).abs() < 1e-3, "{}", sol.scale);
        assert!(sol.residual_max_deg < 0.5);
        let i = sol
            .bones
            .iter()
            .position(|b| b.name == "forearm.l")
            .unwrap();
        let bend = qangle(sol.rotations[i][0], Quat::IDENTITY).to_degrees();
        assert!((bend - 60.0).abs() < 0.5, "{bend}");
    }

    #[test]
    fn smoothing_removes_jitter_without_lag() {
        let bones = skeleton();
        let mut frames = Vec::new();
        for f in 0..40 {
            let mut pose: BTreeMap<&str, Quat> = BTreeMap::new();
            let jitter = if f % 2 == 0 { 3.0 } else { -3.0 };
            pose.insert("forearm.l", q([1.0, 0.0, 0.0], 45.0 + jitter));
            frames.push(points_for(&bones, &pose, Vec3::new(0.0, 0.0, 0.0)));
        }
        let raw = solve(
            &bones,
            &frames,
            &BTreeMap::new(),
            &PoseOptions {
                smooth: 0.0,
                ..PoseOptions::default()
            },
        )
        .unwrap();
        let smooth = solve(
            &bones,
            &frames,
            &BTreeMap::new(),
            &PoseOptions {
                smooth: 0.6,
                ..PoseOptions::default()
            },
        )
        .unwrap();
        let i = raw
            .bones
            .iter()
            .position(|b| b.name == "forearm.l")
            .unwrap();
        let step = |s: &PoseSolution| {
            (1..40)
                .map(|f| qangle(s.rotations[i][f - 1], s.rotations[i][f]).to_degrees())
                .fold(0.0f32, f32::max)
        };
        assert!(step(&raw) > 5.0);
        assert!(step(&smooth) < 2.0, "{}", step(&smooth));
        let mid = qangle(smooth.rotations[i][20], Quat::IDENTITY).to_degrees();
        assert!((mid - 45.0).abs() < 1.5, "{mid}");
    }

    fn rig_glb(bones: &[PointBone], armature: Quat) -> Vec<u8> {
        // An "Armature" node (Z-up to Y-up as Blender exports, or identity
        // for a Z-up GLB), with bone nodes in armature space.
        let mut nodes = vec![format!(
            r#"{{"name":"Armature","rotation":[{},{},{},{}],"children":[{}]}}"#,
            armature.x,
            armature.y,
            armature.z,
            armature.w,
            bones
                .iter()
                .enumerate()
                .filter(|(_, b)| b.parent.is_none())
                .map(|(i, _)| (i + 1).to_string())
                .collect::<Vec<_>>()
                .join(",")
        )];
        for bone in bones {
            let rest = rest_rotation(bone);
            let (t, r) = match &bone.parent {
                Some(p) => {
                    let pb = bones.iter().find(|x| &x.name == p).unwrap();
                    let pr = rest_rotation(pb);
                    (
                        rot(pr.conjugate(), bone.head - pb.head),
                        pr.conjugate().mul(rest),
                    )
                }
                None => (bone.head, rest),
            };
            let kids: Vec<String> = bones
                .iter()
                .enumerate()
                .filter(|(_, c)| c.parent.as_deref() == Some(bone.name.as_str()))
                .map(|(i, _)| (i + 1).to_string())
                .collect();
            nodes.push(format!(
                r#"{{"name":"{}","translation":[{},{},{}],"rotation":[{},{},{},{}]{}}}"#,
                bone.name,
                t.x,
                t.y,
                t.z,
                r.x,
                r.y,
                r.z,
                r.w,
                if kids.is_empty() {
                    String::new()
                } else {
                    format!(r#","children":[{}]"#, kids.join(","))
                }
            ));
        }
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{}],"buffers":[{{"byteLength":0}}]}}"#,
            nodes.join(",")
        );
        join_glb(&crate::json::parse(&json).unwrap(), &[])
    }

    #[test]
    fn the_glb_clip_reproduces_the_solved_world_rotations() {
        let to_gltf = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), -std::f32::consts::FRAC_PI_2);
        for (armature, up) in [(to_gltf, "y"), (Quat::IDENTITY, "z")] {
            clip_round_trip(armature, up);
        }
    }

    fn clip_round_trip(armature: Quat, up: &str) {
        let bones = ordered(&skeleton()).unwrap();
        let mut frames = Vec::new();
        for f in 0..5 {
            let mut pose: BTreeMap<&str, Quat> = BTreeMap::new();
            pose.insert("spine", q([1.0, 0.0, 0.2], 10.0 * f as f32));
            pose.insert("forearm.l", q([1.0, 0.0, 0.0], 30.0 + 5.0 * f as f32));
            pose.insert("thigh.l", q([1.0, 0.0, 0.0], -20.0));
            frames.push(points_for(
                &bones,
                &pose,
                Vec3::new(0.0, 0.02 * f as f32, 0.0),
            ));
        }
        let sol = solve(&bones, &frames, &BTreeMap::new(), &PoseOptions::default()).unwrap();
        let glb = rig_glb(&bones, armature);
        let (once, _) = add_glb_animation(&glb, &sol, "walk").unwrap();
        // Writing the same clip again replaces it.
        let (out, report) = add_glb_animation(&once, &sol, "walk").unwrap();
        assert_eq!(report.get("replaced").and_then(Json::as_bool), Some(true));
        assert_eq!(report.get("glb_up").and_then(Json::as_str), Some(up));
        assert_eq!(
            report.get("animated_nodes").and_then(Json::as_f64),
            Some(bones.len() as f64)
        );
        let v = crate::gltf::validate_glb_bytes(&out, crate::gltf::GlbValidationMode::Standard);
        assert!(v.errors.is_empty(), "{:?}", v.errors);
        // Rebuild posed world rotations from the written locals (frame 4).
        let (doc, bin) = split_glb(&out).unwrap();
        let anim = &doc.get("animations").unwrap().as_arr().unwrap()[0];
        let accessors = doc.get("accessors").unwrap().as_arr().unwrap();
        let views = doc.get("bufferViews").unwrap().as_arr().unwrap();
        let read = |acc: usize, f: usize, n: usize| -> Vec<f32> {
            let view = &views[accessors[acc].get("bufferView").unwrap().as_f64().unwrap() as usize];
            let off = view.get("byteOffset").unwrap().as_f64().unwrap() as usize + f * n * 4;
            (0..n)
                .map(|k| f32::from_le_bytes(bin[off + 4 * k..off + 4 * k + 4].try_into().unwrap()))
                .collect()
        };
        let mut local: BTreeMap<usize, Quat> = BTreeMap::new();
        for ch in anim.get("channels").unwrap().as_arr().unwrap() {
            let target = ch.get("target").unwrap();
            if target.get("path").and_then(Json::as_str) != Some("rotation") {
                continue;
            }
            let node = target.get("node").unwrap().as_f64().unwrap() as usize;
            let s = ch.get("sampler").unwrap().as_f64().unwrap() as usize;
            let out_acc = anim.get("samplers").unwrap().as_arr().unwrap()[s]
                .get("output")
                .unwrap()
                .as_f64()
                .unwrap() as usize;
            let r = read(out_acc, 4, 4);
            local.insert(
                node,
                Quat {
                    x: r[0],
                    y: r[1],
                    z: r[2],
                    w: r[3],
                },
            );
        }
        assert_eq!(doc.get("animations").unwrap().as_arr().unwrap().len(), 1);
        let mut world: BTreeMap<String, Quat> = BTreeMap::new();
        for (i, bone) in bones.iter().enumerate() {
            let parent_world = match &bone.parent {
                Some(p) => world[p],
                None => armature,
            };
            let w = parent_world.mul(local[&(i + 1)]);
            world.insert(bone.name.clone(), w);
            let want = armature.mul(sol.world[i][4]).mul(rest_rotation(bone));
            let err = qangle(w, want).to_degrees();
            assert!(err < 0.2, "{}: {err}", bone.name);
        }
    }
}
