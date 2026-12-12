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
}
