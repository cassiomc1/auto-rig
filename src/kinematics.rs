// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Kinematic helpers shared by advanced rig systems (SPEC §6, §9.5).
//!
//! - Soft IK: pull the IK target back before the chain fully straightens.
//! - Two-bone IK: analytic joint position (law of cosines) for pole
//!   calibration and host evaluators.
//! - Root-motion / bake helpers: per-frame delta extraction and keyframe
//!   simplification by translation epsilon.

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
    root + delta.normalized() * adjusted
}

/// Analytic two-bone IK joint position.
///
/// `root` is the chain origin, `target` the requested end position,
/// `len1`/`len2` the bone lengths, and `pole` a point the joint should
/// bend toward. Returns `None` when the target is degenerate (at the root).
pub fn two_bone_ik(root: Vec3, pole: Vec3, target: Vec3, len1: f32, len2: f32) -> Option<Vec3> {
    let to_target = target - root;
    let raw_dist = to_target.length();
    if raw_dist < 1e-8 || len1 <= 0.0 || len2 <= 0.0 {
        return None;
    }
    let min_dist = (len1 - len2).abs() + 1e-5;
    let max_dist = len1 + len2 - 1e-5;
    let dist = raw_dist.clamp(min_dist, max_dist.max(min_dist));
    let dir = to_target.normalized();
    // Distance from root to the foot of the perpendicular along dir.
    let a = (len1 * len1 - len2 * len2 + dist * dist) / (2.0 * dist);
    let h_sq = (len1 * len1 - a * a).max(0.0);
    let h = h_sq.sqrt();
    let proj = root + dir * a;
    // Bend direction: pole direction with its along-dir component removed.
    let to_pole = pole - root;
    let perp = to_pole - dir * to_pole.dot(dir);
    let perp_dir = if perp.length() < 1e-6 {
        // Fallback: any vector orthogonal to dir.
        let helper = if dir.z.abs() < 0.9 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        dir.cross(helper).normalized()
    } else {
        perp.normalized()
    };
    Some(proj + perp_dir * h)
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

/// Simplify baked keys: keep the first sample, then any sample whose
/// translation moved more than `epsilon` from the last kept sample, and
/// always the last sample. Returns kept indices (for Simplify Factor).
pub fn simplify_keys(samples: &[Mat4], epsilon: f32) -> Vec<usize> {
    if samples.is_empty() {
        return Vec::new();
    }
    let translation = |m: &Mat4| Vec3::new(m.m[3], m.m[7], m.m[11]);
    let mut kept = vec![0usize];
    let mut last = translation(&samples[0]);
    for (i, m) in samples.iter().enumerate().skip(1) {
        let t = translation(m);
        if (t - last).length() > epsilon {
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
        let blend = blend_frames.max(1);
        for k in 0..blend {
            let idx = end + k;
            if idx >= n || locked[idx] {
                break;
            }
            let t = (k as f32 + 1.0) / (blend as f32 + 1.0);
            let s = t * t * (3.0 - 2.0 * t); // smoothstep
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
            (joint - root).length() - 0.6 < 1e-4,
            "len1 {}",
            (joint - root).length()
        );
        assert!(
            (joint - target).length() - 0.6 < 1e-4,
            "len2 {}",
            (joint - target).length()
        );
        // Joint bends toward the pole (+Y side).
        assert!(joint.y > 0.1, "joint y={}", joint.y);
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
