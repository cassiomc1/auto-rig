// SPDX-License-Identifier: GPL-3.0-or-later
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
    if *kept.last().unwrap() != last_idx {
        kept.push(last_idx);
    }
    kept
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
}
