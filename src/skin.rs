// SPDX-License-Identifier: GPL-3.0-or-later
//! Skinning weight processing (SPEC section 5).
//!
//! Heat binding itself is a host operation (Blender's `ARMATURE_AUTO` bone
//! heat, optionally on a voxel-remeshed copy with Split Parts / Scale Fix
//! orchestration). What lives here is the host-independent math: cleanup,
//! limiting to at most N influences (mandatory for game engines), full
//! normalization, twist smoothing along a bone chain, rigidify corrections
//! (eyes/teeth), and nearest-neighbor weight transfer — the core of the
//! Voxel bind transfer step.

use crate::mathx::Vec3;
use std::collections::HashMap;

/// (bone/group name, weight) pairs for one vertex.
pub type VertexWeights = Vec<(String, f32)>;

#[derive(Debug, Clone, Default)]
pub struct SkinnedMesh {
    pub positions: Vec<Vec3>,
    pub weights: Vec<VertexWeights>,
}

pub fn sum_weights(w: &VertexWeights) -> f32 {
    w.iter().map(|(_, v)| *v).sum()
}

fn normalize_in_place(w: &mut VertexWeights) {
    let total = sum_weights(w);
    if total > 1e-8 {
        for (_, v) in w.iter_mut() {
            *v /= total;
        }
    }
}

fn merge_duplicates(w: &VertexWeights) -> VertexWeights {
    let mut map: HashMap<&str, f32> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for (name, value) in w {
        if !map.contains_key(name.as_str()) {
            order.push(name.clone());
        }
        *map.entry(name.as_str()).or_insert(0.0) += *value;
    }
    order
        .into_iter()
        .map(|n| (n.clone(), map[n.as_str()]))
        .collect()
}

/// Remove negligible influences and renormalize.
pub fn clean(w: &VertexWeights, threshold: f32) -> VertexWeights {
    let mut out: VertexWeights = merge_duplicates(w)
        .into_iter()
        .filter(|(_, v)| *v >= threshold && *v > 0.0)
        .collect();
    if out.is_empty() {
        // Keep the strongest original influence rather than none.
        if let Some(best) = w
            .iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        {
            out.push((best.0.clone(), 1.0));
            return out;
        }
    }
    normalize_in_place(&mut out);
    out
}

/// Keep at most `max_influences` strongest groups, renormalized.
/// Engines (Unity/UE/Godot/DuMalEngine/lampiao) require max 4.
pub fn limit_total(w: &VertexWeights, max_influences: usize) -> VertexWeights {
    let mut merged = merge_duplicates(w);
    merged.retain(|(_, v)| *v > 0.0);
    merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    merged.truncate(max_influences.max(1));
    normalize_in_place(&mut merged);
    merged
}

/// Normalize so influences sum to 1 (zero-weight vertices stay untouched).
pub fn normalize(w: &VertexWeights) -> VertexWeights {
    let mut out = merge_duplicates(w);
    out.retain(|(_, v)| *v > 0.0);
    normalize_in_place(&mut out);
    out
}

pub fn clean_mesh(mesh: &mut SkinnedMesh, threshold: f32) {
    for w in mesh.weights.iter_mut() {
        *w = clean(w, threshold);
    }
}

pub fn limit_mesh(mesh: &mut SkinnedMesh, max_influences: usize) {
    for w in mesh.weights.iter_mut() {
        *w = limit_total(w, max_influences);
    }
}

pub fn normalize_mesh(mesh: &mut SkinnedMesh) {
    for w in mesh.weights.iter_mut() {
        *w = normalize(w);
    }
}

/// Smooth twist weights along an ordered bone chain (proximal -> distal).
///
/// For each vertex, the weight mass carried by chain bones is redistributed
/// with a neighbor-averaging pass (blend factor `strength`), preserving the
/// total chain mass per vertex. This removes candy-wrapper steps at twist
/// bones (SPEC §5.1 "Smooth Twist Weights").
pub fn smooth_twist_weights(mesh: &mut SkinnedMesh, chain: &[String], strength: f32) {
    if chain.len() < 2 {
        return;
    }
    let strength = strength.clamp(0.0, 1.0);
    let index_of: HashMap<&str, usize> = chain
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    for w in mesh.weights.iter_mut() {
        let mut chain_w = vec![0.0f32; chain.len()];
        let mut chain_mass = 0.0f32;
        for (name, value) in w.iter() {
            if let Some(i) = index_of.get(name.as_str()) {
                chain_w[*i] += *value;
                chain_mass += *value;
            }
        }
        if chain_mass <= 1e-8 {
            continue;
        }
        let mut smoothed = chain_w.clone();
        for i in 0..chain.len() {
            let mut neighbours = vec![chain_w[i]];
            if i > 0 {
                neighbours.push(chain_w[i - 1]);
            }
            if i + 1 < chain.len() {
                neighbours.push(chain_w[i + 1]);
            }
            let avg = neighbours.iter().sum::<f32>() / neighbours.len() as f32;
            smoothed[i] = chain_w[i] * (1.0 - strength) + avg * strength;
        }
        let new_mass: f32 = smoothed.iter().sum();
        if new_mass > 1e-8 {
            for v in smoothed.iter_mut() {
                *v *= chain_mass / new_mass;
            }
        }
        // Write back: drop old chain entries, add smoothed ones.
        w.retain(|(name, _)| !index_of.contains_key(name.as_str()));
        for (i, value) in smoothed.iter().enumerate() {
            if *value > 1e-8 {
                w.push((chain[i].clone(), *value));
            }
        }
        normalize_in_place(w);
    }
}

/// Blend a vertex's weights toward 100% on one bone (rigid eyes/teeth).
pub fn rigidify(w: &VertexWeights, bone: &str, strength: f32) -> VertexWeights {
    let strength = strength.clamp(0.0, 1.0);
    let mut out = merge_duplicates(w);
    let mut found = false;
    for (name, value) in out.iter_mut() {
        if name == bone {
            *value = *value * (1.0 - strength) + strength;
            found = true;
        } else {
            *value *= 1.0 - strength;
        }
    }
    if !found {
        out.push((bone.to_string(), strength));
    }
    out.retain(|(_, v)| *v > 1e-8);
    normalize_in_place(&mut out);
    out
}

/// Nearest-neighbor weight transfer (the Voxel bind transfer core):
/// every destination vertex copies the weights of the nearest source vertex.
/// Hosts accelerate this with a KD-tree; brute force is fine for tests and
/// small meshes, and the result is identical.
pub fn transfer_weights_nearest(
    src_positions: &[Vec3],
    src_weights: &[VertexWeights],
    dst_positions: &[Vec3],
) -> Vec<VertexWeights> {
    assert_eq!(src_positions.len(), src_weights.len());
    dst_positions
        .iter()
        .map(|p| {
            let mut best: Option<usize> = None;
            let mut best_d = f32::MAX;
            for (i, sp) in src_positions.iter().enumerate() {
                let d = (*p - *sp).length_squared();
                if d < best_d {
                    best_d = d;
                    best = Some(i);
                }
            }
            match best {
                Some(i) => src_weights[i].clone(),
                None => Vec::new(),
            }
        })
        .collect()
}

/// C0-continuous top-K sparsification: subtracts the `(max_influences + 1)`-th
/// largest weight from the top K before normalizing, eliminating truncation
/// cliffs between adjacent vertices when 4th and 5th influences swap order.
pub fn limit_total_continuous(w: &VertexWeights, max_influences: usize) -> VertexWeights {
    let mut merged = merge_duplicates(w);
    merged.retain(|(_, v)| *v > 0.0);
    merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let k = max_influences.max(1);
    if merged.len() > k {
        let cutoff = merged[k].1;
        let mut kept: VertexWeights = merged
            .iter()
            .take(k)
            .filter_map(|(n, v)| {
                let nv = v - cutoff;
                if nv > 1e-6 {
                    Some((n.clone(), nv))
                } else {
                    None
                }
            })
            .collect();
        if kept.is_empty() {
            kept.push((merged[0].0.clone(), 1.0));
        }
        normalize_in_place(&mut kept);
        kept
    } else {
        normalize_in_place(&mut merged);
        merged
    }
}

/// Detect rigid handheld prop/weapon vertices protruding from `hand_pos` beyond
/// `hand_radius` (within `prop_radius` of the hand and outside the body core
/// cylinder `body_exclusion_radius`) and rigidly bind 100% of their weight to
/// `prop_bone` (e.g. `cc_weapon_l` or `hand.l`) so weapons never bend/warp.
/// Returns the number of rigidified vertices.
pub fn detect_and_rigidify_prop(
    mesh: &mut SkinnedMesh,
    hand_pos: Vec3,
    body_center_xy: (f32, f32),
    hand_radius: f32,
    prop_radius: f32,
    body_exclusion_radius: f32,
    prop_bone: &str,
) -> usize {
    let mut count = 0usize;
    for (i, &p) in mesh.positions.iter().enumerate() {
        let d_hand = (p - hand_pos).length();
        let d_body_xy =
            ((p.x - body_center_xy.0).powi(2) + (p.y - body_center_xy.1).powi(2)).sqrt();
        if d_hand >= hand_radius && d_hand <= prop_radius && d_body_xy >= body_exclusion_radius {
            if let Some(w) = mesh.weights.get_mut(i) {
                *w = vec![(prop_bone.to_string(), 1.0)];
                count += 1;
            }
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(pairs: &[(&str, f32)]) -> VertexWeights {
        pairs.iter().map(|(n, v)| (n.to_string(), *v)).collect()
    }

    #[test]
    fn limit_to_four_and_normalize() {
        let input = w(&[("a", 0.5), ("b", 0.2), ("c", 0.15), ("d", 0.1), ("e", 0.05)]);
        let out = limit_total(&input, 4);
        assert_eq!(out.len(), 4);
        assert!((sum_weights(&out) - 1.0).abs() < 1e-5);
        assert_eq!(out[0].0, "a");
    }

    #[test]
    fn clean_removes_tiny_and_keeps_strongest() {
        let out = clean(&w(&[("a", 0.999), ("b", 0.001)]), 0.01);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "a");
        let fallback = clean(&w(&[("a", 0.001), ("b", 0.0005)]), 0.01);
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0].1, 1.0);
    }

    #[test]
    fn duplicates_merge() {
        let out = normalize(&w(&[("a", 0.25), ("a", 0.25), ("b", 0.5)]));
        assert_eq!(out.len(), 2);
        let a = out.iter().find(|(n, _)| n == "a").unwrap();
        assert!((a.1 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn twist_smoothing_preserves_mass_and_softens_step() {
        let mut mesh = SkinnedMesh {
            positions: vec![Vec3::new(0.0, 0.0, 0.0)],
            weights: vec![w(&[("upper", 1.0)])],
        };
        let chain = vec!["upper".into(), "mid".into(), "lower".into()];
        smooth_twist_weights(&mut mesh, &chain, 0.5);
        let out = &mesh.weights[0];
        assert!((sum_weights(out) - 1.0).abs() < 1e-5);
        let get = |n: &str| {
            out.iter()
                .find(|(x, _)| x == n)
                .map(|(_, v)| *v)
                .unwrap_or(0.0)
        };
        // Mass leaked from "upper" into "mid".
        assert!(get("mid") > 0.05, "mid={}", get("mid"));
        assert!(get("upper") > get("mid"));
    }

    #[test]
    fn rigidify_moves_toward_one_bone() {
        let out = rigidify(&w(&[("eye.l", 0.6), ("head.x", 0.4)]), "eye.l", 0.5);
        let eye = out.iter().find(|(n, _)| n == "eye.l").unwrap().1;
        assert!(eye > 0.6 && eye < 1.0);
        assert!((sum_weights(&out) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn transfer_picks_nearest() {
        let src = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)];
        let sw = vec![w(&[("a", 1.0)]), w(&[("b", 1.0)])];
        let dst = vec![Vec3::new(0.1, 0.0, 0.0), Vec3::new(0.9, 0.0, 0.0)];
        let out = transfer_weights_nearest(&src, &sw, &dst);
        assert_eq!(out[0][0].0, "a");
        assert_eq!(out[1][0].0, "b");
    }

    #[test]
    fn continuous_limit_avoids_cliff() {
        // Two neighboring vertices where 4th and 5th weights swap by 0.002
        let va = w(&[
            ("a", 0.4),
            ("b", 0.3),
            ("c", 0.1),
            ("d", 0.101),
            ("e", 0.099),
        ]);
        let vb = w(&[
            ("a", 0.4),
            ("b", 0.3),
            ("c", 0.1),
            ("d", 0.099),
            ("e", 0.101),
        ]);
        let oa = limit_total_continuous(&va, 4);
        let ob = limit_total_continuous(&vb, 4);
        let get = |ws: &VertexWeights, n: &str| {
            ws.iter()
                .find(|(k, _)| k == n)
                .map(|(_, v)| *v)
                .unwrap_or(0.0)
        };
        // Both d and e are nearly 0 (< 0.01) instead of jumping 0.11 -> 0.0!
        assert!(get(&oa, "d") < 0.01 && get(&ob, "e") < 0.01);
        assert!((sum_weights(&oa) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn prop_rigidify_isolates_weapon_from_body() {
        let mut mesh = SkinnedMesh {
            positions: vec![
                Vec3::new(0.02, 0.0, 1.0), // torso -> must stay untouched
                Vec3::new(0.45, 0.0, 0.9), // weapon blade protruding from hand
                Vec3::new(0.55, 0.0, 1.2), // weapon tip
            ],
            weights: vec![
                w(&[("spine_02.x", 1.0)]),
                w(&[("hand.l", 0.5), ("thigh_stretch.l", 0.5)]),
                w(&[("hand.l", 0.4), ("head.x", 0.6)]),
            ],
        };
        let n = detect_and_rigidify_prop(
            &mut mesh,
            Vec3::new(0.32, 0.0, 0.85),
            (0.0, 0.0),
            0.08,
            0.60,
            0.25,
            "cc_weapon_l",
        );
        assert_eq!(n, 2);
        assert_eq!(mesh.weights[0][0].0, "spine_02.x");
        assert_eq!(mesh.weights[1], vec![("cc_weapon_l".to_string(), 1.0)]);
        assert_eq!(mesh.weights[2], vec![("cc_weapon_l".to_string(), 1.0)]);
    }
}
