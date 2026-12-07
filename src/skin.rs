// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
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
    w.retain(|(_, v)| v.is_finite() && *v > 0.0);
    let total: f64 = w.iter().map(|(_, v)| f64::from(*v)).sum();
    if total > 0.0 {
        for (_, v) in w.iter_mut() {
            *v = (f64::from(*v) / total) as f32;
        }
    }
}

// Keep combined weights wide until normalization to avoid overflow and distorted proportions.
fn normalized_weights(w: Vec<(String, f64)>) -> VertexWeights {
    let total: f64 = w.iter().map(|(_, v)| *v).sum();
    w.into_iter()
        .map(|(n, v)| (n, (v / total) as f32))
        .collect()
}

fn merge_duplicates(w: &VertexWeights) -> Vec<(String, f64)> {
    let mut map: HashMap<&str, f64> = HashMap::new();
    let mut order: Vec<&str> = Vec::new();
    for (name, value) in w {
        if !value.is_finite() || *value <= 0.0 {
            continue;
        }
        if !map.contains_key(name.as_str()) {
            order.push(name.as_str());
        }
        *map.entry(name.as_str()).or_insert(0.0) += f64::from(*value);
    }
    order.into_iter().map(|n| (n.to_string(), map[n])).collect()
}

/// Remove negligible influences and renormalize.
pub fn clean(w: &VertexWeights, threshold: f32) -> VertexWeights {
    let merged = merge_duplicates(w);
    let best = merged.iter().max_by(|a, b| a.1.total_cmp(&b.1));
    let out: Vec<_> = merged
        .iter()
        .filter(|(_, v)| *v >= f64::from(threshold))
        .cloned()
        .collect();
    if out.is_empty() {
        // Only valid, combined influences are eligible for fallback.
        return best
            .map(|(n, _)| vec![(n.clone(), 1.0)])
            .unwrap_or_default();
    }
    normalized_weights(out)
}

/// Keep at most `max_influences` strongest groups, renormalized.
/// Engines (Unity/UE/Godot/DuMalEngine/lampiao) require max 4.
pub fn limit_total(w: &VertexWeights, max_influences: usize) -> VertexWeights {
    let mut merged = merge_duplicates(w);
    merged.retain(|(_, v)| *v > 0.0);
    merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    merged.truncate(max_influences.max(1));
    normalized_weights(merged)
}

/// Normalize so influences sum to 1 (zero-weight vertices stay untouched).
pub fn normalize(w: &VertexWeights) -> VertexWeights {
    let mut out = merge_duplicates(w);
    out.retain(|(_, v)| *v > 0.0);
    normalized_weights(out)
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
    let strength = f64::from(strength.clamp(0.0, 1.0));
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
    normalized_weights(out)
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
        let mut kept: Vec<(String, f64)> = merged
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
        normalized_weights(kept)
    } else {
        normalized_weights(merged)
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

/// A nondegenerate bone segment used by the independent surface binder.
#[derive(Debug, Clone)]
pub struct GeodesicBone {
    pub name: String,
    pub head: Vec3,
    pub tail: Vec3,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GeodesicBinding {
    pub weights: Vec<VertexWeights>,
    pub unweighted_vertices: Vec<usize>,
    pub warnings: Vec<String>,
}

fn wide(p: Vec3) -> [f64; 3] {
    [p.x as f64, p.y as f64, p.z as f64]
}

fn segment_distance(p: Vec3, bone: &GeodesicBone) -> f64 {
    let p = wide(p);
    let h = wide(bone.head);
    let t = wide(bone.tail);
    let d = [t[0] - h[0], t[1] - h[1], t[2] - h[2]];
    let length2: f64 = d.iter().map(|v| v * v).sum();
    let u = ((0..3).map(|i| (p[i] - h[i]) * d[i]).sum::<f64>() / length2).clamp(0.0, 1.0);
    (0..3)
        .map(|i| (p[i] - h[i] - u * d[i]).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[derive(Clone, Copy, PartialEq)]
struct GeodesicVisit(f64, usize);
impl Eq for GeodesicVisit {}
impl PartialOrd for GeodesicVisit {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for GeodesicVisit {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .0
            .total_cmp(&self.0)
            .then_with(|| other.1.cmp(&self.1))
    }
}

/// Surface-edge binding with nearest-vertex seeds, deterministic top-K weights, and no cross-component fallback.
pub fn bind_geodesic(
    positions: &[Vec3],
    edges: &[[usize; 2]],
    bones: &[GeodesicBone],
    max_influences: usize,
    falloff: f64,
) -> Result<GeodesicBinding, String> {
    use std::collections::{BinaryHeap, HashSet};
    if !(1..=32).contains(&max_influences) {
        return Err("max_influences must be an integer in 1..32".into());
    }
    if !falloff.is_finite() || falloff <= 0.0 {
        return Err("falloff must be positive and finite".into());
    }
    for (i, &p) in positions.iter().enumerate() {
        if !wide(p).iter().all(|v| v.is_finite()) {
            return Err(format!("positions[{i}] must be finite"));
        }
    }
    let mut names = HashSet::new();
    for (i, b) in bones.iter().enumerate() {
        if b.name.trim().is_empty() || !names.insert(b.name.as_str()) {
            return Err(format!("bones[{i}].name must be nonempty and unique"));
        }
        if !wide(b.head)
            .iter()
            .chain(wide(b.tail).iter())
            .all(|v| v.is_finite())
            || wide(b.head) == wide(b.tail)
        {
            return Err(format!(
                "bones[{i}] requires finite head/tail and positive length"
            ));
        }
    }
    let mut graph = vec![Vec::new(); positions.len()];
    for (i, &[a, b]) in edges.iter().enumerate() {
        if a >= positions.len() || b >= positions.len() {
            return Err(format!("edges[{i}] vertex index out of range"));
        }
        let pa = wide(positions[a]);
        let pb = wide(positions[b]);
        let cost = (0..3).map(|j| (pa[j] - pb[j]).powi(2)).sum::<f64>().sqrt();
        graph[a].push((b, cost));
        graph[b].push((a, cost));
    }
    let mut nearest: Vec<Vec<(usize, f64)>> = vec![Vec::new(); positions.len()];
    for (bone_index, bone) in bones.iter().enumerate() {
        let mut distances = vec![f64::INFINITY; positions.len()];
        let mut seed_distance = f64::INFINITY;
        let mut seeds = Vec::new();
        for (i, &p) in positions.iter().enumerate() {
            let d = segment_distance(p, bone);
            if d < seed_distance {
                seed_distance = d;
                seeds.clear();
            }
            if d == seed_distance {
                seeds.push(i);
            }
        }
        let mut queue = BinaryHeap::new();
        for i in seeds {
            distances[i] = seed_distance;
            queue.push(GeodesicVisit(seed_distance, i));
        }
        while let Some(GeodesicVisit(distance, vertex)) = queue.pop() {
            if distance != distances[vertex] {
                continue;
            }
            for &(next, cost) in &graph[vertex] {
                let candidate = distance + cost;
                if candidate < distances[next] {
                    distances[next] = candidate;
                    queue.push(GeodesicVisit(candidate, next));
                }
            }
        }
        for (i, distance) in distances.into_iter().enumerate() {
            if distance.is_finite() {
                let top = &mut nearest[i];
                top.push((bone_index, distance));
                top.sort_by(|a, b| {
                    a.1.total_cmp(&b.1)
                        .then_with(|| bones[a.0].name.cmp(&bones[b.0].name))
                });
                top.truncate(max_influences);
            }
        }
    }
    let mut result = GeodesicBinding {
        weights: Vec::with_capacity(positions.len()),
        unweighted_vertices: Vec::new(),
        warnings: Vec::new(),
    };
    for (i, top) in nearest.into_iter().enumerate() {
        let Some(&(_, minimum)) = top.first() else {
            result.unweighted_vertices.push(i);
            result.weights.push(Vec::new());
            continue;
        };
        // Relative log weights avoid overflow and preserve scale invariance.
        let raw = top
            .into_iter()
            .filter_map(|(b, d)| {
                let weight = if minimum == 0.0 {
                    if d == 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    (-falloff * (d / minimum).ln()).exp()
                };
                (weight > 0.0).then(|| (bones[b].name.clone(), weight))
            })
            .collect();
        let mut weights = normalized_weights(raw);
        weights.retain(|(_, weight)| *weight > 0.0);
        result.weights.push(weights);
    }
    if !result.unweighted_vertices.is_empty() {
        result.warnings.push(format!(
            "{} vertices belong to components without any bone seed; weights left empty (no cross-component fallback)",
            result.unweighted_vertices.len()
        ));
    }
    Ok(result)
}

/// JSON adapter. Coordinates must be representable as finite Vec3 (f32) values.
pub fn bind_geodesic_json(args: &crate::json::Json) -> Result<crate::json::Json, String> {
    use crate::json::Json;
    fn array<'a>(value: Option<&'a Json>, label: &str) -> Result<&'a Vec<Json>, String> {
        value
            .and_then(Json::as_arr)
            .ok_or_else(|| format!("{label} must be an array"))
    }
    fn vector(value: Option<&Json>, label: &str) -> Result<Vec3, String> {
        let a = array(value, label)?;
        if a.len() != 3 {
            return Err(format!("{label} must contain exactly 3 numbers"));
        }
        let mut out = [0.0f32; 3];
        for (i, v) in a.iter().enumerate() {
            let n = v
                .as_f64()
                .ok_or_else(|| format!("{label}[{i}] must be a number"))?;
            out[i] = n as f32;
            if !n.is_finite() || !out[i].is_finite() || (n != 0.0 && out[i] == 0.0) {
                return Err(format!(
                    "{label}[{i}] must be finite and representable as f32"
                ));
            }
        }
        Ok(Vec3::new(out[0], out[1], out[2]))
    }
    if args.as_obj().is_none() {
        return Err("binding arguments must be an object".into());
    }
    let positions = array(args.get("positions"), "positions")?
        .iter()
        .enumerate()
        .map(|(i, p)| vector(Some(p), &format!("positions[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    let mut edges = Vec::new();
    for (i, edge) in array(args.get("edges"), "edges")?.iter().enumerate() {
        let pair = array(Some(edge), &format!("edges[{i}]"))?;
        if pair.len() != 2 {
            return Err(format!("edges[{i}] must contain exactly 2 indices"));
        }
        let mut indices = [0; 2];
        for j in 0..2 {
            let n = pair[j]
                .as_f64()
                .ok_or_else(|| format!("edges[{i}][{j}] must be an integer"))?;
            if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n >= positions.len() as f64 {
                return Err(format!(
                    "edges[{i}][{j}] must be an integer vertex index in range"
                ));
            }
            indices[j] = n as usize;
        }
        edges.push(indices);
    }
    let mut bones = Vec::new();
    for (i, b) in array(args.get("bones"), "bones")?.iter().enumerate() {
        bones.push(GeodesicBone {
            name: b
                .get("name")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("bones[{i}].name must be a string"))?
                .into(),
            head: vector(b.get("head"), &format!("bones[{i}].head"))?,
            tail: vector(b.get("tail"), &format!("bones[{i}].tail"))?,
        });
    }
    let k = match args.get("max_influences") {
        None => 4,
        Some(Json::Num(n)) if n.is_finite() && n.fract() == 0.0 && (1.0..=32.0).contains(n) => {
            *n as usize
        }
        _ => return Err("max_influences must be an integer in 1..32".into()),
    };
    let falloff = match args.get("falloff") {
        None => 2.0,
        Some(Json::Num(n)) => *n,
        _ => return Err("falloff must be a positive finite number".into()),
    };
    let result = bind_geodesic(&positions, &edges, &bones, k, falloff)?;
    Ok(Json::obj(vec![
        ("method".into(), Json::s("surface_geodesic")),
        ("vertex_count".into(), Json::num(positions.len() as f64)),
        (
            "weights".into(),
            Json::Arr(
                result
                    .weights
                    .into_iter()
                    .map(|w| {
                        Json::Arr(
                            w.into_iter()
                                .map(|(name, value)| {
                                    Json::Arr(vec![Json::Str(name), Json::num(value as f64)])
                                })
                                .collect(),
                        )
                    })
                    .collect(),
            ),
        ),
        (
            "unweighted_vertices".into(),
            Json::Arr(
                result
                    .unweighted_vertices
                    .into_iter()
                    .map(|i| Json::num(i as f64))
                    .collect(),
            ),
        ),
        (
            "warnings".into(),
            Json::Arr(result.warnings.into_iter().map(Json::Str).collect()),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bone(name: &str, x: f32, y: f32) -> GeodesicBone {
        GeodesicBone {
            name: name.into(),
            head: Vec3::new(x, y, 0.0),
            tail: Vec3::new(x, y, 1.0),
        }
    }

    #[test]
    fn geodesic_follows_folded_u_not_euclidean_shortcut() {
        let p = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::new(1.0, 10.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        ];
        let edges = [[0, 1], [1, 2], [2, 3], [3, 4]];
        let bones = [bone("left", 0.0, 0.0), bone("right", 1.0, 0.0)];
        // At vertex 3: Euclidean distance to left is sqrt(2), path is 20.
        assert!((segment_distance(p[3], &bones[0]) - 2f64.sqrt()).abs() < 1e-12);
        let result = bind_geodesic(&p, &edges, &bones, 4, 2.0).unwrap();
        assert_weights(
            &result.weights[3],
            &[("right", 400.0 / 401.0), ("left", 1.0 / 401.0)],
        );
        assert_weights(&result.weights[0], &[("left", 1.0)]);
        assert!(result.unweighted_vertices.is_empty());
    }

    #[test]
    fn geodesic_scale_invariance_top_k_and_normalization() {
        let p = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0)];
        let bones = [
            bone("a", -1.0, 0.0),
            bone("b", 3.0, 0.0),
            bone("c", 6.0, 0.0),
        ];
        let reference = bind_geodesic(&p, &[[0, 1]], &bones, 2, 2.0).unwrap();
        assert_weights(&reference.weights[0], &[("a", 0.9), ("b", 0.1)]);
        for scale in [1e-15, 0.25, 1000.0, 1e15] {
            let positions: Vec<_> = p.iter().map(|p| *p * scale).collect();
            let scaled: Vec<_> = bones
                .iter()
                .map(|b| GeodesicBone {
                    name: b.name.clone(),
                    head: b.head * scale,
                    tail: b.tail * scale,
                })
                .collect();
            let result = bind_geodesic(&positions, &[[0, 1]], &scaled, 2, 2.0).unwrap();
            for (actual, expected) in result.weights.iter().zip(&reference.weights) {
                assert_eq!(actual.len(), 2);
                assert!((sum_weights(actual) - 1.0).abs() < 1e-6);
                for (a, b) in actual.iter().zip(expected) {
                    assert_eq!(a.0, b.0);
                    assert!((a.1 - b.1).abs() < 1e-6);
                }
            }
        }
        let extreme = bind_geodesic(&p, &[[0, 1]], &bones, 32, f64::MAX).unwrap();
        assert_weights(&extreme.weights[0], &[("a", 1.0)]);
        assert_weights(&extreme.weights[1], &[("b", 1.0)]);
    }

    #[test]
    fn geodesic_disconnected_isolated_and_empty_inputs() {
        let p = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(11.0, 0.0, 0.0),
            Vec3::new(20.0, 0.0, 0.0),
        ];
        let edges = [[0, 1], [2, 3]];
        let result = bind_geodesic(&p, &edges, &[bone("a", 0.0, 0.0)], 4, 2.0).unwrap();
        assert_eq!(result.unweighted_vertices, vec![2, 3, 4]);
        assert_eq!(result.warnings.len(), 1);
        assert!(result.warnings[0].contains("without any bone seed"));
        for i in [2, 3, 4] {
            assert!(result.weights[i].is_empty());
        }
        let seeded = bind_geodesic(
            &p,
            &edges,
            &[bone("a", 0.0, 0.0), bone("b", 20.0, 0.0)],
            4,
            2.0,
        )
        .unwrap();
        assert_eq!(seeded.unweighted_vertices, vec![2, 3]);
        assert_weights(&seeded.weights[4], &[("b", 1.0)]);
        let no_bones = bind_geodesic(&p, &edges, &[], 4, 2.0).unwrap();
        assert_eq!(no_bones.unweighted_vertices, vec![0, 1, 2, 3, 4]);
        let empty = bind_geodesic(&[], &[], &[bone("a", 0.0, 0.0)], 4, 2.0).unwrap();
        assert!(empty.weights.is_empty() && empty.warnings.is_empty());
    }

    #[test]
    fn geodesic_zero_edges_tied_seeds_and_determinism() {
        let p = [Vec3::new(0.0, 0.0, 0.0); 3];
        let mut bones = vec![
            bone("z", 0.0, 0.0),
            bone("a", 0.0, 0.0),
            bone("b", 0.0, 0.0),
        ];
        let result = bind_geodesic(&p, &[[0, 1], [1, 1]], &bones, 2, 2.0).unwrap();
        // Isolated vertex 2 is also an exactly nearest seed.
        for weights in &result.weights {
            assert_weights(weights, &[("a", 0.5), ("b", 0.5)]);
        }
        bones.reverse();
        assert_eq!(
            result,
            bind_geodesic(&p, &[[1, 1], [1, 0], [1, 0]], &bones, 2, 2.0).unwrap()
        );
        let tied = [Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)];
        let result = bind_geodesic(&tied, &[], &[bone("a", 0.0, 0.0)], 4, 2.0).unwrap();
        assert!(result.unweighted_vertices.is_empty());
        for weights in &result.weights {
            assert_weights(weights, &[("a", 1.0)]);
        }
    }

    #[test]
    fn geodesic_rejects_invalid_typed_inputs() {
        let p = [Vec3::new(0.0, 0.0, 0.0)];
        let valid = bone("a", 0.0, 0.0);
        for k in [0, 33, usize::MAX] {
            assert!(bind_geodesic(&p, &[], std::slice::from_ref(&valid), k, 2.0).is_err());
        }
        for falloff in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(bind_geodesic(&p, &[], std::slice::from_ref(&valid), 4, falloff).is_err());
        }
        assert!(bind_geodesic(&p, &[[0, 1]], &[], 4, 2.0).is_err());
        assert!(bind_geodesic(&p, &[], &[valid.clone(), valid.clone()], 4, 2.0).is_err());
        for invalid in [
            GeodesicBone {
                name: "  ".into(),
                ..valid.clone()
            },
            GeodesicBone {
                tail: valid.head,
                ..valid.clone()
            },
            GeodesicBone {
                head: Vec3::new(f32::NAN, 0.0, 0.0),
                ..valid.clone()
            },
            GeodesicBone {
                tail: Vec3::new(0.0, f32::INFINITY, 0.0),
                ..valid.clone()
            },
        ] {
            assert!(bind_geodesic(&p, &[], &[invalid], 4, 2.0).is_err());
        }
        for n in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(bind_geodesic(&[Vec3::new(n, 0.0, 0.0)], &[], &[], 4, 2.0).is_err());
        }
        // Wide arithmetic avoids f32 overflow/underflow in segment lengths.
        for scale in [f32::MAX / 4.0, f32::from_bits(1)] {
            let b = GeodesicBone {
                name: "a".into(),
                head: p[0],
                tail: Vec3::new(scale, 0.0, 0.0),
            };
            assert_weights(
                &bind_geodesic(&p, &[], &[b], 4, 2.0).unwrap().weights[0],
                &[("a", 1.0)],
            );
        }
    }

    #[test]
    fn geodesic_json_contract_and_invalid_shapes() {
        use crate::json::{parse, Json};
        let input = parse(r#"{"positions":[[0,0,0],[9,0,0]],"edges":[],"bones":[{"name":"a","head":[0,0,0],"tail":[0,0,1]}]}"#).unwrap();
        let out = bind_geodesic_json(&input).unwrap();
        assert_eq!(
            out.get("method").and_then(Json::as_str),
            Some("surface_geodesic")
        );
        assert_eq!(out.get("vertex_count"), Some(&Json::num(2.0)));
        assert_eq!(
            out.get("unweighted_vertices"),
            Some(&Json::Arr(vec![Json::num(1.0)]))
        );
        assert_eq!(
            out.get("weights").unwrap().as_arr().unwrap()[0],
            Json::Arr(vec![Json::Arr(vec![Json::s("a"), Json::num(1.0)])])
        );
        for (key, value) in [
            ("positions", "null"),
            ("positions", "[[0,0]]"),
            ("positions", "[[0,0,0,0]]"),
            ("positions", "[[0,0,\"x\"]]"),
            ("positions", "[[1e100,0,0]]"),
            ("edges", "[[0]]"),
            ("edges", "[[0,1,1]]"),
            ("edges", "[[0,0.5]]"),
            ("edges", "[[0,-1]]"),
            ("edges", "[[0,2]]"),
            ("edges", "[[0,\"1\"]]"),
            ("bones", "[null]"),
            (
                "bones",
                "[{\"name\":\"a\",\"head\":[0,0,0],\"tail\":[0,0,0]}]",
            ),
            ("max_influences", "null"),
            ("max_influences", "0"),
            ("max_influences", "33"),
            ("max_influences", "1.5"),
            ("falloff", "0"),
            ("falloff", "-2"),
            ("falloff", "\"2\""),
        ] {
            let mut args = input.clone();
            let Json::Obj(ref mut fields) = args else {
                unreachable!()
            };
            fields.retain(|(k, _)| k != key);
            fields.push((key.into(), parse(value).unwrap()));
            assert!(bind_geodesic_json(&args).is_err(), "accepted {key}={value}");
        }
        assert!(bind_geodesic_json(&Json::Null).is_err());
        for key in ["positions", "edges", "bones"] {
            let mut args = input.clone();
            let Json::Obj(ref mut fields) = args else {
                unreachable!()
            };
            fields.retain(|(k, _)| k != key);
            assert!(bind_geodesic_json(&args).is_err());
        }
    }

    fn w(pairs: &[(&str, f32)]) -> VertexWeights {
        pairs.iter().map(|(n, v)| (n.to_string(), *v)).collect()
    }

    fn assert_weights(actual: &VertexWeights, expected: &[(&str, f32)]) {
        assert_eq!(actual.len(), expected.len());
        for ((name, value), (expected_name, expected_value)) in actual.iter().zip(expected) {
            assert_eq!(name, expected_name);
            assert!(value.is_finite());
            assert!((value - expected_value).abs() < 1e-6, "{actual:?}");
        }
    }

    #[test]
    fn invalid_influences_are_removed_before_merging() {
        let invalid = w(&[
            ("a", 0.0),
            ("a", -1.0),
            ("a", f32::NAN),
            ("b", f32::INFINITY),
            ("b", f32::NEG_INFINITY),
        ]);
        assert!(normalize(&invalid).is_empty());
        assert!(clean(&invalid, 1.0).is_empty());
        assert!(limit_total(&invalid, 4).is_empty());
        assert!(limit_total_continuous(&invalid, 4).is_empty());
        assert!(rigidify(&invalid, "target", 0.0).is_empty());
        let mut input = invalid;
        input.extend(w(&[("b", 0.25), ("a", 0.25), ("a", 0.5)]));
        assert_weights(&normalize(&input), &[("b", 0.25), ("a", 0.75)]);
        assert_weights(&clean(&input, 0.0), &[("b", 0.25), ("a", 0.75)]);
        assert_weights(&limit_total(&input, 1), &[("a", 1.0)]);
        assert_weights(&limit_total_continuous(&input, 1), &[("a", 1.0)]);
        assert_weights(&rigidify(&input, "a", 0.5), &[("b", 0.125), ("a", 0.875)]);
    }

    #[test]
    fn clean_fallback_uses_combined_valid_weights() {
        let input = w(&[("a", 0.3), ("b", 0.5), ("a", 0.3), ("bad", f32::NAN)]);
        assert_weights(&clean(&input, 1.0), &[("a", 1.0)]);
        assert_weights(&clean(&input, 0.55), &[("a", 1.0)]);
        assert!(clean(&Vec::new(), 1.0).is_empty());
        let tied = w(&[("a", 0.5), ("b", 0.5)]);
        for _ in 0..10 {
            assert_weights(&clean(&tied, 2.0), &[("b", 1.0)]);
            assert_weights(&limit_total(&tied, 1), &[("a", 1.0)]);
        }
    }

    #[test]
    fn normalization_handles_subnormal_and_overflowing_totals() {
        for scale in [f32::from_bits(1), 1e-20, f32::MAX] {
            let input = w(&[("a", scale), ("b", scale), ("a", scale)]);
            let expected = &[("a", 2.0 / 3.0), ("b", 1.0 / 3.0)];
            assert_weights(&normalize(&input), expected);
            assert_weights(&clean(&input, 0.0), expected);
            assert_weights(&limit_total(&input, 2), expected);
            assert_weights(&limit_total_continuous(&input, 2), expected);
            let mut direct = w(&[("a", scale), ("b", scale)]);
            normalize_in_place(&mut direct);
            assert_weights(&direct, &[("a", 0.5), ("b", 0.5)]);
        }
    }

    #[test]
    fn large_duplicates_preserve_ranking_cutoffs_and_rigidify() {
        let input = w(&[("a", f32::MAX), ("b", f32::MAX), ("a", f32::MAX)]);
        assert_weights(&limit_total(&input, 1), &[("a", 1.0)]);
        assert_weights(&limit_total_continuous(&input, 1), &[("a", 1.0)]);
        assert_weights(
            &clean(&input, f32::MAX),
            &[("a", 2.0 / 3.0), ("b", 1.0 / 3.0)],
        );
        assert_weights(&clean(&input, f32::INFINITY), &[("a", 1.0)]);
        assert_weights(
            &rigidify(&input, "a", 0.5),
            &[("a", 2.0 / 3.0), ("b", 1.0 / 3.0)],
        );
        assert_weights(&rigidify(&input, "a", 1.0), &[("a", 1.0)]);
        assert_weights(&rigidify(&input, "target", 1.0), &[("target", 1.0)]);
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
