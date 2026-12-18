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
/// Engines (Unity/UE/Godot/lampiao) require max 4.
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

// ---------------------------------------------------------------------------
// Pure-data 2D Planar MorphRig & 2D Linear Blend Skinning (stickman / cutout)
// ---------------------------------------------------------------------------

/// Embedding plane for mapping 2D planar coordinates `(u, v)` into 3D rig/glTF space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanarPlane {
    /// `(u, 0, v)` — matches the repo's `+Z` up, `-Y` forward convention (`stickman_2d`).
    Xz,
    /// `(u, v, 0)` — standard 2D screen/canvas plane.
    Xy,
}

impl PlanarPlane {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "xz" => Ok(Self::Xz),
            "xy" => Ok(Self::Xy),
            other => Err(format!("unknown planar plane '{other}' (expected xz|xy)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Xz => "xz",
            Self::Xy => "xy",
        }
    }

    pub fn project(self, p: Vec3) -> [f32; 2] {
        match self {
            Self::Xz => [p.x, p.z],
            Self::Xy => [p.x, p.y],
        }
    }

    pub fn embed(self, p: [f32; 2]) -> Vec3 {
        match self {
            Self::Xz => Vec3::new(p[0], 0.0, p[1]),
            Self::Xy => Vec3::new(p[0], p[1], 0.0),
        }
    }
}

/// One planar bone in a [`MorphRig`].
///
/// The strict topological invariant `parent < own_index` guarantees deterministic
/// single-pass forward kinematics without recursion or sorting.
#[derive(Debug, Clone, PartialEq)]
pub struct MorphBone {
    pub name: String,
    pub rest_head: [f32; 2],
    pub rest_tail: [f32; 2],
    pub posed_head: [f32; 2],
    pub posed_tail: [f32; 2],
    pub parent: Option<usize>,
    pub weight: f32,
    pub influence_radius: f32,
}

impl MorphBone {
    pub fn rest_length(&self) -> f32 {
        let dx = self.rest_tail[0] - self.rest_head[0];
        let dy = self.rest_tail[1] - self.rest_head[1];
        dx.hypot(dy)
    }

    pub fn posed_length(&self) -> f32 {
        let dx = self.posed_tail[0] - self.posed_head[0];
        let dy = self.posed_tail[1] - self.posed_head[1];
        dx.hypot(dy)
    }
}

/// Pure-data 2D planar rig for stickman and cutout meshes with single-pass subtree
/// forward kinematics and 2D linear blend skinning (LBS).
#[derive(Debug, Clone, PartialEq)]
pub struct MorphRig {
    pub name: String,
    pub plane: PlanarPlane,
    pub bones: Vec<MorphBone>,
}

fn rot2d(v: [f32; 2], angle_rad: f32) -> [f32; 2] {
    let (s, c) = angle_rad.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
}

fn seg_dist_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f64 {
    let dx = f64::from(b[0]) - f64::from(a[0]);
    let dy = f64::from(b[1]) - f64::from(a[1]);
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-18 {
        return (f64::from(p[0]) - f64::from(a[0])).hypot(f64::from(p[1]) - f64::from(a[1]));
    }
    let t = (((f64::from(p[0]) - f64::from(a[0])) * dx + (f64::from(p[1]) - f64::from(a[1])) * dy)
        / len2)
        .clamp(0.0, 1.0);
    let qx = f64::from(a[0]) + t * dx;
    let qy = f64::from(a[1]) + t * dy;
    (f64::from(p[0]) - qx).hypot(f64::from(p[1]) - qy)
}

impl MorphRig {
    /// Build a planar `MorphRig` from a `RigDef`'s deform bones, enforcing `parent_index < bone_index`.
    pub fn from_rig_def(
        rig: &crate::rigdef::RigDef,
        plane: PlanarPlane,
        default_radius: f32,
    ) -> Result<Self, String> {
        let errs = rig.validate();
        if !errs.is_empty() {
            return Err(format!("rig invalid: {}", errs.join("; ")));
        }
        let deform = crate::skeleton::derive_deform_bones(rig);
        if deform.is_empty() {
            return Err("rig has no deform bones".into());
        }
        let idx_of: HashMap<&str, usize> = deform
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        let mut bones = Vec::with_capacity(deform.len());
        for (i, b) in deform.iter().enumerate() {
            let parent = match &b.parent {
                None => None,
                Some(pname) => {
                    let &pi = idx_of.get(pname.as_str()).ok_or_else(|| {
                        format!("bone '{}' references missing parent '{pname}'", b.name)
                    })?;
                    if pi >= i {
                        return Err(format!(
                            "topological invariant violated: bone '{}' (index {i}) has parent '{}' (index {pi} >= {i})",
                            b.name, pname
                        ));
                    }
                    Some(pi)
                }
            };
            let rest_head = plane.project(b.head);
            let rest_tail = plane.project(b.tail);
            let len = (rest_tail[0] - rest_head[0]).hypot(rest_tail[1] - rest_head[1]);
            if !len.is_finite() || len < crate::mathx::MIN_BONE_LENGTH {
                return Err(format!(
                    "bone '{}' collapses in the {} plane (length {len})",
                    b.name,
                    plane.as_str()
                ));
            }
            let influence_radius = if default_radius.is_finite() && default_radius > 0.0 {
                default_radius
            } else {
                (len * 0.65).max(0.08)
            };
            bones.push(MorphBone {
                name: b.name.clone(),
                rest_head,
                rest_tail,
                posed_head: rest_head,
                posed_tail: rest_tail,
                parent,
                weight: 1.0,
                influence_radius,
            });
        }
        let out = MorphRig {
            name: rig.name.clone(),
            plane,
            bones,
        };
        out.validate()?;
        Ok(out)
    }

    /// Validate coordinates, positive lengths/radii/weights, unique names, and `parent < own_index`.
    pub fn validate(&self) -> Result<(), String> {
        if self.bones.is_empty() {
            return Err("MorphRig requires at least one bone".into());
        }
        let mut seen = std::collections::HashSet::new();
        for (i, b) in self.bones.iter().enumerate() {
            if b.name.trim().is_empty() || !seen.insert(b.name.as_str()) {
                return Err(format!("bones[{i}].name must be nonempty and unique"));
            }
            for v in [
                b.rest_head[0],
                b.rest_head[1],
                b.rest_tail[0],
                b.rest_tail[1],
                b.posed_head[0],
                b.posed_head[1],
                b.posed_tail[0],
                b.posed_tail[1],
            ] {
                if !v.is_finite() {
                    return Err(format!("bone '{}' has non-finite coordinates", b.name));
                }
            }
            if b.rest_length() < crate::mathx::MIN_BONE_LENGTH {
                return Err(format!("bone '{}' has near-zero rest length", b.name));
            }
            if !b.weight.is_finite() || b.weight <= 0.0 {
                return Err(format!(
                    "bone '{}' weight must be positive and finite",
                    b.name
                ));
            }
            if !b.influence_radius.is_finite() || b.influence_radius <= 0.0 {
                return Err(format!(
                    "bone '{}' influence_radius must be positive and finite",
                    b.name
                ));
            }
            if let Some(p) = b.parent {
                if p >= i {
                    return Err(format!(
                        "bone '{}' (index {i}) violates topological invariant parent ({p}) < own_index ({i})",
                        b.name
                    ));
                }
            }
        }
        Ok(())
    }

    /// Reset all posed positions back to rest positions.
    pub fn reset_pose(&mut self) {
        for b in &mut self.bones {
            b.posed_head = b.rest_head;
            b.posed_tail = b.rest_tail;
        }
    }

    /// Deterministic single-pass forward kinematics from per-bone local 2D rotation deltas
    /// (radians, counter-clockwise in the plane) and an optional root translation offset.
    pub fn apply_local_rotations(
        &mut self,
        local_angles_rad: &[f32],
        root_translation: [f32; 2],
    ) -> Result<(), String> {
        self.validate()?;
        if local_angles_rad.len() != self.bones.len() {
            return Err(format!(
                "expected {} local angles, got {}",
                self.bones.len(),
                local_angles_rad.len()
            ));
        }
        if !root_translation[0].is_finite() || !root_translation[1].is_finite() {
            return Err("root_translation must be finite".into());
        }
        let mut world_angles = vec![0.0f32; self.bones.len()];
        for i in 0..self.bones.len() {
            let local = local_angles_rad[i];
            if !local.is_finite() {
                return Err(format!("local_angles[{i}] must be finite"));
            }
            let (parent_angle, posed_head) = match self.bones[i].parent {
                None => (
                    0.0,
                    [
                        self.bones[i].rest_head[0] + root_translation[0],
                        self.bones[i].rest_head[1] + root_translation[1],
                    ],
                ),
                Some(p) => {
                    let pa = world_angles[p];
                    let rel = [
                        self.bones[i].rest_head[0] - self.bones[p].rest_head[0],
                        self.bones[i].rest_head[1] - self.bones[p].rest_head[1],
                    ];
                    let r = rot2d(rel, pa);
                    (
                        pa,
                        [
                            self.bones[p].posed_head[0] + r[0],
                            self.bones[p].posed_head[1] + r[1],
                        ],
                    )
                }
            };
            let wa = parent_angle + local;
            world_angles[i] = wa;
            let rest_seg = [
                self.bones[i].rest_tail[0] - self.bones[i].rest_head[0],
                self.bones[i].rest_tail[1] - self.bones[i].rest_head[1],
            ];
            let posed_seg = rot2d(rest_seg, wa);
            self.bones[i].posed_head = posed_head;
            self.bones[i].posed_tail = [posed_head[0] + posed_seg[0], posed_head[1] + posed_seg[1]];
        }
        Ok(())
    }

    /// Deterministic single-pass subtree rotation around `bone_idx`'s current `posed_head`.
    /// Because `parent < own_index`, every descendant lies at index `> bone_idx`.
    pub fn rotate_subtree(&mut self, bone_idx: usize, delta_angle_rad: f32) -> Result<(), String> {
        self.validate()?;
        if bone_idx >= self.bones.len() {
            return Err(format!(
                "bone_idx {bone_idx} out of range (len {})",
                self.bones.len()
            ));
        }
        if !delta_angle_rad.is_finite() {
            return Err("delta_angle_rad must be finite".into());
        }
        let pivot = self.bones[bone_idx].posed_head;
        let mut in_subtree = vec![false; self.bones.len()];
        in_subtree[bone_idx] = true;
        for i in bone_idx..self.bones.len() {
            if i > bone_idx {
                if let Some(p) = self.bones[i].parent {
                    in_subtree[i] = in_subtree[p];
                }
            }
            if in_subtree[i] {
                let h = [
                    self.bones[i].posed_head[0] - pivot[0],
                    self.bones[i].posed_head[1] - pivot[1],
                ];
                let t = [
                    self.bones[i].posed_tail[0] - pivot[0],
                    self.bones[i].posed_tail[1] - pivot[1],
                ];
                let rh = rot2d(h, delta_angle_rad);
                let rt = rot2d(t, delta_angle_rad);
                self.bones[i].posed_head = [pivot[0] + rh[0], pivot[1] + rh[1]];
                self.bones[i].posed_tail = [pivot[0] + rt[0], pivot[1] + rt[1]];
            }
        }
        Ok(())
    }

    /// Compute normalized 2D linear blend skinning (LBS) weights for `vertices` using each
    /// bone's segment distance, `weight`, and `influence_radius`.
    pub fn bind_2d_lbs(
        &self,
        vertices: &[[f32; 2]],
        max_influences: usize,
    ) -> Result<Vec<VertexWeights>, String> {
        self.validate()?;
        if !(1..=4).contains(&max_influences) {
            return Err("max_influences must be in 1..=4 for 2D LBS / glTF skinning".into());
        }
        for (i, &[x, y]) in vertices.iter().enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(format!("vertices[{i}] must be finite"));
            }
        }
        let mut out = Vec::with_capacity(vertices.len());
        for &v in vertices {
            let mut scored: Vec<(usize, f64, f64)> = Vec::with_capacity(self.bones.len());
            for (bi, b) in self.bones.iter().enumerate() {
                let d = seg_dist_2d(v, b.rest_head, b.rest_tail);
                let r = f64::from(b.influence_radius).max(1e-5);
                let ratio = d / r;
                // Smooth inverse-quartic radial kernel weighted by bone weight.
                let w = f64::from(b.weight) / (1.0 + ratio * ratio).powi(2);
                scored.push((bi, w, d));
            }
            scored.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| a.2.total_cmp(&b.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            scored.truncate(max_influences);
            let raw: Vec<(String, f64)> = scored
                .into_iter()
                .filter(|(_, w, _)| *w > 0.0)
                .map(|(bi, w, _)| (self.bones[bi].name.clone(), w))
                .collect();
            let weights = if raw.is_empty() {
                vec![(self.bones[0].name.clone(), 1.0)]
            } else {
                normalized_weights(raw)
            };
            out.push(weights);
        }
        Ok(out)
    }

    /// Evaluate 2D linear blend skinning from rest vertices to posed vertices.
    pub fn deform_2d_lbs(
        &self,
        rest_vertices: &[[f32; 2]],
        weights: &[VertexWeights],
    ) -> Result<Vec<[f32; 2]>, String> {
        self.validate()?;
        if rest_vertices.len() != weights.len() {
            return Err(format!(
                "vertex count ({}) does not match weights count ({})",
                rest_vertices.len(),
                weights.len()
            ));
        }
        let idx_of: HashMap<&str, usize> = self
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        // Precompute per-bone 2D delta angle and length scale.
        let mut xforms: Vec<([f32; 2], [f32; 2], f32, f32)> = Vec::with_capacity(self.bones.len());
        for b in &self.bones {
            let rdx = b.rest_tail[0] - b.rest_head[0];
            let rdy = b.rest_tail[1] - b.rest_head[1];
            let pdx = b.posed_tail[0] - b.posed_head[0];
            let pdy = b.posed_tail[1] - b.posed_head[1];
            let rest_len = rdx.hypot(rdy).max(1e-6);
            let posed_len = pdx.hypot(pdy);
            let delta_angle = pdy.atan2(pdx) - rdy.atan2(rdx);
            let scale = posed_len / rest_len;
            xforms.push((b.rest_head, b.posed_head, delta_angle, scale));
        }

        let mut out = Vec::with_capacity(rest_vertices.len());
        for (vi, (&v, vw)) in rest_vertices.iter().zip(weights.iter()).enumerate() {
            if !v[0].is_finite() || !v[1].is_finite() {
                return Err(format!("rest_vertices[{vi}] must be finite"));
            }
            let mut acc = [0.0f64; 2];
            let mut wsum = 0.0f64;
            for (bname, w) in vw {
                if !w.is_finite() || *w <= 0.0 {
                    continue;
                }
                let &bi = idx_of
                    .get(bname.as_str())
                    .ok_or_else(|| format!("vertex {vi} references unknown bone '{bname}'"))?;
                let (rh, ph, angle, scale) = xforms[bi];
                let local = [(v[0] - rh[0]) * scale, (v[1] - rh[1]) * scale];
                let moved = rot2d(local, angle);
                let px = f64::from(ph[0] + moved[0]);
                let py = f64::from(ph[1] + moved[1]);
                let wf = f64::from(*w);
                acc[0] += wf * px;
                acc[1] += wf * py;
                wsum += wf;
            }
            if wsum > 0.0 {
                out.push([(acc[0] / wsum) as f32, (acc[1] / wsum) as f32]);
            } else {
                out.push(v);
            }
        }
        Ok(out)
    }

    pub fn to_json(&self) -> crate::json::Json {
        use crate::json::Json;
        let p2 = |p: [f32; 2]| Json::Arr(vec![Json::num(p[0] as f64), Json::num(p[1] as f64)]);
        Json::obj(vec![
            ("name".into(), Json::s(&self.name)),
            ("plane".into(), Json::s(self.plane.as_str())),
            (
                "bones".into(),
                Json::Arr(
                    self.bones
                        .iter()
                        .map(|b| {
                            Json::obj(vec![
                                ("name".into(), Json::s(&b.name)),
                                ("rest_head".into(), p2(b.rest_head)),
                                ("rest_tail".into(), p2(b.rest_tail)),
                                ("posed_head".into(), p2(b.posed_head)),
                                ("posed_tail".into(), p2(b.posed_tail)),
                                (
                                    "parent".into(),
                                    b.parent.map_or(Json::Null, |p| Json::num(p as f64)),
                                ),
                                ("weight".into(), Json::num(b.weight as f64)),
                                (
                                    "influence_radius".into(),
                                    Json::num(b.influence_radius as f64),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }

    pub fn from_json(v: &crate::json::Json) -> Result<Self, String> {
        use crate::json::Json;
        fn parse_p2(val: Option<&Json>, label: &str) -> Result<[f32; 2], String> {
            let a = val
                .and_then(Json::as_arr)
                .filter(|a| a.len() == 2)
                .ok_or_else(|| format!("{label} must be [x, y]"))?;
            let x = a[0]
                .as_f64()
                .ok_or_else(|| format!("{label}[0] must be a number"))? as f32;
            let y = a[1]
                .as_f64()
                .ok_or_else(|| format!("{label}[1] must be a number"))? as f32;
            if !x.is_finite() || !y.is_finite() {
                return Err(format!("{label} must be finite"));
            }
            Ok([x, y])
        }
        let name = v
            .get("name")
            .and_then(Json::as_str)
            .unwrap_or("morph_rig")
            .to_string();
        let plane = match v.get("plane").and_then(Json::as_str) {
            None => PlanarPlane::Xz,
            Some(s) => PlanarPlane::parse(s)?,
        };
        let arr = v
            .get("bones")
            .and_then(Json::as_arr)
            .ok_or("morph rig requires a 'bones' array")?;
        let mut bones = Vec::with_capacity(arr.len());
        for (i, b) in arr.iter().enumerate() {
            let bname = b
                .get("name")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("bones[{i}].name must be a string"))?
                .to_string();
            let rest_head = parse_p2(b.get("rest_head"), &format!("bones[{i}].rest_head"))?;
            let rest_tail = parse_p2(b.get("rest_tail"), &format!("bones[{i}].rest_tail"))?;
            let posed_head = match b.get("posed_head") {
                None => rest_head,
                Some(p) => parse_p2(Some(p), &format!("bones[{i}].posed_head"))?,
            };
            let posed_tail = match b.get("posed_tail") {
                None => rest_tail,
                Some(p) => parse_p2(Some(p), &format!("bones[{i}].posed_tail"))?,
            };
            let parent = match b.get("parent") {
                None | Some(Json::Null) => None,
                Some(Json::Num(n)) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 => {
                    Some(*n as usize)
                }
                _ => {
                    return Err(format!(
                        "bones[{i}].parent must be a non-negative integer or null"
                    ))
                }
            };
            let weight = b.get("weight").and_then(Json::as_f64).unwrap_or(1.0) as f32;
            let len = (rest_tail[0] - rest_head[0]).hypot(rest_tail[1] - rest_head[1]);
            let influence_radius = b
                .get("influence_radius")
                .and_then(Json::as_f64)
                .map(|r| r as f32)
                .unwrap_or_else(|| (len * 0.65).max(0.08));
            bones.push(MorphBone {
                name: bname,
                rest_head,
                rest_tail,
                posed_head,
                posed_tail,
                parent,
                weight,
                influence_radius,
            });
        }
        let rig = MorphRig { name, plane, bones };
        rig.validate()?;
        Ok(rig)
    }
}

// ---------------------------------------------------------------------------
// Voxel-Grid Geodesic Skinning & Visibility-Gated Volumetric Geodesic
// ---------------------------------------------------------------------------

/// Distance-to-weight falloff kernel for voxel and volumetric geodesic skinning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoxelFalloff {
    /// Inverse power of squared distance: `1 / (d^2 + eps)^alpha`.
    Square,
    /// Exponential decay: `exp(-alpha * d)`.
    Exp,
}

impl VoxelFalloff {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "square" => Ok(Self::Square),
            "exp" => Ok(Self::Exp),
            other => Err(format!(
                "unknown falloff mode '{other}' (expected square|exp)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Square => "square",
            Self::Exp => "exp",
        }
    }
}

/// Configuration for [`bind_voxel_geodesic`].
#[derive(Debug, Clone, PartialEq)]
pub struct VoxelGeodesicConfig {
    pub resolution: usize,
    pub max_influences: usize,
    pub falloff: VoxelFalloff,
    pub alpha: f64,
    pub clean_threshold: f32,
    /// Distance threshold (meters) to bridge disconnected mesh shells (clothes, armor, buttons)
    /// to the nearest connected interior component.
    pub link_dis: f64,
}

impl Default for VoxelGeodesicConfig {
    fn default() -> Self {
        Self {
            resolution: 48,
            max_influences: 4,
            falloff: VoxelFalloff::Square,
            alpha: 2.0,
            clean_threshold: 0.01,
            link_dis: 0.05,
        }
    }
}

/// Configuration for [`bind_volumetric_geodesic`].
#[derive(Debug, Clone, PartialEq)]
pub struct VolumetricGeodesicConfig {
    /// Maximum gap in meters to an entirely occluded shell. Zero disables linking.
    pub link_dis: f64,
    pub max_influences: usize,
    pub falloff: VoxelFalloff,
    pub alpha: f64,
    pub clean_threshold: f32,
}

impl Default for VolumetricGeodesicConfig {
    fn default() -> Self {
        Self {
            link_dis: 0.05,
            max_influences: 4,
            falloff: VoxelFalloff::Square,
            alpha: 2.0,
            clean_threshold: 0.01,
        }
    }
}

fn validate_geodesic_bones(bones: &[GeodesicBone]) -> Result<(), String> {
    if bones.is_empty() {
        return Err("binding requires at least one bone".into());
    }
    let mut names = std::collections::HashSet::new();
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
    Ok(())
}

fn distances_to_vertex_weights(
    dists: &[f64],
    bones: &[GeodesicBone],
    falloff: VoxelFalloff,
    alpha: f64,
    clean_threshold: f32,
    max_influences: usize,
) -> Option<VertexWeights> {
    const EPS: f64 = 1e-8;
    let mut finite: Vec<(usize, f64)> = dists
        .iter()
        .enumerate()
        .filter_map(|(bi, &d)| (d.is_finite() && d >= 0.0).then_some((bi, d)))
        .collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_by(|a, b| {
        a.1.total_cmp(&b.1)
            .then_with(|| bones[a.0].name.cmp(&bones[b.0].name))
    });
    let min_d = finite[0].1;
    let raw: Vec<(String, f64)> = finite
        .into_iter()
        .filter_map(|(bi, d)| {
            let w = match falloff {
                VoxelFalloff::Square => (d * d + EPS).powf(-alpha),
                VoxelFalloff::Exp => (-alpha * (d - min_d)).exp(),
            };
            (w.is_finite() && w > 0.0).then(|| (bones[bi].name.clone(), w))
        })
        .collect();
    if raw.is_empty() {
        return None;
    }
    let norm = normalized_weights(raw);
    let cleaned = clean(&norm, clean_threshold);
    let limited = limit_total_continuous(&cleaned, max_influences);
    Some(normalize(&limited))
}

fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let len2 = ab.length_squared();
    let t = if len2 <= 0.0 {
        0.0
    } else {
        ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
    };
    a + ab * t
}

/// Interior voxel-grid geodesic skinning (26-neighbor Dijkstra restricted to solid voxels).
///
/// Weights propagate strictly inside the solid volume so adjacent limbs separated by empty
/// air never bleed across gaps. Disconnected shells (clothes, armor, buttons) within
/// `cfg.link_dis` inherit smooth bridged weights from the nearest reachable interior shell.
pub fn bind_voxel_geodesic(
    positions: &[Vec3],
    triangles: &[[usize; 3]],
    bones: &[GeodesicBone],
    cfg: &VoxelGeodesicConfig,
) -> Result<GeodesicBinding, String> {
    use std::collections::BinaryHeap;
    if !(1..=32).contains(&cfg.max_influences) {
        return Err("max_influences must be in 1..=32".into());
    }
    if !cfg.alpha.is_finite() || cfg.alpha <= 0.0 {
        return Err("alpha must be positive and finite".into());
    }
    if !cfg.link_dis.is_finite() || cfg.link_dis < 0.0 {
        return Err("link_dis must be non-negative and finite".into());
    }
    if !cfg.clean_threshold.is_finite() || cfg.clean_threshold < 0.0 {
        return Err("clean_threshold must be non-negative and finite".into());
    }
    validate_geodesic_bones(bones)?;

    let grid = crate::skin_metrics::voxelize_solid(positions, triangles, cfg.resolution)?;
    let total_cells = grid.solid.len();
    let cell_f64 = f64::from(grid.cell);

    // Precompute 26-neighbor offsets and Euclidean step costs.
    let mut offsets: Vec<(isize, isize, isize, f64)> = Vec::with_capacity(26);
    for dz in -1isize..=1 {
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                let step = ((dx * dx + dy * dy + dz * dz) as f64).sqrt() * cell_f64;
                offsets.push((dx, dy, dz, step));
            }
        }
    }

    // Map each mesh vertex to its solid voxel index (checking its cell and 26-neighborhood).
    let mut vert_cell: Vec<Option<usize>> = Vec::with_capacity(positions.len());
    for &p in positions {
        let found = grid.cell_of(p).and_then(|[cx, cy, cz]| {
            let idx = grid.index(cx, cy, cz);
            if grid.solid[idx] {
                return Some(idx);
            }
            let mut best: Option<(usize, f32)> = None;
            for &(dx, dy, dz, _) in &offsets {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                let nz = cz as isize + dz;
                if nx < 0
                    || ny < 0
                    || nz < 0
                    || nx as usize >= grid.dims[0]
                    || ny as usize >= grid.dims[1]
                    || nz as usize >= grid.dims[2]
                {
                    continue;
                }
                let nidx = grid.index(nx as usize, ny as usize, nz as usize);
                if grid.solid[nidx] {
                    let d2 = (grid.cell_center(nx as usize, ny as usize, nz as usize) - p)
                        .length_squared();
                    if best.is_none_or(|(_, bd)| d2 < bd) {
                        best = Some((nidx, d2));
                    }
                }
            }
            best.map(|(i, _)| i)
        });
        vert_cell.push(found);
    }

    let mut vert_dists: Vec<Vec<f64>> = vec![vec![f64::INFINITY; bones.len()]; positions.len()];
    let mut warnings: Vec<String> = Vec::new();

    for (bi, bone) in bones.iter().enumerate() {
        let mut dist = vec![f64::INFINITY; total_cells];
        let mut heap = BinaryHeap::new();

        // Seed every solid voxel intersected by the bone segment.
        let seg_len = (bone.tail - bone.head).length();
        let steps = ((seg_len / (grid.cell * 0.4)).ceil() as usize).clamp(1, 2048);
        let mut seeded = false;
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let p = bone.head.lerp(bone.tail, t);
            if let Some([cx, cy, cz]) = grid.cell_of(p) {
                let idx = grid.index(cx, cy, cz);
                if grid.solid[idx] && dist[idx] > 0.0 {
                    dist[idx] = 0.0;
                    heap.push(GeodesicVisit(0.0, idx));
                    seeded = true;
                }
            }
        }
        // Fallback: if a bone sits completely outside the solid grid, seed its nearest solid cell.
        if !seeded {
            let mid = bone.head.lerp(bone.tail, 0.5);
            if let Some(([cx, cy, cz], _, d0)) = grid.nearest_solid_cell(mid) {
                let idx = grid.index(cx, cy, cz);
                let d0 = f64::from(d0);
                dist[idx] = d0;
                heap.push(GeodesicVisit(d0, idx));
                warnings.push(format!(
                    "bone '{}' fell outside the solid mesh; seeded at nearest solid voxel ({d0:.4} m)",
                    bone.name
                ));
            }
        }

        // 26-neighbor interior-only Dijkstra.
        while let Some(GeodesicVisit(d, idx)) = heap.pop() {
            if d > dist[idx] {
                continue;
            }
            let [x, y, z] = grid.coords_of(idx);
            for &(dx, dy, dz, step) in &offsets {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                let nz = z as isize + dz;
                if nx < 0
                    || ny < 0
                    || nz < 0
                    || nx as usize >= grid.dims[0]
                    || ny as usize >= grid.dims[1]
                    || nz as usize >= grid.dims[2]
                {
                    continue;
                }
                let nidx = grid.index(nx as usize, ny as usize, nz as usize);
                if !grid.solid[nidx] {
                    continue;
                }
                let nd = d + step;
                if nd < dist[nidx] {
                    dist[nidx] = nd;
                    heap.push(GeodesicVisit(nd, nidx));
                }
            }
        }

        for (vi, cell_opt) in vert_cell.iter().enumerate() {
            if let Some(cidx) = cell_opt {
                let vd = dist[*cidx];
                if vd.is_finite() {
                    let [cx, cy, cz] = grid.coords_of(*cidx);
                    let sub = f64::from((positions[vi] - grid.cell_center(cx, cy, cz)).length());
                    vert_dists[vi][bi] = vd + sub;
                }
            }
        }
    }

    // Bridge disconnected shells (clothes, armor, buttons) within `cfg.link_dis`.
    if cfg.link_dis > 0.0 {
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); positions.len()];
        for &[a, b, c] in triangles {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let len = f64::from((positions[u] - positions[v]).length());
                adj[u].push((v, len));
                adj[v].push((u, len));
            }
        }
        bridge_shells(positions, &adj, &mut vert_dists, cfg.link_dis);
    }

    let mut weights = Vec::with_capacity(positions.len());
    let mut unweighted_vertices = Vec::new();
    for (vi, dists) in vert_dists.iter().enumerate() {
        match distances_to_vertex_weights(
            dists,
            bones,
            cfg.falloff,
            cfg.alpha,
            cfg.clean_threshold,
            cfg.max_influences,
        ) {
            Some(vw) => weights.push(vw),
            None => {
                unweighted_vertices.push(vi);
                weights.push(Vec::new());
            }
        }
    }
    if !unweighted_vertices.is_empty() {
        warnings.push(format!(
            "{} vertices belong to disconnected components beyond link_dis={:.4} m",
            unweighted_vertices.len(),
            cfg.link_dis
        ));
    }

    Ok(GeodesicBinding {
        weights,
        unweighted_vertices,
        warnings,
    })
}

/// Borrow distances only from the initially reached surface. A new shell cannot
/// seed another across a second gap. Propagation follows its triangle edges.
fn bridge_shells(
    positions: &[Vec3],
    adj: &[Vec<(usize, f64)>],
    vert_dists: &mut [Vec<f64>],
    link_dis: f64,
) {
    use std::collections::BinaryHeap;
    let reached: Vec<usize> = (0..positions.len())
        .filter(|&i| vert_dists[i].iter().any(|d| d.is_finite()))
        .collect();
    let unreached: Vec<usize> = (0..positions.len())
        .filter(|&i| vert_dists[i].iter().all(|d| !d.is_finite()))
        .collect();
    if !reached.is_empty() && !unreached.is_empty() {
        // A radius query needs at most 27 buckets. Keep the original vertex
        // index as a tie breaker so hash iteration cannot change the binding.
        let cell = |p: Vec3| wide(p).map(|x| (x / link_dis).floor() as i64);
        let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        for &r in &reached {
            grid.entry(cell(positions[r])).or_default().push(r);
        }
        let mut bridged_seeds: Vec<usize> = Vec::new();
        for &u in &unreached {
            let mut best: Option<(usize, f64)> = None;
            let [x, y, z] = cell(positions[u]);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let key = [
                            x.saturating_add(dx),
                            y.saturating_add(dy),
                            z.saturating_add(dz),
                        ];
                        let Some(bucket) = grid.get(&key) else {
                            continue;
                        };
                        for &r in bucket {
                            let d = f64::from((positions[u] - positions[r]).length());
                            if d <= link_dis && best.is_none_or(|(v, bd)| (d, r) < (bd, v)) {
                                best = Some((r, d));
                            }
                        }
                    }
                }
            }
            if let Some((r, d_link)) = best {
                let src = vert_dists[r].clone();
                for (dst, d_src) in vert_dists[u].iter_mut().zip(src) {
                    if d_src.is_finite() {
                        *dst = d_src + d_link;
                    }
                }
                bridged_seeds.push(u);
            }
        }
        // Propagate bridged distances across the remaining vertices of the disconnected shell.
        if !bridged_seeds.is_empty() {
            for bi in 0..vert_dists[0].len() {
                let mut heap = BinaryHeap::new();
                for &s in &bridged_seeds {
                    if vert_dists[s][bi].is_finite() {
                        heap.push(GeodesicVisit(vert_dists[s][bi], s));
                    }
                }
                while let Some(GeodesicVisit(d, u)) = heap.pop() {
                    if d > vert_dists[u][bi] {
                        continue;
                    }
                    for &(v, elen) in &adj[u] {
                        let nd = d + elen;
                        if nd < vert_dists[v][bi] {
                            vert_dists[v][bi] = nd;
                            heap.push(GeodesicVisit(nd, v));
                        }
                    }
                }
            }
        }
    }
}

/// Visibility-gated volumetric geodesic skinning (clean-room ray-visibility + surface Dijkstra).
///
/// For each bone segment, casts a visibility ray via [`crate::surface::Bvh::ray_filtered`]
/// (backed by [`crate::surface::ray_triangle`]) from the closest point on the bone to each vertex.
/// Directly visible vertices receive their interior Euclidean distance; occluded vertices receive
/// shortest surface geodesic distance from the bone's visible set plus their interior distance.
pub fn bind_volumetric_geodesic(
    positions: &[Vec3],
    triangles: &[[usize; 3]],
    bones: &[GeodesicBone],
    cfg: &VolumetricGeodesicConfig,
) -> Result<GeodesicBinding, String> {
    use std::collections::BinaryHeap;
    if !(1..=32).contains(&cfg.max_influences) {
        return Err("max_influences must be in 1..=32".into());
    }
    if !cfg.alpha.is_finite() || cfg.alpha <= 0.0 {
        return Err("alpha must be positive and finite".into());
    }
    if !cfg.clean_threshold.is_finite() || cfg.clean_threshold < 0.0 {
        return Err("clean_threshold must be non-negative and finite".into());
    }
    if positions.is_empty() || triangles.is_empty() {
        return Err("volumetric geodesic binding requires a non-empty triangle mesh".into());
    }
    if !cfg.link_dis.is_finite() || cfg.link_dis < 0.0 {
        return Err("link_dis must be non-negative and finite".into());
    }
    validate_geodesic_bones(bones)?;

    let mesh = crate::surface::TriMesh::new(positions.to_vec(), triangles.to_vec())?;
    let bvh = crate::surface::Bvh::build(&mesh);
    let extent = mesh.extent().max(1e-4);
    let ray_eps = (extent * 1e-4).max(1e-6);

    // Surface edge graph for occluded vertices.
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); positions.len()];
    for &[a, b, c] in triangles {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u != v {
                let len = f64::from((positions[u] - positions[v]).length());
                adj[u].push((v, len));
                adj[v].push((u, len));
            }
        }
    }

    let mut vert_dists: Vec<Vec<f64>> = vec![vec![f64::INFINITY; bones.len()]; positions.len()];
    let mut warnings = Vec::new();

    for (bi, bone) in bones.iter().enumerate() {
        let mut dist = vec![f64::INFINITY; positions.len()];
        let mut heap = BinaryHeap::new();
        let mut visible_count = 0usize;

        for (vi, &p) in positions.iter().enumerate() {
            let q = closest_point_on_segment(p, bone.head, bone.tail);
            let delta = p - q;
            let len = delta.length();
            if len <= ray_eps {
                dist[vi] = 0.0;
                heap.push(GeodesicVisit(0.0, vi));
                visible_count += 1;
                continue;
            }
            let dir = delta * (1.0 / len);
            let tmax = (len - ray_eps).max(0.0);
            let occluded = bvh
                .ray_filtered(q, dir, tmax, |tri_idx, t| {
                    if t <= ray_eps {
                        return false;
                    }
                    let tri = triangles[tri_idx];
                    tri[0] != vi && tri[1] != vi && tri[2] != vi
                })
                .is_some();
            if !occluded {
                let d = f64::from(len);
                dist[vi] = d;
                heap.push(GeodesicVisit(d, vi));
                visible_count += 1;
            }
        }

        // Fallback if every vertex was occluded from the bone (e.g. bone placed outside a thin shell).
        if visible_count == 0 {
            let mut best_v = 0usize;
            let mut best_d = f64::INFINITY;
            for (vi, &p) in positions.iter().enumerate() {
                let d = segment_distance(p, bone);
                if d < best_d {
                    best_d = d;
                    best_v = vi;
                }
            }
            dist[best_v] = best_d;
            heap.push(GeodesicVisit(best_d, best_v));
            warnings.push(format!(
                "bone '{}' had no directly visible vertices; seeded from nearest vertex",
                bone.name
            ));
        }

        // Multi-source surface Dijkstra from visible vertices to occluded vertices.
        while let Some(GeodesicVisit(d, u)) = heap.pop() {
            if d > dist[u] {
                continue;
            }
            for &(v, elen) in &adj[u] {
                let nd = d + elen;
                if nd < dist[v] {
                    dist[v] = nd;
                    heap.push(GeodesicVisit(nd, v));
                }
            }
        }

        for (vi, &d) in dist.iter().enumerate() {
            vert_dists[vi][bi] = d;
        }
    }

    if cfg.link_dis > 0.0 {
        let missing = |rows: &[Vec<f64>]| {
            rows.iter()
                .filter(|row| row.iter().all(|d| !d.is_finite()))
                .count()
        };
        let before = missing(&vert_dists);
        if before > 0 {
            bridge_shells(positions, &adj, &mut vert_dists, cfg.link_dis);
            let repaired = before - missing(&vert_dists);
            if repaired > 0 {
                warnings.push(format!(
                    "{repaired} vertices linked across occluded shells within {:.4} m",
                    cfg.link_dis
                ));
            }
        }
    }

    let mut weights = Vec::with_capacity(positions.len());
    let mut unweighted_vertices = Vec::new();
    for (vi, dists) in vert_dists.iter().enumerate() {
        match distances_to_vertex_weights(
            dists,
            bones,
            cfg.falloff,
            cfg.alpha,
            cfg.clean_threshold,
            cfg.max_influences,
        ) {
            Some(vw) => weights.push(vw),
            None => {
                unweighted_vertices.push(vi);
                weights.push(Vec::new());
            }
        }
    }
    if !unweighted_vertices.is_empty() {
        warnings.push(format!(
            "{} vertices were unreachable in volumetric geodesic binding",
            unweighted_vertices.len()
        ));
    }

    Ok(GeodesicBinding {
        weights,
        unweighted_vertices,
        warnings,
    })
}

fn parse_geodesic_bones_json(args: &crate::json::Json) -> Result<Vec<GeodesicBone>, String> {
    use crate::json::Json;
    if let Some(bones_val) = args.get("bones") {
        let arr = bones_val.as_arr().ok_or("bones must be an array")?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, b) in arr.iter().enumerate() {
            let name = b
                .get("name")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("bones[{i}].name must be a string"))?
                .to_string();
            let head = crate::mathx::parse_vec3(
                b.get("head").unwrap_or(&Json::Null),
                &format!("bones[{i}].head"),
            )?;
            let tail = crate::mathx::parse_vec3(
                b.get("tail").unwrap_or(&Json::Null),
                &format!("bones[{i}].tail"),
            )?;
            out.push(GeodesicBone { name, head, tail });
        }
        return Ok(out);
    }
    if let Some(rig_val) = args.get("rig") {
        let rig = crate::rigdef::RigDef::from_json(rig_val)?;
        return Ok(crate::skeleton::derive_deform_bones(&rig)
            .into_iter()
            .map(|b| GeodesicBone {
                name: b.name,
                head: b.head,
                tail: b.tail,
            })
            .collect());
    }
    if let Some(preset) = args.get("preset").and_then(Json::as_str) {
        let rig = crate::presets::by_name(preset, "character1")?;
        return Ok(crate::skeleton::derive_deform_bones(&rig)
            .into_iter()
            .map(|b| GeodesicBone {
                name: b.name,
                head: b.head,
                tail: b.tail,
            })
            .collect());
    }
    Err("provide 'bones', 'rig', or 'preset'".into())
}

fn binding_to_json(
    method: &str,
    vertex_count: usize,
    result: GeodesicBinding,
) -> crate::json::Json {
    use crate::json::Json;
    Json::obj(vec![
        ("method".into(), Json::s(method)),
        ("vertex_count".into(), Json::num(vertex_count as f64)),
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
                                    Json::Arr(vec![Json::Str(name), Json::num(f64::from(value))])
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
    ])
}

/// JSON adapter for [`bind_voxel_geodesic`] (CLI `bind-voxel-geodesic`, MCP `bind_voxel_geodesic`).
pub fn bind_voxel_geodesic_json(args: &crate::json::Json) -> Result<crate::json::Json, String> {
    use crate::json::Json;
    if args.as_obj().is_none() {
        return Err("bind_voxel_geodesic expects a JSON object".into());
    }
    let mesh = if let Some(m) = args.get("mesh") {
        crate::skin_metrics::parse_mesh(m)?
    } else {
        crate::skin_metrics::parse_mesh(args)?
    };
    let bones = parse_geodesic_bones_json(args)?;
    let mut cfg = VoxelGeodesicConfig::default();
    if let Some(v) = args.get("resolution").and_then(Json::as_f64) {
        if v.is_finite() && v.fract() == 0.0 && (8.0..=256.0).contains(&v) {
            cfg.resolution = v as usize;
        } else {
            return Err("resolution must be an integer in 8..=256".into());
        }
    }
    if let Some(v) = args.get("max_influences").and_then(Json::as_f64) {
        if v.is_finite() && v.fract() == 0.0 && (1.0..=32.0).contains(&v) {
            cfg.max_influences = v as usize;
        } else {
            return Err("max_influences must be an integer in 1..=32".into());
        }
    }
    if let Some(f) = args.get("falloff").and_then(Json::as_str) {
        cfg.falloff = VoxelFalloff::parse(f)?;
    }
    if let Some(v) = args.get("alpha").and_then(Json::as_f64) {
        cfg.alpha = v;
    }
    if let Some(v) = args.get("clean_threshold").and_then(Json::as_f64) {
        cfg.clean_threshold = v as f32;
    }
    if let Some(v) = args.get("link_dis").and_then(Json::as_f64) {
        cfg.link_dis = v;
    }
    let result = bind_voxel_geodesic(&mesh.positions, &mesh.triangles, &bones, &cfg)?;
    Ok(binding_to_json(
        "voxel_geodesic",
        mesh.positions.len(),
        result,
    ))
}

/// JSON adapter for [`bind_volumetric_geodesic`] (CLI `bind-volumetric-geodesic`, MCP `bind_volumetric_geodesic`).
pub fn bind_volumetric_geodesic_json(
    args: &crate::json::Json,
) -> Result<crate::json::Json, String> {
    use crate::json::Json;
    if args.as_obj().is_none() {
        return Err("bind_volumetric_geodesic expects a JSON object".into());
    }
    let mesh = if let Some(m) = args.get("mesh") {
        crate::skin_metrics::parse_mesh(m)?
    } else {
        crate::skin_metrics::parse_mesh(args)?
    };
    let bones = parse_geodesic_bones_json(args)?;
    let mut cfg = VolumetricGeodesicConfig::default();
    if let Some(v) = args.get("max_influences").and_then(Json::as_f64) {
        if v.is_finite() && v.fract() == 0.0 && (1.0..=32.0).contains(&v) {
            cfg.max_influences = v as usize;
        } else {
            return Err("max_influences must be an integer in 1..=32".into());
        }
    }
    if let Some(f) = args.get("falloff").and_then(Json::as_str) {
        cfg.falloff = VoxelFalloff::parse(f)?;
    }
    if let Some(v) = args.get("alpha").and_then(Json::as_f64) {
        cfg.alpha = v;
    }
    if let Some(v) = args.get("clean_threshold").and_then(Json::as_f64) {
        cfg.clean_threshold = v as f32;
    }
    if let Some(value) = args.get("link_dis") {
        cfg.link_dis = value.as_f64().ok_or("link_dis must be numeric")?;
    }
    let result = bind_volumetric_geodesic(&mesh.positions, &mesh.triangles, &bones, &cfg)?;
    Ok(binding_to_json(
        "volumetric_geodesic",
        mesh.positions.len(),
        result,
    ))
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

    #[test]
    fn morph_rig_from_stickman_2d_single_pass_fk_and_2d_lbs() {
        let rig_def = crate::presets::stickman_2d("cutout");
        let mut morph = MorphRig::from_rig_def(&rig_def, PlanarPlane::Xz, 0.25).unwrap();
        assert_eq!(morph.bones.len(), 14);
        // Verify strict topological invariant parent < own_index.
        for (i, b) in morph.bones.iter().enumerate() {
            if let Some(p) = b.parent {
                assert!(p < i, "bone {} parent {p} >= {i}", b.name);
            }
        }
        // Build simple cutout vertices around arm_u.l (index 6) and arm_l.l (index 8).
        let arm_u_idx = morph
            .bones
            .iter()
            .position(|b| b.name == "arm_u.l")
            .unwrap();
        let arm_l_idx = morph
            .bones
            .iter()
            .position(|b| b.name == "arm_l.l")
            .unwrap();
        let verts = vec![
            morph.bones[arm_u_idx].rest_head,
            morph.bones[arm_u_idx].rest_tail,
            morph.bones[arm_l_idx].rest_tail,
            [0.0, 1.1],
        ];
        let weights = morph.bind_2d_lbs(&verts, 4).unwrap();
        assert_eq!(weights.len(), verts.len());
        for vw in &weights {
            assert!(!vw.is_empty() && vw.len() <= 4);
            assert!((sum_weights(vw) - 1.0).abs() < 1e-5);
        }
        // Rotate arm_u.l subtree by +90 degrees and verify arm_l.l follows in one pass.
        let rest_len_u = morph.bones[arm_u_idx].rest_length();
        let rest_len_l = morph.bones[arm_l_idx].rest_length();
        morph
            .rotate_subtree(arm_u_idx, std::f32::consts::FRAC_PI_2)
            .unwrap();
        assert!((morph.bones[arm_u_idx].posed_length() - rest_len_u).abs() < 1e-5);
        assert!((morph.bones[arm_l_idx].posed_length() - rest_len_l).abs() < 1e-5);
        // arm_u.l rotated +90 deg in XZ moves its tail upward (+Z).
        assert!(morph.bones[arm_u_idx].posed_tail[1] > morph.bones[arm_u_idx].rest_tail[1] + 0.15);
        // Deform vertices with 2D LBS and verify hand tip moves upward.
        let deformed = morph.deform_2d_lbs(&verts, &weights).unwrap();
        assert!(deformed[2][1] > verts[2][1] + 0.25);

        // JSON roundtrip preserves structure.
        let back = MorphRig::from_json(&morph.to_json()).unwrap();
        assert_eq!(back, morph);
    }

    #[test]
    fn morph_rig_rejects_topological_violation() {
        let bad = MorphRig {
            name: "bad".into(),
            plane: PlanarPlane::Xy,
            bones: vec![
                MorphBone {
                    name: "child_first".into(),
                    rest_head: [0.0, 0.0],
                    rest_tail: [0.0, 1.0],
                    posed_head: [0.0, 0.0],
                    posed_tail: [0.0, 1.0],
                    parent: Some(1),
                    weight: 1.0,
                    influence_radius: 0.3,
                },
                MorphBone {
                    name: "parent_second".into(),
                    rest_head: [0.0, 0.0],
                    rest_tail: [1.0, 0.0],
                    posed_head: [0.0, 0.0],
                    posed_tail: [1.0, 0.0],
                    parent: None,
                    weight: 1.0,
                    influence_radius: 0.3,
                },
            ],
        };
        assert!(bad
            .validate()
            .unwrap_err()
            .contains("topological invariant"));
    }

    fn append_box(
        positions: &mut Vec<Vec3>,
        triangles: &mut Vec<[usize; 3]>,
        lo: Vec3,
        hi: Vec3,
    ) -> usize {
        let base = positions.len();
        let c = |x: bool, y: bool, z: bool| {
            Vec3::new(
                if x { hi.x } else { lo.x },
                if y { hi.y } else { lo.y },
                if z { hi.z } else { lo.z },
            )
        };
        positions.extend_from_slice(&[
            c(false, false, false),
            c(true, false, false),
            c(true, true, false),
            c(false, true, false),
            c(false, false, true),
            c(true, false, true),
            c(true, true, true),
            c(false, true, true),
        ]);
        for [a, b, d] in [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [0, 4, 7],
            [0, 7, 3],
        ] {
            triangles.push([base + a, base + b, base + d]);
        }
        base
    }

    #[test]
    fn voxel_geodesic_blocks_air_gap_bleed_and_bridges_disconnected_shell() {
        // Two adjacent legs separated by a 0.16 m air gap in X, plus a floating armor plate
        // 0.04 m outside the left leg (bridged by link_dis=0.08) and a far shell at x=5.0.
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        let left_base = append_box(
            &mut pos,
            &mut tris,
            Vec3::new(0.08, -0.15, 0.0),
            Vec3::new(0.38, 0.15, 1.0),
        );
        let right_base = append_box(
            &mut pos,
            &mut tris,
            Vec3::new(-0.38, -0.15, 0.0),
            Vec3::new(-0.08, 0.15, 1.0),
        );
        let armor_base = append_box(
            &mut pos,
            &mut tris,
            Vec3::new(0.42, -0.10, 0.3),
            Vec3::new(0.50, 0.10, 0.7),
        );
        let far_base = append_box(
            &mut pos,
            &mut tris,
            Vec3::new(1.30, -0.10, 0.3),
            Vec3::new(1.50, 0.10, 0.7),
        );
        let bones = vec![
            GeodesicBone {
                name: "leg.l".into(),
                head: Vec3::new(0.23, 0.0, 0.9),
                tail: Vec3::new(0.23, 0.0, 0.1),
            },
            GeodesicBone {
                name: "leg.r".into(),
                head: Vec3::new(-0.23, 0.0, 0.9),
                tail: Vec3::new(-0.23, 0.0, 0.1),
            },
        ];
        for falloff in [VoxelFalloff::Square, VoxelFalloff::Exp] {
            let cfg = VoxelGeodesicConfig {
                resolution: 40,
                max_influences: 4,
                falloff,
                alpha: 2.0,
                clean_threshold: 0.01,
                link_dis: 0.10,
            };
            let res = bind_voxel_geodesic(&pos, &tris, &bones, &cfg).unwrap();
            // Left leg vertices must have 100% leg.l (zero bleed across air gap from leg.r).
            assert_eq!(res.weights[left_base], vec![("leg.l".to_string(), 1.0)]);
            // Right leg vertices must have 100% leg.r.
            assert_eq!(res.weights[right_base], vec![("leg.r".to_string(), 1.0)]);
            // Armor plate near left leg inherits leg.l cleanly via link_dis bridging.
            assert_eq!(res.weights[armor_base], vec![("leg.l".to_string(), 1.0)]);
            // Far disconnected box beyond link_dis stays unweighted.
            assert!(res.unweighted_vertices.contains(&far_base));
        }
    }

    #[test]
    fn volumetric_geodesic_repairs_only_nearby_occluded_shells() {
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        append_box(
            &mut pos,
            &mut tris,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
        );
        let shell = append_box(
            &mut pos,
            &mut tris,
            Vec3::new(1.03, 0.0, 0.0),
            Vec3::new(1.12, 1.0, 1.0),
        );
        let remote = append_box(
            &mut pos,
            &mut tris,
            Vec3::new(1.15, 0.0, 0.0),
            Vec3::new(1.25, 1.0, 1.0),
        );
        let bones = [GeodesicBone {
            name: "body".into(),
            head: Vec3::new(0.5, 0.5, 0.1),
            tail: Vec3::new(0.5, 0.5, 0.9),
        }];
        let mut cfg = VolumetricGeodesicConfig::default();
        let linked = bind_volumetric_geodesic(&pos, &tris, &bones, &cfg).unwrap();
        assert_eq!(
            linked.unweighted_vertices,
            (remote..pos.len()).collect::<Vec<_>>()
        );
        for row in &linked.weights[shell..remote] {
            assert_eq!(row, &[("body".to_string(), 1.0)]);
        }
        cfg.link_dis = 0.0;
        let strict = bind_volumetric_geodesic(&pos, &tris, &bones, &cfg).unwrap();
        assert_eq!(
            strict.unweighted_vertices,
            (shell..pos.len()).collect::<Vec<_>>()
        );
        assert_eq!(strict.weights[..shell], linked.weights[..shell]);
        cfg.link_dis = -0.1;
        assert!(bind_volumetric_geodesic(&pos, &tris, &bones, &cfg).is_err());
    }

    #[test]
    fn volumetric_geodesic_respects_visibility_occlusion_across_air_gap() {
        // Two separate boxes (left leg and right leg): ray from left bone to right leg is occluded
        // by the inner faces of both boxes, so right leg vertices must belong cleanly to leg.r.
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        let left_base = append_box(
            &mut pos,
            &mut tris,
            Vec3::new(0.10, -0.15, 0.0),
            Vec3::new(0.40, 0.15, 1.0),
        );
        let right_base = append_box(
            &mut pos,
            &mut tris,
            Vec3::new(-0.40, -0.15, 0.0),
            Vec3::new(-0.10, 0.15, 1.0),
        );
        let bones = vec![
            GeodesicBone {
                name: "leg.l".into(),
                head: Vec3::new(0.25, 0.0, 0.9),
                tail: Vec3::new(0.25, 0.0, 0.1),
            },
            GeodesicBone {
                name: "leg.r".into(),
                head: Vec3::new(-0.25, 0.0, 0.9),
                tail: Vec3::new(-0.25, 0.0, 0.1),
            },
        ];
        let cfg = VolumetricGeodesicConfig::default();
        let res = bind_volumetric_geodesic(&pos, &tris, &bones, &cfg).unwrap();
        assert!(res.unweighted_vertices.is_empty());
        assert_eq!(res.weights[left_base], vec![("leg.l".to_string(), 1.0)]);
        assert_eq!(res.weights[right_base], vec![("leg.r".to_string(), 1.0)]);
    }
}
