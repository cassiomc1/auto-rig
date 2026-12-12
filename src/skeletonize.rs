// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Universal creature anatomy classifier, curve-skeleton (medial axis)
//! extractor, and automatic A-Pose / T-Pose normalization (pure Rust, no AI).

use crate::json::Json;
use crate::mathx::Vec3;
use crate::rigdef::RigDef;
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CreatureKind {
    Biped,
    Quadruped,
    Bird,
    Serpentine,
    Generic,
}

impl CreatureKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            CreatureKind::Biped => "Biped",
            CreatureKind::Quadruped => "Quadruped",
            CreatureKind::Bird => "Bird",
            CreatureKind::Serpentine => "Serpentine",
            CreatureKind::Generic => "Generic",
        }
    }
    pub fn recommended_preset(&self) -> &'static str {
        match self {
            CreatureKind::Biped => "human",
            CreatureKind::Quadruped => "dog",
            CreatureKind::Bird => "bird",
            CreatureKind::Serpentine | CreatureKind::Generic => "empty",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CreatureClassification {
    pub kind: CreatureKind,
    pub recommended_preset: String,
    pub confidence: f32,
    pub ground_contacts: usize,
    pub bounds_size: Vec3,
    /// Four-paw measurement when the points stand as a quadruped (any heading).
    pub quadruped: Option<crate::quadruped::QuadrupedMeasure>,
}

impl CreatureClassification {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("kind".into(), Json::s(self.kind.as_str())),
            (
                "recommended_preset".into(),
                Json::s(&self.recommended_preset),
            ),
            ("confidence".into(), Json::num(self.confidence as f64)),
            (
                "ground_contacts".into(),
                Json::num(self.ground_contacts as f64),
            ),
            (
                "bounds_size".into(),
                Json::Arr(vec![
                    Json::num(self.bounds_size.x as f64),
                    Json::num(self.bounds_size.y as f64),
                    Json::num(self.bounds_size.z as f64),
                ]),
            ),
            (
                "quadruped".into(),
                self.quadruped
                    .as_ref()
                    .map_or(Json::Null, crate::quadruped::QuadrupedMeasure::to_json),
            ),
        ])
    }
}

/// Classify a 3D mesh point cloud (+Z up) into Biped / Quadruped / Bird /
/// Serpentine / Generic using aspect ratios and ground-contact cluster counts.
///
/// A cloud that stands on four paws in a front and a hind left/right pair
/// ([`crate::quadruped::measure_quadruped`], any heading, midline contacts such
/// as a lowered muzzle or a tail tip ignored) is a Quadruped, with `dog` or
/// `horse` recommended from its back height. Otherwise the aspect-ratio rules
/// below apply (they assume the body lies along Y).
pub fn classify_creature(points: &[Vec3]) -> CreatureClassification {
    if points.is_empty() {
        return CreatureClassification {
            kind: CreatureKind::Generic,
            recommended_preset: "empty".into(),
            confidence: 0.0,
            ground_contacts: 0,
            bounds_size: Vec3::new(0.0, 0.0, 0.0),
            quadruped: None,
        };
    }
    let quadruped = crate::quadruped::measure_quadruped(points).ok();
    let mut mn = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
    let mut mx = Vec3::new(f32::MIN, f32::MIN, f32::MIN);
    for p in points {
        mn.x = mn.x.min(p.x);
        mn.y = mn.y.min(p.y);
        mn.z = mn.z.min(p.z);
        mx.x = mx.x.max(p.x);
        mx.y = mx.y.max(p.y);
        mx.z = mx.z.max(p.z);
    }
    let size = mx - mn;
    let h = size.z.max(1e-4);
    let w = size.x.max(1e-4);
    let d = size.y.max(1e-4);

    // Count distinct ground-contact clusters in the bottom 8% of height.
    let z_cut = mn.z + 0.08 * h;
    let cell = (h.max(w).max(d) * 0.08).max(1e-3);
    let mut grid: HashSet<(i32, i32)> = HashSet::new();
    for p in points {
        if p.z <= z_cut {
            grid.insert(((p.x / cell).floor() as i32, (p.y / cell).floor() as i32));
        }
    }
    let mut visited: HashSet<(i32, i32)> = HashSet::new();
    let mut contacts = 0usize;
    for &c in &grid {
        if !visited.insert(c) {
            continue;
        }
        contacts += 1;
        let mut q = VecDeque::new();
        q.push_back(c);
        while let Some((cx, cy)) = q.pop_front() {
            for dx in -1..=1 {
                for dy in -1..=1 {
                    let nb = (cx + dx, cy + dy);
                    if grid.contains(&nb) && visited.insert(nb) {
                        q.push_back(nb);
                    }
                }
            }
        }
    }

    let (kind, conf) = if quadruped.is_some() {
        (CreatureKind::Quadruped, 0.94)
    } else if contacts >= 4 && d > h * 0.85 {
        (CreatureKind::Quadruped, 0.90)
    } else if w > h * 1.45 && contacts <= 2 {
        (CreatureKind::Bird, 0.85)
    } else if d > h * 2.5 && contacts <= 1 {
        (CreatureKind::Serpentine, 0.82)
    } else if h >= d * 0.9 && contacts <= 2 {
        (CreatureKind::Biped, 0.92)
    } else if contacts >= 3 {
        (CreatureKind::Quadruped, 0.72)
    } else {
        (CreatureKind::Generic, 0.55)
    };

    let recommended_preset = match (&kind, &quadruped) {
        (CreatureKind::Quadruped, Some(q)) => q.recommended_preset.clone(),
        _ => kind.recommended_preset().into(),
    };
    CreatureClassification {
        recommended_preset,
        kind,
        confidence: conf,
        ground_contacts: contacts,
        bounds_size: size,
        quadruped,
    }
}

#[derive(Debug, Clone)]
pub struct CurveSkeletonNode {
    pub id: usize,
    pub parent: Option<usize>,
    pub position: Vec3,
    pub is_extremity: bool,
}

#[derive(Debug, Clone)]
pub struct CurveSkeleton {
    pub nodes: Vec<CurveSkeletonNode>,
}

impl CurveSkeleton {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("node_count".into(), Json::num(self.nodes.len() as f64)),
            (
                "nodes".into(),
                Json::Arr(
                    self.nodes
                        .iter()
                        .map(|n| {
                            Json::obj(vec![
                                ("id".into(), Json::num(n.id as f64)),
                                (
                                    "parent".into(),
                                    match n.parent {
                                        Some(p) => Json::num(p as f64),
                                        None => Json::Null,
                                    },
                                ),
                                (
                                    "position".into(),
                                    Json::Arr(vec![
                                        Json::num(n.position.x as f64),
                                        Json::num(n.position.y as f64),
                                        Json::num(n.position.z as f64),
                                    ]),
                                ),
                                ("is_extremity".into(), Json::Bool(n.is_extremity)),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }
}

/// Extract a medial-axis curve skeleton from an arbitrary 3D point cloud via
/// voxel graph construction, iterative Laplacian contraction, and geodesic
/// BFS spanning-tree extraction from the central root.
pub fn extract_curve_skeleton(points: &[Vec3], voxel_size: f32) -> CurveSkeleton {
    if points.is_empty() {
        return CurveSkeleton { nodes: Vec::new() };
    }
    let vs = voxel_size.max(1e-3);
    let mut buckets: HashMap<(i32, i32, i32), Vec<Vec3>> = HashMap::new();
    for &p in points {
        let key = (
            (p.x / vs).floor() as i32,
            (p.y / vs).floor() as i32,
            (p.z / vs).floor() as i32,
        );
        buckets.entry(key).or_default().push(p);
    }

    // The centroid sum and tie-breaking for the root must not depend on the
    // randomized map order, or repeat template fits can choose different targets.
    let mut keys: Vec<_> = buckets.keys().copied().collect();
    keys.sort_unstable();
    let idx_of: HashMap<(i32, i32, i32), usize> =
        keys.iter().enumerate().map(|(i, k)| (*k, i)).collect();
    let n = keys.len();
    let mut pos: Vec<Vec3> = keys
        .iter()
        .map(|k| {
            let ps = &buckets[k];
            ps.iter().fold(Vec3::new(0.0, 0.0, 0.0), |a, p| a + *p) * (1.0 / ps.len() as f32)
        })
        .collect();

    // 26-connected voxel adjacency
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, &(x, y, z)) in keys.iter().enumerate() {
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let (Some(nx), Some(ny), Some(nz)) =
                        (x.checked_add(dx), y.checked_add(dy), z.checked_add(dz))
                    else {
                        continue;
                    };
                    if let Some(&j) = idx_of.get(&(nx, ny, nz)) {
                        adj[i].push(j);
                    }
                }
            }
        }
    }

    // Laplacian contraction toward the medial axis (5 iterations)
    for _ in 0..5 {
        let prev = pos.clone();
        for i in 0..n {
            if adj[i].is_empty() {
                continue;
            }
            let mean = adj[i]
                .iter()
                .fold(Vec3::new(0.0, 0.0, 0.0), |a, &j| a + prev[j])
                * (1.0 / adj[i].len() as f32);
            pos[i] = prev[i] * 0.5 + mean * 0.5;
        }
    }

    // Root = voxel closest to the overall centroid
    let centroid = pos.iter().fold(Vec3::new(0.0, 0.0, 0.0), |a, p| a + *p) * (1.0 / n as f32);
    let root = (0..n)
        .min_by(|&a, &b| {
            (pos[a] - centroid)
                .length_squared()
                .partial_cmp(&(pos[b] - centroid).length_squared())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);

    // BFS spanning tree from root, subsampled by distance >= 1.5 * vs
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut visited = vec![false; n];
    let mut order = Vec::new();
    let mut q = VecDeque::new();
    visited[root] = true;
    q.push_back(root);
    while let Some(u) = q.pop_front() {
        order.push(u);
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                parent[v] = Some(u);
                q.push_back(v);
            }
        }
    }

    // Keep root + nodes at least 1.5*vs away from their kept parent
    let mut kept_id: HashMap<usize, usize> = HashMap::new();
    let mut nodes: Vec<CurveSkeletonNode> = Vec::new();
    let min_step = vs * 1.5;
    for u in order {
        let mut anc = parent[u];
        while let Some(a) = anc {
            if kept_id.contains_key(&a) {
                break;
            }
            anc = parent[a];
        }
        let keep = match anc {
            None => true,
            Some(a) => (pos[u] - pos[a]).length() >= min_step || adj[u].len() <= 2,
        };
        if keep {
            let new_id = nodes.len();
            let p_id = anc.and_then(|a| kept_id.get(&a).copied());
            kept_id.insert(u, new_id);
            nodes.push(CurveSkeletonNode {
                id: new_id,
                parent: p_id,
                position: pos[u],
                is_extremity: false,
            });
        }
    }

    // Mark leaves (nodes with no children) as extremities
    let mut has_child = vec![false; nodes.len()];
    for node in &nodes {
        if let Some(p) = node.parent {
            has_child[p] = true;
        }
    }
    for (i, node) in nodes.iter_mut().enumerate() {
        node.is_extremity = !has_child[i] && node.parent.is_some();
    }

    CurveSkeleton { nodes }
}

#[derive(Debug, Clone)]
pub struct BonePoseDelta {
    pub bone: String,
    pub head_delta: Vec3,
    pub tail_delta: Vec3,
}

#[derive(Debug, Clone)]
pub struct NormalizedPoseResult {
    pub rig: RigDef,
    pub arm_angle_deg: f32,
    pub deltas: Vec<BonePoseDelta>,
}

/// Unfold an asymmetric or dynamic human `RigDef` into a clean canonical
/// **A-Pose** (`arm_angle_deg = 45.0`) or **T-Pose** (`arm_angle_deg = 0.0`),
/// preserving exact limb segment lengths while symmetrizing arms and legs so
/// Mixamo / Rokoko / UE5 retargeting works with zero rest-pose distortion.
pub fn normalize_to_a_pose(rig: &RigDef, arm_angle_deg: f32) -> NormalizedPoseResult {
    let mut out = rig.clone();
    let rad = arm_angle_deg.clamp(0.0, 80.0).to_radians();
    let mut deltas = Vec::new();

    for (suf, sign) in [("l", 1.0f32), ("r", -1.0f32)] {
        // Arms: shoulder -> arm -> forearm -> hand aligned along (sign*cos(rad), 0, -sin(rad))
        let dir = Vec3::new(sign * rad.cos(), 0.0, -rad.sin()).normalized();
        let arm_name = format!("arm_ref.{suf}");
        let fore_name = format!("forearm_ref.{suf}");
        let hand_name = format!("hand_ref.{suf}");

        if let Some(arm_b) = rig.bone(&arm_name).cloned() {
            let arm_len = (arm_b.tail - arm_b.head).length().max(0.05);
            let new_arm_tail = arm_b.head + dir * arm_len;
            if let Some(mb) = out.bones.iter_mut().find(|b| b.name == arm_name) {
                deltas.push(BonePoseDelta {
                    bone: arm_name.clone(),
                    head_delta: Vec3::new(0.0, 0.0, 0.0),
                    tail_delta: new_arm_tail - mb.tail,
                });
                mb.tail = new_arm_tail;
            }
            if let Some(fore_b) = rig.bone(&fore_name).cloned() {
                let fore_len = (fore_b.tail - fore_b.head).length().max(0.05);
                let new_fore_head = new_arm_tail;
                let new_fore_tail = new_fore_head + dir * fore_len;
                if let Some(mb) = out.bones.iter_mut().find(|b| b.name == fore_name) {
                    deltas.push(BonePoseDelta {
                        bone: fore_name.clone(),
                        head_delta: new_fore_head - mb.head,
                        tail_delta: new_fore_tail - mb.tail,
                    });
                    mb.head = new_fore_head;
                    mb.tail = new_fore_tail;
                }
                if let Some(hand_b) = rig.bone(&hand_name).cloned() {
                    let hand_len = (hand_b.tail - hand_b.head).length().max(0.03);
                    let new_hand_head = new_fore_tail;
                    let new_hand_tail = new_hand_head + dir * hand_len;
                    if let Some(mb) = out.bones.iter_mut().find(|b| b.name == hand_name) {
                        deltas.push(BonePoseDelta {
                            bone: hand_name.clone(),
                            head_delta: new_hand_head - mb.head,
                            tail_delta: new_hand_tail - mb.tail,
                        });
                        mb.head = new_hand_head;
                        mb.tail = new_hand_tail;
                    }
                }
            }
        }

        // Legs: straighten thigh -> leg vertically down (-Z) with slight forward knee bend
        let thigh_name = format!("thigh_ref.{suf}");
        let leg_name = format!("leg_ref.{suf}");
        if let Some(th_b) = rig.bone(&thigh_name).cloned() {
            let th_len = (th_b.tail - th_b.head).length().max(0.05);
            let new_knee = th_b.head + Vec3::new(0.0, -0.015, -1.0).normalized() * th_len;
            if let Some(mb) = out.bones.iter_mut().find(|b| b.name == thigh_name) {
                deltas.push(BonePoseDelta {
                    bone: thigh_name.clone(),
                    head_delta: Vec3::new(0.0, 0.0, 0.0),
                    tail_delta: new_knee - mb.tail,
                });
                mb.tail = new_knee;
            }
            if let Some(lg_b) = rig.bone(&leg_name).cloned() {
                let lg_len = (lg_b.tail - lg_b.head).length().max(0.05);
                let new_ankle = new_knee + Vec3::new(0.0, 0.015, -1.0).normalized() * lg_len;
                if let Some(mb) = out.bones.iter_mut().find(|b| b.name == leg_name) {
                    deltas.push(BonePoseDelta {
                        bone: leg_name.clone(),
                        head_delta: new_knee - mb.head,
                        tail_delta: new_ankle - mb.tail,
                    });
                    mb.head = new_knee;
                    mb.tail = new_ankle;
                }
            }
        }
    }

    NormalizedPoseResult {
        rig: out,
        arm_angle_deg,
        deltas,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets;

    #[test]
    fn classifies_biped_and_quadruped() {
        // Tall biped with 2 feet
        let mut biped = Vec::new();
        for i in 0..20 {
            let z = i as f32 * 0.09;
            biped.push(Vec3::new(-0.15, 0.0, z));
            biped.push(Vec3::new(0.15, 0.0, z));
        }
        let cb = classify_creature(&biped);
        assert_eq!(cb.kind, CreatureKind::Biped);
        assert_eq!(cb.recommended_preset, "human");

        // Long quadruped with 4 distinct ground contacts
        let mut quad = Vec::new();
        for &(x, y) in &[(-0.2, -0.6), (0.2, -0.6), (-0.2, 0.6), (0.2, 0.6)] {
            for i in 0..10 {
                quad.push(Vec3::new(x, y, i as f32 * 0.08));
            }
        }
        let cq = classify_creature(&quad);
        assert_eq!(cq.kind, CreatureKind::Quadruped);
        assert_eq!(cq.recommended_preset, "dog");
    }

    #[test]
    fn symmetric_skeleton_uses_a_stable_root() {
        let pts: Vec<_> = (0..10).map(|i| Vec3::new(0.0, 0.0, i as f32)).collect();
        let skeleton = extract_curve_skeleton(&pts, 1.0);
        assert!(skeleton.nodes[0].position.z < 4.5);
        assert_eq!(
            skeleton.to_json(),
            extract_curve_skeleton(&pts, 1.0).to_json()
        );
    }

    #[test]
    fn curve_skeleton_extracts_connected_tree() {
        let mut pts = Vec::new();
        // Cross / T-shape creature
        for i in 0..20 {
            pts.push(Vec3::new(0.0, 0.0, i as f32 * 0.05));
        }
        for i in -8..=8 {
            pts.push(Vec3::new(i as f32 * 0.05, 0.0, 0.7));
        }
        let skel = extract_curve_skeleton(&pts, 0.06);
        assert!(skel.nodes.len() >= 4, "too few nodes: {}", skel.nodes.len());
        assert!(skel.nodes.iter().any(|n| n.is_extremity));
    }

    #[test]
    fn normalize_to_a_pose_preserves_lengths_and_validates() {
        let rig = presets::human("archer");
        let arm_len_before = {
            let b = rig.bone("arm_ref.l").unwrap();
            (b.tail - b.head).length()
        };
        let res = normalize_to_a_pose(&rig, 45.0);
        assert!(res.rig.validate().is_empty(), "{:?}", res.rig.validate());
        let b_after = res.rig.bone("arm_ref.l").unwrap();
        let arm_len_after = (b_after.tail - b_after.head).length();
        assert!((arm_len_before - arm_len_after).abs() < 1e-4);
        // At 45 deg A-pose, tail.z < head.z and tail.x > head.x
        assert!(b_after.tail.z < b_after.head.z);
        assert!(b_after.tail.x > b_after.head.x);
    }
}
