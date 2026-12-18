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

// ---------------------------------------------------------------------------
// Generic MST Skeleton Tree + Volumetric Root + Interior-Clipped Leaf Tails
// ---------------------------------------------------------------------------

/// Configuration for [`extract_mst_skeleton`].
#[derive(Debug, Clone, PartialEq)]
pub struct MstSkeletonConfig {
    pub name: String,
    /// Voxel size used when deriving candidate nodes via [`extract_curve_skeleton`].
    pub voxel_size: f32,
    /// Resolution of the solid voxel grid (`voxelize_solid`) for interior checks & clearance.
    pub voxel_resolution: usize,
    /// Multiplicative cost penalty applied to the outside-mesh fraction of candidate MST edges.
    pub outside_penalty: f64,
    /// Number of interior sample points evaluated along each candidate MST edge.
    pub edge_samples: usize,
}

impl Default for MstSkeletonConfig {
    fn default() -> Self {
        Self {
            name: "creature".into(),
            voxel_size: 0.08,
            voxel_resolution: 40,
            outside_penalty: 12.0,
            edge_samples: 8,
        }
    }
}

/// Output of [`extract_mst_skeleton`].
#[derive(Debug, Clone)]
pub struct MstSkeletonResult {
    pub rig: RigDef,
    pub root_index: usize,
    pub root_clearance: f32,
    pub leaf_count: usize,
    pub outside_edge_count: usize,
}

impl MstSkeletonResult {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("rig".into(), self.rig.to_json()),
            ("bone_count".into(), Json::num(self.rig.bones.len() as f64)),
            (
                "topologically_ordered".into(),
                Json::Bool(self.rig.is_topologically_ordered()),
            ),
            ("root_index".into(), Json::num(self.root_index as f64)),
            (
                "root_clearance".into(),
                Json::num(f64::from(self.root_clearance)),
            ),
            ("leaf_count".into(), Json::num(self.leaf_count as f64)),
            (
                "outside_edge_count".into(),
                Json::num(self.outside_edge_count as f64),
            ),
        ])
    }
}

/// Build a topologically ordered hierarchical `RigDef` for arbitrary / `Generic` creatures
/// using Prim's Minimum Spanning Tree with an outside-mesh edge penalty, volumetric + graph
/// centrality root selection, and interior-clipped leaf bone tails.
pub fn extract_mst_skeleton(
    mesh: &crate::skin_metrics::MetricMesh,
    nodes_override: Option<&[Vec3]>,
    cfg: &MstSkeletonConfig,
) -> Result<MstSkeletonResult, String> {
    if mesh.positions.is_empty() || mesh.triangles.is_empty() {
        return Err("extract_mst_skeleton requires a non-empty triangle mesh".into());
    }
    if !cfg.outside_penalty.is_finite() || cfg.outside_penalty < 0.0 {
        return Err("outside_penalty must be finite and non-negative".into());
    }
    if cfg.edge_samples == 0 || cfg.edge_samples > 64 {
        return Err("edge_samples must be in 1..=64".into());
    }
    if !cfg.voxel_size.is_finite() || cfg.voxel_size <= 0.0 {
        return Err("voxel_size must be positive and finite".into());
    }

    let grid = crate::skin_metrics::voxelize_solid(
        &mesh.positions,
        &mesh.triangles,
        cfg.voxel_resolution,
    )?;
    let tri_mesh = crate::surface::TriMesh::new(mesh.positions.clone(), mesh.triangles.clone())?;
    let bvh = crate::surface::Bvh::build(&tri_mesh);
    let use_voxel_inside = grid.has_interior();
    let is_inside = |p: Vec3| -> bool {
        if use_voxel_inside {
            grid.contains(p)
        } else {
            bvh.contains(p)
        }
    };

    // 1. Collect & deduplicate candidate skeleton nodes.
    let raw_nodes: Vec<Vec3> = match nodes_override {
        Some(pts) => {
            if pts.len() < 2 {
                return Err("nodes must contain at least 2 finite positions".into());
            }
            for (i, p) in pts.iter().enumerate() {
                if !p.is_finite() {
                    return Err(format!("nodes[{i}] must be finite"));
                }
            }
            pts.to_vec()
        }
        None => {
            let cs = extract_curve_skeleton(&mesh.positions, cfg.voxel_size);
            cs.nodes.into_iter().map(|n| n.position).collect()
        }
    };
    let mut pts: Vec<Vec3> = Vec::new();
    for p in raw_nodes {
        if !pts.iter().any(|q| (*q - p).length() < 1e-3) {
            pts.push(p);
        }
    }
    if pts.len() < 2 {
        return Err("could not extract at least 2 distinct skeleton nodes from mesh".into());
    }
    let n = pts.len();

    // 2. Prim's Minimum Spanning Tree with outside-mesh edge penalty.
    let edge_metrics = |u: usize, v: usize| -> (f64, f64) {
        let a = pts[u];
        let b = pts[v];
        let dist = f64::from((b - a).length());
        let mut outside = 0usize;
        for s in 1..=cfg.edge_samples {
            let t = s as f32 / (cfg.edge_samples + 1) as f32;
            if !is_inside(a.lerp(b, t)) {
                outside += 1;
            }
        }
        let out_frac = outside as f64 / cfg.edge_samples as f64;
        let cost = dist * (1.0 + cfg.outside_penalty * out_frac);
        (cost, out_frac)
    };

    let mut in_tree = vec![false; n];
    let mut best_cost = vec![f64::INFINITY; n];
    let mut best_parent: Vec<Option<usize>> = vec![None; n];
    let mut best_out_frac = vec![0.0f64; n];
    best_cost[0] = 0.0;

    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut outside_edge_count = 0usize;

    for _ in 0..n {
        let mut u_opt: Option<usize> = None;
        for i in 0..n {
            if !in_tree[i]
                && u_opt.is_none_or(|cur| {
                    best_cost[i] < best_cost[cur] || (best_cost[i] == best_cost[cur] && i < cur)
                })
            {
                u_opt = Some(i);
            }
        }
        let Some(u) = u_opt else {
            break;
        };
        in_tree[u] = true;
        if let Some(p) = best_parent[u] {
            let d = f64::from((pts[u] - pts[p]).length());
            adj[p].push((u, d));
            adj[u].push((p, d));
            if best_out_frac[u] > 0.0 {
                outside_edge_count += 1;
            }
        }
        for v in 0..n {
            if in_tree[v] {
                continue;
            }
            let (cost, out_frac) = edge_metrics(u, v);
            if cost < best_cost[v] {
                best_cost[v] = cost;
                best_parent[v] = Some(u);
                best_out_frac[v] = out_frac;
            }
        }
    }

    // 3. Select root by volumetric clearance + tree closeness + tree betweenness centrality.
    let clearance_grid = grid.interior_clearance();
    let clearance: Vec<f64> = pts
        .iter()
        .map(|&p| {
            if use_voxel_inside {
                grid.cell_of(p)
                    .map(|[x, y, z]| f64::from(clearance_grid[grid.index(x, y, z)]))
                    .unwrap_or(0.0)
            } else if is_inside(p) {
                bvh.nearest(p).map_or(0.0, |h| f64::from(h.distance))
            } else {
                0.0
            }
        })
        .collect();

    // Compute exact tree closeness & betweenness centrality via BFS from each node.
    let mut closeness = vec![0.0f64; n];
    let mut betweenness = vec![0.0f64; n];
    for s in 0..n {
        let mut dist = vec![f64::INFINITY; n];
        let mut parent_bfs: Vec<Option<usize>> = vec![None; n];
        let mut order = Vec::with_capacity(n);
        let mut q = VecDeque::new();
        dist[s] = 0.0;
        q.push_back(s);
        while let Some(u) = q.pop_front() {
            order.push(u);
            for &(v, w) in &adj[u] {
                if !dist[v].is_finite() {
                    dist[v] = dist[u] + w;
                    parent_bfs[v] = Some(u);
                    q.push_back(v);
                }
            }
        }
        let sum_d: f64 = dist.iter().filter(|d| d.is_finite()).sum();
        closeness[s] = if sum_d > 1e-9 {
            (n.saturating_sub(1) as f64) / sum_d
        } else {
            0.0
        };
        // Subtree sizes rooted at s give exact paths passing through every node v != s.
        let mut subtree = vec![1usize; n];
        for &u in order.iter().rev() {
            if let Some(p) = parent_bfs[u] {
                subtree[p] += subtree[u];
                if p != s {
                    betweenness[p] += subtree[u] as f64;
                }
            }
        }
    }

    let max_clr = clearance.iter().copied().fold(0.0f64, f64::max).max(1e-9);
    let max_clo = closeness.iter().copied().fold(0.0f64, f64::max).max(1e-9);
    let max_btw = betweenness.iter().copied().fold(0.0f64, f64::max).max(1e-9);

    let mut root_orig = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for i in 0..n {
        let score = 0.55 * (clearance[i] / max_clr)
            + 0.25 * (closeness[i] / max_clo)
            + 0.20 * (betweenness[i] / max_btw);
        if score > best_score {
            best_score = score;
            root_orig = i;
        }
    }

    // 4. BFS from chosen volumetric root to obtain strict topological order (parent < idx).
    let mut bfs_order = Vec::with_capacity(n);
    let mut parent_orig: Vec<Option<usize>> = vec![None; n];
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    visited[root_orig] = true;
    queue.push_back(root_orig);
    while let Some(u) = queue.pop_front() {
        bfs_order.push(u);
        let mut neighbors: Vec<usize> = adj[u].iter().map(|&(v, _)| v).collect();
        neighbors.sort_unstable();
        for v in neighbors {
            if !visited[v] {
                visited[v] = true;
                parent_orig[v] = Some(u);
                queue.push_back(v);
            }
        }
    }

    let mut new_id = vec![0usize; n];
    for (idx, &orig) in bfs_order.iter().enumerate() {
        new_id[orig] = idx;
    }
    let ordered_pos: Vec<Vec3> = bfs_order.iter().map(|&orig| pts[orig]).collect();
    let ordered_parent: Vec<Option<usize>> = bfs_order
        .iter()
        .map(|&orig| parent_orig[orig].map(|p| new_id[p]))
        .collect();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, p_opt) in ordered_parent.iter().enumerate() {
        if let Some(p) = p_opt {
            children[*p].push(i);
        }
    }

    // 5. Build RefBones with interior-clipped leaf tails.
    let mesh_extent = tri_mesh.extent().max(0.05);
    let min_tail = (mesh_extent * 0.03).max(crate::mathx::MIN_BONE_LENGTH * 4.0);
    let bone_name = |i: usize| -> String {
        if i == 0 {
            "root_ref.x".to_string()
        } else {
            format!("bone_{i:02}_ref.x")
        }
    };

    let mut rig = RigDef::new(&cfg.name, "empty");
    rig.facial.enabled = false;
    rig.facial.features.clear();
    let mut leaf_count = 0usize;

    for i in 0..n {
        let head = ordered_pos[i];
        let parent_name = ordered_parent[i].map(bone_name);
        let tail = if children[i].len() == 1 {
            ordered_pos[children[i][0]]
        } else if children[i].len() > 1 {
            // Point toward the centroid of children (fallback to first child if centroid collapses).
            let mean = children[i]
                .iter()
                .fold(Vec3::new(0.0, 0.0, 0.0), |a, &c| a + ordered_pos[c])
                * (1.0 / children[i].len() as f32);
            if (mean - head).length() >= min_tail {
                mean
            } else {
                ordered_pos[children[i][0]]
            }
        } else {
            // Leaf bone tail: extend along parent -> leaf direction clipped to the interior boundary.
            leaf_count += 1;
            let (dir, parent_len) = match ordered_parent[i] {
                Some(p) => {
                    let v = head - ordered_pos[p];
                    let l = v.length();
                    if l > 1e-5 {
                        (v * (1.0 / l), l)
                    } else {
                        (Vec3::new(0.0, 0.0, 1.0), min_tail * 2.0)
                    }
                }
                None => (Vec3::new(0.0, 0.0, 1.0), min_tail * 2.0),
            };
            let desired = (parent_len * 0.5).max(min_tail);
            // Ray-cast against mesh surface to clip tail strictly inside mesh interior.
            let boundary_dist = bvh
                .ray_filtered(head, dir, desired * 2.0, |_, t| t > 1e-4)
                .map(|(_, t)| t);
            let clipped = match boundary_dist {
                Some(d) => desired.min((d * 0.85).max(crate::mathx::MIN_BONE_LENGTH * 2.0)),
                None => desired,
            };
            head + dir * clipped.max(crate::mathx::MIN_BONE_LENGTH * 2.0)
        };
        let tail = if (tail - head).length() < crate::mathx::MIN_BONE_LENGTH * 2.0 {
            head + Vec3::new(0.0, 0.0, min_tail)
        } else {
            tail
        };
        rig.bones.push(crate::rigdef::RefBone {
            name: bone_name(i),
            head,
            tail,
            parent: parent_name,
            limb: "spine".into(),
        });
    }

    let errs = rig.validate();
    if !errs.is_empty() {
        return Err(format!("generated MST rig invalid: {}", errs.join("; ")));
    }

    Ok(MstSkeletonResult {
        rig,
        root_index: 0,
        root_clearance: clearance[root_orig] as f32,
        leaf_count,
        outside_edge_count,
    })
}

/// JSON adapter for CLI `mst-skeleton` and MCP `extract_mst_skeleton`.
pub fn extract_mst_skeleton_json(args: &Json) -> Result<Json, String> {
    if args.as_obj().is_none() {
        return Err("extract_mst_skeleton expects a JSON object".into());
    }
    let mesh = if let Some(m) = args.get("mesh") {
        crate::skin_metrics::parse_mesh(m)?
    } else {
        crate::skin_metrics::parse_mesh(args)?
    };
    let nodes_override = match args.get("nodes") {
        None | Some(Json::Null) => None,
        Some(Json::Arr(arr)) => {
            let mut pts = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                pts.push(crate::mathx::parse_vec3(item, &format!("nodes[{i}]"))?);
            }
            Some(pts)
        }
        _ => return Err("nodes must be an array of [x, y, z] coordinates".into()),
    };
    let mut cfg = MstSkeletonConfig::default();
    if let Some(name) = args.get("name").and_then(Json::as_str) {
        if !name.trim().is_empty() {
            cfg.name = name.to_string();
        }
    }
    if let Some(v) = args.get("voxel_size").and_then(Json::as_f64) {
        cfg.voxel_size = v as f32;
    }
    if let Some(v) = args.get("voxel_resolution").and_then(Json::as_f64) {
        if v.is_finite() && v.fract() == 0.0 && (8.0..=256.0).contains(&v) {
            cfg.voxel_resolution = v as usize;
        } else {
            return Err("voxel_resolution must be an integer in 8..=256".into());
        }
    }
    if let Some(v) = args.get("outside_penalty").and_then(Json::as_f64) {
        cfg.outside_penalty = v;
    }
    if let Some(v) = args.get("edge_samples").and_then(Json::as_f64) {
        if v.is_finite() && v.fract() == 0.0 && (1.0..=64.0).contains(&v) {
            cfg.edge_samples = v as usize;
        } else {
            return Err("edge_samples must be an integer in 1..=64".into());
        }
    }
    let res = extract_mst_skeleton(&mesh, nodes_override.as_deref(), &cfg)?;
    Ok(res.to_json())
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

    #[test]
    fn mst_skeleton_avoids_air_shortcut_picks_deep_root_and_clips_leaf_tails() {
        // Build a solid inverted-U creature (pelvis crossbar + left & right legs separated by air).
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        let mut add_box = |lo: Vec3, hi: Vec3| {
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
        };
        // Thick torso crossbar: x in [-0.6, 0.6], y in [-0.3, 0.3], z in [0.8, 1.4]
        add_box(Vec3::new(-0.6, -0.3, 0.8), Vec3::new(0.6, 0.3, 1.4));
        // Left leg: x in [0.15, 0.55], y in [-0.15, 0.15], z in [0.0, 0.85]
        add_box(Vec3::new(0.15, -0.15, 0.0), Vec3::new(0.55, 0.15, 0.85));
        // Right leg: x in [-0.55, -0.15], y in [-0.15, 0.15], z in [0.0, 0.85]
        add_box(Vec3::new(-0.55, -0.15, 0.0), Vec3::new(-0.15, 0.15, 0.85));

        let mesh = crate::skin_metrics::MetricMesh {
            positions,
            triangles,
        };
        // Explicit skeleton nodes: torso center, left hip, left ankle, right hip, right ankle.
        // Note: ankle-to-ankle distance (0.70) is shorter than hip->ankle (0.95), so an unpenalized
        // MST would shortcut across empty air between the ankles! With outside_penalty, MST must stay inside.
        let nodes = vec![
            Vec3::new(0.0, 0.0, 1.1),    // deep torso center
            Vec3::new(0.35, 0.0, 1.1),   // left hip
            Vec3::new(0.35, 0.0, 0.15),  // left ankle (leaf)
            Vec3::new(-0.35, 0.0, 1.1),  // right hip
            Vec3::new(-0.35, 0.0, 0.15), // right ankle (leaf)
        ];
        let cfg = MstSkeletonConfig {
            name: "u_creature".into(),
            voxel_resolution: 32,
            outside_penalty: 20.0,
            ..MstSkeletonConfig::default()
        };
        let res = extract_mst_skeleton(&mesh, Some(&nodes), &cfg).unwrap();
        assert!(res.rig.validate().is_empty(), "{:?}", res.rig.validate());
        assert!(res.rig.is_topologically_ordered());
        assert_eq!(
            res.outside_edge_count, 0,
            "MST must not shortcut across air gap"
        );
        assert_eq!(res.leaf_count, 2);
        // Volumetric root must be the deep torso center at (0, 0, 1.1).
        assert!((res.rig.bones[0].head - Vec3::new(0.0, 0.0, 1.1)).length() < 1e-4);
        // Leaf bone tails must be clipped inside z >= 0.0.
        for b in &res.rig.bones {
            assert!(b.tail.z >= 0.0, "leaf tail escaped below floor: {:?}", b);
        }
    }
}
