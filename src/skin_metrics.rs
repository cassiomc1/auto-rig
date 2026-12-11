// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Deterministic rig and skinning quality metrics (no ML).
//!
//! The metric definitions follow the evaluation protocol published in the
//! SkinTokens paper (Zhang et al., arXiv 2602.04805, CC BY 4.0) and RigNet,
//! re-implemented from their prose descriptions:
//!
//! - **Active support**: a weight counts as active at `>= 0.1`. A vertex with
//!   no active weight is under-covered (R_z); a vertex with more active
//!   weights than the engine limit is over-spread (R_m).
//! - **Bone containment**: the mesh is voxelized as a solid (surface
//!   rasterization + exterior flood fill) and points sampled along each bone
//!   must fall inside it.
//! - **Deformation smoothness**: linear-blend-skinning under test poses
//!   (each joint rotated with its descendants); the worst edge stretch ratio
//!   exposes hard or misassigned weights.
//! - **Skeleton Chamfer distances** against a reference rig: joint-to-joint
//!   (J2J), joint-to-bone (J2B) and bone-to-bone (B2B).
//!
//! Everything is std-only, allocation-bounded, and bit-for-bit deterministic.

use crate::json::Json;
use crate::mathx::{bone_frame, Quat, Vec3};
use crate::skin::VertexWeights;
use std::collections::{HashMap, HashSet, VecDeque};

/// SkinTokens' activity threshold for a vertex-bone weight.
pub const ACTIVE_WEIGHT: f32 = 0.1;
/// Default voxel resolution along the longest bounding-box axis.
pub const DEFAULT_VOXEL_RESOLUTION: usize = 64;
/// Points sampled per bone for containment and B2B distances.
pub const BONE_SAMPLES: usize = 16;

/// A bone segment used by the metrics (head -> tail, optional parent).
#[derive(Debug, Clone, PartialEq)]
pub struct MetricBone {
    pub name: String,
    pub parent: Option<String>,
    pub head: Vec3,
    pub tail: Vec3,
}

// ---------------------------------------------------------------------------
// Active support (R_z / R_m)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct ActiveSupport {
    pub vertex_count: usize,
    pub threshold: f32,
    pub max_influences: usize,
    /// Vertices whose strongest weight is below `threshold` (R_z numerator).
    pub uncovered: Vec<usize>,
    /// Vertices with more than `max_influences` active weights (R_m numerator).
    pub over_limit: Vec<usize>,
}

impl ActiveSupport {
    pub fn uncovered_fraction(&self) -> f64 {
        fraction(self.uncovered.len(), self.vertex_count)
    }
    pub fn over_limit_fraction(&self) -> f64 {
        fraction(self.over_limit.len(), self.vertex_count)
    }
    pub fn to_json(&self) -> Json {
        obj(vec![
            ("vertex_count", num(self.vertex_count as f64)),
            ("threshold", num(f64::from(self.threshold))),
            ("max_influences", num(self.max_influences as f64)),
            ("uncovered_count", num(self.uncovered.len() as f64)),
            ("uncovered_fraction", num(self.uncovered_fraction())),
            ("over_limit_count", num(self.over_limit.len() as f64)),
            ("over_limit_fraction", num(self.over_limit_fraction())),
            ("uncovered_sample", index_sample(&self.uncovered)),
            ("over_limit_sample", index_sample(&self.over_limit)),
        ])
    }
}

/// Count under-covered and over-spread vertices. Duplicate bone entries on one
/// vertex are summed first; non-finite or negative weights are ignored.
pub fn active_support(
    weights: &[VertexWeights],
    threshold: f32,
    max_influences: usize,
) -> ActiveSupport {
    let mut uncovered = Vec::new();
    let mut over_limit = Vec::new();
    for (i, w) in weights.iter().enumerate() {
        let mut merged: HashMap<&str, f64> = HashMap::new();
        for (name, value) in w {
            if value.is_finite() && *value > 0.0 {
                *merged.entry(name.as_str()).or_insert(0.0) += f64::from(*value);
            }
        }
        let active = merged
            .values()
            .filter(|v| **v >= f64::from(threshold))
            .count();
        if active == 0 {
            uncovered.push(i);
        }
        if active > max_influences {
            over_limit.push(i);
        }
    }
    ActiveSupport {
        vertex_count: weights.len(),
        threshold,
        max_influences,
        uncovered,
        over_limit,
    }
}

// ---------------------------------------------------------------------------
// Solid voxelization + bone containment
// ---------------------------------------------------------------------------

/// Solid occupancy grid: `true` cells are on the surface or enclosed by it.
#[derive(Debug, Clone)]
pub struct VoxelGrid {
    pub origin: Vec3,
    pub cell: f32,
    pub dims: [usize; 3],
    pub solid: Vec<bool>,
    pub surface_cells: usize,
    pub solid_cells: usize,
}

impl VoxelGrid {
    fn index(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.dims[1] + y) * self.dims[0] + x
    }

    fn cell_of(&self, p: Vec3) -> Option<[usize; 3]> {
        let rel = [
            (p.x - self.origin.x) / self.cell,
            (p.y - self.origin.y) / self.cell,
            (p.z - self.origin.z) / self.cell,
        ];
        let mut out = [0usize; 3];
        for axis in 0..3 {
            let c = rel[axis].floor();
            if !c.is_finite() || c < 0.0 || c >= self.dims[axis] as f32 {
                return None;
            }
            out[axis] = c as usize;
        }
        Some(out)
    }

    /// Whether a world-space point lies in a solid cell.
    pub fn contains(&self, p: Vec3) -> bool {
        self.cell_of(p)
            .map(|[x, y, z]| self.solid[self.index(x, y, z)])
            .unwrap_or(false)
    }

    /// True when the flood fill found enclosed cells beyond the surface shell,
    /// i.e. the mesh behaved as watertight at this resolution.
    pub fn has_interior(&self) -> bool {
        self.solid_cells > self.surface_cells
    }
}

/// Voxelize a triangle mesh as a solid. `resolution` cells span the longest
/// bounding-box axis (clamped to 8..=256); one empty cell pads every side so
/// the exterior flood fill always starts outside the mesh.
pub fn voxelize_solid(
    positions: &[Vec3],
    triangles: &[[usize; 3]],
    resolution: usize,
) -> Result<VoxelGrid, String> {
    if positions.is_empty() || triangles.is_empty() {
        return Err("voxelization needs at least one triangle".into());
    }
    if !(8..=256).contains(&resolution) {
        return Err("voxel resolution must be in 8..=256".into());
    }
    for (i, p) in positions.iter().enumerate() {
        if !p.is_finite() {
            return Err(format!("positions[{i}] must be finite"));
        }
    }
    for (i, t) in triangles.iter().enumerate() {
        if t.iter().any(|&v| v >= positions.len()) {
            return Err(format!("triangles[{i}] vertex index out of range"));
        }
    }
    let mut lo = positions[0];
    let mut hi = positions[0];
    for p in positions {
        lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
        hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
    }
    let extent = hi - lo;
    let longest = extent.x.max(extent.y).max(extent.z);
    if !(longest.is_finite() && longest > 0.0) {
        return Err("mesh bounding box must have positive finite extent".into());
    }
    let cell = longest / resolution as f32;
    let origin = lo - Vec3::new(cell, cell, cell);
    let dims = [
        (extent.x / cell).ceil() as usize + 3,
        (extent.y / cell).ceil() as usize + 3,
        (extent.z / cell).ceil() as usize + 3,
    ];
    let total = dims[0] * dims[1] * dims[2];
    let mut grid = VoxelGrid {
        origin,
        cell,
        dims,
        solid: vec![false; total],
        surface_cells: 0,
        solid_cells: 0,
    };
    let mut surface = vec![false; total];
    // Rasterize each triangle with barycentric samples spaced <= half a cell.
    for t in triangles {
        let (a, b, c) = (positions[t[0]], positions[t[1]], positions[t[2]]);
        let longest_edge = (b - a).length().max((c - b).length()).max((a - c).length());
        let steps = ((longest_edge / (cell * 0.5)).ceil() as usize).clamp(1, 4096);
        for i in 0..=steps {
            for j in 0..=(steps - i) {
                let u = i as f32 / steps as f32;
                let v = j as f32 / steps as f32;
                let p = a + (b - a) * u + (c - a) * v;
                if let Some([x, y, z]) = grid.cell_of(p) {
                    surface[grid.index(x, y, z)] = true;
                }
            }
        }
    }
    // Flood the exterior from the padded corner with 6-connectivity.
    let mut exterior = vec![false; total];
    let mut queue = VecDeque::new();
    exterior[0] = true;
    queue.push_back([0usize, 0usize, 0usize]);
    while let Some([x, y, z]) = queue.pop_front() {
        let neighbors = [
            (x.wrapping_sub(1), y, z),
            (x + 1, y, z),
            (x, y.wrapping_sub(1), z),
            (x, y + 1, z),
            (x, y, z.wrapping_sub(1)),
            (x, y, z + 1),
        ];
        for (nx, ny, nz) in neighbors {
            if nx >= dims[0] || ny >= dims[1] || nz >= dims[2] {
                continue;
            }
            let idx = grid.index(nx, ny, nz);
            if !exterior[idx] && !surface[idx] {
                exterior[idx] = true;
                queue.push_back([nx, ny, nz]);
            }
        }
    }
    for (solid, outside) in grid.solid.iter_mut().zip(&exterior) {
        *solid = !outside;
    }
    grid.surface_cells = surface.iter().filter(|s| **s).count();
    grid.solid_cells = grid.solid.iter().filter(|s| **s).count();
    Ok(grid)
}

#[derive(Debug, Clone, PartialEq)]
pub struct BoneContainment {
    pub name: String,
    /// Fraction of samples along the bone that fall inside the solid mesh.
    pub inside_fraction: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ContainmentReport {
    pub resolution: usize,
    pub watertight: bool,
    pub bones: Vec<BoneContainment>,
    pub mean_inside: f64,
    pub min_inside: f64,
}

impl ContainmentReport {
    /// Bones whose inside fraction is below `min_fraction`, sorted by name.
    pub fn bones_below(&self, min_fraction: f64) -> Vec<&BoneContainment> {
        let mut out: Vec<_> = self
            .bones
            .iter()
            .filter(|b| b.inside_fraction < min_fraction)
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }
    pub fn to_json(&self) -> Json {
        obj(vec![
            ("resolution", num(self.resolution as f64)),
            ("watertight", Json::Bool(self.watertight)),
            ("mean_inside", num(self.mean_inside)),
            ("min_inside", num(self.min_inside)),
            (
                "bones",
                Json::Arr(
                    self.bones
                        .iter()
                        .map(|b| {
                            obj(vec![
                                ("name", Json::s(&b.name)),
                                ("inside_fraction", num(b.inside_fraction)),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }
}

/// Sample `BONE_SAMPLES` segment midpoints along every bone and test them
/// against the solid voxel grid.
pub fn bone_containment(
    grid: &VoxelGrid,
    resolution: usize,
    bones: &[MetricBone],
) -> ContainmentReport {
    let mut out = Vec::with_capacity(bones.len());
    for b in bones {
        let inside = (0..BONE_SAMPLES)
            .filter(|&i| {
                let t = (i as f32 + 0.5) / BONE_SAMPLES as f32;
                grid.contains(b.head.lerp(b.tail, t))
            })
            .count();
        out.push(BoneContainment {
            name: b.name.clone(),
            inside_fraction: inside as f64 / BONE_SAMPLES as f64,
        });
    }
    let mean = if out.is_empty() {
        1.0
    } else {
        out.iter().map(|b| b.inside_fraction).sum::<f64>() / out.len() as f64
    };
    let min = out.iter().map(|b| b.inside_fraction).fold(1.0f64, f64::min);
    ContainmentReport {
        resolution,
        watertight: grid.has_interior(),
        bones: out,
        mean_inside: mean,
        min_inside: min,
    }
}

// ---------------------------------------------------------------------------
// Deformation smoothness (LBS edge stretch under test poses)
// ---------------------------------------------------------------------------

/// Rotate `bone` (and all its descendants) about its head.
#[derive(Debug, Clone, PartialEq)]
pub struct TestPose {
    pub bone: String,
    pub axis: Vec3,
    pub angle: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PoseStretch {
    pub bone: String,
    /// max(len'/len, len/len') over all edges; 1.0 means rigid.
    pub max_stretch: f64,
    pub worst_edge: Option<[usize; 2]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StretchReport {
    pub poses: Vec<PoseStretch>,
    pub max_stretch: f64,
    pub worst_pose: Option<String>,
    /// Weight entries naming bones that are not in the skeleton (left static).
    pub unknown_bones: Vec<String>,
}

impl StretchReport {
    pub fn to_json(&self) -> Json {
        obj(vec![
            ("max_stretch", num(self.max_stretch)),
            (
                "worst_pose",
                self.worst_pose
                    .as_deref()
                    .map(Json::s)
                    .unwrap_or(Json::Null),
            ),
            (
                "unknown_bones",
                Json::Arr(self.unknown_bones.iter().map(|s| Json::s(s)).collect()),
            ),
            (
                "poses",
                Json::Arr(
                    self.poses
                        .iter()
                        .map(|p| {
                            obj(vec![
                                ("bone", Json::s(&p.bone)),
                                ("max_stretch", num(p.max_stretch)),
                                (
                                    "worst_edge",
                                    p.worst_edge
                                        .map(|[a, b]| Json::Arr(vec![num(a as f64), num(b as f64)]))
                                        .unwrap_or(Json::Null),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }
}

/// One test pose per bone that has a parent in `bones`: rotate it by `angle`
/// radians about its local X axis (perpendicular to the bone), the axis
/// knees, elbows and spines bend around in the default bone frame.
pub fn default_test_poses(bones: &[MetricBone], angle: f32) -> Vec<TestPose> {
    let names: HashSet<&str> = bones.iter().map(|b| b.name.as_str()).collect();
    bones
        .iter()
        .filter(|b| b.parent.as_deref().is_some_and(|p| names.contains(p)))
        .map(|b| {
            let (x, _, _) = bone_frame(b.head, b.tail, Vec3::new(0.0, 0.0, 1.0));
            TestPose {
                bone: b.name.clone(),
                axis: x,
                angle,
            }
        })
        .collect()
}

/// Unique undirected edges of a triangle list, sorted.
pub fn triangle_edges(triangles: &[[usize; 3]]) -> Vec<[usize; 2]> {
    let mut set = HashSet::new();
    for t in triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if a != b {
                set.insert([a.min(b), a.max(b)]);
            }
        }
    }
    let mut out: Vec<_> = set.into_iter().collect();
    out.sort_unstable();
    out
}

fn descendants(bones: &[MetricBone], root: &str) -> HashSet<String> {
    let mut children: HashMap<&str, Vec<&str>> = HashMap::new();
    for b in bones {
        if let Some(p) = b.parent.as_deref() {
            children.entry(p).or_default().push(b.name.as_str());
        }
    }
    let mut out = HashSet::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if out.insert(n.to_string()) {
            if let Some(c) = children.get(n) {
                stack.extend(c.iter().copied());
            }
        }
    }
    out
}

/// Linear-blend-skin `positions` under one test pose: `bone` and its
/// descendants rotate about its head, and each vertex follows the fraction of
/// its (normalized) weight held by those bones.
pub fn pose_positions(
    positions: &[Vec3],
    weights: &[VertexWeights],
    bones: &[MetricBone],
    bone: &MetricBone,
    pose: &TestPose,
) -> Vec<Vec3> {
    let moved = descendants(bones, &bone.name);
    let rot = Quat::from_axis_angle(pose.axis, pose.angle).to_mat4();
    let pivot = bone.head;
    positions
        .iter()
        .zip(weights)
        .map(|(&p, w)| {
            let total: f32 = w
                .iter()
                .filter(|(_, v)| v.is_finite() && *v > 0.0)
                .map(|(_, v)| *v)
                .sum();
            if total <= 0.0 {
                return p;
            }
            let moved_weight: f32 = w
                .iter()
                .filter(|(n, v)| v.is_finite() && *v > 0.0 && moved.contains(n))
                .map(|(_, v)| *v)
                .sum::<f32>()
                / total;
            let rotated = pivot + rot.mul_vec3(p - pivot);
            p.lerp(rotated, moved_weight)
        })
        .collect()
}

/// Linear-blend-skin every test pose and report the worst edge stretch.
pub fn deformation_stretch(
    positions: &[Vec3],
    edges: &[[usize; 2]],
    weights: &[VertexWeights],
    bones: &[MetricBone],
    poses: &[TestPose],
) -> Result<StretchReport, String> {
    if weights.len() != positions.len() {
        return Err(format!(
            "weights ({}) must match positions ({})",
            weights.len(),
            positions.len()
        ));
    }
    if let Some(i) = edges
        .iter()
        .position(|e| e[0] >= positions.len() || e[1] >= positions.len())
    {
        return Err(format!("edges[{i}] vertex index out of range"));
    }
    let known: HashSet<&str> = bones.iter().map(|b| b.name.as_str()).collect();
    let mut unknown: Vec<String> = weights
        .iter()
        .flatten()
        .filter(|(n, _)| !known.contains(n.as_str()))
        .map(|(n, _)| n.clone())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    unknown.sort();
    let mut report = StretchReport {
        poses: Vec::with_capacity(poses.len()),
        max_stretch: 1.0,
        worst_pose: None,
        unknown_bones: unknown,
    };
    for pose in poses {
        let Some(bone) = bones.iter().find(|b| b.name == pose.bone) else {
            return Err(format!("test pose bone '{}' not in skeleton", pose.bone));
        };
        if !(pose.axis.is_finite() && pose.axis.length() > 1e-6 && pose.angle.is_finite()) {
            return Err(format!(
                "test pose for '{}' needs a finite axis and angle",
                pose.bone
            ));
        }
        let posed = pose_positions(positions, weights, bones, bone, pose);
        let mut worst = PoseStretch {
            bone: pose.bone.clone(),
            max_stretch: 1.0,
            worst_edge: None,
        };
        for &[a, b] in edges {
            let rest = f64::from((positions[a] - positions[b]).length());
            if rest <= 1e-9 {
                continue;
            }
            let now = f64::from((posed[a] - posed[b]).length()).max(1e-12);
            let ratio = (now / rest).max(rest / now);
            if ratio > worst.max_stretch {
                worst.max_stretch = ratio;
                worst.worst_edge = Some([a, b]);
            }
        }
        if worst.max_stretch > report.max_stretch {
            report.max_stretch = worst.max_stretch;
            report.worst_pose = Some(worst.bone.clone());
        }
        report.poses.push(worst);
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// Skeleton Chamfer distances (J2J / J2B / B2B)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct ChamferReport {
    pub j2j: f64,
    pub j2b: f64,
    pub b2b: f64,
    /// Reference bounding-box diagonal used for the normalized values.
    pub scale: f64,
}

impl ChamferReport {
    pub fn j2j_normalized(&self) -> f64 {
        self.j2j / self.scale
    }
    pub fn to_json(&self) -> Json {
        obj(vec![
            ("j2j", num(self.j2j)),
            ("j2b", num(self.j2b)),
            ("b2b", num(self.b2b)),
            ("reference_diagonal", num(self.scale)),
            ("j2j_normalized", num(self.j2j_normalized())),
            ("j2b_normalized", num(self.j2b / self.scale)),
            ("b2b_normalized", num(self.b2b / self.scale)),
        ])
    }
}

fn joints(bones: &[MetricBone]) -> Vec<Vec3> {
    let mut out: Vec<Vec3> = Vec::new();
    for b in bones {
        for p in [b.head, b.tail] {
            if !out.iter().any(|q| (*q - p).length() <= 1e-6) {
                out.push(p);
            }
        }
    }
    out
}

fn point_segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ab = b - a;
    let len2 = ab.length_squared();
    let t = if len2 <= 0.0 {
        0.0
    } else {
        ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
    };
    f64::from((p - (a + ab * t)).length())
}

fn mean_nearest(from: &[Vec3], to: &[Vec3]) -> f64 {
    from.iter()
        .map(|p| {
            to.iter()
                .map(|q| f64::from((*p - *q).length()))
                .fold(f64::INFINITY, f64::min)
        })
        .sum::<f64>()
        / from.len() as f64
}

fn mean_point_to_bones(from: &[Vec3], bones: &[MetricBone]) -> f64 {
    from.iter()
        .map(|p| {
            bones
                .iter()
                .map(|b| point_segment_distance(*p, b.head, b.tail))
                .fold(f64::INFINITY, f64::min)
        })
        .sum::<f64>()
        / from.len() as f64
}

fn bone_samples(bones: &[MetricBone]) -> Vec<Vec3> {
    bones
        .iter()
        .flat_map(|b| {
            (0..=BONE_SAMPLES).map(move |i| b.head.lerp(b.tail, i as f32 / BONE_SAMPLES as f32))
        })
        .collect()
}

/// Symmetric Chamfer distances between two skeletons in the same space.
pub fn skeleton_chamfer(
    candidate: &[MetricBone],
    reference: &[MetricBone],
) -> Result<ChamferReport, String> {
    if candidate.is_empty() || reference.is_empty() {
        return Err("both skeletons need at least one bone".into());
    }
    let ja = joints(candidate);
    let jb = joints(reference);
    let j2j = 0.5 * (mean_nearest(&ja, &jb) + mean_nearest(&jb, &ja));
    let j2b = 0.5 * (mean_point_to_bones(&ja, reference) + mean_point_to_bones(&jb, candidate));
    let sa = bone_samples(candidate);
    let sb = bone_samples(reference);
    let b2b = 0.5 * (mean_nearest(&sa, &sb) + mean_nearest(&sb, &sa));
    let mut lo = jb[0];
    let mut hi = jb[0];
    for p in &jb {
        lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
        hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
    }
    let scale = f64::from((hi - lo).length()).max(1e-9);
    Ok(ChamferReport {
        j2j,
        j2b,
        b2b,
        scale,
    })
}

// ---------------------------------------------------------------------------
// Combined evaluation (MCP `evaluate_skinning`)
// ---------------------------------------------------------------------------

/// Thresholds used by the auditor gates G7..G10.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricThresholds {
    pub max_influences: usize,
    pub max_uncovered_fraction: f64,
    pub max_over_limit_fraction: f64,
    pub min_bone_inside: f64,
    pub max_edge_stretch: f64,
    pub pose_angle: f32,
    pub max_j2j_normalized: f64,
    pub voxel_resolution: usize,
}

impl Default for MetricThresholds {
    fn default() -> Self {
        MetricThresholds {
            max_influences: 4,
            max_uncovered_fraction: 0.0,
            max_over_limit_fraction: 0.0,
            min_bone_inside: 0.5,
            max_edge_stretch: 2.0,
            pose_angle: std::f32::consts::FRAC_PI_4,
            max_j2j_normalized: 0.05,
            voxel_resolution: DEFAULT_VOXEL_RESOLUTION,
        }
    }
}

impl MetricThresholds {
    /// Override defaults from an optional JSON object.
    pub fn from_json(v: Option<&Json>) -> Result<MetricThresholds, String> {
        let mut t = MetricThresholds::default();
        let Some(v) = v else { return Ok(t) };
        if v.as_obj().is_none() {
            return Err("thresholds must be an object".into());
        }
        let number = |key: &str| -> Result<Option<f64>, String> {
            match v.get(key) {
                None => Ok(None),
                Some(Json::Num(n)) if n.is_finite() && *n >= 0.0 => Ok(Some(*n)),
                _ => Err(format!(
                    "thresholds.{key} must be a finite non-negative number"
                )),
            }
        };
        let integer = |key: &str, lo: f64, hi: f64| -> Result<Option<usize>, String> {
            match number(key)? {
                None => Ok(None),
                Some(n) if n.fract() == 0.0 && (lo..=hi).contains(&n) => Ok(Some(n as usize)),
                Some(_) => Err(format!(
                    "thresholds.{key} must be an integer in {lo}..={hi}"
                )),
            }
        };
        if let Some(n) = integer("max_influences", 1.0, 32.0)? {
            t.max_influences = n;
        }
        if let Some(n) = integer("voxel_resolution", 8.0, 256.0)? {
            t.voxel_resolution = n;
        }
        if let Some(n) = number("max_uncovered_fraction")? {
            t.max_uncovered_fraction = n;
        }
        if let Some(n) = number("max_over_limit_fraction")? {
            t.max_over_limit_fraction = n;
        }
        if let Some(n) = number("min_bone_inside")? {
            t.min_bone_inside = n;
        }
        if let Some(n) = number("max_edge_stretch")? {
            t.max_edge_stretch = n;
        }
        if let Some(n) = number("pose_angle")? {
            t.pose_angle = n as f32;
        }
        if let Some(n) = number("max_j2j_normalized")? {
            t.max_j2j_normalized = n;
        }
        Ok(t)
    }
}

/// Mesh geometry for mesh-dependent metrics.
#[derive(Debug, Clone, Default)]
pub struct MetricMesh {
    pub positions: Vec<Vec3>,
    pub triangles: Vec<[usize; 3]>,
}

// ---------------------------------------------------------------------------
// JSON parsing helpers shared with the MCP layer
// ---------------------------------------------------------------------------

fn parse_vec3(v: &Json, label: &str) -> Result<Vec3, String> {
    let a = v
        .as_arr()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("{label} must be an array of 3 numbers"))?;
    let mut out = [0.0f32; 3];
    for (i, x) in a.iter().enumerate() {
        let n = x
            .as_f64()
            .ok_or_else(|| format!("{label}[{i}] must be a number"))?;
        out[i] = n as f32;
        if !out[i].is_finite() {
            return Err(format!(
                "{label}[{i}] must be finite and representable as f32"
            ));
        }
    }
    Ok(Vec3::new(out[0], out[1], out[2]))
}

/// Parse `{"positions": [[x,y,z],...], "triangles": [[a,b,c],...]}`.
pub fn parse_mesh(v: &Json) -> Result<MetricMesh, String> {
    let positions = v
        .get("positions")
        .and_then(Json::as_arr)
        .ok_or("mesh.positions must be an array")?
        .iter()
        .enumerate()
        .map(|(i, p)| parse_vec3(p, &format!("mesh.positions[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    let tris = v
        .get("triangles")
        .and_then(Json::as_arr)
        .ok_or("mesh.triangles must be an array")?;
    let mut triangles = Vec::with_capacity(tris.len());
    for (i, t) in tris.iter().enumerate() {
        let a = t
            .as_arr()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| format!("mesh.triangles[{i}] must have 3 indices"))?;
        let mut idx = [0usize; 3];
        for (j, x) in a.iter().enumerate() {
            let n = x.as_f64().unwrap_or(-1.0);
            if !(n.fract() == 0.0 && n >= 0.0 && n < positions.len() as f64) {
                return Err(format!(
                    "mesh.triangles[{i}][{j}] must be a vertex index in range"
                ));
            }
            idx[j] = n as usize;
        }
        triangles.push(idx);
    }
    Ok(MetricMesh {
        positions,
        triangles,
    })
}

/// Parse per-vertex `[[bone, weight], ...]` arrays.
pub fn parse_weights(v: &Json) -> Result<Vec<VertexWeights>, String> {
    let arr = v
        .as_arr()
        .ok_or("'weights' must be an array of per-vertex [[bone, weight], ...] arrays")?;
    let mut out = Vec::with_capacity(arr.len());
    for (vi, vert) in arr.iter().enumerate() {
        let pairs = vert
            .as_arr()
            .ok_or_else(|| format!("weights[{vi}] must be an array"))?;
        let mut vw = Vec::with_capacity(pairs.len());
        for p in pairs {
            let pa = p
                .as_arr()
                .filter(|a| a.len() == 2)
                .ok_or_else(|| format!("weights[{vi}] item must be [bone, weight]"))?;
            let bone = pa[0]
                .as_str()
                .ok_or_else(|| format!("weights[{vi}] bone must be a string"))?;
            let w = pa[1]
                .as_f64()
                .ok_or_else(|| format!("weights[{vi}] weight must be a number"))?;
            vw.push((bone.to_string(), w as f32));
        }
        out.push(vw);
    }
    Ok(out)
}

/// Parse `[{"name","head","tail","parent"?}, ...]`.
pub fn parse_bones(v: &Json, label: &str) -> Result<Vec<MetricBone>, String> {
    let arr = v
        .as_arr()
        .ok_or_else(|| format!("{label} must be an array of bones"))?;
    let mut names = HashSet::new();
    let mut out = Vec::with_capacity(arr.len());
    for (i, b) in arr.iter().enumerate() {
        let name = b
            .get("name")
            .and_then(Json::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| format!("{label}[{i}].name must be a nonempty string"))?;
        if !names.insert(name.to_string()) {
            return Err(format!("{label}[{i}].name '{name}' is duplicated"));
        }
        out.push(MetricBone {
            name: name.to_string(),
            parent: b.get("parent").and_then(Json::as_str).map(str::to_string),
            head: parse_vec3(
                b.get("head").unwrap_or(&Json::Null),
                &format!("{label}[{i}].head"),
            )?,
            tail: parse_vec3(
                b.get("tail").unwrap_or(&Json::Null),
                &format!("{label}[{i}].tail"),
            )?,
        });
    }
    Ok(out)
}

/// MCP adapter: compute every metric the given inputs allow.
pub fn evaluate_skinning_json(args: &Json) -> Result<Json, String> {
    if args.as_obj().is_none() {
        return Err("evaluate_skinning expects an object".into());
    }
    let t = MetricThresholds::from_json(args.get("thresholds"))?;
    let bones = match args.get("bones") {
        Some(b) => Some(parse_bones(b, "bones")?),
        None => None,
    };
    let weights = match args.get("weights") {
        Some(w) => Some(parse_weights(w)?),
        None => None,
    };
    let mesh = match args.get("mesh") {
        Some(m) => Some(parse_mesh(m)?),
        None => None,
    };
    let reference = match args.get("reference_bones") {
        Some(r) => Some(parse_bones(r, "reference_bones")?),
        None => None,
    };
    let mut out: Vec<(&str, Json)> = Vec::new();
    let mut skipped = Vec::new();
    match &weights {
        Some(w) => out.push((
            "active_support",
            active_support(w, ACTIVE_WEIGHT, t.max_influences).to_json(),
        )),
        None => skipped.push("active_support: needs weights"),
    }
    match (&mesh, &bones) {
        (Some(m), Some(b)) => {
            let grid = voxelize_solid(&m.positions, &m.triangles, t.voxel_resolution)?;
            out.push((
                "bone_containment",
                bone_containment(&grid, t.voxel_resolution, b).to_json(),
            ));
        }
        _ => skipped.push("bone_containment: needs mesh and bones"),
    }
    match (&mesh, &bones, &weights) {
        (Some(m), Some(b), Some(w)) => {
            let poses = default_test_poses(b, t.pose_angle);
            let edges = triangle_edges(&m.triangles);
            out.push((
                "deformation",
                deformation_stretch(&m.positions, &edges, w, b, &poses)?.to_json(),
            ));
        }
        _ => skipped.push("deformation: needs mesh, bones and weights"),
    }
    match (&bones, &reference) {
        (Some(b), Some(r)) => out.push(("chamfer", skeleton_chamfer(b, r)?.to_json())),
        _ => skipped.push("chamfer: needs bones and reference_bones"),
    }
    out.push((
        "skipped",
        Json::Arr(skipped.into_iter().map(Json::s).collect()),
    ));
    Ok(obj(out))
}

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

fn fraction(n: usize, d: usize) -> f64 {
    if d == 0 {
        0.0
    } else {
        n as f64 / d as f64
    }
}

fn obj(pairs: Vec<(&str, Json)>) -> Json {
    Json::obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn num(v: f64) -> Json {
    Json::num(v)
}

fn index_sample(v: &[usize]) -> Json {
    Json::Arr(v.iter().take(32).map(|i| num(*i as f64)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closed box made of 12 triangles spanning [lo, hi].
    pub(crate) fn box_mesh(lo: Vec3, hi: Vec3) -> MetricMesh {
        let p = |x: bool, y: bool, z: bool| {
            Vec3::new(
                if x { hi.x } else { lo.x },
                if y { hi.y } else { lo.y },
                if z { hi.z } else { lo.z },
            )
        };
        let positions = vec![
            p(false, false, false),
            p(true, false, false),
            p(true, true, false),
            p(false, true, false),
            p(false, false, true),
            p(true, false, true),
            p(true, true, true),
            p(false, true, true),
        ];
        let triangles = vec![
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
        ];
        MetricMesh {
            positions,
            triangles,
        }
    }

    fn bone(name: &str, parent: Option<&str>, head: Vec3, tail: Vec3) -> MetricBone {
        MetricBone {
            name: name.into(),
            parent: parent.map(str::to_string),
            head,
            tail,
        }
    }

    /// Ring-segmented tube along +Z with `rings` rings of 8 vertices.
    fn tube(rings: usize) -> (Vec<Vec3>, Vec<[usize; 2]>) {
        let mut pos = Vec::new();
        for r in 0..rings {
            for k in 0..8 {
                let a = k as f32 / 8.0 * std::f32::consts::TAU;
                pos.push(Vec3::new(
                    0.2 * a.cos(),
                    0.2 * a.sin(),
                    r as f32 / (rings - 1) as f32 * 2.0,
                ));
            }
        }
        let mut edges = Vec::new();
        for r in 0..rings {
            for k in 0..8 {
                let i = r * 8 + k;
                edges.push([i, r * 8 + (k + 1) % 8]);
                if r + 1 < rings {
                    edges.push([i, i + 8]);
                }
            }
        }
        (pos, edges)
    }

    #[test]
    fn active_support_counts_uncovered_and_over_limit() {
        let w = vec![
            vec![("a".to_string(), 1.0)],
            vec![("a".to_string(), 0.05), ("b".to_string(), 0.05)],
            (0..5).map(|i| (format!("b{i}"), 0.2)).collect(),
            vec![("a".to_string(), 0.06), ("a".to_string(), 0.06)],
        ];
        let s = active_support(&w, ACTIVE_WEIGHT, 4);
        assert_eq!(s.uncovered, vec![1]);
        assert_eq!(s.over_limit, vec![2]);
        assert!((s.uncovered_fraction() - 0.25).abs() < 1e-12);
    }

    #[test]
    fn voxel_box_is_solid_and_contains_inner_bone() {
        let m = box_mesh(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0));
        let g = voxelize_solid(&m.positions, &m.triangles, 32).unwrap();
        assert!(g.has_interior());
        assert!(g.contains(Vec3::new(0.0, 0.0, 0.0)));
        assert!(!g.contains(Vec3::new(1.5, 0.0, 0.0)));
        let bones = vec![
            bone(
                "in",
                None,
                Vec3::new(0.0, -0.5, 0.0),
                Vec3::new(0.0, 0.5, 0.0),
            ),
            bone(
                "half",
                None,
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
            ),
            bone(
                "out",
                None,
                Vec3::new(3.0, 0.0, 0.0),
                Vec3::new(4.0, 0.0, 0.0),
            ),
        ];
        let r = bone_containment(&g, 32, &bones);
        assert!(r.watertight);
        assert_eq!(r.bones[0].inside_fraction, 1.0);
        assert!((r.bones[1].inside_fraction - 0.5).abs() <= 1.0 / 16.0 + 1e-9);
        assert_eq!(r.bones[2].inside_fraction, 0.0);
        assert_eq!(
            r.bones_below(0.5)
                .iter()
                .map(|b| b.name.as_str())
                .collect::<Vec<_>>(),
            vec!["out"]
        );
    }

    #[test]
    fn open_mesh_is_reported_not_watertight() {
        let mut m = box_mesh(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0));
        m.triangles.truncate(10); // drop one face -> open box
        let g = voxelize_solid(&m.positions, &m.triangles, 16).unwrap();
        assert!(!g.has_interior());
    }

    #[test]
    fn voxelize_rejects_bad_input() {
        assert!(voxelize_solid(&[], &[], 32).is_err());
        let m = box_mesh(Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0));
        assert!(voxelize_solid(&m.positions, &m.triangles, 4).is_err());
        assert!(voxelize_solid(&m.positions, &[[0, 1, 99]], 32).is_err());
    }

    #[test]
    fn smooth_weights_stretch_less_than_hard_weights() {
        let rings = 9;
        let (pos, edges) = tube(rings);
        let bones = vec![
            bone(
                "upper",
                None,
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ),
            bone(
                "lower",
                Some("upper"),
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 0.0, 2.0),
            ),
        ];
        let weights_for = |smooth: bool| -> Vec<VertexWeights> {
            pos.iter()
                .map(|p| {
                    let t = if smooth {
                        ((p.z - 0.75) / 0.5).clamp(0.0, 1.0)
                    } else if p.z >= 1.0 {
                        1.0
                    } else {
                        0.0
                    };
                    let mut w = Vec::new();
                    if t < 1.0 {
                        w.push(("upper".to_string(), 1.0 - t));
                    }
                    if t > 0.0 {
                        w.push(("lower".to_string(), t));
                    }
                    w
                })
                .collect()
        };
        let poses = default_test_poses(&bones, std::f32::consts::FRAC_PI_2);
        assert_eq!(poses.len(), 1);
        let hard = deformation_stretch(&pos, &edges, &weights_for(false), &bones, &poses).unwrap();
        let smooth = deformation_stretch(&pos, &edges, &weights_for(true), &bones, &poses).unwrap();
        assert!(
            hard.max_stretch > smooth.max_stretch,
            "{hard:?} vs {smooth:?}"
        );
        assert!(smooth.max_stretch >= 1.0);
        assert_eq!(hard.worst_pose.as_deref(), Some("lower"));
        // Determinism.
        assert_eq!(
            hard,
            deformation_stretch(&pos, &edges, &weights_for(false), &bones, &poses).unwrap()
        );
    }

    #[test]
    fn rigid_mesh_has_unit_stretch_and_unknown_bones_reported() {
        let (pos, edges) = tube(3);
        let bones = vec![
            bone(
                "a",
                None,
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ),
            bone(
                "b",
                Some("a"),
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 0.0, 2.0),
            ),
        ];
        let w: Vec<VertexWeights> = pos
            .iter()
            .map(|_| vec![("b".to_string(), 1.0), ("ghost".to_string(), 0.0)])
            .collect();
        let r = deformation_stretch(&pos, &edges, &w, &bones, &default_test_poses(&bones, 1.0))
            .unwrap();
        assert!((r.max_stretch - 1.0).abs() < 1e-5);
        assert_eq!(r.unknown_bones, vec!["ghost".to_string()]);
        assert!(deformation_stretch(&pos, &edges, &w[1..], &bones, &[]).is_err());
    }

    #[test]
    fn chamfer_zero_for_identical_and_grows_with_offset() {
        let a = vec![
            bone(
                "a",
                None,
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ),
            bone(
                "b",
                Some("a"),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
            ),
        ];
        let same = skeleton_chamfer(&a, &a).unwrap();
        assert_eq!((same.j2j, same.j2b, same.b2b), (0.0, 0.0, 0.0));
        let shifted: Vec<_> = a
            .iter()
            .map(|b| MetricBone {
                head: b.head + Vec3::new(0.1, 0.0, 0.0),
                tail: b.tail + Vec3::new(0.1, 0.0, 0.0),
                ..b.clone()
            })
            .collect();
        let c = skeleton_chamfer(&shifted, &a).unwrap();
        assert!((c.j2j - 0.1).abs() < 1e-6);
        assert!((c.j2b - 0.1).abs() < 1e-6);
        assert!((c.b2b - 0.1).abs() < 1e-6);
        assert!((c.j2j_normalized() - 0.05).abs() < 1e-6);
        assert!(skeleton_chamfer(&[], &a).is_err());
    }

    #[test]
    fn evaluate_json_reports_and_skips() {
        let args = crate::json::parse(
            r#"{"weights": [[["a", 1.0]]], "bones": [{"name":"a","head":[0,0,0],"tail":[0,1,0]}],
                "reference_bones": [{"name":"r","head":[0,0,0],"tail":[0,1,0]}]}"#,
        )
        .unwrap();
        let out = evaluate_skinning_json(&args).unwrap();
        assert!(out.get("active_support").is_some());
        assert!(out.get("chamfer").is_some());
        assert_eq!(
            out.get("skipped").and_then(Json::as_arr).map(Vec::len),
            Some(2)
        );
        let bad = crate::json::parse(r#"{"thresholds": {"voxel_resolution": 3}}"#).unwrap();
        assert!(evaluate_skinning_json(&bad).is_err());
    }
}
