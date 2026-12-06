// SPDX-License-Identifier: GPL-3.0-or-later
//! Deterministic Smart markers (SPEC section 3). No AI, no guessing from a
//! learned model: markers are placed by the user (or by raycast helpers),
//! projected onto the mesh surface, mirrored for symmetry, and solved
//! geometrically. Fingers are found with a voxel-centroid method.
//!
//! Missing markers fall back to the template's anthropometric proportions
//! (the preset itself), which is the deterministic fallback of SPEC §3.3.

use crate::mathx::{inward_offset, mirror_point, Vec3};
use crate::naming::mirror_name;
use crate::rigdef::RigDef;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub struct Marker {
    /// Joint key, e.g. "elbow.l", "pelvis", or explicit "arm_ref.l#tail".
    pub joint: String,
    /// Surface position in world space.
    pub position: Vec3,
    /// Outward surface normal at the marker.
    pub normal: Vec3,
    /// Full local thickness of the body part at the marker (0 = unknown).
    pub depth: f32,
    pub source_object: String,
    pub locked: bool,
    pub mirrored_from: Option<String>,
}

impl Marker {
    pub fn new(joint: &str, position: Vec3) -> Marker {
        Marker {
            joint: joint.to_string(),
            position,
            normal: Vec3::new(0.0, 0.0, 1.0),
            depth: 0.0,
            source_object: String::new(),
            locked: false,
            mirrored_from: None,
        }
    }
    pub fn side(&self) -> char {
        if self.joint.ends_with(".l") {
            'l'
        } else if self.joint.ends_with(".r") {
            'r'
        } else {
            'x'
        }
    }
    /// Joint center: surface point moved inward by half the local thickness.
    pub fn joint_center(&self) -> Vec3 {
        if self.depth > 0.0 && self.normal.length() > 1e-4 {
            inward_offset(self.position, -self.normal, self.depth * 0.5)
        } else {
            self.position
        }
    }
    pub fn mirrored(&self) -> Marker {
        let mut m = self.clone();
        m.joint = mirror_name(&self.joint);
        m.position = mirror_point(self.position);
        m.normal = mirror_point(self.normal);
        m.mirrored_from = Some(self.joint.clone());
        if let Some(src) = &self.mirrored_from {
            m.mirrored_from = Some(src.clone());
        }
        m
    }
}

/// Mirror `.l` markers to `.r` (for symmetric models; SPEC §3.1 "Mirror").
pub fn mirror_markers(markers: &[Marker]) -> Vec<Marker> {
    let mut out = markers.to_vec();
    for m in markers {
        if m.side() == 'l' {
            out.push(m.mirrored());
        }
    }
    out
}

/// Ray-triangle intersection (Möller–Trumbore). Returns (t, barycentric u, v).
pub fn ray_triangle(origin: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<(f32, f32, f32)> {
    let e1 = b - a;
    let e2 = c - a;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    let tv = origin - a;
    let u = tv.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = tv.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    if t < 0.0 {
        return None;
    }
    Some((t, u, v))
}

/// Project a marker ray onto a triangle mesh: closest hit point + face normal
/// oriented against the ray. This is the host-independent core of
/// "Add <joint> places the marker on the surface via raycast" (SPEC §3.1).
pub fn project_ray_to_mesh(
    origin: Vec3,
    dir: Vec3,
    triangles: &[[Vec3; 3]],
) -> Option<(Vec3, Vec3, f32)> {
    let mut best: Option<(f32, Vec3, Vec3)> = None;
    for tri in triangles {
        if let Some((t, _, _)) = ray_triangle(origin, dir, tri[0], tri[1], tri[2]) {
            if best.as_ref().map(|(bt, _, _)| t < *bt).unwrap_or(true) {
                let point = origin + dir * t;
                let mut normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
                if normal.length() > 1e-8 {
                    normal = normal.normalized();
                    if normal.dot(dir) > 0.0 {
                        normal = -normal;
                    }
                }
                best = Some((t, point, normal));
            }
        }
    }
    best.map(|(t, p, n)| (p, n, t))
}

/// Estimate local thickness: cast from just inside the surface along
/// -normal and measure the distance to the exit hit.
pub fn estimate_thickness(surface: Vec3, outward_normal: Vec3, triangles: &[[Vec3; 3]]) -> f32 {
    let origin = surface - outward_normal.normalized() * 1e-3;
    match project_ray_to_mesh(origin, -outward_normal, triangles) {
        Some((_exit, _, dist)) => dist.max(0.0),
        None => 0.0,
    }
}

/// Which (reference bone, endpoint) pairs a joint key drives in the human
/// template. Explicit keys of the form `<bone>#head|#tail` always work.
fn endpoints_for_joint(joint: &str) -> Vec<(String, bool)> {
    // bool: true = tail endpoint, false = head endpoint
    if let Some((bone, end)) = joint.split_once('#') {
        return vec![(bone.to_string(), end == "tail")];
    }
    let side = if joint.ends_with(".l") {
        ".l"
    } else if joint.ends_with(".r") {
        ".r"
    } else {
        ".x"
    };
    let base = joint
        .trim_end_matches(".l")
        .trim_end_matches(".r")
        .trim_end_matches(".x");
    let pairs: Vec<(&str, bool)> = match base {
        "pelvis" => vec![("root_ref", false)],
        "navel" | "waist" => vec![("root_ref", true), ("spine_01_ref", false)],
        "chest_low" => vec![("spine_02_ref", false)],
        "chest" => vec![("spine_02_ref", true), ("spine_03_ref", false)],
        "neck_base" => vec![("spine_03_ref", true), ("neck_ref", false)],
        "head_base" => vec![("neck_ref", true), ("head_ref", false)],
        "head_top" => vec![("head_ref", true)],
        "shoulder" => vec![("shoulder_ref", true), ("arm_ref", false)],
        "elbow" => vec![("arm_ref", true), ("forearm_ref", false)],
        "wrist" => vec![("forearm_ref", true), ("hand_ref", false)],
        "hand_end" => vec![("hand_ref", true)],
        "hip" => vec![("thigh_ref", false)],
        "knee" => vec![("thigh_ref", true), ("leg_ref", false)],
        "ankle" => vec![("leg_ref", true), ("foot_ref", false)],
        "ball" => vec![("foot_ref", true), ("toes_ref", false)],
        "toe_tip" => vec![("toes_ref", true)],
        _ => vec![],
    };
    pairs
        .into_iter()
        .map(|(b, tail)| (format!("{b}{side}"), tail))
        .collect()
}

/// Solve a template rig from markers: every driven endpoint moves to the
/// marker's joint center; undriven endpoints keep template proportions.
/// Endpoints shared by two bones are written consistently (bone B's head
/// follows bone A's tail when both are driven by the same marker).
pub fn solve_body(template: &RigDef, markers: &[Marker]) -> RigDef {
    let mut solved = template.clone();
    // Joint key -> joint center (locked markers win over mirrored ones).
    let mut centers: HashMap<String, Vec3> = HashMap::new();
    for m in markers {
        centers
            .entry(m.joint.clone())
            .and_modify(|v| {
                if m.locked {
                    *v = m.joint_center();
                }
            })
            .or_insert_with(|| m.joint_center());
    }

    let mut drives: HashMap<(String, bool), Vec3> = HashMap::new();
    for (joint, center) in &centers {
        for ep in endpoints_for_joint(joint) {
            drives.insert(ep, *center);
        }
    }

    for bone in solved.bones.iter_mut() {
        if let Some(p) = drives.get(&(bone.name.clone(), false)) {
            bone.head = *p;
        }
        if let Some(p) = drives.get(&(bone.name.clone(), true)) {
            bone.tail = *p;
        }
    }
    // Keep chained bones connected: if a bone's tail moved but the child
    // head was not driven directly, pull the child head along.
    let mut by_name: HashMap<String, Vec3> = HashMap::new();
    for b in &solved.bones {
        by_name.insert(b.name.clone(), b.tail);
    }
    let parents: Vec<(String, Option<String>)> = solved
        .bones
        .iter()
        .map(|b| (b.name.clone(), b.parent.clone()))
        .collect();
    let mut tails: HashMap<String, Vec3> = by_name.clone();
    for b in solved.bones.iter_mut() {
        if let Some(parent) = &b.parent {
            if drives.contains_key(&(b.name.clone(), false)) {
                continue;
            }
            if let Some(parent_tail) = tails.get(parent) {
                // Only follow if the parent tail was driven by a marker.
                if drives.values().any(|v| *v == *parent_tail) {
                    b.head = *parent_tail;
                }
            }
        }
        tails.insert(b.name.clone(), b.tail);
    }
    let _ = parents;
    solved
}

// ---------------------------------------------------------------------------
// Voxel-centroid finger detection (SPEC §3.3)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct FingerCandidate {
    pub centroid: Vec3,
    /// Point of the component farthest from the hand origin (the fingertip).
    pub tip: Vec3,
    pub direction: Vec3,
    pub voxel_count: usize,
    pub is_thumb: bool,
}

fn cell_of(p: Vec3, voxel: f32) -> (i32, i32, i32) {
    (
        (p.x / voxel).floor() as i32,
        (p.y / voxel).floor() as i32,
        (p.z / voxel).floor() as i32,
    )
}

/// Detect fingers from hand-surface points: voxelize, find connected
/// components (26-neighborhood), take up to five largest, and report
/// centroid/tip/direction per finger. The thumb is flagged as the component
/// whose tip direction deviates most from the average finger direction
/// (deterministic heuristic; hosts may override by locking markers).
pub fn detect_fingers(points: &[Vec3], voxel_size: f32, hand_origin: Vec3) -> Vec<FingerCandidate> {
    if points.is_empty() || voxel_size <= 0.0 {
        return Vec::new();
    }
    let mut cells: HashMap<(i32, i32, i32), Vec<Vec3>> = HashMap::new();
    for p in points {
        cells.entry(cell_of(*p, voxel_size)).or_default().push(*p);
    }
    let cell_keys: std::collections::HashSet<(i32, i32, i32)> = cells.keys().copied().collect();

    let mut visited: std::collections::HashSet<(i32, i32, i32)> = std::collections::HashSet::new();
    let mut components: Vec<Vec<(i32, i32, i32)>> = Vec::new();
    for start in &cell_keys {
        if visited.contains(start) {
            continue;
        }
        let mut stack = vec![*start];
        visited.insert(*start);
        let mut comp = Vec::new();
        while let Some(cell) = stack.pop() {
            comp.push(cell);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let n = (cell.0 + dx, cell.1 + dy, cell.2 + dz);
                        if cell_keys.contains(&n) && visited.insert(n) {
                            stack.push(n);
                        }
                    }
                }
            }
        }
        components.push(comp);
    }

    components.sort_by_key(|c| std::cmp::Reverse(c.len()));
    let mut fingers: Vec<FingerCandidate> = Vec::new();
    for comp in components.iter().take(5) {
        let mut pts: Vec<Vec3> = Vec::new();
        for cell in comp {
            if let Some(ps) = cells.get(cell) {
                pts.extend_from_slice(ps);
            }
        }
        if pts.is_empty() {
            continue;
        }
        let centroid =
            pts.iter().fold(Vec3::new(0.0, 0.0, 0.0), |a, p| a + *p) * (1.0 / pts.len() as f32);
        let tip = pts
            .iter()
            .max_by(|a, b| {
                (**a - hand_origin)
                    .length_squared()
                    .partial_cmp(&(**b - hand_origin).length_squared())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .copied()
            .unwrap_or(centroid);
        let direction = tip - hand_origin;
        fingers.push(FingerCandidate {
            centroid,
            tip,
            direction: if direction.length() > 1e-6 {
                direction.normalized()
            } else {
                direction
            },
            voxel_count: comp.len(),
            is_thumb: false,
        });
    }

    // Thumb heuristic: direction most deviating from the mean direction.
    if fingers.len() >= 2 {
        let mean = fingers
            .iter()
            .fold(Vec3::new(0.0, 0.0, 0.0), |a, f| a + f.direction)
            * (1.0 / fingers.len() as f32);
        let mut worst: Option<usize> = None;
        let mut worst_dot = f32::MAX;
        for (i, f) in fingers.iter().enumerate() {
            let d = f.direction.dot(mean.normalized());
            if d < worst_dot {
                worst_dot = d;
                worst = Some(i);
            }
        }
        if let Some(i) = worst {
            fingers[i].is_thumb = true;
        }
    }
    fingers
}

/// Joint positions along one finger: slice the component points by their
/// projection on the base->tip axis and take each slice centroid.
pub fn finger_joints(points: &[Vec3], base: Vec3, tip: Vec3, segments: usize) -> Vec<Vec3> {
    if points.is_empty() || segments == 0 {
        return Vec::new();
    }
    let axis = tip - base;
    let len = axis.length();
    if len < 1e-6 {
        return Vec::new();
    }
    let dir = axis.normalized();
    let mut buckets: Vec<Vec<Vec3>> = vec![Vec::new(); segments];
    for p in points {
        let t = ((*p - base).dot(dir) / len).clamp(0.0, 0.9999);
        buckets[(t * segments as f32) as usize].push(*p);
    }
    buckets
        .iter()
        .filter_map(|b| {
            if b.is_empty() {
                None
            } else {
                Some(
                    b.iter().fold(Vec3::new(0.0, 0.0, 0.0), |a, p| a + *p) * (1.0 / b.len() as f32),
                )
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets;

    fn tri_box(center: Vec3, half: f32) -> Vec<[Vec3; 3]> {
        // 12 triangles of an axis-aligned box.
        let c = [
            center + Vec3::new(-half, -half, -half),
            center + Vec3::new(half, -half, -half),
            center + Vec3::new(half, half, -half),
            center + Vec3::new(-half, half, -half),
            center + Vec3::new(-half, -half, half),
            center + Vec3::new(half, -half, half),
            center + Vec3::new(half, half, half),
            center + Vec3::new(-half, half, half),
        ];
        let faces = [
            (0, 1, 2),
            (0, 2, 3), // bottom
            (4, 6, 5),
            (4, 7, 6), // top
            (0, 4, 5),
            (0, 5, 1), // -y
            (2, 6, 7),
            (2, 7, 3), // +y
            (0, 3, 7),
            (0, 7, 4), // -x
            (1, 5, 6),
            (1, 6, 2), // +x
        ];
        faces.iter().map(|f| [c[f.0], c[f.1], c[f.2]]).collect()
    }

    #[test]
    fn ray_project_onto_box() {
        let tris = tri_box(Vec3::new(0.0, 0.0, 0.0), 0.5);
        let hit = project_ray_to_mesh(Vec3::new(0.0, 0.0, 3.0), Vec3::new(0.0, 0.0, -1.0), &tris)
            .unwrap();
        assert!((hit.0.z - 0.5).abs() < 1e-4, "{:?}", hit.0);
        assert!(hit.1.z > 0.9);
        let thickness = estimate_thickness(hit.0, hit.1, &tris);
        assert!((thickness - 1.0).abs() < 1e-3, "thickness={thickness}");
    }

    #[test]
    fn mirror_left_markers() {
        let m = Marker::new("elbow.l", Vec3::new(0.3, 0.0, 1.1));
        let all = mirror_markers(&[m]);
        assert_eq!(all.len(), 2);
        assert_eq!(all[1].joint, "elbow.r");
        assert_eq!(all[1].position.x, -0.3);
    }

    #[test]
    fn solve_moves_driven_joints_only() {
        let template = presets::human("t");
        let mut elbow = Marker::new("elbow.l", Vec3::new(0.40, 0.05, 1.05));
        elbow.depth = 0.0;
        let solved = solve_body(&template, &[elbow]);
        let arm = solved.bone("arm_ref.l").unwrap();
        let fore = solved.bone("forearm_ref.l").unwrap();
        assert_eq!(arm.tail, Vec3::new(0.40, 0.05, 1.05));
        assert_eq!(fore.head, Vec3::new(0.40, 0.05, 1.05));
        // Undriven bones keep template pose.
        assert_eq!(
            solved.bone("head_ref.x").unwrap().head,
            template.bone("head_ref.x").unwrap().head
        );
        assert!(solved.validate().is_empty(), "{:?}", solved.validate());
    }

    #[test]
    fn solve_precision_all_major_joints() {
        // E-02: every driven endpoint lands exactly on its marker center;
        // undriven endpoints keep template proportions.
        let template = crate::presets::human("t");
        let joints: [(&str, [f32; 3]); 8] = [
            ("pelvis", [0.01, 0.0, 0.97]),
            ("elbow.l", [0.40, 0.05, 1.05]),
            ("wrist.r", [-0.38, -0.04, 0.80]),
            ("knee.l", [0.14, -0.07, 0.47]),
            ("ankle.r", [-0.15, 0.01, 0.09]),
            ("head_top", [0.0, -0.01, 1.82]),
            ("shoulder.l", [0.22, 0.0, 1.39]),
            ("ball.r", [-0.15, -0.20, 0.05]),
        ];
        let markers: Vec<Marker> = joints
            .iter()
            .map(|(j, p)| Marker::new(j, Vec3::new(p[0], p[1], p[2])))
            .collect();
        let solved = solve_body(&template, &markers);
        assert!(solved.validate().is_empty(), "{:?}", solved.validate());
        let expect = |bone: &str, tail: bool, wanted: [f32; 3]| {
            let b = solved
                .bone(bone)
                .unwrap_or_else(|| panic!("missing {bone}"));
            let got = if tail { b.tail } else { b.head };
            let want = Vec3::new(wanted[0], wanted[1], wanted[2]);
            assert!(
                (got - want).length() < 1e-4,
                "{bone} tail={tail}: got {got:?} want {want:?}"
            );
        };
        expect("root_ref.x", false, [0.01, 0.0, 0.97]);
        expect("arm_ref.l", true, [0.40, 0.05, 1.05]);
        expect("forearm_ref.r", true, [-0.38, -0.04, 0.80]);
        expect("thigh_ref.l", true, [0.14, -0.07, 0.47]);
        expect("leg_ref.r", true, [-0.15, 0.01, 0.09]);
        expect("head_ref.x", true, [0.0, -0.01, 1.82]);
        expect("arm_ref.l", false, [0.22, 0.0, 1.39]);
        expect("foot_ref.r", true, [-0.15, -0.20, 0.05]);
        // Undriven template values unchanged (e.g. spine_02 head).
        assert_eq!(
            solved.bone("spine_02_ref.x").unwrap().head,
            template.bone("spine_02_ref.x").unwrap().head
        );
    }

    #[test]
    fn solve_explicit_endpoints_on_dog_template() {
        let template = crate::presets::dog("rex");
        let marker = Marker::new("hind_leg_ref.l#tail", Vec3::new(0.13, 0.3, 0.1));
        let solved = solve_body(&template, &[marker]);
        assert_eq!(
            solved.bone("hind_leg_ref.l").unwrap().tail,
            Vec3::new(0.13, 0.3, 0.1)
        );
    }

    #[test]
    fn finger_detection_synthetic_hand() {
        // Five separated finger clusters hanging below a palm origin.
        let origin = Vec3::new(0.0, 0.0, 0.0);
        let mut points = Vec::new();
        let bases = [
            Vec3::new(-0.06, -0.05, -0.05), // thumb-ish (forward + angled)
            Vec3::new(-0.03, 0.0, -0.02),
            Vec3::new(-0.01, 0.0, -0.01),
            Vec3::new(0.01, 0.0, -0.02),
            Vec3::new(0.03, 0.0, -0.03),
        ];
        for (i, base) in bases.iter().enumerate() {
            for k in 0..20 {
                let t = k as f32 / 20.0;
                let dir = if i == 0 {
                    Vec3::new(-0.5, -0.7, -0.5)
                } else {
                    Vec3::new(0.0, 0.0, -1.0)
                }
                .normalized();
                points.push(*base + dir * (0.02 + 0.09 * t));
            }
        }
        let fingers = detect_fingers(&points, 0.008, origin);
        assert_eq!(
            fingers.len(),
            5,
            "expected 5 fingers, got {:?}",
            fingers.len()
        );
        assert_eq!(fingers.iter().filter(|f| f.is_thumb).count(), 1);
        // Joints along the middle finger component.
        let mid_points: Vec<Vec3> = points
            .iter()
            .copied()
            .filter(|p| (p.x - bases[2].x).abs() < 0.005 && p.y.abs() < 0.005)
            .collect();
        let joints = finger_joints(
            &mid_points,
            bases[2],
            bases[2] + Vec3::new(0.0, 0.0, -0.11),
            3,
        );
        assert_eq!(joints.len(), 3);
        assert!(joints[0].z > joints[1].z && joints[1].z > joints[2].z);
    }
}
