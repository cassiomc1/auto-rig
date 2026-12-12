// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Deterministic Smart markers (SPEC section 3). No AI, no guessing from a
//! learned model: markers are placed by the user (or by raycast helpers),
//! projected onto the mesh surface, mirrored for symmetry, and solved
//! geometrically. Fingers are found with a voxel-centroid method.
//!
//! Missing markers fall back to the template's anthropometric proportions
//! (the preset itself), which is the deterministic fallback of SPEC §3.3.

use crate::json::Json;
use crate::mathx::{inward_offset, mirror_point, parse_vec3, Vec3};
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
        let bone = self.joint.split('#').next().unwrap_or_default();
        if bone.ends_with(".l") {
            'l'
        } else if bone.ends_with(".r") {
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
        m.joint = match self.joint.split_once('#') {
            Some((bone, end)) => format!("{}#{end}", mirror_name(bone)),
            None => mirror_name(&self.joint),
        };
        m.position = mirror_point(self.position);
        m.normal = mirror_point(self.normal);
        m.mirrored_from = Some(self.joint.clone());
        if let Some(src) = &self.mirrored_from {
            m.mirrored_from = Some(src.clone());
        }
        m
    }
}

/// Read the same marker format in the CLI and MCP bridge.
pub fn parse_markers(items: &[Json]) -> Result<Vec<Marker>, String> {
    items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let joint = item
                .get("joint")
                .and_then(Json::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("markers[{i}] needs a joint name"))?;
            let position = parse_vec3(
                item.get("position").unwrap_or(&Json::Null),
                &format!("markers[{i}].position"),
            )?;
            let mut m = Marker::new(joint, position);
            if let Some(normal) = item.get("normal") {
                m.normal = parse_vec3(normal, &format!("markers[{i}].normal"))?;
            }
            if let Some(depth) = item.get("depth") {
                m.depth = depth
                    .as_f64()
                    .map(|n| n as f32)
                    .filter(|n| n.is_finite() && *n >= 0.0)
                    .ok_or_else(|| format!("markers[{i}].depth must be finite and non-negative"))?;
            }
            if let Some(locked) = item.get("locked") {
                m.locked = locked
                    .as_bool()
                    .ok_or_else(|| format!("markers[{i}].locked must be a boolean"))?;
            }
            Ok(m)
        })
        .collect()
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
    // Resolve collisions at the endpoint (different joint aliases can drive
    // the same bone). Locked and directly placed markers win over mirrors.
    let mut drives: HashMap<String, [Option<&Marker>; 2]> = HashMap::new();
    let priority = |m: &Marker| (m.locked, m.mirrored_from.is_none(), m.joint.contains('#'));
    for marker in markers {
        for (bone, tail) in endpoints_for_joint(&marker.joint) {
            let slot = &mut drives.entry(bone).or_default()[usize::from(tail)];
            if slot.is_none_or(|old| priority(marker) > priority(old)) {
                *slot = Some(marker);
            }
        }
    }
    for bone in &mut solved.bones {
        let [head, tail] = drives.get(&bone.name).copied().unwrap_or_default();
        let parent_tail = bone
            .parent
            .as_ref()
            .and_then(|name| drives.get(name))
            .and_then(|p| p[1]);
        if let Some(m) = head.or(parent_tail) {
            bone.head = m.joint_center();
        }
        if let Some(m) = tail {
            bone.tail = m.joint_center();
        }
    }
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
    // Stable traversal breaks ties between equally sized fingers, including
    // which five components survive when the cloud also contains noise.
    let mut cell_keys: Vec<_> = cells.keys().copied().collect();
    cell_keys.sort_unstable();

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
                        let (Some(x), Some(y), Some(z)) = (
                            cell.0.checked_add(dx),
                            cell.1.checked_add(dy),
                            cell.2.checked_add(dz),
                        ) else {
                            continue;
                        };
                        let n = (x, y, z);
                        if cells.contains_key(&n) && visited.insert(n) {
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

/// Deterministic zero-marker humanoid joint detector from a 3D mesh point cloud
/// (no AI). Assumes +Z up, character centered near X=0, facing -Y.
///
/// Uses horizontal Z-slices to detect the neck pinch, shoulder span, elbow/wrist
/// lateral contours, hip/pelvis split, knee centroids, and ankle/foot centroids,
/// adapting automatically to both realistic and stylized/chibi proportions.
pub fn auto_detect_human_joints(points: &[Vec3]) -> Vec<Marker> {
    if points.is_empty() {
        return Vec::new();
    }
    let mut z_min = f32::MAX;
    let mut z_max = f32::MIN;
    let mut cx_sum = 0.0f32;
    let mut cy_sum = 0.0f32;
    for p in points {
        z_min = z_min.min(p.z);
        z_max = z_max.max(p.z);
        cx_sum += p.x;
        cy_sum += p.y;
    }
    let h = (z_max - z_min).max(1e-4);
    let cx = cx_sum / points.len() as f32;
    let cy = cy_sum / points.len() as f32;

    let slice = |z_frac: f32, half_band: f32| -> Vec<Vec3> {
        let z0 = z_min + z_frac * h;
        let dz = half_band * h;
        points
            .iter()
            .copied()
            .filter(|p| (p.z - z0).abs() <= dz)
            .collect()
    };

    let mean_pt = |pts: &[Vec3], fallback: Vec3| -> Vec3 {
        if pts.is_empty() {
            fallback
        } else {
            pts.iter().fold(Vec3::new(0.0, 0.0, 0.0), |a, p| a + *p) * (1.0 / pts.len() as f32)
        }
    };

    // 1. Detect neck pinch: narrowest X-span in Z in [0.70, 0.88] of height.
    let mut neck_frac = 0.81f32;
    let mut min_span = f32::MAX;
    for step in 0..=18 {
        let f = 0.70 + (step as f32) * 0.01;
        let sl = slice(f, 0.015);
        if sl.len() >= 4 {
            let xlo = sl.iter().map(|p| p.x).fold(f32::MAX, f32::min);
            let xhi = sl.iter().map(|p| p.x).fold(f32::MIN, f32::max);
            let span = xhi - xlo;
            if span < min_span && span > 0.02 * h {
                min_span = span;
                neck_frac = f;
            }
        }
    }

    let head_top = Vec3::new(cx, cy, z_max - 0.015 * h);
    let head_base = mean_pt(
        &slice((neck_frac + 0.03).min(0.92), 0.02),
        Vec3::new(cx, cy, z_min + (neck_frac + 0.03) * h),
    );
    let neck = mean_pt(
        &slice(neck_frac, 0.02),
        Vec3::new(cx, cy, z_min + neck_frac * h),
    );

    // 2. Pelvis / crotch split: adaptively placed below torso (~0.45..0.52 H).
    let root_frac = (neck_frac * 0.58).clamp(0.40, 0.54);
    let spine3_frac = neck_frac - 0.05;
    let spine2_frac = root_frac + (spine3_frac - root_frac) * 0.65;
    let spine1_frac = root_frac + (spine3_frac - root_frac) * 0.32;

    let root = mean_pt(
        &slice(root_frac, 0.025),
        Vec3::new(cx, cy, z_min + root_frac * h),
    );
    let spine_01 = mean_pt(
        &slice(spine1_frac, 0.025),
        Vec3::new(cx, cy, z_min + spine1_frac * h),
    );
    let spine_02 = mean_pt(
        &slice(spine2_frac, 0.025),
        Vec3::new(cx, cy, z_min + spine2_frac * h),
    );
    let spine_03 = mean_pt(
        &slice(spine3_frac, 0.025),
        Vec3::new(cx, cy, z_min + spine3_frac * h),
    );

    // 3. Shoulders, elbows, wrists from lateral quantiles of each side.
    let shoulder_frac = neck_frac - 0.07;
    let elbow_frac = root_frac + (shoulder_frac - root_frac) * 0.45;
    let wrist_frac = (root_frac - 0.03).max(0.32);

    let side_extremum = |z_frac: f32, left: bool, inset: f32, fallback_x: f32| -> Vec3 {
        let sl = slice(z_frac, 0.03);
        let mut side_pts: Vec<Vec3> = sl
            .into_iter()
            .filter(|p| if left { p.x >= cx } else { p.x <= cx })
            .collect();
        if side_pts.is_empty() {
            return Vec3::new(
                cx + if left { fallback_x } else { -fallback_x },
                cy,
                z_min + z_frac * h,
            );
        }
        side_pts.sort_by(|a, b| {
            let da = (a.x - cx).abs();
            let db = (b.x - cx).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });
        let idx = ((side_pts.len() as f32) * (1.0 - inset)).clamp(0.0, (side_pts.len() - 1) as f32)
            as usize;
        let p = side_pts[idx];
        Vec3::new(p.x, p.y, z_min + z_frac * h)
    };

    // 4. Legs: centroid of each side at hip, knee, ankle, toes.
    let side_centroid = |z_frac: f32, left: bool, fallback_x: f32| -> Vec3 {
        let sl = slice(z_frac, 0.03);
        let side_pts: Vec<Vec3> = sl
            .into_iter()
            .filter(|p| {
                if left {
                    p.x > cx + 0.01 * h
                } else {
                    p.x < cx - 0.01 * h
                }
            })
            .collect();
        mean_pt(
            &side_pts,
            Vec3::new(
                cx + if left { fallback_x } else { -fallback_x },
                cy,
                z_min + z_frac * h,
            ),
        )
    };

    let mut markers = vec![
        Marker::new("root.x", root),
        Marker::new("spine_01.x", spine_01),
        Marker::new("spine_02.x", spine_02),
        Marker::new("spine_03.x", spine_03),
        Marker::new("neck.x", neck),
        Marker::new("chin.x", head_base),
        Marker::new("head_top.x", head_top),
    ];

    for (suf, is_left) in [("l", true), ("r", false)] {
        let sh = side_extremum(shoulder_frac, is_left, 0.28, 0.11 * h);
        let el = side_extremum(elbow_frac, is_left, 0.14, 0.16 * h);
        let wr = side_extremum(wrist_frac, is_left, 0.08, 0.19 * h);
        let hip = side_centroid(root_frac - 0.02, is_left, 0.06 * h);
        let knee = side_centroid(root_frac * 0.52, is_left, 0.06 * h);
        let ankle = side_centroid(0.06, is_left, 0.06 * h);
        let toes = Vec3::new(ankle.x, ankle.y - 0.08 * h, z_min + 0.015 * h);

        markers.push(Marker::new(&format!("shoulder.{suf}"), sh));
        markers.push(Marker::new(&format!("elbow.{suf}"), el));
        markers.push(Marker::new(&format!("wrist.{suf}"), wr));
        markers.push(Marker::new(&format!("hip.{suf}"), hip));
        markers.push(Marker::new(&format!("knee.{suf}"), knee));
        markers.push(Marker::new(&format!("ankle.{suf}"), ankle));
        markers.push(Marker::new(&format!("toes.{suf}"), toes));
    }

    markers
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
            let b = solved.bone(bone).expect("expected solved bone to exist");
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
    fn explicit_endpoints_mirror_and_locked_markers_win_over_aliases() {
        let rig = crate::presets::human("t");
        let left = Marker::new("arm_ref.l#tail", Vec3::new(0.42, 0.05, 1.0));
        let mut right = Marker::new("elbow.r", Vec3::new(-0.39, 0.03, 1.02));
        right.locked = true;
        let mut markers = mirror_markers(&[left]);
        let mirrored = solve_body(&rig, &markers);
        assert_eq!(
            mirrored.bone("arm_ref.r").unwrap().tail,
            Vec3::new(-0.42, 0.05, 1.0)
        );
        markers.push(right.clone());
        let solved = solve_body(&rig, &markers);
        assert_eq!(solved.bone("arm_ref.r").unwrap().tail, right.position);
        assert_eq!(solved.bone("forearm_ref.r").unwrap().head, right.position);
    }

    #[test]
    fn tied_finger_components_have_stable_membership_and_order() {
        let points: Vec<_> = (0..6)
            .rev()
            .map(|i| Vec3::new(i as f32, 0.0, 0.0))
            .collect();
        let fingers = detect_fingers(&points, 0.01, Vec3::default());
        assert_eq!(
            fingers.iter().map(|f| f.tip.x).collect::<Vec<_>>(),
            [0., 1., 2., 3., 4.]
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

    #[test]
    fn auto_detect_human_joints_produces_ordered_anatomy() {
        let mut pts = Vec::new();
        for i in 0..36 {
            let z = (i as f32) * 0.05;
            let half_w = if z > 1.50 {
                0.09
            } else if z > 1.40 {
                0.05
            } else if z > 0.90 {
                0.28
            } else {
                0.14
            };
            for &sx in &[-1.0f32, 1.0] {
                pts.push(Vec3::new(sx * half_w, 0.0, z));
                pts.push(Vec3::new(sx * half_w * 0.5, -0.04, z));
            }
        }
        let markers = auto_detect_human_joints(&pts);
        assert!(markers.len() >= 20);
        let get = |j: &str| markers.iter().find(|m| m.joint == j).unwrap().position;
        assert!(get("head_top.x").z > get("neck.x").z);
        assert!(get("neck.x").z > get("root.x").z);
        assert!(get("root.x").z > get("knee.l").z);
        assert!(get("knee.l").z > get("ankle.l").z);
        assert!(get("shoulder.l").x > 0.0 && get("shoulder.r").x < 0.0);
    }
}
