// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Extreme-pose sheet: a rig family's hardest poses (arms overhead, elbows and knees fully bent, a crouch; a
//! quadruped's folded legs, sit and lowered neck; a bird's folded and raised wings) posed through linear-blend
//! skinning, with how much volume each bent joint keeps. It complements [`crate::skin_metrics`]: that module bends
//! one joint at a time by a fixed angle and reports edge stretch; this one poses several bones at once to the
//! limits a character really reaches and measures volume, which is what collapses first (the elbow that folds flat,
//! the knee that pinches, the shoulder that caves in when the arm goes up).
//!
//! - **Pose steps.** `aim`: turn a bone (and everything under it) about its head until it points along a world
//!   direction. `bend`: turn it by an angle toward a world direction (in the plane of the bone and that direction,
//!   so it does not depend on the rest pose). Steps apply in order, each about the bone's posed
//!   head, so a chain composes the way a rig does. Directions are Blender's: +Z up, -Y forward, +X the character's
//!   left.
//! - **Joint volume.** Around each posed bone's head, the triangles whose rest vertices all lie within a radius
//!   (0.75 x the longer of the bone and its parent) span a cone from the head; the cone volume posed over rest is
//!   what the joint keeps. `loss` = 1 - kept: above 0.15 the joint thins, above 0.3 it collapses. The whole mesh's
//!   signed volume is reported too (meaningful for closed meshes).
//! - **Skips.** A pose whose bones are not in the rig is listed as skipped with the missing names, never as passed.
//!
//! Bones are found by name, ignoring case: the presets' names first, then common engine names (Unity humanoid,
//! UE5 mannequin, Mixamo).

use crate::json::Json;
use crate::mathx::{Quat, Vec3};
use crate::skin::VertexWeights;
use crate::skin_metrics::{parse_bones, parse_mesh, parse_weights, triangle_edges, MetricBone};
use std::collections::HashMap;

/// One step of a pose.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    Aim {
        bone: Vec<&'static str>,
        dir: Vec3,
    },
    Bend {
        bone: Vec<&'static str>,
        toward: Vec3,
        deg: f32,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Pose {
    pub name: &'static str,
    pub steps: Vec<Step>,
}

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Candidates are listed as left/right pairs: even = left, odd = right.
fn side(names: &[&'static str], first: usize) -> Vec<&'static str> {
    names.iter().skip(first).step_by(2).copied().collect()
}

const UPPER_ARM: [&str; 8] = [
    "arm_stretch.l",
    "arm_stretch.r",
    "leftupperarm",
    "rightupperarm",
    "upperarm_l",
    "upperarm_r",
    "mixamorig:leftarm",
    "mixamorig:rightarm",
];
const FOREARM: [&str; 8] = [
    "forearm_stretch.l",
    "forearm_stretch.r",
    "leftlowerarm",
    "rightlowerarm",
    "lowerarm_l",
    "lowerarm_r",
    "mixamorig:leftforearm",
    "mixamorig:rightforearm",
];
const THIGH: [&str; 10] = [
    "thigh_stretch.l",
    "thigh_stretch.r",
    "leftupperleg",
    "rightupperleg",
    "thigh_l",
    "thigh_r",
    "mixamorig:leftupleg",
    "mixamorig:rightupleg",
    "hind_thigh.l",
    "hind_thigh.r",
];
const SHIN: [&str; 8] = [
    "leg_stretch.l",
    "leg_stretch.r",
    "leftlowerleg",
    "rightlowerleg",
    "calf_l",
    "calf_r",
    "mixamorig:leftleg",
    "mixamorig:rightleg",
];
const HAND: [&str; 8] = [
    "hand.l",
    "hand.r",
    "lefthand",
    "righthand",
    "hand_l",
    "hand_r",
    "mixamorig:lefthand",
    "mixamorig:righthand",
];
const SPINE: [&str; 4] = ["spine_01.x", "spine", "spine_01", "mixamorig:spine"];

/// The extreme poses of a family: `human`, `quadruped` or `bird`.
pub fn family_poses(family: &str) -> Result<Vec<Pose>, String> {
    let bend = |bone: Vec<&'static str>, toward: Vec3, deg: f32| Step::Bend { bone, toward, deg };
    let pair = |names: &[&'static str], f: &dyn Fn(Vec<&'static str>, bool) -> Step| -> Vec<Step> {
        vec![f(side(names, 0), true), f(side(names, 1), false)]
    };
    let (fwd, back, up, down) = (
        v(0.0, -1.0, 0.0),
        v(0.0, 1.0, 0.0),
        v(0.0, 0.0, 1.0),
        v(0.0, 0.0, -1.0),
    );
    let one = |l: &'static str, r: &'static str| [l, r];
    Ok(match family {
        "human" => vec![
            Pose {
                name: "arms_overhead",
                steps: pair(&UPPER_ARM, &|b, l| Step::Aim {
                    bone: b,
                    dir: v(if l { 0.15 } else { -0.15 }, 0.0, 1.0),
                }),
            },
            Pose {
                name: "elbows_full_bend",
                steps: pair(&FOREARM, &|b, _| bend(b, fwd, 145.0)),
            },
            Pose {
                name: "wrists_bent",
                steps: pair(&HAND, &|b, _| bend(b, fwd, 80.0)),
            },
            Pose {
                name: "knees_max_bend",
                steps: pair(&SHIN, &|b, _| bend(b, back, 150.0)),
            },
            Pose {
                name: "crouch",
                steps: [
                    vec![bend(SPINE.to_vec(), fwd, 25.0)],
                    pair(&THIGH[..8], &|b, _| bend(b, fwd, 115.0)),
                    pair(&SHIN, &|b, _| bend(b, back, 140.0)),
                ]
                .concat(),
            },
            Pose {
                name: "legs_split",
                steps: pair(&THIGH[..8], &|b, l| Step::Aim {
                    bone: b,
                    dir: v(if l { 1.0 } else { -1.0 }, 0.0, -0.35),
                }),
            },
        ],
        "quadruped" => vec![
            Pose {
                name: "front_legs_folded",
                steps: [
                    pair(&one("front_forearm.l", "front_forearm.r"), &|b, _| {
                        bend(b, fwd, 100.0)
                    }),
                    pair(&one("front_foot.l", "front_foot.r"), &|b, _| {
                        bend(b, back, 120.0)
                    }),
                ]
                .concat(),
            },
            Pose {
                name: "hind_legs_folded",
                steps: [
                    pair(&one("hind_leg.l", "hind_leg.r"), &|b, _| {
                        bend(b, back, 110.0)
                    }),
                    pair(&one("hind_foot.l", "hind_foot.r"), &|b, _| {
                        bend(b, fwd, 100.0)
                    }),
                ]
                .concat(),
            },
            Pose {
                name: "sit",
                steps: [
                    pair(&one("hind_thigh.l", "hind_thigh.r"), &|b, _| {
                        bend(b, fwd, 75.0)
                    }),
                    pair(&one("hind_leg.l", "hind_leg.r"), &|b, _| {
                        bend(b, back, 120.0)
                    }),
                ]
                .concat(),
            },
            Pose {
                name: "neck_down",
                steps: vec![bend(vec!["neck.x", "neck"], down, 65.0)],
            },
            Pose {
                name: "tail_curled_up",
                steps: ["tail_01.x", "tail_02.x", "tail_03.x"]
                    .iter()
                    .map(|t| bend(vec![*t], up, 40.0))
                    .collect(),
            },
        ],
        "bird" => vec![
            Pose {
                name: "wings_folded",
                steps: [
                    pair(&one("wing_forearm.l", "wing_forearm.r"), &|b, _| {
                        bend(b, back, 150.0)
                    }),
                    pair(&one("wing_hand.l", "wing_hand.r"), &|b, _| {
                        bend(b, fwd, 150.0)
                    }),
                ]
                .concat(),
            },
            Pose {
                name: "wings_raised",
                steps: pair(&one("wing_arm.l", "wing_arm.r"), &|b, l| Step::Aim {
                    bone: b,
                    dir: v(if l { 0.3 } else { -0.3 }, 0.0, 1.0),
                }),
            },
            Pose {
                name: "neck_down",
                steps: ["neck_01.x", "neck_02.x"]
                    .iter()
                    .map(|n| bend(vec![*n], down, 40.0))
                    .collect(),
            },
            Pose {
                name: "knees_bent",
                steps: pair(&SHIN, &|b, _| bend(b, fwd, 120.0)),
            },
        ],
        other => {
            return Err(format!(
                "unknown rig family '{other}' (human, quadruped, bird)"
            ))
        }
    })
}

/// The family a skeleton looks like, from its bone names.
pub fn detect_family(bones: &[MetricBone]) -> &'static str {
    let has = |w: &str| {
        bones
            .iter()
            .any(|b| b.name.to_ascii_lowercase().contains(w))
    };
    if has("wing") {
        "bird"
    } else if has("front_") && has("hind_") {
        "quadruped"
    } else {
        "human"
    }
}

/// A rotation about a point, as a 3x3 matrix (rows) and a translation.
#[derive(Debug, Clone, Copy)]
struct Affine {
    r: [[f32; 3]; 3],
    t: Vec3,
}

impl Affine {
    const ID: Affine = Affine {
        r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        t: Vec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        },
    };
    fn rot(&self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.r[0][0] * p.x + self.r[0][1] * p.y + self.r[0][2] * p.z,
            self.r[1][0] * p.x + self.r[1][1] * p.y + self.r[1][2] * p.z,
            self.r[2][0] * p.x + self.r[2][1] * p.y + self.r[2][2] * p.z,
        )
    }
    fn apply(&self, p: Vec3) -> Vec3 {
        self.rot(p) + self.t
    }
    /// `self` after `o` (o first).
    fn after(&self, o: &Affine) -> Affine {
        let mut r = [[0.0; 3]; 3];
        for (i, row) in r.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x = (0..3).map(|k| self.r[i][k] * o.r[k][j]).sum();
            }
        }
        Affine {
            r,
            t: self.apply(o.t),
        }
    }
    fn about(axis: Vec3, angle: f32, pivot: Vec3) -> Affine {
        let m = Quat::from_axis_angle(axis.normalized(), angle).to_mat4();
        let r = [
            [m.m[0], m.m[1], m.m[2]],
            [m.m[4], m.m[5], m.m[6]],
            [m.m[8], m.m[9], m.m[10]],
        ];
        let a = Affine {
            r,
            t: Vec3::new(0.0, 0.0, 0.0),
        };
        Affine {
            r,
            t: pivot - a.rot(pivot),
        }
    }
}

fn step_bone(s: &Step) -> &[&'static str] {
    match s {
        Step::Aim { bone, .. } | Step::Bend { bone, .. } => bone,
    }
}

/// Build the hierarchy once per sheet. A parent outside the supplied skeleton
/// is a root, as is common for a deform-only subset.
fn bone_children(bones: &[MetricBone]) -> Result<Vec<Vec<usize>>, String> {
    let mut names = HashMap::new();
    for (i, b) in bones.iter().enumerate() {
        if names.insert(b.name.as_str(), i).is_some() {
            return Err(format!("duplicate bone '{}'", b.name));
        }
    }
    let mut children = vec![Vec::new(); bones.len()];
    let mut stack = Vec::new();
    for (i, b) in bones.iter().enumerate() {
        if let Some(&parent) = b.parent.as_deref().and_then(|p| names.get(p)) {
            children[parent].push(i);
        } else {
            stack.push(i);
        }
    }
    let mut visited = 0;
    while let Some(i) = stack.pop() {
        visited += 1;
        stack.extend(&children[i]);
    }
    if visited != bones.len() {
        return Err("cycle in the pose sheet bone hierarchy".into());
    }
    Ok(children)
}

/// Parallel directions have no unique bend plane. Pick a stable perpendicular
/// axis so a half turn still works for a bone along any world axis.
fn turn_axis(cur: Vec3, toward: Vec3) -> Vec3 {
    let axis = cur.cross(toward);
    if axis.length() >= crate::mathx::MIN_BONE_LENGTH {
        axis
    } else if cur.x.abs() < 0.9 {
        cur.cross(v(1.0, 0.0, 0.0))
    } else {
        cur.cross(v(0.0, 1.0, 0.0))
    }
}

/// Per-bone transforms of a pose, or the names it could not find.
fn pose_transforms(
    bones: &[MetricBone],
    children: &[Vec<usize>],
    pose: &Pose,
) -> Result<(Vec<Affine>, Vec<usize>), Vec<String>> {
    let mut missing = Vec::new();
    let mut found = Vec::new();
    for s in &pose.steps {
        let names = step_bone(s);
        match names
            .iter()
            .find_map(|n| bones.iter().position(|b| b.name.eq_ignore_ascii_case(n)))
        {
            Some(i) => found.push((s, i)),
            None => missing.push(names.first().copied().unwrap_or("?").to_string()),
        }
    }
    if !missing.is_empty() {
        return Err(missing);
    }
    let mut m = vec![Affine::ID; bones.len()];
    let mut joints = Vec::new();
    for (s, bi) in found {
        let b = &bones[bi];
        let head = m[bi].apply(b.head);
        let rot = match s {
            Step::Bend { toward, deg, .. } => {
                let cur = m[bi].rot(b.tail - b.head).normalized();
                Affine::about(turn_axis(cur, toward.normalized()), deg.to_radians(), head)
            }
            Step::Aim { dir, .. } => {
                let cur = m[bi].rot(b.tail - b.head).normalized();
                let want = dir.normalized();
                let angle = cur.cross(want).length().atan2(cur.dot(want));
                Affine::about(turn_axis(cur, want), angle, head)
            }
        };
        let mut stack = vec![bi];
        while let Some(d) = stack.pop() {
            m[d] = rot.after(&m[d]);
            stack.extend(&children[d]);
        }
        joints.push(bi);
    }
    joints.sort_unstable();
    joints.dedup();
    Ok((m, joints))
}

fn skin(
    positions: &[Vec3],
    weights: &[VertexWeights],
    bones: &[MetricBone],
    m: &[Affine],
) -> Vec<Vec3> {
    let idx: HashMap<&str, usize> = bones
        .iter()
        .enumerate()
        .map(|(i, b)| (b.name.as_str(), i))
        .collect();
    positions
        .iter()
        .zip(weights)
        .map(|(&p, w)| {
            let mut acc = Vec3::new(0.0, 0.0, 0.0);
            let mut total = 0.0;
            for (n, x) in w {
                if let (Some(&i), true) = (idx.get(n.as_str()), x.is_finite() && *x > 0.0) {
                    acc = acc + m[i].apply(p) * *x;
                    total += *x;
                }
            }
            if total > 0.0 {
                acc * (1.0 / total)
            } else {
                p
            }
        })
        .collect()
}

fn cone_volume(p: &[Vec3], tris: &[[usize; 3]], pivot: Vec3) -> f64 {
    tris.iter()
        .map(|t| {
            let (a, b, c) = (p[t[0]] - pivot, p[t[1]] - pivot, p[t[2]] - pivot);
            f64::from(a.dot(b.cross(c))) / 6.0
        })
        .sum()
}

fn round(x: f64) -> Json {
    Json::num((x * 1e4).round() / 1e4)
}

/// The sheet of `poses` (default: the family's) over a skinned mesh (see the module docs).
pub fn sheet(
    positions: &[Vec3],
    triangles: &[[usize; 3]],
    weights: &[VertexWeights],
    bones: &[MetricBone],
    poses: &[Pose],
) -> Result<Json, String> {
    if weights.len() != positions.len() {
        return Err(format!(
            "weights ({}) must match positions ({})",
            weights.len(),
            positions.len()
        ));
    }
    if triangles.is_empty() || triangles.iter().flatten().any(|&i| i >= positions.len()) {
        return Err("pose sheet needs triangles with valid vertex indices".into());
    }
    let children = bone_children(bones)?;
    let edges = triangle_edges(triangles);
    let rest_volume = cone_volume(positions, triangles, Vec3::new(0.0, 0.0, 0.0));
    let mut rows = Vec::new();
    let (mut worst, mut worst_name) = (0.0_f64, String::new());
    let mut skipped = 0;
    for pose in poses {
        let (m, joints) = match pose_transforms(bones, &children, pose) {
            Ok(x) => x,
            Err(missing) => {
                skipped += 1;
                rows.push(Json::obj(vec![
                    ("pose".into(), Json::s(pose.name)),
                    ("skipped".into(), Json::Bool(true)),
                    (
                        "missing".into(),
                        Json::Arr(missing.iter().map(|n| Json::s(n)).collect()),
                    ),
                ]));
                continue;
            }
        };
        let posed = skin(positions, weights, bones, &m);
        let mut joint_rows = Vec::new();
        let mut pose_worst = 0.0_f64;
        for &bi in &joints {
            let b = &bones[bi];
            let len = (b.tail - b.head).length();
            let plen = b
                .parent
                .as_deref()
                .and_then(|p| bones.iter().find(|x| x.name == p))
                .map_or(len, |p| (p.tail - p.head).length());
            let r = 0.75 * len.max(plen);
            let near: Vec<[usize; 3]> = triangles
                .iter()
                .copied()
                .filter(|t| t.iter().all(|&k| (positions[k] - b.head).length() <= r))
                .collect();
            if near.is_empty() {
                joint_rows.push(Json::obj(vec![
                    ("bone".into(), Json::s(&b.name)),
                    ("triangles".into(), Json::num(0.0)),
                    ("loss".into(), Json::Null),
                ]));
                continue;
            }
            let rest = cone_volume(positions, &near, b.head);
            let now = cone_volume(&posed, &near, m[bi].apply(b.head));
            let kept = if rest.abs() > 1e-12 { now / rest } else { 1.0 };
            let loss = 1.0 - kept;
            pose_worst = pose_worst.max(loss);
            let verdict = if loss > 0.3 {
                "collapses"
            } else if loss > 0.15 {
                "thins"
            } else {
                "holds"
            };
            joint_rows.push(Json::obj(vec![
                ("bone".into(), Json::s(&b.name)),
                ("triangles".into(), Json::num(near.len() as f64)),
                ("kept".into(), round(kept)),
                ("loss".into(), round(loss)),
                ("verdict".into(), Json::s(verdict)),
            ]));
        }
        let mut stretch = 1.0_f64;
        for &[a, b] in &edges {
            let r = f64::from((positions[a] - positions[b]).length());
            if r > 1e-9 {
                let n = f64::from((posed[a] - posed[b]).length()).max(1e-12);
                stretch = stretch.max((n / r).max(r / n));
            }
        }
        let vol = cone_volume(&posed, triangles, Vec3::new(0.0, 0.0, 0.0));
        if pose_worst > worst {
            worst = pose_worst;
            worst_name = pose.name.to_string();
        }
        rows.push(Json::obj(vec![
            ("pose".into(), Json::s(pose.name)),
            ("skipped".into(), Json::Bool(false)),
            ("joints".into(), Json::Arr(joint_rows)),
            ("max_loss".into(), round(pose_worst)),
            ("max_stretch".into(), round(stretch)),
            (
                "volume_change".into(),
                if rest_volume.abs() > 1e-12 {
                    round(vol / rest_volume - 1.0)
                } else {
                    Json::Null
                },
            ),
        ]));
    }
    let ran = poses.len() - skipped;
    Ok(Json::obj(vec![
        ("poses".into(), Json::Arr(rows)),
        ("ran".into(), Json::num(ran as f64)),
        ("skipped".into(), Json::num(skipped as f64)),
        (
            "worst_pose".into(),
            if worst_name.is_empty() {
                Json::Null
            } else {
                Json::s(&worst_name)
            },
        ),
        ("max_loss".into(), round(worst)),
        ("ok".into(), Json::Bool(ran > 0 && worst <= 0.3)),
    ]))
}

/// `{mesh:{positions,triangles}, weights, bones, family?: human|quadruped|bird}` → the sheet, plus the family.
pub fn sheet_json(args: &Json) -> Result<Json, String> {
    let mesh = parse_mesh(args.get("mesh").ok_or("pose sheet needs \"mesh\"")?)?;
    let weights = parse_weights(args.get("weights").ok_or("pose sheet needs \"weights\"")?)?;
    let bones = parse_bones(
        args.get("bones").ok_or("pose sheet needs \"bones\"")?,
        "bones",
    )?;
    let family = match args.get("family").and_then(Json::as_str) {
        Some(f) => f.to_string(),
        None => detect_family(&bones).to_string(),
    };
    let poses = family_poses(&family)?;
    let mut out = sheet(&mesh.positions, &mesh.triangles, &weights, &bones, &poses)?;
    if let Json::Obj(pairs) = &mut out {
        pairs.insert(0, ("family".into(), Json::s(&family)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A closed tube along +Z from z=0 to z=2 (rings every 0.1), radius 0.2, with two bones meeting at z=1.
    fn tube(
        blend: f32,
    ) -> (
        Vec<Vec3>,
        Vec<[usize; 3]>,
        Vec<VertexWeights>,
        Vec<MetricBone>,
    ) {
        let (rings, seg) = (21, 16);
        let mut p = Vec::new();
        let mut w = Vec::new();
        for i in 0..rings {
            let z = i as f32 * 0.1;
            for k in 0..seg {
                let a = k as f32 / seg as f32 * std::f32::consts::TAU;
                p.push(Vec3::new(0.2 * a.cos(), 0.2 * a.sin(), z));
                let t = if blend > 0.0 {
                    ((z - 1.0) / blend * 0.5 + 0.5).clamp(0.0, 1.0)
                } else if z < 1.0 {
                    0.0
                } else {
                    1.0
                };
                w.push(vec![
                    ("thigh_stretch.l".to_string(), 1.0 - t),
                    ("leg_stretch.l".to_string(), t),
                ]);
            }
        }
        let mut t = Vec::new();
        for i in 0..rings - 1 {
            for k in 0..seg {
                let (a, b) = (i * seg + k, i * seg + (k + 1) % seg);
                t.push([a, b, b + seg]);
                t.push([a, b + seg, a + seg]);
            }
        }
        // caps
        let (c0, c1) = (p.len(), p.len() + 1);
        p.push(Vec3::new(0.0, 0.0, 0.0));
        p.push(Vec3::new(0.0, 0.0, 2.0));
        w.push(vec![("thigh_stretch.l".to_string(), 1.0)]);
        w.push(vec![("leg_stretch.l".to_string(), 1.0)]);
        let top = (rings - 1) * seg;
        for k in 0..seg {
            t.push([c0, (k + 1) % seg, k]);
            t.push([c1, top + k, top + (k + 1) % seg]);
        }
        let bones = vec![
            MetricBone {
                name: "thigh_stretch.l".into(),
                parent: None,
                head: Vec3::new(0.0, 0.0, 0.0),
                tail: Vec3::new(0.0, 0.0, 1.0),
            },
            MetricBone {
                name: "leg_stretch.l".into(),
                parent: Some("thigh_stretch.l".into()),
                head: Vec3::new(0.0, 0.0, 1.0),
                tail: Vec3::new(0.0, 0.0, 2.0),
            },
        ];
        (p, t, w, bones)
    }

    #[test]
    fn a_fully_bent_smooth_joint_loses_volume_and_missing_bones_are_skipped() {
        let (p, t, w, b) = tube(0.6);
        let bend = Pose {
            name: "bend",
            steps: vec![Step::Bend {
                bone: vec!["leg_stretch.l"],
                toward: v(0.0, 1.0, 0.0),
                deg: 150.0,
            }],
        };
        let straight = Pose {
            name: "straight",
            steps: vec![Step::Bend {
                bone: vec!["leg_stretch.l"],
                toward: v(0.0, 1.0, 0.0),
                deg: 0.0,
            }],
        };
        let ghost = Pose {
            name: "ghost",
            steps: vec![Step::Bend {
                bone: vec!["wing_arm.l"],
                toward: v(0.0, 1.0, 0.0),
                deg: 30.0,
            }],
        };
        let rep = sheet(&p, &t, &w, &b, &[straight, bend, ghost]).unwrap();
        let rows = rep.get("poses").and_then(Json::as_arr).unwrap();
        let loss = |r: &Json| r.get("max_loss").and_then(Json::as_f64).unwrap();
        assert!(
            loss(&rows[0]).abs() < 1e-3,
            "{}",
            crate::json::stringify(&rows[0])
        );
        assert!(
            loss(&rows[1]) > 0.15,
            "LBS candy-wraps a 150 deg smooth bend: {}",
            crate::json::stringify(&rows[1])
        );
        assert_eq!(rows[2].get("skipped"), Some(&Json::Bool(true)));
        assert_eq!(rep.get("skipped").and_then(Json::as_f64), Some(1.0));
        assert_eq!(rep.get("worst_pose").and_then(Json::as_str), Some("bend"));
    }

    #[test]
    fn aim_points_the_bone_and_families_are_detected() {
        let (_, _, _, b) = tube(0.2);
        let pose = Pose {
            name: "aim",
            steps: vec![Step::Aim {
                bone: vec!["leg_stretch.l"],
                dir: v(1.0, 0.0, 0.0),
            }],
        };
        let (m, _) = pose_transforms(&b, &bone_children(&b).unwrap(), &pose).unwrap();
        let tip = m[1].apply(b[1].tail);
        assert!((tip - Vec3::new(1.0, 0.0, 1.0)).length() < 1e-4, "{tip:?}");
        assert_eq!(detect_family(&b), "human");
        for f in ["human", "quadruped", "bird"] {
            assert!(!family_poses(f).unwrap().is_empty());
        }
        assert!(family_poses("fish").is_err());
    }

    #[test]
    fn opposite_aim_moves_the_whole_chain_and_cycles_are_rejected() {
        let (p, t, w, mut bones) = tube(0.2);
        let pose = Pose {
            name: "reverse",
            steps: vec![Step::Aim {
                bone: vec!["thigh_stretch.l"],
                dir: v(0.0, 0.0, -1.0),
            }],
        };
        let (m, _) = pose_transforms(&bones, &bone_children(&bones).unwrap(), &pose).unwrap();
        assert!((m[1].apply(bones[1].tail) - v(0.0, 0.0, -2.0)).length() < 1e-5);
        bones[0].parent = Some(bones[1].name.clone());
        assert!(sheet(&p, &t, &w, &bones, &[pose])
            .unwrap_err()
            .contains("cycle"));
    }

    #[test]
    fn human_preset_poses_move_limbs_the_right_way() {
        let rig = crate::presets::human("t");
        let bones: Vec<MetricBone> = crate::skeleton::derive_deform_bones(&rig)
            .iter()
            .map(|b| MetricBone {
                name: b.name.clone(),
                parent: b.parent.clone(),
                head: b.head,
                tail: b.tail,
            })
            .collect();
        let poses = family_poses("human").unwrap();
        let tip = |pose: &str, bone: &str| {
            let p = poses.iter().find(|p| p.name == pose).unwrap();
            let (m, _) = pose_transforms(&bones, &bone_children(&bones).unwrap(), p)
                .expect("the human preset has every pose bone");
            let i = bones.iter().position(|b| b.name == bone).unwrap();
            (bones[i].tail, m[i].apply(bones[i].tail))
        };
        let (rest, now) = tip("arms_overhead", "arm_stretch.l");
        assert!(now.z > rest.z + 0.2, "arm goes up: {rest:?} -> {now:?}");
        let (rest, now) = tip("knees_max_bend", "leg_stretch.l");
        assert!(
            now.y > rest.y + 0.1 && now.z > rest.z + 0.3,
            "the foot swings back (+Y) and up: {rest:?} -> {now:?}"
        );
        let (rest, now) = tip("elbows_full_bend", "forearm_stretch.l");
        assert!(
            now.y < rest.y - 0.05 && now.z > rest.z + 0.3,
            "the hand comes forward (-Y) and up to the shoulder: {rest:?} -> {now:?}"
        );
    }

    #[test]
    fn every_family_pose_finds_its_bones_on_the_presets() {
        for (rig, family) in [
            (crate::presets::human("h"), "human"),
            (crate::presets::dog("d"), "quadruped"),
            (crate::presets::horse("h"), "quadruped"),
            (crate::presets::bird("b"), "bird"),
        ] {
            let bones: Vec<MetricBone> = crate::skeleton::derive_deform_bones(&rig)
                .iter()
                .map(|b| MetricBone {
                    name: b.name.clone(),
                    parent: b.parent.clone(),
                    head: b.head,
                    tail: b.tail,
                })
                .collect();
            assert_eq!(detect_family(&bones), family);
            for pose in family_poses(family).unwrap() {
                assert!(
                    pose_transforms(&bones, &bone_children(&bones).unwrap(), &pose).is_ok(),
                    "{family}: {} misses bones",
                    pose.name
                );
            }
        }
    }
}
