// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Template fit by similarity alignment: moves, turns and uniformly scales a preset's reference bones onto a mesh,
//! as a starting rig before Smart markers or hand placement. Opt-in (`arp-clone fit-template`); nothing else uses
//! it.
//!
//! The template's joints are not compared with the mesh surface (a joint lies inside the body, so the nearest
//! surface point says little); they are compared with the mesh's **curve skeleton** (`skeletonize`), whose nodes run
//! along the limbs' centrelines, or with targets the caller gives.
//!
//! 1. **Start.** With three or more `landmarks` (reference bone name → point, e.g. `head_ref.x`, `hand_ref.l`,
//!    `foot_ref.r`), the closed-form similarity of those pairs (Umeyama's least squares, rotation by Horn's
//!    quaternion method); else the template's bounding box is scaled to the mesh's height and centred on it.
//! 2. **Refine.** Iterative closest point: each template joint pairs with its nearest skeleton node, the worst 20% of
//!    pairs are dropped, and the similarity is solved again (the landmark pairs, when given, are kept in every
//!    solve), until it stops moving.
//!
//! By default the rotation is a turn about the vertical (+Z) only, since a character stands up; `free` allows any
//! rotation. The report gives the fitted transform, the joint-to-skeleton RMS before and after, and the landmark
//! residual. Only bones at least 3% of the template's height take part (fingers and face bones would pull the fit
//! toward noise); every bone is moved.

use crate::json::Json;
use crate::mathx::Vec3;
use crate::rigdef::RigDef;

type V = [f64; 3];

fn d(v: Vec3) -> V {
    [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn dist2(a: V, b: V) -> f64 {
    let e = sub(a, b);
    dot(e, e)
}

/// x -> s R x + t.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Similarity {
    pub s: f64,
    /// Row-major rotation.
    pub r: [[f64; 3]; 3],
    pub t: V,
}

impl Similarity {
    pub const IDENTITY: Similarity = Similarity {
        s: 1.0,
        r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        t: [0.0; 3],
    };
    pub fn apply(&self, p: V) -> V {
        let r = &self.r;
        add(
            scale([dot(r[0], p), dot(r[1], p), dot(r[2], p)], self.s),
            self.t,
        )
    }
    /// Rotation angle (degrees) and unit axis.
    pub fn angle_axis(&self) -> (f64, V) {
        let r = &self.r;
        let c = ((r[0][0] + r[1][1] + r[2][2] - 1.0) * 0.5).clamp(-1.0, 1.0);
        let axis = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
        let n = dot(axis, axis).sqrt();
        let angle = (0.5 * n).atan2(c).to_degrees();
        if n > 1e-10 {
            return (angle, scale(axis, 1.0 / n));
        }
        if c < 0.0 {
            // At 180 degrees the skew part vanishes. R + I = 2 axis axis^T,
            // so its longest column is a stable representative of the axis.
            let mut a = [0.0; 3];
            for (i, row) in r.iter().enumerate() {
                let mut candidate = *row;
                candidate[i] += 1.0;
                if dot(candidate, candidate) > dot(a, a) {
                    a = candidate;
                }
            }
            return (angle, scale(a, 1.0 / dot(a, a).sqrt()));
        }
        (angle, [0.0, 0.0, 1.0])
    }
}

/// Largest eigenvector of a symmetric 4x4 matrix (cyclic Jacobi).
fn top_eigenvector(mut a: [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [[0.0; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..64 {
        let off: f64 = (0..4)
            .flat_map(|i| (0..4).filter(move |j| *j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        if off < 1e-22 {
            break;
        }
        for p in 0..4 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in a.iter_mut() {
                    let (akp, akq) = (row[p], row[q]);
                    row[p] = c * akp - s * akq;
                    row[q] = s * akp + c * akq;
                }
                let (rp, rq) = (a[p], a[q]);
                a[p] = std::array::from_fn(|k| c * rp[k] - s * rq[k]);
                a[q] = std::array::from_fn(|k| s * rp[k] + c * rq[k]);
                for row in v.iter_mut() {
                    let (vkp, vkq) = (row[p], row[q]);
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let k = (0..4)
        .max_by(|i, j| a[*i][*i].total_cmp(&a[*j][*j]))
        .unwrap_or(0);
    [v[0][k], v[1][k], v[2][k], v[3][k]]
}

/// Which rotations a similarity may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rotation {
    /// Any rotation.
    Free,
    /// A turn about +Z only.
    Yaw,
}

/// Least-squares similarity taking `src[i]` onto `dst[i]` with weights `w`.
pub fn umeyama(src: &[V], dst: &[V], w: &[f64], rotation: Rotation) -> Similarity {
    let yaw_only = rotation == Rotation::Yaw;
    let wsum: f64 = w.iter().sum::<f64>().max(1e-12);
    let mean = |pts: &[V]| {
        pts.iter()
            .zip(w)
            .fold([0.0; 3], |acc, (p, wi)| add(acc, scale(*p, *wi)))
            .map(|x| x / wsum)
    };
    let (ms, md) = (mean(src), mean(dst));
    let mut m = [[0.0; 3]; 3]; // sum w (src - ms)(dst - md)^T
    let mut var_s = 0.0;
    for ((p, q), wi) in src.iter().zip(dst).zip(w) {
        let (a, b) = (sub(*p, ms), sub(*q, md));
        for (i, row) in m.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x += wi * a[i] * b[j];
            }
        }
        var_s += wi * dot(a, a);
    }
    let r = if yaw_only {
        // best turn about Z: maximise cos*(Sxx+Syy) + sin*(Sxy-Syx)
        let ang = (m[0][1] - m[1][0]).atan2(m[0][0] + m[1][1]);
        let (s, c) = ang.sin_cos();
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    } else {
        let (sxx, sxy, sxz) = (m[0][0], m[0][1], m[0][2]);
        let (syx, syy, syz) = (m[1][0], m[1][1], m[1][2]);
        let (szx, szy, szz) = (m[2][0], m[2][1], m[2][2]);
        let n = [
            [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
            [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
            [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
            [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
        ];
        let q = top_eigenvector(n);
        let (w0, x, y, z) = (q[0], q[1], q[2], q[3]);
        [
            [
                w0 * w0 + x * x - y * y - z * z,
                2.0 * (x * y - w0 * z),
                2.0 * (x * z + w0 * y),
            ],
            [
                2.0 * (x * y + w0 * z),
                w0 * w0 - x * x + y * y - z * z,
                2.0 * (y * z - w0 * x),
            ],
            [
                2.0 * (x * z - w0 * y),
                2.0 * (y * z + w0 * x),
                w0 * w0 - x * x - y * y + z * z,
            ],
        ]
    };
    // scale: sum w (dst-md) . R (src-ms) / sum w |src-ms|^2
    let mut num = 0.0;
    for ((p, q), wi) in src.iter().zip(dst).zip(w) {
        let a = sub(*p, ms);
        let ra = [dot(r[0], a), dot(r[1], a), dot(r[2], a)];
        num += wi * dot(sub(*q, md), ra);
    }
    let s = if var_s > 1e-12 {
        (num / var_s).max(1e-6)
    } else {
        1.0
    };
    let rm = [dot(r[0], ms), dot(r[1], ms), dot(r[2], ms)];
    Similarity {
        s,
        r,
        t: sub(md, scale(rm, s)),
    }
}

fn nearest(p: V, targets: &[V]) -> (usize, f64) {
    targets
        .iter()
        .enumerate()
        .map(|(i, q)| (i, dist2(p, *q)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, f64::INFINITY))
}

fn rms(joints: &[V], sim: &Similarity, targets: &[V]) -> f64 {
    if joints.is_empty() || targets.is_empty() {
        return 0.0;
    }
    (joints
        .iter()
        .map(|j| nearest(sim.apply(*j), targets).1)
        .sum::<f64>()
        / joints.len() as f64)
        .sqrt()
}

/// Options of [`fit`].
#[derive(Debug, Clone)]
pub struct FitOpts {
    pub free_rotation: bool,
    pub iterations: usize,
    /// Fraction of pairs kept each ICP step.
    pub keep: f64,
}

impl Default for FitOpts {
    fn default() -> Self {
        FitOpts {
            free_rotation: false,
            iterations: 40,
            keep: 0.8,
        }
    }
}

/// The fitted rig and its report. `targets`: curve-skeleton nodes (or any centreline points); `landmarks`:
/// reference bone name → point (the bone's head; `name:tail` for its tail); `height_points`: points whose vertical
/// extent sets the starting scale when there are fewer than three landmarks (the mesh surface).
pub fn fit(
    template: &RigDef,
    targets: &[V],
    landmarks: &[(String, V)],
    height_points: &[V],
    opts: &FitOpts,
) -> Result<(RigDef, Json), String> {
    if targets.len() < 3 {
        return Err(
            "template fit needs at least 3 target points (the mesh's curve skeleton)".into(),
        );
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for b in &template.bones {
        for p in [d(b.head), d(b.tail)] {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    let height = (hi[2] - lo[2]).max(1e-6);
    let mut joints: Vec<V> = Vec::new();
    for b in &template.bones {
        if f64::from((b.tail - b.head).length()) >= 0.03 * height {
            for p in [d(b.head), d(b.tail)] {
                if !joints.iter().any(|q| dist2(*q, p) < 1e-10) {
                    joints.push(p);
                }
            }
        }
    }
    if joints.len() < 3 {
        return Err("template fit needs at least 3 distinct template joints".into());
    }
    // landmark pairs
    let mut lm_src = Vec::new();
    let mut lm_dst = Vec::new();
    for (name, p) in landmarks {
        let (bone, tail) = match name.strip_suffix(":tail") {
            Some(b) => (b, true),
            None => (name.as_str(), false),
        };
        let b = template
            .bones
            .iter()
            .find(|x| x.name == bone)
            .ok_or_else(|| {
                format!("landmark '{name}': no reference bone '{bone}' in the template")
            })?;
        lm_src.push(d(if tail { b.tail } else { b.head }));
        lm_dst.push(*p);
    }
    let rot = if opts.free_rotation {
        Rotation::Free
    } else {
        Rotation::Yaw
    };
    let yaw = rot == Rotation::Yaw;
    let start = if lm_src.len() >= 3 {
        umeyama(&lm_src, &lm_dst, &vec![1.0; lm_src.len()], rot)
    } else {
        let pts = if height_points.is_empty() {
            targets
        } else {
            height_points
        };
        let (mut a, mut b) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in pts {
            for k in 0..3 {
                a[k] = a[k].min(p[k]);
                b[k] = b[k].max(p[k]);
            }
        }
        if b[2] <= a[2] {
            return Err("template fit needs a positive height or at least 3 landmarks".into());
        }
        let s = (b[2] - a[2]) / height;
        let c_t = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, lo[2]];
        let c_m = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, a[2]];
        Similarity {
            s,
            t: sub(c_m, scale(c_t, s)),
            ..Similarity::IDENTITY
        }
    };
    let rms_start = rms(&joints, &start, targets);
    let mut sim = start;
    let mut iters = 0;
    for _ in 0..opts.iterations {
        iters += 1;
        let mut pairs: Vec<(V, V, f64)> = joints
            .iter()
            .map(|j| {
                let (k, e) = nearest(sim.apply(*j), targets);
                (*j, targets[k], e)
            })
            .collect();
        pairs.sort_by(|a, b| a.2.total_cmp(&b.2));
        pairs.truncate(
            ((pairs.len() as f64 * opts.keep).ceil() as usize)
                .max(3)
                .min(pairs.len()),
        );
        let mut src: Vec<V> = pairs.iter().map(|p| p.0).collect();
        let mut dst: Vec<V> = pairs.iter().map(|p| p.1).collect();
        let mut w = vec![1.0; src.len()];
        // landmarks weigh as much as all the ICP pairs together
        let lw = if lm_src.is_empty() {
            0.0
        } else {
            src.len() as f64 / lm_src.len() as f64
        };
        src.extend(lm_src.iter().copied());
        dst.extend(lm_dst.iter().copied());
        w.extend(std::iter::repeat_n(lw, lm_src.len()));
        let next = umeyama(&src, &dst, &w, rot);
        let moved = joints
            .iter()
            .map(|j| dist2(next.apply(*j), sim.apply(*j)))
            .fold(0.0, f64::max)
            .sqrt();
        sim = next;
        if moved < 1e-6 * height * sim.s {
            break;
        }
    }
    let rms_end = rms(&joints, &sim, targets);
    let lm_res = if lm_src.is_empty() {
        Json::Null
    } else {
        let e: f64 = lm_src
            .iter()
            .zip(&lm_dst)
            .map(|(a, b)| dist2(sim.apply(*a), *b))
            .sum::<f64>()
            / lm_src.len() as f64;
        Json::num(e.sqrt())
    };
    let mut rig = template.clone();
    let to = |p: Vec3| {
        let q = sim.apply(d(p));
        Vec3::new(q[0] as f32, q[1] as f32, q[2] as f32)
    };
    for b in &mut rig.bones {
        b.head = to(b.head);
        b.tail = to(b.tail);
    }
    let (deg, axis) = sim.angle_axis();
    let v3 = |v: V| Json::Arr(v.iter().map(|x| Json::num(*x)).collect());
    let report = Json::obj(vec![
        ("scale".into(), Json::num(sim.s)),
        ("rotation_deg".into(), Json::num(deg)),
        ("axis".into(), v3(axis)),
        ("translation".into(), v3(sim.t)),
        (
            "start".into(),
            Json::s(if lm_src.len() >= 3 {
                "landmarks"
            } else {
                "bounding box"
            }),
        ),
        (
            "rotation".into(),
            Json::s(if yaw { "yaw about +Z" } else { "free" }),
        ),
        ("joints".into(), Json::num(joints.len() as f64)),
        ("targets".into(), Json::num(targets.len() as f64)),
        ("iterations".into(), Json::num(iters as f64)),
        ("rms_start".into(), Json::num(rms_start)),
        ("rms".into(), Json::num(rms_end)),
        ("landmark_rms".into(), lm_res),
    ]);
    Ok((rig, report))
}

/// `{points:[[x,y,z],...] (mesh surface, +Z up), preset?:human, targets?:[[x,y,z],...], landmarks?:{bone: [x,y,z]},
/// voxel?, free?, iterations?}` → `{rig, fit}`. Without `targets` the mesh's curve skeleton is extracted (voxel
/// default: 3% of the mesh height).
pub fn fit_json(args: &Json) -> Result<Json, String> {
    let point = |v: &Json, label: &str| -> Result<V, String> {
        let coords = v
            .as_arr()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| format!("{label} must be [x,y,z]"))?;
        let mut p = [0.0; 3];
        for (i, coord) in coords.iter().enumerate() {
            p[i] = coord
                .as_f64()
                .filter(|n| (*n as f32).is_finite())
                .ok_or_else(|| format!("{label}[{i}] must be a finite coordinate"))?;
        }
        Ok(p)
    };
    let pts = |v: &Json, what: &str| -> Result<Vec<V>, String> {
        v.as_arr()
            .ok_or(format!("{what} must be [[x,y,z],...]"))?
            .iter()
            .enumerate()
            .map(|(i, p)| point(p, &format!("{what}[{i}]")))
            .collect()
    };
    let points = match args.get("points") {
        Some(p) => pts(p, "points")?,
        None => Vec::new(),
    };
    let preset = args.get("preset").and_then(Json::as_str).unwrap_or("human");
    let template = crate::presets::by_name(preset, "character1")?;
    let targets = match args.get("targets") {
        Some(t) => pts(t, "targets")?,
        None => {
            if points.len() < 10 {
                return Err("template fit needs \"points\" (mesh surface) or \"targets\"".into());
            }
            let (lo, hi) = points
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| {
                    (a.min(p[2]), b.max(p[2]))
                });
            let voxel = args
                .get("voxel")
                .map(|v| {
                    v.as_f64()
                        .filter(|n| (*n as f32).is_finite() && *n > 0.0)
                        .ok_or("voxel must be a positive, finite number")
                })
                .transpose()?
                .unwrap_or(0.03 * (hi - lo).max(1e-3));
            let surf: Vec<Vec3> = points
                .iter()
                .map(|p| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32))
                .collect();
            crate::skeletonize::extract_curve_skeleton(&surf, voxel as f32)
                .nodes
                .iter()
                .map(|n| d(n.position))
                .collect()
        }
    };
    let mut landmarks = Vec::new();
    if let Some(l) = args.get("landmarks") {
        for (k, v) in l.as_obj().ok_or("landmarks must be {bone: [x,y,z]}")? {
            landmarks.push((k.clone(), point(v, &format!("landmarks.{k}"))?));
        }
    }
    let opts = FitOpts {
        free_rotation: args.get("free").and_then(Json::as_bool).unwrap_or(false),
        iterations: args
            .get("iterations")
            .and_then(Json::as_f64)
            .map_or(40, |n| n.clamp(1.0, 500.0) as usize),
        ..FitOpts::default()
    };
    let (rig, report) = fit(&template, &targets, &landmarks, &points, &opts)?;
    Ok(Json::obj(vec![
        ("rig".into(), rig.to_json()),
        ("fit".into(), report),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joints_of(rig: &RigDef) -> Vec<V> {
        let mut out = Vec::new();
        for b in &rig.bones {
            for p in [d(b.head), d(b.tail)] {
                out.push(p);
            }
        }
        out
    }

    #[test]
    fn free_half_turn_preserves_the_axis_in_the_report() {
        let sim = Similarity {
            r: [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
            ..Similarity::IDENTITY
        };
        let (deg, axis) = sim.angle_axis();
        assert!((deg - 180.0).abs() < 1e-8);
        assert!(dist2(axis, scale([1.0, 1.0, 0.0], 0.5_f64.sqrt())) < 1e-12);
    }

    #[test]
    fn invalid_points_and_zero_height_do_not_generate_a_rig() {
        for input in [
            r#"{"targets":[[0,0,0],[1,0,null],[0,0,2]]}"#,
            r#"{"targets":[[0,0,0],[1,0,0],[0,1,0]]}"#,
            r#"{"targets":[[0,0,0],[1,0,0],[0,0,2]],"landmarks":{"head_ref.x":[0,"y",1]}}"#,
        ] {
            assert!(
                fit_json(&crate::json::parse(input).unwrap()).is_err(),
                "{input}"
            );
        }
    }

    #[test]
    fn umeyama_recovers_a_similarity() {
        let truth = Similarity {
            s: 1.7,
            r: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            t: [0.3, -2.0, 0.5],
        };
        let src: Vec<V> = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.2, 0.0],
            [0.0, 1.0, 0.3],
            [0.2, 0.1, 1.0],
            [0.5, 0.5, 0.5],
        ];
        let dst: Vec<V> = src.iter().map(|p| truth.apply(*p)).collect();
        for rot in [Rotation::Free, Rotation::Yaw] {
            let fit = umeyama(&src, &dst, &[1.0; 5], rot);
            assert!((fit.s - 1.7).abs() < 1e-9, "{fit:?}");
            for p in &src {
                assert!(dist2(fit.apply(*p), truth.apply(*p)) < 1e-16);
            }
        }
    }

    #[test]
    fn icp_lands_the_template_on_a_turned_scaled_copy_of_itself() {
        let template = crate::presets::human("t");
        let truth = Similarity {
            s: 1.15,
            r: {
                let (s, c) = 0.6f64.sin_cos();
                [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
            },
            t: [0.4, 0.2, 0.0],
        };
        // dense targets along every bone of the moved template, standing in for a curve skeleton
        let mut targets = Vec::new();
        for b in &template.bones {
            for k in 0..=8 {
                let p = d(b.head.lerp(b.tail, k as f32 / 8.0));
                targets.push(truth.apply(p));
            }
        }
        let lms: Vec<(String, V)> = ["head_ref.x", "hand_ref.l", "hand_ref.r", "foot_ref.l"]
            .iter()
            .map(|n| {
                let b = template.bones.iter().find(|b| b.name == *n).unwrap();
                (n.to_string(), truth.apply(d(b.head)))
            })
            .collect();
        let (rig, rep) = fit(&template, &targets, &lms, &[], &FitOpts::default()).unwrap();
        assert!(
            rep.get("rms").and_then(Json::as_f64).unwrap() < 1e-3,
            "{}",
            crate::json::stringify(&rep)
        );
        for (a, b) in joints_of(&rig).iter().zip(joints_of(&template).iter()) {
            assert!(dist2(*a, truth.apply(*b)) < 1e-6);
        }
        // without landmarks, from the bounding box, the yaw-only fit still finds the turn
        let (_, rep) = fit(&template, &targets, &[], &targets, &FitOpts::default()).unwrap();
        let deg = rep.get("rotation_deg").and_then(Json::as_f64).unwrap();
        assert!(
            (deg - 0.6f64.to_degrees()).abs() < 2.0,
            "{}",
            crate::json::stringify(&rep)
        );
        assert!(
            rep.get("rms").and_then(Json::as_f64).unwrap()
                < rep.get("rms_start").and_then(Json::as_f64).unwrap()
        );
        assert!(fit(
            &template,
            &targets,
            &[("nope".into(), [0.0; 3])],
            &[],
            &FitOpts::default()
        )
        .is_err());
    }
}
