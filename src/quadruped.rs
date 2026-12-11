// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Zero-marker quadruped detection and Dog/Horse template fitting (deterministic geometry, no AI).
//!
//! [`measure_quadruped`] reads a dense surface point cloud (+Z up, any heading, any position) and finds:
//!
//! * the body axis (principal horizontal direction) and which end is the head;
//! * the four paws, as ground-contact clusters paired left/right in a front and a hind group. Clusters on the
//!   midline (a muzzle or a tail tip touching the ground) and clusters stretched along the body (a tail lying on the
//!   ground) are not legs and are left out;
//! * trunk measurements: back (top line) and belly heights in the middle of the body, the spine height, and the
//!   head and tail extremes.
//!
//! [`fit_quadruped`] maps the Dog or Horse template onto those measurements: heights scale so the spine sits inside
//! the trunk, the body axis is mapped piecewise through head tip, front paws, hind paws and tail tip, and each leg
//! chain is pulled onto its paw with a weight that fades to zero at the shoulder/hip, so the leg reaches the ground
//! where the mesh does without tearing it off the trunk.
//!
//! The fitted rig stays in the template frame (facing -Y, `.l` = +X, ground at z = 0), which every downstream step
//! (pole placement, bone rolls, export) assumes. The returned [`QuadrupedFit::origin`] and
//! [`QuadrupedFit::heading_deg`] place it on the mesh: `world = origin + Rz(heading) * rig`. Hosts apply that to
//! the armature object; [`transform_rig`] applies it to the bones instead.

use crate::json::Json;
use crate::mathx::Vec3;
use crate::rigdef::RigDef;
use std::collections::{HashMap, VecDeque};

/// Withers (back) height in meters from which the Horse template is recommended instead of the Dog one. The tallest
/// dog breeds stand below 0.9 m at the withers; ponies and horses stand above 1.0 m.
pub const HORSE_MIN_BACK_HEIGHT_M: f32 = 1.0;
/// Fraction of the height, at the bottom, whose points count as ground contacts.
const CONTACT_SLICE: f32 = 0.05;
/// Contact grid cell, as a fraction of the body length.
const CONTACT_CELL: f32 = 0.02;
/// Minimum left/right and front/hind separation of paws, as a fraction of the body length.
const MIN_PAW_GAP: f32 = 0.02;
/// The two paws of a pair stand within this fraction of the body length of each other along the body.
const PAIR_MAX_STAGGER: f32 = 0.25;
/// Spine height between belly (0) and back (1).
const SPINE_DEPTH: f32 = 0.62;

/// The four paws, in [`LEG_NAMES`] order.
pub const LEG_NAMES: [&str; 4] = ["front.l", "front.r", "hind.l", "hind.r"];

/// What [`measure_quadruped`] found. Positions are world space unless noted.
#[derive(Debug, Clone)]
pub struct QuadrupedMeasure {
    /// Horizontal unit vector toward the head.
    pub forward: Vec3,
    /// Horizontal unit vector toward the creature's left (`up x forward`).
    pub left: Vec3,
    /// Ground point under the middle of the body: midway between the front and hind paws, on the paw midline.
    pub origin: Vec3,
    /// Heading in degrees: the rotation about +Z that turns the template's -Y facing into `forward`.
    pub heading_deg: f32,
    pub ground_z: f32,
    /// Paw contact centroids (world), in [`LEG_NAMES`] order.
    pub paws: [Vec3; 4],
    /// Back (top line) height above the ground, measured in the middle of the trunk.
    pub back_height: f32,
    /// Belly height above the ground, measured in the middle of the trunk.
    pub belly_height: f32,
    /// Belly height over back height: leg length relative to the body.
    pub leg_ratio: f32,
    /// Distance along `forward` from `origin` to the head tip (positive) and to the tail tip (negative).
    pub head_reach: f32,
    pub tail_reach: f32,
    /// Overall size: extent along the body axis, across it, and height.
    pub length: f32,
    pub width: f32,
    pub height: f32,
    /// `dog` or `horse` (from the back height, see [`HORSE_MIN_BACK_HEIGHT_M`]).
    pub recommended_preset: String,
    /// Contact clusters that were not used as paws (midline or stretched along the body).
    pub ignored_contacts: usize,
}

impl QuadrupedMeasure {
    pub fn to_json(&self) -> Json {
        let v = |p: Vec3| Json::Arr(p.to_array().iter().map(|c| Json::num(*c as f64)).collect());
        Json::obj(vec![
            ("forward".into(), v(self.forward)),
            ("left".into(), v(self.left)),
            ("origin".into(), v(self.origin)),
            ("heading_deg".into(), Json::num(self.heading_deg as f64)),
            ("ground_z".into(), Json::num(self.ground_z as f64)),
            (
                "paws".into(),
                Json::obj(
                    LEG_NAMES
                        .iter()
                        .zip(self.paws)
                        .map(|(n, p)| ((*n).to_string(), v(p)))
                        .collect(),
                ),
            ),
            ("back_height".into(), Json::num(self.back_height as f64)),
            ("belly_height".into(), Json::num(self.belly_height as f64)),
            ("leg_ratio".into(), Json::num(self.leg_ratio as f64)),
            ("head_reach".into(), Json::num(self.head_reach as f64)),
            ("tail_reach".into(), Json::num(self.tail_reach as f64)),
            ("length".into(), Json::num(self.length as f64)),
            ("width".into(), Json::num(self.width as f64)),
            ("height".into(), Json::num(self.height as f64)),
            (
                "recommended_preset".into(),
                Json::s(&self.recommended_preset),
            ),
            (
                "ignored_contacts".into(),
                Json::num(self.ignored_contacts as f64),
            ),
        ])
    }
}

/// A connected ground-contact cluster in body coordinates (`u` along the body axis, `v` across it).
#[derive(Debug, Clone)]
struct Contact {
    u: f32,
    v: f32,
    u_ext: f32,
    v_ext: f32,
}

/// Principal horizontal axis of the points (unit, z = 0).
fn principal_axis(points: &[Vec3]) -> Vec3 {
    let n = points.len() as f64;
    let (mut mx, mut my) = (0.0f64, 0.0f64);
    for p in points {
        mx += p.x as f64;
        my += p.y as f64;
    }
    mx /= n;
    my /= n;
    let (mut sxx, mut syy, mut sxy) = (0.0f64, 0.0f64, 0.0f64);
    for p in points {
        let (dx, dy) = (p.x as f64 - mx, p.y as f64 - my);
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    let angle = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    Vec3::new(angle.cos() as f32, angle.sin() as f32, 0.0)
}

/// Connected clusters (8-neighbourhood on a square grid of `cell`) of 2D points.
fn clusters(uv: &[(f32, f32)], cell: f32) -> Vec<Contact> {
    let key = |(u, v): (f32, f32)| ((u / cell).floor() as i64, (v / cell).floor() as i64);
    let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, p) in uv.iter().enumerate() {
        cells.entry(key(*p)).or_default().push(i);
    }
    let mut keys: Vec<(i64, i64)> = cells.keys().copied().collect();
    keys.sort_unstable();
    let mut seen: HashMap<(i64, i64), bool> = HashMap::new();
    let mut out = Vec::new();
    for start in keys {
        if seen.contains_key(&start) {
            continue;
        }
        seen.insert(start, true);
        let mut queue = VecDeque::from([start]);
        let mut members = Vec::new();
        while let Some(c) = queue.pop_front() {
            members.extend(cells.get(&c).into_iter().flatten().copied());
            for du in -1..=1 {
                for dv in -1..=1 {
                    let nb = (c.0 + du, c.1 + dv);
                    if cells.contains_key(&nb) && !seen.contains_key(&nb) {
                        seen.insert(nb, true);
                        queue.push_back(nb);
                    }
                }
            }
        }
        let (mut su, mut sv) = (0.0f32, 0.0f32);
        let (mut u0, mut u1, mut v0, mut v1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for &i in &members {
            let (u, v) = uv[i];
            su += u;
            sv += v;
            u0 = u0.min(u);
            u1 = u1.max(u);
            v0 = v0.min(v);
            v1 = v1.max(v);
        }
        let n = members.len() as f32;
        out.push(Contact {
            u: su / n,
            v: sv / n,
            u_ext: u1 - u0,
            v_ext: v1 - v0,
        });
    }
    out
}

/// Left paw `(u, v)`, right paw `(u, v)`, and how many midline clusters were dropped.
type PawPair = ((f32, f32), (f32, f32), usize);

/// Pick the left (outermost `v` above `v_center`) and right (outermost below) paw of one leg pair. Clusters near
/// the body's midline (a muzzle or tail tip on the ground) are dropped first, so a midline contact never stands in
/// for a lifted paw; the two paws must also sit at a similar place along the body. A single cluster wide enough to
/// hold two paws is split at its largest `v` gap, and each half must be a paw-sized share of the points on its own
/// side of the midline.
fn pair_paws(
    group: &[Contact],
    members: &[(f32, f32)],
    min_gap: f32,
    v_center: f32,
    length: f32,
) -> Result<PawPair, String> {
    if group.len() >= 2 {
        let reach = group
            .iter()
            .map(|c| (c.v - v_center).abs())
            .fold(0.0f32, f32::max);
        let off_midline = |c: &&Contact| (c.v - v_center).abs() > (0.3 * reach).max(min_gap * 0.5);
        let l = group
            .iter()
            .filter(off_midline)
            .filter(|c| c.v > v_center)
            .max_by(|a, b| a.v.total_cmp(&b.v));
        let r = group
            .iter()
            .filter(off_midline)
            .filter(|c| c.v < v_center)
            .min_by(|a, b| a.v.total_cmp(&b.v));
        let (Some(l), Some(r)) = (l, r) else {
            return Err(
                "a leg pair has contacts on one side of the body only (a paw is lifted, or a midline contact)"
                    .into(),
            );
        };
        if l.v - r.v < min_gap {
            return Err("left and right paws overlap".into());
        }
        if (l.u - r.u).abs() > PAIR_MAX_STAGGER * length {
            return Err(format!(
                "left and right paws of a pair are {:.3} apart along the body (more than {:.0}% of its length)",
                (l.u - r.u).abs(),
                PAIR_MAX_STAGGER * 100.0
            ));
        }
        return Ok(((l.u, l.v), (r.u, r.v), group.len() - 2));
    }
    // One cluster: paws touching or nearly so. Split at the largest gap across the body.
    let mut vs: Vec<(f32, f32)> = members.to_vec();
    vs.sort_by(|a, b| a.1.total_cmp(&b.1));
    let gap = vs
        .windows(2)
        .enumerate()
        .max_by(|a, b| (a.1[1].1 - a.1[0].1).total_cmp(&(b.1[1].1 - b.1[0].1)));
    let Some((at, w)) = gap else {
        return Err("a leg pair has no contact points".into());
    };
    if w[1].1 - w[0].1 < min_gap * 0.5 {
        return Err("only one paw found in a leg pair (paws merged or a leg is lifted)".into());
    }
    let (right, left) = (&vs[..=at], &vs[at + 1..]);
    let min_side = (vs.len() / 5).max(3);
    let on_side = |s: &[(f32, f32)], above: bool| {
        s.len() >= min_side && s.iter().filter(|p| (p.1 > v_center) == above).count() * 2 > s.len()
    };
    if !on_side(left, true) || !on_side(right, false) {
        return Err(
            "one contact cluster that does not split into a left and a right paw (a tail tip or a lifted leg?)"
                .into(),
        );
    }
    let mean = |s: &[(f32, f32)]| {
        let n = s.len().max(1) as f32;
        (
            s.iter().map(|p| p.0).sum::<f32>() / n,
            s.iter().map(|p| p.1).sum::<f32>() / n,
        )
    };
    Ok((mean(&vs[at + 1..]), mean(&vs[..=at]), 0))
}

/// Find the body axis, head end, four paws and trunk measurements of a quadruped point cloud (+Z up). Errors when
/// the points do not stand on four paws in two left/right pairs.
pub fn measure_quadruped(points: &[Vec3]) -> Result<QuadrupedMeasure, String> {
    if points.len() < 32 {
        return Err("too few points to measure a quadruped".into());
    }
    let ground_z = points.iter().map(|p| p.z).fold(f32::MAX, f32::min);
    let top_z = points.iter().map(|p| p.z).fold(f32::MIN, f32::max);
    let height = top_z - ground_z;
    if height.is_nan() || height <= 1e-4 {
        return Err("the points are flat".into());
    }
    let axis = principal_axis(points);
    let across = Vec3::new(-axis.y, axis.x, 0.0);
    let uv: Vec<(f32, f32)> = points
        .iter()
        .map(|p| (p.dot(axis), p.dot(across)))
        .collect();
    let (u_min, u_max) = uv
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.0), b.max(p.0)));
    let (v_min, v_max) = uv
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.1), b.max(p.1)));
    let length = u_max - u_min;
    let width = v_max - v_min;
    if length < 0.7 * height {
        return Err(format!(
            "body is upright, not horizontal (length {length:.3} < 0.7 x height {height:.3})"
        ));
    }

    // Ground contacts, minus clusters stretched along the body (a tail lying on the ground).
    let cell = (CONTACT_CELL * length).max(1e-4);
    let slice: Vec<(f32, f32)> = points
        .iter()
        .zip(&uv)
        .filter(|(p, _)| p.z <= ground_z + CONTACT_SLICE * height)
        .map(|(_, q)| *q)
        .collect();
    let all = clusters(&slice, cell);
    let stretched = |c: &Contact| c.u_ext > 0.12 * length && c.u_ext > 2.5 * c.v_ext.max(cell);
    let mut contacts: Vec<Contact> = all.iter().filter(|c| !stretched(c)).cloned().collect();
    let mut ignored = all.len() - contacts.len();
    if contacts.len() < 2 {
        return Err(format!(
            "{} ground contact cluster(s); a quadruped stands on four paws",
            contacts.len()
        ));
    }
    // Front/hind split at the largest gap between contact clusters along the body.
    contacts.sort_by(|a, b| a.u.total_cmp(&b.u));
    let split = contacts
        .windows(2)
        .enumerate()
        .max_by(|a, b| (a.1[1].u - a.1[0].u).total_cmp(&(b.1[1].u - b.1[0].u)))
        .map(|(i, _)| i + 1)
        .unwrap_or(1);
    let (low, high) = contacts.split_at(split);
    let gap_u = high[0].u - low[low.len() - 1].u;
    if gap_u < 0.2 * length {
        return Err(format!(
            "no front/hind gap between the ground contacts ({gap_u:.3} < 20% of the body length)"
        ));
    }
    let members_of = |group: &[Contact]| -> Vec<(f32, f32)> {
        let (a, b) = (
            group.iter().map(|c| c.u - c.u_ext).fold(f32::MAX, f32::min),
            group.iter().map(|c| c.u + c.u_ext).fold(f32::MIN, f32::max),
        );
        slice
            .iter()
            .filter(|q| q.0 >= a && q.0 <= b)
            .copied()
            .collect()
    };
    let min_gap = MIN_PAW_GAP * length;
    // Body midline across: the median of all points (the trunk outweighs any limb on one side).
    let mut v_sorted: Vec<f32> = uv.iter().map(|q| q.1).collect();
    v_sorted.sort_by(f32::total_cmp);
    let v_center = v_sorted[v_sorted.len() / 2];
    let (low_l, low_r, low_ignored) = pair_paws(low, &members_of(low), min_gap, v_center, length)?;
    let (high_l, high_r, high_ignored) =
        pair_paws(high, &members_of(high), min_gap, v_center, length)?;
    ignored += low_ignored + high_ignored;

    // Head end: more body beyond the paws (neck + head outweigh a tail), raised by how high that end reaches.
    let (low_u, high_u) = ((low_l.0 + low_r.0) * 0.5, (high_l.0 + high_r.0) * 0.5);
    let end_score = |beyond: &dyn Fn(f32) -> bool| {
        let mut count = 0usize;
        let mut top = ground_z;
        for (p, q) in points.iter().zip(&uv) {
            if beyond(q.0) {
                count += 1;
                top = top.max(p.z);
            }
        }
        count as f32 * (1.0 + (top - ground_z) / height)
    };
    let high_is_head = end_score(&|u| u > high_u) >= end_score(&|u| u < low_u);
    // Body frame: `fwd` points to the head; `left` = up x forward. Re-express paws in (forward, left).
    let (fwd, sign) = if high_is_head {
        (axis, 1.0f32)
    } else {
        (axis * -1.0, -1.0f32)
    };
    let left = Vec3::new(-fwd.y, fwd.x, 0.0);
    // (u, v) -> (forward coordinate, left coordinate). `left` = sign * across.
    let to_fl = |(u, v): (f32, f32)| (u * sign, v * sign);
    let (front_pair, hind_pair) = if high_is_head {
        ((high_l, high_r), (low_l, low_r))
    } else {
        ((low_l, low_r), (high_l, high_r))
    };
    // pair_paws named the larger-v paw "left"; in the flipped frame larger v is the creature's right.
    let order = |(a, b): ((f32, f32), (f32, f32))| {
        let (fa, fb) = (to_fl(a), to_fl(b));
        if fa.1 >= fb.1 {
            (fa, fb)
        } else {
            (fb, fa)
        }
    };
    let (front_l, front_r) = order(front_pair);
    let (hind_l, hind_r) = order(hind_pair);
    let paws_fl = [front_l, front_r, hind_l, hind_r];
    let mid_f = (front_l.0 + front_r.0 + hind_l.0 + hind_r.0) * 0.25;
    let mid_l = (front_l.1 + front_r.1 + hind_l.1 + hind_r.1) * 0.25;
    let world = |(f, l): (f32, f32), z: f32| fwd * f + left * l + Vec3::new(0.0, 0.0, z);
    let origin = world((mid_f, mid_l), ground_z);
    let paws = paws_fl.map(|p| world(p, ground_z));

    // Trunk: the middle half between the front and hind paws, where no leg reaches.
    let front_f = (front_l.0 + front_r.0) * 0.5;
    let hind_f = (hind_l.0 + hind_r.0) * 0.5;
    let (a, b) = (
        hind_f + 0.25 * (front_f - hind_f),
        hind_f + 0.75 * (front_f - hind_f),
    );
    let mut back = f32::MIN;
    let mut belly = f32::MAX;
    for (p, q) in points.iter().zip(&uv) {
        let f = q.0 * sign;
        if f >= a && f <= b {
            back = back.max(p.z);
            belly = belly.min(p.z);
        }
    }
    if back <= belly || belly <= ground_z + CONTACT_SLICE * height {
        return Err("no trunk found above the ground between the front and hind legs".into());
    }
    let (back_height, belly_height) = (back - ground_z, belly - ground_z);
    let fs: Vec<f32> = uv.iter().map(|q| q.0 * sign - mid_f).collect();
    let head_reach = fs.iter().copied().fold(f32::MIN, f32::max);
    let tail_reach = fs.iter().copied().fold(f32::MAX, f32::min);
    let heading_deg = fwd.x.atan2(-fwd.y).to_degrees();
    Ok(QuadrupedMeasure {
        forward: fwd,
        left,
        origin,
        heading_deg,
        ground_z,
        paws,
        back_height,
        belly_height,
        leg_ratio: belly_height / back_height,
        head_reach,
        tail_reach,
        length,
        width,
        height,
        recommended_preset: if back_height >= HORSE_MIN_BACK_HEIGHT_M {
            "horse".into()
        } else {
            "dog".into()
        },
        ignored_contacts: ignored,
    })
}

/// A template fitted to a quadruped mesh.
#[derive(Debug, Clone)]
pub struct QuadrupedFit {
    /// The fitted rig in the template frame (facing -Y, `.l` = +X, ground at z = 0).
    pub rig: RigDef,
    pub measure: QuadrupedMeasure,
    /// Where the rig's origin sits on the mesh, and its rotation about +Z: `world = origin + Rz(heading) * rig`.
    pub origin: Vec3,
    pub heading_deg: f32,
    /// Largest horizontal distance between a fitted paw (toes) and the detected paw, in the rig frame.
    pub paw_error: f32,
}

impl QuadrupedFit {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("rig".into(), self.rig.to_json()),
            ("measure".into(), self.measure.to_json()),
            (
                "origin".into(),
                Json::Arr(
                    self.origin
                        .to_array()
                        .iter()
                        .map(|c| Json::num(*c as f64))
                        .collect(),
                ),
            ),
            ("heading_deg".into(), Json::num(self.heading_deg as f64)),
            ("paw_error".into(), Json::num(self.paw_error as f64)),
        ])
    }
}

/// Rotate a point about +Z by `heading_deg` and add `origin`.
pub fn to_world(p: Vec3, origin: Vec3, heading_deg: f32) -> Vec3 {
    let (s, c) = heading_deg.to_radians().sin_cos();
    origin + Vec3::new(c * p.x - s * p.y, s * p.x + c * p.y, p.z)
}

/// The rig with every bone moved by `world = origin + Rz(heading) * bone` (for consumers that want world bones).
pub fn transform_rig(rig: &RigDef, origin: Vec3, heading_deg: f32) -> RigDef {
    let mut out = rig.clone();
    for b in &mut out.bones {
        b.head = to_world(b.head, origin, heading_deg);
        b.tail = to_world(b.tail, origin, heading_deg);
    }
    out
}

/// Piecewise-linear map through sorted `(from, to)` knots, extrapolating with the end segments.
fn piecewise(knots: &[(f32, f32)], x: f32) -> f32 {
    let seg = |a: (f32, f32), b: (f32, f32)| {
        let d = b.0 - a.0;
        if d.abs() < 1e-6 {
            a.1
        } else {
            a.1 + (x - a.0) * (b.1 - a.1) / d
        }
    };
    if knots.len() < 2 {
        return knots.first().map_or(x, |k| x - k.0 + k.1);
    }
    for w in knots.windows(2) {
        if x <= w[1].0 {
            return seg(w[0], w[1]);
        }
    }
    seg(knots[knots.len() - 2], knots[knots.len() - 1])
}

/// Leg chains of the Dog/Horse templates (top bone first) with the paw bone.
const LEG_CHAINS: [(&str, &[&str]); 2] = [
    (
        "front",
        &[
            "front_shoulder",
            "front_arm",
            "front_forearm",
            "front_foot",
            "front_toes",
        ],
    ),
    (
        "hind",
        &["hind_thigh", "hind_leg", "hind_foot", "hind_toes"],
    ),
];

/// Fit the Dog or Horse template (`preset`, or the measured recommendation when `None`) to a quadruped point cloud.
pub fn fit_quadruped(points: &[Vec3], preset: Option<&str>) -> Result<QuadrupedFit, String> {
    let m = measure_quadruped(points)?;
    let preset = preset.unwrap_or(&m.recommended_preset);
    let template = match preset {
        "dog" => crate::presets::dog("quadruped"),
        "horse" => crate::presets::horse("quadruped"),
        other => {
            return Err(format!(
                "fit_quadruped needs preset dog or horse, got '{other}'"
            ))
        }
    };
    // Detected paws in the rig frame: x = left, y = -forward, relative to the origin.
    let rel = |p: Vec3| {
        let d = p - m.origin;
        Vec3::new(d.dot(m.left), -d.dot(m.forward), 0.0)
    };
    let paws = m.paws.map(rel);
    let bone = |n: &str| template.bone(n).ok_or(format!("template lacks {n}"));
    let paw_of = |stem: &str, s: &str| -> Result<Vec3, String> {
        let b = bone(&format!("{stem}_ref.{s}"))?;
        Ok((b.head + b.tail) * 0.5)
    };
    let t_paws = [
        paw_of("front_toes", "l")?,
        paw_of("front_toes", "r")?,
        paw_of("hind_toes", "l")?,
        paw_of("hind_toes", "r")?,
    ];

    // Heights: put the template spine at SPINE_DEPTH between the measured belly and back.
    let spine: Vec<f32> = template
        .bones
        .iter()
        .filter(|b| b.limb == "spine")
        .flat_map(|b| [b.head.z, b.tail.z])
        .collect();
    let t_spine = spine.iter().sum::<f32>() / spine.len().max(1) as f32;
    let m_spine = m.belly_height + SPINE_DEPTH * (m.back_height - m.belly_height);
    let sz = m_spine / t_spine.max(1e-4);

    // Body axis (y): knots at head tip, front paws, hind paws, tail tip (y grows toward the tail).
    let t_y = |pred: &dyn Fn(f32, f32) -> bool| {
        template
            .bones
            .iter()
            .flat_map(|b| [b.head.y, b.tail.y])
            .fold(
                f32::NAN,
                |acc, y| if acc.is_nan() || pred(y, acc) { y } else { acc },
            )
    };
    let t_head = t_y(&|y, acc| y < acc);
    let t_tail = t_y(&|y, acc| y > acc);
    let t_front = (t_paws[0].y + t_paws[1].y) * 0.5;
    let t_hind = (t_paws[2].y + t_paws[3].y) * 0.5;
    let m_front = (paws[0].y + paws[1].y) * 0.5;
    let m_hind = (paws[2].y + paws[3].y) * 0.5;
    let knots = [
        (t_head, -m.head_reach),
        (t_front, m_front),
        (t_hind, m_hind),
        (t_tail, -m.tail_reach),
    ];
    if knots
        .windows(2)
        .any(|w| w[1].0 <= w[0].0 || w[1].1 <= w[0].1)
    {
        return Err("head, front paws, hind paws and tail are not in order along the body".into());
    }
    // Width (x): mean lateral paw offset.
    let t_w: f32 = t_paws.iter().map(|p| p.x.abs()).sum::<f32>() / 4.0;
    let m_w: f32 = paws.iter().map(|p| p.x.abs()).sum::<f32>() / 4.0;
    let sx = (m_w / t_w.max(1e-4)).clamp(0.4 * sz, 2.5 * sz);
    let map = |p: Vec3| Vec3::new(p.x * sx, piecewise(&knots, p.y), p.z * sz);

    let mut rig = template.clone();
    for b in &mut rig.bones {
        b.head = map(b.head);
        b.tail = map(b.tail);
    }

    // Pull each leg onto its paw: full shift at the paw, fading to none at the top of the chain.
    let mut paw_error = 0.0f32;
    for (label, chain) in LEG_CHAINS {
        for (k, s) in ["l", "r"].iter().enumerate() {
            let slot = if label == "front" { k } else { 2 + k };
            let names: Vec<String> = chain.iter().map(|c| format!("{c}_ref.{s}")).collect();
            let get = |r: &RigDef, n: &str| r.bone(n).cloned().ok_or(format!("template lacks {n}"));
            let top = get(&rig, &names[0])?.head.z;
            let toes = get(&rig, &names[names.len() - 1])?;
            let fitted = (toes.head + toes.tail) * 0.5;
            let bottom = fitted.z.min(toes.tail.z);
            let delta = Vec3::new(paws[slot].x - fitted.x, paws[slot].y - fitted.y, 0.0);
            let weight = |z: f32| ((top - z) / (top - bottom).max(1e-4)).clamp(0.0, 1.0);
            for n in &names {
                if let Some(b) = rig.bones.iter_mut().find(|b| &b.name == n) {
                    b.head = b.head + delta * weight(b.head.z);
                    b.tail = b.tail + delta * weight(b.tail.z);
                }
            }
            let toes = get(&rig, &names[names.len() - 1])?;
            let now = (toes.head + toes.tail) * 0.5;
            let err = Vec3::new(now.x - paws[slot].x, now.y - paws[slot].y, 0.0).length();
            paw_error = paw_error.max(err);
        }
    }
    let errors = rig.validate();
    if !errors.is_empty() {
        return Err(format!("fitted rig is invalid: {}", errors.join("; ")));
    }
    Ok(QuadrupedFit {
        rig,
        origin: m.origin,
        heading_deg: m.heading_deg,
        paw_error,
        measure: m,
    })
}

#[cfg(test)]
mod tests {
    fn contact(u: f32, v: f32) -> super::Contact {
        super::Contact {
            u,
            v,
            u_ext: 0.05,
            v_ext: 0.05,
        }
    }

    #[test]
    fn a_midline_contact_is_not_taken_as_a_paw() {
        // Body 1.7 m long, midline at v = 0: one hoof at +0.12 and a muzzle on the midline.
        let (gap, len) = (0.034, 1.7);
        let r = super::pair_paws(
            &[contact(0.0, 0.12), contact(-0.6, 0.0)],
            &[],
            gap,
            0.0,
            len,
        );
        assert!(r.is_err(), "{r:?}");
        // Two hooves with a muzzle between them: the muzzle is dropped.
        let r = super::pair_paws(
            &[contact(0.0, 0.12), contact(-0.6, 0.0), contact(0.02, -0.12)],
            &[],
            gap,
            0.0,
            len,
        );
        let ((lu, lv), (_, rv), dropped) = r.unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!((lu, lv, rv, dropped), (0.0, 0.12, -0.12, 1));
        // Paws far apart along the body are not a pair.
        let r = super::pair_paws(
            &[contact(0.0, 0.12), contact(0.6, -0.12)],
            &[],
            gap,
            0.0,
            len,
        );
        assert!(r.is_err(), "{r:?}");
    }

    #[test]
    fn a_tail_tip_does_not_split_into_two_paws() {
        // One midline contact (a tail tip) with a single stray point a little to one side.
        let mut members: Vec<(f32, f32)> =
            (0..13).map(|i| (1.9, -0.03 + 0.005 * i as f32)).collect();
        members.push((1.9, 0.06));
        let r = super::pair_paws(&[contact(1.9, 0.0)], &members, 0.044, 0.0, 2.2);
        assert!(r.is_err(), "{r:?}");
        // Two touching paws, one on each side of the midline, still split.
        let paws: Vec<(f32, f32)> = (0..10)
            .map(|i| (0.0, -0.12 + 0.005 * i as f32))
            .chain((0..10).map(|i| (0.0, 0.08 + 0.005 * i as f32)))
            .collect();
        assert!(super::pair_paws(&[contact(0.0, 0.0)], &paws, 0.034, 0.0, 1.7).is_ok());
    }

    use super::*;

    #[test]
    fn piecewise_maps_knots_and_extrapolates() {
        let k = [(0.0, 0.0), (1.0, 2.0), (3.0, 3.0)];
        assert!((piecewise(&k, 0.5) - 1.0).abs() < 1e-6);
        assert!((piecewise(&k, 2.0) - 2.5).abs() < 1e-6);
        assert!((piecewise(&k, 5.0) - 4.0).abs() < 1e-6);
        assert!((piecewise(&k, -1.0) + 2.0).abs() < 1e-6);
    }

    #[test]
    fn to_world_turns_template_forward_into_heading() {
        // Template forward is -Y; a heading of 90 degrees faces +X.
        let p = to_world(Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 0.0, 0.0), 90.0);
        assert!((p.x - 1.0).abs() < 1e-5 && p.y.abs() < 1e-5);
        // Template left (+X) turns to +Y.
        let l = to_world(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0), 90.0);
        assert!((l.y - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rejects_flat_sparse_and_upright_clouds() {
        assert!(measure_quadruped(&[]).is_err());
        let column: Vec<Vec3> = (0..200)
            .map(|i| Vec3::new((i % 5) as f32 * 0.02, 0.0, i as f32 * 0.01))
            .collect();
        let err = measure_quadruped(&column).err().unwrap_or_default();
        assert!(err.contains("upright"), "{err}");
    }
}
