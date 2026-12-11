// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Face landmarks and procedural mouth/brow shape keys (SPEC section 8.3).
//!
//! The facial shape keys a host creates start empty; this module fills them from the head's geometry
//! so a lip-synced face moves without sculpting. Everything is measured with rays cast straight back
//! from in front of the face (`-Y` is the face front, `+Z` is up, like the rest of the crate):
//!
//! - Down the centre line the depth profile reads nose tip, the crease under the nose, upper lip,
//!   lip line, lower lip, the crease above the chin and the chin; up from the nose, the nose root
//!   (between the eyes) and the brow ridge. Extremes count only past a prominence threshold.
//! - The lip line is followed sideways along its crease until the crease fades: the mouth corners.
//! - The face unit `F` (nose tip to chin height) scales every distance below, so the same numbers
//!   work for any head size.
//!
//! Keys: `jaw_open` turns the lower face about a hinge in front of the ears; `viseme_aa|ih|ou|ee|oh`,
//! `mouth_smile`, `mouth_pout` and `chin_raise` move the lips around the lip line; `brow_raise` /
//! `brow_lower` move the skin above the eyes when the brow ridge is found. Blinks and eye looks need
//! eyelid geometry that is not detected here, so those keys are reported and left to the artist.
//! A mouth whose lips are one fused surface (common in AI-generated heads) is reported as closed: a
//! host cuts it along `seam` before filling the keys (the Blender host does, with a mouth interior
//! and teeth), else `jaw_open` only stretches the skin.

use crate::json::Json;
use crate::mathx::Vec3;
use crate::smart::ray_triangle;

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ray {
    /// cast from in front of the face, along +Y
    Front,
    /// cast from behind the head, along -Y
    Back,
}

/// Depth (`d = -y`, larger is further forward) of the first surface hit by rays cast along `+Y`
/// (from the front) or `-Y` (from the back), bucketed by triangle bounds in the XZ plane.
struct DepthGrid {
    u0: f32,
    v0: f32,
    cell: f32,
    nu: usize,
    nv: usize,
    cells: Vec<Vec<u32>>,
    tris: Vec<[Vec3; 3]>,
    y_min: f32,
    y_max: f32,
}

impl DepthGrid {
    fn new(
        verts: &[Vec3],
        tris: &[[usize; 3]],
        keep: impl Fn(Vec3) -> bool,
        cells_across: usize,
    ) -> DepthGrid {
        let mut kept: Vec<[Vec3; 3]> = Vec::new();
        for t in tris {
            let (Some(a), Some(b), Some(c)) = (verts.get(t[0]), verts.get(t[1]), verts.get(t[2]))
            else {
                continue;
            };
            if keep(*a) || keep(*b) || keep(*c) {
                kept.push([*a, *b, *c]);
            }
        }
        let (mut u0, mut v0, mut u1, mut v1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        let (mut y_min, mut y_max) = (f32::MAX, f32::MIN);
        for t in &kept {
            for p in t {
                u0 = u0.min(p.x);
                u1 = u1.max(p.x);
                v0 = v0.min(p.z);
                v1 = v1.max(p.z);
                y_min = y_min.min(p.y);
                y_max = y_max.max(p.y);
            }
        }
        let span = (u1 - u0).max(v1 - v0).max(1e-6);
        let cell = span / cells_across.max(1) as f32;
        let nu = (((u1 - u0) / cell).ceil() as usize).max(1);
        let nv = (((v1 - v0) / cell).ceil() as usize).max(1);
        let mut cells = vec![Vec::new(); nu * nv];
        for (i, t) in kept.iter().enumerate() {
            let (a, b) = (
                t[0].x.min(t[1].x).min(t[2].x),
                t[0].x.max(t[1].x).max(t[2].x),
            );
            let (c, d) = (
                t[0].z.min(t[1].z).min(t[2].z),
                t[0].z.max(t[1].z).max(t[2].z),
            );
            let iu0 = (((a - u0) / cell) as usize).min(nu - 1);
            let iu1 = (((b - u0) / cell) as usize).min(nu - 1);
            let iv0 = (((c - v0) / cell) as usize).min(nv - 1);
            let iv1 = (((d - v0) / cell) as usize).min(nv - 1);
            for iv in iv0..=iv1 {
                for iu in iu0..=iu1 {
                    cells[iv * nu + iu].push(i as u32);
                }
            }
        }
        DepthGrid {
            u0,
            v0,
            cell,
            nu,
            nv,
            cells,
            tris: kept,
            y_min,
            y_max,
        }
    }

    fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    /// Depth of the front-most (`front`) or back-most surface at (u, v).
    fn depth(&self, u: f32, v: f32, ray: Ray) -> Option<f32> {
        let iu = ((u - self.u0) / self.cell).floor();
        let iv = ((v - self.v0) / self.cell).floor();
        if iu < 0.0 || iv < 0.0 || iu as usize >= self.nu || iv as usize >= self.nv {
            return None;
        }
        let (origin, dir) = if ray == Ray::Front {
            (Vec3::new(u, self.y_min - 1.0, v), Vec3::new(0.0, 1.0, 0.0))
        } else {
            (Vec3::new(u, self.y_max + 1.0, v), Vec3::new(0.0, -1.0, 0.0))
        };
        let mut best: Option<f32> = None;
        for &ti in &self.cells[iv as usize * self.nu + iu as usize] {
            let t = &self.tris[ti as usize];
            if let Some((dist, _, _)) = ray_triangle(origin, dir, t[0], t[1], t[2]) {
                if best.is_none_or(|b| dist < b) {
                    best = Some(dist);
                }
            }
        }
        best.map(|dist| -(origin.y + dir.y * dist))
    }
}

/// Where the face is, measured from the mesh. Positions are in the mesh's space (`-Y` front, `+Z` up).
#[derive(Debug, Clone, PartialEq)]
pub struct FaceLandmarks {
    /// x of the face's centre line
    pub center_x: f32,
    /// face unit: nose tip height minus chin height
    pub unit: f32,
    pub nose_tip: Vec3,
    pub subnasale: Vec3,
    pub upper_lip: Vec3,
    /// centre of the lip line (where the lips meet)
    pub lip_line: Vec3,
    pub lower_lip: Vec3,
    pub chin: Vec3,
    /// the lip crease from the right-hand (−x) corner to the left-hand (+x) corner, as (x, z) points
    pub seam: Vec<[f32; 2]>,
    /// mouth corners, −x side then +x side
    pub corners: [Vec3; 2],
    /// jaw hinge (in front of the ears, at about nose height), on the centre line
    pub jaw_hinge: Vec3,
    /// nose root between the eyes, and the brow ridge above it, when found
    pub nasion: Option<Vec3>,
    pub brow: Option<Vec3>,
    /// 0..1: how clear the lip crease and its symmetry are
    pub confidence: f32,
}

impl FaceLandmarks {
    pub fn half_width(&self) -> f32 {
        0.5 * (self.corners[1].x - self.corners[0].x).abs()
    }

    /// Lip-line height at x (flat past the corners).
    pub fn seam_z(&self, x: f32) -> f32 {
        let s = &self.seam;
        if s.is_empty() {
            return self.lip_line.z;
        }
        if x <= s[0][0] {
            return s[0][1];
        }
        for w in s.windows(2) {
            if x <= w[1][0] {
                let t = (x - w[0][0]) / (w[1][0] - w[0][0]).max(1e-9);
                return w[0][1] + (w[1][1] - w[0][1]) * t;
            }
        }
        s[s.len() - 1][1]
    }

    pub fn to_json(&self) -> Json {
        let v = |p: Vec3| Json::Arr(p.to_array().iter().map(|x| Json::num(round6(*x))).collect());
        let opt = |p: Option<Vec3>| p.map_or(Json::Null, v);
        Json::obj(vec![
            ("center_x".into(), Json::num(round6(self.center_x))),
            ("unit".into(), Json::num(round6(self.unit))),
            ("nose_tip".into(), v(self.nose_tip)),
            ("subnasale".into(), v(self.subnasale)),
            ("upper_lip".into(), v(self.upper_lip)),
            ("lip_line".into(), v(self.lip_line)),
            ("lower_lip".into(), v(self.lower_lip)),
            ("chin".into(), v(self.chin)),
            (
                "corners".into(),
                Json::Arr(self.corners.iter().map(|c| v(*c)).collect()),
            ),
            ("half_width".into(), Json::num(round6(self.half_width()))),
            (
                "seam".into(),
                Json::Arr(
                    self.seam
                        .iter()
                        .map(|p| Json::Arr(vec![Json::num(round6(p[0])), Json::num(round6(p[1]))]))
                        .collect(),
                ),
            ),
            ("jaw_hinge".into(), v(self.jaw_hinge)),
            ("nasion".into(), opt(self.nasion)),
            ("brow".into(), opt(self.brow)),
            ("confidence".into(), Json::num(round6(self.confidence))),
        ])
    }
}

fn round6(x: f32) -> f64 {
    ((x as f64) * 1e6).round() / 1e6
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ext {
    Max,
    Min,
}

/// Extremes of a profile with hysteresis: alternating (index, kind), the first of the other kind than `at_start`.
fn zigzag(
    p: &[f32],
    start: usize,
    step: isize,
    at_start: Ext,
    prominence: f32,
    stop: usize,
) -> Vec<(usize, Ext)> {
    let mut out = Vec::new();
    let mut looking_max = at_start == Ext::Min;
    let mut best = start;
    let mut i = start as isize;
    while i >= 0
        && (i as usize) < p.len()
        && (if step > 0 {
            (i as usize) <= stop
        } else {
            (i as usize) >= stop
        })
    {
        let k = i as usize;
        if looking_max {
            if p[k] > p[best] {
                best = k;
            } else if p[best] - p[k] > prominence {
                out.push((best, Ext::Max));
                looking_max = false;
                best = k;
            }
        } else if p[k] < p[best] {
            best = k;
        } else if p[k] - p[best] > prominence {
            out.push((best, Ext::Min));
            looking_max = true;
            best = k;
        }
        i += step;
    }
    out
}

/// Finds the face of a head mesh. `head` is the head bone (base, top) of a full character; without it
/// the whole mesh is taken as the head.
pub fn detect(
    verts: &[Vec3],
    tris: &[[usize; 3]],
    head: Option<(Vec3, Vec3)>,
) -> Result<FaceLandmarks, String> {
    if verts.is_empty() || tris.is_empty() {
        return Err("face: the mesh has no triangles".into());
    }
    // the region holding the head
    let (cx, z_lo, z_hi, half) = match head {
        Some((base, top)) => {
            let len = (top - base).length().max(1e-6);
            (
                base.x,
                base.z.min(top.z) - 0.3 * len,
                base.z.max(top.z) + 0.15 * len,
                0.9 * len,
            )
        }
        None => {
            let (mut x0, mut x1, mut z0, mut z1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
            for p in verts {
                x0 = x0.min(p.x);
                x1 = x1.max(p.x);
                z0 = z0.min(p.z);
                z1 = z1.max(p.z);
            }
            (0.5 * (x0 + x1), z0, z1, f32::MAX)
        }
    };
    let keep = |p: Vec3| p.z >= z_lo && p.z <= z_hi && (p.x - cx).abs() <= half;
    let grid = DepthGrid::new(verts, tris, keep, 160);
    if grid.is_empty() {
        return Err("face: no triangles in the head region".into());
    }
    let h = (z_hi - z_lo).max(1e-6);
    // centre-line depth profile, top to bottom
    let n = 400usize;
    let step = h / n as f32;
    let zs: Vec<f32> = (0..=n).map(|i| z_hi - i as f32 * step).collect();
    let raw: Vec<Option<f32>> = zs.iter().map(|&z| grid.depth(cx, z, Ray::Front)).collect();
    let floor = raw.iter().flatten().cloned().fold(f32::MAX, f32::min);
    if floor == f32::MAX {
        return Err("face: no surface on the centre line".into());
    }
    let filled: Vec<f32> = raw.iter().map(|d| d.unwrap_or(floor)).collect();
    let prof: Vec<f32> = (0..filled.len())
        .map(|i| {
            let a = filled[i.saturating_sub(1)];
            let c = filled[(i + 1).min(filled.len() - 1)];
            (a + filled[i] + c) / 3.0
        })
        .collect();
    // nose tip: the front-most point away from the top (hair) and bottom (neck/chest)
    let lo_i = ((0.15 * h) / step) as usize;
    let hi_i = (((z_hi - (z_lo + 0.25 * h)) / step) as usize).min(n);
    let nose_i = (lo_i..=hi_i)
        .filter(|&i| raw[i].is_some())
        .max_by(|&a, &b| prof[a].total_cmp(&prof[b]))
        .ok_or("face: no nose found on the centre line")?;
    let prominence = 0.004 * h;
    // downwards from the nose: crease, upper lip, lip line, lower lip, crease, chin
    let down = zigzag(&prof, nose_i, 1, Ext::Max, prominence, n);
    let pick = |k: usize, kind: Ext| down.get(k).filter(|e| e.1 == kind).map(|e| e.0);
    let (Some(sub_i), Some(ul_i), Some(lip_i), Some(ll_i)) = (
        pick(0, Ext::Min),
        pick(1, Ext::Max),
        pick(2, Ext::Min),
        pick(3, Ext::Max),
    ) else {
        return Err("face: no lip line under the nose (the centre-line profile has no nose, lip, lip-line, lip sequence)".into());
    };
    let nose_z = zs[nose_i];
    let lip_z = zs[lip_i];
    if !(0.04 * h..=0.35 * h).contains(&(nose_z - lip_z)) {
        return Err("face: the lip line is not where a mouth would be below the nose".into());
    }
    let chin_i = pick(5, Ext::Max);
    let chin_z = chin_i.map_or(lip_z - 0.95 * (nose_z - lip_z), |i| zs[i]);
    let unit = (nose_z - chin_z).max(1e-5);
    let at = |i: usize| Vec3::new(cx, -prof[i], zs[i]);
    let chin = match chin_i {
        Some(i) => at(i),
        None => Vec3::new(
            cx,
            -grid.depth(cx, chin_z, Ray::Front).unwrap_or(prof[ll_i]),
            chin_z,
        ),
    };
    // follow the lip crease sideways
    let delta = 0.06 * unit;
    let crease = |x: f32, z: f32| -> Option<f32> {
        let d = grid.depth(x, z, Ray::Front)?;
        let a = grid.depth(x, z + delta, Ray::Front)?;
        let b = grid.depth(x, z - delta, Ray::Front)?;
        Some(0.5 * (a + b) - d)
    };
    let c0 = crease(cx, lip_z).unwrap_or(0.0);
    if c0 <= 0.0 {
        return Err("face: the lip line has no crease".into());
    }
    let follow = |dir: f32| -> Vec<[f32; 2]> {
        let mut pts = Vec::new();
        let mut z = lip_z;
        let mut x = cx;
        let sx = unit / 100.0;
        while (x - cx).abs() < 0.9 * unit {
            x += dir * sx;
            // deepest point near the previous height
            let mut best: Option<(f32, f32)> = None;
            let mut k = -12;
            while k <= 12 {
                let zz = z + k as f32 * unit / 200.0;
                if let Some(d) = grid.depth(x, zz, Ray::Front) {
                    if best.is_none_or(|b| d < b.1) {
                        best = Some((zz, d));
                    }
                }
                k += 1;
            }
            let Some((zz, _)) = best else { break };
            match crease(x, zz) {
                Some(c) if c > 0.55 * c0 => {
                    z = zz;
                    pts.push([x, z]);
                }
                _ => break,
            }
        }
        pts
    };
    // the crease runs on a little past the corners as the fold at the corner of the mouth: the
    // lips themselves end at about 85% of it
    let trim = |pts: Vec<[f32; 2]>| -> Vec<[f32; 2]> {
        let reach = pts.last().map_or(0.0, |p| (p[0] - cx).abs());
        pts.into_iter()
            .filter(|p| (p[0] - cx).abs() <= 0.85 * reach)
            .collect()
    };
    let right = trim(follow(-1.0));
    let left = trim(follow(1.0));
    if right.len() < 5 || left.len() < 5 {
        return Err("face: the lip crease fades right away: no mouth corners".into());
    }
    let mut seam: Vec<[f32; 2]> = right.iter().rev().cloned().collect();
    seam.push([cx, lip_z]);
    seam.extend(left.iter().cloned());
    let corner = |p: [f32; 2]| {
        Vec3::new(
            p[0],
            -grid.depth(p[0], p[1], Ray::Front).unwrap_or(prof[lip_i]),
            p[1],
        )
    };
    let corners = [corner(seam[0]), corner(seam[seam.len() - 1])];
    let (wr, wl) = (cx - seam[0][0], seam[seam.len() - 1][0] - cx);
    let symmetry = wr.min(wl) / wr.max(wl).max(1e-6);
    // jaw hinge: about 0.08 F under the nose tip, a little over half the head's depth back
    let hinge_z = nose_z - 0.08 * unit;
    let back = grid.depth(cx, hinge_z, Ray::Back).unwrap_or(-prof[nose_i]);
    let depth = prof[nose_i] - back;
    let jaw_hinge = Vec3::new(cx, -(prof[nose_i] - 0.52 * depth), hinge_z);
    // up from the nose: nose root, then the brow ridge
    let up = zigzag(&prof, nose_i, -1, Ext::Max, 0.5 * prominence, 0);
    let (nasion, brow) = match (up.first(), up.get(1)) {
        (Some(&(a, Ext::Min)), Some(&(b, Ext::Max)))
            if zs[a] - nose_z < 0.9 * unit && zs[b] - zs[a] < 0.5 * unit =>
        {
            (Some(at(a)), Some(at(b)))
        }
        _ => (None, None),
    };
    let confidence = (c0 / (0.03 * unit)).min(1.0) * symmetry;
    Ok(FaceLandmarks {
        center_x: cx,
        unit,
        nose_tip: at(nose_i),
        subnasale: at(sub_i),
        upper_lip: at(ul_i),
        lip_line: at(lip_i),
        lower_lip: at(ll_i),
        chin,
        seam,
        corners,
        jaw_hinge,
        nasion,
        brow,
        confidence,
    })
}

/// Which side of the lip line each vertex is on: lower lip and jaw (`true`) or upper. Vertices on a cut
/// seam (two copies at one position) are told apart by the triangles that use them.
pub fn lower_side(verts: &[Vec3], tris: &[[usize; 3]], lm: &FaceLandmarks) -> Vec<bool> {
    let mut sum = vec![0.0f32; verts.len()];
    let mut cnt = vec![0u32; verts.len()];
    for t in tris {
        if t.iter().any(|&i| i >= verts.len()) {
            continue;
        }
        let c = (verts[t[0]] + verts[t[1]] + verts[t[2]]) * (1.0 / 3.0);
        let s = c.z - lm.seam_z(c.x);
        for &i in t {
            sum[i] += s;
            cnt[i] += 1;
        }
    }
    (0..verts.len()).map(|i| if cnt[i] > 0 { sum[i] / cnt[i] as f32 } else { verts[i].z - lm.seam_z(verts[i].x) } < 0.0).collect()
}

/// Boundary (single-triangle) edges along the lip line: a mouth with an opening has many, a fused one none.
pub fn mouth_is_closed(verts: &[Vec3], tris: &[[usize; 3]], lm: &FaceLandmarks) -> bool {
    let mut edges: std::collections::HashMap<(usize, usize), u32> =
        std::collections::HashMap::new();
    for t in tris {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let half = lm.half_width();
    let near = edges
        .iter()
        .filter(|(_, &n)| n == 1)
        .filter(|((a, b), _)| {
            let (Some(pa), Some(pb)) = (verts.get(*a), verts.get(*b)) else {
                return false;
            };
            let m = (*pa + *pb) * 0.5;
            (m.x - lm.center_x).abs() < 0.8 * half
                && (m.z - lm.seam_z(m.x)).abs() < 0.08 * lm.unit
                && -m.y > -lm.lip_line.y - 0.6 * lm.unit
        })
        .count();
    near < 4
}

/// Parts of a prepared mouth that move differently from the skin (vertex index lists).
#[derive(Debug, Clone, Default)]
pub struct MouthParts {
    pub upper_teeth: Vec<usize>,
    pub lower_teeth: Vec<usize>,
    /// the dark inside of the mouth
    pub interior: Vec<usize>,
}

/// The shape keys this module can fill.
pub const GENERATED_KEYS: [&str; 11] = [
    "jaw_open",
    "viseme_aa",
    "viseme_ih",
    "viseme_ou",
    "viseme_ee",
    "viseme_oh",
    "mouth_smile",
    "mouth_pout",
    "chin_raise",
    "brow_raise",
    "brow_lower",
];

/// Lip shape of one key, in face units: sideways spread (fraction of x), forward push, upper and lower lip
/// opening, pull back, and corner lift.
struct LipShape {
    spread: f32,
    fwd: f32,
    up: f32,
    lo: f32,
    back: f32,
    lift: f32,
}

fn lip_shape(name: &str) -> Option<LipShape> {
    let s = |spread, fwd, up, lo, back, lift| {
        Some(LipShape {
            spread,
            fwd,
            up,
            lo,
            back,
            lift,
        })
    };
    match name {
        // open "ah", spread "ee"-like "ih", rounded "oo", half-open spread "eh", rounded open "oh"
        "viseme_aa" => s(0.04, 0.0, 0.022, 0.043, 0.0, 0.0),
        "viseme_ih" => s(0.10, 0.0, 0.016, 0.022, 0.022, 0.0),
        "viseme_ou" => s(-0.32, 0.076, 0.016, 0.022, 0.0, 0.0),
        "viseme_ee" => s(0.17, 0.0, 0.022, 0.032, 0.032, 0.0),
        "viseme_oh" => s(-0.20, 0.043, 0.038, 0.059, 0.0, 0.0),
        "mouth_smile" => s(0.12, 0.0, 0.0, 0.0, 0.03, 0.06),
        "mouth_pout" => s(-0.25, 0.11, 0.0, 0.0, 0.0, 0.0),
        _ => None,
    }
}

/// Per-vertex offsets for shape key `name`, or `None` when this module does not make that key or the
/// face lacks what it needs (brows without a brow ridge). Sparse: (vertex, offset) with non-zero offsets.
pub fn shape_key(
    name: &str,
    verts: &[Vec3],
    lower: &[bool],
    parts: &MouthParts,
    lm: &FaceLandmarks,
    jaw_degrees: f32,
) -> Option<Vec<(usize, Vec3)>> {
    let f = lm.unit;
    let half = lm.half_width().max(1e-5);
    let cx = lm.center_x;
    let d_lip = -lm.lip_line.y;
    let mut part = vec![0u8; verts.len()];
    for (tag, list) in [
        (1u8, &parts.upper_teeth),
        (2, &parts.lower_teeth),
        (3, &parts.interior),
    ] {
        for &i in list {
            if let Some(p) = part.get_mut(i) {
                *p = tag;
            }
        }
    }
    let low = |i: usize| lower.get(i).copied().unwrap_or(false);
    let mut out = Vec::new();
    match name {
        "jaw_open" => {
            let (s, c) = jaw_degrees.to_radians().sin_cos();
            let hinge = lm.jaw_hinge;
            for (i, p) in verts.iter().enumerate() {
                let seam = lm.seam_z(p.x);
                let w = match part[i] {
                    1 => 0.0,
                    2 => 1.0,
                    3 => 0.55 * smoothstep(seam + 0.055 * f, seam - 0.22 * f, p.z),
                    _ => {
                        let ax = (p.x - cx).abs();
                        let inner = 1.0 - smoothstep(0.62 * half, half + 0.03 * f, ax);
                        let grad = smoothstep(seam + 0.11 * f, seam - 0.27 * f, p.z);
                        let wv = if low(i) {
                            inner + (1.0 - inner) * grad
                        } else {
                            (1.0 - inner) * grad
                        };
                        let d = -p.y;
                        wv * smoothstep(lm.chin.z - 0.75 * f, lm.chin.z - 0.22 * f, p.z)
                            * smoothstep(-hinge.y, -hinge.y + 0.65 * f, d)
                            * (1.0 - smoothstep(0.65 * f, 1.5 * f, ax))
                    }
                };
                if w <= 0.0 {
                    continue;
                }
                // turn about the hinge's x axis: the chin goes down and back
                let r = *p - hinge;
                let q = hinge + Vec3::new(r.x, r.y * c - r.z * s, r.y * s + r.z * c);
                out.push((i, (q - *p) * w));
            }
        }
        "chin_raise" => {
            for (i, p) in verts.iter().enumerate() {
                if part[i] != 0 || !low(i) {
                    continue;
                }
                let ax = (p.x - cx).abs();
                let w = (1.0 - smoothstep(0.9 * half, 1.6 * half, ax))
                    * smoothstep(lm.chin.z - 0.45 * f, lm.chin.z - 0.1 * f, p.z)
                    * (1.0 - smoothstep(lm.seam_z(p.x) - 0.02 * f, lm.seam_z(p.x) + 0.05 * f, p.z))
                    * smoothstep(d_lip - 0.6 * f, d_lip - 0.33 * f, -p.y);
                if w > 0.0 {
                    out.push((i, Vec3::new(0.0, -0.02 * f, 0.045 * f) * w));
                }
            }
        }
        "brow_raise" | "brow_lower" => {
            let nasion = lm.nasion?;
            let brow = lm.brow?;
            let d_brow = -brow.y;
            for (i, p) in verts.iter().enumerate() {
                if part[i] != 0 {
                    continue;
                }
                let ax = (p.x - cx).abs();
                let w = smoothstep(nasion.z + 0.1 * f, nasion.z + 0.3 * f, p.z)
                    * (1.0 - smoothstep(nasion.z + 0.7 * f, nasion.z + 1.1 * f, p.z))
                    * (1.0 - smoothstep(0.55 * f, 0.9 * f, ax))
                    * smoothstep(d_brow - 0.5 * f, d_brow - 0.25 * f, -p.y);
                if w <= 0.0 {
                    continue;
                }
                let d = if name == "brow_raise" {
                    Vec3::new(0.0, 0.0, 0.06 * f)
                } else {
                    Vec3::new(-0.05 * (p.x - cx), -0.01 * f, -0.04 * f)
                };
                out.push((i, d * w));
            }
        }
        _ => {
            let sh = lip_shape(name)?;
            for (i, p) in verts.iter().enumerate() {
                if part[i] != 0 {
                    continue;
                }
                let x = p.x - cx;
                let ax = x.abs();
                let wide = if sh.lift > 0.0 { 1.9 } else { 1.5 };
                let w = (1.0 - smoothstep(0.83 * half, wide * half, ax))
                    * (1.0 - smoothstep(0.135 * f, 0.32 * f, (p.z - lm.seam_z(p.x)).abs()))
                    * smoothstep(d_lip - 0.6 * f, d_lip - 0.33 * f, -p.y);
                if w <= 0.0 {
                    continue;
                }
                // parting is widest at the centre, a lens between the corners
                let lens = (1.0 - (x / half).powi(2)).max(0.0);
                let corner = (ax / half).min(1.0).powi(2);
                let open = if low(i) { -sh.lo } else { sh.up };
                let d = Vec3::new(
                    sh.spread * x,
                    -sh.fwd * f * (1.0 - ax / (1.5 * half)).max(0.0)
                        + sh.back * f * (0.5 + 0.5 * corner),
                    open * f * lens + sh.lift * f * corner,
                );
                out.push((i, d * w));
            }
        }
    }
    out.retain(|(_, d)| d.length_squared() > 1e-14);
    Some(out)
}

/// Facial bone placements from the landmarks: name → (head, tail). Bones the landmarks say nothing
/// about keep the head-bone layout of [`crate::facial::derive_facial_bones`].
pub fn fitted_bones(lm: &FaceLandmarks) -> Vec<(String, Vec3, Vec3)> {
    let f = lm.unit;
    let cx = lm.center_x;
    let half = lm.half_width();
    let seam = lm.lip_line.z;
    let inward = |p: Vec3, k: f32| Vec3::new(p.x, p.y + k * f, p.z);
    let jaw_tail = Vec3::new(cx, lm.chin.y + 0.15 * f, lm.chin.z + 0.05 * f);
    let lips_top = (
        Vec3::new(cx - 0.5 * half, lm.upper_lip.y + 0.05 * f, lm.upper_lip.z),
        Vec3::new(cx + 0.5 * half, lm.upper_lip.y + 0.05 * f, lm.upper_lip.z),
    );
    let lips_bot = (
        Vec3::new(cx - 0.5 * half, lm.lower_lip.y + 0.05 * f, lm.lower_lip.z),
        Vec3::new(cx + 0.5 * half, lm.lower_lip.y + 0.05 * f, lm.lower_lip.z),
    );
    let mut out = vec![
        ("jawbone.x".to_string(), lm.jaw_hinge, jaw_tail),
        ("c_jawbone.x".to_string(), lm.jaw_hinge, jaw_tail),
        ("lips_top.x".to_string(), lips_top.0, lips_top.1),
        ("c_lips_top.x".to_string(), lips_top.0, lips_top.1),
        ("lips_bottom.x".to_string(), lips_bot.0, lips_bot.1),
        ("c_lips_bottom.x".to_string(), lips_bot.0, lips_bot.1),
        (
            "teeth_upper.x".to_string(),
            Vec3::new(cx - 0.35 * half, lm.lip_line.y + 0.2 * f, seam + 0.05 * f),
            Vec3::new(cx + 0.35 * half, lm.lip_line.y + 0.2 * f, seam + 0.05 * f),
        ),
        (
            "teeth_lower.x".to_string(),
            Vec3::new(cx - 0.35 * half, lm.lip_line.y + 0.2 * f, seam - 0.05 * f),
            Vec3::new(cx + 0.35 * half, lm.lip_line.y + 0.2 * f, seam - 0.05 * f),
        ),
        (
            "tongue.x".to_string(),
            Vec3::new(cx, lm.lip_line.y + 0.45 * f, seam - 0.08 * f),
            Vec3::new(cx, lm.lip_line.y + 0.2 * f, seam - 0.05 * f),
        ),
        (
            "nose.x".to_string(),
            inward(
                lm.nose_tip.lerp(
                    lm.nasion
                        .unwrap_or(lm.nose_tip + Vec3::new(0.0, 0.2 * f, 0.5 * f)),
                    0.6,
                ),
                0.1,
            ),
            inward(lm.nose_tip, 0.05),
        ),
    ];
    out.retain(|(_, h, t)| (*t - *h).length() > 1e-6);
    out
}

/// JSON entry point (CLI `face-shapes`, MCP `face_shapes`): mesh in, landmarks, report, sparse key
/// offsets and bone placements out.
pub fn face_shapes_json(args: &Json) -> Result<Json, String> {
    let num3 = |v: &Json, label: &str| -> Result<Vec3, String> {
        let a = v
            .as_arr()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| format!("{label} must be [x, y, z]"))?;
        let mut o = [0.0f32; 3];
        for (k, x) in a.iter().enumerate() {
            let n = x
                .as_f64()
                .filter(|n| n.is_finite())
                .ok_or_else(|| format!("{label}[{k}] must be a finite number"))?;
            o[k] = n as f32;
        }
        Ok(Vec3::new(o[0], o[1], o[2]))
    };
    let verts = args
        .get("vertices")
        .and_then(Json::as_arr)
        .ok_or("vertices must be an array of [x, y, z]")?
        .iter()
        .enumerate()
        .map(|(i, v)| num3(v, &format!("vertices[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    let index = |v: &Json, label: &str| -> Result<usize, String> {
        let n = v
            .as_f64()
            .filter(|n| *n >= 0.0 && n.fract() == 0.0)
            .ok_or_else(|| format!("{label} must be a vertex index"))? as usize;
        if n >= verts.len() {
            return Err(format!(
                "{label} = {n} is past the {} vertices",
                verts.len()
            ));
        }
        Ok(n)
    };
    let mut tris = Vec::new();
    for (i, t) in args
        .get("triangles")
        .and_then(Json::as_arr)
        .ok_or("triangles must be an array of [a, b, c]")?
        .iter()
        .enumerate()
    {
        let a = t
            .as_arr()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| format!("triangles[{i}] must be [a, b, c]"))?;
        tris.push([
            index(&a[0], "triangle index")?,
            index(&a[1], "triangle index")?,
            index(&a[2], "triangle index")?,
        ]);
    }
    let head = match args.get("head") {
        None | Some(Json::Null) => None,
        Some(h) => Some((
            num3(h.get("head").ok_or("head.head missing")?, "head.head")?,
            num3(h.get("tail").ok_or("head.tail missing")?, "head.tail")?,
        )),
    };
    let list = |key: &str| -> Result<Vec<usize>, String> {
        match args.get("parts").and_then(|p| p.get(key)) {
            None | Some(Json::Null) => Ok(Vec::new()),
            Some(v) => v
                .as_arr()
                .ok_or_else(|| format!("parts.{key} must be an array"))?
                .iter()
                .map(|x| index(x, &format!("parts.{key}")))
                .collect(),
        }
    };
    let parts = MouthParts {
        upper_teeth: list("upper_teeth")?,
        lower_teeth: list("lower_teeth")?,
        interior: list("interior")?,
    };
    let jaw_degrees = args
        .get("jaw_degrees")
        .and_then(Json::as_f64)
        .unwrap_or(11.0) as f32;
    if !(1.0..=40.0).contains(&jaw_degrees) {
        return Err("jaw_degrees must be in 1..40".into());
    }
    let keys: Vec<String> = match args.get("keys").and_then(Json::as_arr) {
        Some(k) => k
            .iter()
            .filter_map(Json::as_str)
            .map(str::to_string)
            .collect(),
        None => GENERATED_KEYS.iter().map(|s| s.to_string()).collect(),
    };
    let lm = match detect(&verts, &tris, head) {
        Ok(lm) => lm,
        Err(e) => {
            return Ok(Json::obj(vec![
                ("found".into(), Json::Bool(false)),
                ("reason".into(), Json::s(&e)),
                (
                    "report".into(),
                    Json::Arr(vec![Json::s(&format!(
                        "no face found: {e}; nothing generated, the keys stay as they are"
                    ))]),
                ),
            ]))
        }
    };
    let lower = lower_side(&verts, &tris, &lm);
    let closed = mouth_is_closed(&verts, &tris, &lm);
    let mut report = Vec::new();
    if closed {
        report.push("mouth: the lips are one closed surface; cut it along \"seam\" (the Blender host's Prepare Face does, adding a mouth interior and teeth) or jaw_open only stretches the skin".to_string());
    }
    if lm.confidence < 0.5 {
        report.push(format!(
            "low confidence ({:.2}): check the landmarks before using the keys",
            lm.confidence
        ));
    }
    let mut key_json = Vec::new();
    let mut skipped = Vec::new();
    for k in &keys {
        match shape_key(k, &verts, &lower, &parts, &lm, jaw_degrees) {
            Some(d) => key_json.push((
                k.clone(),
                Json::Arr(
                    d.iter()
                        .map(|(i, v)| {
                            Json::Arr(vec![
                                Json::num(*i as f64),
                                Json::num(round6(v.x)),
                                Json::num(round6(v.y)),
                                Json::num(round6(v.z)),
                            ])
                        })
                        .collect(),
                ),
            )),
            None => skipped.push(k.clone()),
        }
    }
    for k in &skipped {
        report.push(match k.as_str() {
            "brow_raise" | "brow_lower" => {
                format!("{k}: not generated (no brow ridge found above the nose)")
            }
            "blink_l" | "blink_r" | "eye_look_up" | "eye_look_down" => {
                format!("{k}: not generated (eyelids are not detected from geometry; sculpt it)")
            }
            _ => format!("{k}: not a key this generator makes"),
        });
    }
    let bones = fitted_bones(&lm);
    Ok(Json::obj(vec![
        ("found".into(), Json::Bool(true)),
        ("landmarks".into(), lm.to_json()),
        ("mouth_closed".into(), Json::Bool(closed)),
        ("keys".into(), Json::obj(key_json)),
        (
            "bones".into(),
            Json::obj(
                bones
                    .iter()
                    .map(|(n, h, t)| {
                        let v = |p: &Vec3| {
                            Json::Arr(p.to_array().iter().map(|x| Json::num(round6(*x))).collect())
                        };
                        (
                            n.clone(),
                            Json::obj(vec![("head".into(), v(h)), ("tail".into(), v(t))]),
                        )
                    })
                    .collect(),
            ),
        ),
        (
            "report".into(),
            Json::Arr(report.iter().map(|s| Json::s(s)).collect()),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bump(x: f32, z: f32, cz: f32, sx: f32, sz: f32) -> f32 {
        (-(x / sx).powi(2) - ((z - cz) / sz).powi(2)).exp()
    }

    /// A unit-ish head: a sphere of radius 0.1 whose front carries a nose, two lips with a crease
    /// between them at z = `lip`, a chin and a brow ridge. `None`: a plain sphere.
    fn head(lip: Option<f32>) -> (Vec<Vec3>, Vec<[usize; 3]>) {
        let (nt, np) = (140usize, 200usize);
        let mut verts = Vec::new();
        for i in 0..=nt {
            let th = std::f32::consts::PI * i as f32 / nt as f32;
            for j in 0..np {
                let ph = std::f32::consts::TAU * j as f32 / np as f32;
                let dir = Vec3::new(th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos());
                let mut r = 0.1;
                if let (Some(lip_z), true) = (lip, dir.y < 0.0) {
                    let (x, z) = (dir.x * 0.1, dir.z * 0.1);
                    let front = (-dir.y).powi(2);
                    r += front
                        * (0.025 * bump(x, z, 0.012, 0.010, 0.016)
                            + 0.010 * bump(x, z, lip_z + 0.008, 0.022, 0.006)
                            + 0.009 * bump(x, z, lip_z - 0.008, 0.020, 0.006)
                            - 0.006 * bump(x, z, lip_z, 0.020, 0.0025)
                            + 0.012 * bump(x, z, lip_z - 0.040, 0.020, 0.010)
                            + 0.016 * bump(x, z, 0.046, 0.045, 0.007));
                }
                verts.push(dir * r);
            }
        }
        let mut tris = Vec::new();
        for i in 0..nt {
            for j in 0..np {
                let a = i * np + j;
                let b = i * np + (j + 1) % np;
                let c = (i + 1) * np + j;
                let d = (i + 1) * np + (j + 1) % np;
                tris.push([a, c, b]);
                tris.push([b, c, d]);
            }
        }
        (verts, tris)
    }

    #[test]
    fn finds_the_mouth_on_a_synthetic_head() {
        let (v, t) = head(Some(-0.030));
        let lm = detect(&v, &t, None).expect("face");
        assert!(
            lm.nose_tip.z > lm.upper_lip.z
                && lm.upper_lip.z > lm.lip_line.z
                && lm.lip_line.z > lm.lower_lip.z
                && lm.lower_lip.z > lm.chin.z,
            "{lm:?}"
        );
        assert!(
            (lm.lip_line.z + 0.030).abs() < 0.003,
            "lip line at {}",
            lm.lip_line.z
        );
        assert!(
            (lm.corners[0].x + lm.corners[1].x).abs() < 0.003,
            "symmetric corners {:?}",
            lm.corners
        );
        assert!(
            lm.half_width() > 0.008 && lm.half_width() < 0.04,
            "half width {}",
            lm.half_width()
        );
        assert!(
            lm.jaw_hinge.y > lm.lip_line.y && lm.jaw_hinge.z > lm.lip_line.z,
            "hinge behind and above the mouth"
        );
        assert!(lm.nasion.is_some() && lm.brow.is_some_and(|b| b.z > lm.nose_tip.z));
        assert!(lm.confidence > 0.5);
        assert!(
            mouth_is_closed(&v, &t, &lm),
            "the synthetic lips are one surface"
        );
    }

    #[test]
    fn jaw_open_turns_the_chin_down_and_back() {
        let (v, t) = head(Some(-0.030));
        let lm = detect(&v, &t, None).expect("face");
        let lower = lower_side(&v, &t, &lm);
        let d = shape_key("jaw_open", &v, &lower, &MouthParts::default(), &lm, 11.0).expect("jaw");
        let chin = v
            .iter()
            .enumerate()
            .filter(|(_, p)| p.y < -0.05)
            .min_by(|a, b| {
                (*a.1 - lm.chin)
                    .length()
                    .total_cmp(&(*b.1 - lm.chin).length())
            })
            .map(|(i, _)| i)
            .expect("chin vertex");
        let off = d
            .iter()
            .find(|(i, _)| *i == chin)
            .map(|(_, o)| *o)
            .expect("the chin moves");
        assert!(off.z < -0.002 && off.y > 0.0, "chin offset {off:?}");
        // the forehead and the nose stay put
        assert!(d.iter().all(|(i, _)| v[*i].z < lm.nose_tip.z));
        // upper-lip skin barely moves, lower-lip skin moves with the jaw
        let near = |p: Vec3| {
            d.iter()
                .find(|(i, _)| (v[*i] - p).length() < 0.002)
                .map_or(0.0, |(_, o)| o.length())
        };
        assert!(
            near(lm.lower_lip) > 2.0 * near(lm.upper_lip),
            "lower {} upper {}",
            near(lm.lower_lip),
            near(lm.upper_lip)
        );
    }

    #[test]
    fn visemes_shape_the_lips_only() {
        let (v, t) = head(Some(-0.030));
        let lm = detect(&v, &t, None).expect("face");
        let lower = lower_side(&v, &t, &lm);
        let ou = shape_key("viseme_ou", &v, &lower, &MouthParts::default(), &lm, 11.0).expect("ou");
        let ee = shape_key("viseme_ee", &v, &lower, &MouthParts::default(), &lm, 11.0).expect("ee");
        // "oo" pulls the corners in, "ee" spreads them
        let side = |d: &[(usize, Vec3)]| {
            d.iter()
                .filter(|(i, _)| v[*i].x > 0.5 * lm.half_width())
                .map(|(_, o)| o.x)
                .sum::<f32>()
        };
        assert!(side(&ou) < 0.0 && side(&ee) > 0.0);
        assert!(ou
            .iter()
            .chain(&ee)
            .all(|(i, _)| (v[*i].z - lm.lip_line.z).abs() < 0.4 * lm.unit && v[*i].y < 0.0));
        // brows move only above the nose root
        let brow =
            shape_key("brow_raise", &v, &lower, &MouthParts::default(), &lm, 11.0).expect("brow");
        let nasion = lm.nasion.expect("nasion");
        assert!(!brow.is_empty() && brow.iter().all(|(i, o)| v[*i].z > nasion.z && o.z > 0.0));
        assert!(shape_key("blink_l", &v, &lower, &MouthParts::default(), &lm, 11.0).is_none());
    }

    #[test]
    fn a_plain_sphere_has_no_face() {
        let (v, t) = head(None);
        assert!(detect(&v, &t, None).is_err());
        let out = face_shapes_json(&mesh_json(&v, &t)).expect("json");
        assert_eq!(out.get("found").and_then(Json::as_bool), Some(false));
        assert!(out.get("keys").is_none());
    }

    fn mesh_json(v: &[Vec3], t: &[[usize; 3]]) -> Json {
        Json::obj(vec![
            (
                "vertices".into(),
                Json::Arr(
                    v.iter()
                        .map(|p| {
                            Json::Arr(p.to_array().iter().map(|x| Json::num(*x as f64)).collect())
                        })
                        .collect(),
                ),
            ),
            (
                "triangles".into(),
                Json::Arr(
                    t.iter()
                        .map(|x| Json::Arr(x.iter().map(|i| Json::num(*i as f64)).collect()))
                        .collect(),
                ),
            ),
        ])
    }

    #[test]
    fn json_contract() {
        let (v, t) = head(Some(-0.030));
        let out = face_shapes_json(&mesh_json(&v, &t)).expect("json");
        assert_eq!(out.get("found").and_then(Json::as_bool), Some(true));
        assert_eq!(out.get("mouth_closed").and_then(Json::as_bool), Some(true));
        let keys = out.get("keys").and_then(Json::as_obj).expect("keys");
        for k in [
            "jaw_open",
            "viseme_aa",
            "viseme_ih",
            "viseme_ou",
            "viseme_ee",
            "viseme_oh",
            "mouth_smile",
            "mouth_pout",
            "chin_raise",
            "brow_raise",
            "brow_lower",
        ] {
            let entries = keys
                .iter()
                .find(|(n, _)| n == k)
                .and_then(|(_, e)| e.as_arr())
                .expect("every generated key is present");
            assert!(!entries.is_empty(), "{k} is empty");
        }
        let bones = out.get("bones").expect("bones");
        let jaw = bones.get("jawbone.x").expect("jaw bone");
        let (h, tl) = (
            jaw.get("head").and_then(Json::as_arr).expect("head"),
            jaw.get("tail").and_then(Json::as_arr).expect("tail"),
        );
        assert!(
            tl[2].as_f64() < h[2].as_f64(),
            "the jaw bone points down to the chin"
        );
        assert!(out.get("report").and_then(Json::as_arr).is_some_and(|r| r
            .iter()
            .any(|s| s.as_str().is_some_and(|s| s.contains("closed")))));
        // a requested key it cannot make is reported, not invented
        let mut args = mesh_json(&v, &t);
        if let Json::Obj(o) = &mut args {
            o.push((
                "keys".into(),
                Json::Arr(vec![Json::s("blink_l"), Json::s("jaw_open")]),
            ));
        }
        let out = face_shapes_json(&args).expect("json");
        assert!(out.get("keys").and_then(|k| k.get("blink_l")).is_none());
        assert!(out
            .get("report")
            .and_then(Json::as_arr)
            .is_some_and(|r| r.iter().any(|s| s
                .as_str()
                .is_some_and(|s| s.contains("blink_l") && s.contains("eyelids")))));
        // bad input
        assert!(
            face_shapes_json(&Json::obj(vec![("vertices".into(), Json::Arr(vec![]))])).is_err()
        );
        let bad = Json::obj(vec![
            (
                "vertices".into(),
                Json::Arr(vec![Json::Arr(vec![Json::num(0.0); 3])]),
            ),
            (
                "triangles".into(),
                Json::Arr(vec![Json::Arr(vec![
                    Json::num(0.0),
                    Json::num(1.0),
                    Json::num(2.0),
                ])]),
            ),
        ]);
        assert!(face_shapes_json(&bad).unwrap_err().contains("past"));
    }

    #[test]
    fn a_head_bone_limits_the_search() {
        // the head sits on a tall box (a body): with the head bone the face is still found
        let (mut v, mut t) = head(Some(-0.030));
        let base = v.len();
        for (x, y, z) in [
            (-0.15, -0.08, -0.9),
            (0.15, -0.08, -0.9),
            (0.15, 0.08, -0.9),
            (-0.15, 0.08, -0.9),
            (-0.15, -0.08, -0.12),
            (0.15, -0.08, -0.12),
            (0.15, 0.08, -0.12),
            (-0.15, 0.08, -0.12),
        ] {
            v.push(Vec3::new(x, y, z));
        }
        for f in [
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
            [4, 5, 6],
            [4, 6, 7],
        ] {
            t.push([base + f[0], base + f[1], base + f[2]]);
        }
        let lm = detect(
            &v,
            &t,
            Some((Vec3::new(0.0, 0.0, -0.08), Vec3::new(0.0, 0.0, 0.1))),
        )
        .expect("face with a head bone");
        assert!((lm.lip_line.z + 0.030).abs() < 0.003);
        // without it the whole mesh is searched: either the same mouth or no face, never a wrong one
        match detect(&v, &t, None) {
            Ok(lm) => assert!(
                (lm.lip_line.z + 0.030).abs() < 0.003,
                "wrong mouth at {}",
                lm.lip_line.z
            ),
            Err(e) => assert!(e.contains("face:"), "{e}"),
        }
    }
}
