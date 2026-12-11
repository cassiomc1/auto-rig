// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Push garments out of the body (and out of the garments under them), no ML,
//! std only.
//!
//! Generated garments (image-to-3D models, kitbashed outfits) often sink into
//! the skin. rigfit's contact stage (weilueluo/rigfit `docs/reference.md`,
//! "Contact, weights and visibility"; documentation only, no code copied)
//! keeps a clearance of `gap_ratio` = 0.0015 of the base extent, fits
//! deformable parts with local/global ARAP and one-sided constraints, and
//! moves rigid parts by a bounded similarity (a clearance trial may reach 6%
//! of the instance extent). This module is a much simpler projection and
//! smoothing scheme in the same spirit:
//!
//! - **Violations**: a garment vertex inside the body (generalized winding
//!   number) or closer to it than half the gap is sent to the closest body point
//!   plus the gap along the body normal. Against a garment underneath, a
//!   vertex that is not at least half the gap farther from the body than that
//!   garment's closest point is sent to that point plus the gap, outward
//!   (away from the body, independent of normal orientation). The farthest
//!   target wins.
//! - **Cloth**: violating vertices are pinned to their targets (pins stay
//!   for later sweeps); the other vertices take a smooth displacement, the
//!   screened-Laplacian average of their neighbours' displacements, which
//!   fades over `radius_ratio` of the body size, so far vertices do not move.
//!   Coincident vertices (UV seams) are welded for the solve, so seams stay
//!   closed. Sweeps repeat detection until nothing new violates.
//! - **Rigid**: each connected part moves by one translation (the mean
//!   push of its violating vertices), at most 6% of the part's size.
//! - **Safety**: a result that crosses more triangles than the input is
//!   discarded and the input is returned with a warning.
//!
//! Layers are fitted in order: a garment is fitted after the garments it is
//! `over`, against their fitted shape. This is a projection and smoothing
//! scheme, not a physical simulation: no collision detection between sweeps
//! and no self-collision.

use crate::clothing::{depth_under, interpolated_normal, layers_under, Garment};
use crate::json::Json;
use crate::mathx::Vec3;
use crate::surface::{parse_tri_mesh, Bvh, TriMesh};
use std::collections::{BTreeSet, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitMode {
    Cloth,
    Rigid,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitGarment {
    pub name: String,
    pub mesh: TriMesh,
    pub mode: FitMode,
    pub over: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitOptions {
    /// Clearance as a fraction of the body's bounding-box extent.
    pub gap_ratio: f32,
    /// Distance over which a push fades, as a fraction of the body extent.
    pub radius_ratio: f32,
    /// Detection and solve rounds.
    pub sweeps: usize,
}

impl Default for FitOptions {
    fn default() -> Self {
        FitOptions {
            gap_ratio: 0.0015,
            radius_ratio: 0.02,
            sweeps: 8,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitReport {
    pub name: String,
    pub mode: FitMode,
    pub positions: Vec<Vec3>,
    pub moved: usize,
    pub max_displacement: f32,
    pub inside_before: usize,
    pub inside_after: usize,
    pub under_before: usize,
    pub under_after: usize,
    pub crossings_before: usize,
    pub crossings_after: usize,
    pub strain_p95: f32,
    pub strain_max: f32,
    pub sweeps: usize,
    pub kept_input: bool,
    pub warnings: Vec<String>,
}

impl FitReport {
    /// No vertex left inside the body or under a garment underneath.
    pub fn clear(&self) -> bool {
        self.inside_after == 0 && self.under_after == 0
    }
}

/// Coincident vertices merged: `map[v]` is the welded index of `v`.
struct Welded {
    map: Vec<usize>,
    positions: Vec<Vec3>,
    neighbors: Vec<Vec<usize>>,
}

fn weld(mesh: &TriMesh) -> Welded {
    let eps = (1e-6 * mesh.extent()).max(1e-12);
    let mut keys: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut map = Vec::with_capacity(mesh.positions.len());
    let mut positions = Vec::new();
    for &p in &mesh.positions {
        let key = (
            (f64::from(p.x) / f64::from(eps)).round() as i64,
            (f64::from(p.y) / f64::from(eps)).round() as i64,
            (f64::from(p.z) / f64::from(eps)).round() as i64,
        );
        let id = *keys.entry(key).or_insert_with(|| {
            positions.push(p);
            positions.len() - 1
        });
        map.push(id);
    }
    let mut sets = vec![BTreeSet::new(); positions.len()];
    for t in &mesh.triangles {
        for k in 0..3 {
            let (a, b) = (map[t[k]], map[t[(k + 1) % 3]]);
            if a != b {
                sets[a].insert(b);
                sets[b].insert(a);
            }
        }
    }
    Welded {
        map,
        positions,
        neighbors: sets.into_iter().map(|s| s.into_iter().collect()).collect(),
    }
}

/// What a garment must stay out of.
struct Obstacles<'a> {
    body: &'a Bvh<'a>,
    body_normals: &'a [Vec3],
    under: Vec<Bvh<'a>>,
    gap: f32,
    band: f32,
}

impl Obstacles<'_> {
    /// Target for a violating point, or `None` when `x` is clear.
    fn target(&self, x: Vec3) -> Option<Vec3> {
        let mut best: Option<(f32, Vec3)> = None;
        let mut consider = |t: Vec3, body: &Bvh| {
            let d = body.nearest(t).map_or(0.0, |h| h.distance);
            if best.is_none_or(|(bd, _)| d > bd) {
                best = Some((d, t));
            }
        };
        if let Some(h) = self.body.nearest(x) {
            // Half the gap: a vertex already pushed to the gap is not pushed again.
            if h.distance < 0.5 * self.gap || self.body.contains(x) {
                let n = interpolated_normal(
                    self.body_normals,
                    self.body.mesh(),
                    h.triangle,
                    h.barycentric,
                );
                consider(h.point + n * self.gap, self.body);
            }
        }
        for u in &self.under {
            // Under the garment, or not the gap clear of it.
            let lifted = x - self.outward_hint(x) * (0.5 * self.gap);
            if let Some((_, c, out)) = depth_under(lifted, u, self.body, self.band) {
                consider(c + out * self.gap, self.body);
            }
        }
        best.map(|(_, t)| t)
    }

    /// Direction away from the body at `x` (from its closest body point).
    fn outward_hint(&self, x: Vec3) -> Vec3 {
        match self.body.nearest(x) {
            Some(h) if h.distance > 1e-9 => crate::surface::unit(x - h.point),
            Some(h) => interpolated_normal(
                self.body_normals,
                self.body.mesh(),
                h.triangle,
                h.barycentric,
            ),
            None => Vec3::new(0.0, 0.0, 0.0),
        }
    }

    fn inside(&self, x: Vec3) -> bool {
        self.body.contains(x)
    }

    fn under_count(&self, positions: &[Vec3]) -> usize {
        positions
            .iter()
            .filter(|&&x| {
                !self.inside(x)
                    && self.under.iter().any(|u| {
                        depth_under(x, u, self.body, self.band)
                            .is_some_and(|(d, _, _)| d > 0.5 * self.gap)
                    })
            })
            .count()
    }

    fn crossings(&self, mesh: &TriMesh) -> usize {
        let mut tris: BTreeSet<usize> = self
            .body
            .crossings(mesh)
            .into_iter()
            .map(|(t, _)| t)
            .collect();
        for u in &self.under {
            tris.extend(u.crossings(mesh).into_iter().map(|(t, _)| t));
        }
        tris.len()
    }
}

fn percentile(mut v: Vec<f32>, q: f64) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    v[(((v.len() - 1) as f64) * q).round() as usize]
}

/// Smooth displacement: pinned vertices keep theirs, the others take the
/// screened average of their neighbours (fading over `radius`).
fn relax(w: &Welded, pinned: &[Option<Vec3>], d: &mut [Vec3], radius: f32, tol: f32) {
    let x0 = &w.positions;
    let lambda: Vec<f32> = (0..x0.len())
        .map(|i| {
            let ns = &w.neighbors[i];
            if ns.is_empty() {
                return 0.0;
            }
            let h = ns.iter().map(|&j| (x0[j] - x0[i]).length()).sum::<f32>() / ns.len() as f32;
            ns.len() as f32 * (h / radius.max(1e-12)).powi(2)
        })
        .collect();
    for (i, p) in pinned.iter().enumerate() {
        if let Some(t) = p {
            d[i] = *t - x0[i];
        }
    }
    let omega = 1.5f32;
    for _ in 0..4000 {
        let mut change = 0.0f32;
        for i in 0..x0.len() {
            if pinned[i].is_some() || w.neighbors[i].is_empty() {
                continue;
            }
            let mut sum = Vec3::new(0.0, 0.0, 0.0);
            for &j in &w.neighbors[i] {
                sum = sum + d[j];
            }
            let target = sum * (1.0 / (w.neighbors[i].len() as f32 + lambda[i]));
            let new = d[i] + (target - d[i]) * omega;
            change = change.max((new - d[i]).length());
            d[i] = new;
        }
        if change < tol {
            break;
        }
    }
}

fn components(w: &Welded) -> Vec<Vec<usize>> {
    let mut seen = vec![false; w.positions.len()];
    let mut out = Vec::new();
    for s in 0..w.positions.len() {
        if seen[s] {
            continue;
        }
        seen[s] = true;
        let mut comp = vec![s];
        let mut k = 0;
        while k < comp.len() {
            for &n in &w.neighbors[comp[k]] {
                if !seen[n] {
                    seen[n] = true;
                    comp.push(n);
                }
            }
            k += 1;
        }
        out.push(comp);
    }
    out
}

fn fit_one(g: &FitGarment, obstacles: &Obstacles, opts: &FitOptions, extent: f32) -> FitReport {
    let w = weld(&g.mesh);
    let n = w.positions.len();
    let mut d = vec![Vec3::new(0.0, 0.0, 0.0); n];
    let mut warnings = Vec::new();
    let mut sweeps = 0;
    match g.mode {
        FitMode::Cloth => {
            let mut pinned: Vec<Option<Vec3>> = vec![None; n];
            let radius = opts.radius_ratio * extent;
            for _ in 0..opts.sweeps.max(1) {
                sweeps += 1;
                let mut changed = false;
                for i in 0..n {
                    if let Some(t) = obstacles.target(w.positions[i] + d[i]) {
                        // Pins accumulate: a pinned vertex violating again moves on.
                        pinned[i] = Some(t);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
                relax(&w, &pinned, &mut d, radius, 1e-7 * extent);
            }
        }
        FitMode::Rigid => {
            for comp in components(&w) {
                let size = {
                    let pts: Vec<Vec3> = comp.iter().map(|&i| w.positions[i]).collect();
                    TriMesh {
                        positions: pts,
                        triangles: Vec::new(),
                    }
                    .extent()
                };
                let cap = 0.06 * size.max(1e-9);
                let mut t = Vec3::new(0.0, 0.0, 0.0);
                for _ in 0..4 * opts.sweeps.max(1) {
                    let pushes: Vec<Vec3> = comp
                        .iter()
                        .filter_map(|&i| {
                            let x = w.positions[i] + t;
                            obstacles.target(x).map(|tg| tg - x)
                        })
                        .collect();
                    if pushes.is_empty() {
                        break;
                    }
                    let mean = pushes.iter().fold(Vec3::new(0.0, 0.0, 0.0), |a, &b| a + b)
                        * (1.0 / pushes.len() as f32);
                    let step = if mean.length() > 1e-12 {
                        mean
                    } else {
                        pushes
                            .iter()
                            .copied()
                            .max_by(|a, b| a.length().total_cmp(&b.length()))
                            .unwrap_or(mean)
                    };
                    t = t + step;
                    if t.length() > cap {
                        t = crate::surface::unit(t) * cap;
                        warnings.push(format!(
                            "a rigid part of {} vertices hit its move limit (6% of its size)",
                            comp.len()
                        ));
                        break;
                    }
                }
                sweeps = sweeps.max(1);
                for &i in &comp {
                    d[i] = t;
                }
            }
        }
    }
    let positions: Vec<Vec3> = g
        .mesh
        .positions
        .iter()
        .enumerate()
        .map(|(v, &p)| p + d[w.map[v]])
        .collect();
    let after = TriMesh {
        positions: positions.clone(),
        triangles: g.mesh.triangles.clone(),
    };
    let crossings_before = obstacles.crossings(&g.mesh);
    let crossings_after = obstacles.crossings(&after);
    let inside = |ps: &[Vec3]| ps.iter().filter(|&&x| obstacles.inside(x)).count();
    let (inside_before, under_before) = (
        inside(&g.mesh.positions),
        obstacles.under_count(&g.mesh.positions),
    );
    let mut kept_input = false;
    let (positions, crossings_after) = if crossings_after > crossings_before {
        kept_input = true;
        warnings.push(format!(
            "the fit crossed more triangles than the input ({crossings_after} > {crossings_before}); the input is returned unchanged"
        ));
        (g.mesh.positions.clone(), crossings_before)
    } else {
        (positions, crossings_after)
    };
    let mut strains = Vec::new();
    for t in &g.mesh.triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let l0 = (g.mesh.positions[a] - g.mesh.positions[b]).length();
            if l0 > 1e-12 {
                strains.push(((positions[a] - positions[b]).length() / l0 - 1.0).abs());
            }
        }
    }
    let disp: Vec<f32> = positions
        .iter()
        .zip(&g.mesh.positions)
        .map(|(a, b)| (*a - *b).length())
        .collect();
    FitReport {
        name: g.name.clone(),
        mode: g.mode,
        moved: disp.iter().filter(|&&x| x > 1e-6 * extent).count(),
        max_displacement: disp.iter().copied().fold(0.0, f32::max),
        inside_before,
        inside_after: inside(&positions),
        under_before,
        under_after: obstacles.under_count(&positions),
        crossings_before,
        crossings_after,
        strain_p95: percentile(strains.clone(), 0.95),
        strain_max: strains.into_iter().fold(0.0, f32::max),
        sweeps,
        kept_input,
        warnings,
        positions,
    }
}

/// Fit every garment, under layers first. Returns reports in input order.
pub fn fit_garments(
    body: &TriMesh,
    garments: &[FitGarment],
    opts: &FitOptions,
) -> Result<Vec<FitReport>, String> {
    if body.triangles.is_empty() {
        return Err("body has no triangles".into());
    }
    if !(opts.gap_ratio > 0.0 && opts.gap_ratio < 0.1) {
        return Err("gap_ratio must be above 0 and below 0.1".into());
    }
    if !(opts.radius_ratio > 0.0 && opts.radius_ratio <= 1.0) {
        return Err("radius_ratio must be in (0, 1]".into());
    }
    let layered: Vec<Garment> = garments
        .iter()
        .map(|g| Garment {
            name: g.name.clone(),
            mesh: TriMesh {
                positions: Vec::new(),
                triangles: Vec::new(),
            },
            weights: Vec::new(),
            over: g.over.clone(),
        })
        .collect();
    let under = layers_under(&layered)?;
    let mut order: Vec<usize> = (0..garments.len()).collect();
    // A garment's transitive under-set is larger than any of its members'.
    order.sort_by_key(|&i| (under[i].len(), i));
    let extent = body.extent();
    let body_bvh = Bvh::build(body);
    let body_normals = body.vertex_normals();
    let mut fitted: Vec<Option<TriMesh>> = vec![None; garments.len()];
    let mut reports: Vec<Option<FitReport>> = vec![None; garments.len()];
    for &gi in &order {
        let g = &garments[gi];
        let under_meshes: Vec<&TriMesh> = under[gi]
            .iter()
            .filter_map(|&u| fitted[u].as_ref())
            .collect();
        let obstacles = Obstacles {
            body: &body_bvh,
            body_normals: &body_normals,
            under: under_meshes.into_iter().map(Bvh::build).collect(),
            gap: opts.gap_ratio * extent,
            band: 0.05 * extent,
        };
        let r = fit_one(g, &obstacles, opts, extent);
        fitted[gi] = Some(TriMesh {
            positions: r.positions.clone(),
            triangles: g.mesh.triangles.clone(),
        });
        reports[gi] = Some(r);
    }
    Ok(reports.into_iter().flatten().collect())
}

fn report_json(r: &FitReport) -> Json {
    let num = |x: f64| Json::num((x * 1e6).round() / 1e6);
    Json::obj(
        vec![
            ("name", Json::s(&r.name)),
            (
                "mode",
                Json::s(match r.mode {
                    FitMode::Cloth => "cloth",
                    FitMode::Rigid => "rigid",
                }),
            ),
            ("clear", Json::Bool(r.clear())),
            ("moved", Json::num(r.moved as f64)),
            ("max_displacement", num(f64::from(r.max_displacement))),
            ("inside_before", Json::num(r.inside_before as f64)),
            ("inside_after", Json::num(r.inside_after as f64)),
            ("under_before", Json::num(r.under_before as f64)),
            ("under_after", Json::num(r.under_after as f64)),
            ("crossings_before", Json::num(r.crossings_before as f64)),
            ("crossings_after", Json::num(r.crossings_after as f64)),
            ("strain_p95", num(f64::from(r.strain_p95))),
            ("strain_max", num(f64::from(r.strain_max))),
            ("sweeps", Json::num(r.sweeps as f64)),
            ("kept_input", Json::Bool(r.kept_input)),
            (
                "warnings",
                Json::Arr(r.warnings.iter().map(|w| Json::s(w)).collect()),
            ),
            (
                "positions",
                Json::Arr(
                    r.positions
                        .iter()
                        .map(|p| {
                            Json::Arr(
                                [p.x, p.y, p.z]
                                    .iter()
                                    .map(|&c| Json::num((f64::from(c) * 1e7).round() / 1e7))
                                    .collect(),
                            )
                        })
                        .collect(),
                ),
            ),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect(),
    )
}

/// `fit_clothing` tool: `{body, garments:[{name, positions, triangles, mode?, over?}]}` or `{body, cloth}`.
pub fn fit_clothing_json(args: &Json) -> Result<Json, String> {
    let body = parse_tri_mesh(args.get("body").ok_or("missing 'body'")?, "body")?;
    let mut garments = Vec::new();
    if let Some(list) = args.get("garments") {
        let list = list
            .as_arr()
            .ok_or("'garments' must be an array of {name, positions, triangles, mode?, over?}")?;
        for (i, g) in list.iter().enumerate() {
            let name = g
                .get("name")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("garments[{i}].name must be a string"))?;
            let mode = match g.get("mode").and_then(Json::as_str) {
                None | Some("cloth") => FitMode::Cloth,
                Some("rigid") => FitMode::Rigid,
                Some(other) => {
                    return Err(format!(
                        "garments[{i}].mode must be cloth or rigid, not '{other}'"
                    ))
                }
            };
            let over = match g.get("over") {
                None => Vec::new(),
                Some(o) => o
                    .as_arr()
                    .ok_or_else(|| format!("garments[{i}].over must be an array of names"))?
                    .iter()
                    .map(|n| {
                        n.as_str()
                            .map(str::to_string)
                            .ok_or_else(|| format!("garments[{i}].over must hold names"))
                    })
                    .collect::<Result<_, _>>()?,
            };
            garments.push(FitGarment {
                name: name.to_string(),
                mesh: parse_tri_mesh(g, &format!("garments[{i}]"))?,
                mode,
                over,
            });
        }
    } else {
        garments.push(FitGarment {
            name: "cloth".into(),
            mesh: parse_tri_mesh(
                args.get("cloth").ok_or("missing 'cloth' (or 'garments')")?,
                "cloth",
            )?,
            mode: FitMode::Cloth,
            over: Vec::new(),
        });
    }
    let mut opts = FitOptions::default();
    let num = |key: &str| -> Result<Option<f64>, String> {
        match args.get(key) {
            None => Ok(None),
            Some(v) => v
                .as_f64()
                .filter(|x| x.is_finite())
                .map(Some)
                .ok_or_else(|| format!("'{key}' must be a number")),
        }
    };
    if let Some(g) = num("gap_ratio")? {
        opts.gap_ratio = g as f32;
    }
    if let Some(r) = num("radius_ratio")? {
        opts.radius_ratio = r as f32;
    }
    if let Some(s) = num("sweeps")? {
        if s.fract() != 0.0 || !(1.0..=64.0).contains(&s) {
            return Err("sweeps must be an integer in 1..64".into());
        }
        opts.sweeps = s as usize;
    }
    let reports = fit_garments(&body, &garments, &opts)?;
    let pass = reports.iter().all(FitReport::clear);
    let summary = reports
        .iter()
        .map(|r| {
            format!(
                "{}: inside {} -> {}, under {} -> {}, crossings {} -> {}, moved {} (max {:.4}){}",
                r.name,
                r.inside_before,
                r.inside_after,
                r.under_before,
                r.under_after,
                r.crossings_before,
                r.crossings_after,
                r.moved,
                r.max_displacement,
                if r.kept_input { ", kept input" } else { "" }
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    Ok(Json::obj(vec![
        ("pass".to_string(), Json::Bool(pass)),
        ("summary".to_string(), Json::s(&summary)),
        (
            "gap".to_string(),
            Json::num(f64::from(opts.gap_ratio * body.extent())),
        ),
        (
            "garments".to_string(),
            Json::Arr(reports.iter().map(report_json).collect()),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Seam {
        Split,
        Closed,
    }

    /// Tube along X. With `Seam::Split`, the first column is duplicated at the end
    /// (a UV seam: coincident, unconnected vertices).
    fn tube(
        x0: f32,
        x1: f32,
        r: impl Fn(f32) -> f32,
        rings: usize,
        segs: usize,
        seam: Seam,
    ) -> TriMesh {
        let seam = seam == Seam::Split;
        let cols = if seam { segs + 1 } else { segs };
        let mut m = TriMesh {
            positions: Vec::new(),
            triangles: Vec::new(),
        };
        for i in 0..rings {
            let x = x0 + (x1 - x0) * i as f32 / (rings - 1) as f32;
            for j in 0..cols {
                let a = std::f32::consts::TAU * (j % segs) as f32 / segs as f32;
                m.positions
                    .push(Vec3::new(x, r(x) * a.cos(), r(x) * a.sin()));
            }
        }
        for i in 0..rings - 1 {
            for j in 0..segs {
                let next = if seam { j + 1 } else { (j + 1) % segs };
                let (a, b) = (i * cols + j, i * cols + next);
                let (c, d) = (a + cols, b + cols);
                m.triangles.push([a, b, d]);
                m.triangles.push([a, d, c]);
            }
        }
        m
    }

    fn body() -> TriMesh {
        let mut m = tube(-1.0, 1.0, |_| 0.05, 81, 24, Seam::Closed);
        let c0 = m.positions.len();
        m.positions.push(Vec3::new(-1.0, 0.0, 0.0));
        m.positions.push(Vec3::new(1.0, 0.0, 0.0));
        let last = 80 * 24;
        for j in 0..24 {
            let k = (j + 1) % 24;
            m.triangles.push([c0, k, j]);
            m.triangles.push([c0 + 1, last + j, last + k]);
        }
        m
    }

    /// Sleeve of radius 0.056 that dents to 0.044 (inside the body) near x = 0.
    fn dented(x: f32) -> f32 {
        let t = (x / 0.08).clamp(-1.0, 1.0);
        0.056 - 0.012 * 0.5 * (1.0 + (std::f32::consts::PI * t).cos())
    }

    #[test]
    fn a_dented_sleeve_is_pushed_out_and_far_vertices_stay() {
        let body = body();
        let sleeve = tube(-0.6, 0.6, dented, 61, 24, Seam::Split);
        let g = FitGarment {
            name: "sleeve".into(),
            mesh: sleeve.clone(),
            mode: FitMode::Cloth,
            over: vec![],
        };
        let r = &fit_garments(&body, &[g], &FitOptions::default()).unwrap()[0];
        assert!(r.inside_before > 20, "{}", r.inside_before);
        assert_eq!(r.inside_after, 0);
        assert!(!r.kept_input, "{:?}", r.warnings);
        assert!(r.crossings_after <= r.crossings_before);
        let gap = 0.0015 * body.extent();
        for (p, q) in sleeve.positions.iter().zip(&r.positions) {
            if p.x.abs() > 0.35 {
                assert!((*p - *q).length() < 1e-4, "far vertex at x {} moved", p.x);
            }
            let radial = (q.y * q.y + q.z * q.z).sqrt();
            assert!(radial >= 0.05 + 0.5 * gap, "radius {radial} at x {}", q.x);
        }
        // The seam stays closed: coincident input vertices stay coincident.
        for i in 0..61 {
            let (a, b) = (i * 25, i * 25 + 24);
            assert!((r.positions[a] - r.positions[b]).length() < 1e-6);
        }
    }

    #[test]
    fn a_rigid_part_moves_as_one_piece() {
        let body = body();
        // A small ring (bracelet) sunk 0.004 into the top of the arm.
        let ring = tube(0.29, 0.31, |_| 0.01, 3, 12, Seam::Closed);
        let sunk = TriMesh {
            positions: ring
                .positions
                .iter()
                .map(|p| Vec3::new(p.x, p.y, p.z + 0.046))
                .collect(),
            triangles: ring.triangles.clone(),
        };
        let g = FitGarment {
            name: "bead".into(),
            mesh: sunk.clone(),
            mode: FitMode::Rigid,
            over: vec![],
        };
        let r = &fit_garments(&body, &[g], &FitOptions::default()).unwrap()[0];
        assert!(r.inside_before > 0);
        let d0 = r.positions[0] - sunk.positions[0];
        for (p, q) in sunk.positions.iter().zip(&r.positions) {
            assert!(((*q - *p) - d0).length() < 1e-6);
        }
        assert!(d0.length() > 0.0 && d0.length() <= 0.06 * sunk.extent() + 1e-6);
        assert!(r.strain_max < 1e-5);
    }

    #[test]
    fn a_jacket_is_pushed_off_the_shirt_under_it() {
        let body = body();
        let shirt = tube(-0.6, 0.6, |_| 0.058, 41, 24, Seam::Closed);
        let jacket = tube(-0.5, 0.5, |_| 0.055, 41, 24, Seam::Closed);
        let garments = vec![
            FitGarment {
                name: "jacket".into(),
                mesh: jacket,
                mode: FitMode::Cloth,
                over: vec!["shirt".into()],
            },
            FitGarment {
                name: "shirt".into(),
                mesh: shirt,
                mode: FitMode::Cloth,
                over: vec![],
            },
        ];
        let r = fit_garments(&body, &garments, &FitOptions::default()).unwrap();
        assert_eq!(r[0].name, "jacket");
        assert_eq!(r[1].moved, 0, "the shirt is already clear");
        assert!(r[0].under_before > 100, "{}", r[0].under_before);
        assert_eq!(r[0].under_after, 0);
        assert!(r[0]
            .positions
            .iter()
            .all(|q| (q.y * q.y + q.z * q.z).sqrt() > 0.058));
        let mut cycle = garments.clone();
        cycle[1].over = vec!["jacket".into()];
        assert!(fit_garments(&body, &cycle, &FitOptions::default()).is_err());
    }

    #[test]
    fn json_round_trip() {
        let body = body();
        let sleeve = tube(-0.6, 0.6, dented, 31, 16, Seam::Closed);
        let mesh = |m: &TriMesh| {
            format!(
                r#"{{"positions":[{}],"triangles":[{}]}}"#,
                m.positions
                    .iter()
                    .map(|p| format!("[{},{},{}]", p.x, p.y, p.z))
                    .collect::<Vec<_>>()
                    .join(","),
                m.triangles
                    .iter()
                    .map(|t| format!("[{},{},{}]", t[0], t[1], t[2]))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        };
        let input = crate::json::parse(&format!(
            r#"{{"body":{},"cloth":{}}}"#,
            mesh(&body),
            mesh(&sleeve)
        ))
        .unwrap();
        let out = fit_clothing_json(&input).unwrap();
        assert_eq!(out.get("pass").and_then(Json::as_bool), Some(true));
        let g = &out.get("garments").and_then(Json::as_arr).unwrap()[0];
        assert_eq!(
            g.get("positions").and_then(Json::as_arr).unwrap().len(),
            sleeve.positions.len()
        );
        assert_eq!(g.get("inside_after").and_then(Json::as_f64), Some(0.0));
    }
}
