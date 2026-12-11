// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Clothing on a skinned body (no ML, std only): surface weight transfer,
//! stress-pose penetration and hidden body faces.
//!
//! Re-implemented from the published description of rigfit's CPU stages
//! (weilueluo/rigfit `docs/reference.md`, "Contact, weights and visibility";
//! Apache-2.0 documentation, no code copied):
//!
//! - **Weight transfer**: each garment vertex takes the barycentric blend of
//!   the body triangle under its closest point, accepted only when the
//!   interpolated body normal is within 30 degrees of the garment normal, so a
//!   sleeve does not pull weight from the torso it faces. An inner surface
//!   (outside the body with its normal pointing at the closest skin, like the
//!   inside of a thick sleeve) is gated with its flipped normal, so it takes
//!   the skin it covers (our addition). Vertices without an accepted donor
//!   (hems far from the skin) are filled by a biharmonic (cotangent Laplace squared)
//!   solve over the garment surface.
//! - **Stress poses**: each joint that moves the garment bends by +/-N
//!   degrees; garment vertices that enter the posed body (generalized
//!   winding number, so open bodies work) and were not inside at rest are
//!   counted with their depth.
//! - **Hidden faces**: a body face is hidden only when rays from its centre
//!   and three near-corner samples, inside a cone around its normal, all hit
//!   an opaque garment within a bounded range in every tested pose. Rays are
//!   samples, not a proof of visibility.

use crate::json::Json;
use crate::mathx::{bone_frame, Mat4, Vec3};
use crate::skin::{limit_total_continuous, VertexWeights};
use crate::skin_metrics::{parse_bones, parse_weights, pose_positions, MetricBone, TestPose};
use crate::surface::{parse_tri_mesh, unit, Bvh, TriMesh};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

// ---------------------------------------------------------------------------
// Surface weight transfer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct TransferOptions {
    /// Largest accepted angle between garment and body normals (degrees).
    pub max_normal_angle_deg: f32,
    /// Search radius; `None` uses 5% of the body's bounding-box extent.
    pub max_distance: Option<f32>,
    pub max_influences: usize,
}

impl Default for TransferOptions {
    fn default() -> Self {
        TransferOptions {
            max_normal_angle_deg: 30.0,
            max_distance: None,
            max_influences: 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TransferReport {
    pub weights: Vec<VertexWeights>,
    /// Vertices that took weights straight from the body surface.
    pub matched: usize,
    /// Vertices on an inner surface (outside the body, normal pointing at
    /// it, like the inside of a thick sleeve): gated with the flipped normal.
    pub inner: usize,
    /// Vertices filled by the biharmonic solve from matched neighbors.
    pub filled: usize,
    /// Vertices of garment parts with no accepted donor at all: they took the
    /// closest body point with no normal or distance test.
    pub fallback: Vec<usize>,
    pub max_distance: f32,
    pub warnings: Vec<String>,
}

fn validate_weights(label: &str, w: &[VertexWeights], n: usize) -> Result<(), String> {
    if w.len() != n {
        return Err(format!(
            "{label} has {} entries but the mesh has {n} vertices",
            w.len()
        ));
    }
    Ok(())
}

/// Weights of one corner, normalized (empty stays empty).
fn normalized(w: &VertexWeights) -> Vec<(String, f64)> {
    let total: f64 = w
        .iter()
        .filter(|(_, v)| v.is_finite() && *v > 0.0)
        .map(|(_, v)| f64::from(*v))
        .sum();
    if total <= 0.0 {
        return Vec::new();
    }
    w.iter()
        .filter(|(_, v)| v.is_finite() && *v > 0.0)
        .map(|(n, v)| (n.clone(), f64::from(*v) / total))
        .collect()
}

/// Barycentric blend of a body triangle's corner weights.
fn blend(
    body: &TriMesh,
    weights: &[VertexWeights],
    tri: usize,
    bary: [f32; 3],
) -> BTreeMap<String, f64> {
    let mut out: BTreeMap<String, f64> = BTreeMap::new();
    for (k, &v) in body.triangles[tri].iter().enumerate() {
        for (name, value) in normalized(&weights[v]) {
            *out.entry(name).or_insert(0.0) += f64::from(bary[k]) * value;
        }
    }
    out
}

pub(crate) fn interpolated_normal(
    normals: &[Vec3],
    body: &TriMesh,
    tri: usize,
    bary: [f32; 3],
) -> Vec3 {
    let [a, b, c] = body.triangles[tri];
    let n = normals[a] * bary[0] + normals[b] * bary[1] + normals[c] * bary[2];
    if n.length() > 1e-12 {
        unit(n)
    } else {
        unit(body.face_cross(tri))
    }
}

/// Lumped (barycentric) vertex areas, floored so no vertex has zero mass.
fn lumped_mass(mesh: &TriMesh) -> Vec<f64> {
    let mut m = vec![0.0f64; mesh.positions.len()];
    for (t, tri) in mesh.triangles.iter().enumerate() {
        let a = 0.5 * f64::from(mesh.face_cross(t).length()) / 3.0;
        for &v in tri {
            m[v] += a;
        }
    }
    let mean = m.iter().sum::<f64>() / m.len().max(1) as f64;
    let floor = (1e-6 * mean).max(1e-30);
    m.iter().map(|&x| x.max(floor)).collect()
}

/// Largest banded factor (entries) the direct biharmonic solve may use
/// (about 200 MB); bigger systems use conjugate gradient.
const MAX_BAND_ENTRIES: usize = 25_000_000;

/// Direct solve of the biharmonic fill: `Q_UU = (L M^-1 L)_UU` over the
/// unknown vertices, ordered by reverse Cuthill-McKee and factored once as a
/// banded Cholesky, then reused for every bone.
struct BandCholesky {
    /// `pos[k]` = place of `solve[k]` in the band order.
    pos: Vec<usize>,
    band: usize,
    /// Row `i` holds columns `i - band ..= i` at `i * (band + 1) + (j + band - i)`.
    l: Vec<f64>,
}

impl BandCholesky {
    fn factor(
        neighbors: &[Vec<usize>],
        cot: &[Vec<f64>],
        mass: &[f64],
        solve: &[usize],
    ) -> Option<BandCholesky> {
        let m = solve.len();
        if m == 0 {
            return None;
        }
        let mut index = vec![usize::MAX; neighbors.len()];
        for (k, &v) in solve.iter().enumerate() {
            index[v] = k;
        }
        // Column k of L: (k, L_kk) and (j, -w_kj).
        let column = |k: usize| {
            std::iter::once((k, cot[k].iter().sum::<f64>()))
                .chain(neighbors[k].iter().zip(&cot[k]).map(|(&j, &w)| (j, -w)))
        };
        // Sparsity of Q_UU (two-ring) for the ordering.
        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); m];
        for k in 0..neighbors.len() {
            let ids: Vec<usize> = column(k)
                .map(|(i, _)| index[i])
                .filter(|&i| i != usize::MAX)
                .collect();
            for &a in &ids {
                for &b in &ids {
                    if a != b {
                        adj[a].insert(b);
                    }
                }
            }
        }
        let adj: Vec<Vec<usize>> = adj.into_iter().map(|s| s.into_iter().collect()).collect();
        let order = reverse_cuthill_mckee(&adj);
        let mut pos = vec![0usize; m];
        for (p, &k) in order.iter().enumerate() {
            pos[k] = p;
        }
        let band = (0..m)
            .flat_map(|a| adj[a].iter().map(move |&b| (a, b)))
            .map(|(a, b)| pos[a].abs_diff(pos[b]))
            .max()
            .unwrap_or(0);
        let w = band + 1;
        if m.checked_mul(w).is_none_or(|e| e > MAX_BAND_ENTRIES) {
            return None;
        }
        let mut l = vec![0.0f64; m * w];
        for (k, &mk) in mass.iter().enumerate() {
            let entries: Vec<(usize, f64)> = column(k)
                .filter(|(i, _)| index[*i] != usize::MAX)
                .map(|(i, x)| (pos[index[i]], x))
                .collect();
            for &(pi, li) in &entries {
                for &(pj, lj) in &entries {
                    if pi >= pj {
                        l[pi * w + pj + band - pi] += li * lj / mk;
                    }
                }
            }
        }
        for i in 0..m {
            let lo_i = i.saturating_sub(band);
            for j in lo_i..=i {
                let lo = lo_i.max(j.saturating_sub(band));
                let mut sum = l[i * w + j + band - i];
                for k in lo..j {
                    sum -= l[i * w + k + band - i] * l[j * w + k + band - j];
                }
                if i == j {
                    if sum.is_nan() || sum <= 0.0 {
                        return None;
                    }
                    l[i * w + band] = sum.sqrt();
                } else {
                    l[i * w + j + band - i] = sum / l[j * w + band];
                }
            }
        }
        Some(BandCholesky { pos, band, l })
    }

    /// Fill the `solve` entries of `x` (the others are fixed).
    fn solve_into(
        &self,
        neighbors: &[Vec<usize>],
        cot: &[Vec<f64>],
        mass: &[f64],
        solve: &[usize],
        x: &mut [f64],
    ) {
        let (m, band, w) = (solve.len(), self.band, self.band + 1);
        let mut fixed = x.to_vec();
        for &v in solve {
            fixed[v] = 0.0;
        }
        let y = laplacian(neighbors, cot, &fixed);
        let z: Vec<f64> = y.iter().zip(mass).map(|(a, m)| a / m).collect();
        let qb = laplacian(neighbors, cot, &z);
        let mut r = vec![0.0f64; m];
        for (k, &v) in solve.iter().enumerate() {
            r[self.pos[k]] = -qb[v];
        }
        for i in 0..m {
            let lo = i.saturating_sub(band);
            let s: f64 = r[i]
                - r[lo..i]
                    .iter()
                    .enumerate()
                    .map(|(d, rk)| self.l[i * w + lo + d + band - i] * rk)
                    .sum::<f64>();
            r[i] = s / self.l[i * w + band];
        }
        for i in (0..m).rev() {
            let hi = (i + w).min(m);
            let s: f64 = r[i]
                - r[i + 1..hi]
                    .iter()
                    .enumerate()
                    .map(|(d, rk)| {
                        let k = i + 1 + d;
                        self.l[k * w + i + band - k] * rk
                    })
                    .sum::<f64>();
            r[i] = s / self.l[i * w + band];
        }
        for (k, &v) in solve.iter().enumerate() {
            x[v] = r[self.pos[k]];
        }
    }
}

/// Reverse Cuthill-McKee order of a symmetric graph (each component starts
/// from a pseudo-peripheral vertex).
fn reverse_cuthill_mckee(adj: &[Vec<usize>]) -> Vec<usize> {
    let n = adj.len();
    let mut placed = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let bfs_last = |start: usize, seen: &mut Vec<bool>| -> usize {
        let mut level = vec![start];
        seen[start] = true;
        let mut touched = vec![start];
        let mut last = start;
        while !level.is_empty() {
            last = *level
                .iter()
                .min_by_key(|&&v| (adj[v].len(), v))
                .unwrap_or(&start);
            let mut next = Vec::new();
            for &v in &level {
                for &u in &adj[v] {
                    if !seen[u] {
                        seen[u] = true;
                        touched.push(u);
                        next.push(u);
                    }
                }
            }
            level = next;
        }
        for v in touched {
            seen[v] = false;
        }
        last
    };
    let mut scratch = vec![false; n];
    for s in 0..n {
        if placed[s] {
            continue;
        }
        let start = bfs_last(bfs_last(s, &mut scratch), &mut scratch);
        placed[start] = true;
        let first = order.len();
        order.push(start);
        let mut k = first;
        while k < order.len() {
            let v = order[k];
            let mut next: Vec<usize> = adj[v].iter().copied().filter(|&u| !placed[u]).collect();
            next.sort_by_key(|&u| (adj[u].len(), u));
            for u in next {
                placed[u] = true;
                order.push(u);
            }
            k += 1;
        }
    }
    order.reverse();
    order
}

/// `y = L x` with the cotangent Laplacian `(L x)_i = sum_j w_ij (x_i - x_j)`.
fn laplacian(neighbors: &[Vec<usize>], cot: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|i| {
            neighbors[i]
                .iter()
                .zip(&cot[i])
                .map(|(&j, &w)| w * (x[i] - x[j]))
                .sum()
        })
        .collect()
}

/// Minimize the biharmonic energy `x^T L M^-1 L x` over the `solve` vertices
/// with the others fixed (Jacobi-preconditioned conjugate gradient, relative
/// residual 1e-8). `x` holds the fixed values and the starting guess. Returns
/// whether the tolerance was reached.
fn biharmonic_fill(
    neighbors: &[Vec<usize>],
    cot: &[Vec<f64>],
    mass: &[f64],
    known: &[bool],
    solve: &[usize],
    x: &mut [f64],
) -> bool {
    if solve.is_empty() {
        return true;
    }
    let n = x.len();
    let q = |v: &[f64]| -> Vec<f64> {
        let y = laplacian(neighbors, cot, v);
        let z: Vec<f64> = y.iter().zip(mass).map(|(a, m)| a / m).collect();
        laplacian(neighbors, cot, &z)
    };
    // Diagonal of Q = L M^-1 L.
    let diag: Vec<f64> = solve
        .iter()
        .map(|&i| {
            let lii: f64 = cot[i].iter().sum();
            let off: f64 = neighbors[i]
                .iter()
                .zip(&cot[i])
                .map(|(&j, &w)| w * w / mass[j])
                .sum();
            (lii * lii / mass[i] + off).max(1e-300)
        })
        .collect();
    let mut free = vec![false; n];
    for &i in solve {
        free[i] = !known[i];
    }
    // r = -Q x restricted to the free vertices (x holds fixed values and the guess).
    let qx = q(x);
    let mut r: Vec<f64> = solve.iter().map(|&i| -qx[i]).collect();
    let fixed_only: Vec<f64> = (0..n).map(|i| if free[i] { 0.0 } else { x[i] }).collect();
    let qb = q(&fixed_only);
    let b_norm = solve
        .iter()
        .map(|&i| qb[i].powi(2))
        .sum::<f64>()
        .sqrt()
        .max(1e-30);
    let mut zv: Vec<f64> = r.iter().zip(&diag).map(|(a, d)| a / d).collect();
    let mut pv = zv.clone();
    let mut rz: f64 = r.iter().zip(&zv).map(|(a, b)| a * b).sum();
    let max_iter = (4 * solve.len()).clamp(200, 20_000);
    let mut full = vec![0.0f64; n];
    for _ in 0..max_iter {
        if r.iter().map(|a| a * a).sum::<f64>().sqrt() <= 1e-8 * b_norm {
            return true;
        }
        full.iter_mut().for_each(|v| *v = 0.0);
        for (k, &i) in solve.iter().enumerate() {
            full[i] = pv[k];
        }
        let qp = q(&full);
        let ap: Vec<f64> = solve.iter().map(|&i| qp[i]).collect();
        let pap: f64 = pv.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap.is_nan() || pap <= 0.0 {
            break;
        }
        let alpha = rz / pap;
        for (k, &i) in solve.iter().enumerate() {
            x[i] += alpha * pv[k];
            r[k] -= alpha * ap[k];
        }
        zv = r.iter().zip(&diag).map(|(a, d)| a / d).collect();
        let rz_new: f64 = r.iter().zip(&zv).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz;
        rz = rz_new;
        for (p, z) in pv.iter_mut().zip(&zv) {
            *p = z + beta * *p;
        }
    }
    r.iter().map(|a| a * a).sum::<f64>().sqrt() <= 1e-8 * b_norm
}

fn components(neighbors: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut seen = vec![false; neighbors.len()];
    let mut out = Vec::new();
    for start in 0..neighbors.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut comp = vec![start];
        let mut i = 0;
        while i < comp.len() {
            for &n in &neighbors[comp[i]] {
                if !seen[n] {
                    seen[n] = true;
                    comp.push(n);
                }
            }
            i += 1;
        }
        comp.sort_unstable();
        out.push(comp);
    }
    out
}

/// Symmetric cotangent edge weights (clamped positive), keyed per neighbor list.
fn cotangent_weights(mesh: &TriMesh, neighbors: &[Vec<usize>]) -> Vec<Vec<f64>> {
    let mut map: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for tri in &mesh.triangles {
        for k in 0..3 {
            let (i, j, o) = (tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]);
            if i == j || i == o || j == o {
                continue;
            }
            let u = mesh.positions[i] - mesh.positions[o];
            let v = mesh.positions[j] - mesh.positions[o];
            let cross = f64::from(u.cross(v).length());
            let cot = if cross > 1e-20 {
                f64::from(u.dot(v)) / cross
            } else {
                0.0
            };
            *map.entry((i.min(j), i.max(j))).or_insert(0.0) += 0.5 * cot;
        }
    }
    neighbors
        .iter()
        .enumerate()
        .map(|(i, ns)| {
            ns.iter()
                .map(|&j| {
                    map.get(&(i.min(j), i.max(j)))
                        .copied()
                        .unwrap_or(0.0)
                        .max(1e-3)
                })
                .collect()
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq)]
struct Visit(f32, usize);
impl Eq for Visit {}
impl PartialOrd for Visit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Visit {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .total_cmp(&self.0)
            .then_with(|| other.1.cmp(&self.1))
    }
}

/// A garment point whose normal looks at wrapped skin: along the normal the
/// body comes first (within `max_distance`, with no garment in between) and
/// the garment itself after it, like the far side of a sleeve.
fn is_inner_surface(
    body: &Bvh,
    cloth: &Bvh,
    p: Vec3,
    n: Vec3,
    max_distance: f32,
    reach: f32,
    eps: f32,
) -> bool {
    let origin = p + n * eps;
    let Some((_, t_body)) = body.ray_filtered(origin, n, max_distance, |_, _| true) else {
        return false;
    };
    // The body hit must be the skin this vertex sits on, not another part
    // across a gap (the torso seen from the inside of an arm sleeve).
    let near = body.nearest(p).map_or(f32::INFINITY, |h| h.distance);
    if t_body > 2.0 * near + 2.0 * eps {
        return false;
    }
    cloth
        .ray_filtered(origin, n, reach, |_, _| true)
        .is_some_and(|(_, t_cloth)| t_cloth > t_body)
}

/// Transfer body weights onto a garment through the body surface.
pub fn transfer_weights_surface(
    body: &TriMesh,
    body_weights: &[VertexWeights],
    cloth: &TriMesh,
    opts: &TransferOptions,
) -> Result<TransferReport, String> {
    validate_weights("body_weights", body_weights, body.positions.len())?;
    if body.triangles.is_empty() {
        return Err("body has no triangles".into());
    }
    if !(0.0..=180.0).contains(&opts.max_normal_angle_deg) {
        return Err("max_normal_angle must be in 0..180 degrees".into());
    }
    if !(1..=32).contains(&opts.max_influences) {
        return Err("max_influences must be in 1..32".into());
    }
    let max_distance = opts.max_distance.unwrap_or(0.05 * body.extent());
    if !(max_distance.is_finite() && max_distance > 0.0) {
        return Err("max_distance must be a positive number".into());
    }
    let body_normals = body.vertex_normals();
    let cloth_normals = cloth.vertex_normals();
    let bvh = Bvh::build(body);
    let cloth_bvh = Bvh::build(cloth);
    let reach = 2.0 * body.extent().max(cloth.extent()).max(1e-6);
    let eps = 1e-4 * body.extent().max(1e-6);
    let min_cos = opts.max_normal_angle_deg.to_radians().cos();
    let n = cloth.positions.len();
    let mut donor: Vec<Option<BTreeMap<String, f64>>> = vec![None; n];
    let mut inner = 0usize;
    for (i, &p) in cloth.positions.iter().enumerate() {
        let mut nc = cloth_normals[i];
        let gated = nc.length() > 0.5;
        // An inner surface (the inside of a thick sleeve) faces skin that the
        // garment wraps: along its normal the body comes first, then the
        // garment (the far side of the sleeve). Gate it with the flipped
        // normal, so it takes the skin it covers. The outside of a sleeve
        // facing the torso meets the shirt's torso panel first, or no garment.
        if gated && is_inner_surface(&bvh, &cloth_bvh, p, nc, max_distance, reach, eps) {
            nc = nc * -1.0;
            inner += 1;
        }
        let hit = bvh.nearest_filtered(p, max_distance, |tri, bary| {
            !gated || interpolated_normal(&body_normals, body, tri, bary).dot(nc) >= min_cos
        });
        if let Some(h) = hit {
            let w = blend(body, body_weights, h.triangle, h.barycentric);
            if !w.is_empty() {
                donor[i] = Some(w);
            }
        }
    }
    let matched = donor.iter().filter(|d| d.is_some()).count();
    let neighbors = cloth.neighbors();
    let mut warnings = Vec::new();
    let mut fallback = Vec::new();
    // Parts with no accepted donor: closest body point, ungated.
    for comp in components(&neighbors) {
        if comp.iter().any(|&v| donor[v].is_some()) {
            continue;
        }
        for &v in &comp {
            if let Some(h) = bvh.nearest(cloth.positions[v]) {
                let w = blend(body, body_weights, h.triangle, h.barycentric);
                if !w.is_empty() {
                    donor[v] = Some(w);
                }
            }
            fallback.push(v);
        }
        warnings.push(format!(
            "a garment part of {} vertices has no body surface facing the same way within {:.4} (flipped normals or far from the body); it took the closest body point",
            comp.len(),
            max_distance
        ));
    }
    fallback.sort_unstable();
    // Biharmonic fill of the remaining vertices.
    let bones: Vec<String> = donor
        .iter()
        .flatten()
        .flat_map(|w| w.keys().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let index: BTreeMap<&str, usize> = bones
        .iter()
        .enumerate()
        .map(|(i, b)| (b.as_str(), i))
        .collect();
    let b = bones.len();
    let known: Vec<bool> = donor.iter().map(Option::is_some).collect();
    let unknown: Vec<usize> = (0..n).filter(|&v| !known[v]).collect();
    let mut values = vec![0.0f64; n * b];
    for (v, d) in donor.iter().enumerate() {
        if let Some(w) = d {
            for (name, value) in w {
                if let Some(&k) = index.get(name.as_str()) {
                    values[v * b + k] = *value;
                }
            }
        }
    }
    let mut fill_warning: Option<String> = None;
    if !unknown.is_empty() && b > 0 {
        // Start from the nearest donor along the surface (Dijkstra), then solve.
        let mut dist = vec![f32::INFINITY; n];
        let mut source = vec![usize::MAX; n];
        let mut heap = BinaryHeap::new();
        for v in 0..n {
            if known[v] {
                dist[v] = 0.0;
                source[v] = v;
                heap.push(Visit(0.0, v));
            }
        }
        while let Some(Visit(d, v)) = heap.pop() {
            if d > dist[v] {
                continue;
            }
            for &u in &neighbors[v] {
                let nd = d + (cloth.positions[u] - cloth.positions[v]).length();
                if nd < dist[u] {
                    dist[u] = nd;
                    source[u] = source[v];
                    heap.push(Visit(nd, u));
                }
            }
        }
        for &v in &unknown {
            let s = source[v];
            if s != usize::MAX {
                for k in 0..b {
                    values[v * b + k] = values[s * b + k];
                }
            }
        }
        let cot = cotangent_weights(cloth, &neighbors);
        let mass = lumped_mass(cloth);
        let solve: Vec<usize> = unknown
            .iter()
            .copied()
            .filter(|&v| !neighbors[v].is_empty() && source[v] != usize::MAX)
            .collect();
        let mut unconverged = 0usize;
        let direct = BandCholesky::factor(&neighbors, &cot, &mass, &solve);
        for k in 0..b {
            let mut column: Vec<f64> = (0..n).map(|v| values[v * b + k]).collect();
            match &direct {
                Some(f) => f.solve_into(&neighbors, &cot, &mass, &solve, &mut column),
                None => {
                    if !biharmonic_fill(&neighbors, &cot, &mass, &known, &solve, &mut column) {
                        unconverged += 1;
                    }
                }
            }
            for &v in &solve {
                values[v * b + k] = column[v].clamp(0.0, 1.0);
            }
        }
        if unconverged > 0 {
            fill_warning = Some(format!(
                "the biharmonic fill did not reach its tolerance for {unconverged} of {b} bones (weights are the last iterate)"
            ));
        }
    }
    let mut filled = 0usize;
    let mut unreached = 0usize;
    let weights: Vec<VertexWeights> = (0..n)
        .map(|v| {
            let raw: VertexWeights = (0..b)
                .filter(|&k| values[v * b + k] > 1e-5)
                .map(|k| (bones[k].clone(), values[v * b + k] as f32))
                .collect();
            if !known[v] {
                if raw.is_empty() {
                    unreached += 1;
                } else {
                    filled += 1;
                }
            }
            if raw.is_empty() {
                raw
            } else {
                limit_total_continuous(&raw, opts.max_influences)
            }
        })
        .collect();
    if unreached > 0 {
        warnings.push(format!(
            "{unreached} garment vertices have no weights (isolated vertices with no body surface)"
        ));
    }
    warnings.extend(fill_warning);
    Ok(TransferReport {
        weights,
        matched,
        inner,
        filled,
        fallback,
        max_distance,
        warnings,
    })
}

/// Strap weights (belts, straps, chains): each vertex blends the first and
/// last bone of `chain` by its position along the segment between their
/// heads (clamped at the ends). Intermediate bones are not used.
pub fn strap_weights(
    cloth: &TriMesh,
    bones: &[MetricBone],
    chain: &[String],
) -> Result<TransferReport, String> {
    let (first, last) = match chain {
        [first, .., last] => (first, last),
        _ => return Err("a strap needs a bone chain of at least two bones".into()),
    };
    let head = |name: &str| {
        bones
            .iter()
            .find(|b| b.name == name)
            .map(|b| b.head)
            .ok_or_else(|| format!("strap bone '{name}' is not in 'bones'"))
    };
    let (a, b) = (head(first)?, head(last)?);
    let ab = b - a;
    let len2 = ab.length_squared();
    let scale = cloth.extent().max(ab.length()).max(1e-6);
    if len2 <= (1e-6 * scale).powi(2) {
        return Err(format!(
            "strap bones '{first}' and '{last}' start at the same point"
        ));
    }
    let weights = cloth
        .positions
        .iter()
        .map(|&p| {
            let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
            let mut w = Vec::new();
            if t < 1.0 {
                w.push((first.clone(), 1.0 - t));
            }
            if t > 0.0 {
                w.push((last.clone(), t));
            }
            w
        })
        .collect();
    Ok(TransferReport {
        weights,
        matched: cloth.positions.len(),
        inner: 0,
        filled: 0,
        fallback: Vec::new(),
        max_distance: 0.0,
        warnings: Vec::new(),
    })
}

// ---------------------------------------------------------------------------
// Stress poses
// ---------------------------------------------------------------------------

/// One garment checked against the body or a garment under it, in one pose.
#[derive(Debug, Clone, PartialEq)]
pub struct StressPose {
    pub garment: String,
    /// `"body"` or the name of the garment underneath.
    pub against: String,
    /// Human-readable pose (`"lower +45"`, `"Walk @ 0.533 s"`).
    pub pose: String,
    /// Bent bone for a bend pose, empty for an animation frame.
    pub bone: String,
    pub angle_deg: f32,
    /// Garment vertices that went into the body (or under the garment
    /// underneath) in this pose and were not there at rest, deeper than the
    /// tolerance.
    pub new_inside: usize,
    pub fraction: f64,
    pub max_depth: f32,
    /// 99th percentile of those depths.
    pub p99_depth: f32,
    pub worst_vertex: Option<usize>,
    /// Body bone that most of those vertices went into.
    pub body_bone: Option<String>,
    /// Garment triangles that cross a triangle of the other surface.
    pub crossings: usize,
    /// Of those, triangles that crossed nothing at rest.
    pub new_crossings: usize,
    pub crossing_fraction: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StressReport {
    pub garments: Vec<String>,
    pub cloth_vertices: usize,
    pub rest_inside: usize,
    /// Garment triangles crossing the body at rest.
    pub rest_crossings: usize,
    /// Garment vertices already under a garment they are worn over, at rest
    /// (not counted in the poses: fix them with `fit_clothing`).
    pub rest_under: usize,
    pub depth_tolerance: f32,
    pub max_fraction: f64,
    pub poses: Vec<StressPose>,
    pub worst: Option<usize>,
    pub pass: bool,
    pub summary: String,
    pub clip: Option<Json>,
    pub warnings: Vec<String>,
}

impl StressReport {
    pub fn to_json(&self) -> Json {
        let pose = |p: &StressPose| {
            obj(vec![
                ("garment", Json::s(&p.garment)),
                ("against", Json::s(&p.against)),
                ("pose", Json::s(&p.pose)),
                ("bone", Json::s(&p.bone)),
                ("angle_deg", Json::num(f64::from(p.angle_deg))),
                ("new_inside", Json::num(p.new_inside as f64)),
                ("fraction", Json::num(round(p.fraction, 6))),
                ("max_depth", Json::num(round(f64::from(p.max_depth), 6))),
                ("p99_depth", Json::num(round(f64::from(p.p99_depth), 6))),
                (
                    "worst_vertex",
                    p.worst_vertex
                        .map(|v| Json::num(v as f64))
                        .unwrap_or(Json::Null),
                ),
                (
                    "body_bone",
                    p.body_bone.as_deref().map(Json::s).unwrap_or(Json::Null),
                ),
                ("crossings", Json::num(p.crossings as f64)),
                ("new_crossings", Json::num(p.new_crossings as f64)),
                (
                    "crossing_fraction",
                    Json::num(round(p.crossing_fraction, 6)),
                ),
            ])
        };
        obj(vec![
            ("pass", Json::Bool(self.pass)),
            ("summary", Json::s(&self.summary)),
            (
                "garments",
                Json::Arr(self.garments.iter().map(|g| Json::s(g)).collect()),
            ),
            ("cloth_vertices", Json::num(self.cloth_vertices as f64)),
            ("rest_inside", Json::num(self.rest_inside as f64)),
            ("rest_crossings", Json::num(self.rest_crossings as f64)),
            ("rest_under", Json::num(self.rest_under as f64)),
            (
                "depth_tolerance",
                Json::num(round(f64::from(self.depth_tolerance), 6)),
            ),
            ("max_fraction", Json::num(self.max_fraction)),
            (
                "worst",
                self.worst
                    .map(|i| pose(&self.poses[i]))
                    .unwrap_or(Json::Null),
            ),
            ("poses", Json::Arr(self.poses.iter().map(pose).collect())),
            ("clip", self.clip.clone().unwrap_or(Json::Null)),
            (
                "warnings",
                Json::Arr(self.warnings.iter().map(|w| Json::s(w)).collect()),
            ),
        ])
    }
}

fn round(v: f64, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    (v * f).round() / f
}

fn obj(pairs: Vec<(&str, Json)>) -> Json {
    Json::obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// Bones holding at least 5% of some vertex in these weights.
pub fn weight_bones(weights: &[&[VertexWeights]]) -> BTreeSet<String> {
    weights
        .iter()
        .flat_map(|w| w.iter())
        .flatten()
        .filter(|(_, v)| v.is_finite() && *v >= 0.05)
        .map(|(n, _)| n.clone())
        .collect()
}

/// The bones that move a garment: its own weights plus the body bones under
/// it (the blended weights at the closest body point of each garment vertex),
/// so a sleeve weighted only to the upper arm is still tested at the elbow.
pub fn moving_bones(
    body: &TriMesh,
    body_bvh: &Bvh,
    body_weights: &[VertexWeights],
    garments: &[(&[Vec3], Option<&[VertexWeights]>)],
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (positions, weights) in garments {
        if let Some(w) = weights {
            out.extend(weight_bones(&[w]));
        }
        for &p in positions.iter() {
            if let Some(h) = body_bvh.nearest(p) {
                for (name, v) in blend(body, body_weights, h.triangle, h.barycentric) {
                    if v >= 0.05 {
                        out.insert(name);
                    }
                }
            }
        }
    }
    out
}

/// +/- `angle` bends about each bone's local X axis, for every bone in `used`
/// that has a parent in the skeleton.
pub fn garment_test_poses(
    bones: &[MetricBone],
    used: &BTreeSet<String>,
    angle_deg: f32,
) -> Vec<TestPose> {
    let names: BTreeSet<&str> = bones.iter().map(|b| b.name.as_str()).collect();
    let mut out = Vec::new();
    for b in bones {
        let has_parent = b.parent.as_deref().is_some_and(|p| names.contains(p));
        if !has_parent || !used.contains(&b.name) {
            continue;
        }
        let (x, _, _) = bone_frame(b.head, b.tail, Vec3::new(0.0, 0.0, 1.0));
        for sign in [1.0f32, -1.0] {
            out.push(TestPose {
                bone: b.name.clone(),
                axis: x,
                angle: sign * angle_deg.to_radians(),
            });
        }
    }
    out
}

fn posed(
    mesh: &TriMesh,
    weights: &[VertexWeights],
    bones: &[MetricBone],
    pose: &TestPose,
) -> Result<TriMesh, String> {
    let bone = bones
        .iter()
        .find(|b| b.name == pose.bone)
        .ok_or_else(|| format!("test pose bone '{}' not in skeleton", pose.bone))?;
    Ok(TriMesh {
        positions: pose_positions(&mesh.positions, weights, bones, bone, pose),
        triangles: mesh.triangles.clone(),
    })
}

fn dominant_bone(
    body: &TriMesh,
    weights: &[VertexWeights],
    tri: usize,
    bary: [f32; 3],
) -> Option<String> {
    blend(body, weights, tri, bary)
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(n, _)| n)
}

#[derive(Debug, Clone, PartialEq)]
pub struct StressOptions {
    pub angle_deg: f32,
    /// Depth below which a vertex counts as touching, not crossing; `None`
    /// uses 0.2% of the body extent.
    pub depth_tolerance: Option<f32>,
    /// Largest fraction of garment vertices allowed to cross in any pose.
    pub max_fraction: f64,
}

impl Default for StressOptions {
    fn default() -> Self {
        StressOptions {
            angle_deg: 45.0,
            depth_tolerance: None,
            max_fraction: 0.002,
        }
    }
}

/// A full skeleton pose from an animation frame: per bone, the matrix that
/// takes a rest-pose point to its posed place (mesh space).
#[derive(Debug, Clone, PartialEq)]
pub struct FramePose {
    pub label: String,
    pub matrices: BTreeMap<String, Mat4>,
}

/// A test pose: one bend, or an animation frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Pose {
    Bend(TestPose),
    Frame(FramePose),
}

impl Pose {
    fn label(&self) -> String {
        match self {
            Pose::Bend(b) => format!("{} {:+.0}", b.bone, b.angle.to_degrees()),
            Pose::Frame(f) => f.label.clone(),
        }
    }
}

/// Linear blend skinning of `mesh` in `pose`.
pub fn pose_mesh(
    mesh: &TriMesh,
    weights: &[VertexWeights],
    bones: &[MetricBone],
    pose: &Pose,
) -> Result<TriMesh, String> {
    match pose {
        Pose::Bend(b) => posed(mesh, weights, bones, b),
        Pose::Frame(f) => Ok(TriMesh {
            positions: mesh
                .positions
                .iter()
                .zip(weights)
                .map(|(&p, w)| {
                    let mut acc = Vec3::new(0.0, 0.0, 0.0);
                    let mut total = 0.0f32;
                    for (name, v) in w {
                        if !(v.is_finite() && *v > 0.0) {
                            continue;
                        }
                        let q = f.matrices.get(name).map_or(p, |m| m.mul_point(p));
                        acc = acc + q * *v;
                        total += *v;
                    }
                    if total > 0.0 {
                        acc * (1.0 / total)
                    } else {
                        p
                    }
                })
                .collect(),
            triangles: mesh.triangles.clone(),
        }),
    }
}

/// How GLB coordinates map to the meshes' coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipConvert {
    /// Pick the one that puts more joints inside the body's bounds.
    Auto,
    /// Standard glTF (Y-up) into auto-rig's Z-up mesh space.
    YToZ,
    /// Meshes already in the GLB's coordinates (e.g. a `lampiao_gltf`
    /// skeleton export, which keeps Z-up numbers).
    None,
}

/// Summary of the clip sampled by [`clip_poses`].
#[derive(Debug, Clone, PartialEq)]
pub struct ClipInfo {
    pub clip: String,
    /// Conversion used from the GLB's coordinates to the meshes'.
    pub convert: ClipConvert,
    pub key_times: usize,
    pub sampled: usize,
    pub inverse_bind: bool,
    pub joints: Vec<String>,
}

/// Frames of a GLB clip as test poses, in mesh space. With
/// [`ClipConvert::YToZ`] the matrices are turned into Z-up
/// (`M = C^-1 * D * C`, `C` = -90 degrees about X); [`ClipConvert::Auto`]
/// picks that or no conversion by how many joints land inside the bounds of
/// `body` (grown by 10% of its size).
pub fn clip_poses(
    glb: &[u8],
    clip: &str,
    max_frames: usize,
    convert: ClipConvert,
    body: Option<&TriMesh>,
) -> Result<(Vec<Pose>, ClipInfo), String> {
    let frames = crate::glb_anim::sample_clip(glb, clip, max_frames)?;
    // rig (x, y, z) -> glTF (x, z, -y)
    let c: [f64; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let ct: [f64; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let mul = |a: &[f64; 16], b: &[f64; 16]| -> [f64; 16] {
        let mut o = [0.0; 16];
        for r in 0..4 {
            for col in 0..4 {
                o[r * 4 + col] = (0..4).map(|k| a[r * 4 + k] * b[k * 4 + col]).sum();
            }
        }
        o
    };
    let to_mat = |m: &[f64; 16]| {
        let mut rows = [[0.0f32; 4]; 4];
        for (r, row) in rows.iter_mut().enumerate() {
            for (col, x) in row.iter_mut().enumerate() {
                *x = m[r * 4 + col] as f32;
            }
        }
        Mat4::from_rows(rows)
    };
    let convert = match (convert, body) {
        (ClipConvert::Auto, Some(body)) if !body.positions.is_empty() => {
            let (mut lo, mut hi) = (body.positions[0], body.positions[0]);
            for &p in &body.positions {
                lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
                hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
            }
            let pad = f64::from(0.1 * body.extent());
            let inside = |p: [f64; 3]| {
                p[0] >= f64::from(lo.x) - pad
                    && p[0] <= f64::from(hi.x) + pad
                    && p[1] >= f64::from(lo.y) - pad
                    && p[1] <= f64::from(hi.y) + pad
                    && p[2] >= f64::from(lo.z) - pad
                    && p[2] <= f64::from(hi.z) + pad
            };
            // glTF (x, y, z) -> rig (x, -z, y)
            let as_rig = frames
                .heads
                .iter()
                .filter(|h| inside([h[0], -h[2], h[1]]))
                .count();
            let as_is = frames.heads.iter().filter(|h| inside(**h)).count();
            if as_is > as_rig {
                ClipConvert::None
            } else {
                ClipConvert::YToZ
            }
        }
        (ClipConvert::Auto, _) => ClipConvert::YToZ,
        (c, _) => c,
    };
    let poses = frames
        .times
        .iter()
        .zip(&frames.deltas)
        .map(|(t, ds)| {
            let matrices = frames
                .joints
                .iter()
                .zip(ds)
                .map(|(name, d)| {
                    let m = match convert {
                        ClipConvert::None => *d,
                        _ => mul(&mul(&ct, d), &c),
                    };
                    (name.clone(), to_mat(&m))
                })
                .collect();
            Pose::Frame(FramePose {
                label: format!("{} @ {:.3} s", frames.clip, t),
                matrices,
            })
        })
        .collect();
    Ok((
        poses,
        ClipInfo {
            convert,
            clip: frames.clip,
            key_times: frames.key_times,
            sampled: frames.times.len(),
            inverse_bind: frames.inverse_bind,
            joints: frames.joints,
        },
    ))
}

/// A garment for the stress test, with the garments it is worn over.
#[derive(Debug, Clone, PartialEq)]
pub struct Garment {
    pub name: String,
    pub mesh: TriMesh,
    pub weights: Vec<VertexWeights>,
    /// Garments directly under this one.
    pub over: Vec<String>,
}

/// Garments under each garment (transitively), checked for unknown names and
/// cycles. Returned in input order per garment.
pub fn layers_under(garments: &[Garment]) -> Result<Vec<Vec<usize>>, String> {
    let index: BTreeMap<&str, usize> = garments
        .iter()
        .enumerate()
        .map(|(i, g)| (g.name.as_str(), i))
        .collect();
    if index.len() != garments.len() {
        return Err("garment names must be unique".into());
    }
    let mut direct = Vec::with_capacity(garments.len());
    for g in garments {
        let mut d = Vec::new();
        for o in &g.over {
            let &i = index
                .get(o.as_str())
                .ok_or_else(|| format!("garment '{}' is over '{o}', which is not given", g.name))?;
            d.push(i);
        }
        direct.push(d);
    }
    let mut out = Vec::with_capacity(garments.len());
    for start in 0..garments.len() {
        let mut seen = BTreeSet::new();
        let mut stack = direct[start].clone();
        while let Some(i) = stack.pop() {
            if i == start {
                return Err(format!(
                    "garment layers form a cycle through '{}'",
                    garments[start].name
                ));
            }
            if seen.insert(i) {
                stack.extend(direct[i].iter().copied());
            }
        }
        out.push(seen.into_iter().collect());
    }
    Ok(out)
}

/// Garment triangles that cross some triangle of `other`.
fn crossing_triangles(other: &Bvh, garment: &TriMesh) -> BTreeSet<usize> {
    other
        .crossings(garment)
        .into_iter()
        .map(|(t, _)| t)
        .collect()
}

/// How far `p` sits under the garment `under` (closer to the body than the
/// garment's closest point), when that point is within `band` and `p` lies
/// across its surface (not off its edge). Independent of normal orientation.
pub(crate) fn depth_under(
    p: Vec3,
    under: &Bvh,
    body: &Bvh,
    band: f32,
) -> Option<(f32, Vec3, Vec3)> {
    let c = under.nearest_filtered(p, band, |_, _| true)?;
    let face = unit(under.mesh().face_cross(c.triangle));
    let off = p - c.point;
    if off.length() > 1e-9 * band.max(1e-6) && unit(off).dot(face).abs() < 0.5 {
        return None;
    }
    let d_p = body.nearest(p)?.distance;
    let at = body.nearest(c.point)?;
    let d_c = at.distance;
    if d_p < d_c {
        // outward direction of the garment underneath at that point
        let out = if d_c > 1e-9 {
            unit(c.point - at.point)
        } else {
            unit(body.mesh().face_cross(at.triangle))
        };
        Some((d_c - d_p, c.point, out))
    } else {
        None
    }
}

fn percentile(mut v: Vec<f32>, q: f64) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    let i = ((v.len() - 1) as f64 * q).round() as usize;
    v[i.min(v.len() - 1)]
}

/// Bend the joints that move the garment and count where it enters the body.
pub fn clothing_stress(
    body: &TriMesh,
    body_weights: &[VertexWeights],
    cloth: &TriMesh,
    cloth_weights: &[VertexWeights],
    bones: &[MetricBone],
    poses: Option<&[TestPose]>,
    opts: &StressOptions,
) -> Result<StressReport, String> {
    let garment = Garment {
        name: "cloth".into(),
        mesh: cloth.clone(),
        weights: cloth_weights.to_vec(),
        over: Vec::new(),
    };
    let poses: Option<Vec<Pose>> = poses.map(|p| p.iter().cloned().map(Pose::Bend).collect());
    clothing_stress_layers(
        body,
        body_weights,
        &[garment],
        bones,
        poses.as_deref(),
        &[],
        opts,
    )
}

/// Stress test for layered garments. Each garment is checked against the
/// body (generalized winding number) and against every garment under it
/// (side test, see [`depth_under`]), in each pose: bends of the joints that
/// move the garments (or `poses`), plus `frames` (animation frames). It
/// fails when, in some pose, more than `max_fraction` of a garment's vertices
/// newly go deeper than the tolerance, or more than `max_fraction` of its
/// triangles newly cross the other surface (an edge cutting through with no
/// vertex inside).
pub fn clothing_stress_layers(
    body: &TriMesh,
    body_weights: &[VertexWeights],
    garments: &[Garment],
    bones: &[MetricBone],
    poses: Option<&[Pose]>,
    frames: &[Pose],
    opts: &StressOptions,
) -> Result<StressReport, String> {
    validate_weights("body_weights", body_weights, body.positions.len())?;
    if garments.is_empty() {
        return Err("no garment given".into());
    }
    for g in garments {
        validate_weights(
            &format!("weights of '{}'", g.name),
            &g.weights,
            g.mesh.positions.len(),
        )?;
    }
    if body.triangles.is_empty() {
        return Err("body has no triangles".into());
    }
    let under = layers_under(garments)?;
    let tol = opts.depth_tolerance.unwrap_or(0.002 * body.extent());
    let band = 0.05 * body.extent();
    let rest_bvh = Bvh::build(body);
    let generated;
    let bends: &[Pose] = match poses {
        Some(p) => p,
        None => {
            let parts: Vec<(&[Vec3], Option<&[VertexWeights]>)> = garments
                .iter()
                .map(|g| (g.mesh.positions.as_slice(), Some(g.weights.as_slice())))
                .collect();
            let used = moving_bones(body, &rest_bvh, body_weights, &parts);
            generated = garment_test_poses(bones, &used, opts.angle_deg)
                .into_iter()
                .map(Pose::Bend)
                .collect::<Vec<_>>();
            &generated
        }
    };
    // Rest state per garment.
    struct Rest {
        inside: Vec<bool>,
        crossing: BTreeSet<usize>,
        under: Vec<(usize, Vec<bool>, BTreeSet<usize>)>,
    }
    let garment_bvhs: Vec<Bvh> = garments.iter().map(|g| Bvh::build(&g.mesh)).collect();
    let mut rest = Vec::with_capacity(garments.len());
    for (gi, g) in garments.iter().enumerate() {
        let inside: Vec<bool> = g
            .mesh
            .positions
            .iter()
            .map(|&p| rest_bvh.contains(p))
            .collect();
        let crossing = crossing_triangles(&rest_bvh, &g.mesh);
        let mut layers = Vec::new();
        for &u in &under[gi] {
            let flags = g
                .mesh
                .positions
                .iter()
                .map(|&p| depth_under(p, &garment_bvhs[u], &rest_bvh, band).is_some())
                .collect();
            layers.push((u, flags, crossing_triangles(&garment_bvhs[u], &g.mesh)));
        }
        rest.push(Rest {
            inside,
            crossing,
            under: layers,
        });
    }
    let mut out = Vec::new();
    for pose in bends.iter().chain(frames) {
        let (bone, angle_deg) = match pose {
            Pose::Bend(b) => (b.bone.clone(), b.angle.to_degrees()),
            Pose::Frame(_) => (String::new(), 0.0),
        };
        let label = pose.label();
        let pb = pose_mesh(body, body_weights, bones, pose)?;
        let bvh = Bvh::build(&pb);
        let posed_garments: Vec<TriMesh> = garments
            .iter()
            .map(|g| pose_mesh(&g.mesh, &g.weights, bones, pose))
            .collect::<Result<_, _>>()?;
        let posed_bvhs: Vec<Bvh> = posed_garments.iter().map(Bvh::build).collect();
        for (gi, g) in garments.iter().enumerate() {
            let pc = &posed_garments[gi];
            let r = &rest[gi];
            let n_tris = g.mesh.triangles.len().max(1) as f64;
            let n_verts = g.mesh.positions.len().max(1) as f64;
            // Against the body.
            let mut depths = Vec::new();
            let mut max_depth = 0.0f32;
            let mut worst = None;
            let mut votes: BTreeMap<String, usize> = BTreeMap::new();
            let mut inside_now = vec![false; pc.positions.len()];
            for (i, &p) in pc.positions.iter().enumerate() {
                if !bvh.contains(p) {
                    continue;
                }
                inside_now[i] = true;
                if r.inside[i] {
                    continue;
                }
                let Some(hit) = bvh.nearest(p) else {
                    continue;
                };
                if hit.distance <= tol {
                    continue;
                }
                depths.push(hit.distance);
                if hit.distance > max_depth {
                    max_depth = hit.distance;
                    worst = Some(i);
                }
                if let Some(b) = dominant_bone(&pb, body_weights, hit.triangle, hit.barycentric) {
                    *votes.entry(b).or_insert(0) += 1;
                }
            }
            let crossing = crossing_triangles(&bvh, pc);
            let new_crossings = crossing.difference(&r.crossing).count();
            let body_bone = votes
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(n, _)| n);
            out.push(StressPose {
                garment: g.name.clone(),
                against: "body".into(),
                pose: label.clone(),
                bone: bone.clone(),
                angle_deg,
                new_inside: depths.len(),
                fraction: depths.len() as f64 / n_verts,
                max_depth,
                p99_depth: percentile(depths, 0.99),
                worst_vertex: worst,
                body_bone,
                crossings: crossing.len(),
                new_crossings,
                crossing_fraction: new_crossings as f64 / n_tris,
            });
            // Against each garment underneath.
            for (u, rest_flags, rest_cross) in &r.under {
                let mut depths = Vec::new();
                let mut max_depth = 0.0f32;
                let mut worst = None;
                for (i, &p) in pc.positions.iter().enumerate() {
                    if rest_flags[i] || inside_now[i] {
                        continue;
                    }
                    let Some((d, _, _)) = depth_under(p, &posed_bvhs[*u], &bvh, band) else {
                        continue;
                    };
                    if d <= tol {
                        continue;
                    }
                    depths.push(d);
                    if d > max_depth {
                        max_depth = d;
                        worst = Some(i);
                    }
                }
                let crossing = crossing_triangles(&posed_bvhs[*u], pc);
                let new_crossings = crossing.difference(rest_cross).count();
                out.push(StressPose {
                    garment: g.name.clone(),
                    against: garments[*u].name.clone(),
                    pose: label.clone(),
                    bone: bone.clone(),
                    angle_deg,
                    new_inside: depths.len(),
                    fraction: depths.len() as f64 / n_verts,
                    max_depth,
                    p99_depth: percentile(depths, 0.99),
                    worst_vertex: worst,
                    body_bone: None,
                    crossings: crossing.len(),
                    new_crossings,
                    crossing_fraction: new_crossings as f64 / n_tris,
                });
            }
        }
    }
    let failing =
        |p: &StressPose| p.fraction > opts.max_fraction || p.crossing_fraction > opts.max_fraction;
    let worst = (0..out.len())
        .filter(|&i| out[i].new_inside > 0 || out[i].new_crossings > 0)
        .max_by(|&a, &b| {
            failing(&out[a])
                .cmp(&failing(&out[b]))
                .then_with(|| {
                    (out[a].fraction + out[a].crossing_fraction)
                        .total_cmp(&(out[b].fraction + out[b].crossing_fraction))
                })
                .then_with(|| out[a].max_depth.total_cmp(&out[b].max_depth))
                .then_with(|| b.cmp(&a))
        });
    let pass = !out.iter().any(failing);
    let pose_count = bends.len() + frames.len();
    let summary = match worst {
        None if pose_count == 0 => {
            "no joint carries garment weight and no clip: nothing to pose".to_string()
        }
        None => format!("no crossing in {pose_count} poses"),
        Some(i) => {
            let p = &out[i];
            let into = if p.against == "body" {
                format!("'{}'", p.body_bone.as_deref().unwrap_or("the body"))
            } else {
                format!("under '{}'", p.against)
            };
            let who = if garments.len() > 1 {
                format!("'{}'", p.garment)
            } else {
                "the garment".to_string()
            };
            let when = if p.bone.is_empty() {
                format!("at {}", p.pose)
            } else {
                format!("when '{}' bends {:+.0} degrees", p.bone, p.angle_deg)
            };
            format!(
                "worst: {who} goes into {into} {when}: {} vertices ({:.2}%), up to {:.4} deep (p99 {:.4}); {} triangles newly cross ({:.2}%)",
                p.new_inside,
                p.fraction * 100.0,
                p.max_depth,
                p.p99_depth,
                p.new_crossings,
                p.crossing_fraction * 100.0
            )
        }
    };
    let mut warnings = Vec::new();
    let mut rest_under = 0usize;
    for (gi, r) in rest.iter().enumerate() {
        for (u, flags, _) in &r.under {
            let count = flags.iter().filter(|&&f| f).count();
            rest_under += count;
            if count > 0 {
                warnings.push(format!(
                    "'{}' has {count} vertices under '{}' at rest (only new ones are counted in the poses; fit_clothing pushes them out)",
                    garments[gi].name, garments[*u].name
                ));
            }
        }
    }
    let rest_inside: usize = rest
        .iter()
        .map(|r| r.inside.iter().filter(|&&b| b).count())
        .sum();
    if rest_inside > 0 {
        warnings.push(format!(
            "{rest_inside} garment vertices are inside the body at rest (only new ones are counted in the poses; fit_clothing pushes them out)"
        ));
    }
    Ok(StressReport {
        garments: garments.iter().map(|g| g.name.clone()).collect(),
        cloth_vertices: garments.iter().map(|g| g.mesh.positions.len()).sum(),
        rest_inside,
        rest_crossings: rest.iter().map(|r| r.crossing.len()).sum(),
        rest_under,
        depth_tolerance: tol,
        max_fraction: opts.max_fraction,
        poses: out,
        worst,
        pass,
        summary,
        clip: None,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Hidden body faces
// ---------------------------------------------------------------------------

/// A garment that can hide the body.
#[derive(Debug, Clone, PartialEq)]
pub struct Cover {
    pub mesh: TriMesh,
    pub weights: Option<Vec<VertexWeights>>,
    /// Rendered from both sides (otherwise only faces turned toward the
    /// viewer cover the body).
    pub double_sided: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CullOptions {
    /// Ray range; `None` uses 4% of the body extent.
    pub max_distance: Option<f32>,
    /// Half-angle of the ray cone around each face normal (degrees).
    pub cone_deg: f32,
    pub angle_deg: f32,
}

impl Default for CullOptions {
    fn default() -> Self {
        CullOptions {
            max_distance: None,
            cone_deg: 35.0,
            angle_deg: 45.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CullReport {
    pub hidden: Vec<usize>,
    pub face_count: usize,
    pub poses: Vec<String>,
    pub max_distance: f32,
}

fn tangents(n: Vec3) -> (Vec3, Vec3) {
    let helper = if n.x.abs() < 0.9 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let u = unit(n.cross(helper));
    (u, unit(n.cross(u)))
}

/// Body faces covered by the garments in the rest pose and every test pose.
pub fn hidden_faces(
    body: &TriMesh,
    body_weights: Option<&[VertexWeights]>,
    covers: &[Cover],
    bones: &[MetricBone],
    opts: &CullOptions,
) -> Result<CullReport, String> {
    if let Some(w) = body_weights {
        validate_weights("body_weights", w, body.positions.len())?;
    }
    for (i, c) in covers.iter().enumerate() {
        if let Some(w) = &c.weights {
            validate_weights(&format!("covers[{i}].weights"), w, c.mesh.positions.len())?;
        }
    }
    let max_distance = opts.max_distance.unwrap_or(0.04 * body.extent());
    if !(max_distance.is_finite() && max_distance > 0.0) {
        return Err("max_distance must be a positive number".into());
    }
    if !(0.0..90.0).contains(&opts.cone_deg) {
        return Err("cone must be in 0..90 degrees".into());
    }
    // Test poses only when every mesh is weighted and a skeleton is given.
    let all_weighted = body_weights.is_some() && covers.iter().all(|c| c.weights.is_some());
    let mut poses: Vec<Option<TestPose>> = vec![None];
    if let (true, Some(bw)) = (all_weighted && !bones.is_empty(), body_weights) {
        let body_bvh = Bvh::build(body);
        let garments: Vec<(&[Vec3], Option<&[VertexWeights]>)> = covers
            .iter()
            .map(|c| (c.mesh.positions.as_slice(), c.weights.as_deref()))
            .collect();
        let used = moving_bones(body, &body_bvh, bw, &garments);
        poses.extend(
            garment_test_poses(bones, &used, opts.angle_deg)
                .into_iter()
                .map(Some),
        );
    }
    let eps = 1e-4 * body.extent().max(1e-6);
    let (sin_c, cos_c) = (
        opts.cone_deg.to_radians().sin(),
        opts.cone_deg.to_radians().cos(),
    );
    let mut candidate: Vec<bool> = (0..body.triangles.len())
        .map(|t| body.face_cross(t).length() > 1e-20)
        .collect();
    let mut names = Vec::new();
    for pose in &poses {
        let (pb, combined, two_sided) = match pose {
            None => {
                names.push("rest".to_string());
                let (m, d) = combine(covers.iter().map(|c| (c.mesh.clone(), c.double_sided)));
                (body.clone(), m, d)
            }
            Some(p) => {
                names.push(format!("{} {:+.0}", p.bone, p.angle.to_degrees()));
                let pb = match body_weights {
                    Some(w) => posed(body, w, bones, p)?,
                    None => body.clone(),
                };
                let mut parts = Vec::with_capacity(covers.len());
                for c in covers {
                    let m = match &c.weights {
                        Some(w) => posed(&c.mesh, w, bones, p)?,
                        None => c.mesh.clone(),
                    };
                    parts.push((m, c.double_sided));
                }
                let (m, d) = combine(parts.into_iter());
                (pb, m, d)
            }
        };
        let bvh = Bvh::build(&combined);
        for (t, keep) in candidate.iter_mut().enumerate() {
            if !*keep {
                continue;
            }
            let [a, b, c] = pb.corners(t);
            let cross = pb.face_cross(t);
            if cross.length() <= 1e-20 {
                *keep = false;
                continue;
            }
            let n = unit(cross);
            let (u, v) = tangents(n);
            let centre = (a + b + c) * (1.0 / 3.0);
            let samples = [
                centre,
                a + (centre - a) * 0.2,
                b + (centre - b) * 0.2,
                c + (centre - c) * 0.2,
            ];
            let dirs = [
                n,
                n * cos_c + u * sin_c,
                n * cos_c - u * sin_c,
                n * cos_c + v * sin_c,
                n * cos_c - v * sin_c,
            ];
            let covered = samples.iter().all(|&s| {
                let origin = s + n * eps;
                dirs.iter().all(|&d| {
                    bvh.ray_filtered(origin, d, max_distance, |tri, _| {
                        two_sided[tri] || combined.face_cross(tri).dot(d) > 0.0
                    })
                    .is_some()
                })
            });
            if !covered {
                *keep = false;
            }
        }
    }
    let hidden: Vec<usize> = (0..candidate.len()).filter(|&t| candidate[t]).collect();
    Ok(CullReport {
        hidden,
        face_count: body.triangles.len(),
        poses: names,
        max_distance,
    })
}

fn combine(parts: impl Iterator<Item = (TriMesh, bool)>) -> (TriMesh, Vec<bool>) {
    let mut out = TriMesh::default();
    let mut two_sided = Vec::new();
    for (m, d) in parts {
        let base = out.positions.len();
        out.positions.extend(m.positions);
        out.triangles.extend(
            m.triangles
                .iter()
                .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
        );
        two_sided.extend(std::iter::repeat_n(d, m.triangles.len()));
    }
    (out, two_sided)
}

// ---------------------------------------------------------------------------
// JSON adapters
// ---------------------------------------------------------------------------

fn opt_num(args: &Json, key: &str) -> Result<Option<f64>, String> {
    match args.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Num(n)) if n.is_finite() => Ok(Some(*n)),
        _ => Err(format!("'{key}' must be a finite number")),
    }
}

fn weights_json(w: &[VertexWeights]) -> Json {
    Json::Arr(
        w.iter()
            .map(|vw| {
                Json::Arr(
                    vw.iter()
                        .map(|(n, v)| {
                            Json::Arr(vec![Json::s(n), Json::num(round(f64::from(*v), 6))])
                        })
                        .collect(),
                )
            })
            .collect(),
    )
}

fn required<'a>(args: &'a Json, key: &str) -> Result<&'a Json, String> {
    args.get(key).ok_or_else(|| format!("missing '{key}'"))
}

/// `transfer_weights_surface` tool: `{body, body_weights, cloth, max_normal_angle?, max_distance?, max_influences?}`.
pub fn transfer_weights_surface_json(args: &Json) -> Result<Json, String> {
    let cloth = parse_tri_mesh(required(args, "cloth")?, "cloth")?;
    let mode = args.get("mode").and_then(Json::as_str).unwrap_or("surface");
    let (method, r) = match mode {
        "surface" => ("surface_barycentric", transfer_from_body(args, &cloth)?),
        "strap" => {
            let bones = parse_bones(required(args, "bones")?, "bones")?;
            let chain: Vec<String> = required(args, "bone_chain")?
                .as_arr()
                .ok_or("'bone_chain' must be an array of bone names")?
                .iter()
                .map(|n| {
                    n.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| "'bone_chain' must hold bone names".to_string())
                })
                .collect::<Result<_, _>>()?;
            ("strap", strap_weights(&cloth, &bones, &chain)?)
        }
        other => return Err(format!("'mode' must be surface or strap, not '{other}'")),
    };
    Ok(obj(vec![
        ("method", Json::s(method)),
        ("vertex_count", Json::num(r.weights.len() as f64)),
        ("matched", Json::num(r.matched as f64)),
        ("inner", Json::num(r.inner as f64)),
        ("filled", Json::num(r.filled as f64)),
        ("fallback_count", Json::num(r.fallback.len() as f64)),
        (
            "fallback_sample",
            Json::Arr(
                r.fallback
                    .iter()
                    .take(32)
                    .map(|&v| Json::num(v as f64))
                    .collect(),
            ),
        ),
        (
            "max_distance",
            Json::num(round(f64::from(r.max_distance), 6)),
        ),
        (
            "warnings",
            Json::Arr(r.warnings.iter().map(|w| Json::s(w)).collect()),
        ),
        ("weights", weights_json(&r.weights)),
    ]))
}

fn transfer_from_body(args: &Json, cloth: &TriMesh) -> Result<TransferReport, String> {
    let body = parse_tri_mesh(required(args, "body")?, "body")?;
    let body_weights = parse_weights(required(args, "body_weights")?)?;
    let mut opts = TransferOptions::default();
    if let Some(a) = opt_num(args, "max_normal_angle")? {
        opts.max_normal_angle_deg = a as f32;
    }
    opts.max_distance = opt_num(args, "max_distance")?.map(|d| d as f32);
    if let Some(k) = opt_num(args, "max_influences")? {
        if k.fract() != 0.0 || !(1.0..=32.0).contains(&k) {
            return Err("max_influences must be an integer in 1..32".into());
        }
        opts.max_influences = k as usize;
    }
    transfer_weights_surface(&body, &body_weights, cloth, &opts)
}

fn parse_poses(v: Option<&Json>) -> Result<Option<Vec<TestPose>>, String> {
    let Some(v) = v else {
        return Ok(None);
    };
    let arr = v
        .as_arr()
        .ok_or("'poses' must be an array of {bone, axis:[x,y,z], angle_deg}")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, p) in arr.iter().enumerate() {
        let bone = p
            .get("bone")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("poses[{i}].bone must be a string"))?;
        let axis = crate::surface::parse_point(
            p.get("axis").unwrap_or(&Json::Null),
            &format!("poses[{i}].axis"),
        )?;
        let angle = p
            .get("angle_deg")
            .and_then(Json::as_f64)
            .filter(|a| a.is_finite())
            .ok_or_else(|| format!("poses[{i}].angle_deg must be a number"))?;
        out.push(TestPose {
            bone: bone.to_string(),
            axis,
            angle: (angle as f32).to_radians(),
        });
    }
    Ok(Some(out))
}

fn parse_garments(args: &Json) -> Result<Vec<Garment>, String> {
    if let Some(list) = args.get("garments") {
        let list = list
            .as_arr()
            .ok_or("'garments' must be an array of {name, positions, triangles, weights, over?}")?;
        let mut out = Vec::with_capacity(list.len());
        for (i, g) in list.iter().enumerate() {
            let name = g
                .get("name")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("garments[{i}].name must be a string"))?;
            let mesh = parse_tri_mesh(g, &format!("garments[{i}]"))?;
            let weights = parse_weights(
                g.get("weights")
                    .ok_or_else(|| format!("garments[{i}] needs 'weights'"))?,
            )?;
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
            out.push(Garment {
                name: name.to_string(),
                mesh,
                weights,
                over,
            });
        }
        return Ok(out);
    }
    let cloth = parse_tri_mesh(required(args, "cloth")?, "cloth")?;
    let weights = parse_weights(required(args, "cloth_weights")?)?;
    Ok(vec![Garment {
        name: "cloth".into(),
        mesh: cloth,
        weights,
        over: Vec::new(),
    }])
}

/// Clip poses requested by `glb_path` + `clip` (`max_frames`, `convert`).
fn parse_clip(
    args: &Json,
    body: Option<&TriMesh>,
) -> Result<Option<(Vec<Pose>, ClipInfo)>, String> {
    let path = args.get("glb_path").and_then(Json::as_str);
    let clip = args.get("clip").and_then(Json::as_str);
    let (path, clip) = match (path, clip) {
        (None, None) => return Ok(None),
        (Some(p), Some(c)) => (p, c),
        _ => return Err("'glb_path' and 'clip' go together".into()),
    };
    let max_frames = match opt_num(args, "max_frames")? {
        None => 24,
        Some(f) if f >= 0.0 && f.fract() == 0.0 => f as usize,
        Some(_) => return Err("'max_frames' must be a whole number (0: every key time)".into()),
    };
    let convert = match args.get("convert").and_then(Json::as_str) {
        None | Some("auto") => ClipConvert::Auto,
        Some("y_to_z") => ClipConvert::YToZ,
        Some("none") => ClipConvert::None,
        Some(other) => {
            return Err(format!(
                "'convert' must be auto, y_to_z or none, not '{other}'"
            ))
        }
    };
    let data = std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    clip_poses(&data, clip, max_frames, convert, body).map(Some)
}

/// `clothing_stress` tool.
pub fn clothing_stress_json(args: &Json) -> Result<Json, String> {
    let body = parse_tri_mesh(required(args, "body")?, "body")?;
    let body_weights = parse_weights(required(args, "body_weights")?)?;
    let garments = parse_garments(args)?;
    let clip = parse_clip(args, Some(&body))?;
    let bones = match args.get("bones") {
        Some(b) => parse_bones(b, "bones")?,
        None if clip.is_some() => Vec::new(),
        None => return Err("missing 'bones' (or give 'glb_path' and 'clip')".into()),
    };
    let poses: Option<Vec<Pose>> =
        parse_poses(args.get("poses"))?.map(|p| p.into_iter().map(Pose::Bend).collect());
    let mut opts = StressOptions::default();
    if let Some(a) = opt_num(args, "angle")? {
        opts.angle_deg = a as f32;
    }
    opts.depth_tolerance = opt_num(args, "depth_tolerance")?.map(|d| d as f32);
    if let Some(f) = opt_num(args, "max_fraction")? {
        opts.max_fraction = f;
    }
    let mut warnings = Vec::new();
    let (frames, info) = match clip {
        Some((frames, info)) => {
            let joints: BTreeSet<&str> = info.joints.iter().map(String::as_str).collect();
            let weighted: BTreeSet<String> = std::iter::once(body_weights.as_slice())
                .chain(garments.iter().map(|g| g.weights.as_slice()))
                .flat_map(|w| w.iter().flatten().map(|(n, _)| n.clone()))
                .collect();
            let missing: Vec<&String> = weighted
                .iter()
                .filter(|n| !joints.contains(n.as_str()))
                .collect();
            if weighted.is_empty() {
                return Err("no vertex carries a weight: nothing follows the clip".into());
            }
            if missing.len() == weighted.len() {
                return Err(format!(
                    "no weighted bone is a joint of the GLB skin (weights name e.g. '{}')",
                    weighted.iter().next().map_or("", String::as_str)
                ));
            }
            if !missing.is_empty() {
                let shown: Vec<&str> = missing.iter().take(8).map(|s| s.as_str()).collect();
                warnings.push(format!(
                    "{} weighted bones are not joints of the GLB and stay still in the clip: {}",
                    missing.len(),
                    shown.join(", ")
                ));
            }
            (frames, Some(info))
        }
        None => (Vec::new(), None),
    };
    let poses = match (&poses, bones.is_empty()) {
        (Some(p), _) => Some(p.as_slice()),
        (None, true) => Some(&[][..]),
        (None, false) => None,
    };
    let mut r = clothing_stress_layers(
        &body,
        &body_weights,
        &garments,
        &bones,
        poses,
        &frames,
        &opts,
    )?;
    if let Some(info) = info {
        if info.sampled < info.key_times {
            warnings.push(format!(
                "clip '{}': {} of {} key times sampled (max_frames)",
                info.clip, info.sampled, info.key_times
            ));
        }
        r.clip = Some(obj(vec![
            ("clip", Json::s(&info.clip)),
            ("key_times", Json::num(info.key_times as f64)),
            ("sampled", Json::num(info.sampled as f64)),
            ("inverse_bind", Json::Bool(info.inverse_bind)),
            (
                "convert",
                Json::s(match info.convert {
                    ClipConvert::None => "none",
                    _ => "y_to_z",
                }),
            ),
        ]));
    }
    r.warnings.extend(warnings);
    Ok(r.to_json())
}

/// `cull_hidden_faces` tool.
pub fn cull_hidden_faces_json(args: &Json) -> Result<Json, String> {
    let body = parse_tri_mesh(required(args, "body")?, "body")?;
    let body_weights = match args.get("body_weights") {
        Some(w) => Some(parse_weights(w)?),
        None => None,
    };
    let list = required(args, "covers")?
        .as_arr()
        .ok_or("'covers' must be an array of garments")?;
    let mut covers = Vec::with_capacity(list.len());
    for (i, c) in list.iter().enumerate() {
        let mesh_json = c.get("mesh").unwrap_or(c);
        covers.push(Cover {
            mesh: parse_tri_mesh(mesh_json, &format!("covers[{i}]"))?,
            weights: match c.get("weights") {
                Some(w) => Some(parse_weights(w)?),
                None => None,
            },
            double_sided: c.get("double_sided").and_then(Json::as_bool) == Some(true),
        });
    }
    let bones = match args.get("bones") {
        Some(b) => parse_bones(b, "bones")?,
        None => Vec::new(),
    };
    let mut opts = CullOptions {
        max_distance: opt_num(args, "max_distance")?.map(|d| d as f32),
        ..CullOptions::default()
    };
    if let Some(c) = opt_num(args, "cone")? {
        opts.cone_deg = c as f32;
    }
    if let Some(a) = opt_num(args, "angle")? {
        opts.angle_deg = a as f32;
    }
    let r = hidden_faces(&body, body_weights.as_deref(), &covers, &bones, &opts)?;
    Ok(obj(vec![
        ("face_count", Json::num(r.face_count as f64)),
        ("hidden_count", Json::num(r.hidden.len() as f64)),
        (
            "hidden",
            Json::Arr(r.hidden.iter().map(|&t| Json::num(t as f64)).collect()),
        ),
        (
            "poses",
            Json::Arr(r.poses.iter().map(|p| Json::s(p)).collect()),
        ),
        (
            "max_distance",
            Json::num(round(f64::from(r.max_distance), 6)),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Open-ended tube along +X from x0 to x1 (outward normals).
    fn tube(
        x0: f32,
        x1: f32,
        center_y: f32,
        center_z: f32,
        r: f32,
        rings: usize,
        segs: usize,
    ) -> TriMesh {
        let mut p = Vec::new();
        for i in 0..=rings {
            let x = x0 + (x1 - x0) * i as f32 / rings as f32;
            for j in 0..segs {
                let a = 2.0 * std::f32::consts::PI * j as f32 / segs as f32;
                p.push(Vec3::new(x, center_y + r * a.cos(), center_z + r * a.sin()));
            }
        }
        let id = |i: usize, j: usize| i * segs + (j % segs);
        let mut t = Vec::new();
        for i in 0..rings {
            for j in 0..segs {
                let (a, b, c, d) = (id(i, j), id(i, j + 1), id(i + 1, j), id(i + 1, j + 1));
                t.push([a, b, c]);
                t.push([b, d, c]);
            }
        }
        TriMesh::new(p, t).unwrap()
    }

    /// Closed capped tube (cylinder) along +X.
    fn capped(x0: f32, x1: f32, cy: f32, cz: f32, r: f32, rings: usize, segs: usize) -> TriMesh {
        let mut m = tube(x0, x1, cy, cz, r, rings, segs);
        let c0 = m.positions.len();
        m.positions.push(Vec3::new(x0, cy, cz));
        m.positions.push(Vec3::new(x1, cy, cz));
        let last = rings * segs;
        for j in 0..segs {
            let (a, b) = (j, (j + 1) % segs);
            m.triangles.push([c0, b, a]);
            m.triangles.push([c0 + 1, last + a, last + b]);
        }
        m
    }

    fn arm_bones() -> Vec<MetricBone> {
        vec![
            MetricBone {
                name: "root".into(),
                parent: None,
                head: Vec3::new(-1.0, 0.0, 0.0),
                tail: Vec3::new(0.0, 0.0, 0.0),
            },
            MetricBone {
                name: "upper".into(),
                parent: Some("root".into()),
                head: Vec3::new(0.0, 0.0, 0.0),
                tail: Vec3::new(0.5, 0.0, 0.0),
            },
            MetricBone {
                name: "lower".into(),
                parent: Some("upper".into()),
                head: Vec3::new(0.5, 0.0, 0.0),
                tail: Vec3::new(1.0, 0.0, 0.0),
            },
        ]
    }

    fn arm_weights(m: &TriMesh) -> Vec<VertexWeights> {
        m.positions
            .iter()
            .map(|p| {
                let t = ((p.x - 0.4) / 0.2).clamp(0.0, 1.0);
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
    }

    #[test]
    fn a_sleeve_next_to_the_torso_takes_no_torso_weight() {
        // Arm (tube along X at y=0) and a "torso" slab right below it facing up
        // (+Z normals); the sleeve's lower half faces the torso.
        let mut body = capped(0.0, 1.0, 0.0, 0.0, 0.05, 20, 16);
        let base = body.positions.len();
        let mut bw: Vec<VertexWeights> = arm_weights(&body);
        // Torso: a closed box under the arm, top face at z = -0.06.
        let torso = capped(0.0, 1.0, 0.0, -0.17, 0.1, 10, 16);
        body.positions.extend(torso.positions.iter().copied());
        body.triangles.extend(
            torso
                .triangles
                .iter()
                .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
        );
        bw.extend(
            torso
                .positions
                .iter()
                .map(|_| vec![("torso".to_string(), 1.0f32)]),
        );
        let sleeve = tube(0.1, 0.9, 0.0, 0.0, 0.065, 16, 16);
        let r = transfer_weights_surface(&body, &bw, &sleeve, &TransferOptions::default()).unwrap();
        let torso_in_sleeve = r
            .weights
            .iter()
            .filter(|w| w.iter().any(|(n, v)| n == "torso" && *v > 0.01))
            .count();
        assert_eq!(torso_in_sleeve, 0, "{:?}", r.warnings);
        // The old nearest-vertex transfer bleeds torso weight into the sleeve.
        let old = crate::skin::transfer_weights_nearest(&body.positions, &bw, &sleeve.positions);
        assert!(old.iter().any(|w| w.iter().any(|(n, _)| n == "torso")));
        assert!(r.weights.iter().all(|w| !w.is_empty()));
        assert_eq!(r.matched + r.filled, sleeve.positions.len());
    }

    #[test]
    fn a_strip_hanging_off_the_body_is_filled_smoothly() {
        // Arm along X with eight bones; a flat strip lying on top of it
        // (normal +Z) that runs far out along +Y, past the search radius.
        let body = capped(-1.0, 1.0, 0.0, 0.0, 0.05, 80, 16);
        let eight = |x: f32| -> VertexWeights {
            let s = (x + 1.0) / 2.0 * 7.0;
            let i = (s.floor() as usize).min(6);
            let f = (s - i as f32).clamp(0.0, 1.0);
            vec![(format!("b{i}"), 1.0 - f), (format!("b{}", i + 1), f)]
        };
        let bw: Vec<VertexWeights> = body.positions.iter().map(|p| eight(p.x)).collect();
        let (nx, ny) = (41usize, 30usize);
        let mut strip = TriMesh {
            positions: Vec::new(),
            triangles: Vec::new(),
        };
        for j in 0..ny {
            for i in 0..nx {
                let x = -0.8 + 1.6 * i as f32 / (nx - 1) as f32;
                let y = -0.02 + 0.6 * j as f32 / (ny - 1) as f32;
                strip.positions.push(Vec3::new(x, y, 0.055));
            }
        }
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let a = j * nx + i;
                strip.triangles.push([a, a + 1, a + nx + 1]);
                strip.triangles.push([a, a + nx + 1, a + nx]);
            }
        }
        let r = transfer_weights_surface(&body, &bw, &strip, &TransferOptions::default()).unwrap();
        assert!(r.filled > nx * 10, "filled {}", r.filled);
        assert!(r.warnings.is_empty(), "{:?}", r.warnings);
        for w in &r.weights {
            let total: f32 = w.iter().map(|x| x.1).sum();
            assert!((total - 1.0).abs() < 1e-4, "{w:?}");
            assert!(w.iter().all(|x| (0.0..=1.0).contains(&x.1)), "{w:?}");
        }
        // The far end keeps the bone order along X of the attached edge.
        let dominant = |v: usize| {
            r.weights[v]
                .iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|x| x.0.clone())
                .unwrap_or_default()
        };
        let far = (ny - 1) * nx;
        for i in [5usize, 25, 35] {
            assert_eq!(dominant(far + i), dominant(i), "column {i}");
        }
    }

    #[test]
    fn the_direct_and_iterative_biharmonic_fills_agree() {
        let sheet = tube(0.0, 1.0, 0.0, 0.0, 0.2, 30, 24);
        let neighbors = sheet.neighbors();
        let cot = cotangent_weights(&sheet, &neighbors);
        let mass = lumped_mass(&sheet);
        let n = sheet.positions.len();
        // Fixed: the first ring at 0 and the last at 1.
        let known: Vec<bool> = (0..n).map(|v| v < 24 || v >= n - 24).collect();
        let solve: Vec<usize> = (0..n).filter(|&v| !known[v]).collect();
        let start: Vec<f64> = (0..n)
            .map(|v| if v >= n - 24 { 1.0 } else { 0.0 })
            .collect();
        let mut cg = start.clone();
        assert!(biharmonic_fill(
            &neighbors, &cot, &mass, &known, &solve, &mut cg
        ));
        let f = BandCholesky::factor(&neighbors, &cot, &mass, &solve).unwrap();
        let mut direct = start;
        f.solve_into(&neighbors, &cot, &mass, &solve, &mut direct);
        for v in 0..n {
            assert!(
                (cg[v] - direct[v]).abs() < 1e-5,
                "{v}: {} vs {}",
                cg[v],
                direct[v]
            );
        }
        // Monotone along the tube, from 0 to 1.
        let ring = |i: usize| direct[i * 24];
        assert!((1..30).all(|i| ring(i) >= ring(i - 1) - 1e-9));
    }

    #[test]
    fn a_shrug_sleeve_facing_the_torso_is_not_an_inner_surface() {
        // Torso along X at y = 0 (r 0.1), arms at y = +/-0.2 (r 0.04); one
        // garment mesh with a sleeve on each arm (r 0.05), no torso part.
        let parts = [
            (capped(-1.0, 1.0, 0.0, 0.0, 0.1, 40, 24), "torso"),
            (capped(-1.0, 1.0, 0.2, 0.0, 0.04, 40, 16), "arm.l"),
            (capped(-1.0, 1.0, -0.2, 0.0, 0.04, 40, 16), "arm.r"),
        ];
        let mut body = TriMesh {
            positions: Vec::new(),
            triangles: Vec::new(),
        };
        let mut bw = Vec::new();
        for (m, bone) in &parts {
            let base = body.positions.len();
            body.positions.extend(&m.positions);
            body.triangles.extend(
                m.triangles
                    .iter()
                    .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
            );
            bw.extend(m.positions.iter().map(|_| vec![(bone.to_string(), 1.0f32)]));
        }
        let mut shrug = tube(-0.6, 0.6, 0.2, 0.0, 0.05, 20, 16);
        let right = tube(-0.6, 0.6, -0.2, 0.0, 0.05, 20, 16);
        let base = shrug.positions.len();
        shrug.positions.extend(&right.positions);
        shrug.triangles.extend(
            right
                .triangles
                .iter()
                .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
        );
        let r = transfer_weights_surface(&body, &bw, &shrug, &TransferOptions::default()).unwrap();
        let torso = r
            .weights
            .iter()
            .filter(|w| w.iter().any(|(n, v)| n == "torso" && *v > 0.01))
            .count();
        assert_eq!(torso, 0, "{} sleeve vertices took torso weight", torso);
        assert_eq!(r.inner, 0);
    }

    #[test]
    fn a_strap_blends_its_first_and_last_bone() {
        let bones = arm_bones();
        let strap = tube(0.0, 1.0, 0.0, 0.0, 0.06, 10, 8);
        let chain = vec!["upper".to_string(), "lower".to_string()];
        let r = strap_weights(&strap, &bones, &chain).unwrap();
        for (p, w) in strap.positions.iter().zip(&r.weights) {
            let t = (p.x / 0.5).clamp(0.0, 1.0);
            let get = |n: &str| w.iter().find(|x| x.0 == n).map_or(0.0, |x| x.1);
            assert!((get("lower") - t).abs() < 1e-5 && (get("upper") - (1.0 - t)).abs() < 1e-5);
        }
        assert!(strap_weights(&strap, &bones, &chain[..1]).is_err());
        assert!(strap_weights(&strap, &bones, &["upper".into(), "tail".into()]).is_err());
        assert!(strap_weights(&strap, &bones, &["upper".into(), "upper".into()]).is_err());
    }

    fn all_to(m: &TriMesh, bone: &str) -> Vec<VertexWeights> {
        m.positions
            .iter()
            .map(|_| vec![(bone.to_string(), 1.0f32)])
            .collect()
    }

    fn frame(label: &str, mats: Vec<(&str, Mat4)>) -> Pose {
        Pose::Frame(FramePose {
            label: label.into(),
            matrices: mats.into_iter().map(|(n, m)| (n.to_string(), m)).collect(),
        })
    }

    #[test]
    fn an_edge_cutting_through_with_no_vertex_inside_fails() {
        // A thin "finger" box and one big garment triangle above it; the
        // frame moves the triangle down so its edge slices the finger while
        // all three corners stay outside.
        let finger = capped(-0.1, 0.1, 0.0, 0.0, 0.01, 4, 8);
        let tri = TriMesh {
            positions: vec![
                Vec3::new(0.013, -1.0, 0.503),
                Vec3::new(0.013, 1.0, 0.503),
                Vec3::new(0.013, 0.0, 2.0),
            ],
            triangles: vec![[0, 1, 2]],
        };
        let g = Garment {
            name: "flap".into(),
            mesh: tri.clone(),
            weights: all_to(&tri, "g"),
            over: vec![],
        };
        let down = Mat4::translation(Vec3::new(0.0, 0.0, -0.5));
        let pose = frame("drop", vec![("g", down)]);
        let r = clothing_stress_layers(
            &finger,
            &all_to(&finger, "b"),
            &[g],
            &[],
            Some(&[]),
            &[pose],
            &StressOptions::default(),
        )
        .unwrap();
        let p = &r.poses[0];
        assert_eq!(p.new_inside, 0, "no vertex goes in");
        assert_eq!(p.new_crossings, 1);
        assert!(!r.pass, "{}", r.summary);
    }

    #[test]
    fn a_jacket_under_the_shirt_is_caught_and_bad_layers_are_rejected() {
        let body = capped(-1.0, 1.0, 0.0, 0.0, 0.05, 20, 16);
        let shirt = tube(-0.8, 0.8, 0.0, 0.0, 0.058, 16, 16);
        let jacket = tube(-0.8, 0.8, 0.0, 0.0, 0.068, 16, 16);
        let garments = vec![
            Garment {
                name: "shirt".into(),
                weights: all_to(&shirt, "s"),
                mesh: shirt,
                over: vec![],
            },
            Garment {
                name: "jacket".into(),
                weights: all_to(&jacket, "j"),
                mesh: jacket,
                over: vec!["shirt".into()],
            },
        ];
        let bw = all_to(&body, "b");
        // The shirt swells past the jacket (radius 0.058 -> 0.0754).
        let swell = Mat4::from_rows([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.3, 0.0, 0.0],
            [0.0, 0.0, 1.3, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        let still = frame("still", vec![]);
        let swollen = frame("swollen", vec![("s", swell)]);
        let opts = StressOptions::default();
        let ok =
            clothing_stress_layers(&body, &bw, &garments, &[], Some(&[]), &[still], &opts).unwrap();
        assert!(ok.pass, "{}", ok.summary);
        let bad = clothing_stress_layers(&body, &bw, &garments, &[], Some(&[]), &[swollen], &opts)
            .unwrap();
        assert!(!bad.pass);
        let w = &bad.poses[bad.worst.unwrap()];
        assert_eq!(
            (w.garment.as_str(), w.against.as_str()),
            ("jacket", "shirt")
        );
        assert!(w.fraction > 0.9, "{}", bad.summary);
        assert!(bad.summary.contains("under 'shirt'"), "{}", bad.summary);
        // Unknown layer and a cycle.
        let mut unknown = garments.clone();
        unknown[1].over = vec!["vest".into()];
        assert!(layers_under(&unknown).unwrap_err().contains("vest"));
        let mut cycle = garments.clone();
        cycle[0].over = vec!["jacket".into()];
        assert!(layers_under(&cycle).unwrap_err().contains("cycle"));
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Ibm {
        Given,
        Missing,
    }

    /// GLB with joints root -> lower (at x = 0.5) and a clip turning `lower`
    /// 45 degrees about glTF +Y (the rig's +Z) at t = 1.
    fn one_bend_glb(ibm_kind: Ibm) -> Vec<u8> {
        let with_ibm = ibm_kind == Ibm::Given;
        let (s, c) = (22.5f32.to_radians().sin(), 22.5f32.to_radians().cos());
        let mut bin: Vec<u8> = Vec::new();
        for f in [0.0f32, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, s, 0.0, c] {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let mut ibm = String::new();
        if with_ibm {
            // root at the origin, lower at x = 0.5: inverse binds are translations.
            for t in [0.0f32, -0.5] {
                for f in [
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, t, 0.0, 0.0, 1.0,
                ] {
                    bin.extend_from_slice(&f.to_le_bytes());
                }
            }
            ibm = r#","inverseBindMatrices":2"#.into();
        }
        let ibm_acc = if with_ibm {
            r#",{"bufferView":2,"componentType":5126,"count":2,"type":"MAT4"}"#
        } else {
            ""
        };
        let ibm_view = if with_ibm {
            r#",{"buffer":0,"byteOffset":40,"byteLength":128}"#
        } else {
            ""
        };
        let mut json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],
            "nodes":[{{"name":"root","children":[1]}},{{"name":"lower","translation":[0.5,0,0]}}],
            "skins":[{{"joints":[0,1]{ibm}}}],
            "buffers":[{{"byteLength":{}}}],
            "bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":8}},{{"buffer":0,"byteOffset":8,"byteLength":32}}{ibm_view}],
            "accessors":[{{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}},
                         {{"bufferView":1,"componentType":5126,"count":2,"type":"VEC4"}}{ibm_acc}],
            "animations":[{{"name":"Armature|Bend","samplers":[{{"input":0,"output":1}}],
                            "channels":[{{"sampler":0,"target":{{"node":1,"path":"rotation"}}}}]}}]}}"#,
            bin.len()
        );
        while json.len() % 4 != 0 {
            json.push(' ');
        }
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(json.as_bytes());
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\x00");
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn auto_convert_picks_the_axes_that_put_joints_in_the_body() {
        // Move "lower" off the X axis: glTF (0, 0.5, 0) is rig (0, 0, 0.5).
        let mut glb = one_bend_glb(Ibm::Missing);
        let (from, to) = (br#""translation":[0.5,0,0]"#, br#""translation":[0,0.5,0]"#);
        let at = glb.windows(from.len()).position(|w| w == from).unwrap();
        glb[at..at + to.len()].copy_from_slice(to);
        let boxed = |lo: Vec3, hi: Vec3| TriMesh {
            positions: (0..8)
                .map(|k| {
                    Vec3::new(
                        if k & 1 == 0 { lo.x } else { hi.x },
                        if k & 2 == 0 { lo.y } else { hi.y },
                        if k & 4 == 0 { lo.z } else { hi.z },
                    )
                })
                .collect(),
            triangles: vec![[0, 1, 2]],
        };
        let z_up_body = boxed(Vec3::new(-0.1, -0.1, 0.0), Vec3::new(0.1, 0.1, 0.6));
        let y_up_body = boxed(Vec3::new(-0.1, 0.0, -0.1), Vec3::new(0.1, 0.6, 0.1));
        let pick = |b: &TriMesh| {
            clip_poses(&glb, "Bend", 0, ClipConvert::Auto, Some(b))
                .unwrap()
                .1
                .convert
        };
        assert_eq!(pick(&z_up_body), ClipConvert::YToZ);
        assert_eq!(pick(&y_up_body), ClipConvert::None);
    }

    #[test]
    fn clip_frames_pose_like_the_matching_bend() {
        let bones = arm_bones();
        let pts = TriMesh {
            positions: vec![
                Vec3::new(0.8, 0.1, 0.05),
                Vec3::new(0.3, -0.05, 0.02),
                Vec3::new(0.6, 0.0, -0.04),
            ],
            triangles: vec![[0, 1, 2]],
        };
        let w: Vec<VertexWeights> = vec![
            vec![("lower".into(), 0.7), ("upper".into(), 0.3)],
            vec![("upper".into(), 1.0)],
            vec![("lower".into(), 1.0)],
        ];
        let bend = TestPose {
            bone: "lower".into(),
            axis: Vec3::new(0.0, 0.0, 1.0),
            angle: 45f32.to_radians(),
        };
        let want = pose_mesh(&pts, &w, &bones, &Pose::Bend(bend)).unwrap();
        for kind in [Ibm::Missing, Ibm::Given] {
            let with_ibm = kind == Ibm::Given;
            let glb = one_bend_glb(kind);
            // The GLB's "root" stands for the rig's "upper" (same rest frame here).
            let w_glb: Vec<VertexWeights> = w
                .iter()
                .map(|v| {
                    v.iter()
                        .map(|(n, x)| {
                            (
                                if n == "upper" {
                                    "root".into()
                                } else {
                                    n.clone()
                                },
                                *x,
                            )
                        })
                        .collect()
                })
                .collect();
            let (poses, info) = clip_poses(&glb, "Bend", 0, ClipConvert::YToZ, None).unwrap();
            assert_eq!((info.key_times, info.sampled), (2, 2));
            assert_eq!(info.inverse_bind, with_ibm);
            let got = pose_mesh(&pts, &w_glb, &bones, &poses[1]).unwrap();
            for (a, b) in got.positions.iter().zip(&want.positions) {
                assert!((*a - *b).length() < 1e-5, "{a:?} vs {b:?} (ibm {with_ibm})");
            }
            let rest = pose_mesh(&pts, &w_glb, &bones, &poses[0]).unwrap();
            assert!((rest.positions[0] - pts.positions[0]).length() < 1e-6);
        }
    }

    #[test]
    fn a_one_piece_shirt_sleeve_is_not_an_inner_surface() {
        // Arm over a torso, and one garment mesh: a thin sleeve plus a thin
        // panel around the torso. The sleeve's underside looks down through
        // the panel at the torso; it is outside, not an inner surface.
        let mut body = capped(0.0, 1.0, 0.0, 0.0, 0.05, 20, 16);
        let base = body.positions.len();
        let mut bw: Vec<VertexWeights> = arm_weights(&body);
        let torso = capped(0.0, 1.0, 0.0, -0.17, 0.1, 10, 16);
        body.positions.extend(torso.positions.iter().copied());
        body.triangles.extend(
            torso
                .triangles
                .iter()
                .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
        );
        bw.extend(
            torso
                .positions
                .iter()
                .map(|_| vec![("torso".to_string(), 1.0f32)]),
        );
        let mut shirt = tube(0.1, 0.9, 0.0, 0.0, 0.058, 16, 16);
        let sleeve_len = shirt.positions.len();
        let panel = tube(0.05, 0.95, 0.0, -0.17, 0.104, 10, 16);
        shirt.positions.extend(panel.positions.iter().copied());
        shirt.triangles.extend(
            panel
                .triangles
                .iter()
                .map(|t| [t[0] + sleeve_len, t[1] + sleeve_len, t[2] + sleeve_len]),
        );
        let r = transfer_weights_surface(&body, &bw, &shirt, &TransferOptions::default()).unwrap();
        assert_eq!(r.inner, 0);
        let torso_in_sleeve = r.weights[..sleeve_len]
            .iter()
            .filter(|w| w.iter().any(|(n, v)| n == "torso" && *v > 0.01))
            .count();
        assert_eq!(torso_in_sleeve, 0);
        assert!(r.weights[sleeve_len..]
            .iter()
            .all(|w| w.iter().any(|(n, v)| n == "torso" && *v > 0.5)));
    }

    #[test]
    fn a_thick_sleeve_inner_wall_takes_the_skin_it_covers() {
        // Arm along X with a "torso" right under it, eight bones along the arm.
        let mut body = capped(-1.0, 1.0, 0.0, 0.0, 0.05, 80, 16);
        let eight = |x: f32| -> VertexWeights {
            let s = (x + 1.0) / 2.0 * 7.0;
            let i = (s.floor() as usize).min(6);
            let f = (s - i as f32).clamp(0.0, 1.0);
            vec![(format!("b{i}"), 1.0 - f), (format!("b{}", i + 1), f)]
        };
        let mut bw: Vec<VertexWeights> = body.positions.iter().map(|p| eight(p.x)).collect();
        let base = body.positions.len();
        let torso = capped(-1.0, 1.0, 0.0, -0.17, 0.1, 10, 16);
        body.positions.extend(torso.positions.iter().copied());
        body.triangles.extend(
            torso
                .triangles
                .iter()
                .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
        );
        bw.extend(
            torso
                .positions
                .iter()
                .map(|_| vec![("torso".to_string(), 1.0f32)]),
        );
        // A long thick sleeve: outer wall, inner wall (normals facing in),
        // joined at the hems, plus a flap at one hem too far from the skin.
        let (rings, segs) = (40usize, 16usize);
        let outer = tube(-0.9, 0.9, 0.0, 0.0, 0.065, rings, segs);
        let mut inner = tube(-0.9, 0.9, 0.0, 0.0, 0.058, rings, segs);
        for t in &mut inner.triangles {
            t.swap(1, 2);
        }
        let mut cloth = outer.clone();
        let nb = cloth.positions.len();
        cloth.positions.extend(inner.positions.iter().copied());
        cloth.triangles.extend(
            inner
                .triangles
                .iter()
                .map(|t| [t[0] + nb, t[1] + nb, t[2] + nb]),
        );
        for ring in [0usize, rings] {
            for j in 0..segs {
                let (a, b) = (ring * segs + j, ring * segs + (j + 1) % segs);
                cloth.triangles.push([a, b + nb, b]);
                cloth.triangles.push([a, a + nb, b + nb]);
            }
        }
        let flap = cloth.positions.len();
        for j in 0..segs {
            let a = std::f32::consts::TAU * j as f32 / segs as f32;
            cloth
                .positions
                .push(Vec3::new(0.95, 0.3 * a.cos(), 0.3 * a.sin()));
        }
        for j in 0..segs {
            let (a, b) = (rings * segs + j, rings * segs + (j + 1) % segs);
            cloth.triangles.push([a, flap + j, b]);
            cloth.triangles.push([b, flap + j, flap + (j + 1) % segs]);
        }
        let r = transfer_weights_surface(&body, &bw, &cloth, &TransferOptions::default()).unwrap();
        // Every inner-wall vertex but the hem ring tilted by the flap.
        assert!(r.inner + segs >= nb && r.inner <= nb, "inner {}", r.inner);
        assert!(r.fallback.is_empty());
        assert!(r.filled >= segs, "the far flap is filled ({})", r.filled);
        let weight =
            |w: &VertexWeights, n: &str| w.iter().find(|(b, _)| b == n).map_or(0.0, |x| x.1);
        // Hem rings mix the wall and rim normals; check the rings between them.
        for v in segs..nb - segs {
            let (o, i) = (&r.weights[v], &r.weights[v + nb]);
            assert!(
                weight(i, "torso") < 0.01,
                "inner wall took torso weight: {i:?}"
            );
            for b in (0..8).map(|k| format!("b{k}")) {
                assert!(
                    (weight(o, &b) - weight(i, &b)).abs() < 0.05,
                    "inner {v}: {i:?} vs outer {o:?}"
                );
            }
        }
    }

    #[test]
    fn a_rigid_sleeve_crosses_the_bent_arm_and_a_skinned_one_does_not() {
        let body = capped(-1.0, 1.0, 0.0, 0.0, 0.05, 40, 16);
        let bw = arm_weights(&body);
        let bones = arm_bones();
        let sleeve = tube(0.15, 0.95, 0.0, 0.0, 0.056, 32, 16);
        let good = arm_weights(&sleeve);
        let rigid: Vec<VertexWeights> = sleeve
            .positions
            .iter()
            .map(|_| vec![("upper".to_string(), 1.0f32)])
            .collect();
        let opts = StressOptions::default();
        let ok = clothing_stress(&body, &bw, &sleeve, &good, &bones, None, &opts).unwrap();
        assert!(ok.pass, "{}", ok.summary);
        let poses = garment_test_poses(&bones, &weight_bones(&[&good]), 45.0);
        let bad =
            clothing_stress(&body, &bw, &sleeve, &rigid, &bones, Some(&poses), &opts).unwrap();
        assert!(!bad.pass, "{}", bad.summary);
        let w = &bad.poses[bad.worst.unwrap()];
        assert_eq!(w.bone, "lower");
        assert_eq!(w.body_bone.as_deref(), Some("lower"));
        assert!(bad.summary.contains("'lower'"));
    }

    #[test]
    fn an_open_body_still_reports_crossings() {
        // Drop the caps: the winding number still classifies the inside.
        let body = tube(-1.0, 1.0, 0.0, 0.0, 0.05, 40, 16);
        let bw = arm_weights(&body);
        let sleeve = tube(0.15, 0.95, 0.0, 0.0, 0.056, 32, 16);
        let rigid: Vec<VertexWeights> = sleeve
            .positions
            .iter()
            .map(|_| vec![("upper".to_string(), 1.0f32)])
            .collect();
        let poses = garment_test_poses(&arm_bones(), &weight_bones(&[&arm_weights(&sleeve)]), 45.0);
        let bad = clothing_stress(
            &body,
            &bw,
            &sleeve,
            &rigid,
            &arm_bones(),
            Some(&poses),
            &StressOptions::default(),
        )
        .unwrap();
        assert!(!bad.pass, "{}", bad.summary);
    }

    #[test]
    fn covered_faces_are_hidden_and_exposed_ones_are_kept() {
        let body = capped(-1.0, 1.0, 0.0, 0.0, 0.05, 40, 16);
        let sleeve = capped(0.1, 0.9, 0.0, 0.0, 0.06, 32, 16);
        let rest = hidden_faces(
            &body,
            None,
            &[Cover {
                mesh: sleeve.clone(),
                weights: None,
                double_sided: false,
            }],
            &[],
            &CullOptions::default(),
        )
        .unwrap();
        let mid = |t: usize| {
            let [a, b, c] = body.corners(t);
            (a.x + b.x + c.x) / 3.0
        };
        assert!(!rest.hidden.is_empty());
        assert!(rest.hidden.iter().all(|&t| (0.1..0.9).contains(&mid(t))));
        // Faces at the ends of the arm stay.
        assert!((0..body.triangles.len())
            .filter(|&t| mid(t) < -0.2)
            .all(|t| !rest.hidden.contains(&t)));
        // Inside-out (single-sided, facing the body) the sleeve hides nothing.
        let mut flipped = sleeve.clone();
        for t in &mut flipped.triangles {
            t.swap(1, 2);
        }
        let none = hidden_faces(
            &body,
            None,
            &[Cover {
                mesh: flipped,
                weights: None,
                double_sided: false,
            }],
            &[],
            &CullOptions::default(),
        )
        .unwrap();
        assert!(none.hidden.is_empty());
    }

    #[test]
    fn a_face_exposed_when_the_joint_bends_is_kept() {
        let body = capped(-1.0, 1.0, 0.0, 0.0, 0.05, 40, 16);
        let bw = arm_weights(&body);
        // A rigid cuff on the forearm only up to x=0.55; bending the elbow
        // pulls it away from the upper arm side near the joint.
        let sleeve = capped(0.3, 0.9, 0.0, 0.0, 0.06, 24, 16);
        let rigid: Vec<VertexWeights> = sleeve
            .positions
            .iter()
            .map(|_| vec![("lower".to_string(), 1.0f32)])
            .collect();
        let cover = Cover {
            mesh: sleeve,
            weights: Some(rigid),
            double_sided: false,
        };
        let opts = CullOptions::default();
        let rest = hidden_faces(&body, None, std::slice::from_ref(&cover), &[], &opts).unwrap();
        let posed = hidden_faces(&body, Some(&bw), &[cover], &arm_bones(), &opts).unwrap();
        assert!(posed.poses.len() > 1);
        assert!(posed.hidden.len() < rest.hidden.len());
        assert!(posed.hidden.iter().all(|t| rest.hidden.contains(t)));
    }
}
