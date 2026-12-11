// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Triangle-mesh queries shared by the clothing tools (no ML, std only).
//!
//! - A bounding-volume hierarchy over triangles answers closest-point and
//!   ray queries (optionally filtered per triangle).
//! - The **generalized winding number** decides inside/outside for open,
//!   non-manifold or multi-shell meshes, where ray parity and voxel flood fill
//!   (`skin_metrics::voxelize_solid`) leak. Each triangle contributes its
//!   signed solid angle (Van Oosterom and Strackee, 1983); a far BVH node is
//!   replaced by its area-weighted dipole, the first-order far field of
//!   Barill et al., "Fast Winding Numbers for Soups and Clouds" (SIGGRAPH
//!   2018), re-implemented from the published description.

use crate::mathx::Vec3;
use std::f64::consts::PI;

/// A triangle mesh with validated indices.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TriMesh {
    pub positions: Vec<Vec3>,
    pub triangles: Vec<[usize; 3]>,
}

impl TriMesh {
    pub fn new(positions: Vec<Vec3>, triangles: Vec<[usize; 3]>) -> Result<TriMesh, String> {
        if let Some(i) = triangles
            .iter()
            .position(|t| t.iter().any(|&v| v >= positions.len()))
        {
            return Err(format!("triangles[{i}] has a vertex index out of range"));
        }
        if let Some(i) = positions.iter().position(|p| !p.is_finite()) {
            return Err(format!("positions[{i}] is not finite"));
        }
        Ok(TriMesh {
            positions,
            triangles,
        })
    }

    pub fn corners(&self, t: usize) -> [Vec3; 3] {
        let [a, b, c] = self.triangles[t];
        [self.positions[a], self.positions[b], self.positions[c]]
    }

    /// Unnormalized face normal (length = twice the area).
    pub fn face_cross(&self, t: usize) -> Vec3 {
        let [a, b, c] = self.corners(t);
        (b - a).cross(c - a)
    }

    /// Area-weighted vertex normals (zero for isolated vertices).
    pub fn vertex_normals(&self) -> Vec<Vec3> {
        let mut n = vec![Vec3::new(0.0, 0.0, 0.0); self.positions.len()];
        for (t, tri) in self.triangles.iter().enumerate() {
            let f = self.face_cross(t);
            for &v in tri {
                n[v] = n[v] + f;
            }
        }
        n.into_iter()
            .map(|v| {
                if v.length() > 1e-20 {
                    unit(v)
                } else {
                    Vec3::new(0.0, 0.0, 0.0)
                }
            })
            .collect()
    }

    /// Longest side of the bounding box (0 for an empty mesh).
    pub fn extent(&self) -> f32 {
        let Some(&first) = self.positions.first() else {
            return 0.0;
        };
        let (mut lo, mut hi) = (first, first);
        for &p in &self.positions {
            lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
            hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
        }
        let d = hi - lo;
        d.x.max(d.y).max(d.z)
    }

    /// Edge adjacency (sorted, deduplicated neighbors per vertex).
    pub fn neighbors(&self) -> Vec<Vec<usize>> {
        let mut out = vec![Vec::new(); self.positions.len()];
        for tri in &self.triangles {
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                if a != b {
                    out[a].push(b);
                    out[b].push(a);
                }
            }
        }
        for n in &mut out {
            n.sort_unstable();
            n.dedup();
        }
        out
    }
}

/// `v` scaled to unit length (zero stays zero). Unlike `Vec3::normalized`,
/// this keeps the direction of very short vectors (fine meshes).
pub fn unit(v: Vec3) -> Vec3 {
    let len = v.length();
    if len > 1e-30 && len.is_finite() {
        v * (1.0 / len)
    } else {
        Vec3::new(0.0, 0.0, 0.0)
    }
}

/// Closest point on triangle `abc` to `p` (Ericson, Real-Time Collision
/// Detection, 5.1.5); returns the point and its barycentric weights.
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let denom = va + vb + vc;
    if denom.abs() < 1e-30 {
        // Degenerate (zero-area) triangle: nearest corner.
        let mut best = (a, [1.0, 0.0, 0.0]);
        for (q, bary) in [(b, [0.0, 1.0, 0.0]), (c, [0.0, 0.0, 1.0])] {
            if (q - p).length_squared() < (best.0 - p).length_squared() {
                best = (q, bary);
            }
        }
        return best;
    }
    let v = vb / denom;
    let w = vc / denom;
    (a + ab * v + ac * w, [1.0 - v - w, v, w])
}

/// Ray / triangle intersection (Moller-Trumbore, two-sided); returns `t`.
pub fn ray_triangle(origin: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let e1 = b - a;
    let e2 = c - a;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-14 {
        return None;
    }
    let inv = 1.0 / det;
    let s = origin - a;
    let u = s.dot(p) * inv;
    if !(-1e-7..=1.0 + 1e-7).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = dir.dot(q) * inv;
    if v < -1e-7 || u + v > 1.0 + 1e-7 {
        return None;
    }
    let t = e2.dot(q) * inv;
    (t > 0.0).then_some(t)
}

/// Signed solid angle of triangle `abc` seen from `q` (4*pi inside a closed,
/// outward-oriented shell).
pub fn solid_angle(q: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let w = |v: Vec3| {
        [
            f64::from(v.x - q.x),
            f64::from(v.y - q.y),
            f64::from(v.z - q.z),
        ]
    };
    let (a, b, c) = (w(a), w(b), w(c));
    let len = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let (la, lb, lc) = (len(a), len(b), len(c));
    if la < 1e-15 || lb < 1e-15 || lc < 1e-15 {
        return 0.0;
    }
    let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]);
    let den = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la;
    2.0 * det.atan2(den)
}

#[derive(Debug, Clone, Copy)]
struct Aabb {
    lo: Vec3,
    hi: Vec3,
}

impl Aabb {
    fn empty() -> Aabb {
        Aabb {
            lo: Vec3::new(f32::MAX, f32::MAX, f32::MAX),
            hi: Vec3::new(f32::MIN, f32::MIN, f32::MIN),
        }
    }
    fn overlaps(&self, lo: Vec3, hi: Vec3) -> bool {
        self.lo.x <= hi.x
            && self.hi.x >= lo.x
            && self.lo.y <= hi.y
            && self.hi.y >= lo.y
            && self.lo.z <= hi.z
            && self.hi.z >= lo.z
    }
    fn grow(&mut self, p: Vec3) {
        self.lo = Vec3::new(self.lo.x.min(p.x), self.lo.y.min(p.y), self.lo.z.min(p.z));
        self.hi = Vec3::new(self.hi.x.max(p.x), self.hi.y.max(p.y), self.hi.z.max(p.z));
    }
    fn distance_squared(&self, p: Vec3) -> f32 {
        let d = |v: f32, lo: f32, hi: f32| {
            if v < lo {
                lo - v
            } else if v > hi {
                v - hi
            } else {
                0.0
            }
        };
        let (dx, dy, dz) = (
            d(p.x, self.lo.x, self.hi.x),
            d(p.y, self.lo.y, self.hi.y),
            d(p.z, self.lo.z, self.hi.z),
        );
        dx * dx + dy * dy + dz * dz
    }
    /// Slab test; entry distance when the ray hits the box before `tmax`.
    fn ray_entry(&self, origin: Vec3, inv: Vec3, tmax: f32) -> Option<f32> {
        let mut t0 = 0.0f32;
        let mut t1 = tmax;
        for (o, i, lo, hi) in [
            (origin.x, inv.x, self.lo.x, self.hi.x),
            (origin.y, inv.y, self.lo.y, self.hi.y),
            (origin.z, inv.z, self.lo.z, self.hi.z),
        ] {
            let (mut a, mut b) = ((lo - o) * i, (hi - o) * i);
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            if a.is_nan() || b.is_nan() {
                // Ray parallel to the slab: inside it or not at all.
                if o < lo || o > hi {
                    return None;
                }
                continue;
            }
            t0 = t0.max(a);
            t1 = t1.min(b);
            if t0 > t1 {
                return None;
            }
        }
        Some(t0)
    }
}

#[derive(Debug, Clone)]
struct Node {
    bounds: Aabb,
    /// Leaf: `[start, end)` into `order`; inner: children at `left`, `left + 1`… stored explicitly.
    start: usize,
    end: usize,
    left: usize,
    right: usize,
    leaf: bool,
    /// Area-weighted normal sum (half the cross products) and area centroid.
    dipole: [f64; 3],
    center: Vec3,
    radius: f32,
}

/// A closest-point hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearestHit {
    pub triangle: usize,
    pub point: Vec3,
    pub barycentric: [f32; 3],
    pub distance: f32,
}

/// Bounding-volume hierarchy over the triangles of a mesh.
#[derive(Debug, Clone)]
pub struct Bvh<'a> {
    mesh: &'a TriMesh,
    nodes: Vec<Node>,
    order: Vec<usize>,
}

const LEAF_SIZE: usize = 4;
/// Far-field acceptance: a node farther than `BETA * radius` uses its dipole.
const BETA: f32 = 3.0;

impl<'a> Bvh<'a> {
    pub fn build(mesh: &'a TriMesh) -> Bvh<'a> {
        let centroids: Vec<Vec3> = (0..mesh.triangles.len())
            .map(|t| {
                let [a, b, c] = mesh.corners(t);
                (a + b + c) * (1.0 / 3.0)
            })
            .collect();
        let mut bvh = Bvh {
            mesh,
            nodes: Vec::new(),
            order: (0..mesh.triangles.len()).collect(),
        };
        if !bvh.order.is_empty() {
            bvh.split(0, bvh.order.len(), &centroids);
        }
        bvh
    }

    fn split(&mut self, start: usize, end: usize, centroids: &[Vec3]) -> usize {
        let mut bounds = Aabb::empty();
        let mut dipole = [0.0f64; 3];
        let mut weighted = [0.0f64; 3];
        let mut area_sum = 0.0f64;
        for &t in &self.order[start..end] {
            let corners = self.mesh.corners(t);
            for p in corners {
                bounds.grow(p);
            }
            let f = self.mesh.face_cross(t);
            let area = 0.5 * f64::from(f.length());
            dipole[0] += 0.5 * f64::from(f.x);
            dipole[1] += 0.5 * f64::from(f.y);
            dipole[2] += 0.5 * f64::from(f.z);
            let c = centroids[t];
            weighted[0] += area * f64::from(c.x);
            weighted[1] += area * f64::from(c.y);
            weighted[2] += area * f64::from(c.z);
            area_sum += area;
        }
        let center = if area_sum > 0.0 {
            Vec3::new(
                (weighted[0] / area_sum) as f32,
                (weighted[1] / area_sum) as f32,
                (weighted[2] / area_sum) as f32,
            )
        } else {
            (bounds.lo + bounds.hi) * 0.5
        };
        let mut radius = 0.0f32;
        for &t in &self.order[start..end] {
            for p in self.mesh.corners(t) {
                radius = radius.max((p - center).length());
            }
        }
        let id = self.nodes.len();
        self.nodes.push(Node {
            bounds,
            start,
            end,
            left: 0,
            right: 0,
            leaf: true,
            dipole,
            center,
            radius,
        });
        if end - start <= LEAF_SIZE {
            return id;
        }
        let d = bounds.hi - bounds.lo;
        let axis = if d.x >= d.y && d.x >= d.z {
            0
        } else if d.y >= d.z {
            1
        } else {
            2
        };
        let key = |v: Vec3| match axis {
            0 => v.x,
            1 => v.y,
            _ => v.z,
        };
        self.order[start..end].sort_by(|&a, &b| {
            key(centroids[a])
                .total_cmp(&key(centroids[b]))
                .then(a.cmp(&b))
        });
        let mid = start + (end - start) / 2;
        let left = self.split(start, mid, centroids);
        let right = self.split(mid, end, centroids);
        let node = &mut self.nodes[id];
        node.leaf = false;
        node.left = left;
        node.right = right;
        id
    }

    pub fn mesh(&self) -> &TriMesh {
        self.mesh
    }

    /// Closest point on any triangle accepted by `accept(triangle, barycentric)`,
    /// within `max_distance`.
    pub fn nearest_filtered<F>(&self, p: Vec3, max_distance: f32, accept: F) -> Option<NearestHit>
    where
        F: Fn(usize, [f32; 3]) -> bool,
    {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best: Option<NearestHit> = None;
        let mut best_d2 = max_distance * max_distance;
        let mut stack = vec![0usize];
        while let Some(id) = stack.pop() {
            let node = &self.nodes[id];
            if node.bounds.distance_squared(p) > best_d2 {
                continue;
            }
            if node.leaf {
                for &t in &self.order[node.start..node.end] {
                    let [a, b, c] = self.mesh.corners(t);
                    let (q, bary) = closest_point_on_triangle(p, a, b, c);
                    let d2 = (q - p).length_squared();
                    let better =
                        d2 < best_d2 || (d2 == best_d2 && best.is_some_and(|h| t < h.triangle));
                    if better && accept(t, bary) {
                        best_d2 = d2;
                        best = Some(NearestHit {
                            triangle: t,
                            point: q,
                            barycentric: bary,
                            distance: d2.sqrt(),
                        });
                    }
                }
            } else {
                let (l, r) = (node.left, node.right);
                let (dl, dr) = (
                    self.nodes[l].bounds.distance_squared(p),
                    self.nodes[r].bounds.distance_squared(p),
                );
                // Visit the nearer child first (pushed last).
                if dl <= dr {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
        best
    }

    pub fn nearest(&self, p: Vec3) -> Option<NearestHit> {
        self.nearest_filtered(p, f32::MAX.sqrt(), |_, _| true)
    }

    /// First triangle accepted by `accept(triangle, t)` along the ray, before `tmax`.
    pub fn ray_filtered<F>(
        &self,
        origin: Vec3,
        dir: Vec3,
        tmax: f32,
        accept: F,
    ) -> Option<(usize, f32)>
    where
        F: Fn(usize, f32) -> bool,
    {
        if self.nodes.is_empty() {
            return None;
        }
        let inv = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
        let mut best: Option<(usize, f32)> = None;
        let mut limit = tmax;
        let mut stack = vec![0usize];
        while let Some(id) = stack.pop() {
            let node = &self.nodes[id];
            if node.bounds.ray_entry(origin, inv, limit).is_none() {
                continue;
            }
            if node.leaf {
                for &tri in &self.order[node.start..node.end] {
                    let [a, b, c] = self.mesh.corners(tri);
                    if let Some(t) = ray_triangle(origin, dir, a, b, c) {
                        if t <= limit && accept(tri, t) {
                            limit = t;
                            best = Some((tri, t));
                        }
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
        best
    }

    /// Generalized winding number at `q` (about 1 inside, 0 outside).
    pub fn winding_number(&self, q: Vec3) -> f64 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        let mut total = 0.0f64;
        let mut stack = vec![0usize];
        while let Some(id) = stack.pop() {
            let node = &self.nodes[id];
            let r = node.center - q;
            let dist = r.length();
            if !node.leaf && dist > BETA * node.radius {
                let d3 = f64::from(dist).powi(3);
                total += (f64::from(r.x) * node.dipole[0]
                    + f64::from(r.y) * node.dipole[1]
                    + f64::from(r.z) * node.dipole[2])
                    / d3;
                continue;
            }
            if node.leaf {
                for &t in &self.order[node.start..node.end] {
                    let [a, b, c] = self.mesh.corners(t);
                    total += solid_angle(q, a, b, c);
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
        total / (4.0 * PI)
    }

    pub fn contains(&self, q: Vec3) -> bool {
        self.winding_number(q) > 0.5
    }

    /// Visit every triangle whose bounding box overlaps the box `[lo, hi]`.
    pub fn overlapping<F>(&self, lo: Vec3, hi: Vec3, mut visit: F)
    where
        F: FnMut(usize),
    {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = vec![0usize];
        while let Some(id) = stack.pop() {
            let node = &self.nodes[id];
            if !node.bounds.overlaps(lo, hi) {
                continue;
            }
            if node.leaf {
                for &tri in &self.order[node.start..node.end] {
                    let mut b = Aabb::empty();
                    for c in self.mesh.corners(tri) {
                        b.grow(c);
                    }
                    if b.overlaps(lo, hi) {
                        visit(tri);
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
    }

    /// Pairs `(triangle of other, triangle of this mesh)` that cross (see
    /// [`triangles_cross`]), sorted.
    pub fn crossings(&self, other: &TriMesh) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for t in 0..other.triangles.len() {
            let tri = other.corners(t);
            let mut b = Aabb::empty();
            for c in tri {
                b.grow(c);
            }
            self.overlapping(b.lo, b.hi, |u| {
                if triangles_cross(tri, self.mesh.corners(u)) {
                    out.push((t, u));
                }
            });
        }
        out.sort_unstable();
        out
    }
}

fn to64(v: Vec3) -> [f64; 3] {
    [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
}

fn sub64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The segment `p`-`q` passes strictly through the interior of triangle
/// `abc`: its ends lie strictly on opposite sides of the plane and the
/// crossing point strictly inside the triangle. Touching does not count.
fn segment_crosses(p: [f64; 3], q: [f64; 3], tri: [[f64; 3]; 3]) -> bool {
    let [a, b, c] = tri;
    let n = cross64(sub64(b, a), sub64(c, a));
    let nn = dot64(n, n).sqrt();
    if nn <= 0.0 {
        return false;
    }
    let scale = dot64(sub64(b, a), sub64(b, a))
        .max(dot64(sub64(c, a), sub64(c, a)))
        .max(dot64(sub64(q, p), sub64(q, p)))
        .sqrt();
    let eps = 1e-9 * scale * nn;
    let (dp, dq) = (dot64(n, sub64(p, a)), dot64(n, sub64(q, a)));
    if !((dp > eps && dq < -eps) || (dp < -eps && dq > eps)) {
        return false;
    }
    let t = dp / (dp - dq);
    let x = [
        p[0] + (q[0] - p[0]) * t,
        p[1] + (q[1] - p[1]) * t,
        p[2] + (q[2] - p[2]) * t,
    ];
    // Strictly inside: each edge sees x on the inner side, with a margin.
    let margin = 1e-9 * scale * nn;
    [(a, b), (b, c), (c, a)]
        .iter()
        .all(|&(u, v)| dot64(cross64(sub64(v, u), sub64(x, u)), n) > margin)
}

/// Two triangles cross when an edge of one passes strictly through the other
/// (non-coplanar intersection with a segment of positive length). Shared
/// points, touching and coplanar overlap do not count.
pub fn triangles_cross(a: [Vec3; 3], b: [Vec3; 3]) -> bool {
    let a = a.map(to64);
    let b = b.map(to64);
    (0..3).any(|k| segment_crosses(a[k], a[(k + 1) % 3], b))
        || (0..3).any(|k| segment_crosses(b[k], b[(k + 1) % 3], a))
}

/// Exact generalized winding number by summing every triangle (reference).
pub fn winding_number_exact(mesh: &TriMesh, q: Vec3) -> f64 {
    (0..mesh.triangles.len())
        .map(|t| {
            let [a, b, c] = mesh.corners(t);
            solid_angle(q, a, b, c)
        })
        .sum::<f64>()
        / (4.0 * PI)
}

/// Parse a `{positions, triangles}` (or `{vertices, triangles}`) JSON mesh.
pub fn parse_tri_mesh(v: &crate::json::Json, label: &str) -> Result<TriMesh, String> {
    use crate::json::Json;
    let positions_json = v
        .get("positions")
        .or_else(|| v.get("vertices"))
        .and_then(Json::as_arr)
        .ok_or_else(|| format!("{label}.positions must be an array of [x,y,z]"))?;
    let mut positions = Vec::with_capacity(positions_json.len());
    for (i, p) in positions_json.iter().enumerate() {
        positions.push(parse_point(p, &format!("{label}.positions[{i}]"))?);
    }
    let tris = v
        .get("triangles")
        .and_then(Json::as_arr)
        .ok_or_else(|| format!("{label}.triangles must be an array of [a,b,c]"))?;
    let mut triangles = Vec::with_capacity(tris.len());
    for (i, t) in tris.iter().enumerate() {
        let a = t
            .as_arr()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| format!("{label}.triangles[{i}] must have 3 indices"))?;
        let mut idx = [0usize; 3];
        for (j, x) in a.iter().enumerate() {
            let n = x.as_f64().unwrap_or(-1.0);
            if !(n.fract() == 0.0 && n >= 0.0 && n < positions.len() as f64) {
                return Err(format!(
                    "{label}.triangles[{i}][{j}] must be a vertex index in range"
                ));
            }
            idx[j] = n as usize;
        }
        triangles.push(idx);
    }
    TriMesh::new(positions, triangles)
}

/// Parse a finite `[x, y, z]`.
pub fn parse_point(v: &crate::json::Json, label: &str) -> Result<Vec3, String> {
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

/// JSON adapter for the `inside-mesh` tool: winding numbers of query points.
pub fn inside_mesh_json(args: &crate::json::Json) -> Result<crate::json::Json, String> {
    use crate::json::Json;
    let mesh = parse_tri_mesh(args.get("mesh").ok_or("missing 'mesh'")?, "mesh")?;
    let pts = args
        .get("points")
        .and_then(Json::as_arr)
        .ok_or("'points' must be an array of [x,y,z]")?;
    let points = pts
        .iter()
        .enumerate()
        .map(|(i, p)| parse_point(p, &format!("points[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    let bvh = Bvh::build(&mesh);
    let winding: Vec<f64> = points.iter().map(|&p| bvh.winding_number(p)).collect();
    let inside = winding.iter().filter(|&&w| w > 0.5).count();
    let boundary_edges = open_edge_count(&mesh);
    Ok(Json::obj(vec![
        ("point_count".into(), Json::num(points.len() as f64)),
        ("inside_count".into(), Json::num(inside as f64)),
        (
            "inside".into(),
            Json::Arr(winding.iter().map(|&w| Json::Bool(w > 0.5)).collect()),
        ),
        (
            "winding".into(),
            Json::Arr(
                winding
                    .iter()
                    .map(|&w| Json::num((w * 1e4).round() / 1e4))
                    .collect(),
            ),
        ),
        ("mesh_open_edges".into(), Json::num(boundary_edges as f64)),
    ]))
}

/// Edges used by exactly one triangle (0 for a closed mesh).
pub fn open_edge_count(mesh: &TriMesh) -> usize {
    let mut count: std::collections::HashMap<[usize; 2], u32> = std::collections::HashMap::new();
    for tri in &mesh.triangles {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            if a != b {
                *count.entry([a.min(b), a.max(b)]).or_insert(0) += 1;
            }
        }
    }
    count.values().filter(|&&c| c == 1).count()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn crossing_triangles_are_found_and_touching_ones_are_not() {
        let t = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        // An edge piercing the middle.
        let pierce = [
            Vec3::new(0.2, 0.2, -1.0),
            Vec3::new(0.2, 0.2, 1.0),
            Vec3::new(2.0, 2.0, 0.5),
        ];
        assert!(triangles_cross(t, pierce));
        assert!(triangles_cross(pierce, t));
        // Resting on the plane (a corner touches), and coplanar overlap.
        let touch = [
            Vec3::new(0.2, 0.2, 0.0),
            Vec3::new(0.2, 0.2, 1.0),
            Vec3::new(0.5, 0.1, 1.0),
        ];
        assert!(!triangles_cross(t, touch));
        let flat = [
            Vec3::new(0.1, 0.1, 0.0),
            Vec3::new(2.0, 0.1, 0.0),
            Vec3::new(0.1, 2.0, 0.0),
        ];
        assert!(!triangles_cross(t, flat));
        let far = pierce.map(|v| v + Vec3::new(5.0, 0.0, 0.0));
        assert!(!triangles_cross(t, far));
    }

    #[test]
    fn bvh_crossings_match_brute_force() {
        let a = sphere(Vec3::new(0.0, 0.0, 0.0), 1.0, 12, 18);
        let b = sphere(Vec3::new(0.7, 0.1, 0.05), 0.6, 9, 13);
        let bvh = Bvh::build(&a);
        let fast = bvh.crossings(&b);
        let mut brute = Vec::new();
        for t in 0..b.triangles.len() {
            for u in 0..a.triangles.len() {
                if triangles_cross(b.corners(t), a.corners(u)) {
                    brute.push((t, u));
                }
            }
        }
        assert!(!brute.is_empty());
        assert_eq!(fast, brute);
    }

    /// UV sphere with outward triangles.
    pub(crate) fn sphere(center: Vec3, r: f32, rings: usize, segs: usize) -> TriMesh {
        let mut p = vec![center + Vec3::new(0.0, 0.0, r)];
        for i in 1..rings {
            let th = std::f32::consts::PI * i as f32 / rings as f32;
            for j in 0..segs {
                let ph = 2.0 * std::f32::consts::PI * j as f32 / segs as f32;
                p.push(
                    center
                        + Vec3::new(
                            r * th.sin() * ph.cos(),
                            r * th.sin() * ph.sin(),
                            r * th.cos(),
                        ),
                );
            }
        }
        p.push(center + Vec3::new(0.0, 0.0, -r));
        let bottom = p.len() - 1;
        let ring = |i: usize, j: usize| 1 + (i - 1) * segs + (j % segs);
        let mut t = Vec::new();
        for j in 0..segs {
            t.push([0, ring(1, j), ring(1, j + 1)]);
            t.push([bottom, ring(rings - 1, j + 1), ring(rings - 1, j)]);
        }
        for i in 1..rings - 1 {
            for j in 0..segs {
                let (a, b, c, d) = (
                    ring(i, j),
                    ring(i, j + 1),
                    ring(i + 1, j),
                    ring(i + 1, j + 1),
                );
                t.push([a, c, b]);
                t.push([b, c, d]);
            }
        }
        TriMesh::new(p, t).unwrap()
    }

    #[test]
    fn tiny_triangles_keep_their_normals() {
        // Sub-millimetre faces: Vec3::normalized would zero these.
        let m = TriMesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1e-4, 0.0, 0.0),
                Vec3::new(0.0, 1e-4, 0.0),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();
        for n in m.vertex_normals() {
            assert!((n.z - 1.0).abs() < 1e-5, "{n:?}");
        }
        assert!((unit(m.face_cross(0)).length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn winding_is_one_inside_a_closed_sphere_and_zero_outside() {
        let s = sphere(Vec3::new(0.0, 0.0, 0.0), 1.0, 24, 32);
        let bvh = Bvh::build(&s);
        assert!((bvh.winding_number(Vec3::new(0.1, 0.2, 0.3)) - 1.0).abs() < 1e-2);
        assert!(bvh.winding_number(Vec3::new(1.5, 0.0, 0.0)).abs() < 1e-2);
        assert_eq!(open_edge_count(&s), 0);
    }

    #[test]
    fn far_field_matches_the_exact_sum() {
        let s = sphere(Vec3::new(0.0, 0.0, 0.0), 1.0, 24, 32);
        let bvh = Bvh::build(&s);
        let mut worst = 0.0f64;
        for i in 0..200 {
            let f = i as f32;
            let q = Vec3::new(
                (f * 0.37).sin() * 1.6,
                (f * 0.71).cos() * 1.6,
                (f * 0.13).sin() * 1.6,
            );
            worst = worst.max((bvh.winding_number(q) - winding_number_exact(&s, q)).abs());
        }
        assert!(worst < 0.01, "far-field error {worst}");
    }

    #[test]
    fn an_open_hemisphere_still_separates_inside_from_outside() {
        // Drop the bottom cap: winding is about 0.5 on the open side, but
        // points well inside the dome stay above 0.5 and points outside below.
        let s = sphere(Vec3::new(0.0, 0.0, 0.0), 1.0, 24, 32);
        let keep: Vec<[usize; 3]> = s
            .triangles
            .iter()
            .copied()
            .filter(|t| t.iter().all(|&v| s.positions[v].z > -0.75))
            .collect();
        let open = TriMesh::new(s.positions.clone(), keep).unwrap();
        assert!(open_edge_count(&open) > 0);
        let bvh = Bvh::build(&open);
        assert!(bvh.contains(Vec3::new(0.0, 0.0, 0.3)));
        assert!(!bvh.contains(Vec3::new(0.0, 0.0, 1.4)));
        assert!(!bvh.contains(Vec3::new(1.3, 0.0, 0.0)));
    }

    #[test]
    fn nearest_and_ray_agree_with_brute_force() {
        let s = sphere(Vec3::new(0.2, -0.1, 0.4), 0.7, 12, 16);
        let bvh = Bvh::build(&s);
        for i in 0..50 {
            let f = i as f32;
            let q = Vec3::new((f * 0.9).sin(), (f * 0.4).cos(), (f * 0.3).sin());
            let hit = bvh.nearest(q).unwrap();
            let brute = (0..s.triangles.len())
                .map(|t| {
                    let [a, b, c] = s.corners(t);
                    (closest_point_on_triangle(q, a, b, c).0 - q).length()
                })
                .fold(f32::MAX, f32::min);
            assert!((hit.distance - brute).abs() < 1e-5);
        }
        let (_, t) = bvh
            .ray_filtered(
                Vec3::new(0.2, -0.1, 0.4),
                Vec3::new(1.0, 0.0, 0.0),
                10.0,
                |_, _| true,
            )
            .unwrap();
        assert!((t - 0.7).abs() < 0.02);
        assert!(bvh
            .ray_filtered(
                Vec3::new(5.0, 5.0, 5.0),
                Vec3::new(1.0, 0.0, 0.0),
                10.0,
                |_, _| true
            )
            .is_none());
    }
}
