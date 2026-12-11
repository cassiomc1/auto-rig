# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Clothing on a skinned body: Fit Clothing Weights and Hide Body Under Clothes.

Python mirror of `src/clothing.rs` (the Rust crate is the reference; tests/test_blender_host.py checks that the two
agree; keep the numbers here in step with it). The host does not call the binary.

* `fit_clothing_weights(body, garments)`: each garment vertex takes the barycentric blend of the body triangle under
  its closest point, accepted only when the body normal is within 30 degrees of the garment normal (a sleeve does not
  pull torso weight). The inside of a thick garment (its normal ray meets the body first, then the garment again)
  is tested with its normal flipped, so it takes the skin it covers. Vertices with no accepted donor (loose hems)
  are filled by a cotangent biharmonic solve over the garment surface; a garment part with no donor at all takes the closest body point.
  `strap_chain=[first, ..., last]` (belts, straps) instead blends the first and last bone by position along the
  segment between their heads.
* `hide_body_under_clothes(body, garments)`: a body face is hidden only when rays from its centre and three
  near-corner samples, in a cone around its normal, all hit a garment within 4% of the body size, at rest and with
  each joint that moves the garments bent +/-45 degrees. The faces go into a vertex group masked by a Mask modifier
  (nothing is deleted). Rays are samples, not a proof of visibility.
"""
from __future__ import annotations

import heapq
import math

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

NORMAL_ANGLE_DEG = 30.0
SEARCH_FRACTION = 0.05
MAX_INFLUENCES = 4
FILL_TOLERANCE = 1e-8
CULL_FRACTION = 0.04
CONE_DEG = 35.0
POSE_ANGLE_DEG = 45.0
HIDDEN_GROUP = "ARPC_HiddenUnderClothes"
MASK_NAME = "ARPC Hide Under Clothes"


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def world_mesh(obj, depsgraph=None):
    """World-space vertices and triangles (the evaluated, posed mesh when `depsgraph` is given)."""
    src = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
    me = src.to_mesh()
    try:
        me.calc_loop_triangles()
        mw = obj.matrix_world
        verts = [mw @ v.co for v in me.vertices]
        tris = [tuple(lt.vertices) for lt in me.loop_triangles]
    finally:
        src.to_mesh_clear()
    return verts, tris


def _unit(v):
    n = v.length
    return v / n if n > 1e-30 else Vector((0.0, 0.0, 0.0))


def face_cross(verts, tri):
    a, b, c = (verts[i] for i in tri)
    return (b - a).cross(c - a)


def vertex_normals(verts, tris):
    """Area-weighted vertex normals (as `TriMesh::vertex_normals`)."""
    acc = [Vector((0.0, 0.0, 0.0)) for _ in verts]
    for t in tris:
        f = face_cross(verts, t)
        for i in t:
            acc[i] += f
    return [_unit(v) for v in acc]


def extent(verts):
    if not verts:
        return 0.0
    lo = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
    hi = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
    d = hi - lo
    return max(d.x, d.y, d.z)


def barycentric(p, a, b, c):
    """Barycentric weights of `p` (on the triangle) in `abc`."""
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
    d20, d21 = v2.dot(v0), v2.dot(v1)
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-30:
        return (1.0, 0.0, 0.0)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return (1.0 - v - w, v, w)


def neighbors(n, tris):
    out = [set() for _ in range(n)]
    for t in tris:
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            if a != b:
                out[a].add(b)
                out[b].add(a)
    return [sorted(s) for s in out]


def components(nbrs):
    seen = [False] * len(nbrs)
    out = []
    for start in range(len(nbrs)):
        if seen[start]:
            continue
        seen[start] = True
        comp = [start]
        i = 0
        while i < len(comp):
            for n in nbrs[comp[i]]:
                if not seen[n]:
                    seen[n] = True
                    comp.append(n)
            i += 1
        out.append(sorted(comp))
    return out


def cotangent_weights(verts, tris, nbrs):
    acc = {}
    for t in tris:
        for k in range(3):
            i, j, o = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            if i == j or i == o or j == o:
                continue
            u, v = verts[i] - verts[o], verts[j] - verts[o]
            cross = u.cross(v).length
            cot = u.dot(v) / cross if cross > 1e-20 else 0.0
            key = (min(i, j), max(i, j))
            acc[key] = acc.get(key, 0.0) + 0.5 * cot
    return [[max(acc.get((min(i, j), max(i, j)), 0.0), 1e-3) for j in ns] for i, ns in enumerate(nbrs)]


def limit_continuous(weights, k):
    """`skin::limit_total_continuous`: subtract the (k+1)-th weight from the top k, then normalize."""
    merged = {}
    order = []
    for name, value in weights:
        if not (value > 0.0 and math.isfinite(value)):
            continue
        if name not in merged:
            order.append(name)
            merged[name] = 0.0
        merged[name] += value
    ranked = sorted(((n, merged[n]) for n in order), key=lambda kv: -kv[1])
    k = max(1, k)
    if len(ranked) > k:
        cutoff = ranked[k][1]
        kept = [(n, v - cutoff) for n, v in ranked[:k] if v - cutoff > 1e-6]
        if not kept:
            kept = [(ranked[0][0], 1.0)]
    else:
        kept = ranked
    total = sum(v for _, v in kept)
    return [(n, v / total) for n, v in kept] if total > 0 else []


# ---------------------------------------------------------------------------
# weight transfer
# ---------------------------------------------------------------------------

def _normalized(ws):
    ws = [(n, v) for n, v in ws if v > 0.0 and math.isfinite(v)]
    total = sum(v for _, v in ws)
    return [(n, v / total) for n, v in ws] if total > 0 else []


def blend(tris, weights, tri, bary):
    out = {}
    for k, v in enumerate(tris[tri]):
        for name, value in _normalized(weights[v]):
            out[name] = out.get(name, 0.0) + bary[k] * value
    return out


class _Body:
    def __init__(self, verts, tris, weights):
        self.verts, self.tris, self.weights = verts, tris, weights
        self.normals = vertex_normals(verts, tris)
        self.bvh = BVHTree.FromPolygons(verts, tris, all_triangles=True)

    def normal_at(self, tri, bary):
        a, b, c = self.tris[tri]
        n = self.normals[a] * bary[0] + self.normals[b] * bary[1] + self.normals[c] * bary[2]
        return _unit(n) if n.length > 1e-12 else _unit(face_cross(self.verts, self.tris[tri]))

    def bary(self, loc, tri):
        a, b, c = (self.verts[i] for i in self.tris[tri])
        return barycentric(loc, a, b, c)

    def nearest(self, p, max_distance=None, normal=None, min_cos=None):
        """Closest accepted point: (tri, bary, distance) or None."""
        loc, _n, tri, dist = self.bvh.find_nearest(p) if max_distance is None else self.bvh.find_nearest(p, max_distance)
        if tri is None:
            return None
        bary = self.bary(loc, tri)
        if normal is None or self.normal_at(tri, bary).dot(normal) >= min_cos:
            return tri, bary, dist
        return self._nearest_gated(p, max_distance, normal, min_cos)

    def _direction_groups(self, min_cos):
        """Six BVHs, one per axis direction (+/-X, +/-Y, +/-Z). Group k holds every triangle whose normals could
        pass the gate for a garment normal whose largest component is along axis k: the interpolated normal stays
        in the cone of the triangle's vertex normals, and such a garment normal is within 54.74 degrees of the
        axis, so the cone must come within 54.74 + gate degrees of it. Opposite-facing skin is never searched."""
        import numpy as np

        if getattr(self, "_groups_cos", None) == min_cos:
            return self._groups
        if not hasattr(self, "_np_tris"):
            self._np_tris = np.array(self.tris, dtype=np.int64)
            self._np_verts = np.array([tuple(v) for v in self.verts], dtype=np.float64)
            self._np_normals = np.array([tuple(v) for v in self.normals], dtype=np.float64)
        corner = self._np_normals[self._np_tris]                      # (T, 3, 3)
        mean = corner.sum(axis=1)
        mlen = np.linalg.norm(mean, axis=1)
        mean = mean / np.maximum(mlen, 1e-300)[:, None]
        cosines = np.clip(np.einsum("tkj,tj->tk", corner, mean), -1.0, 1.0)
        half = np.degrees(np.arccos(cosines.min(axis=1)))
        wide = (mlen < 1e-9) | (half >= 89.0) | (np.linalg.norm(corner, axis=2).min(axis=1) < 0.5)
        reach = math.degrees(math.acos(1.0 / math.sqrt(3.0))) + math.degrees(math.acos(min(max(min_cos, -1.0), 1.0)))
        groups = []
        for k in range(6):
            axis = np.zeros(3)
            axis[k // 2] = 1.0 if k % 2 == 0 else -1.0
            angle = np.degrees(np.arccos(np.clip(mean @ axis, -1.0, 1.0)))
            ids = np.nonzero(wide | (angle - half <= reach + 0.5))[0]
            tris = [self.tris[i] for i in ids]
            groups.append((BVHTree.FromPolygons(self.verts, tris, all_triangles=True) if tris else None, ids))
        self._groups, self._groups_cos = groups, min_cos
        return groups

    def _nearest_gated(self, p, max_distance, normal, min_cos):
        """Closest triangle in range whose interpolated normal passes the gate (ties: lowest index), in NumPy."""
        import numpy as np

        g = (abs(normal.x), abs(normal.y), abs(normal.z))
        axis = max(range(3), key=lambda k: g[k])
        group_bvh, ids = self._direction_groups(min_cos)[2 * axis + (0 if normal[axis] >= 0.0 else 1)]
        if group_bvh is None:
            return None
        flat = [x for loc, _n, t, d in group_bvh.find_nearest_range(p, max_distance) if t is not None
                for x in (loc[0], loc[1], loc[2], t, d)]
        if not flat:
            return None
        rows = np.array(flat, dtype=np.float64).reshape(-1, 5)
        loc, tri, dist = rows[:, :3], ids[rows[:, 3].astype(np.int64)], rows[:, 4]
        idx = self._np_tris[tri]
        a, b, c = (self._np_verts[idx[:, k]] for k in range(3))
        v0, v1, v2 = b - a, c - a, loc - a
        d00 = np.einsum("ij,ij->i", v0, v0)
        d01 = np.einsum("ij,ij->i", v0, v1)
        d11 = np.einsum("ij,ij->i", v1, v1)
        d20 = np.einsum("ij,ij->i", v2, v0)
        d21 = np.einsum("ij,ij->i", v2, v1)
        den = d00 * d11 - d01 * d01
        flat = np.abs(den) < 1e-30
        safe = np.where(flat, 1.0, den)
        bv = np.where(flat, 0.0, (d11 * d20 - d01 * d21) / safe)
        bw = np.where(flat, 0.0, (d00 * d21 - d01 * d20) / safe)
        bu = 1.0 - bv - bw
        nrm = (self._np_normals[idx[:, 0]] * bu[:, None] + self._np_normals[idx[:, 1]] * bv[:, None]
               + self._np_normals[idx[:, 2]] * bw[:, None])
        length = np.linalg.norm(nrm, axis=1)
        face = np.cross(v0, v1)
        flen = np.linalg.norm(face, axis=1)
        use_face = length <= 1e-12
        nrm = np.where(use_face[:, None], face, nrm)
        length = np.where(use_face, flen, length)
        unit = np.where((length > 1e-30)[:, None], nrm / np.maximum(length, 1e-300)[:, None], 0.0)
        ok = unit @ np.array(tuple(normal)) >= min_cos
        if not ok.any():
            return None
        cand = np.nonzero(ok)[0]
        best = cand[np.lexsort((tri[cand], dist[cand]))[0]]
        return int(tri[best]), (float(bu[best]), float(bv[best]), float(bw[best])), float(dist[best])


def _is_inner_surface(body_bvh, cloth_bvh, p, n, max_distance, reach, eps):
    """Along the normal the body comes first (within `max_distance`, no garment in between), then the garment
    itself, like the far side of a sleeve (as `is_inner_surface`)."""
    origin = p + n * eps
    _loc, _n, tri, t_body = body_bvh.ray_cast(origin, n, max_distance)
    if tri is None:
        return False
    # the body hit must be the skin this vertex sits on, not another part across a gap
    near = body_bvh.find_nearest(p)[3]
    if near is not None and t_body > 2.0 * near + 2.0 * eps:
        return False
    _loc, _n, tri, t_cloth = cloth_bvh.ray_cast(origin, n, reach)
    return tri is not None and t_cloth > t_body


def lumped_mass(verts, tris):
    """Barycentric vertex areas, floored so no vertex has zero mass (as in Rust)."""
    m = [0.0] * len(verts)
    for t in tris:
        a = 0.5 * face_cross(verts, t).length / 3.0
        for v in t:
            m[v] += a
    mean = sum(m) / max(len(m), 1)
    floor = max(1e-6 * mean, 1e-30)
    return [max(x, floor) for x in m]


MAX_BAND_ENTRIES = 25_000_000


def _rcm(adj):
    """Reverse Cuthill-McKee order (pseudo-peripheral start per component), as in Rust."""
    n = len(adj)
    placed = [False] * n
    order = []

    def bfs_last(start):
        seen = {start}
        level, last = [start], start
        while level:
            last = min(level, key=lambda v: (len(adj[v]), v))
            nxt = []
            for v in level:
                for u in adj[v]:
                    if u not in seen:
                        seen.add(u)
                        nxt.append(u)
            level = nxt
        return last

    for s in range(n):
        if placed[s]:
            continue
        start = bfs_last(bfs_last(s))
        placed[start] = True
        k = len(order)
        order.append(start)
        while k < len(order):
            v = order[k]
            nxt = sorted((u for u in adj[v] if not placed[u]), key=lambda u: (len(adj[u]), u))
            for u in nxt:
                placed[u] = True
                order.append(u)
            k += 1
    order.reverse()
    return order


def _biharmonic_direct(nbrs, cot, mass, solve, rhs):
    """Solve Q_UU x = rhs (rhs: m x bones) by RCM order and a block-tridiagonal Cholesky; None when too big or
    not positive definite (the caller then uses conjugate gradient)."""
    import numpy as np

    m = len(solve)
    index = {v: k for k, v in enumerate(solve)}
    cols = []
    adj = [set() for _ in range(m)]
    for k in range(len(nbrs)):
        col = [(k, sum(cot[k]))] + [(j, -c) for j, c in zip(nbrs[k], cot[k])]
        col = [(index[i], x) for i, x in col if i in index]
        cols.append((k, col))
        for a, _ in col:
            for b, _ in col:
                if a != b:
                    adj[a].add(b)
    order = _rcm([sorted(s) for s in adj])
    pos = [0] * m
    for p, k in enumerate(order):
        pos[k] = p
    band = max((abs(pos[a] - pos[b]) for a in range(m) for b in adj[a]), default=0)
    bs = max(band, 1)
    if m * (2 * bs) > MAX_BAND_ENTRIES:
        return None
    nblk = (m + bs - 1) // bs
    diag = [np.zeros((min(bs, m - i * bs),) * 2) for i in range(nblk)]
    low = [np.zeros((min(bs, m - (i + 1) * bs), bs)) for i in range(nblk - 1)]
    for k, col in cols:
        for a, la in col:
            pa = pos[a]
            for b, lb in col:
                pb = pos[b]
                if pa < pb:
                    continue
                ba, bb = pa // bs, pb // bs
                val = la * lb / mass[k]
                if ba == bb:
                    diag[ba][pa - ba * bs, pb - bb * bs] += val
                    if pa != pb:
                        diag[ba][pb - bb * bs, pa - ba * bs] += val
                else:
                    low[bb][pa - ba * bs, pb - bb * bs] += val
    try:
        lks, cs = [], []
        prev = None
        for i in range(nblk):
            d = diag[i] - (prev @ prev.T if prev is not None else 0.0)
            lk = np.linalg.cholesky(d)
            lks.append(lk)
            if i + 1 < nblk:
                prev = np.linalg.solve(lk, low[i].T).T  # A_{i+1,i} L_i^-T
                cs.append(prev)
    except np.linalg.LinAlgError:
        return None
    b = np.zeros((m, rhs.shape[1]))
    b[pos] = rhs
    ys = []
    for i in range(nblk):
        r = b[i * bs:(i + 1) * bs] - (cs[i - 1] @ ys[-1] if i else 0.0)
        ys.append(np.linalg.solve(lks[i], r))
    xs = [None] * nblk
    for i in reversed(range(nblk)):
        r = ys[i] - (cs[i].T @ xs[i + 1] if i + 1 < nblk else 0.0)
        xs[i] = np.linalg.solve(lks[i].T, r)
    return np.concatenate(xs)[pos]


def _biharmonic_fill(verts, tris, nbrs, cot, solve, values):
    """Minimize x^T L M^-1 L x over the `solve` rows of `values` (n x bones, edited in place) with the other rows
    fixed: a direct banded solve, or (too big) Jacobi-preconditioned conjugate gradient per bone, relative residual
    FILL_TOLERANCE. Values are clamped
    to 0..1 afterwards. Returns whether every bone converged."""
    import numpy as np

    if not solve or not values or not values[0]:
        return True
    n, nb = len(values), len(values[0])
    rows = np.array([i for i, ns in enumerate(nbrs) for _ in ns], dtype=np.int64)
    cols = np.array([j for ns in nbrs for j in ns], dtype=np.int64)
    w = np.array([c for cs in cot for c in cs], dtype=np.float64)
    mass = np.array(lumped_mass(verts, tris), dtype=np.float64)

    def lap(x):
        d = w[:, None] * (x[rows] - x[cols])
        return np.stack([np.bincount(rows, weights=d[:, k], minlength=n) for k in range(x.shape[1])], axis=1)

    def q(x):
        return lap(lap(x) / mass[:, None])

    idx = np.array(solve, dtype=np.int64)
    lii = np.array([sum(cot[i]) for i in solve])
    off = np.array([sum(c * c / mass[j] for j, c in zip(nbrs[i], cot[i])) for i in solve])
    diag = np.maximum(lii * lii / mass[idx] + off, 1e-300)[:, None]
    x = np.array(values, dtype=np.float64)
    fixed_only = x.copy()
    fixed_only[idx] = 0.0
    b_norm = np.maximum(np.linalg.norm(q(fixed_only)[idx], axis=0), 1e-30)
    direct = _biharmonic_direct(nbrs, cot, mass, solve, -q(fixed_only)[idx])
    if direct is not None:
        x[idx] = direct
        for v in solve:
            values[v] = [min(max(float(c), 0.0), 1.0) for c in x[v]]
        return True
    r = -q(x)[idx]
    z = r / diag
    p = z.copy()
    rz = np.sum(r * z, axis=0)
    active = np.ones(nb, dtype=bool)
    full = np.zeros((n, nb))
    for _ in range(min(max(4 * len(solve), 200), 20000)):
        active &= np.linalg.norm(r, axis=0) > FILL_TOLERANCE * b_norm
        if not active.any():
            break
        full[:] = 0.0
        full[idx] = p
        ap = q(full)[idx]
        pap = np.sum(p * ap, axis=0)
        active &= pap > 0.0
        if not active.any():
            break
        alpha = np.where(active, rz / np.where(active, pap, 1.0), 0.0)
        x[idx] += alpha * p
        r -= alpha * ap
        z = r / diag
        rz_new = np.sum(r * z, axis=0)
        beta = np.where(active, rz_new / np.where(rz != 0.0, rz, 1.0), 0.0)
        rz = np.where(active, rz_new, rz)
        p = np.where(active, z + beta * p, p)
    converged = bool(np.all(np.linalg.norm(r, axis=0) <= FILL_TOLERANCE * b_norm))
    for k, v in enumerate(solve):
        values[v] = [min(max(float(c), 0.0), 1.0) for c in x[v]]
    return converged


def strap_weights(heads, cloth_verts, chain):
    """Blend of the first and last bone of `chain` by projection on the segment between their heads
    (`heads`: name -> world head)."""
    if len(chain) < 2:
        raise ValueError("a strap needs a bone chain of at least two bones")
    first, last = chain[0], chain[-1]
    for name in (first, last):
        if name not in heads:
            raise ValueError(f"strap bone '{name}' is not in the armature")
    a, b = heads[first], heads[last]
    ab = b - a
    scale = max(extent(cloth_verts), ab.length, 1e-6)
    if ab.length_squared <= (1e-6 * scale) ** 2:
        raise ValueError(f"strap bones '{first}' and '{last}' start at the same point")
    out = []
    for p in cloth_verts:
        t = min(max((p - a).dot(ab) / ab.length_squared, 0.0), 1.0)
        w = []
        if t < 1.0:
            w.append((first, 1.0 - t))
        if t > 0.0:
            w.append((last, t))
        out.append(w)
    return out


def transfer_weights(body_verts, body_tris, body_weights, cloth_verts, cloth_tris,
                     max_normal_angle=NORMAL_ANGLE_DEG, max_distance=None, max_influences=MAX_INFLUENCES):
    """Mirror of `clothing::transfer_weights_surface`. Returns (weights, report dict)."""
    if not body_tris:
        raise ValueError("body has no triangles")
    if max_distance is None:
        max_distance = SEARCH_FRACTION * extent(body_verts)
    body = _Body(body_verts, body_tris, body_weights)
    cloth_normals = vertex_normals(cloth_verts, cloth_tris)
    cloth_bvh = BVHTree.FromPolygons(cloth_verts, cloth_tris, all_triangles=True) if cloth_tris else None
    reach = 2.0 * max(extent(body_verts), extent(cloth_verts), 1e-6)
    eps = 1e-4 * max(extent(body_verts), 1e-6)
    min_cos = math.cos(math.radians(max_normal_angle))
    n = len(cloth_verts)
    donor = [None] * n
    inner = 0
    for i, p in enumerate(cloth_verts):
        nc = cloth_normals[i]
        gated = nc.length > 0.5
        # The inside of a thick sleeve faces skin the garment wraps: gate it with the flipped normal.
        if gated and cloth_bvh is not None and _is_inner_surface(body.bvh, cloth_bvh, p, nc, max_distance, reach, eps):
            nc = -nc
            inner += 1
        hit = body.nearest(p, max_distance, nc if gated else None, min_cos)
        if hit is not None:
            w = blend(body_tris, body_weights, hit[0], hit[1])
            if w:
                donor[i] = w
    matched = sum(1 for d in donor if d is not None)
    nbrs = neighbors(n, cloth_tris)
    warnings, fallback = [], []
    for comp in components(nbrs):
        if any(donor[v] is not None for v in comp):
            continue
        for v in comp:
            hit = body.nearest(cloth_verts[v])
            if hit is not None:
                w = blend(body_tris, body_weights, hit[0], hit[1])
                if w:
                    donor[v] = w
            fallback.append(v)
        warnings.append(f"a garment part of {len(comp)} vertices has no body surface facing the same way within "
                        f"{max_distance:.4f} (flipped normals or far from the body); it took the closest body point")
    fallback.sort()
    bones = sorted({name for d in donor if d for name in d})
    index = {b: k for k, b in enumerate(bones)}
    nb = len(bones)
    known = [d is not None for d in donor]
    unknown = [v for v in range(n) if not known[v]]
    values = [[0.0] * nb for _ in range(n)]
    for v, d in enumerate(donor):
        if d:
            for name, value in d.items():
                values[v][index[name]] = value
    if unknown and nb:
        dist = [math.inf] * n
        source = [-1] * n
        heap = []
        for v in range(n):
            if known[v]:
                dist[v], source[v] = 0.0, v
                heapq.heappush(heap, (0.0, -v))
        while heap:
            d, v = heapq.heappop(heap)
            v = -v
            if d > dist[v]:
                continue
            for u in nbrs[v]:
                nd = d + (cloth_verts[u] - cloth_verts[v]).length
                if nd < dist[u]:
                    dist[u], source[u] = nd, source[v]
                    heapq.heappush(heap, (nd, -u))
        for v in unknown:
            if source[v] >= 0:
                values[v] = list(values[source[v]])
        cot = cotangent_weights(cloth_verts, cloth_tris, nbrs)
        solve = [v for v in unknown if nbrs[v] and source[v] >= 0]
        if not _biharmonic_fill(cloth_verts, cloth_tris, nbrs, cot, solve, values):
            warnings.append("the biharmonic fill did not reach its tolerance (weights are the last iterate)")
    out, filled, unreached = [], 0, 0
    for v in range(n):
        raw = [(bones[k], values[v][k]) for k in range(nb) if values[v][k] > 1e-5]
        if not known[v]:
            if raw:
                filled += 1
            else:
                unreached += 1
        out.append(limit_continuous(raw, max_influences) if raw else [])
    if unreached:
        warnings.append(f"{unreached} garment vertices have no weights (isolated vertices with no body surface)")
    return out, {"matched": matched, "inner": inner, "filled": filled, "fallback": fallback,
                 "max_distance": max_distance, "warnings": warnings}


def _armature_of(obj):
    return next((m.object for m in obj.modifiers if m.type == "ARMATURE" and m.object), None)


def _deform_weights(obj, arm):
    names = [g.name for g in obj.vertex_groups]
    deform = {b.name for b in arm.data.bones if b.use_deform} if arm else set(names)
    return [[(names[g.group], g.weight) for g in v.groups if names[g.group] in deform and g.weight > 0.0]
            for v in obj.data.vertices]


def fit_clothing_weights(body, garments, strap_chain=None):
    """Skin each garment from `body` (which must be weighted to an armature), or with `strap_chain` as a strap
    between the chain's first and last bone. Returns report lines."""
    arm = _armature_of(body)
    if arm is None:
        raise ValueError(f"{body.name} has no Armature modifier: bind the body first")
    bverts, btris = world_mesh(body)
    bweights = _deform_weights(body, arm)
    if not any(bweights):
        raise ValueError(f"{body.name} has no weights")
    lines = []
    for g in garments:
        cverts, ctris = world_mesh(g)
        if len(cverts) != len(g.data.vertices):
            lines.append(f"{g.name}: skipped (modifiers change its vertex count; apply them first)")
            continue
        if strap_chain:
            heads = {b.name: arm.matrix_world @ b.head_local for b in arm.data.bones}
            weights = strap_weights(heads, cverts, strap_chain)
            rep = {"matched": len(cverts), "filled": 0, "fallback": [], "warnings": [],
                   "strap": (strap_chain[0], strap_chain[-1])}
        else:
            weights, rep = transfer_weights(bverts, btris, bweights, cverts, ctris)
        deform = {b.name for b in arm.data.bones}
        for vg in list(g.vertex_groups):
            if vg.name in deform:
                g.vertex_groups.remove(vg)
        groups = {}
        for v, ws in enumerate(weights):
            for name, value in ws:
                vg = groups.get(name) or g.vertex_groups.get(name) or g.vertex_groups.new(name=name)
                groups[name] = vg
                vg.add([v], value, "REPLACE")
        if _armature_of(g) is None:
            mod = g.modifiers.new("Armature", "ARMATURE")
            mod.object = arm
        if "strap" in rep:
            lines.append(f"{g.name}: strap between {rep['strap'][0]} and {rep['strap'][1]}")
        else:
            lines.append(f"{g.name}: {rep['matched']} vertices from the body surface, {rep['filled']} filled, "
                         f"{len(rep['fallback'])} from the closest point")
        lines.extend(f"{g.name}: {w}" for w in rep["warnings"])
    return lines


# ---------------------------------------------------------------------------
# hidden body faces
# ---------------------------------------------------------------------------

def _tangents(n):
    helper = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.9 else Vector((0.0, 1.0, 0.0))
    u = _unit(n.cross(helper))
    return u, _unit(n.cross(u))


def _covered(bvh, cover_verts, cover_tris, two_sided, origin, d, max_distance):
    """First hit along the ray that counts as cover (two-sided, or facing the viewer)."""
    travelled = 0.0
    o = origin
    for _ in range(64):
        loc, _n, tri, dist = bvh.ray_cast(o, d, max_distance - travelled)
        if tri is None:
            return False
        if two_sided[tri] or face_cross(cover_verts, cover_tris[tri]).dot(d) > 0.0:
            return True
        step = dist + 1e-6
        travelled += step
        if travelled >= max_distance:
            return False
        o = o + d * step
    return False


def hidden_faces(body_verts, body_tris, covers, candidate=None, max_distance=None, cone_deg=CONE_DEG, eps=None):
    """Mirror of one pose of `clothing::hidden_faces`. `covers` is [(verts, tris, double_sided)]. Returns the
    candidate list with visible faces set to False."""
    if max_distance is None:
        max_distance = CULL_FRACTION * extent(body_verts)
    if eps is None:
        eps = 1e-4 * max(extent(body_verts), 1e-6)
    if candidate is None:
        candidate = [face_cross(body_verts, t).length > 1e-20 for t in body_tris]
    cv, ct, two = [], [], []
    for verts, tris, double in covers:
        base = len(cv)
        cv.extend(verts)
        ct.extend((a + base, b + base, c + base) for a, b, c in tris)
        two.extend([double] * len(tris))
    if not ct:
        return [False] * len(body_tris)
    bvh = BVHTree.FromPolygons(cv, ct, all_triangles=True)
    sin_c, cos_c = math.sin(math.radians(cone_deg)), math.cos(math.radians(cone_deg))
    for t, tri in enumerate(body_tris):
        if not candidate[t]:
            continue
        cross = face_cross(body_verts, tri)
        if cross.length <= 1e-20:
            candidate[t] = False
            continue
        n = _unit(cross)
        u, v = _tangents(n)
        a, b, c = (body_verts[i] for i in tri)
        centre = (a + b + c) / 3.0
        samples = (centre, a + (centre - a) * 0.2, b + (centre - b) * 0.2, c + (centre - c) * 0.2)
        dirs = (n, n * cos_c + u * sin_c, n * cos_c - u * sin_c, n * cos_c + v * sin_c, n * cos_c - v * sin_c)
        if not all(_covered(bvh, cv, ct, two, s + n * eps, d, max_distance) for s in samples for d in dirs):
            candidate[t] = False
    return candidate


def _moving_bones(arm, body, garments):
    """Bones that move the garments: their own weights plus the body bones under them (as `moving_bones`)."""
    deform = {b.name for b in arm.data.bones if b.use_deform}
    used = set()
    bverts, btris = world_mesh(body)
    body_w = _deform_weights(body, arm)
    bvh = BVHTree.FromPolygons(bverts, btris, all_triangles=True)
    for g in garments:
        for ws in _deform_weights(g, arm):
            used.update(n for n, v in ws if v >= 0.05)
        gverts, _ = world_mesh(g)
        for p in gverts:
            loc, _n, tri, _d = bvh.find_nearest(p)
            if tri is None:
                continue
            a, b, c = (bverts[i] for i in btris[tri])
            for name, v in blend(btris, body_w, tri, barycentric(loc, a, b, c)).items():
                if v >= 0.05:
                    used.add(name)
    return sorted(n for n in used if n in deform and arm.data.bones[n].parent is not None)


def _bone_x_axis(head, tail):
    """`mathx::bone_frame(head, tail, +Z)` X axis (roll ignored, as on the Rust side)."""
    y = _unit(tail - head)
    if y.length < 0.5:
        y = Vector((0.0, 1.0, 0.0))
    pref = Vector((0.0, 0.0, 1.0))
    if abs(y.dot(pref)) > 0.999:
        pref = Vector((1.0, 0.0, 0.0))
    x = pref.cross(y)
    return _unit(x) if x.length >= 1e-4 else Vector((1.0, 0.0, 0.0))


def pose_positions(arm, positions, weights, bone_name, angle_deg):
    """Linear blend of one bend (as `skin_metrics::pose_positions`): each vertex moves toward its rotation about the
    bone's head by the share of its weight on the bone and its descendants."""
    bone = arm.data.bones[bone_name]
    mw = arm.matrix_world
    head, tail = mw @ bone.head_local, mw @ bone.tail_local
    rot = Matrix.Rotation(math.radians(angle_deg), 3, _bone_x_axis(head, tail))
    moved = {bone_name} | {b.name for b in bone.children_recursive}
    out = []
    for p, ws in zip(positions, weights):
        total = sum(v for _n, v in ws if v > 0.0 and math.isfinite(v))
        if total <= 0.0:
            out.append(p)
            continue
        share = sum(v for n, v in ws if v > 0.0 and math.isfinite(v) and n in moved) / total
        out.append(p.lerp(head + rot @ (p - head), share))
    return out


def _double_sided(obj):
    """A garment counts from both sides when any of its materials shows back faces."""
    for slot in obj.material_slots:
        mat = slot.material
        if mat is not None and not getattr(mat, "use_backface_culling", False):
            return True
    return not obj.material_slots


def _opaque(obj):
    """Blended (see-through) garments do not hide the body. Blender 4.2+ decides by `surface_render_method`
    (Dithered, the default, is opaque or alpha-clipped); older versions by `blend_method`."""
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None:
            continue
        method = getattr(mat, "surface_render_method", None)
        if method is not None:
            if method == "BLENDED":
                return False
        elif getattr(mat, "blend_method", "OPAQUE") == "BLEND":
            return False
    return True


def hide_body_under_clothes(body, garments, pose_angle=POSE_ANGLE_DEG, test_poses=True):
    """Mask the body faces hidden by `garments` in every tested pose. Returns report lines."""
    lines = []
    opaque = [g for g in garments if _opaque(g)]
    for g in garments:
        if g not in opaque:
            lines.append(f"{g.name}: skipped (see-through material)")
    if not opaque:
        raise ValueError("no opaque garment selected")
    # Rest shapes (the meshes without modifiers, which the vertex groups and the mask index), posed with the same
    # linear blend as the Rust side: posing the armature itself would be overridden by constraints on a built rig.
    rest_verts, tris = world_mesh(body)
    max_distance = CULL_FRACTION * extent(rest_verts)
    eps = 1e-4 * max(extent(rest_verts), 1e-6)
    arm = _armature_of(body)
    shapes = [(world_mesh(g), _double_sided(g), g) for g in opaque]
    for (verts, _t), _d, g in shapes:
        if len(verts) != len(g.data.vertices):
            raise ValueError(f"{g.name}: could not read its rest mesh")
    poses = [None]
    if test_poses and arm is not None and all(_armature_of(g) is arm for g in opaque):
        poses += [(name, s * pose_angle) for name in _moving_bones(arm, body, opaque) for s in (1.0, -1.0)]
    body_w = _deform_weights(body, arm) if arm is not None else None
    cover_w = [_deform_weights(g, arm) for _s, _d, g in shapes] if arm is not None else None
    candidate = None
    for pose in poses:
        if pose is None:
            bverts = rest_verts
            covers = [(verts, ctris, double) for (verts, ctris), double, _g in shapes]
        else:
            bverts = pose_positions(arm, rest_verts, body_w, pose[0], pose[1])
            covers = [(pose_positions(arm, verts, w, pose[0], pose[1]), ctris, double)
                      for ((verts, ctris), double, _g), w in zip(shapes, cover_w)]
        candidate = hidden_faces(bverts, tris, covers, candidate, max_distance, CONE_DEG, eps)
    hidden = [t for t, h in enumerate(candidate) if h]
    # A vertex is masked only when every face around it is hidden, so no visible face disappears.
    me = body.data
    me.calc_loop_triangles()
    faces_of = [[] for _ in me.vertices]
    for t, tri in enumerate(tris):
        for v in tri:
            faces_of[v].append(t)
    hidden_set = set(hidden)
    masked = [v for v, fs in enumerate(faces_of) if fs and all(f in hidden_set for f in fs)]
    vg = body.vertex_groups.get(HIDDEN_GROUP) or body.vertex_groups.new(name=HIDDEN_GROUP)
    vg.remove(list(range(len(me.vertices))))
    if masked:
        vg.add(masked, 1.0, "REPLACE")
    mod = body.modifiers.get(MASK_NAME) or body.modifiers.new(MASK_NAME, "MASK")
    mod.vertex_group = HIDDEN_GROUP
    mod.invert_vertex_group = True
    lines.append(f"{body.name}: {len(hidden)} of {len(tris)} triangles hidden in {len(poses)} poses; "
                 f"{len(masked)} vertices masked ('{HIDDEN_GROUP}', modifier '{MASK_NAME}')")
    return lines
