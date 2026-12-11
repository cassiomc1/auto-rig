// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Quadruped acceptance tests on procedural dog and horse meshes.
//!
//! The meshes are surface point clouds built from ellipsoids and capsules with their own proportions (not taken
//! from `presets.rs`), in variants that break naive detectors: narrow stance, tail lying on the ground, muzzle on
//! the ground, any heading and position. The end-to-end test runs detection -> fit -> four-leg IK -> GLB export ->
//! a synthetic gait clip -> contract -> rezero-yaw -> loop repair -> validation.

use arp_clone::export_profiles;
use arp_clone::glb_anim::{
    check_contract, quadruped_leg_groups, repair_loops, rezero_yaw, skin_joint_names, ClipContract,
    LoopRepair, TranslationMode, YawZero,
};
use arp_clone::gltf::{skeleton_glb, validate_glb_bytes, GlbValidationMode};
use arp_clone::json::{self, Json};
use arp_clone::mathx::Vec3;
use arp_clone::quadruped::{fit_quadruped, measure_quadruped, to_world, transform_rig};
use arp_clone::skeleton::derive_ik_defs;
use arp_clone::skeletonize::{classify_creature, CreatureKind};

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

#[derive(Clone, Copy, PartialEq)]
enum Tail {
    Raised,
    Hanging,
    OnGround,
}

/// Body plan in the canonical frame: facing -Y, left = +X, ground at z = 0.
#[derive(Clone)]
struct Body {
    spacing: f32,
    back: f32,
    depth: f32,
    length: f32,
    width: f32,
    paw_x: f32,
    front_y: f32,
    hind_y: f32,
    leg_r: f32,
    neck: (Vec3, Vec3, f32),
    head: (Vec3, Vec3),
    tail: Tail,
    muzzle_down: bool,
}

fn dog() -> Body {
    Body {
        spacing: 0.012,
        back: 0.58,
        depth: 0.27,
        length: 0.78,
        width: 0.24,
        paw_x: 0.08,
        front_y: -0.27,
        hind_y: 0.28,
        leg_r: 0.032,
        neck: (v(0.0, -0.32, 0.5), v(0.0, -0.44, 0.7), 0.07),
        head: (v(0.0, -0.53, 0.72), v(0.07, 0.13, 0.07)),
        tail: Tail::Raised,
        muzzle_down: false,
    }
}

fn horse() -> Body {
    Body {
        spacing: 0.03,
        back: 1.6,
        depth: 0.7,
        length: 1.7,
        width: 0.56,
        paw_x: 0.18,
        front_y: -0.62,
        hind_y: 0.66,
        leg_r: 0.07,
        neck: (v(0.0, -0.72, 1.3), v(0.0, -1.02, 1.85), 0.16),
        head: (v(0.0, -1.18, 1.82), v(0.12, 0.3, 0.13)),
        tail: Tail::Hanging,
        muzzle_down: false,
    }
}

fn ellipsoid(out: &mut Vec<Vec3>, c: Vec3, r: Vec3, spacing: f32) {
    let big = r.x.max(r.y).max(r.z);
    let rings = ((std::f32::consts::PI * big / spacing).ceil() as usize).max(4);
    for i in 0..=rings {
        let th = std::f32::consts::PI * i as f32 / rings as f32;
        let ring_r = big * th.sin();
        let seg = ((std::f32::consts::TAU * ring_r / spacing).ceil() as usize).max(1);
        for j in 0..seg {
            let ph = std::f32::consts::TAU * j as f32 / seg as f32;
            let d = v(th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos());
            out.push(c + v(d.x * r.x, d.y * r.y, d.z * r.z));
        }
    }
}

fn capsule(out: &mut Vec<Vec3>, a: Vec3, b: Vec3, r: f32, spacing: f32) {
    let axis = b - a;
    let len = axis.length();
    let dir = axis.normalized();
    let helper = if dir.z.abs() < 0.9 {
        v(0.0, 0.0, 1.0)
    } else {
        v(1.0, 0.0, 0.0)
    };
    let e1 = dir.cross(helper).normalized();
    let e2 = dir.cross(e1);
    let steps = ((len / spacing).ceil() as usize).max(1);
    let seg = ((std::f32::consts::TAU * r / spacing).ceil() as usize).max(6);
    for i in 0..=steps {
        let p = a + axis * (i as f32 / steps as f32);
        for j in 0..seg {
            let ph = std::f32::consts::TAU * j as f32 / seg as f32;
            out.push(p + e1 * (r * ph.cos()) + e2 * (r * ph.sin()));
        }
    }
    ellipsoid(out, a, v(r, r, r), spacing);
    ellipsoid(out, b, v(r, r, r), spacing);
}

/// Surface points of the body, turned by `heading_deg` about +Z and moved by `offset`.
fn mesh(b: &Body, heading_deg: f32, offset: Vec3) -> Vec<Vec3> {
    let s = b.spacing;
    let mut pts = Vec::new();
    let trunk_z = b.back - b.depth * 0.5;
    ellipsoid(
        &mut pts,
        v(0.0, 0.0, trunk_z),
        v(b.width * 0.5, b.length * 0.5, b.depth * 0.5),
        s,
    );
    let r = b.leg_r;
    for side in [1.0f32, -1.0] {
        let x = side * b.paw_x;
        // Front leg: shoulder, elbow (bends back), paw.
        let (fy, hy) = (b.front_y, b.hind_y);
        let shoulder = v(x, fy, trunk_z);
        let elbow = v(x, fy + 0.06 * b.back, 0.45 * b.back);
        let fpaw = v(x, fy, r);
        capsule(&mut pts, shoulder, elbow, r * 1.25, s);
        capsule(&mut pts, elbow, fpaw, r, s);
        // Hind leg: hip, stifle (bends forward), hock, paw.
        let hip = v(x, hy, trunk_z);
        let stifle = v(x, hy - 0.12 * b.back, 0.5 * b.back);
        let hock = v(x, hy + 0.08 * b.back, 0.2 * b.back);
        let hpaw = v(x, hy + 0.02 * b.back, r);
        capsule(&mut pts, hip, stifle, r * 1.4, s);
        capsule(&mut pts, stifle, hock, r * 1.1, s);
        capsule(&mut pts, hock, hpaw, r, s);
        // Ears.
        let (hc, hr) = b.head;
        if !b.muzzle_down {
            capsule(
                &mut pts,
                hc + v(side * hr.x * 0.6, 0.02, hr.z * 0.8),
                hc + v(side * hr.x * 0.8, 0.05, hr.z * 2.0),
                hr.x * 0.2,
                s,
            );
        }
    }
    let (na, nb, nr) = b.neck;
    let (mut hc, hr) = b.head;
    if b.muzzle_down {
        // Grazing: the neck reaches down and forward, the muzzle rests on the ground.
        let nb2 = v(0.0, na.y - 0.35 * b.length, 0.25 * b.back);
        capsule(&mut pts, na, nb2, nr, s);
        hc = v(0.0, nb2.y - hr.y * 0.6, hr.z);
    } else {
        capsule(&mut pts, na, nb, nr, s);
    }
    ellipsoid(&mut pts, hc, hr, s);
    let base = v(0.0, b.length * 0.47, trunk_z + b.depth * 0.3);
    let tr = r * 0.7;
    match b.tail {
        Tail::Raised => {
            let tip = base + v(0.0, 0.3 * b.length, 0.25 * b.back);
            capsule(&mut pts, base, tip, tr, s);
        }
        Tail::Hanging => {
            let tip = v(0.0, base.y + 0.1 * b.length, 0.42 * b.back);
            capsule(&mut pts, base, tip, tr * 1.5, s);
        }
        Tail::OnGround => {
            let down = v(0.0, base.y + 0.1 * b.length, tr);
            let tip = v(0.0, down.y + 0.4 * b.length, tr);
            capsule(&mut pts, base, down, tr, s);
            capsule(&mut pts, down, tip, tr, s);
        }
    }
    let ground = pts.iter().map(|p| p.z).fold(f32::MAX, f32::min);
    pts.into_iter()
        .map(|p| to_world(p - v(0.0, 0.0, ground), offset, heading_deg))
        .collect()
}

/// Expected paw positions (canonical frame, ground) in front.l, front.r, hind.l, hind.r order.
fn expected_paws(b: &Body) -> [Vec3; 4] {
    let hy = b.hind_y + 0.02 * b.back;
    [
        v(b.paw_x, b.front_y, 0.0),
        v(-b.paw_x, b.front_y, 0.0),
        v(b.paw_x, hy, 0.0),
        v(-b.paw_x, hy, 0.0),
    ]
}

fn horizontal(a: Vec3, b: Vec3) -> f32 {
    v(a.x - b.x, a.y - b.y, 0.0).length()
}

fn heading_error(a: f32, b: f32) -> f32 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

/// Detection must find the creature, the heading and each paw (to `tol` x back height).
fn assert_detected(b: &Body, heading: f32, offset: Vec3, preset: &str, label: &str) {
    let pts = mesh(b, heading, offset);
    let c = classify_creature(&pts);
    assert_eq!(c.kind, CreatureKind::Quadruped, "{label}: {:?}", c.kind);
    assert_eq!(c.recommended_preset, preset, "{label}");
    let m = c
        .quadruped
        .unwrap_or_else(|| unreachable!("{label}: no measurement"));
    assert!(
        heading_error(m.heading_deg, heading) < 3.0,
        "{label}: heading {} vs {heading}",
        m.heading_deg
    );
    for (i, (got, want)) in m.paws.iter().zip(expected_paws(b)).enumerate() {
        let want = to_world(want, offset, heading);
        let err = horizontal(*got, want);
        assert!(
            err < 0.06 * b.back,
            "{label}: paw {i} off by {err:.3} ({got:?} vs {want:?})"
        );
    }
    let ratio = m.leg_ratio;
    assert!(ratio > 0.3 && ratio < 0.75, "{label}: leg ratio {ratio}");
}

#[test]
fn dog_and_horse_are_detected_with_their_preset_heading_and_paws() {
    assert_detected(&dog(), 0.0, v(0.0, 0.0, 0.0), "dog", "dog");
    assert_detected(&horse(), 0.0, v(0.0, 0.0, 0.0), "horse", "horse");
}

#[test]
fn detection_is_heading_and_position_invariant() {
    for heading in [90.0f32, 137.0, -60.0, 180.0] {
        let offset = v(3.0, -2.0, 0.4);
        assert_detected(&dog(), heading, offset, "dog", &format!("dog@{heading}"));
        assert_detected(
            &horse(),
            heading,
            offset,
            "horse",
            &format!("horse@{heading}"),
        );
    }
}

#[test]
fn narrow_stance_tail_on_ground_and_muzzle_down_still_stand_on_four_paws() {
    let narrow = Body {
        paw_x: 0.048,
        ..dog()
    };
    assert_detected(&narrow, 25.0, v(0.0, 0.0, 0.0), "dog", "narrow dog");
    let tail_down = Body {
        tail: Tail::OnGround,
        ..dog()
    };
    assert_detected(
        &tail_down,
        -30.0,
        v(1.0, 1.0, 0.0),
        "dog",
        "dog tail on ground",
    );
    let m = measure_quadruped(&mesh(&tail_down, -30.0, v(1.0, 1.0, 0.0)))
        .unwrap_or_else(|e| unreachable!("{e}"));
    assert!(m.ignored_contacts >= 1, "the tail contact must be ignored");
    let grazing = Body {
        muzzle_down: true,
        ..horse()
    };
    assert_detected(&grazing, 70.0, v(0.0, 0.0, 0.0), "horse", "grazing horse");
    let m = measure_quadruped(&mesh(&grazing, 70.0, v(0.0, 0.0, 0.0)))
        .unwrap_or_else(|e| unreachable!("{e}"));
    assert!(
        m.ignored_contacts >= 1,
        "the muzzle contact must be ignored"
    );
}

#[test]
fn a_biped_and_a_three_legged_stand_are_not_quadrupeds() {
    let mut biped = Vec::new();
    capsule(&mut biped, v(0.1, 0.0, 0.05), v(0.1, 0.0, 0.9), 0.06, 0.02);
    capsule(
        &mut biped,
        v(-0.1, 0.0, 0.05),
        v(-0.1, 0.0, 0.9),
        0.06,
        0.02,
    );
    ellipsoid(&mut biped, v(0.0, 0.0, 1.25), v(0.2, 0.12, 0.35), 0.02);
    assert!(measure_quadruped(&biped).is_err());
    assert_ne!(classify_creature(&biped).kind, CreatureKind::Quadruped);
    // A dog with one front leg lifted off the ground.
    let pts: Vec<Vec3> = mesh(&dog(), 0.0, v(0.0, 0.0, 0.0))
        .into_iter()
        .filter(|p| !(p.x < -0.04 && p.y < -0.15 && p.z < 0.12))
        .collect();
    assert!(measure_quadruped(&pts).is_err());
}

#[test]
fn a_midline_contact_never_stands_in_for_a_lifted_paw() {
    // A grazing horse (muzzle on the ground, in the front group) with its right fore hoof lifted: the muzzle must
    // not be taken as the right paw.
    let grazing = Body {
        muzzle_down: true,
        ..horse()
    };
    let b = horse();
    let pts: Vec<Vec3> = mesh(&grazing, 0.0, v(0.0, 0.0, 0.0))
        .into_iter()
        .filter(|p| !(p.x < -0.05 && (p.y - b.front_y).abs() < 0.2 && p.z < 0.3))
        .collect();
    let r = measure_quadruped(&pts);
    assert!(r.is_err(), "muzzle taken as a paw: {r:?}");
    // A biped with a long tail whose tip rests on the ground behind it (a theropod) is not a quadruped.
    let mut rex = Vec::new();
    for x in [0.14f32, -0.14] {
        capsule(&mut rex, v(x, 0.0, 0.04), v(x, 0.0, 0.95), 0.07, 0.02);
    }
    ellipsoid(&mut rex, v(0.0, 0.0, 1.1), v(0.25, 0.7, 0.3), 0.02);
    capsule(&mut rex, v(0.0, -0.6, 1.2), v(0.0, -1.0, 1.5), 0.12, 0.02);
    capsule(&mut rex, v(0.0, 0.6, 1.05), v(0.0, 1.9, 0.03), 0.03, 0.02);
    let r = measure_quadruped(&rex);
    assert!(r.is_err(), "tail tip split into two paws: {r:?}");
    assert_ne!(classify_creature(&rex).kind, CreatureKind::Quadruped);
}

#[test]
fn fitted_dog_and_horse_rigs_reach_the_paws_and_keep_the_spine_in_the_trunk() {
    for (body, preset, heading) in [(dog(), "dog", 40.0f32), (horse(), "horse", -115.0)] {
        let offset = v(-1.5, 2.0, 0.25);
        let pts = mesh(&body, heading, offset);
        let fit = fit_quadruped(&pts, None).unwrap_or_else(|e| unreachable!("{preset}: {e}"));
        assert_eq!(fit.rig.preset, preset);
        assert!(fit.rig.validate().is_empty(), "{:?}", fit.rig.validate());
        assert!(
            fit.paw_error < 0.01 * body.back,
            "{preset}: paw error {}",
            fit.paw_error
        );
        // World bones land on the mesh paws.
        let world = transform_rig(&fit.rig, fit.origin, fit.heading_deg);
        for (i, (stem, side)) in [
            ("front_toes", "l"),
            ("front_toes", "r"),
            ("hind_toes", "l"),
            ("hind_toes", "r"),
        ]
        .iter()
        .enumerate()
        {
            let b = world
                .bone(&format!("{stem}_ref.{side}"))
                .unwrap_or_else(|| unreachable!("missing {stem}"));
            let toe = (b.head + b.tail) * 0.5;
            let want = to_world(expected_paws(&body)[i], offset, heading);
            let err = horizontal(toe, want);
            assert!(
                err < 0.07 * body.back,
                "{preset}: {stem}.{side} off by {err}"
            );
            assert!(toe.z - offset.z < 0.15 * body.back, "{preset}: toes float");
        }
        // Spine between belly and back, legs start inside the trunk.
        let (belly, back) = (fit.measure.belly_height, fit.measure.back_height);
        for b in fit.rig.bones.iter().filter(|b| b.limb == "spine") {
            for z in [b.head.z, b.tail.z] {
                assert!(z > belly && z < back, "{preset}: {} at {z}", b.name);
            }
        }
        for top in ["front_shoulder_ref.l", "hind_thigh_ref.r"] {
            let z = fit.rig.bone(top).map_or(f32::NAN, |b| b.head.z);
            assert!(
                z > belly * 0.9,
                "{preset}: {top} head at {z} below the trunk"
            );
        }
        assert_eq!(derive_ik_defs(&fit.rig).len(), 4);
    }
}

// ------------------------------------------------------------------ end to end with a gait clip

fn set(obj: &mut Json, key: &str, value: Json) {
    if let Json::Obj(pairs) = obj {
        if let Some(slot) = pairs.iter_mut().find(|(k, _)| k == key) {
            slot.1 = value;
        } else {
            pairs.push((key.to_string(), value));
        }
    }
}

fn push(obj: &mut Json, key: &str, item: Json) -> usize {
    if let Json::Obj(pairs) = obj {
        if !pairs.iter().any(|(k, _)| k == key) {
            pairs.push((key.to_string(), Json::Arr(Vec::new())));
        }
        if let Some((_, Json::Arr(a))) = pairs.iter_mut().find(|(k, _)| k == key) {
            a.push(item);
            return a.len() - 1;
        }
    }
    unreachable!("{key} is not an array")
}

fn qmul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn axis_angle(axis: [f32; 3], deg: f32) -> [f32; 4] {
    let h = deg.to_radians() * 0.5;
    [
        axis[0] * h.sin(),
        axis[1] * h.sin(),
        axis[2] * h.sin(),
        h.cos(),
    ]
}

/// Append a 1 s "Armature|Trot" clip: the root starts turned `yaw0` degrees about +Y and bobs; each joint in `legs`
/// swings about its local X with the phase given; the clip ends slightly off its first frame (an open seam).
fn add_trot(glb: &[u8], yaw0: f32, legs: &[(&str, f32)]) -> Vec<u8> {
    add_gait(
        glb,
        &Gait {
            name: "Armature|Trot",
            yaw0,
            legs,
            bob: 0.02,
            bobs_per_cycle: 2.0,
            end_lift: 0.0,
            leg_drift_deg: 0.0,
        },
    )
}

/// A synthetic gait clip appended by [`add_gait`].
struct Gait<'a> {
    name: &'a str,
    yaw0: f32,
    /// Joints that swing (25 degrees about local X) and their phase, in cycles.
    legs: &'a [(&'a str, f32)],
    /// Vertical bob of the root (meters) and how many bobs per cycle.
    bob: f32,
    bobs_per_cycle: f32,
    /// Extra height of the root on the last key (an open vertical seam).
    end_lift: f32,
    /// Extra swing of every leg on the last key (an open rotation seam).
    leg_drift_deg: f32,
}

/// Append a 1 s, 25-key clip: the root travels 0.4 m along +Z, starts turned `yaw0` about +Y, sways and bobs; the
/// last key drifts (4 degrees of root heading, `end_lift`, `leg_drift_deg`), so the loop seam is open.
fn add_gait(glb: &[u8], gait: &Gait) -> Vec<u8> {
    let (yaw0, legs) = (gait.yaw0, gait.legs);
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let text = String::from_utf8_lossy(&glb[20..20 + json_len]).to_string();
    let mut doc = json::parse(&text).unwrap_or_else(|e| unreachable!("{e}"));
    let bin_len = u32::from_le_bytes([
        glb[20 + json_len],
        glb[21 + json_len],
        glb[22 + json_len],
        glb[23 + json_len],
    ]) as usize;
    let mut bin = glb[28 + json_len..28 + json_len + bin_len].to_vec();
    let nodes = doc
        .get("nodes")
        .and_then(Json::as_arr)
        .cloned()
        .unwrap_or_default();
    let node_idx = |name: &str| {
        nodes
            .iter()
            .position(|n| n.get("name").and_then(Json::as_str) == Some(name))
            .unwrap_or_else(|| unreachable!("node {name}"))
    };
    let rest_of = |i: usize| -> [f32; 4] {
        let r: Vec<f32> = nodes[i]
            .get("rotation")
            .and_then(Json::as_arr)
            .map(|a| {
                a.iter()
                    .filter_map(Json::as_f64)
                    .map(|x| x as f32)
                    .collect()
            })
            .unwrap_or_else(|| vec![0.0, 0.0, 0.0, 1.0]);
        [r[0], r[1], r[2], r[3]]
    };
    let trans_of = |i: usize| -> [f32; 3] {
        let t: Vec<f32> = nodes[i]
            .get("translation")
            .and_then(Json::as_arr)
            .map(|a| {
                a.iter()
                    .filter_map(Json::as_f64)
                    .map(|x| x as f32)
                    .collect()
            })
            .unwrap_or_else(|| vec![0.0; 3]);
        [t[0], t[1], t[2]]
    };
    let n = 25usize;
    let mut add_accessor = |doc: &mut Json, data: Vec<f32>, ty: &str, count: usize| {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        for x in &data {
            bin.extend_from_slice(&x.to_le_bytes());
        }
        let view = push(
            doc,
            "bufferViews",
            Json::obj(vec![
                ("buffer".into(), Json::num(0.0)),
                ("byteOffset".into(), Json::num(off as f64)),
                ("byteLength".into(), Json::num((data.len() * 4) as f64)),
            ]),
        );
        push(
            doc,
            "accessors",
            Json::obj(vec![
                ("bufferView".into(), Json::num(view as f64)),
                ("componentType".into(), Json::num(5126.0)),
                ("count".into(), Json::num(count as f64)),
                ("type".into(), Json::s(ty)),
            ]),
        )
    };
    let times: Vec<f32> = (0..n).map(|k| k as f32 / (n - 1) as f32).collect();
    let input = add_accessor(&mut doc, times.clone(), "SCALAR", n);
    let mut samplers = Vec::new();
    let mut channels = Vec::new();
    let mut channel = |doc: &mut Json, node: usize, path: &str, data: Vec<f32>, ty: &str| {
        let out = add_accessor(doc, data, ty, n);
        samplers.push(Json::obj(vec![
            ("input".into(), Json::num(input as f64)),
            ("output".into(), Json::num(out as f64)),
            ("interpolation".into(), Json::s("LINEAR")),
        ]));
        channels.push(Json::obj(vec![
            ("sampler".into(), Json::num((samplers.len() - 1) as f64)),
            (
                "target".into(),
                Json::obj(vec![
                    ("node".into(), Json::num(node as f64)),
                    ("path".into(), Json::s(path)),
                ]),
            ),
        ]));
    };
    // Root: heading yaw0 about the parent +Y, a small roll sway, a vertical bob; the last key drifts (open seam).
    let root = node_idx("root.x");
    let rest = rest_of(root);
    let t0 = trans_of(root);
    let mut rot = Vec::new();
    let mut tr = Vec::new();
    for (k, t) in times.iter().enumerate() {
        let ph = std::f32::consts::TAU * t;
        let last = k == n - 1;
        let drift = if last { 4.0 } else { 0.0 };
        let lift = if last { gait.end_lift } else { 0.0 };
        let q = qmul(
            axis_angle([0.0, 1.0, 0.0], yaw0 + drift),
            qmul(axis_angle([0.0, 0.0, 1.0], 3.0 * ph.sin()), rest),
        );
        rot.extend_from_slice(&q);
        tr.extend_from_slice(&[
            t0[0],
            t0[1] + gait.bob * (gait.bobs_per_cycle * ph).sin() + lift,
            t0[2] + 0.4 * t,
        ]);
    }
    channel(&mut doc, root, "rotation", rot, "VEC4");
    channel(&mut doc, root, "translation", tr, "VEC3");
    for (name, phase) in legs {
        let i = node_idx(name);
        let rest = rest_of(i);
        let mut rot = Vec::new();
        for (k, t) in times.iter().enumerate() {
            let drift = if k == n - 1 { gait.leg_drift_deg } else { 0.0 };
            let swing = 25.0 * (std::f32::consts::TAU * (t + phase)).sin() + drift;
            rot.extend_from_slice(&qmul(rest, axis_angle([1.0, 0.0, 0.0], swing)));
        }
        channel(&mut doc, i, "rotation", rot, "VEC4");
    }
    push(
        &mut doc,
        "animations",
        Json::obj(vec![
            ("name".into(), Json::s(gait.name)),
            ("samplers".into(), Json::Arr(samplers)),
            ("channels".into(), Json::Arr(channels)),
        ]),
    );
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let mut b0 = doc
        .get("buffers")
        .and_then(Json::as_arr)
        .and_then(|a| a.first().cloned())
        .unwrap_or_else(|| Json::obj(vec![]));
    set(&mut b0, "byteLength", Json::num(bin.len() as f64));
    set(&mut doc, "buffers", Json::Arr(vec![b0]));
    let mut j = json::stringify(&doc).into_bytes();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let total = 12 + 8 + j.len() + 8 + bin.len();
    let mut out = Vec::new();
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&j);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\x00");
    out.extend_from_slice(&bin);
    out
}

fn yaw_removed(report: &Json) -> f64 {
    report
        .get("clips")
        .and_then(Json::as_arr)
        .and_then(|a| a.first())
        .and_then(|c| c.get("yaw_removed_deg"))
        .and_then(Json::as_f64)
        .unwrap_or(f64::NAN)
}

#[test]
fn end_to_end_dog_and_horse_mesh_to_repaired_gait_clip() {
    for (body, preset) in [(dog(), "dog"), (horse(), "horse")] {
        let fit = fit_quadruped(&mesh(&body, 63.0, v(0.5, 0.5, 0.0)), None)
            .unwrap_or_else(|e| unreachable!("{preset}: {e}"));
        let glb = skeleton_glb(&fit.rig, &export_profiles::lampiao_gltf());
        assert!(validate_glb_bytes(&glb, GlbValidationMode::StrictLampiao).valid);

        // Legs and tail found from the exported joint names.
        let joints = skin_joint_names(&glb).unwrap_or_else(|e| unreachable!("{e}"));
        let groups = quadruped_leg_groups(&joints).unwrap_or_else(|e| unreachable!("{e}"));
        let legs = [
            ("front_arm.l", 0.0f32),
            ("front_arm.r", 0.5),
            ("hind_thigh.l", 0.5),
            ("hind_thigh.r", 0.0),
            ("tail_01.x", 0.25),
        ];
        let trot = add_trot(&glb, 30.0, &legs);
        let report = validate_glb_bytes(&trot, GlbValidationMode::StrictLampiao);
        assert!(report.valid, "{preset}: {:?}", report.errors);

        let contract = ClipContract {
            clips: vec!["Trot".into()],
            bones: vec!["root.x".into()],
            min_rot_bones: 4,
            moving_groups: groups.clone(),
        };
        let (errors, _) = check_contract(&trot, &contract).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(errors.is_empty(), "{preset}: {errors:?}");
        // A trot with a frozen front right leg (only the tail moves instead) breaks the contract.
        let lame = add_trot(
            &glb,
            30.0,
            &[
                ("front_arm.l", 0.0),
                ("hind_thigh.l", 0.5),
                ("hind_thigh.r", 0.0),
                ("tail_01.x", 0.25),
                ("tail_02.x", 0.5),
            ],
        );
        let (errors, _) = check_contract(&lame, &contract).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(errors.len(), 1, "{preset}: {errors:?}");
        assert!(errors[0].contains("front.r"), "{errors:?}");

        // Rezero: exactly the 30-degree start heading goes, though the root lies along the spine with a rest pitch.
        let yaw = YawZero {
            clips: vec!["Trot".into()],
            node: "root.x".into(),
            axis: [0.0, 1.0, 0.0],
        };
        let (facing, rep) = rezero_yaw(&trot, &yaw).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(
            (yaw_removed(&rep) - 30.0).abs() < 0.05,
            "{preset}: {}",
            yaw_removed(&rep)
        );
        // A second pass finds nothing left to remove and leaves the file unchanged.
        let (again, rep) = rezero_yaw(&facing, &yaw).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(yaw_removed(&rep).abs() < 1e-3);
        assert_eq!(again, facing);

        // Loop repair closes the seam (root rotation drifted 4 degrees on the last key; translation travels).
        let lr = LoopRepair {
            clips: vec!["Trot".into()],
            fraction: 0.2,
            translation: TranslationMode::Keep,
        };
        let (looped, rep) = repair_loops(&facing, &lr).unwrap_or_else(|e| unreachable!("{e}"));
        let clip = rep
            .get("clips")
            .and_then(Json::as_arr)
            .and_then(|a| a.first().cloned())
            .unwrap_or(Json::Null);
        let before = clip
            .get("max_rotation_seam_deg_before")
            .and_then(Json::as_f64)
            .unwrap_or(0.0);
        assert!(before > 3.0, "{preset}: seam before {before}");
        let (_, rep2) = repair_loops(&looped, &lr).unwrap_or_else(|e| unreachable!("{e}"));
        let after = rep2
            .get("clips")
            .and_then(Json::as_arr)
            .and_then(|a| a.first())
            .and_then(|c| c.get("max_rotation_seam_deg_before"))
            .and_then(Json::as_f64)
            .unwrap_or(f64::NAN);
        assert!(after < 0.01, "{preset}: seam after repair {after}");
        assert!(validate_glb_bytes(&looped, GlbValidationMode::StrictLampiao).valid);
        let (errors, _) =
            check_contract(&looped, &contract).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(
            errors.is_empty(),
            "{preset}: repaired clip broke the contract: {errors:?}"
        );
    }
}

// ------------------------------------------------------------------ four-beat gallop

/// Signed swing (degrees about local X, relative to rest) of every key of one joint's rotation channel in a clip.
fn swing_curve(glb: &[u8], clip: &str, joint: &str) -> Vec<f32> {
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let doc = json::parse(&String::from_utf8_lossy(&glb[20..20 + json_len]))
        .unwrap_or_else(|e| unreachable!("{e}"));
    let bin = 28 + json_len;
    let arr = |j: &Json, k: &str| j.get(k).and_then(Json::as_arr).cloned().unwrap_or_default();
    let idx = |j: &Json, k: &str| {
        j.get(k)
            .and_then(Json::as_f64)
            .map_or(usize::MAX, |x| x as usize)
    };
    let nodes = arr(&doc, "nodes");
    let node = nodes
        .iter()
        .position(|n| n.get("name").and_then(Json::as_str) == Some(joint))
        .unwrap_or(usize::MAX);
    let rest: Vec<f32> = arr(&nodes[node], "rotation")
        .iter()
        .filter_map(Json::as_f64)
        .map(|x| x as f32)
        .collect();
    let anim = arr(&doc, "animations")
        .into_iter()
        .find(|a| a.get("name").and_then(Json::as_str) == Some(clip))
        .unwrap_or_else(|| unreachable!("clip {clip}"));
    let samplers = arr(&anim, "samplers");
    let ch = arr(&anim, "channels")
        .into_iter()
        .find(|c| {
            c.get("target").is_some_and(|t| {
                idx(t, "node") == node && t.get("path").and_then(Json::as_str) == Some("rotation")
            })
        })
        .unwrap_or_else(|| unreachable!("{joint} has no rotation"));
    let acc = &arr(&doc, "accessors")[idx(&samplers[idx(&ch, "sampler")], "output")];
    let view = &arr(&doc, "bufferViews")[idx(acc, "bufferView")];
    let base = bin + idx(view, "byteOffset");
    let f = |o: usize| f32::from_le_bytes([glb[o], glb[o + 1], glb[o + 2], glb[o + 3]]);
    let inv = [-rest[0], -rest[1], -rest[2], rest[3]];
    (0..idx(acc, "count"))
        .map(|k| {
            let o = base + 16 * k;
            let q = [f(o), f(o + 4), f(o + 8), f(o + 12)];
            let local = qmul(inv, q);
            let s = if local[3] < 0.0 { -1.0 } else { 1.0 };
            2.0 * (s * local[0]).atan2(s * local[3]).to_degrees()
        })
        .collect()
}

fn root_translation(glb: &[u8], clip: &str) -> Vec<[f32; 3]> {
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let doc = json::parse(&String::from_utf8_lossy(&glb[20..20 + json_len]))
        .unwrap_or_else(|e| unreachable!("{e}"));
    let arr = |j: &Json, k: &str| j.get(k).and_then(Json::as_arr).cloned().unwrap_or_default();
    let idx = |j: &Json, k: &str| {
        j.get(k)
            .and_then(Json::as_f64)
            .map_or(usize::MAX, |x| x as usize)
    };
    let root = arr(&doc, "nodes")
        .iter()
        .position(|n| n.get("name").and_then(Json::as_str) == Some("root.x"))
        .unwrap_or(usize::MAX);
    let anim = arr(&doc, "animations")
        .into_iter()
        .find(|a| a.get("name").and_then(Json::as_str) == Some(clip))
        .unwrap_or_else(|| unreachable!("clip {clip}"));
    let samplers = arr(&anim, "samplers");
    let ch = arr(&anim, "channels")
        .into_iter()
        .find(|c| {
            c.get("target").is_some_and(|t| {
                idx(t, "node") == root
                    && t.get("path").and_then(Json::as_str) == Some("translation")
            })
        })
        .unwrap_or_else(|| unreachable!("root has no translation"));
    let acc = &arr(&doc, "accessors")[idx(&samplers[idx(&ch, "sampler")], "output")];
    let view = &arr(&doc, "bufferViews")[idx(acc, "bufferView")];
    let base = 28 + json_len + idx(view, "byteOffset");
    let f = |o: usize| f32::from_le_bytes([glb[o], glb[o + 1], glb[o + 2], glb[o + 3]]);
    (0..idx(acc, "count"))
        .map(|k| {
            let o = base + 12 * k;
            [f(o), f(o + 4), f(o + 8)]
        })
        .collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold(
            (0, f32::MIN),
            |(bi, bv), (i, x)| if *x > bv { (i, *x) } else { (bi, bv) },
        )
        .0
}

#[test]
fn four_beat_gallop_loops_without_losing_the_footfall_order_or_the_travel() {
    // Transverse gallop: four separate beats, hind.l, hind.r, front.l, front.r (peak swing at 0.05, 0.15, 0.40 and
    // 0.50 of the cycle, all before the repair window). The root bounces once per stride and ends 3 cm high, every
    // leg ends 6 degrees off its first key.
    let legs = [
        ("hind_thigh.l", 0.2f32),
        ("hind_thigh.r", 0.1),
        ("front_arm.l", -0.15),
        ("front_arm.r", -0.25),
    ];
    let order = ["hind_thigh.l", "hind_thigh.r", "front_arm.l", "front_arm.r"];
    for (body, preset) in [(dog(), "dog"), (horse(), "horse")] {
        let fit = fit_quadruped(&mesh(&body, 0.0, v(0.0, 0.0, 0.0)), None)
            .unwrap_or_else(|e| unreachable!("{preset}: {e}"));
        let glb = skeleton_glb(&fit.rig, &export_profiles::lampiao_gltf());
        let gallop = add_gait(
            &glb,
            &Gait {
                name: "Armature|Gallop",
                yaw0: 0.0,
                legs: &legs,
                bob: 0.06,
                bobs_per_cycle: 1.0,
                end_lift: 0.03,
                leg_drift_deg: 6.0,
            },
        );
        let contract = ClipContract {
            clips: vec!["Gallop".into()],
            bones: vec![],
            min_rot_bones: 4,
            moving_groups: quadruped_leg_groups(
                &skin_joint_names(&glb).unwrap_or_else(|e| unreachable!("{e}")),
            )
            .unwrap_or_else(|e| unreachable!("{e}")),
        };
        let (errors, _) =
            check_contract(&gallop, &contract).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(errors.is_empty(), "{preset}: {errors:?}");

        // The four beats are distinct and in transverse-gallop order.
        let peaks: Vec<usize> = order
            .iter()
            .map(|j| argmax(&swing_curve(&gallop, "Armature|Gallop", j)[..20]))
            .collect();
        assert!(
            peaks.windows(2).all(|w| w[0] < w[1]),
            "{preset}: beats {peaks:?}"
        );

        let repair = |mode: &str| {
            let lr = LoopRepair {
                clips: vec!["Gallop".into()],
                fraction: 0.2,
                translation: TranslationMode::parse(mode, None)
                    .unwrap_or_else(|e| unreachable!("{e}")),
            };
            repair_loops(&gallop, &lr).unwrap_or_else(|e| unreachable!("{e}"))
        };
        let tr_in = root_translation(&gallop, "Armature|Gallop");
        let travel = tr_in[24][2] - tr_in[0][2];

        // keep (default) leaves the 3 cm vertical pop; blend pulls the travel back to the start.
        let (kept, _) = repair("keep");
        let p = root_translation(&kept, "Armature|Gallop");
        assert!(
            (p[24][1] - p[0][1] - 0.03).abs() < 1e-4,
            "{preset}: keep left the bob"
        );
        let (blended, _) = repair("blend");
        let p = root_translation(&blended, "Armature|Gallop");
        assert!(
            (p[24][2] - p[0][2]).abs() < 1e-4,
            "{preset}: blend undoes the travel"
        );

        // keep-travel closes the bob, keeps the travel, and closes every leg.
        let (looped, report) = repair("keep-travel");
        let p = root_translation(&looped, "Armature|Gallop");
        assert!(
            (p[24][1] - p[0][1]).abs() < 1e-4,
            "{preset}: bob not closed {:?}",
            p[24]
        );
        assert!(
            (p[24][0] - p[0][0]).abs() < 1e-4,
            "{preset}: sideways drift"
        );
        assert!(
            ((p[24][2] - p[0][2]) - travel).abs() < 1e-4,
            "{preset}: travel lost"
        );
        let warnings = report
            .get("warnings")
            .and_then(Json::as_arr)
            .cloned()
            .unwrap_or_default();
        assert!(
            !warnings
                .iter()
                .any(|w| w.as_str().is_some_and(|s| s.contains("leg")
                    || s.contains("thigh")
                    || s.contains("front_arm"))),
            "{preset}: a 6-degree leg seam on 6.5-degree steps needs no warning: {warnings:?}"
        );
        for (j, peak) in order.iter().zip(&peaks) {
            let before = swing_curve(&gallop, "Armature|Gallop", j);
            let after = swing_curve(&looped, "Armature|Gallop", j);
            assert!(
                (after[24] - after[0]).abs() < 0.05,
                "{preset}: {j} seam {} -> {}",
                before[24] - before[0],
                after[24] - after[0]
            );
            // Keys before the window are untouched, so each beat stays where it was.
            for k in 0..19 {
                assert!(
                    (after[k] - before[k]).abs() < 1e-3,
                    "{preset}: {j} key {k} moved"
                );
            }
            assert_eq!(argmax(&after[..20]), *peak, "{preset}: {j} beat moved");
            // Spreading a seam can push the window past the stride's own range, but never by more than the seam.
            // (the stride's range: every key but the drifted last one)
            let range = before[..24].iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let seam = (before[24] - before[0]).abs();
            assert!(
                after[19..].iter().all(|x| x.abs() <= range + seam + 0.5),
                "{preset}: {j} overshoots by more than the seam"
            );
        }
        let (_, rep2) = repair_loops(
            &looped,
            &LoopRepair {
                clips: vec!["Gallop".into()],
                fraction: 0.2,
                translation: TranslationMode::parse("keep-travel", None)
                    .unwrap_or_else(|e| unreachable!("{e}")),
            },
        )
        .unwrap_or_else(|e| unreachable!("{e}"));
        let seam = rep2
            .get("clips")
            .and_then(Json::as_arr)
            .and_then(|a| a.first())
            .and_then(|c| c.get("max_translation_seam_before"))
            .and_then(Json::as_f64)
            .unwrap_or(f64::NAN);
        assert!(
            seam < 1e-4,
            "{preset}: a second pass still sees a {seam} m seam"
        );
        assert!(validate_glb_bytes(&looped, GlbValidationMode::StrictLampiao).valid);
    }
}

#[test]
fn a_gallop_cut_at_one_and_a_half_strides_is_reported_as_not_a_cycle() {
    let fit = fit_quadruped(&mesh(&horse(), 0.0, v(0.0, 0.0, 0.0)), None)
        .unwrap_or_else(|e| unreachable!("{e}"));
    let glb = skeleton_glb(&fit.rig, &export_profiles::lampiao_gltf());
    // Phase 0.5 at the end of the clip: every leg is half a cycle out (its end key is the mirror of its first).
    let legs = [("hind_thigh.l", 0.2f32), ("front_arm.r", -0.25)];
    let mut clip = add_gait(
        &glb,
        &Gait {
            name: "Armature|Gallop",
            yaw0: 0.0,
            legs: &legs,
            bob: 0.0,
            bobs_per_cycle: 1.0,
            end_lift: 0.0,
            leg_drift_deg: 0.0,
        },
    );
    // Re-time: 1.5 strides squeezed into the 25 keys would need new samples; instead cut a whole-cycle clip so its
    // last key sits half a stride away, by overwriting the last key of each leg with its mid-cycle value.
    let json_len = u32::from_le_bytes([clip[12], clip[13], clip[14], clip[15]]) as usize;
    let doc = json::parse(&String::from_utf8_lossy(&clip[20..20 + json_len]))
        .unwrap_or_else(|e| unreachable!("{e}"));
    let accessors = doc
        .get("accessors")
        .and_then(Json::as_arr)
        .cloned()
        .unwrap_or_default();
    let views = doc
        .get("bufferViews")
        .and_then(Json::as_arr)
        .cloned()
        .unwrap_or_default();
    let anim = doc
        .get("animations")
        .and_then(Json::as_arr)
        .and_then(|a| a.last().cloned())
        .unwrap_or(Json::Null);
    let samplers = anim
        .get("samplers")
        .and_then(Json::as_arr)
        .cloned()
        .unwrap_or_default();
    let idx = |j: &Json, k: &str| j.get(k).and_then(Json::as_f64).map_or(0, |x| x as usize);
    // Samplers 2 and 3 are the two legs (0 and 1 are the root).
    for s in &samplers[2..] {
        let acc = &accessors[idx(s, "output")];
        let base = 28 + json_len + idx(&views[idx(acc, "bufferView")], "byteOffset");
        let (mid, last) = (base + 16 * 12, base + 16 * 24);
        let mid_bytes: Vec<u8> = clip[mid..mid + 16].to_vec();
        clip[last..last + 16].copy_from_slice(&mid_bytes);
    }
    let lr = LoopRepair {
        clips: vec!["Gallop".into()],
        fraction: 0.2,
        translation: TranslationMode::Keep,
    };
    let (_, report) = repair_loops(&clip, &lr).unwrap_or_else(|e| unreachable!("{e}"));
    let not_cycle = report
        .get("clips")
        .and_then(Json::as_arr)
        .and_then(|a| a.first())
        .and_then(|c| c.get("channels_not_a_cycle"))
        .and_then(Json::as_f64)
        .unwrap_or(0.0);
    assert!(
        not_cycle >= 2.0,
        "both half-stride legs must be flagged: {report:?}"
    );
    let warnings = report
        .get("warnings")
        .and_then(Json::as_arr)
        .cloned()
        .unwrap_or_default();
    assert!(warnings.iter().any(|w| w
        .as_str()
        .is_some_and(|s| s.contains("not one whole cycle"))));
}
