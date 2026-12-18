// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Rig presets: Human, Dog, Horse, Bird, Empty (SPEC section 2).
//!
//! Presets are *initial reference-bone sets plus limb definitions* only.
//! "Universal" is an export skeleton type, not a rig preset (SPEC §2.1).
//! All coordinates assume a 1.8 m character facing -Y, up +Z, `.l` = +X.
//! Exact upstream bone names for Dog/Horse/Bird are unconfirmed [NC] in the
//! spec; the templates below are marked as inferred there and here.

use crate::mathx::{mirror_point, Vec3};
use crate::naming::mirror_name;
use crate::rigdef::{LimbDef, RefBone, RigDef};

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

fn limb(name: &str, kind: &str, count: u32) -> LimbDef {
    LimbDef {
        name: name.to_string(),
        kind: kind.to_string(),
        enabled: true,
        options: crate::json::Json::obj(vec![(
            "count".into(),
            crate::json::Json::num(count as f64),
        )]),
    }
}

struct Builder {
    bones: Vec<RefBone>,
}

impl Builder {
    fn new() -> Self {
        Builder { bones: Vec::new() }
    }
    fn add(&mut self, name: &str, head: Vec3, tail: Vec3, parent: Option<&str>, limb: &str) {
        self.bones.push(RefBone {
            name: name.to_string(),
            head,
            tail,
            parent: parent.map(|s| s.to_string()),
            limb: limb.to_string(),
        });
    }
    /// Add a left bone plus its mirrored right counterpart.
    fn add_pair(
        &mut self,
        left_name: &str,
        head: Vec3,
        tail: Vec3,
        parent: Option<&str>,
        limb: &str,
    ) {
        self.add(left_name, head, tail, parent, limb);
        let right_name = mirror_name(left_name);
        let right_parent = parent.map(mirror_name);
        self.add(
            &right_name,
            mirror_point(head),
            mirror_point(tail),
            right_parent.as_deref(),
            limb,
        );
    }
    fn chain(&mut self, segments: &[(&str, Vec3, Vec3)], parent: Option<&str>, limb: &str) {
        let mut prev: Option<String> = parent.map(|s| s.to_string());
        for (name, head, tail) in segments {
            self.add(name, *head, *tail, prev.as_deref(), limb);
            prev = Some(name.to_string());
        }
    }
}

/// Human preset (SPEC §2.4–2.7) with the default 3-segment spine.
pub fn human(name: &str) -> RigDef {
    human_with_spine_count(name, 3)
}

/// Human preset with a parameterized spine (SPEC §4.2: Spine 1–64).
/// `spine_count` is clamped to 1..=64. Segments interpolate evenly
/// between the navel (z=1.05) and the neck base (z=1.45).
pub fn human_with_spine_count(name: &str, spine_count: usize) -> RigDef {
    let spine_count = spine_count.clamp(1, 64);
    let mut b = Builder::new();

    // --- Spine / head -------------------------------------------------------
    b.add(
        "root_ref.x",
        v(0.0, 0.0, 0.95),
        v(0.0, 0.0, 1.05),
        None,
        "spine",
    );
    let spine_start = v(0.0, 0.0, 1.05);
    let spine_end = v(0.0, 0.0, 1.45);
    let mut prev = "root_ref.x".to_string();
    for i in 1..=spine_count {
        let bone = format!("spine_{i:02}_ref.x");
        let head = spine_start.lerp(spine_end, (i - 1) as f32 / spine_count as f32);
        let tail = spine_start.lerp(spine_end, i as f32 / spine_count as f32);
        b.add(&bone, head, tail, Some(&prev), "spine");
        prev = bone;
    }
    let last_spine = prev.clone();
    b.add(
        "neck_ref.x",
        v(0.0, 0.0, 1.45),
        v(0.0, 0.0, 1.53),
        Some(&last_spine),
        "head",
    );
    b.add(
        "head_ref.x",
        v(0.0, 0.0, 1.53),
        v(0.0, 0.0, 1.80),
        Some("neck_ref.x"),
        "head",
    );

    // --- Arms (left, then mirrored) -----------------------------------------
    b.add_pair(
        "shoulder_ref.l",
        v(0.05, 0.0, 1.42),
        v(0.20, 0.0, 1.40),
        Some(&last_spine),
        "arm",
    );
    b.add_pair(
        "arm_ref.l",
        v(0.20, 0.0, 1.40),
        v(0.32, 0.02, 1.10),
        Some("shoulder_ref.l"),
        "arm",
    );
    b.add_pair(
        "forearm_ref.l",
        v(0.32, 0.02, 1.10),
        v(0.36, -0.02, 0.84),
        Some("arm_ref.l"),
        "arm",
    );
    b.add_pair(
        "hand_ref.l",
        v(0.36, -0.02, 0.84),
        v(0.37, -0.03, 0.72),
        Some("forearm_ref.l"),
        "arm",
    );

    // --- Legs (left, then mirrored) ------------------------------------------
    b.add_pair(
        "thigh_ref.l",
        v(0.10, 0.0, 0.95),
        v(0.12, -0.01, 0.50),
        Some("root_ref.x"),
        "leg",
    );
    b.add_pair(
        "leg_ref.l",
        v(0.12, -0.01, 0.50),
        v(0.13, 0.0, 0.08),
        Some("thigh_ref.l"),
        "leg",
    );
    b.add_pair(
        "foot_ref.l",
        v(0.13, 0.0, 0.08),
        v(0.13, -0.18, 0.05),
        Some("leg_ref.l"),
        "leg",
    );
    b.add_pair(
        "toes_ref.l",
        v(0.13, -0.18, 0.05),
        v(0.13, -0.28, 0.04),
        Some("foot_ref.l"),
        "leg",
    );
    b.add_pair(
        "toes_end_ref.l",
        v(0.13, -0.28, 0.04),
        v(0.13, -0.33, 0.04),
        Some("toes_ref.l"),
        "leg",
    );
    b.add_pair(
        "foot_heel_ref.l",
        v(0.13, 0.05, 0.06),
        v(0.13, 0.10, 0.04),
        Some("foot_ref.l"),
        "leg",
    );
    b.add_pair(
        "foot_bank_01_ref.l",
        v(0.09, -0.18, 0.05),
        v(0.09, -0.10, 0.05),
        Some("foot_ref.l"),
        "leg",
    );
    b.add_pair(
        "foot_bank_02_ref.l",
        v(0.17, -0.18, 0.05),
        v(0.17, -0.10, 0.05),
        Some("foot_ref.l"),
        "leg",
    );

    // --- Fingers (left, then mirrored) ---------------------------------------
    add_fingers(&mut b, 'l');
    add_fingers(&mut b, 'r');

    // --- Facial references ----------------------------------------------------
    add_facial_refs(&mut b);

    let mut rig = RigDef::new(name, "human");
    rig.bones = b.bones;
    rig.limbs = vec![
        limb("Spine", "spine", spine_count as u32),
        limb("Head", "head", 1),
        limb("Arm L", "arm", 1),
        limb("Arm R", "arm", 1),
        limb("Leg L", "leg", 1),
        limb("Leg R", "leg", 1),
        limb("Fingers L", "fingers", 5),
        limb("Fingers R", "fingers", 5),
    ];
    rig
}

fn add_fingers(b: &mut Builder, side: char) {
    let sgn = if side == 'l' { 1.0f32 } else { -1.0f32 };
    let suffix = format!(".{side}");
    // Palm end (hand_ref tail), left side coordinates before mirroring.
    let palm = v(0.37 * sgn, -0.03, 0.72);
    // (finger, base offset from palm, direction, segment lengths)
    let fingers: [(&str, Vec3, Vec3, [f32; 3]); 5] = [
        (
            "thumb",
            v(-0.03 * sgn, -0.03, 0.06),
            v(-0.4 * sgn, -0.6, -1.0),
            [0.035, 0.030, 0.025],
        ),
        (
            "index",
            v(-0.045 * sgn, 0.0, 0.0),
            v(-0.15 * sgn, -0.05, -1.0),
            [0.040, 0.032, 0.026],
        ),
        (
            "middle",
            v(-0.015 * sgn, 0.0, 0.005),
            v(0.0, -0.03, -1.0),
            [0.045, 0.036, 0.028],
        ),
        (
            "ring",
            v(0.015 * sgn, 0.0, 0.0),
            v(0.10 * sgn, -0.03, -1.0),
            [0.042, 0.034, 0.027],
        ),
        (
            "pinky",
            v(0.045 * sgn, 0.0, -0.005),
            v(0.20 * sgn, -0.03, -1.0),
            [0.034, 0.027, 0.022],
        ),
    ];
    for (finger, offset, dir, lengths) in fingers {
        let dir = dir.normalized();
        let mut joint = palm + offset;
        let mut parent = format!("hand_ref{suffix}");
        for (i, len) in lengths.iter().enumerate() {
            let ref_name = if i == 0 && finger != "thumb" {
                format!("{finger}1_base_ref{suffix}")
            } else {
                format!("{finger}{}_ref{suffix}", i + 1)
            };
            let tail = joint + dir * *len;
            b.add(&ref_name, joint, tail, Some(&parent), "fingers");
            parent = ref_name;
            joint = tail;
        }
    }
}

fn add_facial_refs(b: &mut Builder) {
    let head_parent = Some("head_ref.x");
    // Eyes (globes) and brow ridges, per side.
    b.add_pair(
        "eye_ref.l",
        v(0.035, -0.06, 1.66),
        v(0.035, -0.10, 1.66),
        head_parent,
        "facial",
    );
    b.add_pair(
        "brow_ref.l",
        v(0.035, -0.085, 1.73),
        v(0.070, -0.080, 1.735),
        head_parent,
        "facial",
    );
    b.add_pair(
        "eyelid_top_ref.l",
        v(0.035, -0.085, 1.70),
        v(0.035, -0.075, 1.705),
        head_parent,
        "facial",
    );
    b.add_pair(
        "eyelid_bot_ref.l",
        v(0.035, -0.085, 1.625),
        v(0.035, -0.075, 1.620),
        head_parent,
        "facial",
    );
    b.add_pair(
        "cheek_push_ref.l",
        v(0.055, -0.07, 1.62),
        v(0.060, -0.09, 1.62),
        head_parent,
        "facial",
    );
    b.add_pair(
        "lips_corner_ref.l",
        v(0.035, -0.095, 1.575),
        v(0.045, -0.090, 1.575),
        head_parent,
        "facial",
    );
    // Center facial references.
    b.add(
        "jawbone_ref.x",
        v(0.0, -0.01, 1.58),
        v(0.0, -0.06, 1.50),
        head_parent,
        "facial",
    );
    b.add(
        "lips_top_ref.x",
        v(0.0, -0.095, 1.59),
        v(0.0, -0.100, 1.595),
        head_parent,
        "facial",
    );
    b.add(
        "lips_bottom_ref.x",
        v(0.0, -0.095, 1.560),
        v(0.0, -0.100, 1.555),
        head_parent,
        "facial",
    );
    b.add(
        "eye_offset_ref.x",
        v(0.0, -0.05, 1.66),
        v(0.0, -0.20, 1.66),
        head_parent,
        "facial",
    );
}

/// Quadruped template shared by Dog and Horse (SPEC §2.8.1, inferred [I]).
fn quadruped(name: &str, preset: &str, scale: f32, spine_count: u32, tail_count: u32) -> RigDef {
    let mut b = Builder::new();
    let p = |x: f32, y: f32, z: f32| v(x * scale, y * scale, z * scale);

    // Spine from rear (y+) to front (y-), neck rising to the head.
    let mut spine_pts: Vec<Vec3> = Vec::new();
    for i in 0..=spine_count {
        let t = i as f32 / spine_count as f32;
        let y = 0.55 + (-0.35 - 0.55) * t;
        let z = 1.02 + (1.06 - 1.02) * t;
        spine_pts.push(p(0.0, y, z));
    }
    b.add("root_ref.x", spine_pts[0], spine_pts[1], None, "spine");
    let mut prev = "root_ref.x".to_string();
    for i in 1..spine_count as usize {
        let bone = format!("spine_{:02}_ref.x", i);
        b.add(&bone, spine_pts[i], spine_pts[i + 1], Some(&prev), "spine");
        prev = bone;
    }
    let chest = prev.clone();
    b.add(
        "neck_ref.x",
        spine_pts[spine_count as usize],
        p(0.0, -0.52, 1.24),
        Some(&chest),
        "head",
    );
    b.add(
        "head_ref.x",
        p(0.0, -0.52, 1.24),
        p(0.0, -0.78, 1.18),
        Some("neck_ref.x"),
        "head",
    );

    // Front legs.
    b.add_pair(
        "front_shoulder_ref.l",
        p(0.16, -0.28, 1.02),
        p(0.18, -0.28, 0.85),
        Some(&chest),
        "leg",
    );
    b.add_pair(
        "front_arm_ref.l",
        p(0.18, -0.28, 0.85),
        p(0.19, -0.27, 0.50),
        Some("front_shoulder_ref.l"),
        "leg",
    );
    b.add_pair(
        "front_forearm_ref.l",
        p(0.19, -0.27, 0.50),
        p(0.19, -0.29, 0.10),
        Some("front_arm_ref.l"),
        "leg",
    );
    b.add_pair(
        "front_foot_ref.l",
        p(0.19, -0.29, 0.10),
        p(0.19, -0.40, 0.05),
        Some("front_forearm_ref.l"),
        "leg",
    );
    b.add_pair(
        "front_toes_ref.l",
        p(0.19, -0.40, 0.05),
        p(0.19, -0.48, 0.04),
        Some("front_foot_ref.l"),
        "leg",
    );

    // Hind legs (thigh angled forward to the knee, then back down).
    b.add_pair(
        "hind_thigh_ref.l",
        p(0.18, 0.42, 1.0),
        p(0.20, 0.28, 0.58),
        Some("root_ref.x"),
        "leg",
    );
    b.add_pair(
        "hind_leg_ref.l",
        p(0.20, 0.28, 0.58),
        p(0.20, 0.48, 0.14),
        Some("hind_thigh_ref.l"),
        "leg",
    );
    b.add_pair(
        "hind_foot_ref.l",
        p(0.20, 0.48, 0.14),
        p(0.20, 0.40, 0.05),
        Some("hind_leg_ref.l"),
        "leg",
    );
    b.add_pair(
        "hind_toes_ref.l",
        p(0.20, 0.40, 0.05),
        p(0.20, 0.32, 0.04),
        Some("hind_foot_ref.l"),
        "leg",
    );

    // Tail.
    let mut prev = "root_ref.x".to_string();
    let mut tail_pt = spine_pts[0];
    for i in 1..=tail_count {
        let bone = format!("tail_{:02}_ref.x", i);
        let next = p(0.0, 0.55 + 0.22 * i as f32, 1.04 + 0.10 * i as f32);
        b.add(&bone, tail_pt, next, Some(&prev), "tail");
        prev = bone;
        tail_pt = next;
    }

    // Ears + minimal facial references (muzzle controller on by default).
    b.add_pair(
        "ear_01_ref.l",
        p(0.07, -0.55, 1.32),
        p(0.09, -0.53, 1.48),
        Some("head_ref.x"),
        "ears",
    );
    b.add_pair(
        "ear_02_ref.l",
        p(0.09, -0.53, 1.48),
        p(0.10, -0.52, 1.60),
        Some("ear_01_ref.l"),
        "ears",
    );
    b.add_pair(
        "eye_ref.l",
        p(0.08, -0.68, 1.22),
        p(0.09, -0.72, 1.22),
        Some("head_ref.x"),
        "facial",
    );
    b.add(
        "jawbone_ref.x",
        p(0.0, -0.62, 1.16),
        p(0.0, -0.78, 1.10),
        Some("head_ref.x"),
        "facial",
    );

    let mut rig = RigDef::new(name, preset);
    rig.bones = b.bones;
    rig.limbs = vec![
        limb("Spine", "spine", spine_count),
        limb("Head", "head", 1),
        limb("Front Leg L", "leg", 1),
        limb("Front Leg R", "leg", 1),
        limb("Hind Leg L", "leg", 1),
        limb("Hind Leg R", "leg", 1),
        limb("Tail", "tail", tail_count),
        limb("Ears", "ears", 2),
    ];
    rig
}

pub fn dog(name: &str) -> RigDef {
    quadruped(name, "dog", 0.62, 3, 4)
}

pub fn horse(name: &str) -> RigDef {
    quadruped(name, "horse", 1.55, 4, 5)
}

/// Bird template (SPEC §2.8.2, inferred [I]).
pub fn bird(name: &str) -> RigDef {
    let mut b = Builder::new();
    b.add(
        "root_ref.x",
        v(0.0, 0.25, 0.90),
        v(0.0, 0.05, 1.02),
        None,
        "spine",
    );
    b.add(
        "spine_01_ref.x",
        v(0.0, 0.05, 1.02),
        v(0.0, -0.12, 1.16),
        Some("root_ref.x"),
        "spine",
    );
    b.add(
        "spine_02_ref.x",
        v(0.0, -0.12, 1.16),
        v(0.0, -0.20, 1.28),
        Some("spine_01_ref.x"),
        "spine",
    );
    // Long neck (Spline IK candidate limb).
    b.chain(
        &[
            ("neck_01_ref.x", v(0.0, -0.20, 1.28), v(0.0, -0.26, 1.45)),
            ("neck_02_ref.x", v(0.0, -0.26, 1.45), v(0.0, -0.30, 1.62)),
            ("neck_03_ref.x", v(0.0, -0.30, 1.62), v(0.0, -0.32, 1.76)),
        ],
        Some("spine_02_ref.x"),
        "spline",
    );
    b.add(
        "head_ref.x",
        v(0.0, -0.32, 1.76),
        v(0.0, -0.40, 1.88),
        Some("neck_03_ref.x"),
        "head",
    );
    b.add_pair(
        "eye_ref.l",
        v(0.035, -0.36, 1.82),
        v(0.05, -0.38, 1.82),
        Some("head_ref.x"),
        "facial",
    );
    b.add(
        "jawbone_ref.x",
        v(0.0, -0.36, 1.80),
        v(0.0, -0.46, 1.78),
        Some("head_ref.x"),
        "facial",
    );

    // Wings: Arm variant with feathers (folded pose at rest).
    b.add_pair(
        "wing_shoulder_ref.l",
        v(0.06, -0.08, 1.18),
        v(0.16, -0.08, 1.14),
        Some("spine_02_ref.x"),
        "wings",
    );
    b.add_pair(
        "wing_arm_ref.l",
        v(0.16, -0.08, 1.14),
        v(0.48, -0.04, 1.04),
        Some("wing_shoulder_ref.l"),
        "wings",
    );
    b.add_pair(
        "wing_forearm_ref.l",
        v(0.48, -0.04, 1.04),
        v(0.55, 0.28, 0.78),
        Some("wing_arm_ref.l"),
        "wings",
    );
    b.add_pair(
        "wing_hand_ref.l",
        v(0.55, 0.28, 0.78),
        v(0.52, 0.48, 0.62),
        Some("wing_forearm_ref.l"),
        "wings",
    );
    for i in 1..=3 {
        let x = 0.50 + 0.03 * i as f32;
        b.add_pair(
            &format!("feather_{:02}_ref.l", i),
            v(x, 0.10 + 0.12 * i as f32, 0.92 - 0.08 * i as f32),
            v(x + 0.02, 0.24 + 0.12 * i as f32, 0.70 - 0.08 * i as f32),
            Some("wing_forearm_ref.l"),
            "wings",
        );
    }

    // Legs + feet.
    b.add_pair(
        "thigh_ref.l",
        v(0.08, 0.0, 0.88),
        v(0.09, -0.03, 0.45),
        Some("root_ref.x"),
        "leg",
    );
    b.add_pair(
        "leg_ref.l",
        v(0.09, -0.03, 0.45),
        v(0.09, -0.04, 0.08),
        Some("thigh_ref.l"),
        "leg",
    );
    b.add_pair(
        "foot_ref.l",
        v(0.09, -0.04, 0.08),
        v(0.09, -0.16, 0.05),
        Some("leg_ref.l"),
        "leg",
    );
    b.add_pair(
        "toes_ref.l",
        v(0.09, -0.16, 0.05),
        v(0.09, -0.27, 0.04),
        Some("foot_ref.l"),
        "leg",
    );

    // Tail feathers as a short tail chain.
    b.chain(
        &[
            ("tail_01_ref.x", v(0.0, 0.25, 0.92), v(0.0, 0.45, 1.02)),
            ("tail_02_ref.x", v(0.0, 0.45, 1.02), v(0.0, 0.62, 1.08)),
        ],
        Some("root_ref.x"),
        "tail",
    );

    let mut rig = RigDef::new(name, "bird");
    rig.bones = b.bones;
    rig.limbs = vec![
        limb("Spine", "spine", 2),
        limb("Neck (Spline)", "spline", 3),
        limb("Head", "head", 1),
        limb("Wing L", "wings", 1),
        limb("Wing R", "wings", 1),
        limb("Leg L", "leg", 1),
        limb("Leg R", "leg", 1),
        limb("Tail", "tail", 2),
    ];
    rig
}

/// Lightweight 2D planar stickman / cutout preset (14 bones in the XZ plane, y = 0).
///
/// Bones strictly satisfy the topological invariant `parent_index < bone_index` so
/// single-pass forward kinematics and 2D linear blend skinning work without sorting.
pub fn stickman_2d(name: &str) -> RigDef {
    let mut b = Builder::new();
    // Spine and head chain (indices 0..=5).
    b.add(
        "root_ref.x",
        v(0.0, 0.0, 0.0),
        v(0.0, 0.0, 0.08),
        None,
        "spine",
    );
    b.add(
        "pelvis_ref.x",
        v(0.0, 0.0, 0.90),
        v(0.0, 0.0, 1.02),
        Some("root_ref.x"),
        "spine",
    );
    b.add(
        "spine_ref.x",
        v(0.0, 0.0, 1.02),
        v(0.0, 0.0, 1.24),
        Some("pelvis_ref.x"),
        "spine",
    );
    b.add(
        "chest_ref.x",
        v(0.0, 0.0, 1.24),
        v(0.0, 0.0, 1.44),
        Some("spine_ref.x"),
        "spine",
    );
    b.add(
        "neck_ref.x",
        v(0.0, 0.0, 1.44),
        v(0.0, 0.0, 1.54),
        Some("chest_ref.x"),
        "head",
    );
    b.add(
        "head_ref.x",
        v(0.0, 0.0, 1.54),
        v(0.0, 0.0, 1.78),
        Some("neck_ref.x"),
        "head",
    );

    // Planar arms in XZ (y = 0, indices 6..=9).
    b.add_pair(
        "arm_u_ref.l",
        v(0.16, 0.0, 1.40),
        v(0.42, 0.0, 1.38),
        Some("chest_ref.x"),
        "arm",
    );
    b.add_pair(
        "arm_l_ref.l",
        v(0.42, 0.0, 1.38),
        v(0.68, 0.0, 1.34),
        Some("arm_u_ref.l"),
        "arm",
    );

    // Planar legs in XZ (y = 0, indices 10..=13).
    b.add_pair(
        "leg_u_ref.l",
        v(0.10, 0.0, 0.90),
        v(0.12, 0.0, 0.48),
        Some("pelvis_ref.x"),
        "leg",
    );
    b.add_pair(
        "leg_l_ref.l",
        v(0.12, 0.0, 0.48),
        v(0.12, 0.0, 0.02),
        Some("leg_u_ref.l"),
        "leg",
    );

    let mut rig = RigDef::new(name, "stickman_2d");
    rig.bones = b.bones;
    rig.facial.enabled = false;
    rig.facial.features.clear();
    rig.limbs = vec![
        limb("Spine", "spine", 3),
        limb("Head", "head", 1),
        limb("Arm L", "arm", 1),
        limb("Arm R", "arm", 1),
        limb("Leg L", "leg", 1),
        limb("Leg R", "leg", 1),
    ];
    rig
}

/// Empty preset: only `root_ref.x` (plus host-side `c_pos`/`c_traj`).
pub fn empty(name: &str) -> RigDef {
    let mut rig = RigDef::new(name, "empty");
    rig.bones.push(RefBone {
        name: "root_ref.x".into(),
        head: v(0.0, 0.0, 0.95),
        tail: v(0.0, 0.0, 1.05),
        parent: None,
        limb: "spine".into(),
    });
    rig.limbs = vec![];
    rig
}

pub fn by_name(preset: &str, name: &str) -> Result<RigDef, String> {
    match preset {
        "human" => Ok(human(name)),
        "dog" => Ok(dog(name)),
        "horse" => Ok(horse(name)),
        "bird" => Ok(bird(name)),
        "stickman_2d" => Ok(stickman_2d(name)),
        "empty" => Ok(empty(name)),
        other => Err(format!(
            "unknown preset '{other}' (expected human|dog|horse|bird|stickman_2d|empty)"
        )),
    }
}

pub const PRESET_NAMES: [&str; 6] = ["human", "dog", "horse", "bird", "stickman_2d", "empty"];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::naming::{is_reference, mirror_name};

    #[test]
    fn all_presets_validate() {
        for preset in PRESET_NAMES {
            let rig = by_name(preset, "t").unwrap();
            let errors = rig.validate();
            assert!(errors.is_empty(), "{preset}: {errors:?}");
            assert!(!rig.bones.is_empty(), "{preset} has no bones");
        }
    }

    #[test]
    fn human_is_mirror_symmetric() {
        let rig = human("t");
        let names: std::collections::HashSet<&str> =
            rig.bones.iter().map(|b| b.name.as_str()).collect();
        for bone in &rig.bones {
            if bone.name.ends_with(".l") {
                let mirrored = mirror_name(&bone.name);
                assert!(
                    names.contains(mirrored.as_str()),
                    "missing mirror of {}",
                    bone.name
                );
            }
            if let Some(parent) = &bone.parent {
                assert!(names.contains(parent.as_str()), "parent {parent} missing");
            }
        }
    }

    #[test]
    fn human_has_expected_refs() {
        let rig = human("t");
        for expected in [
            "root_ref.x",
            "spine_03_ref.x",
            "neck_ref.x",
            "head_ref.x",
            "arm_ref.l",
            "forearm_ref.r",
            "thigh_ref.l",
            "foot_ref.r",
            "thumb1_ref.l",
            "index1_base_ref.l",
            "pinky3_ref.r",
            "jawbone_ref.x",
        ] {
            assert!(rig.bone(expected).is_some(), "missing {expected}");
            assert!(is_reference(expected));
        }
    }

    #[test]
    fn preset_bone_inventory_counts() {
        // E-01 inventory lock: reference bone counts per preset template.
        assert_eq!(human("t").bones.len(), 76);
        assert_eq!(dog("t").bones.len(), 34);
        assert_eq!(horse("t").bones.len(), 36);
        assert_eq!(bird("t").bones.len(), 34);
        assert_eq!(stickman_2d("t").bones.len(), 14);
        assert_eq!(empty("t").bones.len(), 1);
    }

    #[test]
    fn stickman_2d_is_planar_and_topologically_ordered() {
        let rig = stickman_2d("hero2d");
        assert!(rig.validate().is_empty(), "{:?}", rig.validate());
        assert!(rig.is_topologically_ordered());
        for b in &rig.bones {
            assert_eq!(b.head.y, 0.0, "{} head not in XZ plane", b.name);
            assert_eq!(b.tail.y, 0.0, "{} tail not in XZ plane", b.name);
        }
        let deform = crate::skeleton::derive_deform_bones(&rig);
        assert_eq!(deform.len(), 14);
        let idx: std::collections::HashMap<&str, usize> = deform
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        for (i, b) in deform.iter().enumerate() {
            if let Some(p) = &b.parent {
                assert!(
                    idx[p.as_str()] < i,
                    "deform bone {} violates parent < idx",
                    b.name
                );
            }
        }
        let report = crate::audit::audit_rig(&rig, None);
        assert_eq!(report.score, 100, "{:?}", report.gates);
    }

    #[test]
    fn unknown_preset_rejected() {
        assert!(by_name("spider", "t").is_err());
    }
}
