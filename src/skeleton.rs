// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Skeleton derivation from a `RigDef` (SPEC sections 2.5–2.7, 4.1).
//!
//! This is the Rust-native representation of "Match to Rig": given the
//! reference bones it derives the deform skeleton (with `_stretch`/`_twist`
//! bones), the control-bone list, and the IK definitions a host application
//! (Blender via its Python API, or any glTF pipeline) realizes as bones,
//! constraints, and drivers.

use crate::mathx::Vec3;
use crate::naming::{control_name, split_side, strip_ref};
use crate::rigdef::{RefBone, RigDef};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoneKind {
    Reference,
    Deform,
    Control,
    Internal,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SkeletonBone {
    pub name: String,
    pub parent: Option<String>,
    pub head: Vec3,
    pub tail: Vec3,
    pub use_deform: bool,
    pub kind: BoneKind,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IkDef {
    /// Upper control bone carrying the IK constraint chain root.
    pub chain_root: String,
    /// Second chain bone (lower), if any.
    pub chain_bone: Option<String>,
    pub target: String,
    pub pole: String,
    pub chain_count: usize,
}

fn base_of(ref_name: &str) -> String {
    let (base, _) = split_side(&strip_ref(ref_name));
    base.strip_suffix("_base").unwrap_or(&base).to_string()
}

/// Primary deform bone name for a reference bone (without twist extras).
pub fn deform_name_for_ref(ref_name: &str) -> String {
    let base = base_of(ref_name);
    let (_, side) = split_side(&strip_ref(ref_name));
    let mapped = match base.as_str() {
        "arm" => "arm_stretch",
        "forearm" => "forearm_stretch",
        "thigh" => "thigh_stretch",
        "leg" => "leg_stretch",
        "toes" => "toes_01",
        other => other,
    };
    format!("{mapped}{side}")
}

fn side_suffix(name: &str) -> String {
    let (_, side) = split_side(name);
    side
}

/// Deform parent for a primary deform bone, given the ref parent's deform.
fn deform_parent(ref_bone: &RefBone, ref_to_deform: &HashMap<String, String>) -> Option<String> {
    let deform = deform_name_for_ref(&ref_bone.name);
    let base = base_of(&ref_bone.name);
    let side = side_suffix(&deform);
    let parent_deform = ref_bone
        .parent
        .as_ref()
        .and_then(|p| ref_to_deform.get(p).cloned());

    match base.as_str() {
        "arm" => Some(format!("shoulder{side}")),
        "forearm" => Some(format!("arm_stretch{side}")),
        "hand" => Some(format!("forearm_stretch{side}")),
        "thigh" => Some("root.x".to_string()),
        "leg" => Some(format!("thigh_stretch{side}")),
        "foot" => Some(format!("leg_stretch{side}")),
        "toes" => Some(format!("foot{side}")),
        _ if is_finger_base(&base) => Some(format!("hand{side}")),
        _ => parent_deform,
    }
}

fn is_finger_base(base: &str) -> bool {
    ["thumb", "index", "middle", "ring", "pinky"]
        .iter()
        .any(|f| base == format!("{f}1"))
}

/// Reference bones that are guides only and never become deform bones.
fn is_guide_ref(ref_bone: &RefBone) -> bool {
    if ref_bone.limb == "facial" {
        return true; // facial deform bones come from the facial builder
    }
    let name = &ref_bone.name;
    name.contains("_bank_") || name.contains("_heel_ref") || name.contains("eye_offset")
}

/// Derive the deform skeleton (SPEC §2.5) from the reference bones.
pub fn derive_deform_bones(rig: &RigDef) -> Vec<SkeletonBone> {
    // Pass 1: ref -> primary deform name.
    let mut ref_to_deform: HashMap<String, String> = HashMap::new();
    for b in &rig.bones {
        if !is_guide_ref(b) {
            ref_to_deform.insert(b.name.clone(), deform_name_for_ref(&b.name));
        }
    }

    let mut out: Vec<SkeletonBone> = Vec::new();
    let mut finger_prev: HashMap<String, String> = HashMap::new();
    for b in &rig.bones {
        if is_guide_ref(b) {
            continue;
        }
        let base = base_of(&b.name);
        let side = side_suffix(&b.name);
        let deform = deform_name_for_ref(&b.name);
        let mut parent = deform_parent(b, &ref_to_deform);

        // Finger chains: phalanx 2/3 parent to the previous phalanx.
        let finger_root = ["thumb", "index", "middle", "ring", "pinky"]
            .iter()
            .find(|f| base.starts_with(**f));
        if let Some(finger) = finger_root {
            let phalanx: u32 = base[finger.len()..].parse().unwrap_or(1);
            if phalanx > 1 {
                if let Some(prev) = finger_prev.get(&format!("{finger}{side}")) {
                    parent = Some(prev.clone());
                }
            }
            finger_prev.insert(format!("{finger}{side}"), deform.clone());
        }

        out.push(SkeletonBone {
            name: deform.clone(),
            parent,
            head: b.head,
            tail: b.tail,
            use_deform: true,
            kind: BoneKind::Deform,
        });

        // Twist extras: forearm (from forearm_stretch) and thigh (from root,
        // spanning the proximal part of the thigh) and leg (distal).
        let seg = b.tail - b.head;
        match base.as_str() {
            "forearm" => out.push(SkeletonBone {
                name: format!("forearm_twist{side}"),
                parent: Some(deform.clone()),
                head: b.head + seg * 0.10,
                tail: b.head + seg * 0.60,
                use_deform: true,
                kind: BoneKind::Deform,
            }),
            "thigh" => out.push(SkeletonBone {
                name: format!("thigh_twist{side}"),
                parent: Some("root.x".to_string()),
                head: b.head,
                tail: b.head + seg * 0.45,
                use_deform: true,
                kind: BoneKind::Deform,
            }),
            "leg" => out.push(SkeletonBone {
                name: format!("leg_twist{side}"),
                parent: Some(deform.clone()),
                head: b.head + seg * 0.40,
                tail: b.tail,
                use_deform: true,
                kind: BoneKind::Deform,
            }),
            _ => {}
        }
    }

    // Shoulder twist-offset compensation deform bones (SPEC §2.5/§2.6 list
    // `c_arm_twist_offset` in both tables; we model it as a deform bone).
    let mut extras = Vec::new();
    for bone in &out {
        if bone.name.starts_with("arm_stretch") {
            let side = side_suffix(&bone.name);
            let seg = bone.tail - bone.head;
            extras.push(SkeletonBone {
                name: format!("c_arm_twist_offset{side}"),
                parent: Some(format!("shoulder{side}")),
                head: bone.head,
                tail: bone.head + seg * 0.5,
                use_deform: true,
                kind: BoneKind::Deform,
            });
        }
    }
    out.extend(extras);
    out
}

/// Derive the control-bone list (SPEC §2.6–2.7).
///
/// Human: full IK/FK layout. Other presets: a mirrored FK control chain
/// (`c_<deform>`) per deform bone — hosts add IK per limb as needed.
pub fn derive_control_bones(rig: &RigDef, deform: &[SkeletonBone]) -> Vec<SkeletonBone> {
    if rig.preset == "human" {
        return human_controls(rig, deform);
    }
    let mut out = Vec::new();
    // Global controls.
    let root_head = deform
        .iter()
        .find(|b| b.name == "root.x")
        .map(|b| b.head)
        .unwrap_or(Vec3::new(0.0, 0.0, 0.0));
    out.push(ctrl(
        "c_pos",
        None,
        root_head - Vec3::new(0.0, 0.0, root_head.z),
        root_head,
    ));
    out.push(ctrl(
        "c_traj",
        Some("c_pos".into()),
        root_head,
        root_head + Vec3::new(0.0, 0.0, 0.1),
    ));
    let mut control_parent: HashMap<String, String> = HashMap::new();
    for b in deform {
        if b.name.starts_with("c_arm_twist_offset") {
            continue;
        }
        let cname = control_name(&b.name);
        let parent = match (&b.parent, b.name.as_str()) {
            (_, "root.x") => Some("c_traj".to_string()),
            (Some(p), _) => Some(control_name(p)),
            (None, _) => Some("c_pos".to_string()),
        };
        control_parent.insert(b.name.clone(), cname.clone());
        out.push(ctrl(&cname, parent, b.head, b.tail));
    }
    out.extend(quadruped_leg_controls(rig));
    out
}

/// One quadruped leg family: the reference stems of its upper, lower, foot and toes bones.
#[derive(Debug, Clone, Copy)]
pub struct QuadrupedLegStems {
    /// `front` or `hind`.
    pub label: &'static str,
    pub upper: &'static str,
    pub lower: &'static str,
    pub foot: &'static str,
    pub toes: &'static str,
    /// Direction the middle joint bends toward when the chain is straight: the elbow points back (+Y), the stifle
    /// (hind knee) points forward (-Y).
    pub fallback_bend: Vec3,
}

/// Front and hind leg layout of the Dog/Horse templates (`front_arm -> front_forearm -> front_foot`,
/// `hind_thigh -> hind_leg -> hind_foot`).
pub const QUADRUPED_LEGS: [QuadrupedLegStems; 2] = [
    QuadrupedLegStems {
        label: "front",
        upper: "front_arm",
        lower: "front_forearm",
        foot: "front_foot",
        toes: "front_toes",
        fallback_bend: Vec3::new(0.0, 1.0, 0.0),
    },
    QuadrupedLegStems {
        label: "hind",
        upper: "hind_thigh",
        lower: "hind_leg",
        foot: "hind_foot",
        toes: "hind_toes",
        fallback_bend: Vec3::new(0.0, -1.0, 0.0),
    },
];

/// True when the rig has the four quadruped legs (any preset name: dog, horse, or a custom template).
pub fn is_quadruped(rig: &RigDef) -> bool {
    QUADRUPED_LEGS.iter().all(|leg| {
        ["l", "r"].iter().all(|s| {
            [leg.upper, leg.lower, leg.foot]
                .iter()
                .all(|stem| ref_bone(rig, &format!("{stem}_ref.{s}")).is_some())
        })
    })
}

/// IK pole anchor in the bend plane of a leg: the middle joint pushed away from the root-to-end line, with the
/// lateral (X) component dropped so the pole stays in the sagittal plane. Unlike [`pole_anchor`] this has no fixed
/// backward bias, so a hind knee that bends forward gets its pole in front of it. A straight chain uses
/// `fallback_dir`.
pub fn bend_pole_anchor(
    joint: Vec3,
    chain_start: Vec3,
    chain_end: Vec3,
    fallback_dir: Vec3,
) -> Vec3 {
    let axis = chain_end - chain_start;
    let len = axis.length();
    let foot_of_joint = if len < 1e-6 {
        chain_start
    } else {
        let t = (joint - chain_start).dot(axis) / (len * len);
        chain_start + axis * t
    };
    let mut away = joint - foot_of_joint;
    away.x = 0.0;
    let dir = if away.length() < 1e-3 * len.max(1e-3) {
        fallback_dir.normalized()
    } else {
        away.normalized()
    };
    let reach = ((joint - chain_start).length() + (chain_end - joint).length()) * 0.5;
    joint + dir * reach.max(0.05)
}

/// IK chain, foot target, toes and pole controls for the four legs of a quadruped rig (empty for other rigs). The
/// FK controls (`c_<deform>`) stay; these are added beside them and blended by the `c_<upper>_ik` switch.
fn quadruped_leg_controls(rig: &RigDef) -> Vec<SkeletonBone> {
    let mut out = Vec::new();
    if !is_quadruped(rig) {
        return out;
    }
    for leg in QUADRUPED_LEGS {
        for side in ["l", "r"] {
            let s = format!(".{side}");
            let (u_h, u_t, u_parent) = seg(rig, &format!("{}_ref{s}", leg.upper));
            let (l_h, l_t, _) = seg(rig, &format!("{}_ref{s}", leg.lower));
            let (f_h, f_t, _) = seg(rig, &format!("{}_ref{s}", leg.foot));
            let chain_parent = u_parent
                .map(|p| control_name(&deform_name_for_ref(&p)))
                .unwrap_or_else(|| "c_traj".into());
            let upper_ik = format!("c_{}_ik{s}", leg.upper);
            let foot_ik = format!("c_{}_ik{s}", leg.foot);
            out.push(ctrl(&upper_ik, Some(chain_parent), u_h, u_t));
            out.push(ctrl(
                &format!("c_{}_ik{s}", leg.lower),
                Some(upper_ik.clone()),
                l_h,
                l_t,
            ));
            out.push(ctrl(&foot_ik, Some("c_traj".into()), f_h, f_t));
            if let Some(toes) = ref_bone(rig, &format!("{}_ref{s}", leg.toes)) {
                out.push(ctrl(
                    &format!("c_{}_ik{s}", leg.toes),
                    Some(foot_ik.clone()),
                    toes.head,
                    toes.tail,
                ));
            }
            let pole = bend_pole_anchor(u_t, u_h, l_t, leg.fallback_bend);
            let pole_len = ((u_t - u_h).length() * 0.15).max(0.02);
            out.push(ctrl(
                &format!("c_{}_leg_pole{s}", leg.label),
                Some(foot_ik),
                pole,
                pole + Vec3::new(0.0, 0.0, pole_len),
            ));
        }
    }
    out
}

/// Deform bone -> (FK control, IK control, IK/FK switch bone) for the quadruped legs, so hosts do not have to infer
/// it from human names. Empty for non-quadruped rigs.
pub fn quadruped_fk_ik_sources(rig: &RigDef) -> Vec<(String, String, String, String)> {
    let mut out = Vec::new();
    if !is_quadruped(rig) {
        return out;
    }
    for leg in QUADRUPED_LEGS {
        for side in ["l", "r"] {
            let s = format!(".{side}");
            let switch = format!("c_{}_ik{s}", leg.upper);
            for stem in [leg.upper, leg.lower, leg.foot, leg.toes] {
                if ref_bone(rig, &format!("{stem}_ref{s}")).is_none() {
                    continue;
                }
                let deform = deform_name_for_ref(&format!("{stem}_ref{s}"));
                out.push((
                    deform.clone(),
                    control_name(&deform),
                    format!("c_{stem}_ik{s}"),
                    switch.clone(),
                ));
            }
        }
    }
    out
}

fn ctrl(name: &str, parent: Option<String>, head: Vec3, tail: Vec3) -> SkeletonBone {
    SkeletonBone {
        name: name.to_string(),
        parent,
        head,
        tail,
        use_deform: false,
        kind: BoneKind::Control,
    }
}

fn ref_bone<'a>(rig: &'a RigDef, name: &str) -> Option<&'a RefBone> {
    rig.bones.iter().find(|b| b.name == name)
}

fn seg(rig: &RigDef, name: &str) -> (Vec3, Vec3, Option<String>) {
    match ref_bone(rig, name) {
        Some(b) => (b.head, b.tail, b.parent.clone()),
        None => (Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.1), None),
    }
}

fn human_controls(rig: &RigDef, _deform: &[SkeletonBone]) -> Vec<SkeletonBone> {
    let mut out: Vec<SkeletonBone> = Vec::new();
    let (root_h, root_t, _) = seg(rig, "root_ref.x");
    out.push(ctrl("c_pos", None, Vec3::new(0.0, 0.0, 0.0), root_h));
    out.push(ctrl(
        "c_traj",
        Some("c_pos".into()),
        root_h,
        root_h + Vec3::new(0.0, 0.0, 0.1),
    ));
    out.push(ctrl(
        "c_root_master.x",
        Some("c_traj".into()),
        root_h,
        root_t,
    ));
    out.push(ctrl(
        "c_root.x",
        Some("c_root_master.x".into()),
        root_h,
        root_t,
    ));

    // Spine / neck / head FK controls (any spine count, SPEC §4.2).
    let spine_bases: Vec<String> = rig
        .bones
        .iter()
        .filter(|b| b.limb == "spine" && b.name.starts_with("spine_"))
        .map(|b| crate::naming::split_side(&crate::naming::strip_ref(&b.name)).0)
        .collect();
    let mut prev = "c_root_master.x".to_string();
    for bname in &spine_bases {
        let (h, t, _) = seg(rig, &format!("{bname}_ref.x"));
        let cname = format!("c_{bname}.x");
        out.push(ctrl(&cname, Some(prev.clone()), h, t));
        prev = cname;
    }
    let spine_top = prev.clone();
    for bname in ["neck", "head"] {
        let (h, t, _) = seg(rig, &format!("{bname}_ref.x"));
        let cname = format!("c_{bname}.x");
        out.push(ctrl(&cname, Some(prev.clone()), h, t));
        prev = cname;
    }

    for side in ['l', 'r'] {
        let s = format!(".{side}");
        // Shoulder (clavicle) control.
        let (sh_h, sh_t, _) = seg(rig, &format!("shoulder_ref{s}"));
        out.push(ctrl(
            &format!("c_shoulder{s}"),
            Some(spine_top.clone()),
            sh_h,
            sh_t,
        ));

        // Arm FK chain.
        let (a_h, a_t, _) = seg(rig, &format!("arm_ref{s}"));
        let (f_h, f_t, _) = seg(rig, &format!("forearm_ref{s}"));
        let (hd_h, hd_t, _) = seg(rig, &format!("hand_ref{s}"));
        out.push(ctrl(
            &format!("c_arm_fk{s}"),
            Some(format!("c_shoulder{s}")),
            a_h,
            a_t,
        ));
        out.push(ctrl(
            &format!("c_forearm_fk{s}"),
            Some(format!("c_arm_fk{s}")),
            f_h,
            f_t,
        ));
        out.push(ctrl(
            &format!("c_hand_fk{s}"),
            Some(format!("c_forearm_fk{s}")),
            hd_h,
            hd_t,
        ));
        // Arm IK chain + target + pole. Target hangs off c_traj (Child Of in
        // hosts); pole hangs off the target.
        out.push(ctrl(
            &format!("c_arm_ik{s}"),
            Some(format!("c_shoulder{s}")),
            a_h,
            a_t,
        ));
        out.push(ctrl(
            &format!("c_forearm_ik{s}"),
            Some(format!("c_arm_ik{s}")),
            f_h,
            f_t,
        ));
        out.push(ctrl(
            &format!("c_hand_ik{s}"),
            Some("c_traj".into()),
            hd_h,
            hd_t,
        ));
        let pole_pos = pole_anchor(a_t, a_h, f_t);
        out.push(ctrl(
            &format!("c_arms_pole{s}"),
            Some(format!("c_hand_ik{s}")),
            pole_pos,
            pole_pos + Vec3::new(0.0, 0.05, 0.0),
        ));
        // NOTE: `c_arm_twist_offset<s>` exists only as a *deform* bone
        // (derive_deform_bones); no control of the same name is created,
        // so deform/control namespaces stay collision-free.

        // Leg FK chain.
        let (t_h, t_t, _) = seg(rig, &format!("thigh_ref{s}"));
        let (l_h, l_t, _) = seg(rig, &format!("leg_ref{s}"));
        let (ft_h, ft_t, _) = seg(rig, &format!("foot_ref{s}"));
        let (to_h, to_t, _) = seg(rig, &format!("toes_ref{s}"));
        out.push(ctrl(
            &format!("c_thigh_fk{s}"),
            Some("c_root_master.x".into()),
            t_h,
            t_t,
        ));
        out.push(ctrl(
            &format!("c_leg_fk{s}"),
            Some(format!("c_thigh_fk{s}")),
            l_h,
            l_t,
        ));
        out.push(ctrl(
            &format!("c_foot_fk{s}"),
            Some(format!("c_leg_fk{s}")),
            ft_h,
            ft_t,
        ));
        out.push(ctrl(
            &format!("c_toes_fk{s}"),
            Some(format!("c_foot_fk{s}")),
            to_h,
            to_t,
        ));
        // Leg IK chain + targets + pole + foot-roll cursor.
        out.push(ctrl(
            &format!("c_thigh_ik{s}"),
            Some("c_root_master.x".into()),
            t_h,
            t_t,
        ));
        out.push(ctrl(
            &format!("c_leg_ik{s}"),
            Some(format!("c_thigh_ik{s}")),
            l_h,
            l_t,
        ));
        out.push(ctrl(
            &format!("c_foot_ik{s}"),
            Some("c_traj".into()),
            ft_h,
            ft_t,
        ));
        out.push(ctrl(
            &format!("c_foot_01{s}"),
            Some(format!("c_foot_ik{s}")),
            ft_h,
            ft_t,
        ));
        out.push(ctrl(
            &format!("c_toes_ik{s}"),
            Some(format!("c_foot_ik{s}")),
            to_h,
            to_t,
        ));
        let knee_pole = pole_anchor(t_t, t_h, l_t);
        out.push(ctrl(
            &format!("c_leg_pole{s}"),
            Some(format!("c_foot_ik{s}")),
            knee_pole,
            knee_pole + Vec3::new(0.0, 0.05, 0.0),
        ));
        out.push(ctrl(
            &format!("c_foot_roll_cursor{s}"),
            Some(format!("c_foot_ik{s}")),
            to_t,
            to_t + Vec3::new(0.0, -0.05, 0.0),
        ));

        // Finger controls follow the hand deform bone (move in both modes).
        for finger in ["thumb", "index", "middle", "ring", "pinky"] {
            let mut fprev = format!("hand{s}");
            for i in 1..=3 {
                let rname = if i == 1 && finger != "thumb" {
                    format!("{finger}1_base_ref{s}")
                } else {
                    format!("{finger}{i}_ref{s}")
                };
                if let Some(rb) = ref_bone(rig, &rname) {
                    let cname = control_name(&deform_name_for_ref(&rname));
                    out.push(ctrl(&cname, Some(fprev.clone()), rb.head, rb.tail));
                    fprev = cname;
                }
            }
        }

        // Secondary controls: spine bends are center-only (added below);
        // limb bend/twist/stretch secondaries.
        out.push(ctrl(
            &format!("c_thigh_twist{s}"),
            Some(format!("c_thigh_fk{s}")),
            t_h,
            t_h + (t_t - t_h) * 0.45,
        ));
        out.push(ctrl(
            &format!("c_leg_twist{s}"),
            Some(format!("c_leg_fk{s}")),
            l_h + (l_t - l_h) * 0.4,
            l_t,
        ));
        out.push(ctrl(
            &format!("c_forearm_twist{s}"),
            Some(format!("c_forearm_fk{s}")),
            f_h + (f_t - f_h) * 0.1,
            f_h + (f_t - f_h) * 0.6,
        ));
        out.push(ctrl(
            &format!("c_arm_stretch{s}"),
            Some(format!("c_arm_fk{s}")),
            a_h,
            a_t,
        ));
        out.push(ctrl(
            &format!("c_thigh_stretch{s}"),
            Some(format!("c_thigh_fk{s}")),
            t_h,
            t_t,
        ));
        out.push(ctrl(
            &format!("c_stretch_arm{s}"),
            Some(format!("c_hand_fk{s}")),
            hd_h,
            hd_t,
        ));
        out.push(ctrl(
            &format!("c_stretch_leg{s}"),
            Some(format!("c_foot_fk{s}")),
            ft_h,
            ft_t,
        ));
    }

    // Spine bend secondaries + neck bend.
    for bname in &spine_bases {
        let (h, t, _) = seg(rig, &format!("{bname}_ref.x"));
        let shifted_h = h + Vec3::new(0.0, 0.04, 0.0);
        let shifted_t = t + Vec3::new(0.0, 0.04, 0.0);
        out.push(ctrl(
            &format!("c_{bname}_bend.x"),
            Some(format!("c_{bname}.x")),
            shifted_h,
            shifted_t,
        ));
    }
    let (n_h, n_t, _) = seg(rig, "neck_ref.x");
    out.push(ctrl("c_neck_01.x", Some("c_neck.x".into()), n_h, n_t));
    out.push(ctrl(
        "c_root_bend.x",
        Some("c_root_master.x".into()),
        root_h,
        root_t,
    ));
    out.push(ctrl(
        "c_waist_bend.x",
        Some("c_root_master.x".into()),
        root_h,
        root_t,
    ));

    out
}

/// Geometric IK pole anchor: the joint pushed backward (+Y, opposite the
/// -Y facing direction) and away from the chain midpoint. Hosts refine the
/// resulting `pole_angle` by search around this anchor (SPEC §6.4).
pub fn pole_anchor(joint: Vec3, chain_start: Vec3, chain_end: Vec3) -> Vec3 {
    let mid = (chain_start + chain_end) * 0.5;
    let away = joint - mid;
    let away = if away.length() < 1e-4 {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        away.normalized()
    };
    let backward = Vec3::new(0.0, 1.0, 0.0);
    let dir = (away * 0.5 + backward).normalized();
    let reach = (chain_end - chain_start).length() * 0.35;
    joint + dir * reach.max(0.05)
}

/// IK definitions: arms and legs for the human preset, the four legs for a quadruped rig (dog, horse).
pub fn derive_ik_defs(rig: &RigDef) -> Vec<IkDef> {
    if rig.preset != "human" {
        return quadruped_ik_defs(rig);
    }
    let mut out = Vec::new();
    for side in ['l', 'r'] {
        let s = format!(".{side}");
        out.push(IkDef {
            chain_root: format!("c_arm_ik{s}"),
            chain_bone: Some(format!("c_forearm_ik{s}")),
            target: format!("c_hand_ik{s}"),
            pole: format!("c_arms_pole{s}"),
            chain_count: 2,
        });
        out.push(IkDef {
            chain_root: format!("c_thigh_ik{s}"),
            chain_bone: Some(format!("c_leg_ik{s}")),
            target: format!("c_foot_ik{s}"),
            pole: format!("c_leg_pole{s}"),
            chain_count: 2,
        });
    }
    out
}

/// Two-bone IK per quadruped leg: `c_<upper>_ik -> c_<lower>_ik`, target `c_<foot>_ik`, pole `c_<front|hind>_leg_pole`.
fn quadruped_ik_defs(rig: &RigDef) -> Vec<IkDef> {
    if !is_quadruped(rig) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for leg in QUADRUPED_LEGS {
        for side in ["l", "r"] {
            let s = format!(".{side}");
            out.push(IkDef {
                chain_root: format!("c_{}_ik{s}", leg.upper),
                chain_bone: Some(format!("c_{}_ik{s}", leg.lower)),
                target: format!("c_{}_ik{s}", leg.foot),
                pole: format!("c_{}_leg_pole{s}", leg.label),
                chain_count: 2,
            });
        }
    }
    out
}

/// Additive control definition (SPEC §6, "Additive" secondary mode):
/// an extra control parented to a base control; rotating it adds a delta
/// on top of the base pose via a LOCAL-space ADD Copy-Transforms.
#[derive(Debug, Clone, PartialEq)]
pub struct AdditiveDef {
    pub name: String,
    pub parent: String,
    pub source_control: String,
    pub target_deform: String,
    pub head: Vec3,
    pub tail: Vec3,
}

fn add_suffix_name(control: &str) -> String {
    let (base, side) = crate::naming::split_side(control);
    format!("{base}_add{side}")
}

/// Additive controls for the human preset (spine/neck/head and arm/leg FK
/// chains). Other presets currently derive none (FK chains only).
pub fn derive_additive(rig: &RigDef) -> Vec<AdditiveDef> {
    if rig.preset != "human" {
        return Vec::new();
    }
    let deform = derive_deform_bones(rig);
    let controls = derive_control_bones(rig, &deform);
    let by_name = |n: &str| controls.iter().find(|c| c.name == n);
    let mut out = Vec::new();
    let push = |source: &str, target: &str, out: &mut Vec<AdditiveDef>| {
        if let Some(c) = by_name(source) {
            out.push(AdditiveDef {
                name: add_suffix_name(source),
                parent: source.to_string(),
                source_control: source.to_string(),
                target_deform: target.to_string(),
                head: c.head,
                tail: c.tail,
            });
        }
    };
    // Spine / neck / head (centers).
    for b in rig
        .bones
        .iter()
        .filter(|b| b.limb == "spine" && b.name.starts_with("spine_"))
    {
        let base = crate::naming::strip_ref(&b.name);
        push(&format!("c_{base}"), &base, &mut out);
    }
    push("c_neck.x", "neck.x", &mut out);
    push("c_head.x", "head.x", &mut out);
    for side in ['l', 'r'] {
        let s = format!(".{side}");
        push(
            &format!("c_arm_fk{s}"),
            &format!("arm_stretch{s}"),
            &mut out,
        );
        push(
            &format!("c_forearm_fk{s}"),
            &format!("forearm_stretch{s}"),
            &mut out,
        );
        push(&format!("c_hand_fk{s}"), &format!("hand{s}"), &mut out);
        push(
            &format!("c_thigh_fk{s}"),
            &format!("thigh_stretch{s}"),
            &mut out,
        );
        push(
            &format!("c_leg_fk{s}"),
            &format!("leg_stretch{s}"),
            &mut out,
        );
        push(&format!("c_foot_fk{s}"), &format!("foot{s}"), &mut out);
    }
    out
}

/// Spline IK definition (SPEC §6): a chain of deform bones driven by a
/// curve through `curve_points` (host creates the curve object).
#[derive(Debug, Clone, PartialEq)]
pub struct SplineIkDef {
    pub bones: Vec<String>,
    pub curve_points: Vec<Vec3>,
    pub chain_count: usize,
}

/// Spline IK chains from reference bones tagged with the "spline" limb
/// (currently the bird neck). Chains appear in reference order.
pub fn derive_spline_ik(rig: &RigDef) -> Vec<SplineIkDef> {
    let refs: Vec<&RefBone> = rig.bones.iter().filter(|b| b.limb == "spline").collect();
    if refs.len() < 2 {
        return Vec::new();
    }
    let bones: Vec<String> = refs.iter().map(|b| deform_name_for_ref(&b.name)).collect();
    let mut curve_points: Vec<Vec3> = refs.iter().map(|b| b.head).collect();
    if let Some(last) = refs.last() {
        curve_points.push(last.tail);
    }
    let count = bones.len();
    vec![SplineIkDef {
        bones,
        curve_points,
        chain_count: count,
    }]
}

/// One kilt bone (SPEC §6): hangs from the root, limited to its leg.
#[derive(Debug, Clone, PartialEq)]
pub struct KiltBone {
    pub name: String,
    pub parent: String,
    pub head: Vec3,
    pub tail: Vec3,
    /// Deform leg bone the Limit Distance constraint targets.
    pub leg: String,
    /// Rest distance head->leg head (the constraint limit).
    pub distance: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct KiltDef {
    pub bones: Vec<KiltBone>,
}

/// Kilt skirt bones for the human preset: six bones around the waist,
/// each limited to the same-side thigh. Hosts realize Limit Distance.
pub fn derive_kilt(rig: &RigDef) -> Option<KiltDef> {
    if rig.preset != "human" {
        return None;
    }
    let root = rig.bone("root_ref.x")?;
    let deform = derive_deform_bones(rig);
    let leg_head = |name: &str| deform.iter().find(|b| b.name == name).map(|b| b.head);
    let left_head = leg_head("thigh_stretch.l")?;
    let right_head = leg_head("thigh_stretch.r")?;
    let center = root.head + Vec3::new(0.0, 0.0, 0.03);
    let mut bones = Vec::new();
    for i in 0..6 {
        let angle = (i as f32) * std::f32::consts::PI / 3.0 + std::f32::consts::FRAC_PI_6;
        let (sin, cos) = angle.sin_cos();
        let head = center + Vec3::new(cos * 0.17, sin * 0.17, 0.0);
        let tail = center + Vec3::new(cos * 0.30, sin * 0.30, -0.38);
        let (suffix, leg, leg_pos) = if cos > 0.05 {
            (".l", "thigh_stretch.l", left_head)
        } else if cos < -0.05 {
            (".r", "thigh_stretch.r", right_head)
        } else if sin >= 0.0 {
            (".x", "thigh_stretch.l", left_head)
        } else {
            (".x", "thigh_stretch.r", right_head)
        };
        bones.push(KiltBone {
            name: format!("kilt_{:02}{}", i + 1, suffix),
            parent: "root.x".to_string(),
            head,
            tail,
            leg: leg.to_string(),
            distance: (head - leg_pos).length(),
        });
    }
    Some(KiltDef { bones })
}

/// Optional breast deform bones (SPEC §4.2 "Breast (optional)").
/// Human only: two short deform bones parented to the top spine bone,
/// pointing forward-down from the chest. Hosts include them in the
/// Deform collection; animators may add controls on top.
pub fn derive_breast(rig: &RigDef) -> Vec<SkeletonBone> {
    if rig.preset != "human" {
        return Vec::new();
    }
    let spine_deforms: Vec<String> = rig
        .bones
        .iter()
        .filter(|b| b.limb == "spine" && b.name.starts_with("spine_"))
        .map(|b| deform_name_for_ref(&b.name))
        .collect();
    let parent = spine_deforms
        .last()
        .cloned()
        .unwrap_or_else(|| "spine_03.x".to_string());
    vec![
        SkeletonBone {
            name: "breast.l".to_string(),
            parent: Some(parent.clone()),
            head: Vec3::new(0.09, -0.10, 1.32),
            tail: Vec3::new(0.10, -0.17, 1.23),
            use_deform: true,
            kind: BoneKind::Deform,
        },
        SkeletonBone {
            name: "breast.r".to_string(),
            parent: Some(parent),
            head: Vec3::new(-0.09, -0.10, 1.32),
            tail: Vec3::new(-0.10, -0.17, 1.23),
            use_deform: true,
            kind: BoneKind::Deform,
        },
    ]
}

/// Breast control definition: a `c_breast.*` control driving the matching
/// breast deform bone (hosts add a Copy-Transforms REPLACE constraint).
#[derive(Debug, Clone, PartialEq)]
pub struct BreastControlDef {
    pub name: String,
    pub parent: String,
    pub target_deform: String,
    pub head: Vec3,
    pub tail: Vec3,
}

pub fn derive_breast_controls(rig: &RigDef) -> Vec<BreastControlDef> {
    let spine_controls: Vec<String> = rig
        .bones
        .iter()
        .filter(|b| b.limb == "spine" && b.name.starts_with("spine_"))
        .map(|b| {
            let (base, _) = crate::naming::split_side(&crate::naming::strip_ref(&b.name));
            format!("c_{base}.x")
        })
        .collect();
    let parent = spine_controls
        .last()
        .cloned()
        .unwrap_or_else(|| "c_spine_03.x".to_string());
    derive_breast(rig)
        .iter()
        .map(|b| BreastControlDef {
            name: format!("c_{}", b.name),
            parent: parent.clone(),
            target_deform: b.name.clone(),
            head: b.head,
            tail: b.tail + Vec3::new(0.0, -0.02, -0.01),
        })
        .collect()
}

/// Bendy-bone suggestion for a deform bone (SPEC §6): hosts set the edit
/// bone's `bbone_segments` (Blender B-Bone display/deform segments).
#[derive(Debug, Clone, PartialEq)]
pub struct BendyDef {
    pub bone: String,
    pub segments: u32,
}

/// Default bendy segments: 8 for spine/stretch/head/neck deform bones.
pub fn derive_bendy(rig: &RigDef) -> Vec<BendyDef> {
    derive_deform_bones(rig)
        .iter()
        .filter(|b| {
            let (base, _) = crate::naming::split_side(&b.name);
            base.starts_with("spine_")
                || base.ends_with("_stretch")
                || base == "head"
                || base == "neck"
        })
        .map(|b| BendyDef {
            bone: b.name.clone(),
            segments: 8,
        })
        .collect()
}

/// One picker group (SPEC §6 picker): labeled buttons mapping to bones.
#[derive(Debug, Clone, PartialEq)]
pub struct PickerGroup {
    pub name: String,
    pub buttons: Vec<(String, String)>, // (label, bone)
}

fn picker_button(bone: &str) -> (String, String) {
    let label = bone
        .strip_prefix("c_")
        .unwrap_or(bone)
        .trim_end_matches(".x")
        .to_string();
    (label, bone.to_string())
}

/// Default control-picker layout derived from the rig's actual controls
/// (groups with no present bones are omitted). Hosts may override with a
/// user JSON layout of the same shape.
pub fn derive_picker_layout(rig: &RigDef) -> Vec<PickerGroup> {
    let deform = derive_deform_bones(rig);
    let controls = derive_control_bones(rig, &deform);
    let facial = crate::facial::derive_facial_bones(rig, &rig.facial);
    let present: std::collections::HashSet<&str> = controls
        .iter()
        .chain(facial.iter())
        .map(|b| b.name.as_str())
        .collect();
    let pick = |candidates: &[String]| -> Vec<(String, String)> {
        candidates
            .iter()
            .filter(|c| present.contains(c.as_str()))
            .map(|c| picker_button(c))
            .collect()
    };
    let mut groups: Vec<PickerGroup> = Vec::new();
    let mut taken: std::collections::HashSet<String> = std::collections::HashSet::new();
    fn add_group(
        name: &str,
        candidates: Vec<String>,
        present: &std::collections::HashSet<&str>,
        taken: &mut std::collections::HashSet<String>,
        groups: &mut Vec<PickerGroup>,
    ) {
        let buttons: Vec<(String, String)> = candidates
            .iter()
            .filter(|c| present.contains(c.as_str()) && !taken.contains(*c))
            .map(|c| picker_button(c))
            .collect();
        for c in &candidates {
            if buttons.iter().any(|(_, b)| b == c) {
                taken.insert(c.clone());
            }
        }
        if !buttons.is_empty() {
            groups.push(PickerGroup {
                name: name.to_string(),
                buttons,
            });
        }
    }

    add_group(
        "Root",
        vec![
            "c_pos".into(),
            "c_traj".into(),
            "c_root_master.x".into(),
            "c_root.x".into(),
        ],
        &present,
        &mut taken,
        &mut groups,
    );
    // Spine chain present on this rig (any spine count), then bends.
    let mut spine_buttons: Vec<String> = controls
        .iter()
        .map(|c| c.name.clone())
        .filter(|n| {
            let base = n.strip_prefix("c_").unwrap_or(n);
            (base.starts_with("spine_") && !base.contains("_bend"))
                || base == "neck"
                || base == "head.x"
                || base == "neck.x"
        })
        .collect();
    spine_buttons.sort();
    for b in ["c_root_bend.x", "c_waist_bend.x", "c_neck_01.x"] {
        if present.contains(b) {
            spine_buttons.push(b.into());
        }
    }
    add_group(
        "Spine & Head",
        spine_buttons,
        &present,
        &mut taken,
        &mut groups,
    );

    for side in ['l', 'r'] {
        let s = format!(".{side}");
        let side_label = if side == 'l' { "L" } else { "R" };
        add_group(
            &format!("Arm {side_label}"),
            vec![
                format!("c_shoulder{s}"),
                format!("c_arm_fk{s}"),
                format!("c_forearm_fk{s}"),
                format!("c_hand_fk{s}"),
                format!("c_arm_ik{s}"),
                format!("c_forearm_ik{s}"),
                format!("c_hand_ik{s}"),
                format!("c_arms_pole{s}"),
            ],
            &present,
            &mut taken,
            &mut groups,
        );
        add_group(
            &format!("Leg {side_label}"),
            vec![
                format!("c_thigh_fk{s}"),
                format!("c_leg_fk{s}"),
                format!("c_foot_fk{s}"),
                format!("c_toes_fk{s}"),
                format!("c_thigh_ik{s}"),
                format!("c_leg_ik{s}"),
                format!("c_foot_ik{s}"),
                format!("c_foot_01{s}"),
                format!("c_toes_ik{s}"),
                format!("c_leg_pole{s}"),
                format!("c_foot_roll_cursor{s}"),
            ],
            &present,
            &mut taken,
            &mut groups,
        );
        // Fingers for this side (present controls starting with finger names).
        let finger_buttons: Vec<String> = controls
            .iter()
            .map(|c| c.name.clone())
            .filter(|n| {
                n.ends_with(&s)
                    && ["c_thumb", "c_index", "c_middle", "c_ring", "c_pinky"]
                        .iter()
                        .any(|p| n.starts_with(p))
            })
            .collect();
        add_group(
            &format!("Fingers {side_label}"),
            finger_buttons,
            &present,
            &mut taken,
            &mut groups,
        );
    }

    if is_quadruped(rig) {
        for leg in QUADRUPED_LEGS {
            for (side, side_label) in [("l", "L"), ("r", "R")] {
                let s = format!(".{side}");
                let mut buttons = Vec::new();
                for stem in [leg.upper, leg.lower, leg.foot, leg.toes] {
                    buttons.push(control_name(&deform_name_for_ref(&format!(
                        "{stem}_ref{s}"
                    ))));
                }
                if leg.label == "front" {
                    buttons.insert(0, format!("c_front_shoulder{s}"));
                }
                for stem in [leg.upper, leg.lower, leg.foot, leg.toes] {
                    buttons.push(format!("c_{stem}_ik{s}"));
                }
                buttons.push(format!("c_{}_leg_pole{s}", leg.label));
                let title = if leg.label == "front" {
                    "Front"
                } else {
                    "Hind"
                };
                add_group(
                    &format!("{title} Leg {side_label}"),
                    buttons,
                    &present,
                    &mut taken,
                    &mut groups,
                );
            }
        }
    }

    // Facial controls not already placed.
    let facial_buttons: Vec<String> = facial
        .iter()
        .filter(|b| b.kind == BoneKind::Control)
        .map(|b| b.name.clone())
        .collect();
    add_group("Facial", facial_buttons, &present, &mut taken, &mut groups);

    // Everything else (bend/twist/stretch secondaries) into Secondary.
    let rest: Vec<String> = controls
        .iter()
        .map(|c| c.name.clone())
        .filter(|n| !taken.contains(n))
        .collect();
    add_group("Secondary", rest, &present, &mut taken, &mut groups);
    let _ = pick;
    groups
}

/// Full Match-to-Rig derivation as JSON (schema `arpc.skeleton` v1).
///
/// This is the contract consumed by host bindings (e.g. the Blender addon
/// in `blender/arp_host`): every bone to create, its parent, head/tail,
/// deform flag and kind, plus IK definitions (chain root/bone, target,
/// pole) and the bone-collection layout with default visibility.
pub fn skeleton_json(rig: &RigDef) -> crate::json::Json {
    use crate::json::Json;
    let deform = derive_deform_bones(rig);
    let controls = derive_control_bones(rig, &deform);
    let facial = crate::facial::derive_facial_bones(rig, &rig.facial)
        .into_iter()
        .map(|b| serde_bone(&b))
        .collect::<Vec<_>>();
    let bone_json = |b: &SkeletonBone| serde_bone(b);
    Json::obj(vec![
        ("schema".into(), Json::s("arpc.skeleton")),
        ("version".into(), Json::num(1.0)),
        ("preset".into(), Json::s(&rig.preset)),
        ("rig_name".into(), Json::s(&rig.name)),
        (
            "deform".into(),
            Json::Arr(deform.iter().map(bone_json).collect()),
        ),
        (
            "controls".into(),
            Json::Arr(controls.iter().map(bone_json).collect()),
        ),
        ("facial".into(), Json::Arr(facial)),
        (
            "additive".into(),
            Json::Arr(
                derive_additive(rig)
                    .iter()
                    .map(|a| {
                        Json::obj(vec![
                            ("name".into(), Json::s(&a.name)),
                            ("parent".into(), Json::s(&a.parent)),
                            ("source_control".into(), Json::s(&a.source_control)),
                            ("target_deform".into(), Json::s(&a.target_deform)),
                            (
                                "head".into(),
                                Json::Arr(
                                    a.head
                                        .to_array()
                                        .iter()
                                        .map(|v| Json::num(*v as f64))
                                        .collect(),
                                ),
                            ),
                            (
                                "tail".into(),
                                Json::Arr(
                                    a.tail
                                        .to_array()
                                        .iter()
                                        .map(|v| Json::num(*v as f64))
                                        .collect(),
                                ),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "spline_ik".into(),
            Json::Arr(
                derive_spline_ik(rig)
                    .iter()
                    .map(|d| {
                        Json::obj(vec![
                            (
                                "bones".into(),
                                Json::Arr(d.bones.iter().map(|b| Json::s(b)).collect()),
                            ),
                            (
                                "curve_points".into(),
                                Json::Arr(
                                    d.curve_points
                                        .iter()
                                        .map(|p| {
                                            Json::Arr(
                                                p.to_array()
                                                    .iter()
                                                    .map(|v| Json::num(*v as f64))
                                                    .collect(),
                                            )
                                        })
                                        .collect(),
                                ),
                            ),
                            ("chain_count".into(), Json::num(d.chain_count as f64)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "kilt".into(),
            match derive_kilt(rig) {
                Some(kilt) => Json::obj(vec![(
                    "bones".into(),
                    Json::Arr(
                        kilt.bones
                            .iter()
                            .map(|b| {
                                Json::obj(vec![
                                    ("name".into(), Json::s(&b.name)),
                                    ("parent".into(), Json::s(&b.parent)),
                                    ("leg".into(), Json::s(&b.leg)),
                                    ("distance".into(), Json::num(b.distance as f64)),
                                    (
                                        "head".into(),
                                        Json::Arr(
                                            b.head
                                                .to_array()
                                                .iter()
                                                .map(|v| Json::num(*v as f64))
                                                .collect(),
                                        ),
                                    ),
                                    (
                                        "tail".into(),
                                        Json::Arr(
                                            b.tail
                                                .to_array()
                                                .iter()
                                                .map(|v| Json::num(*v as f64))
                                                .collect(),
                                        ),
                                    ),
                                ])
                            })
                            .collect(),
                    ),
                )]),
                None => Json::Null,
            },
        ),
        (
            "breast".into(),
            Json::Arr(derive_breast(rig).iter().map(serde_bone).collect()),
        ),
        (
            "breast_controls".into(),
            Json::Arr(
                derive_breast_controls(rig)
                    .iter()
                    .map(|b| {
                        Json::obj(vec![
                            ("name".into(), Json::s(&b.name)),
                            ("parent".into(), Json::s(&b.parent)),
                            ("target_deform".into(), Json::s(&b.target_deform)),
                            (
                                "head".into(),
                                Json::Arr(
                                    b.head
                                        .to_array()
                                        .iter()
                                        .map(|v| Json::num(*v as f64))
                                        .collect(),
                                ),
                            ),
                            (
                                "tail".into(),
                                Json::Arr(
                                    b.tail
                                        .to_array()
                                        .iter()
                                        .map(|v| Json::num(*v as f64))
                                        .collect(),
                                ),
                            ),
                            ("use_deform".into(), Json::Bool(false)),
                            ("kind".into(), Json::s("control")),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "bendy".into(),
            Json::Arr(
                derive_bendy(rig)
                    .iter()
                    .map(|b| {
                        Json::obj(vec![
                            ("bone".into(), Json::s(&b.bone)),
                            ("segments".into(), Json::num(b.segments as f64)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "facial_shape_keys".into(),
            Json::Arr(
                // Canonical tool list regardless of active mode: hosts use
                // it to create keys; mode filtering stays in facial.rs.
                {
                    let mut mixed = rig.facial.clone();
                    mixed.mode = "MIXED".to_string();
                    crate::facial::facial_shape_keys(&mixed)
                }
                .iter()
                .map(|k| Json::s(k))
                .collect(),
            ),
        ),
        (
            "picker".into(),
            Json::obj(vec![(
                "groups".into(),
                Json::Arr(
                    derive_picker_layout(rig)
                        .iter()
                        .map(|g| {
                            Json::obj(vec![
                                ("name".into(), Json::s(&g.name)),
                                (
                                    "buttons".into(),
                                    Json::Arr(
                                        g.buttons
                                            .iter()
                                            .map(|(label, bone)| {
                                                Json::obj(vec![
                                                    ("label".into(), Json::s(label)),
                                                    ("bone".into(), Json::s(bone)),
                                                ])
                                            })
                                            .collect(),
                                    ),
                                ),
                            ])
                        })
                        .collect(),
                ),
            )]),
        ),
        (
            "ik".into(),
            Json::Arr(
                derive_ik_defs(rig)
                    .iter()
                    .map(|d| {
                        Json::obj(vec![
                            ("chain_root".into(), Json::s(&d.chain_root)),
                            (
                                "chain_bone".into(),
                                match &d.chain_bone {
                                    Some(b) => Json::s(b),
                                    None => Json::Null,
                                },
                            ),
                            ("target".into(), Json::s(&d.target)),
                            ("pole".into(), Json::s(&d.pole)),
                            ("chain_count".into(), Json::num(d.chain_count as f64)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "fk_ik_sources".into(),
            Json::Arr(
                quadruped_fk_ik_sources(rig)
                    .iter()
                    .map(|(deform, fk, ik, switch)| {
                        Json::obj(vec![
                            ("deform".into(), Json::s(deform)),
                            ("fk".into(), Json::s(fk)),
                            ("ik".into(), Json::s(ik)),
                            ("switch".into(), Json::s(switch)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "collections".into(),
            Json::Arr(
                bone_collections(rig, &deform, &controls)
                    .iter()
                    .map(|c| {
                        Json::obj(vec![
                            ("name".into(), Json::s(&c.name)),
                            (
                                "bones".into(),
                                Json::Arr(c.bones.iter().map(|b| Json::s(b)).collect()),
                            ),
                            ("visible".into(), Json::Bool(c.visible)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn serde_bone(b: &SkeletonBone) -> crate::json::Json {
    use crate::json::Json;
    let kind = match b.kind {
        BoneKind::Reference => "reference",
        BoneKind::Deform => "deform",
        BoneKind::Control => "control",
        BoneKind::Internal => "internal",
    };
    Json::obj(vec![
        ("name".into(), Json::s(&b.name)),
        (
            "parent".into(),
            match &b.parent {
                Some(p) => Json::s(p),
                None => Json::Null,
            },
        ),
        (
            "head".into(),
            Json::Arr(
                b.head
                    .to_array()
                    .iter()
                    .map(|v| Json::num(*v as f64))
                    .collect(),
            ),
        ),
        (
            "tail".into(),
            Json::Arr(
                b.tail
                    .to_array()
                    .iter()
                    .map(|v| Json::num(*v as f64))
                    .collect(),
            ),
        ),
        ("use_deform".into(), Json::Bool(b.use_deform)),
        ("kind".into(), Json::s(kind)),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets;

    fn names(bones: &[SkeletonBone]) -> Vec<&str> {
        bones.iter().map(|b| b.name.as_str()).collect()
    }

    #[test]
    fn human_deform_has_stretch_and_twist() {
        let rig = presets::human("t");
        let deform = derive_deform_bones(&rig);
        let n = names(&deform);
        for expected in [
            "root.x",
            "spine_01.x",
            "neck.x",
            "head.x",
            "shoulder.l",
            "arm_stretch.l",
            "forearm_stretch.l",
            "forearm_twist.l",
            "hand.l",
            "thigh_stretch.l",
            "thigh_twist.l",
            "leg_stretch.l",
            "leg_twist.l",
            "foot.l",
            "toes_01.l",
            "thumb1.l",
            "index1.l",
            "pinky3.r",
        ] {
            assert!(n.contains(&expected), "missing deform {expected}");
        }
        assert!(deform.iter().all(|b| b.use_deform));
        // No guide refs became deform bones.
        assert!(!n.iter().any(|x| x.contains("_bank") || x.contains("_heel")));
    }

    #[test]
    fn human_deform_parents_are_valid() {
        let rig = presets::human("t");
        let deform = derive_deform_bones(&rig);
        let set: std::collections::HashSet<&str> = deform.iter().map(|b| b.name.as_str()).collect();
        for b in &deform {
            if let Some(p) = &b.parent {
                assert!(set.contains(p.as_str()), "{} parent {} missing", b.name, p);
            }
        }
        let arm = deform.iter().find(|b| b.name == "arm_stretch.l").unwrap();
        assert_eq!(arm.parent.as_deref(), Some("shoulder.l"));
        let hand = deform.iter().find(|b| b.name == "hand.l").unwrap();
        assert_eq!(hand.parent.as_deref(), Some("forearm_stretch.l"));
    }

    #[test]
    fn human_controls_have_ik_fk() {
        let rig = presets::human("t");
        let deform = derive_deform_bones(&rig);
        let controls = derive_control_bones(&rig, &deform);
        let n = names(&controls);
        for expected in [
            "c_pos",
            "c_traj",
            "c_root_master.x",
            "c_spine_02.x",
            "c_head.x",
            "c_arm_fk.l",
            "c_hand_ik.l",
            "c_arms_pole.l",
            "c_thigh_fk.l",
            "c_foot_ik.l",
            "c_leg_pole.l",
            "c_foot_roll_cursor.l",
            "c_toes_ik.r",
        ] {
            assert!(n.contains(&expected), "missing control {expected}");
        }
        assert!(controls.iter().all(|b| !b.use_deform));
        let ik = derive_ik_defs(&rig);
        assert_eq!(ik.len(), 4);
    }

    #[test]
    fn quadruped_and_bird_derive() {
        for rig in [presets::dog("d"), presets::horse("h"), presets::bird("b")] {
            let deform = derive_deform_bones(&rig);
            assert!(!deform.is_empty());
            let controls = derive_control_bones(&rig, &deform);
            assert!(controls.iter().any(|c| c.name == "c_pos"));
            assert!(controls.iter().any(|c| c.name == "c_traj"));
        }
        let bird_deform = derive_deform_bones(&presets::bird("b"));
        assert!(names(&bird_deform).contains(&"wing_arm.l"));
    }

    #[test]
    fn quadruped_legs_get_ik_chains_targets_and_poles() {
        for rig in [presets::dog("d"), presets::horse("h")] {
            assert!(is_quadruped(&rig));
            let deform = derive_deform_bones(&rig);
            let controls = derive_control_bones(&rig, &deform);
            let ctrl_names: std::collections::HashSet<&str> =
                controls.iter().map(|c| c.name.as_str()).collect();
            let ik = derive_ik_defs(&rig);
            assert_eq!(ik.len(), 4, "{}: one IK chain per leg", rig.preset);
            for d in &ik {
                for name in [d.chain_root.as_str(), d.target.as_str(), d.pole.as_str()]
                    .into_iter()
                    .chain(d.chain_bone.as_deref())
                {
                    assert!(ctrl_names.contains(name), "{}: missing {name}", rig.preset);
                }
            }
            // FK chain stays beside the IK chain.
            for fk in ["c_front_arm.l", "c_hind_thigh.r", "c_front_toes.l"] {
                assert!(ctrl_names.contains(fk), "{}: missing {fk}", rig.preset);
            }
            let sources = quadruped_fk_ik_sources(&rig);
            assert_eq!(sources.len(), 16, "4 bones x 4 legs");
            let deform_names: std::collections::HashSet<&str> =
                deform.iter().map(|b| b.name.as_str()).collect();
            for (d, fk, ik_ctrl, switch) in &sources {
                assert!(
                    deform_names.contains(d.as_str()),
                    "{d} is not a deform bone"
                );
                for c in [fk, ik_ctrl, switch] {
                    assert!(ctrl_names.contains(c.as_str()), "{c} is not a control");
                }
            }
        }
        assert!(!is_quadruped(&presets::human("h")));
        assert!(!is_quadruped(&presets::bird("b")));
        assert!(derive_ik_defs(&presets::bird("b")).is_empty());
    }

    #[test]
    fn quadruped_poles_sit_on_the_bend_side() {
        // The front elbow bends back (+Y), the hind stifle bends forward (-Y): each pole must sit on the same side
        // of the root-to-foot line as its joint, or IK flips the knee.
        for rig in [presets::dog("d"), presets::horse("h")] {
            let deform = derive_deform_bones(&rig);
            let controls = derive_control_bones(&rig, &deform);
            for (leg, s, expect) in [
                ("front", "l", 1.0f32),
                ("front", "r", 1.0),
                ("hind", "l", -1.0),
                ("hind", "r", -1.0),
            ] {
                let stems = QUADRUPED_LEGS.iter().find(|l| l.label == leg).unwrap();
                let up = rig.bone(&format!("{}_ref.{s}", stems.upper)).unwrap();
                let lo = rig.bone(&format!("{}_ref.{s}", stems.lower)).unwrap();
                let pole = controls
                    .iter()
                    .find(|c| c.name == format!("c_{leg}_leg_pole.{s}"))
                    .unwrap();
                let mid_y = (up.head.y + lo.tail.y) * 0.5;
                assert!(
                    (pole.head.y - mid_y) * expect > 0.0,
                    "{} {leg}.{s}: pole y {} vs chain mid {}",
                    rig.preset,
                    pole.head.y,
                    mid_y
                );
                assert!(
                    (pole.head.x - up.tail.x).abs() < 1e-4,
                    "pole leaves the sagittal plane"
                );
            }
        }
        // A straight chain falls back to the given bend direction.
        let p = bend_pole_anchor(
            Vec3::new(0.0, 0.0, 0.5),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
        );
        assert!(p.y < -0.1);
    }

    #[test]
    fn quadruped_skeleton_json_lists_ik_and_sources_and_picker_legs() {
        let json = skeleton_json(&presets::dog("d"));
        assert_eq!(
            json.get("ik").and_then(|v| v.as_arr()).map(Vec::len),
            Some(4)
        );
        assert_eq!(
            json.get("fk_ik_sources")
                .and_then(|v| v.as_arr())
                .map(Vec::len),
            Some(16)
        );
        let human = skeleton_json(&presets::human("h"));
        assert_eq!(
            human
                .get("fk_ik_sources")
                .and_then(|v| v.as_arr())
                .map(Vec::len),
            Some(0)
        );
        let groups = derive_picker_layout(&presets::horse("h"));
        for g in ["Front Leg L", "Front Leg R", "Hind Leg L", "Hind Leg R"] {
            assert!(
                groups.iter().any(|x| x.name == g),
                "missing picker group {g}"
            );
        }
    }

    #[test]
    fn empty_preset_has_only_root() {
        let rig = presets::empty("e");
        let deform = derive_deform_bones(&rig);
        assert_eq!(deform.len(), 1);
        assert_eq!(deform[0].name, "root.x");
    }

    #[test]
    fn no_deform_control_name_collisions_any_preset() {
        for preset in crate::presets::PRESET_NAMES {
            let rig = crate::presets::by_name(preset, "t").unwrap();
            let deform = derive_deform_bones(&rig);
            let controls = derive_control_bones(&rig, &deform);
            let facial = crate::facial::derive_facial_bones(&rig, &rig.facial);
            let mut all: std::collections::HashSet<&str> = std::collections::HashSet::new();
            for b in deform.iter().chain(controls.iter()).chain(facial.iter()) {
                assert!(
                    all.insert(b.name.as_str()),
                    "{preset}: duplicate bone '{}'",
                    b.name
                );
            }
        }
    }

    #[test]
    fn skeleton_json_shape() {
        let rig = presets::human("character1");
        let doc = skeleton_json(&rig);
        assert_eq!(
            doc.get("schema").and_then(|v| v.as_str()),
            Some("arpc.skeleton")
        );
        let deform = doc.get("deform").and_then(|v| v.as_arr()).unwrap();
        assert!(deform
            .iter()
            .any(|b| b.get("name").and_then(|v| v.as_str()) == Some("arm_stretch.l")));
        let ik = doc.get("ik").and_then(|v| v.as_arr()).unwrap();
        assert_eq!(ik.len(), 4);
        assert_eq!(
            ik[0].get("target").and_then(|v| v.as_str()),
            Some("c_hand_ik.l")
        );
        let cols = doc.get("collections").and_then(|v| v.as_arr()).unwrap();
        assert!(cols
            .iter()
            .any(|c| c.get("name").and_then(|v| v.as_str()) == Some("Deform")));
        let text = crate::json::stringify(&doc);
        assert!(text.contains("c_arm_ik.l"));
    }

    #[test]
    fn additive_derivation_human() {
        let rig = presets::human("t");
        let additive = derive_additive(&rig);
        let get = |n: &str| additive.iter().find(|a| a.name == n);
        assert_eq!(get("c_spine_01_add.x").unwrap().target_deform, "spine_01.x");
        assert_eq!(
            get("c_arm_fk_add.l").unwrap().target_deform,
            "arm_stretch.l"
        );
        assert_eq!(get("c_foot_fk_add.r").unwrap().target_deform, "foot.r");
        assert_eq!(get("c_head_add.x").unwrap().parent, "c_head.x");
        // Non-human presets derive none for now.
        assert!(derive_additive(&presets::dog("d")).is_empty());
    }

    #[test]
    fn spline_ik_bird_neck() {
        let rig = presets::bird("b");
        let defs = derive_spline_ik(&rig);
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].bones, vec!["neck_01.x", "neck_02.x", "neck_03.x"]);
        assert_eq!(defs[0].chain_count, 3);
        assert_eq!(defs[0].curve_points.len(), 4);
        assert!(derive_spline_ik(&presets::human("h")).is_empty());
    }

    #[test]
    fn kilt_human_only() {
        let rig = presets::human("t");
        let kilt = derive_kilt(&rig).unwrap();
        assert_eq!(kilt.bones.len(), 6);
        assert!(kilt
            .bones
            .iter()
            .all(|b| b.parent == "root.x" && b.distance > 0.0));
        assert!(kilt.bones.iter().any(|b| b.leg == "thigh_stretch.l"));
        assert!(derive_kilt(&presets::dog("d")).is_none());
    }

    #[test]
    fn bendy_and_picker_layout() {
        let rig = presets::human("t");
        let bendy = derive_bendy(&rig);
        assert!(bendy
            .iter()
            .any(|b| b.bone == "spine_01.x" && b.segments == 8));
        assert!(bendy.iter().any(|b| b.bone == "arm_stretch.l"));
        let groups = derive_picker_layout(&rig);
        let group = |n: &str| groups.iter().find(|g| g.name == n).expect(n);
        assert!(group("Arm L")
            .buttons
            .iter()
            .any(|(_, b)| b == "c_hand_ik.l"));
        assert!(group("Leg R")
            .buttons
            .iter()
            .any(|(_, b)| b == "c_leg_pole.r"));
        assert!(group("Root")
            .buttons
            .iter()
            .any(|(_, b)| b == "c_root_master.x"));
        // No bone appears twice across groups.
        let mut seen = std::collections::HashSet::new();
        for g in &groups {
            for (_, bone) in &g.buttons {
                assert!(seen.insert(bone.clone()), "picker duplicate {bone}");
            }
        }
    }

    #[test]
    fn breast_controls_human() {
        let rig = presets::human("t");
        let controls = derive_breast_controls(&rig);
        assert_eq!(controls.len(), 2);
        assert_eq!(controls[0].name, "c_breast.l");
        assert_eq!(controls[0].target_deform, "breast.l");
        assert!(controls[0].parent.starts_with("c_spine_"));
        assert!(derive_breast_controls(&presets::dog("d")).is_empty());
    }

    #[test]
    fn spine_count_parameterization() {
        for count in [1usize, 3, 5, 64] {
            let rig = presets::human_with_spine_count("t", count);
            assert!(
                rig.validate().is_empty(),
                "count {count}: {:?}",
                rig.validate()
            );
            let deform = derive_deform_bones(&rig);
            let last = format!("spine_{count:02}.x");
            assert!(
                deform.iter().any(|b| b.name == last),
                "count {count} missing {last}"
            );
            let controls = derive_control_bones(&rig, &deform);
            assert!(controls
                .iter()
                .any(|b| b.name == format!("c_spine_{count:02}.x")));
            assert!(controls.iter().any(|b| b.name == "c_neck.x"));
        }
        // Clamped above 64.
        let rig = presets::human_with_spine_count("t", 200);
        assert!(rig.bones.iter().any(|b| b.name == "spine_64_ref.x"));
        assert!(!rig.bones.iter().any(|b| b.name == "spine_65_ref.x"));
    }
}

/// Bone-collection layout (SPEC §2.3) for hosts using Blender 4.2+
/// bone collections. `visible` is the default visibility at build time.
#[derive(Debug, Clone, PartialEq)]
pub struct BoneCollectionDef {
    pub name: String,
    pub bones: Vec<String>,
    pub visible: bool,
}

pub fn bone_collections(
    rig: &RigDef,
    deform: &[SkeletonBone],
    controls: &[SkeletonBone],
) -> Vec<BoneCollectionDef> {
    let is_secondary = |name: &str| {
        name.contains("_bend")
            || name.contains("_twist")
            || name.contains("_stretch")
            || name.starts_with("c_stretch")
            || name.contains("_pin")
    };
    let mut main: Vec<String> = Vec::new();
    let mut secondary: Vec<String> = Vec::new();
    for c in controls {
        if is_secondary(&c.name) {
            secondary.push(c.name.clone());
        } else {
            main.push(c.name.clone());
        }
    }
    let mut out = vec![
        BoneCollectionDef {
            name: "Main".into(),
            bones: main,
            visible: true,
        },
        BoneCollectionDef {
            name: "Secondary".into(),
            bones: secondary,
            visible: true,
        },
        BoneCollectionDef {
            name: "Deform".into(),
            bones: deform.iter().map(|b| b.name.clone()).collect(),
            visible: false,
        },
        BoneCollectionDef {
            name: "Reference".into(),
            bones: rig.bones.iter().map(|b| b.name.clone()).collect(),
            visible: false,
        },
    ];
    // Per-side color sub-collections (Color Theme): a bone may belong to
    // several collections in Blender 4.2+.
    for (suffix, label) in [(".l", "color_l"), (".r", "color_r"), (".x", "color_x")] {
        let bones: Vec<String> = deform
            .iter()
            .chain(controls.iter())
            .filter(|b| b.name.ends_with(suffix))
            .map(|b| b.name.clone())
            .collect();
        if !bones.is_empty() {
            out.push(BoneCollectionDef {
                name: label.into(),
                bones,
                visible: true,
            });
        }
    }
    out
}

#[cfg(test)]
mod collection_tests {
    use super::*;
    use crate::presets;

    #[test]
    fn collections_partition_by_kind_and_side() {
        let rig = presets::human("t");
        let deform = derive_deform_bones(&rig);
        let controls = derive_control_bones(&rig, &deform);
        let cols = bone_collections(&rig, &deform, &controls);
        let get = |n: &str| cols.iter().find(|c| c.name == n).unwrap();
        assert!(!get("Deform").visible);
        assert!(!get("Reference").visible);
        assert!(get("Main").visible);
        assert_eq!(get("Deform").bones.len(), deform.len());
        assert_eq!(get("Reference").bones.len(), rig.bones.len());
        assert!(get("color_l").bones.iter().all(|b| b.ends_with(".l")));
        assert!(get("Secondary").bones.iter().any(|b| b.contains("_bend")));
        assert!(get("Main").bones.iter().any(|b| b == "c_hand_ik.l"));
    }
}
