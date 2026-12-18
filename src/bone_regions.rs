// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Bone region definitions and role-based bone mapping (from Auto-Rig Pro auto_rig_datas.py).
//!
//! Each body region has bones organized by role:
//! - `ref`: Reference bones for snapping/alignment
//! - `control`: User-facing controllers
//! - `deform`: Bones that actually deform the mesh
//! - `intern`: Internal mechanism bones (IK targets, poles, etc.)

use std::collections::HashMap;

/// Role of a bone within a region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BoneRole {
    Ref,
    Control,
    Deform,
    Intern,
}

/// Definition of bones in a body region.
#[derive(Debug, Clone, Default)]
pub struct RegionBones {
    pub ref_bones: Vec<String>,
    pub control_bones: Vec<String>,
    pub deform_bones: Vec<String>,
    pub intern_bones: Vec<String>,
}

impl RegionBones {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, role: BoneRole) -> &[String] {
        match role {
            BoneRole::Ref => &self.ref_bones,
            BoneRole::Control => &self.control_bones,
            BoneRole::Deform => &self.deform_bones,
            BoneRole::Intern => &self.intern_bones,
        }
    }

    pub fn add(&mut self, role: BoneRole, name: String) {
        match role {
            BoneRole::Ref => self.ref_bones.push(name),
            BoneRole::Control => self.control_bones.push(name),
            BoneRole::Deform => self.deform_bones.push(name),
            BoneRole::Intern => self.intern_bones.push(name),
        }
    }
}

/// All body regions with their bone definitions.
#[derive(Debug, Clone, Default)]
pub struct BodyRegions {
    pub arm_l: RegionBones,
    pub arm_r: RegionBones,
    pub leg_l: RegionBones,
    pub leg_r: RegionBones,
    pub spine: RegionBones,
    pub head: RegionBones,
    pub fingers_l: RegionBones,
    pub fingers_r: RegionBones,
}

impl BodyRegions {
    /// Create standard human body regions with typical bone names.
    pub fn human() -> Self {
        let mut regions = Self::default();

        // Left arm
        regions.arm_l.ref_bones = vec![
            "shoulder_base.l".into(),
            "arm_base.l".into(),
            "forearm_base.l".into(),
            "hand_base.l".into(),
        ];
        regions.arm_l.control_bones = vec![
            "shoulder.l".into(),
            "arm.l".into(),
            "forearm.l".into(),
            "hand.l".into(),
            "hand_ik.l".into(),
            "arm_pole.l".into(),
        ];
        regions.arm_l.deform_bones = vec![
            "shoulder.l".into(),
            "arm_stretch.l".into(),
            "arm_twist.l".into(),
            "forearm_stretch.l".into(),
            "forearm_twist.l".into(),
            "hand.l".into(),
        ];
        regions.arm_l.intern_bones = vec![
            "arm_ik_target.l".into(),
            "arm_pole_target.l".into(),
        ];

        // Right arm (mirror)
        regions.arm_r.ref_bones = vec![
            "shoulder_base.r".into(),
            "arm_base.r".into(),
            "forearm_base.r".into(),
            "hand_base.r".into(),
        ];
        regions.arm_r.control_bones = vec![
            "shoulder.r".into(),
            "arm.r".into(),
            "forearm.r".into(),
            "hand.r".into(),
            "hand_ik.r".into(),
            "arm_pole.r".into(),
        ];
        regions.arm_r.deform_bones = vec![
            "shoulder.r".into(),
            "arm_stretch.r".into(),
            "arm_twist.r".into(),
            "forearm_stretch.r".into(),
            "forearm_twist.r".into(),
            "hand.r".into(),
        ];
        regions.arm_r.intern_bones = vec![
            "arm_ik_target.r".into(),
            "arm_pole_target.r".into(),
        ];

        // Left leg
        regions.leg_l.ref_bones = vec![
            "thigh_base.l".into(),
            "leg_base.l".into(),
            "foot_base.l".into(),
            "toes_base.l".into(),
        ];
        regions.leg_l.control_bones = vec![
            "thigh.l".into(),
            "leg.l".into(),
            "foot.l".into(),
            "toes.l".into(),
            "foot_ik.l".into(),
            "leg_pole.l".into(),
        ];
        regions.leg_l.deform_bones = vec![
            "thigh_stretch.l".into(),
            "thigh_twist.l".into(),
            "leg_stretch.l".into(),
            "leg_twist.l".into(),
            "foot.l".into(),
            "toes_01.l".into(),
        ];
        regions.leg_l.intern_bones = vec![
            "leg_ik_target.l".into(),
            "leg_pole_target.l".into(),
        ];

        // Right leg (mirror)
        regions.leg_r.ref_bones = vec![
            "thigh_base.r".into(),
            "leg_base.r".into(),
            "foot_base.r".into(),
            "toes_base.r".into(),
        ];
        regions.leg_r.control_bones = vec![
            "thigh.r".into(),
            "leg.r".into(),
            "foot.r".into(),
            "toes.r".into(),
            "foot_ik.r".into(),
            "leg_pole.r".into(),
        ];
        regions.leg_r.deform_bones = vec![
            "thigh_stretch.r".into(),
            "thigh_twist.r".into(),
            "leg_stretch.r".into(),
            "leg_twist.r".into(),
            "foot.r".into(),
            "toes_01.r".into(),
        ];
        regions.leg_r.intern_bones = vec![
            "leg_ik_target.r".into(),
            "leg_pole_target.r".into(),
        ];

        // Spine
        regions.spine.ref_bones = vec![
            "root_base.x".into(),
            "spine_01_base.x".into(),
            "spine_02_base.x".into(),
            "spine_03_base.x".into(),
        ];
        regions.spine.control_bones = vec![
            "root.x".into(),
            "spine_01.x".into(),
            "spine_02.x".into(),
            "spine_03.x".into(),
            "hips.x".into(),
        ];
        regions.spine.deform_bones = vec![
            "root.x".into(),
            "spine_01.x".into(),
            "spine_02.x".into(),
            "spine_03.x".into(),
        ];
        regions.spine.intern_bones = vec![];

        // Head
        regions.head.ref_bones = vec![
            "neck_base.x".into(),
            "head_base.x".into(),
        ];
        regions.head.control_bones = vec![
            "neck.x".into(),
            "head.x".into(),
            "jaw.x".into(),
            "eyes.x".into(),
        ];
        regions.head.deform_bones = vec![
            "neck.x".into(),
            "head.x".into(),
            "jaw.x".into(),
        ];
        regions.head.intern_bones = vec![];

        // Fingers (simplified - just left hand shown)
        regions.fingers_l.ref_bones = vec![
            "thumb1_base.l".into(),
            "index1_base.l".into(),
            "middle1_base.l".into(),
            "ring1_base.l".into(),
            "pinky1_base.l".into(),
        ];
        regions.fingers_l.control_bones = vec![
            "thumb1.l".into(), "thumb2.l".into(), "thumb3.l".into(),
            "index1.l".into(), "index2.l".into(), "index3.l".into(),
            "middle1.l".into(), "middle2.l".into(), "middle3.l".into(),
            "ring1.l".into(), "ring2.l".into(), "ring3.l".into(),
            "pinky1.l".into(), "pinky2.l".into(), "pinky3.l".into(),
        ];
        regions.fingers_l.deform_bones = regions.fingers_l.control_bones.clone();
        regions.fingers_l.intern_bones = vec![];

        regions.fingers_r.ref_bones = vec![
            "thumb1_base.r".into(),
            "index1_base.r".into(),
            "middle1_base.r".into(),
            "ring1_base.r".into(),
            "pinky1_base.r".into(),
        ];
        regions.fingers_r.control_bones = vec![
            "thumb1.r".into(), "thumb2.r".into(), "thumb3.r".into(),
            "index1.r".into(), "index2.r".into(), "index3.r".into(),
            "middle1.r".into(), "middle2.r".into(), "middle3.r".into(),
            "ring1.r".into(), "ring2.r".into(), "ring3.r".into(),
            "pinky1.r".into(), "pinky2.r".into(), "pinky3.r".into(),
        ];
        regions.fingers_r.deform_bones = regions.fingers_r.control_bones.clone();
        regions.fingers_r.intern_bones = vec![];

        regions
    }

    /// Get all deform bones across all regions.
    pub fn all_deform_bones(&self) -> Vec<String> {
        let mut bones = Vec::new();
        for region in [
            &self.arm_l,
            &self.arm_r,
            &self.leg_l,
            &self.leg_r,
            &self.spine,
            &self.head,
            &self.fingers_l,
            &self.fingers_r,
        ] {
            bones.extend(region.deform_bones.clone());
        }
        bones
    }

    /// Get all control bones across all regions.
    pub fn all_control_bones(&self) -> Vec<String> {
        let mut bones = Vec::new();
        for region in [
            &self.arm_l,
            &self.arm_r,
            &self.leg_l,
            &self.leg_r,
            &self.spine,
            &self.head,
            &self.fingers_l,
            &self.fingers_r,
        ] {
            bones.extend(region.control_bones.clone());
        }
        bones
    }

    /// Build a map from bone name to its role.
    pub fn bone_role_map(&self) -> HashMap<String, BoneRole> {
        let mut map = HashMap::new();
        for region in [
            &self.arm_l,
            &self.arm_r,
            &self.leg_l,
            &self.leg_r,
            &self.spine,
            &self.head,
            &self.fingers_l,
            &self.fingers_r,
        ] {
            for bone in &region.ref_bones {
                map.insert(bone.clone(), BoneRole::Ref);
            }
            for bone in &region.control_bones {
                map.insert(bone.clone(), BoneRole::Control);
            }
            for bone in &region.deform_bones {
                map.insert(bone.clone(), BoneRole::Deform);
            }
            for bone in &region.intern_bones {
                map.insert(bone.clone(), BoneRole::Intern);
            }
        }
        map
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn human_regions_have_all_parts() {
        let regions = BodyRegions::human();
        assert!(!regions.arm_l.deform_bones.is_empty());
        assert!(!regions.arm_r.deform_bones.is_empty());
        assert!(!regions.leg_l.deform_bones.is_empty());
        assert!(!regions.leg_r.deform_bones.is_empty());
        assert!(!regions.spine.deform_bones.is_empty());
        assert!(!regions.head.deform_bones.is_empty());
    }

    #[test]
    fn all_deform_bones_includes_all_regions() {
        let regions = BodyRegions::human();
        let all_deform = regions.all_deform_bones();
        assert!(all_deform.len() > 20);
        assert!(all_deform.contains(&"arm_stretch.l".to_string()));
        assert!(all_deform.contains(&"arm_stretch.r".to_string()));
        assert!(all_deform.contains(&"thigh_stretch.l".to_string()));
    }

    #[test]
    fn bone_role_map_has_correct_roles() {
        let regions = BodyRegions::human();
        let role_map = regions.bone_role_map();
        assert_eq!(role_map.get("arm_stretch.l"), Some(&BoneRole::Deform));
        assert_eq!(role_map.get("hand_ik.l"), Some(&BoneRole::Control));
        assert_eq!(role_map.get("arm_ik_target.l"), Some(&BoneRole::Intern));
    }

    #[test]
    fn region_bones_add_and_get() {
        let mut region = RegionBones::new();
        region.add(BoneRole::Deform, "test_bone".into());
        assert_eq!(region.get(BoneRole::Deform), &["test_bone".to_string()]);
        assert!(region.get(BoneRole::Control).is_empty());
    }
}
