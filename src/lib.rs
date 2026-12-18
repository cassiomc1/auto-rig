// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Auto-Rig Clone — clean-room, open-source auto-rig core in Rust.
//!
//! Re-implements the public behavior of Auto-Rig Pro (Lucky3D) from official
//! documentation only: rig presets (Human/Dog/Horse/Bird/Empty), reference
//! bones, Match-to-Rig deform/control skeleton derivation, deterministic
//! Smart markers (no AI), skinning weight operations (clean/limit/normalize,
//! twist smoothing, voxel transfer), facial rig derivation, Remap/retarget,
//! Quick Rig detection, and Universal/Humanoid export profiles including
//! the ecosystem profile `lampiao_gltf` (lampiao Rust renderer).
//!
//! Everything is in English. The crate is std-only: it builds and tests
//! fully offline, and is decoupled from any host application — Blender
//! realizes the derived skeletons/constraints through its Python API,
//! while headless consumers (lampiao, CI) use the
//! GLB + JSON manifest artifacts directly.

pub mod anim_contract;
pub mod audit;
pub mod bone_regions;
pub mod clothing;
pub mod delivery;
pub mod export_profiles;
pub mod face;
pub mod facial;
pub mod garment_fit;
pub mod glb_anim;
pub mod gltf;
pub mod hair;
pub mod json;
pub mod kinematics;
pub mod mathx;
pub mod mcp;
pub mod naming;
pub mod pose_points;
pub mod pose_sheet;
pub mod presets;
pub mod psk;
pub mod quadruped;
pub mod quickrig;
pub mod remap;
pub mod rigdef;
pub mod skeleton;
pub mod skeletonize;
pub mod skin;
pub mod skin_metrics;
pub mod smart;
pub mod spring;
pub mod state_machine;
pub mod surface;
pub mod template_fit;

pub use export_profiles::ExportProfile;
pub use rigdef::RigDef;
