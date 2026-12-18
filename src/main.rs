// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! `arp-clone` CLI — headless driver for the auto-rig core.
//!
//! Commands:
//!   preset <human|dog|horse|bird|empty> [--name N] [--out FILE]
//!   validate <rig.json>
//!   profile <lampiao_gltf|unity_humanoid|ue5_mannequin|godot_humanoid|universal>
//!   solve <markers.json> --preset <p> [--mirror] [--out FILE]
//!   fingers <points.json> [--voxel F] [--origin x,y,z]
//!   export-skeleton <rig.json> --profile <p> --out <file.glb> [--action name:start:end]...
//!   quickrig <bones.json>

use arp_clone::audit;
use arp_clone::export_profiles;
use arp_clone::facial;
use arp_clone::gltf::{validate_glb_bytes, write_skeleton, ActionRange, GlbValidationMode};
use arp_clone::json::Json;
use arp_clone::kinematics;
use arp_clone::mathx::Vec3;
use arp_clone::mcp;
use arp_clone::presets;
use arp_clone::quickrig;
use arp_clone::remap;
use arp_clone::rigdef::{FacialSettings, RigDef};
use arp_clone::skeleton;
use arp_clone::skeletonize;
use arp_clone::smart;
use std::process::exit;

const HELP: &str = "\
arp-clone — clean-room auto-rig core + universal MCP server (Rust)

USAGE:
  arp-clone mcp
  arp-clone list
  arp-clone preset <human|dog|horse|bird|stickman_2d|empty> [--name N] [--spine-count N] [--out FILE]
  arp-clone validate <rig.json>
  arp-clone validate-glb <file.glb> [--lampiao] [--clips A,B] [--bones X,Y] [--min-rot-bones N]
                         [--quadruped] [--moving-groups name=j1+j2,...]
  arp-clone repair-loop <in.glb> --clips A,B --out <out.glb> [--fraction 0.12]
                        [--translation keep|blend|keep-travel] [--up 0,1,0]
  arp-clone rezero-yaw <in.glb> --clips A,B --node <joint> --out <out.glb> [--axis 0,1,0]
  arp-clone step-clips <in.glb> --clips A,B --out <out.glb> [--every 2] [--fps F] [--keep-smooth root,...]
  arp-clone split-clip <in.glb> --clip NAME --names idle,wave,jump --out <out.glb> [--keys N]
  arp-clone state-machine <in.glb> [--out sm.json] [--default Idle] [--blend 0.2] [--contract c.json|extras] [--mermaid]
  arp-clone anim-contract <in.glb> [--contract animation-contract.json|extras] [--out FILE]
  arp-clone pose-sheet <skin.json> [--out FILE]
  arp-clone fit-template <points.json> [--preset human] [--landmarks lm.json] [--voxel F] [--free] [--out FILE]
  arp-clone check-delivery <out.glb> [--manifest M] [--contract C] [--height H] [--out FILE]
  arp-clone validate-psk <file.psk|file.psa> [--out FILE]
  arp-clone profile <profile-name> [--out FILE]
  arp-clone solve <markers.json> --preset <p> [--mirror] [--out FILE]
  arp-clone fingers <points.json> [--voxel F] [--origin x,y,z]
  arp-clone facial <rig.json> [--mode BONES|SHAPE_KEYS|MIXED] [--face face-shapes.json] [--out FILE]
  arp-clone remap --preset <mixamo|rokoko|xsens|ue5_mannequin|unity_humanoid|cc4> [--out FILE]
  arp-clone remap <source_bones.json> [--target <target_bones.json>] [--strip-prefix P] [--out FILE]
  arp-clone export-skeleton <rig.json> --profile <p> --out <file.glb> [--action name:start:end]...
                            (--out <file.psk>: Unreal ActorX skeleton, no --action)
  arp-clone quickrig <bones.json> [--out FILE]
  arp-clone skeleton <rig.json> [--out FILE]
  arp-clone audit <rig.json> [--out FILE]
  arp-clone audit-animation <clip.json> [--out FILE]
  arp-clone audit-clip <clip.json> [--out FILE]
  arp-clone generate-cycle <walk|run|idle|wave|talk> [--preset P | --rig FILE] [--duration S] [--fps F]
                           [--speed M/S] [--stride M] [--seed N] [--ground Z] [--glb-out FILE] [--profile P] [--out FILE]
  arp-clone morph-rig <spec.json> [--glb-out FILE] [--profile P] [--out FILE]
  arp-clone fabrik <chain.json> [--out FILE]
  arp-clone bind-geodesic <mesh.json> [--out FILE]
  arp-clone bind-voxel-geodesic <mesh.json> [--out FILE]
  arp-clone bind-volumetric-geodesic <mesh.json> [--out FILE]
  arp-clone refine-rig <spec.json> [--out FILE]
  arp-clone mst-skeleton <mesh.json> [--out FILE]
  arp-clone classify-parts [<bones_or_rig.json>] [--preset P] [--out FILE]
  arp-clone generate-hair-bones <guides.json> [--out FILE]
  arp-clone detect-springs [<bones_or_rig.json>] [--preset P] [--out FILE]
  arp-clone face-shapes <face.json> [--out FILE]
  arp-clone transfer-weights <garment.json> [--out FILE]
  arp-clone clothing-stress <garment.json> [--glb anim.glb --clip NAME] [--out FILE]
  arp-clone fit-clothing <garment.json> [--out FILE]
  arp-clone cull-hidden <covers.json> [--out FILE]
  arp-clone inside-mesh <query.json> [--out FILE]
  arp-clone pose-from-points <points.json> [--glb rig.glb --glb-out out.glb] [--clip NAME] [--out FILE]
  arp-clone classify <points.json> [--out FILE]
  arp-clone fit-quadruped <points.json> [--preset dog|horse] [--out FILE]
  arp-clone skeletonize <points.json> [--voxel F] [--out FILE]
  arp-clone normalize-pose <rig.json> [--angle DEG] [--out FILE]
  arp-clone foot-lock <positions.json> [--ground Z] [--out FILE]
  arp-clone gen-data <output-dir>
  arp-clone help

JSON INPUTS (new headless tools):
  audit-animation: {times:[seconds,...], tracks:[{name,positions?:[[x,y,z],...],
    rotations?:[[x,y,z,w],...]}], looping?:false, position_tolerance?:0.001,
    rotation_tolerance?:0.01 (radians), velocity_tolerance?:0.1}
    Loop clips include a duplicated endpoint; reports errors and warnings.
  fabrik: {positions:[[x,y,z],...], target:[x,y,z], tolerance?:0.0001,
    max_iterations?:64}; fixed root, no joint limits, reports convergence.
  bind-geodesic: {positions:[[x,y,z],...], edges:[[i,j],...],
    bones:[{name,head:[x,y,z],tail:[x,y,z]}], max_influences?:4, falloff?:2}
    Surface-edge distances, not volumetric voxels; reports unweighted vertices.
  fit-quadruped: [[x,y,z],...] mesh surface points (+Z up, any heading, dense); finds the four paws and fits the
    dog or horse template. Prints {rig (facing -Y), measure, origin, heading_deg, paw_error}: place the rig on
    the mesh with world = origin + Rz(heading_deg) * rig.
  face-shapes: {vertices:[[x,y,z],...], triangles:[[a,b,c],...], head?:{head:[x,y,z],tail:[x,y,z]},
    parts?:{upper_teeth,lower_teeth,interior:[i,...]}, keys?:[name,...], jaw_degrees?:11}; -Y front, +Z up.
    Finds the mouth, chin, jaw hinge and brow from depth rays; prints {found, landmarks (with the lip seam),
    mouth_closed, keys:{name:[[vertex,dx,dy,dz],...]}, bones:{name:{head,tail}}, report}. Exits 1 with no face.
    `facial <rig.json> --face <that output>` places the facial bones on the found landmarks.
  transfer-weights: {body:{positions,triangles}, body_weights:[[[bone,w],...],...], cloth:{positions,triangles},
    max_normal_angle?:30, max_distance?:(5% of body size), max_influences?:4}. Each garment vertex blends the
    weights of the body triangle under it when the normals agree; the rest are filled over the garment surface
    (biharmonic). {cloth, mode:strap, bone_chain:[names], bones} blends the chain's first and last bone instead.
  clothing-stress: {body, body_weights, cloth, cloth_weights, bones:[{name,parent?,head,tail}], angle?:45,
    max_fraction?:0.002, depth_tolerance?, poses?:[{bone,axis,angle_deg}]}, or garments:[{name,positions,
    triangles,weights,over?:[names]}] for layers; glb_path + clip (max_frames?:24, convert?:auto|y_to_z|none) add frames.
    Bends each joint that moves the garments by +/-angle and counts vertices that newly enter the body or the
    garment under them (max and p99 depth) and triangles that newly cross. Exits 1 on fail.
  fit-clothing: {body, cloth | garments:[{name,positions,triangles,mode?:cloth|rigid,over?}], gap_ratio?:0.0015,
    radius_ratio?:0.02, sweeps?:8}. Pushes garments out of the body (and the garments under them) with a smooth
    fade; prints new positions. Exits 1 when a vertex is left inside the body or under a lower layer.
  cull-hidden: {body, body_weights?, covers:[{positions,triangles,weights?,double_sided?}], bones?, angle?:45,
    max_distance?:(4% of body size), cone?:35}. Body faces hidden by the garments at rest and in every test pose.
  inside-mesh: {mesh:{positions,triangles}, points:[[x,y,z],...]}: generalized winding number (open meshes too).
  pose-from-points: {bones:[{name,parent?,head,tail,roll?}], frames:[{point:[x,y,z],...}], map?:{point:bone or
    bone:tail}, fps?:30, up?:z|y, smooth?:0.3, max_step?:0, scale?}. Prints pose-bone rotations (x,y,z,w),
    the root translation and the residual; --glb/--glb-out add the motion to a rig GLB as clip --clip (points).
  pose-sheet: {mesh:{positions,triangles}, weights:[[[bone,w],...],...], bones:[{name,parent?,head,tail}],
    family?:human|quadruped|bird}; +Z up, -Y forward. Poses the family's extreme poses through linear-blend
    skinning and reports, per bent joint, the cone volume it keeps around the joint (loss > 0.15 thins, > 0.3
    collapses), edge stretch and whole-mesh volume change; poses whose bones are missing are skipped. Exits 1 when a
    joint collapses or no pose ran.
  fit-template: [[x,y,z],...] mesh surface points (+Z up), or {points, targets?, landmarks?:{ref_bone: [x,y,z]}}.
    Opt-in starting rig: moves, turns (about +Z; --free for any rotation) and uniformly scales the preset's
    reference bones onto the mesh's curve skeleton by ICP with Umeyama similarity steps (landmark pairs, when 3+
    are given, start it and stay in every step). Prints {rig, fit:{scale, rotation_deg, translation, rms_start,
    rms, landmark_rms}}.
  audit-animation exits 1 on audit errors; bind-geodesic exits 1 on incomplete coverage.

GLB ANIMATION (clip names match exactly or after the last '|', e.g. Armature|Walk):
  validate-glb --clips/--bones: required clips and skin joints; each required clip must rotate at least
    --min-rot-bones joints (default 1 when --clips is given). --moving-groups requires at least one joint of each
    group to rotate in every required clip; --quadruped adds the four legs (front.l/front.r/hind.l/hind.r) found
    from the skin joint names, so a walk with a frozen leg fails. Exits 1 on any failure.
  repair-loop: spreads the end-to-start difference over the last --fraction of each channel (smoothstep), so a
    repeated clip has no pop; translations are kept unless --translation blend (in-place clips) or keep-travel
    (keeps the travel along the clip's horizontal velocity, closes the vertical bob and sideways drift: gallops).
    A rotation seam above the largest key step is reported (a foot in contact in the window may slide), and one
    above 3x that step as likely not a whole cycle (e.g. 1.5 strides).
  rezero-yaw: removes the frame-0 twist about --axis (parent space of --node) from rotation and
    translation of that node. Both rewrite only BIN floats (LINEAR/STEP); the JSON chunk is unchanged.
  step-clips: re-times clips on twos (--every 2) or threes: each key takes the pose of the last hold boundary and
    the samplers become STEP, so the pose jumps every N frames and holds in between (the drawn-animation look).
    --fps counts the frames (default: the clip's median key spacing); --keep-smooth leaves those nodes' channels
    as they were (the root, so travel stays smooth). A closed loop stays closed. Keys sparser than one frame are
    reported and left smooth.
  split-clip: cuts one clip that holds several motions back to back (a one-click bake) into named clips that
    each start at 0 s: --keys per clip on the channel with the most keys (default: equal parts). Channels with
    fewer keys are sampled at each clip's ends. New samplers are appended to the BIN chunk.
  state-machine: writes a neutral JSON animation graph of the clips for a game engine (states, parameters,
    transitions): idle is the default, walk/run/sprint follow a speed parameter, fly/hover/glide/flap a flying
    flag, and one-shots (jump, wave, attack, or any clip whose end does not match its start) fire on a trigger and
    return to the default. The GLB is not changed. --contract reads clip terms first (loop, speed_mps, events):
    locomotion thresholds come from the authored speeds and each state lists its events. --mermaid emits a
    Mermaid stateDiagram-v2 diagram instead of JSON.
  anim-contract: holds an animation contract (animation-contract.json, written by the Blender host from pose
    markers and the loop/speed_mps action properties, or the GLB's animations[].extras) against the clips in the
    file: missing clips and events outside a clip are errors (exit 1); uncovered clips, lengths that disagree, and
    loops whose end does not meet their start are warnings.
  check-delivery: reads an export back against its <out>.manifest.json and <out>.animation-contract.json (found
    next to the GLB, or named): mesh height within 1% (glTF Y up), nothing below the ground, skin joints equal to
    the manifest's, promised clips present, valid contract event times and speeds, and SOCKET_<role>[.L|.R] nodes
    named by the convention, parented to a joint, at the manifest's place and facing its way (Blender local +Y
    forward, +Z up). A contract named in the manifest is required unless --contract overrides it. Exits 1 on failure.
";

fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}");
    exit(1);
}

struct Args {
    positional: Vec<String>,
    flags: Vec<(String, String)>,
    switches: Vec<String>,
}

fn parse_args(args: &[String]) -> Args {
    let mut positional = Vec::new();
    let mut flags = Vec::new();
    let mut switches = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "--" {
            positional.extend_from_slice(&args[i + 1..]);
            break;
        } else if let Some(option) = a.strip_prefix("--") {
            let (key, inline) = option
                .split_once('=')
                .map_or((option, None), |(k, v)| (k, Some(v)));
            if FLAG_LIKE.contains(&key) {
                let value = inline
                    .or_else(|| {
                        i += 1;
                        args.get(i)
                            .map(String::as_str)
                            .filter(|s| !s.starts_with("--"))
                    })
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| fail(&format!("--{key} requires a value")));
                flags.push((key.to_string(), value.to_owned()));
            } else if matches!(key, "lampiao" | "quadruped" | "mirror" | "free" | "mermaid")
                && inline.is_none()
            {
                switches.push(key.to_string());
            } else {
                fail(&format!("unknown option '--{option}'"));
            }
            i += 1;
        } else {
            positional.push(a.clone());
            i += 1;
        }
    }
    Args {
        positional,
        flags,
        switches,
    }
}

const FLAG_LIKE: [&str; 42] = [
    "clips",
    "names",
    "keys",
    "default",
    "blend",
    "every",
    "fps",
    "keep-smooth",
    "glb",
    "glb-out",
    "clip",
    "face",
    "up",
    "moving-groups",
    "bones",
    "min-rot-bones",
    "fraction",
    "translation",
    "node",
    "axis",
    "name",
    "out",
    "preset",
    "profile",
    "voxel",
    "origin",
    "action",
    "spine-count",
    "mode",
    "target",
    "strip-prefix",
    "angle",
    "ground",
    "contract",
    "manifest",
    "height",
    "landmarks",
    "rig",
    "duration",
    "speed",
    "stride",
    "seed",
];

impl Args {
    fn flag(&self, key: &str) -> Option<&str> {
        self.flags
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
    fn number(&self, key: &str, default: f32) -> f32 {
        self.flag(key).map_or(default, |s| {
            s.parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .unwrap_or_else(|| fail(&format!("--{key} must be a finite number")))
        })
    }
    fn voxel(&self, default: f32) -> f32 {
        let value = self.number("voxel", default);
        if value <= 0.0 {
            fail("--voxel must be positive");
        }
        value
    }
    fn flags_all(&self, key: &str) -> Vec<&str> {
        self.flags
            .iter()
            .filter(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
            .collect()
    }
    fn has_switch(&self, key: &str) -> bool {
        self.switches.iter().any(|s| s == key)
    }
    fn pos(&self, idx: usize, what: &str) -> String {
        self.positional
            .get(idx)
            .cloned()
            .unwrap_or_else(|| fail(&format!("missing {what}")))
    }
}

fn emit(text: &str, out: Option<&str>) {
    match out {
        Some(path) => {
            if let Err(e) = std::fs::write(path, text) {
                fail(&format!("cannot write {path}: {e}"));
            }
            eprintln!("wrote {path}");
        }
        None => print!("{text}"),
    }
}

fn csv(v: Option<&str>) -> Vec<String> {
    v.unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn parse_axis(v: &str) -> [f64; 3] {
    parse_flag_vec3("axis", v)
}

fn parse_flag_vec3(flag: &str, v: &str) -> [f64; 3] {
    let p: Vec<f64> = v
        .split(',')
        .map(|x| {
            x.trim()
                .parse::<f64>()
                .unwrap_or_else(|_| fail(&format!("--{flag} must be x,y,z")))
        })
        .collect();
    if p.len() != 3 || !p.iter().all(|v| v.is_finite()) {
        fail(&format!("--{flag} must be x,y,z"));
    }
    [p[0], p[1], p[2]]
}

fn glb_contract_from_args(args: &Args) -> arp_clone::glb_anim::ClipContract {
    let clips = csv(args.flag("clips"));
    let min_rot_bones = args
        .flag("min-rot-bones")
        .map_or(usize::from(!clips.is_empty()), |v| {
            v.parse()
                .unwrap_or_else(|_| fail("--min-rot-bones must be a non-negative integer"))
        });
    let mut moving_groups: Vec<arp_clone::glb_anim::JointGroup> = args
        .flag("moving-groups")
        .map(|spec| {
            spec.split(',')
                .filter(|g| !g.trim().is_empty())
                .map(|g| {
                    let (name, joints) = g
                        .split_once('=')
                        .unwrap_or_else(|| fail("--moving-groups must be name=joint+joint,..."));
                    arp_clone::glb_anim::JointGroup {
                        name: name.trim().to_string(),
                        joints: joints
                            .split('+')
                            .map(str::trim)
                            .filter(|j| !j.is_empty())
                            .map(ToString::to_string)
                            .collect(),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    if args.has_switch("quadruped") {
        let path = args.pos(0, "glb path");
        let data =
            std::fs::read(&path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}")));
        let joints = arp_clone::glb_anim::skin_joint_names(&data).unwrap_or_else(|e| fail(&e));
        moving_groups.extend(
            arp_clone::glb_anim::quadruped_leg_groups(&joints).unwrap_or_else(|e| fail(&e)),
        );
    }
    arp_clone::glb_anim::ClipContract {
        clips,
        bones: csv(args.flag("bones")),
        min_rot_bones,
        moving_groups,
    }
}

fn read_file(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}")))
}

fn parse_vec3(v: &Json, what: &str) -> Vec3 {
    arp_clone::mathx::parse_vec3(v, what).unwrap_or_else(|e| fail(&e))
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() || argv[0] == "help" || argv[0] == "--help" || argv[0] == "-h" {
        print!("{HELP}");
        return;
    }
    let command = argv[0].clone();
    let args = parse_args(&argv[1..]);

    match command.as_str() {
        "mcp" => {
            if let Err(e) = mcp::run_stdio() {
                fail(&format!("mcp stdio error: {e}"));
            }
        }
        "list" => {
            let out = Json::obj(vec![
                (
                    "presets".into(),
                    Json::Arr(presets::PRESET_NAMES.iter().map(|s| Json::s(s)).collect()),
                ),
                (
                    "export_profiles".into(),
                    Json::Arr(
                        export_profiles::PROFILE_NAMES
                            .iter()
                            .map(|s| Json::s(s))
                            .collect(),
                    ),
                ),
                (
                    "remap_presets".into(),
                    Json::Arr(remap::REMAP_PRESETS.iter().map(|s| Json::s(s)).collect()),
                ),
            ]);
            emit(&arp_clone::json::stringify(&out), args.flag("out"));
        }
        "validate-glb" => {
            let path = args.pos(0, "glb path");
            let data =
                std::fs::read(&path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}")));
            let mode = if args.has_switch("lampiao") {
                GlbValidationMode::StrictLampiao
            } else {
                GlbValidationMode::Standard
            };
            let report = validate_glb_bytes(&data, mode);
            let mut doc = report.to_json();
            let mut valid = report.valid;
            let contract = glb_contract_from_args(&args);
            if !contract.clips.is_empty()
                || !contract.bones.is_empty()
                || !contract.moving_groups.is_empty()
            {
                let (errors, detail) = arp_clone::glb_anim::check_contract(&data, &contract)
                    .unwrap_or_else(|e| fail(&e));
                valid &= errors.is_empty();
                if let Json::Obj(pairs) = &mut doc {
                    for (k, v) in pairs.iter_mut() {
                        if k == "valid" {
                            *v = Json::Bool(valid);
                        } else if k == "errors" {
                            if let Json::Arr(list) = v {
                                list.extend(errors.iter().map(|e| Json::s(e)));
                            }
                        }
                    }
                    pairs.push(("contract".into(), detail));
                }
            }
            emit(&arp_clone::json::stringify(&doc), args.flag("out"));
            if !valid {
                exit(1);
            }
        }
        "repair-loop" | "rezero-yaw" => {
            let path = args.pos(0, "glb path");
            let out_path = args
                .flag("out")
                .unwrap_or_else(|| fail("--out <repaired.glb> is required"))
                .to_string();
            let data =
                std::fs::read(&path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}")));
            let clips = csv(args.flag("clips"));
            let (glb, report) = if command == "repair-loop" {
                let fraction = args
                    .flag("fraction")
                    .map_or(Ok(0.12), str::parse::<f64>)
                    .unwrap_or_else(|_| fail("--fraction must be a number"));
                let up = args.flag("up").map(|v| parse_flag_vec3("up", v));
                let translation = arp_clone::glb_anim::TranslationMode::parse(
                    args.flag("translation").unwrap_or("keep"),
                    up,
                )
                .unwrap_or_else(|e| fail(&e));
                let opts = arp_clone::glb_anim::LoopRepair {
                    clips,
                    fraction,
                    translation,
                };
                arp_clone::glb_anim::repair_loops(&data, &opts)
            } else {
                let node = args
                    .flag("node")
                    .unwrap_or_else(|| fail("--node <root joint> is required"))
                    .to_string();
                let axis = parse_axis(args.flag("axis").unwrap_or("0,1,0"));
                let opts = arp_clone::glb_anim::YawZero { clips, node, axis };
                arp_clone::glb_anim::rezero_yaw(&data, &opts)
            }
            .unwrap_or_else(|e| fail(&e));
            if let Err(e) = std::fs::write(&out_path, glb) {
                fail(&format!("cannot write {out_path}: {e}"));
            }
            eprintln!("wrote {out_path}");
            print!("{}", arp_clone::json::stringify(&report));
        }
        "step-clips" => {
            let path = args.pos(0, "glb path");
            let out_path = args
                .flag("out")
                .unwrap_or_else(|| fail("--out <stepped.glb> is required"))
                .to_string();
            let data =
                std::fs::read(&path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}")));
            let every = args
                .flag("every")
                .map_or(Ok(2), str::parse::<u32>)
                .unwrap_or_else(|_| fail("--every must be a whole number"));
            let fps = args.flag("fps").map(|v| {
                v.parse::<f64>()
                    .unwrap_or_else(|_| fail("--fps must be a number"))
            });
            let opts = arp_clone::glb_anim::Stepping {
                clips: csv(args.flag("clips")),
                every,
                fps,
                keep_smooth: csv(args.flag("keep-smooth")),
            };
            let (glb, report) =
                arp_clone::glb_anim::step_clips(&data, &opts).unwrap_or_else(|e| fail(&e));
            if let Err(e) = std::fs::write(&out_path, glb) {
                fail(&format!("cannot write {out_path}: {e}"));
            }
            eprintln!("wrote {out_path}");
            print!("{}", arp_clone::json::stringify(&report));
        }
        "split-clip" => {
            let path = args.pos(0, "glb path");
            let out_path = args
                .flag("out")
                .unwrap_or_else(|| fail("--out <split.glb> is required"))
                .to_string();
            let data =
                std::fs::read(&path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}")));
            let keys = args.flag("keys").map(|v| {
                v.parse::<usize>()
                    .unwrap_or_else(|_| fail("--keys must be a whole number"))
            });
            let opts = arp_clone::glb_anim::ClipSplit {
                clip: args
                    .flag("clip")
                    .unwrap_or_else(|| fail("--clip <name> is required"))
                    .to_string(),
                names: csv(args.flag("names")),
                keys,
            };
            let (glb, report) =
                arp_clone::glb_anim::split_clip(&data, &opts).unwrap_or_else(|e| fail(&e));
            if let Err(e) = std::fs::write(&out_path, glb) {
                fail(&format!("cannot write {out_path}: {e}"));
            }
            eprintln!("wrote {out_path}");
            print!("{}", arp_clone::json::stringify(&report));
        }
        "state-machine" => {
            let path = args.pos(0, "glb path");
            let data =
                std::fs::read(&path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}")));
            let blend = args
                .flag("blend")
                .map_or(Ok(0.2), str::parse::<f64>)
                .unwrap_or_else(|_| fail("--blend must be a number"));
            let clips = arp_clone::glb_anim::clip_summaries(&data).unwrap_or_else(|e| fail(&e));
            let name = std::path::Path::new(&path)
                .file_name()
                .map_or(path.clone(), |n| n.to_string_lossy().into_owned());
            let contract = args
                .flag("contract")
                .map(|c| arp_clone::anim_contract::load(c, &data).unwrap_or_else(|e| fail(&e)));
            let opts = arp_clone::state_machine::StateMachineOpts {
                default: args.flag("default").map(ToString::to_string),
                blend,
                contract,
            };
            let sm =
                arp_clone::state_machine::build(&clips, &name, &opts).unwrap_or_else(|e| fail(&e));
            let rendered = if args.has_switch("mermaid") {
                arp_clone::state_machine::to_mermaid(&sm)
            } else {
                arp_clone::json::stringify(&sm)
            };
            emit(&rendered, args.flag("out"));
        }
        "fit-template" => {
            let path = args.pos(0, "points.json path");
            let v = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let mut pairs: Vec<(String, Json)> = match v {
                Json::Arr(_) => vec![("points".into(), v)],
                Json::Obj(p) => p,
                _ => fail("points.json must be [[x,y,z],...] or {points, landmarks?, targets?}"),
            };
            let mut set = |k: &str, val: Json| {
                pairs.retain(|(n, _)| n != k);
                pairs.push((k.to_string(), val));
            };
            if let Some(p) = args.flag("preset") {
                set("preset", Json::s(p));
            }
            if let Some(l) = args.flag("landmarks") {
                set(
                    "landmarks",
                    arp_clone::json::parse(&read_file(l)).unwrap_or_else(|e| fail(&e)),
                );
            }
            if let Some(x) = args.flag("voxel") {
                set(
                    "voxel",
                    Json::num(
                        x.parse()
                            .unwrap_or_else(|_| fail("--voxel must be a number")),
                    ),
                );
            }
            if args.has_switch("free") {
                set("free", Json::Bool(true));
            }
            let out =
                arp_clone::template_fit::fit_json(&Json::Obj(pairs)).unwrap_or_else(|e| fail(&e));
            emit(&arp_clone::json::stringify(&out), args.flag("out"));
        }
        "pose-sheet" => {
            let path = args.pos(0, "input json path");
            let v = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let report = arp_clone::pose_sheet::sheet_json(&v).unwrap_or_else(|e| fail(&e));
            emit(&arp_clone::json::stringify(&report), args.flag("out"));
            if report.get("ok") != Some(&Json::Bool(true)) {
                exit(1);
            }
        }
        "check-delivery" => {
            let path = args.pos(0, "glb path");
            let data =
                std::fs::read(&path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}")));
            let height = args.flag("height").map(|h| {
                h.parse::<f64>()
                    .unwrap_or_else(|_| fail("--height must be a number (metres)"))
            });
            let want = arp_clone::delivery::load_expected(
                &path,
                args.flag("manifest"),
                args.flag("contract"),
                height,
            )
            .unwrap_or_else(|e| fail(&e));
            let report = arp_clone::delivery::check(&data, &want).unwrap_or_else(|e| fail(&e));
            emit(&arp_clone::json::stringify(&report), args.flag("out"));
            if report.get("ok") != Some(&Json::Bool(true)) {
                exit(1);
            }
        }
        "anim-contract" => {
            let path = args.pos(0, "glb path");
            let data =
                std::fs::read(&path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}")));
            let spec = args.flag("contract").unwrap_or("extras");
            let contract = arp_clone::anim_contract::load(spec, &data).unwrap_or_else(|e| fail(&e));
            let clips = arp_clone::glb_anim::clip_summaries(&data).unwrap_or_else(|e| fail(&e));
            let report = arp_clone::anim_contract::check(&contract, &clips);
            emit(&arp_clone::json::stringify(&report), args.flag("out"));
            if report.get("ok") != Some(&Json::Bool(true)) {
                exit(1);
            }
        }
        "validate-psk" => {
            let path = args.pos(0, "psk/psa path");
            let data =
                std::fs::read(&path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}")));
            match arp_clone::psk::describe(&data) {
                Ok(info) => emit(&arp_clone::json::stringify(&info), args.flag("out")),
                Err(e) => fail(&format!("invalid PSK/PSA {path}: {e}")),
            }
        }
        "facial" => {
            let path = args.pos(0, "rig.json path");
            let rig = RigDef::from_json_str(&read_file(&path))
                .unwrap_or_else(|e| fail(&format!("{path}: {e}")));
            let mode = args.flag("mode").unwrap_or("MIXED").to_string();
            let settings = FacialSettings {
                enabled: true,
                mode: mode.clone(),
                features: rig.facial.features.clone(),
            };
            let mut bones = facial::derive_facial_bones(&rig, &settings);
            let shape_keys = facial::facial_shape_keys(&settings);
            let mut out = vec![
                ("mode".to_string(), Json::s(&mode)),
                ("bone_count".to_string(), Json::num(bones.len() as f64)),
                (
                    "bones".to_string(),
                    Json::Arr(bones.iter().map(|b| Json::s(&b.name)).collect()),
                ),
                (
                    "shape_keys".to_string(),
                    Json::Arr(shape_keys.iter().map(|s| Json::s(s)).collect()),
                ),
            ];
            if let Some(face_path) = args.flag("face") {
                // place the bones the face landmarks locate; the rest keep the head-bone layout
                let face = arp_clone::json::parse(&read_file(face_path))
                    .unwrap_or_else(|e| fail(&format!("{face_path}: {e}")));
                let places = face.get("bones").and_then(Json::as_obj).unwrap_or_else(|| {
                    fail(&format!(
                        "{face_path}: no \"bones\" (is it face-shapes output with found=true?)"
                    ))
                });
                let mut fitted = Vec::new();
                for b in bones.iter_mut() {
                    let Some((_, p)) = places.iter().find(|(n, _)| *n == b.name) else {
                        continue;
                    };
                    let read = |k: &str| -> Option<Vec3> {
                        let a = p.get(k)?.as_arr()?;
                        Some(Vec3::new(
                            a.first()?.as_f64()? as f32,
                            a.get(1)?.as_f64()? as f32,
                            a.get(2)?.as_f64()? as f32,
                        ))
                    };
                    if let (Some(h), Some(t)) = (read("head"), read("tail")) {
                        b.head = h;
                        b.tail = t;
                        fitted.push(Json::s(&b.name));
                    }
                }
                let place = |p: Vec3| {
                    Json::Arr(p.to_array().iter().map(|x| Json::num(*x as f64)).collect())
                };
                out.push(("fitted".to_string(), Json::Arr(fitted)));
                out.push((
                    "placements".to_string(),
                    Json::obj(
                        bones
                            .iter()
                            .map(|b| {
                                (
                                    b.name.clone(),
                                    Json::obj(vec![
                                        ("head".into(), place(b.head)),
                                        ("tail".into(), place(b.tail)),
                                    ]),
                                )
                            })
                            .collect(),
                    ),
                ));
            }
            let out = Json::obj(out);
            emit(&arp_clone::json::stringify(&out), args.flag("out"));
        }
        "remap" => {
            if let Some(p) = args.flag("preset") {
                let doc = remap::preset_to_json(p).unwrap_or_else(|e| fail(&e));
                emit(&arp_clone::json::stringify(&doc), args.flag("out"));
            } else {
                let path = args.pos(0, "source_bones.json path (or --preset <name>)");
                let v = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
                let arr = v
                    .as_arr()
                    .unwrap_or_else(|| fail("source_bones.json must be [\"bone\",...]"));
                let mut sources: Vec<String> = arr
                    .iter()
                    .filter_map(|x| x.as_str().map(ToString::to_string))
                    .collect();
                if let Some(prefix) = args.flag("strip-prefix") {
                    sources = remap::replace_namespace(&sources, prefix, "");
                }
                let targets: Vec<String> = match args.flag("target") {
                    Some(tpath) => {
                        let tv =
                            arp_clone::json::parse(&read_file(tpath)).unwrap_or_else(|e| fail(&e));
                        tv.as_arr()
                            .unwrap_or_else(|| fail("target_bones.json must be [\"bone\",...]"))
                            .iter()
                            .filter_map(|x| x.as_str().map(ToString::to_string))
                            .collect()
                    }
                    None => skeleton::derive_deform_bones(&presets::human("character1"))
                        .into_iter()
                        .map(|b| b.name)
                        .collect(),
                };
                let (mapping, unmapped) = remap::auto_map(&sources, &targets);
                let out = Json::obj(vec![
                    (
                        "mapping".into(),
                        Json::Arr(
                            mapping
                                .iter()
                                .map(|e| {
                                    Json::obj(vec![
                                        ("source".into(), Json::s(&e.source)),
                                        ("target".into(), Json::s(&e.target)),
                                        ("heuristic".into(), Json::Bool(e.heuristic)),
                                    ])
                                })
                                .collect(),
                        ),
                    ),
                    (
                        "unmapped".into(),
                        Json::Arr(unmapped.iter().map(|s| Json::s(s)).collect()),
                    ),
                ]);
                emit(&arp_clone::json::stringify(&out), args.flag("out"));
            }
        }
        "preset" => {
            let preset = args.pos(0, "preset name");
            let name = args.flag("name").unwrap_or("character1");
            let rig = if preset == "human" {
                match args.flag("spine-count") {
                    Some(n) => {
                        let count: usize = n
                            .parse()
                            .unwrap_or_else(|_| fail("--spine-count must be a number (1..=64)"));
                        if !(1..=64).contains(&count) {
                            fail("--spine-count must be between 1 and 64");
                        }
                        presets::human_with_spine_count(name, count)
                    }
                    None => presets::human(name),
                }
            } else {
                presets::by_name(&preset, name).unwrap_or_else(|e| fail(&e))
            };
            let errors = rig.validate();
            if !errors.is_empty() {
                fail(&format!("preset is invalid: {}", errors.join("; ")));
            }
            emit(&rig.to_json_string(), args.flag("out"));
        }
        "validate" => {
            let path = args.pos(0, "rig.json path");
            let rig = RigDef::from_json_str(&read_file(&path))
                .unwrap_or_else(|e| fail(&format!("{path}: {e}")));
            let errors = rig.validate();
            if errors.is_empty() {
                println!(
                    "ok: '{}' is a valid {} rig with {} reference bones",
                    rig.name,
                    rig.preset,
                    rig.bones.len()
                );
            } else {
                for e in &errors {
                    eprintln!("error: {e}");
                }
                exit(1);
            }
        }
        "profile" => {
            let name = args.pos(0, "profile name");
            let profile = export_profiles::builtin(&name).unwrap_or_else(|e| fail(&e));
            emit(&profile.to_json_string(), args.flag("out"));
        }
        "solve" => {
            let path = args.pos(0, "markers.json path");
            let preset_name = args.flag("preset").unwrap_or("human");
            let v = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let arr = v
                .get("markers")
                .and_then(|x| x.as_arr())
                .or_else(|| v.as_arr())
                .unwrap_or_else(|| fail("markers.json must be an array or {\"markers\": [...]}"));
            let mut markers = smart::parse_markers(arr).unwrap_or_else(|e| fail(&e));
            if args.has_switch("mirror") {
                markers = smart::mirror_markers(&markers);
            }
            let template = presets::by_name(preset_name, "character1").unwrap_or_else(|e| fail(&e));
            let solved = smart::solve_body(&template, &markers);
            let errors = solved.validate();
            if !errors.is_empty() {
                fail(&format!("solved rig is invalid: {}", errors.join("; ")));
            }
            emit(&solved.to_json_string(), args.flag("out"));
        }
        "fingers" => {
            let path = args.pos(0, "points.json path");
            let voxel = args.voxel(0.008);
            let origin = args.flag("origin").map_or_else(Vec3::default, |s| {
                let [x, y, z] = parse_flag_vec3("origin", s).map(|v| v as f32);
                let p = Vec3::new(x, y, z);
                if !p.is_finite() {
                    fail("--origin must have finite coordinates");
                }
                p
            });
            let v = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let arr = v
                .as_arr()
                .unwrap_or_else(|| fail("points.json must be [[x,y,z],...]"));
            let points: Vec<Vec3> = arr.iter().map(|p| parse_vec3(p, "point")).collect();
            let fingers = smart::detect_fingers(&points, voxel, origin);
            let out = Json::Arr(
                fingers
                    .iter()
                    .map(|f| {
                        Json::obj(vec![
                            (
                                "centroid".into(),
                                Json::Arr(
                                    f.centroid
                                        .to_array()
                                        .iter()
                                        .map(|x| Json::num(*x as f64))
                                        .collect(),
                                ),
                            ),
                            (
                                "tip".into(),
                                Json::Arr(
                                    f.tip
                                        .to_array()
                                        .iter()
                                        .map(|x| Json::num(*x as f64))
                                        .collect(),
                                ),
                            ),
                            (
                                "direction".into(),
                                Json::Arr(
                                    f.direction
                                        .to_array()
                                        .iter()
                                        .map(|x| Json::num(*x as f64))
                                        .collect(),
                                ),
                            ),
                            ("voxel_count".into(), Json::num(f.voxel_count as f64)),
                            ("is_thumb".into(), Json::Bool(f.is_thumb)),
                        ])
                    })
                    .collect(),
            );
            emit(&arp_clone::json::stringify(&out), args.flag("out"));
        }
        "export-skeleton" => {
            let path = args.pos(0, "rig.json path");
            let profile_name = args
                .flag("profile")
                .unwrap_or(export_profiles::DEFAULT_PROFILE);
            let profile = export_profiles::builtin(profile_name).unwrap_or_else(|e| fail(&e));
            let out_path = args
                .flag("out")
                .unwrap_or_else(|| fail("missing --out <file.glb>"));
            let rig = RigDef::from_json_str(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            // a `.psk` target gets an Unreal ActorX skeleton, as MCP `export_skeleton_psk` writes, not a GLB
            // under the wrong extension
            if out_path.to_ascii_lowercase().ends_with(".psk") {
                let errs = rig.validate();
                if !errs.is_empty() {
                    fail(&format!("rig invalid: {}", errs.join("; ")));
                }
                if !args.flags_all("action").is_empty() {
                    fail("--action is for GLB output; a PSK holds no clips");
                }
                let scale = profile.setting_f64("unit_scale", 100.0) as f32;
                let data = arp_clone::psk::psk_from_rig(&rig, &profile, scale, None)
                    .unwrap_or_else(|e| fail(&e));
                let bytes = arp_clone::psk::write_psk(&data).unwrap_or_else(|e| fail(&e));
                std::fs::write(out_path, &bytes)
                    .unwrap_or_else(|e| fail(&format!("cannot write '{out_path}': {e}")));
                eprintln!(
                    "wrote {out_path} ({} bytes, {} bones)",
                    bytes.len(),
                    data.bones.len()
                );
                return;
            }
            let actions = args
                .flags_all("action")
                .into_iter()
                .map(str::parse::<ActionRange>)
                .collect::<Result<Vec<_>, _>>()
                .unwrap_or_else(|e| fail(&e));
            let result =
                write_skeleton(&rig, &profile, &actions, out_path).unwrap_or_else(|e| fail(&e));
            eprintln!("wrote {}", result.manifest_path);
            eprintln!("wrote {out_path} ({} bytes)", result.byte_length);
        }
        "skeleton" => {
            let path = args.pos(0, "rig.json path");
            let rig = RigDef::from_json_str(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let doc = arp_clone::skeleton::skeleton_json(&rig);
            emit(&arp_clone::json::stringify(&doc), args.flag("out"));
        }
        "audit" => {
            let path = args.pos(0, "rig.json path");
            let rig = RigDef::from_json_str(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let report = audit::audit_rig(&rig, None);
            emit(
                &arp_clone::json::stringify(&report.to_json()),
                args.flag("out"),
            );
            if report.score < 100 {
                exit(1);
            }
        }
        "face-shapes" => {
            let path = args.pos(
                0,
                "face JSON path ({vertices, triangles, head?, parts?, keys?, jaw_degrees?})",
            );
            let input = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let result = arp_clone::face::face_shapes_json(&input).unwrap_or_else(|e| fail(&e));
            emit(
                &arp_clone::json::stringify_compact(&result),
                args.flag("out"),
            );
            if result.get("found").and_then(Json::as_bool) != Some(true) {
                exit(1);
            }
        }
        "transfer-weights" | "clothing-stress" | "cull-hidden" | "inside-mesh" | "fit-clothing" => {
            let path = args.pos(0, "input JSON path");
            let mut input = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            if command == "clothing-stress" {
                if let Json::Obj(pairs) = &mut input {
                    for (flag, key) in [("glb", "glb_path"), ("clip", "clip")] {
                        if let Some(v) = args.flag(flag) {
                            pairs.retain(|(k, _)| k != key);
                            pairs.push((key.to_string(), Json::s(v)));
                        }
                    }
                }
            }
            let result = match command.as_str() {
                "transfer-weights" => arp_clone::clothing::transfer_weights_surface_json(&input),
                "clothing-stress" => arp_clone::clothing::clothing_stress_json(&input),
                "cull-hidden" => arp_clone::clothing::cull_hidden_faces_json(&input),
                "fit-clothing" => arp_clone::garment_fit::fit_clothing_json(&input),
                _ => arp_clone::surface::inside_mesh_json(&input),
            }
            .unwrap_or_else(|e| fail(&e));
            emit(
                &arp_clone::json::stringify_compact(&result),
                args.flag("out"),
            );
            if result.get("pass").and_then(Json::as_bool) == Some(false) {
                exit(1);
            }
        }
        "pose-from-points" => {
            let path = args.pos(0, "points JSON path");
            let mut input = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            if let Json::Obj(pairs) = &mut input {
                for (flag, key) in [
                    ("glb", "glb_path"),
                    ("glb-out", "out_path"),
                    ("clip", "clip"),
                ] {
                    if let Some(v) = args.flag(flag) {
                        pairs.retain(|(k, _)| k != key);
                        pairs.push((key.to_string(), Json::s(v)));
                    }
                }
            }
            let result =
                arp_clone::pose_points::pose_from_points_json(&input).unwrap_or_else(|e| fail(&e));
            emit(
                &arp_clone::json::stringify_compact(&result),
                args.flag("out"),
            );
        }
        "audit-animation"
        | "audit-clip"
        | "fabrik"
        | "bind-geodesic"
        | "bind-voxel-geodesic"
        | "bind-volumetric-geodesic"
        | "refine-rig"
        | "mst-skeleton" => {
            let path = args.pos(0, "input JSON path");
            let input = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let result = match command.as_str() {
                "audit-animation" => audit::audit_animation_json(&input),
                "audit-clip" => audit::audit_clip_json(&input),
                "fabrik" => kinematics::solve_fabrik_json(&input),
                "bind-geodesic" => arp_clone::skin::bind_geodesic_json(&input),
                "bind-voxel-geodesic" => arp_clone::skin::bind_voxel_geodesic_json(&input),
                "bind-volumetric-geodesic" => {
                    arp_clone::skin::bind_volumetric_geodesic_json(&input)
                }
                "refine-rig" => arp_clone::skin_metrics::refine_rig_json(&input),
                _ => skeletonize::extract_mst_skeleton_json(&input),
            }
            .unwrap_or_else(|e| fail(&e));
            emit(&arp_clone::json::stringify(&result), args.flag("out"));
            let audit_failed = result.get("valid").and_then(Json::as_bool) == Some(false)
                || result.get("ok").and_then(Json::as_bool) == Some(false);
            let unweighted = result
                .get("unweighted_vertices")
                .and_then(Json::as_arr)
                .is_some_and(|vertices| !vertices.is_empty());
            if audit_failed || unweighted {
                exit(1);
            }
        }
        "generate-hair-bones" => {
            let path = args.pos(0, "hair guide JSON");
            let input = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let result = arp_clone::hair::generate(&input).unwrap_or_else(|e| fail(&e));
            emit(&arp_clone::json::stringify(&result), args.flag("out"));
        }
        "classify-parts" | "detect-springs" => {
            let input = if let Some(preset) = args.flag("preset") {
                Json::obj(vec![("preset".into(), Json::s(preset))])
            } else {
                let path = args.pos(0, "bones.json or rig.json path (or --preset P)");
                let parsed = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
                // Accept either a raw RigDef (schema == arpc.rig), a bone array, or {bones|rig|preset}.
                if parsed.get("schema").and_then(Json::as_str) == Some(arp_clone::rigdef::SCHEMA) {
                    Json::obj(vec![("rig".into(), parsed)])
                } else {
                    parsed
                }
            };
            let result = if command == "classify-parts" {
                audit::classify_parts_json(&input)
            } else {
                arp_clone::spring::detect_spring_chains_json(&input)
            }
            .unwrap_or_else(|e| fail(&e));
            emit(&arp_clone::json::stringify(&result), args.flag("out"));
        }
        "generate-cycle" => {
            let cycle_name = args.pos(0, "cycle name (walk|run|idle|wave|talk)");
            let kind = kinematics::CycleKind::parse(&cycle_name).unwrap_or_else(|e| fail(&e));
            let rig = match args.flag("rig") {
                Some(rpath) => {
                    RigDef::from_json_str(&read_file(rpath)).unwrap_or_else(|e| fail(&e))
                }
                None => {
                    let pname = args.flag("preset").unwrap_or("human");
                    let cname = args.flag("name").unwrap_or("character1");
                    presets::by_name(pname, cname).unwrap_or_else(|e| fail(&e))
                }
            };
            let parse_opt_f64 = |key: &str| -> Option<f64> {
                args.flag(key).map(|v| {
                    v.parse::<f64>()
                        .ok()
                        .filter(|x| x.is_finite())
                        .unwrap_or_else(|| fail(&format!("--{key} must be a finite number")))
                })
            };
            let seed = args
                .flag("seed")
                .map(|v| {
                    v.parse::<u64>()
                        .unwrap_or_else(|_| fail("--seed must be a non-negative integer"))
                })
                .unwrap_or(42);
            let cfg = kinematics::CycleConfig {
                kind,
                duration: parse_opt_f64("duration").unwrap_or(2.0),
                fps: parse_opt_f64("fps").unwrap_or(30.0),
                speed: parse_opt_f64("speed"),
                stride: parse_opt_f64("stride"),
                seed,
                ground_z: parse_opt_f64("ground").unwrap_or(0.0),
                ..kinematics::CycleConfig::default()
            };
            let cycle =
                kinematics::generate_procedural_cycle(&rig, &cfg).unwrap_or_else(|e| fail(&e));
            let mut doc = cycle.to_json();
            if let Some(glb_out) = args.flag("glb-out") {
                let profile_name = args
                    .flag("profile")
                    .unwrap_or(export_profiles::DEFAULT_PROFILE);
                let profile = export_profiles::builtin(profile_name).unwrap_or_else(|e| fail(&e));
                let action = ActionRange {
                    name: cycle.cycle.as_str().to_string(),
                    frame_start: 0,
                    frame_end: cycle.frames.len().saturating_sub(1) as i64,
                };
                let exported = arp_clone::gltf::write_skeleton_with_foot_plants(
                    &rig,
                    &profile,
                    &[action],
                    &cycle.foot_plants,
                    glb_out,
                )
                .unwrap_or_else(|e| fail(&e));
                eprintln!("wrote {glb_out} ({} bytes)", exported.byte_length);
                eprintln!("wrote {}", exported.manifest_path);
                if let Json::Obj(pairs) = &mut doc {
                    pairs.push(("glb_path".into(), Json::s(glb_out)));
                    pairs.push(("manifest_path".into(), Json::s(&exported.manifest_path)));
                }
            }
            emit(&arp_clone::json::stringify(&doc), args.flag("out"));
        }
        "morph-rig" => {
            let path = args.pos(0, "morph-rig spec JSON path");
            let spec = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let plane = match spec.get("plane").and_then(Json::as_str) {
                None => arp_clone::skin::PlanarPlane::Xz,
                Some(p) => arp_clone::skin::PlanarPlane::parse(p).unwrap_or_else(|e| fail(&e)),
            };
            let radius = spec.get("radius").and_then(Json::as_f64).unwrap_or(0.0) as f32;
            let mut morph = if let Some(mr) = spec.get("morph_rig") {
                arp_clone::skin::MorphRig::from_json(mr).unwrap_or_else(|e| fail(&e))
            } else {
                let rig = match spec.get("rig_path").and_then(Json::as_str) {
                    Some(rp) => RigDef::from_json_str(&read_file(rp)).unwrap_or_else(|e| fail(&e)),
                    None => {
                        let pname = spec
                            .get("preset")
                            .and_then(Json::as_str)
                            .unwrap_or("stickman_2d");
                        let cname = spec
                            .get("name")
                            .and_then(Json::as_str)
                            .unwrap_or("stickman");
                        presets::by_name(pname, cname).unwrap_or_else(|e| fail(&e))
                    }
                };
                arp_clone::skin::MorphRig::from_rig_def(&rig, plane, radius)
                    .unwrap_or_else(|e| fail(&e))
            };
            if let Some(angles_arr) = spec.get("local_angles_rad").and_then(Json::as_arr) {
                let angles: Vec<f32> = angles_arr
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        v.as_f64()
                            .filter(|x| x.is_finite())
                            .map(|x| x as f32)
                            .unwrap_or_else(|| {
                                fail(&format!("local_angles_rad[{i}] must be a finite number"))
                            })
                    })
                    .collect();
                let root_t = match spec.get("root_translation").and_then(Json::as_arr) {
                    Some(a) if a.len() == 2 => [
                        a[0].as_f64().unwrap_or(0.0) as f32,
                        a[1].as_f64().unwrap_or(0.0) as f32,
                    ],
                    _ => [0.0, 0.0],
                };
                morph
                    .apply_local_rotations(&angles, root_t)
                    .unwrap_or_else(|e| fail(&e));
            }
            let max_inf = spec
                .get("max_influences")
                .and_then(Json::as_f64)
                .map(|n| n as usize)
                .unwrap_or(4);
            let vertices: Vec<[f32; 2]> =
                spec.get("vertices")
                    .and_then(Json::as_arr)
                    .map(|arr| {
                        arr.iter()
                            .enumerate()
                            .map(|(i, v)| {
                                let pair =
                                    v.as_arr().filter(|a| a.len() == 2).unwrap_or_else(|| {
                                        fail(&format!("vertices[{i}] must be [u, v]"))
                                    });
                                let x = pair[0].as_f64().filter(|n| n.is_finite()).unwrap_or_else(
                                    || fail(&format!("vertices[{i}][0] must be finite")),
                                ) as f32;
                                let y = pair[1].as_f64().filter(|n| n.is_finite()).unwrap_or_else(
                                    || fail(&format!("vertices[{i}][1] must be finite")),
                                ) as f32;
                                [x, y]
                            })
                            .collect()
                    })
                    .unwrap_or_default();
            let weights = morph
                .bind_2d_lbs(&vertices, max_inf)
                .unwrap_or_else(|e| fail(&e));
            let deformed = morph
                .deform_2d_lbs(&vertices, &weights)
                .unwrap_or_else(|e| fail(&e));
            let mut fields = vec![
                ("morph_rig".into(), morph.to_json()),
                (
                    "weights".into(),
                    Json::Arr(
                        weights
                            .iter()
                            .map(|vw| {
                                Json::Arr(
                                    vw.iter()
                                        .map(|(bn, w)| {
                                            Json::Arr(vec![Json::s(bn), Json::num(*w as f64)])
                                        })
                                        .collect(),
                                )
                            })
                            .collect(),
                    ),
                ),
                (
                    "deformed_vertices".into(),
                    Json::Arr(
                        deformed
                            .iter()
                            .map(|p| {
                                Json::Arr(vec![Json::num(p[0] as f64), Json::num(p[1] as f64)])
                            })
                            .collect(),
                    ),
                ),
            ];
            if let Some(glb_out) = args.flag("glb-out") {
                let tris_arr = spec
                    .get("triangles")
                    .and_then(Json::as_arr)
                    .unwrap_or_else(|| fail("triangles array is required when --glb-out is set"));
                let triangles: Vec<[u32; 3]> = tris_arr
                    .iter()
                    .enumerate()
                    .map(|(i, t)| {
                        let a = t
                            .as_arr()
                            .filter(|x| x.len() == 3)
                            .unwrap_or_else(|| fail(&format!("triangles[{i}] must be [a, b, c]")));
                        [
                            a[0].as_f64().unwrap_or(0.0) as u32,
                            a[1].as_f64().unwrap_or(0.0) as u32,
                            a[2].as_f64().unwrap_or(0.0) as u32,
                        ]
                    })
                    .collect();
                let profile_name = args
                    .flag("profile")
                    .unwrap_or(export_profiles::DEFAULT_PROFILE);
                let profile = export_profiles::builtin(profile_name).unwrap_or_else(|e| fail(&e));
                let glb = arp_clone::gltf::morph_rig_glb(
                    &morph, &vertices, &triangles, &weights, &profile,
                )
                .unwrap_or_else(|e| fail(&e));
                if let Err(e) = std::fs::write(glb_out, &glb) {
                    fail(&format!("cannot write '{glb_out}': {e}"));
                }
                eprintln!("wrote {glb_out} ({} bytes)", glb.len());
                fields.push(("glb_path".into(), Json::s(glb_out)));
                fields.push(("glb_bytes".into(), Json::num(glb.len() as f64)));
            }
            emit(
                &arp_clone::json::stringify(&Json::obj(fields)),
                args.flag("out"),
            );
        }
        "classify" => {
            let path = args.pos(0, "points.json path");
            let v = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let arr = v
                .as_arr()
                .unwrap_or_else(|| fail("points.json must be [[x,y,z],...]"));
            let points: Vec<Vec3> = arr.iter().map(|p| parse_vec3(p, "point")).collect();
            let result = skeletonize::classify_creature(&points);
            emit(
                &arp_clone::json::stringify(&result.to_json()),
                args.flag("out"),
            );
        }
        "fit-quadruped" => {
            let path = args.pos(0, "points.json path");
            let v = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let arr = v
                .as_arr()
                .unwrap_or_else(|| fail("points.json must be [[x,y,z],...]"));
            let points: Vec<Vec3> = arr.iter().map(|p| parse_vec3(p, "point")).collect();
            let fit = arp_clone::quadruped::fit_quadruped(&points, args.flag("preset"))
                .unwrap_or_else(|e| fail(&e));
            emit(
                &arp_clone::json::stringify(&fit.to_json()),
                args.flag("out"),
            );
        }
        "skeletonize" => {
            let path = args.pos(0, "points.json path");
            let voxel = args.voxel(0.06);
            let v = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let arr = v
                .as_arr()
                .unwrap_or_else(|| fail("points.json must be [[x,y,z],...]"));
            let points: Vec<Vec3> = arr.iter().map(|p| parse_vec3(p, "point")).collect();
            let skel = skeletonize::extract_curve_skeleton(&points, voxel);
            emit(
                &arp_clone::json::stringify(&skel.to_json()),
                args.flag("out"),
            );
        }
        "normalize-pose" => {
            let path = args.pos(0, "rig.json path");
            let angle = args.number("angle", 45.0);
            let rig = RigDef::from_json_str(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let res = skeletonize::normalize_to_a_pose(&rig, angle);
            emit(&res.rig.to_json_string(), args.flag("out"));
        }
        "foot-lock" => {
            let path = args.pos(0, "positions.json path");
            let ground_z = args.number("ground", 0.0);
            let v = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let arr = v
                .as_arr()
                .unwrap_or_else(|| fail("positions.json must be [[x,y,z],...]"));
            let positions: Vec<Vec3> = arr.iter().map(|p| parse_vec3(p, "position")).collect();
            let (out_pos, locked) =
                kinematics::solve_foot_locking(&positions, ground_z, 0.03, 0.03, 3);
            let locked_count = locked.iter().filter(|&&b| b).count();
            let out = Json::obj(vec![
                ("locked_frame_count".into(), Json::num(locked_count as f64)),
                (
                    "locked".into(),
                    Json::Arr(locked.iter().map(|&b| Json::Bool(b)).collect()),
                ),
                (
                    "positions".into(),
                    Json::Arr(
                        out_pos
                            .iter()
                            .map(|p| {
                                Json::Arr(vec![
                                    Json::num(p.x as f64),
                                    Json::num(p.y as f64),
                                    Json::num(p.z as f64),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]);
            emit(&arp_clone::json::stringify(&out), args.flag("out"));
        }
        "gen-data" => {
            // Regenerate the Blender host binding's bundled data files:
            // <preset>.json (RigDef) and <preset>_skeleton.json (arpc.skeleton).
            let dir = args.pos(0, "output directory");
            if let Err(e) = std::fs::create_dir_all(&dir) {
                fail(&format!("cannot create {dir}: {e}"));
            }
            for preset in presets::PRESET_NAMES {
                let rig = presets::by_name(preset, "character1").unwrap_or_else(|e| fail(&e));
                let rig_path = format!("{dir}/{preset}.json");
                let skel_path = format!("{dir}/{preset}_skeleton.json");
                if let Err(e) = std::fs::write(&rig_path, rig.to_json_string()) {
                    fail(&format!("cannot write {rig_path}: {e}"));
                }
                let doc = arp_clone::skeleton::skeleton_json(&rig);
                if let Err(e) = std::fs::write(&skel_path, arp_clone::json::stringify(&doc)) {
                    fail(&format!("cannot write {skel_path}: {e}"));
                }
                eprintln!("wrote {rig_path} and {skel_path}");
            }
            // Spine-count variants for the Blender binding's spine selector.
            for count in [1usize, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64] {
                let rig = presets::human_with_spine_count("character1", count);
                let rig_path = format!("{dir}/human_spine{count}.json");
                let skel_path = format!("{dir}/human_spine{count}_skeleton.json");
                if let Err(e) = std::fs::write(&rig_path, rig.to_json_string()) {
                    fail(&format!("cannot write {rig_path}: {e}"));
                }
                let doc = arp_clone::skeleton::skeleton_json(&rig);
                if let Err(e) = std::fs::write(&skel_path, arp_clone::json::stringify(&doc)) {
                    fail(&format!("cannot write {skel_path}: {e}"));
                }
                eprintln!("wrote {rig_path} and {skel_path}");
            }
        }
        "quickrig" => {
            let path = args.pos(0, "bones.json path");
            let v = arp_clone::json::parse(&read_file(&path)).unwrap_or_else(|e| fail(&e));
            let arr = v
                .as_arr()
                .unwrap_or_else(|| fail("bones.json must be [\"bone\",...]"));
            let bones: Vec<String> = arr
                .iter()
                .filter_map(|x| x.as_str().map(ToString::to_string))
                .collect();
            let report = quickrig::analyze(&bones);
            let out = Json::obj(vec![
                (
                    "mapped".into(),
                    Json::Arr(
                        report
                            .mapped
                            .iter()
                            .map(|(a, b)| {
                                Json::obj(vec![
                                    ("source".into(), Json::s(a)),
                                    ("target".into(), Json::s(b)),
                                ])
                            })
                            .collect(),
                    ),
                ),
                (
                    "orphans".into(),
                    Json::Arr(report.orphans.iter().map(|s| Json::s(s)).collect()),
                ),
                (
                    "limbs_detected".into(),
                    Json::Arr(report.limbs_detected.iter().map(|s| Json::s(s)).collect()),
                ),
                (
                    "twist_scheme".into(),
                    Json::Arr(
                        report
                            .twist_scheme
                            .iter()
                            .map(|(a, b)| {
                                Json::obj(vec![
                                    ("limb".into(), Json::s(a)),
                                    ("scheme".into(), Json::s(b)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]);
            emit(&arp_clone::json::stringify(&out), args.flag("out"));
        }
        other => {
            eprintln!("error: unknown command '{other}'\n\n{HELP}");
            exit(1);
        }
    }
}
