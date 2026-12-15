//! GLB animation contract checks and in-place animation repairs.
//!
//! * [`check_contract`] — required clips and joints, and a minimum number of joints whose rotation actually changes
//!   in each required clip (an exported clip with no moving rotation is caught before rendering).
//! * [`repair_loops`] — closes the loop seam of cyclic clips by blending the last fraction of every channel back to
//!   its first sample (smoothstep weight), so a clip repeated back to back has no pop.
//! * [`rezero_yaw`] — removes the frame-0 heading (twist about an axis in the parent space of one node, measured
//!   against the node's rest rotation) from a whole clip, so a clip that starts turned sideways faces forward. Rest
//!   relative matters for quadrupeds: their root bone lies along the spine, and its rest roll is not a heading.
//!
//! Clip names match exactly or by the part after the last `|` (Blender exports `Armature|Walk`). The repairs only
//! rewrite float samples inside the BIN chunk: the JSON chunk and the file layout stay byte-identical, so every other
//! consumer of the file is unaffected. Only `LINEAR` and `STEP` samplers with float outputs are edited; `CUBICSPLINE`
//! samplers are reported and left untouched.

use crate::json::Json;

const ROTATION_EPS: f64 = 1e-3;

/// GLB split into its JSON document and the location of the BIN chunk payload.
struct Glb {
    doc: Json,
    bin_start: usize,
    bin_len: usize,
}

fn u32_at(data: &[u8], at: usize) -> Result<usize, String> {
    data.get(at..at + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        .ok_or_else(|| "truncated GLB".to_string())
}

fn parse_glb(data: &[u8]) -> Result<Glb, String> {
    if data.len() < 20 || &data[0..4] != b"glTF" {
        return Err("not a GLB file (bad magic or too small)".into());
    }
    let json_len = u32_at(data, 12)?;
    if &data[16..20] != b"JSON" || 20 + json_len > data.len() {
        return Err("GLB JSON chunk is missing or truncated".into());
    }
    let text = std::str::from_utf8(&data[20..20 + json_len])
        .map_err(|e| format!("JSON chunk is not UTF-8: {e}"))?;
    let doc = crate::json::parse(text)?;
    let bin_off = 20 + json_len;
    let (bin_start, bin_len) =
        if bin_off + 8 <= data.len() && &data[bin_off + 4..bin_off + 8] == b"BIN\x00" {
            let len = u32_at(data, bin_off)?;
            if bin_off + 8 + len > data.len() {
                return Err("BIN chunk extends past EOF".into());
            }
            (bin_off + 8, len)
        } else {
            (data.len(), 0)
        };
    Ok(Glb {
        doc,
        bin_start,
        bin_len,
    })
}

fn index(v: Option<&Json>) -> Option<usize> {
    v.and_then(Json::as_f64)
        .filter(|f| *f >= 0.0 && f.fract() == 0.0)
        .map(|f| f as usize)
}

fn arr<'a>(doc: &'a Json, key: &str) -> &'a [Json] {
    doc.get(key)
        .and_then(Json::as_arr)
        .map_or(&[], Vec::as_slice)
}

/// Byte offsets (absolute, in the file) of each element of a float accessor, plus its component count.
struct FloatAccessor {
    offsets: Vec<usize>,
    comps: usize,
}

/// Component count an animation accessor must have: times are scalars, rotations quaternions, the rest vectors.
fn comps_for(path: &str) -> usize {
    match path {
        "rotation" => 4,
        "translation" | "scale" => 3,
        _ => 1,
    }
}

/// Resolve a FLOAT accessor of exactly `want` components. Every bound is checked (with overflow-safe arithmetic)
/// before any per-element allocation, so a corrupt `count` or offset is an error, never a huge allocation or panic.
fn float_accessor(glb: &Glb, idx: usize, want: usize) -> Result<FloatAccessor, String> {
    let acc = arr(&glb.doc, "accessors")
        .get(idx)
        .ok_or(format!("accessor {idx} does not exist"))?;
    if acc.get("sparse").is_some() {
        return Err(format!("accessor {idx} is sparse (not supported)"));
    }
    if index(acc.get("componentType")) != Some(5126) {
        return Err(format!(
            "accessor {idx} is not FLOAT (quantized animation is not supported)"
        ));
    }
    let comps = match acc.get("type").and_then(Json::as_str) {
        Some("SCALAR") => 1,
        Some("VEC3") => 3,
        Some("VEC4") => 4,
        Some("MAT4") => 16,
        other => return Err(format!("accessor {idx} has unsupported type {other:?}")),
    };
    if comps != want {
        return Err(format!(
            "accessor {idx} has {comps} component(s) per element, expected {want}"
        ));
    }
    let count = index(acc.get("count")).ok_or(format!("accessor {idx} has no count"))?;
    let view_idx =
        index(acc.get("bufferView")).ok_or(format!("accessor {idx} has no bufferView"))?;
    let view = arr(&glb.doc, "bufferViews")
        .get(view_idx)
        .ok_or(format!("bufferView {view_idx} does not exist"))?;
    if index(view.get("buffer")) != Some(0) {
        return Err(format!("bufferView {view_idx} is not in the GLB BIN chunk"));
    }
    let elem = comps * 4;
    let stride = index(view.get("byteStride")).unwrap_or(elem);
    if stride < elem {
        return Err(format!(
            "bufferView {view_idx} byteStride {stride} is smaller than one element ({elem} bytes)"
        ));
    }
    let view_off = index(view.get("byteOffset")).unwrap_or(0);
    let acc_off = index(acc.get("byteOffset")).unwrap_or(0);
    let past = || format!("accessor {idx} extends past its bufferView or the BIN chunk");
    // Bytes the accessor spans inside its view: offset + (count - 1) * stride + one element.
    let span = match count.checked_sub(1) {
        None => 0,
        Some(k) => k
            .checked_mul(stride)
            .and_then(|b| b.checked_add(acc_off))
            .and_then(|b| b.checked_add(elem))
            .ok_or_else(past)?,
    };
    let view_len = index(view.get("byteLength")).unwrap_or(glb.bin_len);
    let view_end = view_off.checked_add(view_len).ok_or_else(past)?;
    if span > view_len || view_end > glb.bin_len {
        return Err(past());
    }
    let base = glb.bin_start + view_off + acc_off;
    let offsets: Vec<usize> = (0..count).map(|k| base + k * stride).collect();
    Ok(FloatAccessor { offsets, comps })
}

fn read(data: &[u8], acc: &FloatAccessor) -> Vec<Vec<f64>> {
    acc.offsets
        .iter()
        .map(|&o| {
            (0..acc.comps)
                .map(|c| {
                    let b = &data[o + 4 * c..o + 4 * c + 4];
                    f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64
                })
                .collect()
        })
        .collect()
}

fn write(data: &mut [u8], acc: &FloatAccessor, values: &[Vec<f64>]) {
    for (&o, v) in acc.offsets.iter().zip(values) {
        for (c, x) in v.iter().enumerate() {
            data[o + 4 * c..o + 4 * c + 4].copy_from_slice(&(*x as f32).to_le_bytes());
        }
    }
}

/// True when `name` is `want` or ends with `|want`.
pub fn clip_matches(name: &str, want: &str) -> bool {
    name == want || name.rsplit('|').next() == Some(want)
}

fn node_name(doc: &Json, idx: Option<usize>) -> String {
    idx.and_then(|i| arr(doc, "nodes").get(i))
        .and_then(|n| n.get("name"))
        .and_then(Json::as_str)
        .unwrap_or("?")
        .to_string()
}

fn find_clips<'a>(doc: &'a Json, clips: &[String]) -> Result<Vec<(String, &'a Json)>, String> {
    let anims = arr(doc, "animations");
    let mut out = Vec::new();
    for want in clips {
        let found = anims
            .iter()
            .find(|a| {
                a.get("name")
                    .and_then(Json::as_str)
                    .is_some_and(|n| clip_matches(n, want))
            })
            .ok_or(format!("clip '{want}' not found in the GLB"))?;
        out.push((want.clone(), found));
    }
    Ok(out)
}

// ---------------------------------------------------------------- quaternions [x, y, z, w]

fn qdot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn qnorm(q: &[f64]) -> Vec<f64> {
    let n = qdot(q, q).sqrt();
    if n == 0.0 {
        vec![0.0, 0.0, 0.0, 1.0]
    } else {
        q.iter().map(|v| v / n).collect()
    }
}

fn qmul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let (ax, ay, az, aw) = (a[0], a[1], a[2], a[3]);
    let (bx, by, bz, bw) = (b[0], b[1], b[2], b[3]);
    vec![
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

fn qconj(q: &[f64]) -> Vec<f64> {
    vec![-q[0], -q[1], -q[2], q[3]]
}

fn qrotate(q: &[f64], v: &[f64]) -> Vec<f64> {
    let p = qmul(&qmul(q, &[v[0], v[1], v[2], 0.0]), &qconj(q));
    p[..3].to_vec()
}

/// Angle in radians between two orientations (sign-independent).
fn qangle(a: &[f64], b: &[f64]) -> f64 {
    2.0 * (qdot(&qnorm(a), &qnorm(b)).abs().clamp(0.0, 1.0)).acos()
}

fn qslerp(a: &[f64], b: &[f64], t: f64) -> Vec<f64> {
    let a = qnorm(a);
    let mut b = qnorm(b);
    let mut d = qdot(&a, &b);
    if d < 0.0 {
        b = b.iter().map(|v| -v).collect();
        d = -d;
    }
    if d > 0.9995 {
        return qnorm(
            &a.iter()
                .zip(&b)
                .map(|(x, y)| x + (y - x) * t)
                .collect::<Vec<_>>(),
        );
    }
    let th = d.clamp(-1.0, 1.0).acos();
    let (s, sa, sb) = (th.sin(), ((1.0 - t) * th).sin(), (t * th).sin());
    a.iter()
        .zip(&b)
        .map(|(x, y)| (x * sa + y * sb) / s)
        .collect()
}

/// Rest (bind) rotation of a node: its `rotation`, the rotation part of its `matrix`, or identity.
fn rest_rotation(doc: &Json, node: usize) -> Vec<f64> {
    let nd = arr(doc, "nodes").get(node);
    let nums = |key: &str| -> Option<Vec<f64>> {
        nd.and_then(|n| n.get(key))
            .and_then(Json::as_arr)
            .map(|a| a.iter().filter_map(Json::as_f64).collect())
    };
    if let Some(q) = nums("rotation").filter(|q| q.len() == 4) {
        return qnorm(&q);
    }
    if let Some(m) = nums("matrix").filter(|m| m.len() == 16) {
        // Column-major; normalize the basis columns to drop scale, then convert the 3x3 to a quaternion.
        let col = |c: usize| {
            let v = [m[4 * c], m[4 * c + 1], m[4 * c + 2]];
            let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
            [v[0] / n, v[1] / n, v[2] / n]
        };
        let (x, y, z) = (col(0), col(1), col(2));
        let (m00, m11, m22) = (x[0], y[1], z[2]);
        let tr = m00 + m11 + m22;
        let q = if tr > 0.0 {
            let s = (tr + 1.0).sqrt() * 2.0;
            vec![
                (y[2] - z[1]) / s,
                (z[0] - x[2]) / s,
                (x[1] - y[0]) / s,
                0.25 * s,
            ]
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
            vec![
                0.25 * s,
                (y[0] + x[1]) / s,
                (z[0] + x[2]) / s,
                (y[2] - z[1]) / s,
            ]
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
            vec![
                (y[0] + x[1]) / s,
                0.25 * s,
                (z[1] + y[2]) / s,
                (z[0] - x[2]) / s,
            ]
        } else {
            let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
            vec![
                (z[0] + x[2]) / s,
                (z[1] + y[2]) / s,
                0.25 * s,
                (x[1] - y[0]) / s,
            ]
        };
        return qnorm(&q);
    }
    vec![0.0, 0.0, 0.0, 1.0]
}

/// Twist of `q` about the unit `axis` (swing-twist decomposition), or identity when undefined.
fn twist(q: &[f64], axis: &[f64; 3]) -> Vec<f64> {
    let proj = q[0] * axis[0] + q[1] * axis[1] + q[2] * axis[2];
    let t = [axis[0] * proj, axis[1] * proj, axis[2] * proj, q[3]];
    if qdot(&t, &t) < 1e-12 {
        vec![0.0, 0.0, 0.0, 1.0]
    } else {
        qnorm(&t)
    }
}

// ---------------------------------------------------------------- contract

/// A named set of joints of which at least one must rotate in every required clip (for example one leg).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JointGroup {
    pub name: String,
    pub joints: Vec<String>,
}

/// Requirements checked by [`check_contract`].
#[derive(Debug, Clone, Default)]
pub struct ClipContract {
    pub clips: Vec<String>,
    pub bones: Vec<String>,
    /// Minimum joints whose rotation changes within each required clip (0 disables the check).
    pub min_rot_bones: usize,
    /// Groups that must each have a rotating joint in every required clip. A joint count alone lets a locomotion
    /// clip pass with a frozen leg (or with only the tail moving); one group per leg catches that.
    pub moving_groups: Vec<JointGroup>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Right,
}

/// Side of a joint name, case-insensitive: an `l`/`r` token anywhere between `.`, `_`, `-` or spaces
/// (`thigh.l`, `L_arm`, `Bip01 L Thigh`, `DEF-thigh.L.001`), or the word `left`/`right` (`LeftUpLeg`).
fn side_of(name: &str) -> Option<Side> {
    let n = name.to_ascii_lowercase();
    let tokens: Vec<&str> = n.split(['.', '_', '-', ' ', ':', '|']).collect();
    let tagged = |c: &str, word: &str| tokens.contains(&c) || n.contains(word);
    match (tagged("l", "left"), tagged("r", "right")) {
        (true, false) => Some(Side::Left),
        (false, true) => Some(Side::Right),
        _ => None,
    }
}

const FRONT_TOKENS: [&str; 10] = [
    "front", "fore", "arm", "hand", "shoulder", "clavicle", "elbow", "wrist", "scapula", "humerus",
];
const HIND_TOKENS: [&str; 14] = [
    "hind", "rear", "back", "thigh", "upleg", "knee", "shin", "calf", "hock", "ankle", "foot",
    "toe", "paw", "leg",
];

/// Split the skin joints of a quadruped into its four legs (`front.l`, `front.r`, `hind.l`, `hind.r`) by name: a
/// sided joint is a front leg when its name has a front token (`front`, `fore`, `arm`, `shoulder`, ...), else a hind
/// leg when it has a hind token (`hind`, `back`, `thigh`, `leg`, `foot`, ...). Sideless joints (spine, tail) and
/// sided joints with neither token (ears, eyes) are left out. Errors when a leg gets no joint.
pub fn quadruped_leg_groups(joints: &[String]) -> Result<Vec<JointGroup>, String> {
    let mut groups: Vec<JointGroup> = ["front.l", "front.r", "hind.l", "hind.r"]
        .iter()
        .map(|n| JointGroup {
            name: (*n).to_string(),
            joints: Vec::new(),
        })
        .collect();
    for j in joints {
        let Some(side) = side_of(j) else { continue };
        let n = j.to_ascii_lowercase();
        let front = if FRONT_TOKENS.iter().any(|t| n.contains(t)) {
            true
        } else if HIND_TOKENS.iter().any(|t| n.contains(t)) {
            false
        } else {
            continue;
        };
        let slot = usize::from(!front) * 2 + usize::from(side == Side::Right);
        groups[slot].joints.push(j.clone());
    }
    let empty: Vec<&str> = groups
        .iter()
        .filter(|g| g.joints.is_empty())
        .map(|g| g.name.as_str())
        .collect();
    if !empty.is_empty() {
        return Err(format!(
            "no skin joint found for quadruped leg(s) {} (name joints with front/hind and .l/.r, or pass explicit groups)",
            empty.join(", ")
        ));
    }
    Ok(groups)
}

/// Skin joint names of a GLB (in skin order, every skin).
pub fn skin_joint_names(data: &[u8]) -> Result<Vec<String>, String> {
    let glb = parse_glb(data)?;
    let doc = &glb.doc;
    Ok(arr(doc, "skins")
        .iter()
        .flat_map(|s| {
            arr(s, "joints")
                .iter()
                .map(|j| node_name(doc, index(Some(j))))
        })
        .collect())
}

/// Check required clips/joints in a GLB; returns `(errors, report)`.
pub fn check_contract(data: &[u8], contract: &ClipContract) -> Result<(Vec<String>, Json), String> {
    let glb = parse_glb(data)?;
    let doc = &glb.doc;
    let mut errors = Vec::new();
    let joints: Vec<String> = arr(doc, "skins")
        .iter()
        .flat_map(|s| {
            arr(s, "joints")
                .iter()
                .map(|j| node_name(doc, index(Some(j))))
        })
        .collect();
    for b in &contract.bones {
        if !joints.iter().any(|j| j == b) {
            errors.push(format!("required joint '{b}' is not a skin joint"));
        }
    }
    if !contract.moving_groups.is_empty() && contract.clips.is_empty() {
        errors.push(
            "moving groups (or --quadruped) need the clips to check: name them with --clips".into(),
        );
    }
    for g in &contract.moving_groups {
        if g.joints.is_empty() {
            errors.push(format!("group '{}' names no joint", g.name));
        }
        for j in &g.joints {
            if !joints.iter().any(|x| x == j) {
                errors.push(format!(
                    "group '{}': joint '{j}' is not a skin joint",
                    g.name
                ));
            }
        }
    }
    let mut clips = Vec::new();
    for want in &contract.clips {
        let Some(anim) = arr(doc, "animations").iter().find(|a| {
            a.get("name")
                .and_then(Json::as_str)
                .is_some_and(|n| clip_matches(n, want))
        }) else {
            errors.push(format!("required clip '{want}' is missing"));
            clips.push(Json::obj(vec![
                ("clip".into(), Json::s(want)),
                ("found".into(), Json::Bool(false)),
            ]));
            continue;
        };
        let samplers = arr(anim, "samplers");
        let mut moving = Vec::new();
        let mut duration = 0.0_f64;
        for ch in arr(anim, "channels") {
            let target = ch.get("target");
            let sampler = index(ch.get("sampler")).and_then(|i| samplers.get(i));
            let Some(sampler) = sampler else { continue };
            if let Some(input) = index(sampler.get("input")) {
                if let Ok(acc) = float_accessor(&glb, input, 1) {
                    if let Some(last) = read(data, &acc).last() {
                        duration = duration.max(last[0]);
                    }
                }
            }
            if target.and_then(|t| t.get("path")).and_then(Json::as_str) != Some("rotation") {
                continue;
            }
            let Some(out) = index(sampler.get("output")) else {
                continue;
            };
            let acc = match float_accessor(&glb, out, 4) {
                Ok(acc) => acc,
                Err(e) => {
                    let node = node_name(doc, index(target.and_then(|t| t.get("node"))));
                    errors.push(format!(
                        "clip '{want}': {node}.rotation cannot be read: {e}"
                    ));
                    continue;
                }
            };
            let q = read(data, &acc);
            if q.first()
                .is_some_and(|q0| q.iter().any(|qi| qangle(q0, qi) > ROTATION_EPS))
            {
                moving.push(node_name(doc, index(target.and_then(|t| t.get("node")))));
            }
        }
        moving.sort();
        moving.dedup();
        if moving.len() < contract.min_rot_bones {
            errors.push(format!(
                "clip '{want}' rotates {} joint(s), fewer than the required {}",
                moving.len(),
                contract.min_rot_bones
            ));
        }
        let mut still_groups = Vec::new();
        for g in &contract.moving_groups {
            if !g.joints.iter().any(|j| moving.contains(j)) {
                errors.push(format!(
                    "clip '{want}': no joint of group '{}' rotates ({})",
                    g.name,
                    g.joints.join(", ")
                ));
                still_groups.push(Json::s(&g.name));
            }
        }
        clips.push(Json::obj(vec![
            ("clip".into(), Json::s(want)),
            ("found".into(), Json::Bool(true)),
            (
                "name".into(),
                anim.get("name").cloned().unwrap_or(Json::Null),
            ),
            ("duration".into(), Json::num(duration)),
            (
                "rotating_joints".into(),
                Json::Arr(moving.iter().map(|s| Json::s(s)).collect()),
            ),
            ("still_groups".into(), Json::Arr(still_groups)),
        ]));
    }
    let report = Json::obj(vec![
        ("valid".into(), Json::Bool(errors.is_empty())),
        (
            "errors".into(),
            Json::Arr(errors.iter().map(|s| Json::s(s)).collect()),
        ),
        ("clips".into(), Json::Arr(clips)),
    ]);
    Ok((errors, report))
}

// ---------------------------------------------------------------- loop repair

/// What [`repair_loops`] does with translation channels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TranslationMode {
    /// Blend translations back to their first sample too (in-place clips).
    Blend,
    /// Leave translations alone (clips that travel: root motion is intended).
    Keep,
    /// Keep the travel, close the rest: the part of the seam along the clip's travel direction (least-squares
    /// horizontal velocity, perpendicular to `up`, in the node's parent space) stays, and the vertical bob and
    /// sideways drift are blended back. For gaits that travel and bounce, such as a gallop.
    KeepTravel { up: [f64; 3] },
}

impl TranslationMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            TranslationMode::Blend => "blend",
            TranslationMode::Keep => "keep",
            TranslationMode::KeepTravel { .. } => "keep-travel",
        }
    }

    /// Parse `keep`, `blend` or `keep-travel` (glTF up axis `[0, 1, 0]` unless `up` is given).
    pub fn parse(name: &str, up: Option<[f64; 3]>) -> Result<TranslationMode, String> {
        match name {
            "keep" => Ok(TranslationMode::Keep),
            "blend" => Ok(TranslationMode::Blend),
            "keep-travel" => {
                let up = up.unwrap_or([0.0, 1.0, 0.0]);
                let norm = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt();
                if !norm.is_finite() || norm < 1e-9 {
                    return Err("up must be a finite, non-zero vector".into());
                }
                Ok(TranslationMode::KeepTravel { up })
            }
            other => Err(format!(
                "translation must be keep, blend or keep-travel, got {other}"
            )),
        }
    }
}

/// The part of a translation seam `d` that is not travel: `d` minus its projection on the horizontal (perpendicular
/// to `up`) least-squares velocity of the samples up to `window_start` (the end of the clip carries the seam error
/// and would tilt the travel direction). With no horizontal velocity the clip is in place and all of `d` is returned.
fn non_travel_seam(
    times: &[f64],
    v: &[Vec<f64>],
    d: &[f64],
    up: &[f64; 3],
    window_start: f64,
) -> Vec<f64> {
    let mut keep = times.iter().filter(|t| **t <= window_start).count();
    if keep < 2 {
        keep = times.len().saturating_sub(1);
    }
    let (times, v) = (&times[..keep], &v[..keep]);
    if times.len() < 2 {
        return d.to_vec();
    }
    let n = times.len() as f64;
    let t_mean = times.iter().sum::<f64>() / n;
    let mut p_mean = [0.0f64; 3];
    for p in v {
        for c in 0..3 {
            p_mean[c] += p[c] / n;
        }
    }
    let (mut num, mut den) = ([0.0f64; 3], 0.0f64);
    for (t, p) in times.iter().zip(v) {
        let dt = t - t_mean;
        den += dt * dt;
        for c in 0..3 {
            num[c] += dt * (p[c] - p_mean[c]);
        }
    }
    let un = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt();
    if den <= 0.0 || un <= 0.0 {
        return d.to_vec();
    }
    let u = [up[0] / un, up[1] / un, up[2] / un];
    let vel = [num[0] / den, num[1] / den, num[2] / den];
    let along_up = vel[0] * u[0] + vel[1] * u[1] + vel[2] * u[2];
    let h = [
        vel[0] - along_up * u[0],
        vel[1] - along_up * u[1],
        vel[2] - along_up * u[2],
    ];
    let hn = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
    // Travel only when the distance covered clearly outgrows the horizontal wobble around the fitted line; an
    // in-place clip that sways or surges has a slope too, but no more distance than its own wobble.
    let span = times[times.len() - 1] - times[0];
    let mut wobble = 0.0f64;
    for (t, p) in times.iter().zip(v) {
        let r: Vec<f64> = (0..3)
            .map(|c| p[c] - p_mean[c] - vel[c] * (t - t_mean))
            .collect();
        let ru = r[0] * u[0] + r[1] * u[1] + r[2] * u[2];
        let rh = (0..3)
            .map(|c| (r[c] - ru * u[c]).powi(2))
            .sum::<f64>()
            .sqrt();
        wobble = wobble.max(rh);
    }
    if hn * span <= TRAVEL_OVER_WOBBLE * wobble.max(1e-6) {
        return d.to_vec();
    }
    let f = [h[0] / hn, h[1] / hn, h[2] / hn];
    let k = d[0] * f[0] + d[1] * f[1] + d[2] * f[2];
    vec![d[0] - k * f[0], d[1] - k * f[1], d[2] - k * f[2]]
}

/// A rotation seam larger than this many times the largest step between consecutive keys is not a closing error
/// but a jump: the clip is most likely not one whole cycle (for example 1.5 strides).
pub const NOT_A_CYCLE_RATIO: f64 = 3.0;
/// Rotation seams below this are float noise or held poses, too small to warn about.
const SEAM_WARN_MIN_DEG: f64 = 0.5;
/// keep-travel treats a clip as travelling only when the distance it covers is this many times its horizontal wobble.
const TRAVEL_OVER_WOBBLE: f64 = 4.0;

/// Options for [`repair_loops`].
#[derive(Debug, Clone)]
pub struct LoopRepair {
    pub clips: Vec<String>,
    /// Fraction of the clip duration, at the end, over which the seam error is spread (0 < f <= 0.5).
    pub fraction: f64,
    pub translation: TranslationMode,
}

/// Fewer keys than this inside the window would only move the pop to the previous key, not smooth it.
pub const MIN_WINDOW_KEYS: usize = 3;
const SEAM_EPS_DEG: f64 = 1e-3;
const SEAM_EPS: f64 = 1e-6;

fn seam(path: &str, first: &[f64], last: &[f64]) -> f64 {
    if path == "rotation" {
        qangle(first, last).to_degrees()
    } else {
        first
            .iter()
            .zip(last)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
    }
}

/// Largest change between consecutive keys (degrees for rotation, distance otherwise).
fn max_step(path: &str, v: &[Vec<f64>]) -> f64 {
    v.windows(2)
        .map(|w| seam(path, &w[0], &w[1]))
        .fold(0.0, f64::max)
}

/// Output accessors used by animations other than `selected`; editing one of them would change those clips too.
fn foreign_outputs(doc: &Json, selected: &[&Json]) -> std::collections::BTreeSet<usize> {
    arr(doc, "animations")
        .iter()
        .filter(|a| !selected.iter().any(|s| std::ptr::eq(*s, *a)))
        .flat_map(|a| {
            arr(a, "samplers")
                .iter()
                .filter_map(|s| index(s.get("output")))
        })
        .collect()
}

fn check_exclusive(
    glb: &Glb,
    foreign: &std::collections::BTreeSet<usize>,
    output: usize,
    what: &str,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    if foreign.contains(&output) {
        return Err(format!(
            "{what}: its samples (accessor {output}) are shared with a clip not being edited; refusing to change both"
        ));
    }
    if arr(&glb.doc, "accessors")
        .get(output)
        .is_some_and(|a| a.get("min").is_some() || a.get("max").is_some())
    {
        warnings.push(format!(
            "{what}: accessor {output} declares min/max, which are not rewritten"
        ));
    }
    Ok(())
}

/// Close the loop seam of the named clips by spreading the end-to-start difference over the last `fraction` of each
/// channel (smoothstep weight): key `k` loses `w_k` of the seam, so the last key equals the first, keys before the
/// window are untouched, and an already closed loop is left exactly as it was. Returns the GLB bytes and a report.
pub fn repair_loops(data: &[u8], opts: &LoopRepair) -> Result<(Vec<u8>, Json), String> {
    if !(opts.fraction > 0.0 && opts.fraction <= 0.5) {
        return Err("fraction must be in (0, 0.5]".into());
    }
    if opts.clips.is_empty() {
        return Err("name at least one clip to repair".into());
    }
    let glb = parse_glb(data)?;
    let found = find_clips(&glb.doc, &opts.clips)?;
    let foreign = foreign_outputs(&glb.doc, &found.iter().map(|(_, a)| *a).collect::<Vec<_>>());
    let mut out = data.to_vec();
    let mut edited = std::collections::BTreeSet::new();
    let mut clips = Vec::new();
    let mut warnings = Vec::new();
    for (want, anim) in found {
        let samplers = arr(anim, "samplers");
        let (mut rot_before, mut tr_before, mut step_before, mut step_after) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut repaired, mut closed, mut skipped) = (0usize, 0usize, 0usize);
        let (mut not_cycle, mut fast_window) = (0usize, 0usize);
        for ch in arr(anim, "channels") {
            let path = ch
                .get("target")
                .and_then(|t| t.get("path"))
                .and_then(Json::as_str)
                .unwrap_or("");
            if !matches!(path, "rotation" | "translation" | "scale")
                || (path == "translation" && opts.translation == TranslationMode::Keep)
            {
                continue;
            }
            let Some(sampler) = index(ch.get("sampler")).and_then(|i| samplers.get(i)) else {
                continue;
            };
            let interp = sampler
                .get("interpolation")
                .and_then(Json::as_str)
                .unwrap_or("LINEAR");
            let node = node_name(
                &glb.doc,
                index(ch.get("target").and_then(|t| t.get("node"))),
            );
            let what = format!("{want}: {node}.{path}");
            if interp == "CUBICSPLINE" {
                warnings.push(format!("{what} is CUBICSPLINE, left untouched"));
                skipped += 1;
                continue;
            }
            let (Some(input), Some(output)) =
                (index(sampler.get("input")), index(sampler.get("output")))
            else {
                continue;
            };
            let times: Vec<f64> = read(data, &float_accessor(&glb, input, 1)?)
                .into_iter()
                .map(|v| v[0])
                .collect();
            let acc = float_accessor(&glb, output, comps_for(path))?;
            let mut v = read(&out, &acc);
            if v.len() != times.len() || v.len() < 2 {
                continue;
            }
            let n = v.len();
            let (first, last) = (v[0].clone(), v[n - 1].clone());
            // Translation seam to close: all of it, or (keep-travel) only what is not travel.
            let tr_fix = match (path, opts.translation) {
                ("translation", TranslationMode::KeepTravel { up }) => {
                    let d: Vec<f64> = last.iter().zip(&first).map(|(a, b)| a - b).collect();
                    let ws = times[n - 1] - opts.fraction * (times[n - 1] - times[0]);
                    Some(non_travel_seam(&times, &v, &d, &up, ws))
                }
                _ => None,
            };
            let before = match &tr_fix {
                Some(d) => d.iter().map(|x| x * x).sum::<f64>().sqrt(),
                None => seam(path, &first, &last),
            };
            if path == "rotation" {
                rot_before = rot_before.max(before);
            } else if path == "translation" {
                tr_before = tr_before.max(before);
            }
            if before
                <= if path == "rotation" {
                    SEAM_EPS_DEG
                } else {
                    SEAM_EPS
                }
            {
                closed += 1;
                continue;
            }
            let (t0, t1) = (times[0], times[n - 1]);
            let ws = t1 - opts.fraction * (t1 - t0);
            let in_window = times.iter().filter(|t| **t > ws).count();
            if in_window < MIN_WINDOW_KEYS {
                warnings.push(format!(
                    "{what}: only {in_window} key(s) in the last {:.0}% (needs {MIN_WINDOW_KEYS}); seam of {before:.3} left untouched — raise --fraction, or the clip is a one-shot, not a loop",
                    opts.fraction * 100.0
                ));
                skipped += 1;
                continue;
            }
            if !edited.insert(output) {
                continue; // same samples already repaired through another channel of these clips
            }
            check_exclusive(&glb, &foreign, output, &what, &mut warnings)?;
            if path == "rotation" {
                step_before = step_before.max(max_step(path, &v));
                // The largest step of the motion itself: the last step is left out because it carries the seam
                // error when the end of the clip drifts.
                let step = max_step(path, &v[..n - 1]);
                if before < SEAM_WARN_MIN_DEG {
                } else if before > NOT_A_CYCLE_RATIO * step {
                    not_cycle += 1;
                    warnings.push(format!(
                        "{what}: seam of {before:.2} deg is {:.1}x the largest key step ({step:.2} deg) — likely not one whole cycle (e.g. 1.5 strides); the repair hides the jump but the motion will stutter",
                        before / step.max(1e-9)
                    ));
                } else if before > step {
                    fast_window += 1;
                    warnings.push(format!(
                        "{what}: seam of {before:.2} deg exceeds the largest key step ({step:.2} deg); the last {:.0}% moves faster than the rest of the clip, and a foot in contact there may slide — check footfalls in that window",
                        opts.fraction * 100.0
                    ));
                }
            }
            // rotation: last = d * first, so removing slerp(identity, d, w) on the left closes the loop
            let d = if let Some(fix) = tr_fix {
                fix
            } else if path == "rotation" {
                let l = if qdot(&last, &first) < 0.0 {
                    last.iter().map(|x| -x).collect::<Vec<_>>()
                } else {
                    last.clone()
                };
                qnorm(&qmul(&l, &qconj(&qnorm(&first))))
            } else {
                last.iter().zip(&first).map(|(a, b)| a - b).collect()
            };
            for (k, t) in times.iter().enumerate() {
                if *t <= ws {
                    continue;
                }
                let u = ((t - ws) / (t1 - ws)).clamp(0.0, 1.0);
                let w = u * u * (3.0 - 2.0 * u);
                v[k] = if path == "rotation" {
                    let part = qslerp(&[0.0, 0.0, 0.0, 1.0], &d, w);
                    qnorm(&qmul(&qconj(&part), &v[k]))
                } else {
                    v[k].iter().zip(&d).map(|(a, b)| a - b * w).collect()
                };
            }
            if path == "rotation" {
                step_after = step_after.max(max_step(path, &v));
            }
            write(&mut out, &acc, &v);
            repaired += 1;
        }
        clips.push(Json::obj(vec![
            ("clip".into(), Json::s(&want)),
            (
                "name".into(),
                anim.get("name").cloned().unwrap_or(Json::Null),
            ),
            ("channels_repaired".into(), Json::num(repaired as f64)),
            ("channels_already_closed".into(), Json::num(closed as f64)),
            ("channels_skipped".into(), Json::num(skipped as f64)),
            ("max_rotation_seam_deg_before".into(), Json::num(rot_before)),
            ("max_translation_seam_before".into(), Json::num(tr_before)),
            (
                "max_rotation_step_deg_before".into(),
                Json::num(step_before),
            ),
            ("max_rotation_step_deg_after".into(), Json::num(step_after)),
            ("channels_not_a_cycle".into(), Json::num(not_cycle as f64)),
            (
                "channels_seam_over_step".into(),
                Json::num(fast_window as f64),
            ),
        ]));
    }
    let report = Json::obj(vec![
        ("fraction".into(), Json::num(opts.fraction)),
        ("translation".into(), Json::s(opts.translation.as_str())),
        ("clips".into(), Json::Arr(clips)),
        (
            "warnings".into(),
            Json::Arr(warnings.iter().map(|s| Json::s(s)).collect()),
        ),
    ]);
    Ok((out, report))
}

// ---------------------------------------------------------------- clip summaries

/// One clip of a GLB, as a state machine needs it.
#[derive(Debug, Clone)]
pub struct ClipSummary {
    /// Name in the file (e.g. `Armature|Walk`).
    pub name: String,
    /// Seconds from the first to the last key.
    pub duration: f64,
    /// Largest end-to-start rotation difference over its channels (degrees).
    pub rotation_seam_deg: f64,
    /// Largest end-to-start translation difference over its channels (file units).
    pub translation_seam: f64,
}

/// The JSON chunk of a GLB.
pub fn glb_json(data: &[u8]) -> Result<Json, String> {
    Ok(parse_glb(data)?.doc)
}

/// Name and `extras` (or `Null`) of every animation in a GLB, in file order.
pub fn animation_extras(data: &[u8]) -> Result<Vec<(String, Json)>, String> {
    let glb = parse_glb(data)?;
    Ok(arr(&glb.doc, "animations")
        .iter()
        .enumerate()
        .map(|(k, a)| {
            let name = a
                .get("name")
                .and_then(Json::as_str)
                .map_or_else(|| format!("animation_{k}"), ToString::to_string);
            (name, a.get("extras").cloned().unwrap_or(Json::Null))
        })
        .collect())
}

/// Name, length and loop seams of every clip in a GLB (channels it cannot read are left out of the seams).
pub fn clip_summaries(data: &[u8]) -> Result<Vec<ClipSummary>, String> {
    document_and_clips(data).map(|(_, clips)| clips)
}

/// Delivery checks need both the hierarchy and the animation summaries.
pub(crate) fn document_and_clips(data: &[u8]) -> Result<(Json, Vec<ClipSummary>), String> {
    let glb = parse_glb(data)?;
    let mut out = Vec::new();
    for (k, anim) in arr(&glb.doc, "animations").iter().enumerate() {
        let name = anim
            .get("name")
            .and_then(Json::as_str)
            .map_or_else(|| format!("animation_{k}"), ToString::to_string);
        let samplers = arr(anim, "samplers");
        let (mut t0, mut t1) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut rot, mut tr) = (0.0_f64, 0.0_f64);
        for ch in arr(anim, "channels") {
            let path = ch
                .get("target")
                .and_then(|t| t.get("path"))
                .and_then(Json::as_str)
                .unwrap_or("");
            let Some(sampler) = index(ch.get("sampler")).and_then(|i| samplers.get(i)) else {
                continue;
            };
            let (Some(input), Some(output)) =
                (index(sampler.get("input")), index(sampler.get("output")))
            else {
                continue;
            };
            let Ok(times) = float_accessor(&glb, input, 1).map(|a| read(data, &a)) else {
                continue;
            };
            if let (Some(a), Some(b)) = (times.first(), times.last()) {
                t0 = t0.min(a[0]);
                t1 = t1.max(b[0]);
            }
            let cubic = sampler.get("interpolation").and_then(Json::as_str) == Some("CUBICSPLINE");
            if cubic || !matches!(path, "rotation" | "translation") {
                continue;
            }
            let Ok(v) = float_accessor(&glb, output, comps_for(path)).map(|a| read(data, &a))
            else {
                continue;
            };
            if let (Some(a), Some(b)) = (v.first(), v.last()) {
                let d = seam(path, a, b);
                if path == "rotation" {
                    rot = rot.max(d);
                } else {
                    tr = tr.max(d);
                }
            }
        }
        out.push(ClipSummary {
            name,
            duration: if t1 >= t0 { t1 - t0 } else { 0.0 },
            rotation_seam_deg: rot,
            translation_seam: tr,
        });
    }
    Ok((glb.doc, out))
}

// ---------------------------------------------------------------- stepped clips ("on twos")

/// Options for [`step_clips`].
#[derive(Debug, Clone)]
pub struct Stepping {
    pub clips: Vec<String>,
    /// Hold each pose this many frames: 2 is "on twos", 3 "on threes" (at least 2).
    pub every: u32,
    /// Frame rate the holds count in; `None` takes it from the clip's median key spacing (one key per frame).
    pub fps: Option<f64>,
    /// Nodes left smooth, by name (often the root, so travel does not stutter while the limbs step).
    pub keep_smooth: Vec<String>,
}

/// Value of a sampler at time `t` (between keys: linear, or quaternion slerp; STEP samplers hold).
fn value_at(times: &[f64], v: &[Vec<f64>], t: f64, path: &str, interp: &str) -> Vec<f64> {
    let j = times.partition_point(|x| *x <= t + 1e-9).saturating_sub(1);
    if j + 1 >= times.len() || interp == "STEP" {
        return v[j.min(v.len() - 1)].clone();
    }
    let u = ((t - times[j]) / (times[j + 1] - times[j])).clamp(0.0, 1.0);
    if path == "rotation" {
        qslerp(&v[j], &v[j + 1], u)
    } else {
        v[j].iter()
            .zip(&v[j + 1])
            .map(|(a, b)| a + (b - a) * u)
            .collect()
    }
}

fn field_mut<'a>(v: &'a mut Json, key: &str) -> Option<&'a mut Json> {
    match v {
        Json::Obj(p) => p.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

fn item_mut(v: &mut Json, i: usize) -> Option<&mut Json> {
    match v {
        Json::Arr(a) => a.get_mut(i),
        _ => None,
    }
}

/// Re-pack a GLB around a new JSON document, keeping the BIN chunk (and anything after it) byte for byte.
fn repack(edited: &[u8], doc: &Json) -> Result<Vec<u8>, String> {
    let old_json = u32_at(edited, 12)?;
    let rest = &edited[20 + old_json..];
    let mut j = crate::json::stringify_compact(doc).into_bytes();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let total = 12 + 8 + j.len() + rest.len();
    let total32 = u32::try_from(total).map_err(|_| "GLB larger than 4 GiB".to_string())?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total32.to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&j);
    out.extend_from_slice(rest);
    Ok(out)
}

/// Re-time the named clips "on twos" (or threes…): every key takes the pose of the last hold boundary
/// (`t0 + k * every / fps`) and the sampler becomes `STEP`, so the pose jumps every `every` frames and holds in
/// between, the stepped look of drawn animation. Key times and counts are unchanged; only the samples and the
/// samplers' `interpolation` change (the JSON chunk is rewritten, the BIN layout is kept). Channels of
/// `keep_smooth` nodes, `CUBICSPLINE` samplers and keys sparser than one frame are left as they were and reported.
pub fn step_clips(data: &[u8], opts: &Stepping) -> Result<(Vec<u8>, Json), String> {
    if opts.every < 2 {
        return Err("every must be at least 2 (2 = on twos)".into());
    }
    if opts.fps.is_some_and(|f| !(f.is_finite() && f > 0.0)) {
        return Err("fps must be a positive number".into());
    }
    if opts.clips.is_empty() {
        return Err("name at least one clip to step".into());
    }
    let glb = parse_glb(data)?;
    let found = find_clips(&glb.doc, &opts.clips)?;
    let foreign = foreign_outputs(&glb.doc, &found.iter().map(|(_, a)| *a).collect::<Vec<_>>());
    let anims = arr(&glb.doc, "animations");
    let mut doc = glb.doc.clone();
    let mut out = data.to_vec();
    let mut edited = std::collections::BTreeSet::new();
    let mut to_step: Vec<(usize, usize)> = Vec::new();
    let mut clips = Vec::new();
    let mut warnings = Vec::new();
    for (want, anim) in found {
        let ai = anims
            .iter()
            .position(|a| std::ptr::eq(a, anim))
            .ok_or("clip lost while reading the GLB")?;
        let samplers = arr(anim, "samplers");
        // the clip's frame spacing: given, or its median key spacing
        let mut gaps: Vec<f64> = Vec::new();
        let mut chans = Vec::new();
        for ch in arr(anim, "channels") {
            let path = ch
                .get("target")
                .and_then(|t| t.get("path"))
                .and_then(Json::as_str)
                .unwrap_or("");
            if !matches!(path, "rotation" | "translation" | "scale") {
                continue;
            }
            let Some(si) = index(ch.get("sampler")) else {
                continue;
            };
            let Some(sampler) = samplers.get(si) else {
                continue;
            };
            let (Some(input), Some(output)) =
                (index(sampler.get("input")), index(sampler.get("output")))
            else {
                continue;
            };
            let times: Vec<f64> = read(data, &float_accessor(&glb, input, 1)?)
                .into_iter()
                .map(|v| v[0])
                .collect();
            gaps.extend(times.windows(2).map(|w| w[1] - w[0]).filter(|g| *g > 1e-9));
            let node = node_name(
                &glb.doc,
                index(ch.get("target").and_then(|t| t.get("node"))),
            );
            let interp = sampler
                .get("interpolation")
                .and_then(Json::as_str)
                .unwrap_or("LINEAR")
                .to_string();
            chans.push((path, si, output, times, node, interp));
        }
        gaps.sort_by(f64::total_cmp);
        let median = gaps.get(gaps.len() / 2).copied().unwrap_or(0.0);
        let fps = match opts.fps {
            Some(f) => f,
            None if median > 0.0 => 1.0 / median,
            None => {
                warnings.push(format!(
                    "{want}: no key spacing to count frames in; pass fps"
                ));
                continue;
            }
        };
        let hold = f64::from(opts.every) / fps;
        for k in &opts.keep_smooth {
            if !chans.iter().any(|c| c.4 == *k) {
                warnings.push(format!(
                    "{want}: keep_smooth node '{k}' has no channel in this clip"
                ));
            }
        }
        let (mut stepped, mut smooth, mut skipped) = (0usize, 0usize, 0usize);
        let (mut holds, mut constant, mut loops_closed) = (0usize, 0usize, 0usize);
        for (path, si, output, times, node, interp) in chans {
            let what = format!("{want}: {node}.{path}");
            if opts.keep_smooth.contains(&node) {
                smooth += 1;
                continue;
            }
            if interp == "CUBICSPLINE" {
                warnings.push(format!("{what} is CUBICSPLINE, left untouched"));
                skipped += 1;
                continue;
            }
            if times.len() < 2 {
                continue;
            }
            let acc = float_accessor(&glb, output, comps_for(path))?;
            let v = read(data, &acc);
            if v.len() != times.len() {
                return Err(format!(
                    "{what}: {} samples for {} key times",
                    v.len(),
                    times.len()
                ));
            }
            // a channel that never changes (exporters write constant ones as two keys) has nothing to step
            if v.windows(2)
                .all(|w| w[0].iter().zip(&w[1]).all(|(a, b)| (a - b).abs() <= 1e-7))
            {
                constant += 1;
                continue;
            }
            let sparse = times.windows(2).any(|w| w[1] - w[0] > 1.5 / fps);
            if sparse {
                warnings.push(format!(
                    "{what}: keys more than one frame apart at {fps:.3} fps; bake the clip to every frame first, left smooth"
                ));
                skipped += 1;
                continue;
            }
            to_step.push((ai, si));
            stepped += 1;
            if !edited.insert(output) {
                continue; // same samples already stepped through another channel
            }
            check_exclusive(&glb, &foreign, output, &what, &mut warnings)?;
            let t0 = times[0];
            let mut last_boundary = f64::NAN;
            let mut poses = 0usize;
            let held: Vec<Vec<f64>> = times
                .iter()
                .map(|t| {
                    let b = t0 + ((t - t0) / hold + 1e-6).floor() * hold;
                    if b != last_boundary {
                        last_boundary = b;
                        poses += 1;
                    }
                    value_at(&times, &v, b, path, &interp)
                })
                .collect();
            holds = holds.max(poses);
            let mut held = held;
            // a closed loop stays closed: its last key (the next cycle's first) keeps the start pose
            let n = v.len();
            let eps = if path == "rotation" {
                SEAM_EPS_DEG
            } else {
                SEAM_EPS
            };
            if seam(path, &v[0], &v[n - 1]) <= eps && seam(path, &held[0], &held[n - 1]) > eps {
                held[n - 1] = v[n - 1].clone();
                loops_closed += 1;
            }
            write(&mut out, &acc, &held);
        }
        clips.push(Json::obj(vec![
            ("clip".into(), Json::s(&want)),
            (
                "name".into(),
                anim.get("name").cloned().unwrap_or(Json::Null),
            ),
            ("fps".into(), Json::num(fps)),
            ("channels_stepped".into(), Json::num(stepped as f64)),
            ("channels_kept_smooth".into(), Json::num(smooth as f64)),
            ("channels_skipped".into(), Json::num(skipped as f64)),
            ("channels_constant".into(), Json::num(constant as f64)),
            ("loops_kept_closed".into(), Json::num(loops_closed as f64)),
            ("poses_held".into(), Json::num(holds as f64)),
        ]));
    }
    for (ai, si) in &to_step {
        let sampler = field_mut(&mut doc, "animations")
            .and_then(|a| item_mut(a, *ai))
            .and_then(|a| field_mut(a, "samplers"))
            .and_then(|s| item_mut(s, *si))
            .ok_or("sampler lost while stepping")?;
        match field_mut(sampler, "interpolation") {
            Some(v) => *v = Json::s("STEP"),
            None => {
                if let Json::Obj(p) = sampler {
                    p.push(("interpolation".into(), Json::s("STEP")));
                }
            }
        }
    }
    let glb_out = if to_step.is_empty() {
        out
    } else {
        repack(&out, &doc)?
    };
    let report = Json::obj(vec![
        ("every".into(), Json::num(f64::from(opts.every))),
        ("clips".into(), Json::Arr(clips)),
        (
            "warnings".into(),
            Json::Arr(warnings.iter().map(|s| Json::s(s)).collect()),
        ),
    ]);
    Ok((glb_out, report))
}

// ---------------------------------------------------------------- yaw zeroing

/// Options for [`rezero_yaw`].
#[derive(Debug, Clone)]
pub struct YawZero {
    pub clips: Vec<String>,
    /// Node whose frame-0 heading is removed (usually the root/hips joint).
    pub node: String,
    /// Up axis in the parent space of `node` (glTF: `[0, 1, 0]`).
    pub axis: [f64; 3],
}

/// Remove the frame-0 twist about `axis` of `node` (relative to its rest rotation) from the named clips (rotation, and translation about the
/// frame-0 position); returns the edited GLB bytes and a report with the heading removed per clip.
pub fn rezero_yaw(data: &[u8], opts: &YawZero) -> Result<(Vec<u8>, Json), String> {
    let n = opts.axis.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(n > 0.0 && n.is_finite()) {
        return Err("axis must be a non-zero vector".into());
    }
    let axis = [opts.axis[0] / n, opts.axis[1] / n, opts.axis[2] / n];
    if opts.clips.is_empty() {
        return Err("name at least one clip".into());
    }
    let glb = parse_glb(data)?;
    let node = arr(&glb.doc, "nodes")
        .iter()
        .position(|nd| nd.get("name").and_then(Json::as_str) == Some(opts.node.as_str()))
        .ok_or(format!("node '{}' not found", opts.node))?;
    let rest = rest_rotation(&glb.doc, node);
    let mut out = data.to_vec();
    let mut edited = std::collections::BTreeSet::new();
    let mut clips = Vec::new();
    let mut warnings = Vec::new();
    let found = find_clips(&glb.doc, &opts.clips)?;
    let foreign = foreign_outputs(&glb.doc, &found.iter().map(|(_, a)| *a).collect::<Vec<_>>());
    for (want, anim) in found {
        let samplers = arr(anim, "samplers");
        let channel = |path: &str| {
            arr(anim, "channels").iter().find(|c| {
                let t = c.get("target");
                index(t.and_then(|t| t.get("node"))) == Some(node)
                    && t.and_then(|t| t.get("path")).and_then(Json::as_str) == Some(path)
            })
        };
        let sampler_of = |c: &Json| index(c.get("sampler")).and_then(|i| samplers.get(i));
        let output_of = |c: &Json| -> Result<usize, String> {
            sampler_of(c)
                .and_then(|s| index(s.get("output")))
                .ok_or_else(|| format!("{want}: channel without a sampler output"))
        };
        let Some(rot) = channel("rotation") else {
            warnings.push(format!(
                "{want}: no rotation channel on '{}', clip left untouched",
                opts.node
            ));
            continue;
        };
        // Rotation and translation are edited together or not at all, so a CUBICSPLINE channel skips the clip.
        let cubic = [Some(rot), channel("translation")]
            .into_iter()
            .flatten()
            .any(|c| {
                sampler_of(c)
                    .and_then(|s| s.get("interpolation"))
                    .and_then(Json::as_str)
                    == Some("CUBICSPLINE")
            });
        if cubic {
            warnings.push(format!(
                "{want}: '{}' has a CUBICSPLINE channel, clip left untouched",
                opts.node
            ));
            continue;
        }
        let rot_out = output_of(rot)?;
        check_exclusive(
            &glb,
            &foreign,
            rot_out,
            &format!("{want}: {}.rotation", opts.node),
            &mut warnings,
        )?;
        let acc = float_accessor(&glb, rot_out, 4)?;
        let mut q = read(&out, &acc);
        let Some(q0) = q.first().cloned() else {
            continue;
        };
        // Heading is measured against the node's rest rotation: a quadruped root lies along the spine, and its rest
        // roll about the bone would otherwise read as a heading and turn a correctly facing clip sideways.
        let delta = qmul(&q0, &qconj(&rest));
        let tw = twist(&delta, &axis);
        let inv = qconj(&tw);
        let removed = qangle(&tw, &[0.0, 0.0, 0.0, 1.0]).to_degrees();
        if removed <= SEAM_EPS_DEG {
            // Already facing forward: leave the samples byte-identical instead of renormalizing them.
            clips.push(Json::obj(vec![
                ("clip".into(), Json::s(&want)),
                (
                    "name".into(),
                    anim.get("name").cloned().unwrap_or(Json::Null),
                ),
                ("yaw_removed_deg".into(), Json::num(0.0)),
            ]));
            continue;
        }
        if edited.insert(rot_out) {
            for qi in &mut q {
                *qi = qnorm(&qmul(&inv, qi));
            }
            write(&mut out, &acc, &q);
        }
        if let Some(tr) = channel("translation") {
            let tr_out = output_of(tr)?;
            check_exclusive(
                &glb,
                &foreign,
                tr_out,
                &format!("{want}: {}.translation", opts.node),
                &mut warnings,
            )?;
            if edited.insert(tr_out) {
                let acc = float_accessor(&glb, tr_out, 3)?;
                let mut p = read(&out, &acc);
                if let Some(p0) = p.first().cloned() {
                    for pi in &mut p {
                        let d: Vec<f64> = pi.iter().zip(&p0).map(|(a, b)| a - b).collect();
                        let r = qrotate(&inv, &d);
                        *pi = p0.iter().zip(&r).map(|(a, b)| a + b).collect();
                    }
                    write(&mut out, &acc, &p);
                }
            }
        }
        clips.push(Json::obj(vec![
            ("clip".into(), Json::s(&want)),
            (
                "name".into(),
                anim.get("name").cloned().unwrap_or(Json::Null),
            ),
            ("yaw_removed_deg".into(), Json::num(removed)),
        ]));
    }
    let report = Json::obj(vec![
        ("node".into(), Json::s(&opts.node)),
        (
            "axis".into(),
            Json::Arr(axis.iter().map(|v| Json::num(*v)).collect()),
        ),
        ("clips".into(), Json::Arr(clips)),
        (
            "warnings".into(),
            Json::Arr(warnings.iter().map(|s| Json::s(s)).collect()),
        ),
    ]);
    Ok((out, report))
}

// ---------------------------------------------------------------- sampled skinning (clip poses)

/// Row-major 4x4 matrix in f64.
type M4 = [f64; 16];

const IDENTITY4: M4 = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

fn m4_mul(a: &M4, b: &M4) -> M4 {
    let mut o = [0.0; 16];
    for r in 0..4 {
        for c in 0..4 {
            o[r * 4 + c] = (0..4).map(|k| a[r * 4 + k] * b[k * 4 + c]).sum();
        }
    }
    o
}

/// Inverse of an affine matrix (last row 0 0 0 1); `None` when singular.
fn m4_affine_inverse(m: &M4) -> Option<M4> {
    let a = [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]];
    let det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6])
        + a[2] * (a[3] * a[7] - a[4] * a[6]);
    if det.abs() < 1e-18 || !det.is_finite() {
        return None;
    }
    let inv = [
        (a[4] * a[8] - a[5] * a[7]) / det,
        (a[2] * a[7] - a[1] * a[8]) / det,
        (a[1] * a[5] - a[2] * a[4]) / det,
        (a[5] * a[6] - a[3] * a[8]) / det,
        (a[0] * a[8] - a[2] * a[6]) / det,
        (a[2] * a[3] - a[0] * a[5]) / det,
        (a[3] * a[7] - a[4] * a[6]) / det,
        (a[1] * a[6] - a[0] * a[7]) / det,
        (a[0] * a[4] - a[1] * a[3]) / det,
    ];
    let t = [m[3], m[7], m[11]];
    let mut o = IDENTITY4;
    for r in 0..3 {
        for c in 0..3 {
            o[r * 4 + c] = inv[r * 3 + c];
        }
        o[r * 4 + 3] = -(inv[r * 3] * t[0] + inv[r * 3 + 1] * t[1] + inv[r * 3 + 2] * t[2]);
    }
    Some(o)
}

fn trs(t: &[f64], r: &[f64], s: &[f64]) -> M4 {
    let q = qnorm(r);
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let rot = [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    ];
    [
        rot[0] * s[0],
        rot[1] * s[1],
        rot[2] * s[2],
        t[0],
        rot[3] * s[0],
        rot[4] * s[1],
        rot[5] * s[2],
        t[1],
        rot[6] * s[0],
        rot[7] * s[1],
        rot[8] * s[2],
        t[2],
        0.0,
        0.0,
        0.0,
        1.0,
    ]
}

/// Column-major glTF matrix to row-major.
fn from_column_major(m: &[f64]) -> M4 {
    let mut o = [0.0; 16];
    for c in 0..4 {
        for r in 0..4 {
            o[r * 4 + c] = m[c * 4 + r];
        }
    }
    o
}

struct Channel {
    node: usize,
    path: String,
    times: Vec<f64>,
    values: Vec<Vec<f64>>,
    interpolation: String,
}

impl Channel {
    fn sample(&self, t: f64) -> Vec<f64> {
        let k = self.times.len();
        let cubic = self.interpolation == "CUBICSPLINE";
        let value = |i: usize| -> Vec<f64> {
            if cubic {
                self.values[3 * i + 1].clone()
            } else {
                self.values[i].clone()
            }
        };
        let rotation = self.path == "rotation";
        let finish = |v: Vec<f64>| if rotation { qnorm(&v) } else { v };
        if t <= self.times[0] {
            return finish(value(0));
        }
        if t >= self.times[k - 1] {
            return finish(value(k - 1));
        }
        let i = self.times.partition_point(|&x| x <= t).saturating_sub(1);
        let (t0, t1) = (self.times[i], self.times[i + 1]);
        let dt = t1 - t0;
        let u = if dt > 0.0 { (t - t0) / dt } else { 0.0 };
        match self.interpolation.as_str() {
            "STEP" => finish(value(i)),
            "CUBICSPLINE" => {
                let (p0, m0) = (&self.values[3 * i + 1], &self.values[3 * i + 2]);
                let (p1, m1) = (&self.values[3 * (i + 1) + 1], &self.values[3 * (i + 1)]);
                let (u2, u3) = (u * u, u * u * u);
                let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                let h10 = u3 - 2.0 * u2 + u;
                let h01 = -2.0 * u3 + 3.0 * u2;
                let h11 = u3 - u2;
                finish(
                    (0..p0.len())
                        .map(|c| h00 * p0[c] + h10 * dt * m0[c] + h01 * p1[c] + h11 * dt * m1[c])
                        .collect(),
                )
            }
            _ if rotation => qslerp(&value(i), &value(i + 1), u),
            _ => {
                let (a, b) = (value(i), value(i + 1));
                a.iter().zip(&b).map(|(x, y)| x + (y - x) * u).collect()
            }
        }
    }
}

/// Skinning transforms of one clip, sampled at its key times.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipFrames {
    pub clip: String,
    /// Distinct key times in the clip.
    pub key_times: usize,
    /// Sampled times (all key times, or an even pick of `max_frames`).
    pub times: Vec<f64>,
    pub joints: Vec<String>,
    /// Per sampled time and joint: the row-major matrix that takes a bind-pose point (glTF world) to its posed place.
    pub deltas: Vec<Vec<[f64; 16]>>,
    /// True when the skin's inverse bind matrices were used; otherwise the nodes' rest pose is the bind pose.
    pub inverse_bind: bool,
    /// Bind-pose position of each joint (glTF world).
    pub heads: Vec<[f64; 3]>,
}

/// Sample the skinning transforms of `clip` (first skin of the GLB) at its key times, at most `max_frames` of them
/// (evenly picked, first and last kept). A joint's transform is its global matrix at that time times its inverse
/// bind matrix, or times the inverse of its rest global matrix when the skin has none. Bind space is glTF world.
pub fn sample_clip(data: &[u8], clip: &str, max_frames: usize) -> Result<ClipFrames, String> {
    let glb = parse_glb(data)?;
    let doc = &glb.doc;
    let nodes = arr(doc, "nodes");
    let skin = arr(doc, "skins")
        .first()
        .ok_or("the GLB has no skin (export the skeleton with a skin)")?;
    let joints: Vec<usize> = arr(skin, "joints")
        .iter()
        .map(|j| index(Some(j)).filter(|&i| i < nodes.len()))
        .collect::<Option<Vec<_>>>()
        .ok_or("skin joint index out of range")?;
    if joints.is_empty() {
        return Err("the skin has no joints".into());
    }
    let mut parent = vec![None; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        for c in arr(n, "children") {
            if let Some(c) = index(Some(c)).filter(|&c| c < nodes.len()) {
                parent[c] = Some(i);
            }
        }
    }
    let nums = |n: &Json, key: &str, len: usize| -> Option<Vec<f64>> {
        n.get(key)
            .and_then(Json::as_arr)
            .map(|a| a.iter().filter_map(Json::as_f64).collect::<Vec<_>>())
            .filter(|v| v.len() == len)
    };
    let (_, anim) = find_clips(doc, &[clip.to_string()])?
        .into_iter()
        .next()
        .ok_or_else(|| format!("clip '{clip}' not found in the GLB"))?;
    let samplers = arr(anim, "samplers");
    let mut channels = Vec::new();
    for ch in arr(anim, "channels") {
        let Some(target) = ch.get("target") else {
            continue;
        };
        let path = target.get("path").and_then(Json::as_str).unwrap_or("");
        if !matches!(path, "translation" | "rotation" | "scale") {
            continue;
        }
        let Some(node) = index(target.get("node")).filter(|&n| n < nodes.len()) else {
            continue;
        };
        if nodes[node].get("matrix").is_some() {
            return Err(format!(
                "node '{}' is animated but stored as a matrix (not supported)",
                node_name(doc, Some(node))
            ));
        }
        let sampler = index(ch.get("sampler"))
            .and_then(|i| samplers.get(i))
            .ok_or("animation channel without a sampler")?;
        let input = index(sampler.get("input")).ok_or("sampler without input")?;
        let output = index(sampler.get("output")).ok_or("sampler without output")?;
        let times: Vec<f64> = read(data, &float_accessor(&glb, input, 1)?)
            .into_iter()
            .map(|v| v[0])
            .collect();
        let values = read(data, &float_accessor(&glb, output, comps_for(path))?);
        let interpolation = sampler
            .get("interpolation")
            .and_then(Json::as_str)
            .unwrap_or("LINEAR")
            .to_string();
        let per = if interpolation == "CUBICSPLINE" { 3 } else { 1 };
        if times.is_empty() || values.len() != per * times.len() {
            return Err(format!("clip '{clip}': sampler keys and values disagree"));
        }
        channels.push(Channel {
            node,
            path: path.to_string(),
            times,
            values,
            interpolation,
        });
    }
    if channels.is_empty() {
        return Err(format!("clip '{clip}' moves no node"));
    }
    let mut all: Vec<f64> = channels
        .iter()
        .flat_map(|c| c.times.iter().copied())
        .collect();
    all.sort_by(f64::total_cmp);
    all.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    let key_times = all.len();
    let times: Vec<f64> = if max_frames == 0 || key_times <= max_frames {
        all
    } else if max_frames == 1 {
        vec![all[0]]
    } else {
        (0..max_frames)
            .map(|i| all[(i * (key_times - 1) + (max_frames - 1) / 2) / (max_frames - 1)])
            .collect()
    };
    let rest_local: Vec<M4> = nodes
        .iter()
        .map(|n| match nums(n, "matrix", 16) {
            Some(m) => from_column_major(&m),
            None => trs(
                &nums(n, "translation", 3).unwrap_or(vec![0.0; 3]),
                &nums(n, "rotation", 4).unwrap_or(vec![0.0, 0.0, 0.0, 1.0]),
                &nums(n, "scale", 3).unwrap_or(vec![1.0; 3]),
            ),
        })
        .collect();
    let globals = |local: &[M4]| -> Result<Vec<M4>, String> {
        let mut g: Vec<Option<M4>> = vec![None; local.len()];
        for start in 0..local.len() {
            let mut chain = vec![start];
            while let Some(p) = parent[*chain.last().unwrap_or(&start)] {
                if g[p].is_some() {
                    break;
                }
                if chain.len() > local.len() {
                    return Err("node hierarchy has a cycle".into());
                }
                chain.push(p);
            }
            for &n in chain.iter().rev() {
                if g[n].is_some() {
                    continue;
                }
                g[n] = Some(match parent[n].and_then(|p| g[p]) {
                    Some(pm) => m4_mul(&pm, &local[n]),
                    None => local[n],
                });
            }
        }
        Ok(g.into_iter().map(|m| m.unwrap_or(IDENTITY4)).collect())
    };
    let rest_global = globals(&rest_local)?;
    let bind: Vec<M4> = match index(skin.get("inverseBindMatrices")) {
        Some(acc) => {
            let mats = read(data, &float_accessor(&glb, acc, 16)?);
            if mats.len() != joints.len() {
                return Err("inverse bind matrices do not match the joints".into());
            }
            mats.iter().map(|m| from_column_major(m)).collect()
        }
        None => joints
            .iter()
            .map(|&j| {
                m4_affine_inverse(&rest_global[j]).ok_or_else(|| {
                    format!(
                        "joint '{}' has a singular rest matrix",
                        node_name(doc, Some(j))
                    )
                })
            })
            .collect::<Result<_, _>>()?,
    };
    let mut deltas = Vec::with_capacity(times.len());
    for &t in &times {
        let mut trs_now: Vec<Option<[Vec<f64>; 3]>> = nodes
            .iter()
            .map(|n| {
                if n.get("matrix").is_some() {
                    None
                } else {
                    Some([
                        nums(n, "translation", 3).unwrap_or(vec![0.0; 3]),
                        nums(n, "rotation", 4).unwrap_or(vec![0.0, 0.0, 0.0, 1.0]),
                        nums(n, "scale", 3).unwrap_or(vec![1.0; 3]),
                    ])
                }
            })
            .collect();
        for ch in &channels {
            if let Some(Some(parts)) = trs_now.get_mut(ch.node) {
                let k = match ch.path.as_str() {
                    "translation" => 0,
                    "rotation" => 1,
                    _ => 2,
                };
                parts[k] = ch.sample(t);
            }
        }
        let local: Vec<M4> = trs_now
            .iter()
            .zip(&rest_local)
            .map(|(p, rest)| match p {
                Some([t, r, s]) => trs(t, r, s),
                None => *rest,
            })
            .collect();
        let g = globals(&local)?;
        deltas.push(
            joints
                .iter()
                .zip(&bind)
                .map(|(&j, b)| m4_mul(&g[j], b))
                .collect(),
        );
    }
    let heads = bind
        .iter()
        .map(|b| {
            let w = m4_affine_inverse(b).unwrap_or(IDENTITY4);
            [w[3], w[7], w[11]]
        })
        .collect();
    Ok(ClipFrames {
        heads,
        clip: clip.to_string(),
        key_times,
        times,
        joints: joints.iter().map(|&j| node_name(doc, Some(j))).collect(),
        deltas,
        inverse_bind: index(skin.get("inverseBindMatrices")).is_some(),
    })
}

// ---------------------------------------------------------------- split one baked strip into clips

/// Options for [`split_clip`].
#[derive(Debug, Clone)]
pub struct ClipSplit {
    /// The clip to cut (exact name or the part after the last `|`).
    pub clip: String,
    /// One name per new clip, in time order.
    pub names: Vec<String>,
    /// Keys per new clip, counted on the channel with the most keys; `None` splits that channel into equal parts.
    pub keys: Option<usize>,
}

/// One sampler of the clip, read: key times, samples, interpolation and the channel path.
struct SplitChannel {
    node: Option<usize>,
    path: String,
    interp: String,
    times: Vec<f64>,
    values: Vec<Vec<f64>>,
}

/// Cut one clip that holds several motions back to back (a one-click bake of idle + wave + jump) into named clips,
/// each starting at time 0. Boundaries are counted in keys on the channel with the most keys; a channel with fewer
/// keys (an exporter writes a constant channel as two keys) is sampled at each clip's first and last time, so every
/// new clip covers its whole range. The new samplers are appended to the BIN chunk; the old clip's data stays
/// there unreferenced. `CUBICSPLINE` samplers are refused.
pub fn split_clip(data: &[u8], opts: &ClipSplit) -> Result<(Vec<u8>, Json), String> {
    let n = opts.names.len();
    if n < 2 {
        return Err("name at least two clips to split into".into());
    }
    let unique: std::collections::BTreeSet<&str> = opts.names.iter().map(String::as_str).collect();
    if unique.len() != n || opts.names.iter().any(|x| x.trim().is_empty()) {
        return Err("clip names must be unique and not empty".into());
    }
    let glb = parse_glb(data)?;
    let anims = arr(&glb.doc, "animations");
    let found = find_clips(&glb.doc, std::slice::from_ref(&opts.clip))?;
    let anim = found.first().map(|f| f.1).ok_or("clip not found")?;
    let ai = anims
        .iter()
        .position(|a| std::ptr::eq(a, anim))
        .ok_or("clip lost while reading the GLB")?;
    for (k, other) in anims.iter().enumerate() {
        let name = other.get("name").and_then(Json::as_str).unwrap_or("");
        if k != ai && opts.names.iter().any(|x| clip_matches(name, x)) {
            return Err(format!("the GLB already has a clip named '{name}'"));
        }
    }
    let samplers = arr(anim, "samplers");
    let mut chans: Vec<SplitChannel> = Vec::new();
    for ch in arr(anim, "channels") {
        let target = ch.get("target");
        let path = target
            .and_then(|t| t.get("path"))
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_string();
        let sampler = index(ch.get("sampler"))
            .and_then(|i| samplers.get(i))
            .ok_or("channel without a sampler")?;
        let interp = sampler
            .get("interpolation")
            .and_then(Json::as_str)
            .unwrap_or("LINEAR")
            .to_string();
        if interp == "CUBICSPLINE" {
            return Err(format!(
                "{}.{path} is CUBICSPLINE: bake it to LINEAR first",
                node_name(&glb.doc, index(target.and_then(|t| t.get("node"))))
            ));
        }
        let (Some(input), Some(output)) =
            (index(sampler.get("input")), index(sampler.get("output")))
        else {
            return Err("sampler without input or output".into());
        };
        let times: Vec<f64> = read(data, &float_accessor(&glb, input, 1)?)
            .into_iter()
            .map(|v| v[0])
            .collect();
        if times.is_empty() {
            return Err(format!("{path}: a sampler without keys"));
        }
        let values = if path == "weights" {
            let flat = read(data, &float_accessor(&glb, output, 1)?);
            let per = flat.len() / times.len();
            if per == 0 || per * times.len() != flat.len() {
                return Err("weights: samples do not divide by the key count".into());
            }
            flat.chunks(per)
                .map(|c| c.iter().map(|v| v[0]).collect())
                .collect()
        } else {
            read(data, &float_accessor(&glb, output, comps_for(&path))?)
        };
        if values.len() != times.len() {
            return Err(format!(
                "{path}: {} samples for {} key times",
                values.len(),
                times.len()
            ));
        }
        chans.push(SplitChannel {
            node: index(target.and_then(|t| t.get("node"))),
            path,
            interp,
            times,
            values,
        });
    }
    let longest = chans
        .iter()
        .map(|c| c.times.len())
        .max()
        .ok_or("the clip has no channels")?;
    let base = chans
        .iter()
        .find(|c| c.times.len() == longest)
        .map(|c| c.times.clone())
        .ok_or("no channel")?;
    let per = match opts.keys {
        Some(k) if k >= 2 && k * n <= longest => k,
        Some(k) => {
            return Err(format!(
                "{n} clips of {k} keys do not fit in {longest} keys"
            ))
        }
        None if longest.is_multiple_of(n) && longest / n >= 2 => longest / n,
        None => {
            return Err(format!(
                "{longest} keys do not split into {n} equal clips: pass keys"
            ))
        }
    };
    // (first, last) time of each new clip
    let ranges: Vec<(f64, f64)> = (0..n)
        .map(|j| (base[j * per], base[j * per + per - 1]))
        .collect();

    let mut doc = glb.doc.clone();
    let mut bin: Vec<u8> = data[glb.bin_start..glb.bin_start + glb.bin_len].to_vec();
    let mut views = arr(&doc, "bufferViews").to_vec();
    let mut accessors = arr(&doc, "accessors").to_vec();
    let mut push = |values: &[f64], ty: &str, count: usize, bounds: Option<(f64, f64)>| -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        for v in values {
            bin.extend_from_slice(&(*v as f32).to_le_bytes());
        }
        views.push(Json::obj(vec![
            ("buffer".into(), Json::num(0.0)),
            ("byteOffset".into(), Json::num(off as f64)),
            ("byteLength".into(), Json::num((values.len() * 4) as f64)),
        ]));
        let mut acc = vec![
            ("bufferView".into(), Json::num((views.len() - 1) as f64)),
            ("componentType".into(), Json::num(5126.0)),
            ("count".into(), Json::num(count as f64)),
            ("type".into(), Json::s(ty)),
        ];
        if let Some((lo, hi)) = bounds {
            acc.push((
                "min".into(),
                Json::Arr(vec![Json::num(f64::from(lo as f32))]),
            ));
            acc.push((
                "max".into(),
                Json::Arr(vec![Json::num(f64::from(hi as f32))]),
            ));
        }
        accessors.push(Json::obj(acc));
        accessors.len() - 1
    };
    let mut new_anims = Vec::new();
    let mut report = Vec::new();
    for (j, (t0, t1)) in ranges.iter().copied().enumerate() {
        let mut new_samplers = Vec::new();
        let mut new_channels = Vec::new();
        for c in &chans {
            let eps = 1e-6;
            let mut keys: Vec<(f64, Vec<f64>)> = c
                .times
                .iter()
                .zip(&c.values)
                .filter(|(t, _)| **t >= t0 - eps && **t <= t1 + eps)
                .map(|(t, v)| (*t, v.clone()))
                .collect();
            if keys.first().is_none_or(|k| k.0 > t0 + eps) {
                keys.insert(
                    0,
                    (t0, value_at(&c.times, &c.values, t0, &c.path, &c.interp)),
                );
            }
            if keys.last().is_none_or(|k| k.0 < t1 - eps) {
                keys.push((t1, value_at(&c.times, &c.values, t1, &c.path, &c.interp)));
            }
            let times: Vec<f64> = keys.iter().map(|k| k.0 - t0).collect();
            let flat: Vec<f64> = keys.iter().flat_map(|k| k.1.clone()).collect();
            let ty = match (c.path.as_str(), comps_for(&c.path)) {
                ("weights", _) | (_, 1) => "SCALAR",
                (_, 3) => "VEC3",
                _ => "VEC4",
            };
            let count = if c.path == "weights" {
                flat.len()
            } else {
                keys.len()
            };
            let input = push(
                &times,
                "SCALAR",
                times.len(),
                Some((0.0, times.last().copied().unwrap_or(0.0))),
            );
            let output = push(&flat, ty, count, None);
            new_samplers.push(Json::obj(vec![
                ("input".into(), Json::num(input as f64)),
                ("output".into(), Json::num(output as f64)),
                ("interpolation".into(), Json::s(&c.interp)),
            ]));
            let mut target = vec![("path".into(), Json::s(&c.path))];
            if let Some(node) = c.node {
                target.insert(0, ("node".into(), Json::num(node as f64)));
            }
            new_channels.push(Json::obj(vec![
                ("sampler".into(), Json::num((new_samplers.len() - 1) as f64)),
                ("target".into(), Json::obj(target)),
            ]));
        }
        let name = &opts.names[j];
        new_anims.push(Json::obj(vec![
            ("name".into(), Json::s(name)),
            ("channels".into(), Json::Arr(new_channels)),
            ("samplers".into(), Json::Arr(new_samplers)),
        ]));
        report.push(Json::obj(vec![
            ("name".into(), Json::s(name)),
            ("from_s".into(), Json::num(t0)),
            ("length_s".into(), Json::num(t1 - t0)),
            ("keys".into(), Json::num(per as f64)),
        ]));
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let mut all = anims.to_vec();
    all.splice(ai..=ai, new_anims);
    let set = |doc: &mut Json, key: &str, v: Json| {
        if let Json::Obj(pairs) = doc {
            match pairs.iter_mut().find(|(k, _)| k == key) {
                Some(slot) => slot.1 = v,
                None => pairs.push((key.into(), v)),
            }
        }
    };
    set(&mut doc, "animations", Json::Arr(all));
    set(&mut doc, "bufferViews", Json::Arr(views));
    set(&mut doc, "accessors", Json::Arr(accessors));
    if let Some(b0) = field_mut(&mut doc, "buffers").and_then(|b| item_mut(b, 0)) {
        if let Some(len) = field_mut(b0, "byteLength") {
            *len = Json::num(bin.len() as f64);
        }
    }
    let mut j = crate::json::stringify_compact(&doc).into_bytes();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let total = 12 + 8 + j.len() + 8 + bin.len();
    let total32 = u32::try_from(total).map_err(|_| "GLB larger than 4 GiB".to_string())?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total32.to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&j);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\x00");
    out.extend_from_slice(&bin);
    let rep = Json::obj(vec![
        ("clip".into(), Json::s(&opts.clip)),
        ("clips".into(), Json::Arr(report)),
        ("channels".into(), Json::num(chans.len() as f64)),
    ]);
    Ok((out, rep))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal GLB: one node "root", one clip "Rig|Walk" with rotation + translation channels (0.25 s apart).
    fn glb(rot: &[[f32; 4]], tr: &[[f32; 3]]) -> Vec<u8> {
        glb_with(rot, tr, "")
    }

    /// Same, plus extra animation objects appended to the `animations` array (each starting with a comma).
    fn glb_with(rot: &[[f32; 4]], tr: &[[f32; 3]], extra: &str) -> Vec<u8> {
        let times: Vec<f32> = (0..rot.len()).map(|i| i as f32 * 0.25).collect();
        let mut bin = Vec::new();
        for t in &times {
            bin.extend_from_slice(&t.to_le_bytes());
        }
        let rot_off = bin.len();
        for q in rot {
            for v in q {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        let tr_off = bin.len();
        for p in tr {
            for v in p {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        let n = rot.len();
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"name":"root"}}],"skins":[{{"joints":[0]}}],
"buffers":[{{"byteLength":{bl}}}],
"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{t}}},{{"buffer":0,"byteOffset":{ro},"byteLength":{rl}}},{{"buffer":0,"byteOffset":{to},"byteLength":{tl}}}],
"accessors":[{{"bufferView":0,"componentType":5126,"count":{n},"type":"SCALAR"}},{{"bufferView":1,"componentType":5126,"count":{n},"type":"VEC4"}},{{"bufferView":2,"componentType":5126,"count":{n},"type":"VEC3"}}],
"animations":[{{"name":"Rig|Walk","samplers":[{{"input":0,"output":1}},{{"input":0,"output":2}}],
"channels":[{{"sampler":0,"target":{{"node":0,"path":"rotation"}}}},{{"sampler":1,"target":{{"node":0,"path":"translation"}}}}]}}{extra}]}}"#,
            bl = bin.len(),
            t = n * 4,
            ro = rot_off,
            rl = n * 16,
            to = tr_off,
            tl = n * 12,
        );
        let mut j = json.into_bytes();
        while !j.len().is_multiple_of(4) {
            j.push(b' ');
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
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

    fn yaw(deg: f32) -> [f32; 4] {
        let h = deg.to_radians() / 2.0;
        [0.0, h.sin(), 0.0, h.cos()]
    }

    fn samples(data: &[u8], acc: usize) -> Vec<Vec<f64>> {
        let g = parse_glb(data).unwrap_or_else(|e| unreachable!("{e}"));
        let want = match acc {
            1 => 4,
            2 => 3,
            _ => 1,
        };
        let a = float_accessor(&g, acc, want).unwrap_or_else(|e| unreachable!("{e}"));
        read(data, &a)
    }

    #[test]
    fn step_clips_keep_a_closed_loop_closed() {
        // 24 keys, first == last (a closed loop); on twos the last key (index 23) would hold key 22
        let rot: Vec<[f32; 4]> = (0..24)
            .map(|i| yaw((i as f32 / 23.0 * std::f32::consts::TAU).sin() * 30.0))
            .collect();
        let tr = vec![[0.0_f32; 3]; 24];
        let data = glb(&rot, &tr);
        let opts = Stepping {
            clips: vec!["Walk".into()],
            every: 2,
            fps: None,
            keep_smooth: vec![],
        };
        let (out, report) = step_clips(&data, &opts).unwrap_or_else(|e| unreachable!("{e}"));
        let r = samples(&out, 1);
        assert!(
            qangle(&r[0], &r[23]) < 1e-4,
            "seam opened: {} deg",
            qangle(&r[0], &r[23])
        );
        assert!(
            qangle(&r[21], &r[20]) < 1e-4,
            "keys 20 and 21 hold one pose"
        );
        assert_eq!(clip0(&report, "loops_kept_closed"), 1.0);
        let list = clip_summaries(&out).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(
            list[0].rotation_seam_deg < 0.5,
            "state-machine still reads it as a loop"
        );
    }

    #[test]
    fn clip_summaries_give_length_and_seams() {
        let (rot, tr) = ramp(9);
        let list = clip_summaries(&glb(&rot, &tr)).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "Rig|Walk");
        assert!((list[0].duration - 2.0).abs() < 1e-6);
        assert!(
            (list[0].rotation_seam_deg - 80.0).abs() < 1e-3,
            "{}",
            list[0].rotation_seam_deg
        );
        assert!((list[0].translation_seam - 0.8).abs() < 1e-6);
    }

    #[test]
    fn delivery_checks_contract_terms_against_the_exported_animation() {
        let (rot, tr) = ramp(9);
        let data = patch_json(
            &glb(&rot, &tr),
            r#""nodes":[{"name":"root"}]"#,
            r#""nodes":[{"name":"root"},{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":2}}]}]"#,
        );
        let data = patch_json(
            &data,
            r#""type":"VEC3""#,
            r#""type":"VEC3","min":[0,0,0],"max":[1,2,1]"#,
        );
        let mut want = crate::delivery::Expected {
            height: Some(2.0),
            ..Default::default()
        };
        assert_eq!(
            crate::delivery::check(&data, &want).unwrap().get("ok"),
            Some(&Json::Bool(true))
        );
        want.contract = Some(
            crate::anim_contract::parse(
                &crate::json::parse(
                    r#"{"clips":{"Walk":{"loop":true,"speed_mps":-1,"events":{"step":3}}}}"#,
                )
                .unwrap(),
            )
            .unwrap(),
        );
        let report = crate::delivery::check(&data, &want).unwrap();
        assert_eq!(report.get("ok"), Some(&Json::Bool(false)));
        let errors = report.get("errors").unwrap().as_arr().unwrap();
        assert_eq!(errors.len(), 2);
        assert!(errors.iter().any(|e| e.as_str().unwrap().contains("step")));
        assert!(errors
            .iter()
            .any(|e| e.as_str().unwrap().contains("speed_mps")));
        assert_eq!(report.get("warnings").unwrap().as_arr().unwrap().len(), 1);
    }

    #[test]
    fn step_clips_hold_poses_on_twos_and_mark_samplers_step() {
        // 9 keys 0.25 s apart: inferred 4 fps, on twos holds keys 0, 2, 4, 6, 8
        let (rot, tr) = ramp(9);
        let data = glb(&rot, &tr);
        let opts = Stepping {
            clips: vec!["Walk".into()],
            every: 2,
            fps: None,
            keep_smooth: vec![],
        };
        let (out, report) = step_clips(&data, &opts).unwrap_or_else(|e| unreachable!("{e}"));
        let g = parse_glb(&out).unwrap_or_else(|e| unreachable!("{e}"));
        let samplers = arr(&arr(&g.doc, "animations")[0], "samplers");
        assert!(samplers
            .iter()
            .all(|s| s.get("interpolation").and_then(Json::as_str) == Some("STEP")));
        let r = samples(&out, 1);
        let t = samples(&out, 2);
        for k in 0..9 {
            let src = k - k % 2;
            assert!(
                qangle(
                    &r[k],
                    &qnorm(&rot[src].iter().map(|v| f64::from(*v)).collect::<Vec<_>>())
                ) < 1e-4,
                "key {k}"
            );
            assert!((t[k][0] - f64::from(tr[src][0])).abs() < 1e-6, "key {k}");
        }
        assert_eq!(clip0(&report, "channels_stepped"), 2.0);
        assert_eq!(clip0(&report, "fps"), 4.0);
        let v =
            crate::gltf::validate_glb_bytes(&out, crate::gltf::GlbValidationMode::StrictLampiao);
        assert!(v.valid, "{:?}", v.errors);
        // the root kept smooth: nothing changes
        let keep = Stepping {
            keep_smooth: vec!["root".into()],
            ..opts
        };
        let (same, report) = step_clips(&data, &keep).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(same, data);
        assert_eq!(clip0(&report, "channels_kept_smooth"), 2.0);
        // fps given: keys 0.25 s apart at 24 fps are sparse, left smooth
        let sparse = Stepping {
            fps: Some(24.0),
            keep_smooth: vec![],
            ..keep
        };
        let (_, report) = step_clips(&data, &sparse).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(clip0(&report, "channels_skipped"), 2.0);
    }

    #[test]
    fn contract_reports_missing_clips_joints_and_static_rotation() {
        let moving = glb(&[yaw(0.0), yaw(10.0), yaw(20.0)], &[[0.0; 3]; 3]);
        let ok = ClipContract {
            clips: vec!["Walk".into()],
            bones: vec!["root".into()],
            min_rot_bones: 1,
            moving_groups: vec![],
        };
        let (errors, report) = check_contract(&moving, &ok).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(report.get("valid").and_then(Json::as_bool), Some(true));
        let bad = ClipContract {
            clips: vec!["Walk".into(), "Run".into()],
            bones: vec!["hand_r".into()],
            min_rot_bones: 2,
            moving_groups: vec![],
        };
        let (errors, _) = check_contract(&moving, &bad).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(errors.len(), 3, "{errors:?}");
        let still = glb(&[yaw(0.0); 3], &[[0.0; 3]; 3]);
        let (errors, _) = check_contract(&still, &ok).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(errors.len(), 1, "{errors:?}");
    }

    fn ramp(n: usize) -> (Vec<[f32; 4]>, Vec<[f32; 3]>) {
        let rot = (0..n).map(|i| yaw(i as f32 * 10.0)).collect();
        let tr = (0..n).map(|i| [i as f32 * 0.1, 0.0, 0.0]).collect();
        (rot, tr)
    }

    fn clip0(report: &Json, key: &str) -> f64 {
        report
            .get("clips")
            .and_then(Json::as_arr)
            .and_then(|a| a[0].get(key).and_then(Json::as_f64))
            .unwrap_or(f64::NAN)
    }

    #[test]
    fn repair_spreads_the_seam_and_keeps_the_layout() {
        // 9 keys, 0..2 s; fraction 0.5 puts 4 keys (1.25..2.0 s) in the window
        let (rot, tr) = ramp(9);
        let data = glb(&rot, &tr);
        let opts = LoopRepair {
            clips: vec!["Walk".into()],
            fraction: 0.5,
            translation: TranslationMode::Keep,
        };
        let (out, report) = repair_loops(&data, &opts).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(out.len(), data.len());
        let g = parse_glb(&data).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(
            out[..g.bin_start],
            data[..g.bin_start],
            "JSON chunk must not change"
        );
        let (q, q_in) = (samples(&out, 1), samples(&data, 1));
        assert!(qangle(&q[0], &q[8]) < 1e-5, "last key equals first");
        for k in 0..=4 {
            assert!(
                qangle(&q[k], &q_in[k]) < 1e-6,
                "key {k} before the window is untouched"
            );
        }
        assert_eq!(samples(&out, 2), samples(&data, 2), "translation kept");
        assert!((clip0(&report, "max_rotation_seam_deg_before") - 80.0).abs() < 1e-3);
        // An 80-degree seam on 10-degree steps is a ramp, not a cycle.
        assert_eq!(clip0(&report, "channels_not_a_cycle"), 1.0);
        assert!(clip0(&report, "max_rotation_step_deg_after") < 80.0);
        let blend = LoopRepair {
            translation: TranslationMode::Blend,
            ..opts
        };
        let (out, _) = repair_loops(&data, &blend).unwrap_or_else(|e| unreachable!("{e}"));
        let p = samples(&out, 2);
        assert!(
            p[8][0].abs() < 1e-6,
            "translation brought back to the start"
        );
        assert!(
            (p[4][0] - 0.4).abs() < 1e-6,
            "translation before the window untouched"
        );
    }

    #[test]
    fn a_seam_above_the_largest_step_is_reported() {
        // A swing cycle of 10-degree steps whose last key lands 15 degrees off: closable, but faster than the clip.
        let rot: Vec<[f32; 4]> = [0.0, 10.0, 20.0, 10.0, 0.0, -10.0, -20.0, -10.0, 15.0]
            .iter()
            .map(|d| yaw(*d))
            .collect();
        let data = glb(&rot, &[[0.0; 3]; 9]);
        let (out, report) =
            repair_loops(&data, &walk_loop()).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(clip0(&report, "channels_seam_over_step"), 1.0);
        assert_eq!(clip0(&report, "channels_not_a_cycle"), 0.0);
        let q = samples(&out, 1);
        assert!(qangle(&q[0], &q[8]) < 1e-5);
    }

    #[test]
    fn keep_travel_closes_bob_and_drift_but_keeps_the_travel() {
        // 9 keys over 2 s: travel +Z at 0.4 m/s, a vertical bob that ends 3 cm high, 2 cm of sideways drift at the end.
        let rot = vec![yaw(0.0); 9];
        let tr: Vec<[f32; 3]> = (0..9)
            .map(|k| {
                let t = k as f32 * 0.25;
                let bob = 0.05 * (std::f32::consts::TAU * t).sin();
                let (dy, dx) = if k == 8 { (0.03, 0.02) } else { (0.0, 0.0) };
                [dx, 0.5 + bob + dy, 0.4 * t]
            })
            .collect();
        let data = glb(&rot, &tr);
        let opts = LoopRepair {
            translation: TranslationMode::parse("keep-travel", None)
                .unwrap_or_else(|e| unreachable!("{e}")),
            ..walk_loop()
        };
        let (out, report) = repair_loops(&data, &opts).unwrap_or_else(|e| unreachable!("{e}"));
        let (p, p_in) = (samples(&out, 2), samples(&data, 2));
        assert!((p[8][1] - p[0][1]).abs() < 1e-5, "bob closed: {:?}", p[8]);
        assert!((p[8][0] - p[0][0]).abs() < 1e-3, "drift closed: {:?}", p[8]);
        assert!((p[8][2] - 0.8).abs() < 1e-3, "travel kept: {:?}", p[8]);
        for k in 0..=4 {
            assert_eq!(p[k], p_in[k], "key {k} before the window is untouched");
        }
        let seam = clip0(&report, "max_translation_seam_before");
        assert!(
            seam > 0.03 && seam < 0.04,
            "only the non-travel seam is reported: {seam}"
        );
        assert_eq!(
            report.get("translation").and_then(Json::as_str),
            Some("keep-travel")
        );
        // An in-place clip (no horizontal velocity) is closed completely.
        let still: Vec<[f32; 3]> = (0..9)
            .map(|k| [0.0, if k == 8 { 0.03 } else { 0.0 }, 0.0])
            .collect();
        let (out, _) =
            repair_loops(&glb(&rot, &still), &opts).unwrap_or_else(|e| unreachable!("{e}"));
        let p = samples(&out, 2);
        assert!(p[8][1].abs() < 1e-6);
        assert!(TranslationMode::parse("sideways", None).is_err());
    }

    #[test]
    fn closed_loop_is_left_byte_identical() {
        let rot: Vec<[f32; 4]> = [0.0, 10.0, 20.0, 10.0, 0.0, -10.0, -20.0, -10.0, 0.0]
            .iter()
            .map(|d| yaw(*d))
            .collect();
        let data = glb(&rot, &[[0.0; 3]; 9]);
        let opts = LoopRepair {
            clips: vec!["Walk".into()],
            fraction: 0.5,
            translation: TranslationMode::Blend,
        };
        let (out, report) = repair_loops(&data, &opts).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(out, data);
        assert_eq!(clip0(&report, "channels_repaired"), 0.0);
        assert_eq!(clip0(&report, "channels_already_closed"), 2.0);
    }

    #[test]
    fn too_few_window_keys_are_reported_not_moved() {
        let (rot, tr) = ramp(9);
        let data = glb(&rot, &tr);
        let opts = LoopRepair {
            clips: vec!["Walk".into()],
            fraction: 0.12, // 0.24 s: only the last key is in the window
            translation: TranslationMode::Keep,
        };
        let (out, report) = repair_loops(&data, &opts).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(out, data);
        assert_eq!(clip0(&report, "channels_skipped"), 1.0);
        let warnings = report
            .get("warnings")
            .and_then(Json::as_arr)
            .map_or(0, Vec::len);
        assert_eq!(warnings, 1);
    }

    #[test]
    fn samples_shared_with_another_clip_are_refused() {
        let (rot, tr) = ramp(9);
        let other = r#",{"name":"Rig|Run","samplers":[{"input":0,"output":1}],"channels":[{"sampler":0,"target":{"node":0,"path":"rotation"}}]}"#;
        let data = glb_with(&rot, &tr, other);
        let opts = LoopRepair {
            clips: vec!["Walk".into()],
            fraction: 0.5,
            translation: TranslationMode::Keep,
        };
        assert!(repair_loops(&data, &opts).is_err());
        let both = LoopRepair {
            clips: vec!["Walk".into(), "Run".into()],
            ..opts
        };
        assert!(
            repair_loops(&data, &both).is_ok(),
            "editing both clips together is allowed"
        );
        let yaw0 = YawZero {
            clips: vec!["Walk".into()],
            node: "root".into(),
            axis: [0.0, 1.0, 0.0],
        };
        assert!(rezero_yaw(&data, &yaw0).is_err());
    }

    #[test]
    fn repair_rejects_unknown_clip_and_bad_fraction() {
        let data = glb(&[yaw(0.0), yaw(5.0), yaw(9.0)], &[[0.0; 3]; 3]);
        let mut o = LoopRepair {
            clips: vec!["Run".into()],
            fraction: 0.12,
            translation: TranslationMode::Keep,
        };
        assert!(repair_loops(&data, &o).is_err());
        o.clips = vec!["Walk".into()];
        o.fraction = 0.9;
        assert!(repair_loops(&data, &o).is_err());
    }

    #[test]
    fn rezero_yaw_faces_forward_and_rotates_translation() {
        let data = glb(
            &[yaw(90.0), yaw(100.0), yaw(110.0)],
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]],
        );
        let opts = YawZero {
            clips: vec!["Walk".into()],
            node: "root".into(),
            axis: [0.0, 1.0, 0.0],
        };
        let (out, report) = rezero_yaw(&data, &opts).unwrap_or_else(|e| unreachable!("{e}"));
        let q = samples(&out, 1);
        assert!(qangle(&q[0], &[0.0, 0.0, 0.0, 1.0]) < 1e-5);
        assert!((qangle(&q[2], &[0.0, 0.0, 0.0, 1.0]).to_degrees() - 20.0).abs() < 1e-3);
        let p = samples(&out, 2);
        // +Z travel turned by -90 degrees about +Y becomes -X travel
        assert!(
            (p[2][0] + 2.0).abs() < 1e-5 && p[2][2].abs() < 1e-5,
            "{:?}",
            p[2]
        );
        let deg = report
            .get("clips")
            .and_then(Json::as_arr)
            .and_then(|a| a[0].get("yaw_removed_deg").and_then(Json::as_f64));
        assert!((deg.unwrap_or(0.0) - 90.0).abs() < 1e-3);
        let missing = YawZero {
            node: "hips".into(),
            ..opts
        };
        assert!(rezero_yaw(&data, &missing).is_err());
    }

    /// Quaternion product of plain arrays, for fixtures.
    fn qm(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        let a: Vec<f64> = a.iter().map(|v| *v as f64).collect();
        let b: Vec<f64> = b.iter().map(|v| *v as f64).collect();
        let r = qmul(&a, &b);
        [r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32]
    }

    #[test]
    fn rezero_yaw_is_measured_from_a_horizontal_rolled_quadruped_root() {
        // glTF (Y up): a quadruped root bone lies along the spine (rest pitch of 90 degrees about X) and carries a
        // 40-degree roll about its own axis. That rest twists about +Y, so an absolute-twist rezero would turn a
        // clip that already faces forward by about 30 degrees.
        let h = 45.0f32.to_radians();
        let pitch = [h.sin(), 0.0, 0.0, h.cos()];
        let r = 20.0f32.to_radians();
        let roll_about_bone = [0.0, r.sin(), 0.0, r.cos()];
        let rest = qm(pitch, roll_about_bone);
        let rest_json = format!(
            r#"{{"name":"root","rotation":[{},{},{},{}]}}"#,
            rest[0], rest[1], rest[2], rest[3]
        );
        let tr = [[0.0, 0.5, 0.0], [0.0, 0.5, 0.3], [0.0, 0.5, 0.6]];
        // Frame 0 at rest: nothing to remove.
        let at_rest = patch_json(
            &glb(&[rest, rest, rest], &tr),
            r#"{"name":"root"}"#,
            &rest_json,
        );
        let (out, report) =
            rezero_yaw(&at_rest, &walk_yaw()).unwrap_or_else(|e| unreachable!("{e}"));
        let deg = report
            .get("clips")
            .and_then(Json::as_arr)
            .and_then(|a| a[0].get("yaw_removed_deg").and_then(Json::as_f64))
            .unwrap_or(f64::NAN);
        assert!(deg.abs() < 1e-3, "rest roll read as heading: {deg}");
        assert_eq!(
            out, at_rest,
            "a clip at rest must stay byte-identical in its samples"
        );
        // The same rest turned 35 degrees about +Y in the parent: exactly that heading is removed.
        let turned = qm(yaw(35.0), rest);
        let data = patch_json(
            &glb(&[turned, turned, turned], &tr),
            r#"{"name":"root"}"#,
            &rest_json,
        );
        let (out, report) = rezero_yaw(&data, &walk_yaw()).unwrap_or_else(|e| unreachable!("{e}"));
        let deg = report
            .get("clips")
            .and_then(Json::as_arr)
            .and_then(|a| a[0].get("yaw_removed_deg").and_then(Json::as_f64))
            .unwrap_or(f64::NAN);
        assert!((deg - 35.0).abs() < 1e-3, "{deg}");
        let q = samples(&out, 1);
        let rest64: Vec<f64> = rest.iter().map(|v| *v as f64).collect();
        assert!(qangle(&q[0], &rest64) < 1e-5, "frame 0 is back at rest");
    }

    #[test]
    fn rezero_yaw_reads_rest_from_a_node_matrix() {
        // Rest given as a matrix: 90 degrees about +Y (column-major), frame 0 equal to it.
        let rest = yaw(90.0);
        let m = r#"{"name":"root","matrix":[0,0,-1,0, 0,1,0,0, 1,0,0,0, 0,0,0,1]}"#;
        let data = patch_json(
            &glb(&[rest, rest, rest], &[[0.0; 3], [0.0; 3], [0.0; 3]]),
            r#"{"name":"root"}"#,
            m,
        );
        let (_, report) = rezero_yaw(&data, &walk_yaw()).unwrap_or_else(|e| unreachable!("{e}"));
        let deg = report
            .get("clips")
            .and_then(Json::as_arr)
            .and_then(|a| a[0].get("yaw_removed_deg").and_then(Json::as_f64))
            .unwrap_or(f64::NAN);
        assert!(deg.abs() < 1e-3, "{deg}");
    }

    /// Rebuild a GLB with one substring of its JSON chunk replaced (BIN chunk unchanged).
    fn patch_json(data: &[u8], from: &str, to: &str) -> Vec<u8> {
        let g = parse_glb(data).unwrap_or_else(|e| unreachable!("{e}"));
        let json_len = 20 + u32_at(data, 12).unwrap_or_else(|e| unreachable!("{e}"));
        let text = String::from_utf8_lossy(&data[20..json_len]);
        assert!(text.contains(from), "fixture JSON lacks {from}");
        let mut j = text.replacen(from, to, 1).into_bytes();
        while !j.len().is_multiple_of(4) {
            j.push(b' ');
        }
        let bin = &data[g.bin_start..g.bin_start + g.bin_len];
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
        out.extend_from_slice(bin);
        out
    }

    fn walk_yaw() -> YawZero {
        YawZero {
            clips: vec!["Walk".into()],
            node: "root".into(),
            axis: [0.0, 1.0, 0.0],
        }
    }

    fn walk_loop() -> LoopRepair {
        LoopRepair {
            clips: vec!["Walk".into()],
            fraction: 0.5,
            translation: TranslationMode::Blend,
        }
    }

    #[test]
    fn quadruped_legs_are_grouped_from_common_joint_names() {
        let names = |v: &[&str]| v.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        // This crate's deform names (dog/horse presets).
        let ours = names(&[
            "root.x",
            "spine_01.x",
            "neck.x",
            "head.x",
            "tail_01.x",
            "ear_01.l",
            "front_shoulder.l",
            "front_arm.l",
            "front_forearm.l",
            "front_foot.l",
            "front_shoulder.r",
            "front_arm.r",
            "front_forearm.r",
            "front_foot.r",
            "hind_thigh.l",
            "hind_leg.l",
            "hind_foot.l",
            "hind_thigh.r",
            "hind_leg.r",
            "hind_foot.r",
        ]);
        let g = quadruped_leg_groups(&ours).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(g[0].name, "front.l");
        assert!(g[0].joints.contains(&"front_forearm.l".to_string()));
        assert!(!g[0].joints.iter().any(|j| j.starts_with("ear")));
        assert_eq!(
            g[3].joints,
            names(&["hind_thigh.r", "hind_leg.r", "hind_foot.r"])
        );
        // Generator-style names (Left/Right, Fore/Back, Upper/Lower).
        let other = names(&[
            "Hips",
            "Spine",
            "LeftForeArm",
            "LeftHand",
            "RightShoulder",
            "RightForeArm",
            "Left_BackLeg_Upper",
            "Left_BackLeg_Lower",
            "R_Thigh",
            "R_Calf",
            "TailBase",
        ]);
        let g = quadruped_leg_groups(&other).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(g[0].joints, names(&["LeftForeArm", "LeftHand"]));
        assert_eq!(g[1].joints, names(&["RightShoulder", "RightForeArm"]));
        assert_eq!(
            g[2].joints,
            names(&["Left_BackLeg_Upper", "Left_BackLeg_Lower"])
        );
        assert_eq!(g[3].joints, names(&["R_Thigh", "R_Calf"]));
        // A biped-only skeleton has no front legs.
        let err = quadruped_leg_groups(&names(&["thigh.l", "thigh.r", "spine"]))
            .err()
            .unwrap_or_default();
        assert!(err.contains("front.l") && err.contains("front.r"), "{err}");
    }

    #[test]
    fn moving_groups_catch_a_frozen_leg() {
        let moving = glb(&[yaw(0.0), yaw(10.0), yaw(20.0)], &[[0.0; 3]; 3]);
        let mut contract = ClipContract {
            clips: vec!["Walk".into()],
            bones: vec![],
            min_rot_bones: 1,
            moving_groups: vec![JointGroup {
                name: "front.l".into(),
                joints: vec!["root".into()],
            }],
        };
        let (errors, _) =
            check_contract(&moving, &contract).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(errors.is_empty(), "{errors:?}");
        let still = glb(&[yaw(0.0); 3], &[[0.0; 3]; 3]);
        contract.min_rot_bones = 0;
        let (errors, report) =
            check_contract(&still, &contract).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("group 'front.l'"), "{errors:?}");
        let still_groups = report.get("clips").and_then(Json::as_arr).and_then(|c| {
            c[0].get("still_groups")
                .and_then(Json::as_arr)
                .map(Vec::len)
        });
        assert_eq!(still_groups, Some(1));
        contract.moving_groups[0].joints = vec!["paw.l".into()];
        let (errors, _) =
            check_contract(&moving, &contract).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(
            errors
                .iter()
                .any(|e| e.contains("'paw.l' is not a skin joint")),
            "{errors:?}"
        );
    }

    #[test]
    fn moving_groups_without_clips_are_an_error() {
        let data = glb(&[yaw(0.0); 3], &[[0.0; 3]; 3]);
        let contract = ClipContract {
            clips: vec![],
            bones: vec![],
            min_rot_bones: 0,
            moving_groups: vec![JointGroup {
                name: "front.l".into(),
                joints: vec!["root".into()],
            }],
        };
        let (errors, _) = check_contract(&data, &contract).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(errors.iter().any(|e| e.contains("--clips")), "{errors:?}");
    }

    #[test]
    fn side_tags_in_the_middle_of_a_name_are_found() {
        let names = |n: &[&str]| n.iter().map(ToString::to_string).collect::<Vec<String>>();
        let g = quadruped_leg_groups(&names(&[
            "Bip01 L UpperArm",
            "Bip01 R UpperArm",
            "Bip01_L_Thigh",
            "DEF-thigh.R.001",
        ]))
        .unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(g[0].joints, names(&["Bip01 L UpperArm"]));
        assert_eq!(g[3].joints, names(&["DEF-thigh.R.001"]));
    }

    #[test]
    fn keep_travel_closes_an_in_place_clip_that_sways() {
        // In place: ±2 cm sideways sway and ±3 cm surge over 2 s, ending 2 cm off sideways. The fitted slope is
        // not zero, but the distance it covers is no more than the wobble, so the whole seam is closed.
        let rot = vec![yaw(0.0); 9];
        let tr: Vec<[f32; 3]> = (0..9)
            .map(|k| {
                let ph = std::f32::consts::TAU * k as f32 / 8.0;
                let end = if k == 8 { 0.02 } else { 0.0 };
                [0.02 * ph.sin() + end, 0.5, 0.03 * (2.0 * ph).sin()]
            })
            .collect();
        let opts = LoopRepair {
            translation: TranslationMode::parse("keep-travel", None)
                .unwrap_or_else(|e| unreachable!("{e}")),
            ..walk_loop()
        };
        let (out, _) = repair_loops(&glb(&rot, &tr), &opts).unwrap_or_else(|e| unreachable!("{e}"));
        let p = samples(&out, 2);
        assert!(
            (p[8][0] - p[0][0]).abs() < 1e-5,
            "sway seam closed: {:?}",
            p[8]
        );
        assert!(TranslationMode::parse("keep-travel", Some([0.0; 3])).is_err());
        assert!(TranslationMode::parse("keep-travel", Some([f64::NAN, 1.0, 0.0])).is_err());
    }

    #[test]
    fn float_noise_seams_raise_no_warning() {
        // A held pose with 0.002 degrees of noise on the last key and tinier steps before it.
        let rot: Vec<[f32; 4]> = (0..9)
            .map(|k| {
                yaw(if k == 8 {
                    0.002
                } else {
                    0.0005 * (k % 2) as f32
                })
            })
            .collect();
        let (_, report) = repair_loops(&glb(&rot, &[[0.0; 3]; 9]), &walk_loop())
            .unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(clip0(&report, "channels_not_a_cycle"), 0.0);
        assert_eq!(clip0(&report, "channels_seam_over_step"), 0.0);
    }

    #[test]
    fn corrupt_accessor_count_is_an_error_not_an_allocation() {
        let (rot, tr) = ramp(8);
        let data = patch_json(
            &glb(&rot, &tr),
            r#""count":8,"type":"VEC4""#,
            r#""count":1000000000000000,"type":"VEC4""#,
        );
        assert!(repair_loops(&data, &walk_loop()).is_err());
        assert!(rezero_yaw(&data, &walk_yaw()).is_err());
        let contract = ClipContract {
            clips: vec!["Walk".into()],
            bones: vec![],
            min_rot_bones: 1,
            moving_groups: vec![],
        };
        let (errors, _) = check_contract(&data, &contract).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(
            errors.iter().any(|e| e.contains("cannot be read")),
            "{errors:?}"
        );
    }

    #[test]
    fn wrong_component_count_is_an_error_not_a_panic() {
        let (rot, tr) = ramp(8);
        // The rotation accessor declared as VEC3 (fits in its view, but is not a quaternion).
        let data = patch_json(
            &glb(&rot, &tr),
            r#""count":8,"type":"VEC4""#,
            r#""count":8,"type":"VEC3""#,
        );
        assert!(rezero_yaw(&data, &walk_yaw()).is_err());
        assert!(repair_loops(&data, &walk_loop()).is_err());
    }

    #[test]
    fn rezero_yaw_skips_cubicspline_clips_with_a_warning() {
        let (rot, tr) = ramp(9);
        let data = patch_json(
            &glb(&rot, &tr),
            r#"{"input":0,"output":2}"#,
            r#"{"input":0,"output":2,"interpolation":"CUBICSPLINE"}"#,
        );
        let (out, report) = rezero_yaw(&data, &walk_yaw()).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(
            out, data,
            "nothing is edited when one channel is CUBICSPLINE"
        );
        let warnings = report
            .get("warnings")
            .and_then(Json::as_arr)
            .map_or(0, Vec::len);
        assert_eq!(warnings, 1);
    }
    #[test]
    fn split_clip_cuts_a_baked_strip_into_named_clips() {
        // 12 keys: three motions of four keys each; translation x counts the key
        let rot: Vec<[f32; 4]> = (0..12).map(|i| yaw(i as f32 * 10.0)).collect();
        let tr: Vec<[f32; 3]> = (0..12).map(|i| [i as f32, 0.0, 0.0]).collect();
        let data = glb(&rot, &tr);
        let opts = ClipSplit {
            clip: "Walk".into(),
            names: vec!["idle".into(), "wave".into(), "jump".into()],
            keys: None,
        };
        let (out, report) = split_clip(&data, &opts).unwrap_or_else(|e| unreachable!("{e}"));
        let list = clip_summaries(&out).unwrap_or_else(|e| unreachable!("{e}"));
        let names: Vec<&str> = list.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["idle", "wave", "jump"]);
        let doc = glb_json(&out).unwrap_or_else(|e| unreachable!("{e}"));
        let wave = &arr(&doc, "animations")[1];
        let g = parse_glb(&out).unwrap_or_else(|e| unreachable!("{e}"));
        let s0 = &arr(wave, "samplers")[1];
        let times = read(
            &out,
            &float_accessor(&g, index(s0.get("input")).unwrap_or(0), 1)
                .unwrap_or_else(|e| unreachable!("{e}")),
        );
        let xs = read(
            &out,
            &float_accessor(&g, index(s0.get("output")).unwrap_or(0), 3)
                .unwrap_or_else(|e| unreachable!("{e}")),
        );
        assert_eq!(times.len(), 4);
        assert!(
            times[0][0].abs() < 1e-9 && (times[3][0] - 0.75).abs() < 1e-6,
            "{times:?}"
        );
        assert!(
            (xs[0][0] - 4.0).abs() < 1e-6 && (xs[3][0] - 7.0).abs() < 1e-6,
            "{xs:?}"
        );
        assert_eq!(arr(&report, "clips").len(), 3);
        // unequal split without keys, repeated names
        let bad = ClipSplit {
            names: vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()],
            ..opts.clone()
        };
        assert!(split_clip(&data, &bad).is_err());
        let dup = ClipSplit {
            names: vec!["a".into(), "a".into()],
            ..opts
        };
        assert!(split_clip(&data, &dup).is_err());
    }
}
