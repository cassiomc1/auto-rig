// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Export round trip: reads an exported GLB back and holds it against what the export meant to deliver — the
//! sidecar manifest the Blender host writes (`<out>.manifest.json`) and the animation contract
//! (`<out>.animation-contract.json`).
//!
//! - **Height** of the meshes (glTF is Y up) within 1% of the manifest's `height` (or `--height`).
//! - **Ground**: nothing below y = 0 by more than 0.5% of the height (5 mm at least).
//! - **Skeleton**: the skin joints are exactly the manifest's `joints`.
//! - **Clips**: every manifest action and contract clip is an animation of the file.
//! - **Sockets**: nodes named `SOCKET_<role>` (role in lower case `a-z 0-9 _`, an optional `.L`/`.R` side; e.g.
//!   `SOCKET_hand.R`, `SOCKET_weapon_tip`); each manifest socket must be in the file, at its place and facing its
//!   way. The convention is Blender's: the empty's local +Y is the forward of what attaches, +Z its up; the glTF
//!   exporter turns those into local -Z and +Y, which is what is measured here.
//!
//! Mesh bounds come from the POSITION accessors' `min`/`max` (required by glTF) through each mesh node's world
//! transform. Animation timing and loop seams come from the GLB animation samples.

use crate::json::Json;

type M4 = [f64; 16]; // column-major

fn mul(a: &M4, b: &M4) -> M4 {
    let mut o = [0.0; 16];
    for c in 0..4 {
        for r in 0..4 {
            o[c * 4 + r] = (0..4).map(|k| a[k * 4 + r] * b[c * 4 + k]).sum();
        }
    }
    o
}

fn apply(m: &M4, p: [f64; 3], w: f64) -> [f64; 3] {
    [0, 1, 2].map(|r| m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r] * w)
}

fn nums(v: Option<&Json>, n: usize) -> Option<Vec<f64>> {
    let a = v?.as_arr()?;
    (a.len() == n).then(|| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())
}

fn local(node: &Json) -> M4 {
    if let Some(m) = nums(node.get("matrix"), 16) {
        let mut o = [0.0; 16];
        o.copy_from_slice(&m);
        return o;
    }
    let t = nums(node.get("translation"), 3).unwrap_or(vec![0.0; 3]);
    let q = nums(node.get("rotation"), 4).unwrap_or(vec![0.0, 0.0, 0.0, 1.0]);
    let s = nums(node.get("scale"), 3).unwrap_or(vec![1.0; 3]);
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let r = [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + z * w),
        2.0 * (x * z - y * w),
        2.0 * (x * y - z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z + x * w),
        2.0 * (x * z + y * w),
        2.0 * (y * z - x * w),
        1.0 - 2.0 * (x * x + y * y),
    ];
    [
        r[0] * s[0],
        r[1] * s[0],
        r[2] * s[0],
        0.0,
        r[3] * s[1],
        r[4] * s[1],
        r[5] * s[1],
        0.0,
        r[6] * s[2],
        r[7] * s[2],
        r[8] * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

fn array<'a>(doc: &'a Json, key: &str) -> &'a [Json] {
    doc.get(key)
        .and_then(Json::as_arr)
        .map_or(&[], Vec::as_slice)
}

fn node_index(v: &Json, count: usize) -> Result<usize, String> {
    v.as_f64()
        .filter(|n| n.fract() == 0.0 && *n >= 0.0 && *n < count as f64)
        .map(|n| n as usize)
        .ok_or_else(|| format!("expected a node index in 0..{count}"))
}

/// Walk each tree once, composing transforms parent first. Retain the same parents for socket checks.
fn world_matrices(nodes: &[Json]) -> Result<(Vec<M4>, Vec<Option<usize>>), String> {
    let mut parent = vec![None; nodes.len()];
    let mut children = vec![Vec::new(); nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        for child in array(n, "children") {
            let c = node_index(child, nodes.len())?;
            if parent[c].replace(i).is_some() {
                return Err(format!("node {c} occurs more than once as a child"));
            }
            children[i].push(c);
        }
    }
    let mut world: Vec<_> = nodes.iter().map(local).collect();
    let mut stack: Vec<_> = (0..nodes.len()).filter(|&i| parent[i].is_none()).collect();
    let mut visited = 0;
    while let Some(i) = stack.pop() {
        visited += 1;
        for &c in &children[i] {
            world[c] = mul(&world[i], &world[c]);
            stack.push(c);
        }
    }
    if visited != nodes.len() {
        return Err("cycle in the GLB node hierarchy".into());
    }
    Ok((world, parent))
}

/// Whether `name` follows `SOCKET_<role>[.L|.R]`.
pub fn socket_name_ok(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("SOCKET_") else {
        return false;
    };
    let role = rest
        .strip_suffix(".L")
        .or_else(|| rest.strip_suffix(".R"))
        .or_else(|| rest.strip_suffix(".l"))
        .or_else(|| rest.strip_suffix(".r"))
        .unwrap_or(rest);
    !role.is_empty()
        && role.starts_with(|c: char| c.is_ascii_lowercase())
        && role
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// Blender (Z up) to glTF (Y up): (x, y, z) -> (x, z, -y).
fn to_gltf(p: [f64; 3]) -> [f64; 3] {
    [p[0], p[2], -p[1]]
}

fn vec3(v: Option<&Json>) -> Option<[f64; 3]> {
    nums(v, 3).map(|v| [v[0], v[1], v[2]])
}

fn norm(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    v.map(|x| x / l)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// What the export meant to deliver.
#[derive(Debug, Clone, Default)]
pub struct Expected {
    pub manifest: Option<Json>,
    pub contract: Option<crate::anim_contract::Contract>,
    pub height: Option<f64>,
}

/// The expectations of `glb_path`: `manifest` (else `<stem>.manifest.json` when it exists), `contract` (else the
/// manifest's `animation_contract`, else `<stem>.animation-contract.json` when it exists) and `height`.
pub fn load_expected(
    glb_path: &str,
    manifest: Option<&str>,
    contract: Option<&str>,
    height: Option<f64>,
) -> Result<Expected, String> {
    use std::path::{Path, PathBuf};
    let p = Path::new(glb_path);
    let read = |f: &Path| -> Result<Json, String> {
        let t =
            std::fs::read_to_string(f).map_err(|e| format!("cannot read {}: {e}", f.display()))?;
        crate::json::parse(&t).map_err(|e| format!("{}: {e}", f.display()))
    };
    let mpath = manifest.map_or_else(|| p.with_extension("manifest.json"), PathBuf::from);
    let manifest = if manifest.is_some() || mpath.exists() {
        let m = read(&mpath)?;
        if m.as_obj().is_none() {
            return Err(format!("{}: expected a manifest object", mpath.display()));
        }
        Some(m)
    } else {
        None
    };
    // A declared contract is required, even when a different sidecar sits next to the GLB.
    let cpath = if let Some(path) = contract {
        Some(PathBuf::from(path))
    } else if let Some(value) = manifest.as_ref().and_then(|m| m.get("animation_contract")) {
        let path = value
            .as_str()
            .ok_or("manifest animation_contract must be a path")?;
        Some(mpath.with_file_name(path))
    } else {
        let path = p.with_extension("animation-contract.json");
        path.exists().then_some(path)
    };
    let contract = cpath
        .as_deref()
        .map(|f| read(f).and_then(|v| crate::anim_contract::parse(&v)))
        .transpose()?;
    Ok(Expected {
        manifest,
        contract,
        height,
    })
}

/// The round-trip report of an exported GLB (see the module docs); `ok` is false on any error.
pub fn check(glb: &[u8], want: &Expected) -> Result<Json, String> {
    let (doc, summaries) = crate::glb_anim::document_and_clips(glb)?;
    let mut errors: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    let nodes = array(&doc, "nodes");
    let meshes = array(&doc, "meshes");
    let accessors = array(&doc, "accessors");
    let (world, parent) = world_matrices(nodes)?;
    // mesh bounds
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for (i, n) in nodes.iter().enumerate() {
        let Some(mesh) = n
            .get("mesh")
            .and_then(Json::as_f64)
            .and_then(|m| meshes.get(m as usize))
        else {
            continue;
        };
        for prim in mesh
            .get("primitives")
            .and_then(Json::as_arr)
            .map_or(&[][..], Vec::as_slice)
        {
            let Some(acc) = prim
                .get("attributes")
                .and_then(|a| a.get("POSITION"))
                .and_then(Json::as_f64)
                .and_then(|k| accessors.get(k as usize))
            else {
                continue;
            };
            let (Some(a), Some(b)) = (vec3(acc.get("min")), vec3(acc.get("max"))) else {
                warnings.push(format!("node {i}: a POSITION accessor has no min/max"));
                continue;
            };
            for k in 0..8 {
                let c = [
                    if k & 1 == 0 { a[0] } else { b[0] },
                    if k & 2 == 0 { a[1] } else { b[1] },
                    if k & 4 == 0 { a[2] } else { b[2] },
                ];
                let p = apply(&world[i], c, 1.0);
                for d in 0..3 {
                    lo[d] = lo[d].min(p[d]);
                    hi[d] = hi[d].max(p[d]);
                }
            }
        }
    }
    let has_mesh = lo[0].is_finite();
    let height = if has_mesh { hi[1] - lo[1] } else { 0.0 };
    if !has_mesh {
        errors.push("the GLB has no mesh with POSITION bounds".into());
    }
    let manifest_height = want
        .manifest
        .as_ref()
        .and_then(|m| m.get("height"))
        .map(|v| v.as_f64().ok_or("manifest height must be a number"))
        .transpose()?;
    let expected_height = want.height.or(manifest_height);
    if let Some(h) = expected_height {
        if !h.is_finite() || h <= 0.0 {
            return Err("expected height must be a finite positive number of metres".into());
        }
        if has_mesh && ((height - h) / h).abs() > 0.01 {
            errors.push(format!(
                "height {height:.4} is {:+.2}% off the expected {h:.4} (1% allowed)",
                (height / h - 1.0) * 100.0
            ));
        }
    }
    let ground_tol = (0.005 * height).max(0.005);
    if has_mesh && lo[1] < -ground_tol {
        errors.push(format!(
            "the mesh reaches {:.4} below the ground (y = 0; {ground_tol:.4} allowed)",
            -lo[1]
        ));
    }
    // skeleton
    let joint_nodes: std::collections::BTreeSet<usize> = array(&doc, "skins")
        .iter()
        .flat_map(|skin| array(skin, "joints"))
        .map(|j| node_index(j, nodes.len()))
        .collect::<Result<_, _>>()?;
    let joints: Vec<_> = joint_nodes
        .iter()
        .map(|&i| nodes[i].get("name").and_then(Json::as_str).unwrap_or("?"))
        .collect();
    if let Some(want_joints) = want
        .manifest
        .as_ref()
        .and_then(|m| m.get("joints"))
        .and_then(Json::as_arr)
    {
        let want_joints: Vec<&str> = want_joints.iter().filter_map(Json::as_str).collect();
        let missing: Vec<&str> = want_joints
            .iter()
            .copied()
            .filter(|j| !joints.contains(j))
            .collect();
        let extra: Vec<&str> = joints
            .iter()
            .copied()
            .filter(|g| !want_joints.contains(g))
            .collect();
        if !missing.is_empty() {
            errors.push(format!(
                "joints in the manifest but not in the skin: {missing:?}"
            ));
        }
        if !extra.is_empty() {
            errors.push(format!("skin joints not in the manifest: {extra:?}"));
        }
    }
    // clips
    let clips: Vec<&str> = summaries.iter().map(|c| c.name.as_str()).collect();
    if let Some(contract) = &want.contract {
        crate::anim_contract::validate(contract, &summaries, &mut errors, &mut warnings);
    }
    if let Some(manifest) = &want.manifest {
        for action in array(manifest, "actions") {
            let name = action
                .get("name")
                .and_then(Json::as_str)
                .ok_or("manifest action needs a name")?;
            if !clips.iter().any(|c| crate::glb_anim::clip_matches(c, name)) {
                errors.push(format!(
                    "clip '{name}' is promised but not in the GLB (has {clips:?})"
                ));
            }
        }
    }
    // sockets
    let mut socket_rows = Vec::new();
    let mut found = Vec::new();
    for (i, n) in nodes.iter().enumerate() {
        let Some(name) = n.get("name").and_then(Json::as_str) else {
            continue;
        };
        if !name.to_ascii_uppercase().starts_with("SOCKET_") {
            continue;
        }
        found.push(name.to_string());
        if !socket_name_ok(name) {
            errors.push(format!(
                "socket '{name}' does not follow SOCKET_<role>[.L|.R] (lower-case role)"
            ));
        }
        let bone = parent[i].and_then(|p| {
            joint_nodes.contains(&p).then(|| {
                nodes[p]
                    .get("name")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_string()
            })
        });
        let at = apply(&world[i], [0.0; 3], 1.0);
        let fwd = norm(apply(&world[i], [0.0, 0.0, -1.0], 0.0));
        let up = norm(apply(&world[i], [0.0, 1.0, 0.0], 0.0));
        let mut row = vec![
            ("name".to_string(), Json::s(name)),
            (
                "bone".to_string(),
                bone.as_deref().map_or(Json::Null, Json::s),
            ),
            (
                "location".to_string(),
                Json::Arr(at.iter().map(|x| Json::num(*x)).collect()),
            ),
            (
                "forward".to_string(),
                Json::Arr(fwd.iter().map(|x| Json::num(*x)).collect()),
            ),
            (
                "up".to_string(),
                Json::Arr(up.iter().map(|x| Json::num(*x)).collect()),
            ),
        ];
        if bone.is_none() {
            warnings.push(format!(
                "socket '{name}' is not parented to a joint: it will not follow the animation"
            ));
        }
        if let Some(ms) = want
            .manifest
            .as_ref()
            .and_then(|m| m.get("sockets"))
            .and_then(Json::as_arr)
            .and_then(|a| {
                a.iter()
                    .find(|s| s.get("name").and_then(Json::as_str) == Some(name))
            })
        {
            let tol = (0.01 * height).max(1e-3);
            if let Some(l) = vec3(ms.get("location")).map(to_gltf) {
                let d = ((l[0] - at[0]).powi(2) + (l[1] - at[1]).powi(2) + (l[2] - at[2]).powi(2))
                    .sqrt();
                if d > tol {
                    errors.push(format!(
                        "socket '{name}' sits {d:.4} from where the manifest puts it"
                    ));
                }
            }
            for (key, got) in [("forward", fwd), ("up", up)] {
                if let Some(w) = vec3(ms.get(key)).map(|v| norm(to_gltf(v))) {
                    let c = dot(w, got);
                    if c < 0.99 {
                        errors.push(format!(
                            "socket '{name}' {key} is {:.1} deg off the manifest",
                            c.clamp(-1.0, 1.0).acos().to_degrees()
                        ));
                    }
                }
            }
            if let Some(b) = ms.get("bone").and_then(Json::as_str) {
                if bone.as_deref() != Some(b) {
                    errors.push(format!(
                        "socket '{name}' follows {bone:?}, the manifest says '{b}'"
                    ));
                }
            }
            row.push(("in_manifest".to_string(), Json::Bool(true)));
        } else if want
            .manifest
            .as_ref()
            .and_then(|m| m.get("sockets"))
            .is_some()
        {
            warnings.push(format!("socket '{name}' is not in the manifest"));
        }
        socket_rows.push(Json::obj(row));
    }
    if let Some(ms) = want
        .manifest
        .as_ref()
        .and_then(|m| m.get("sockets"))
        .and_then(Json::as_arr)
    {
        for s in ms
            .iter()
            .filter_map(|s| s.get("name").and_then(Json::as_str))
        {
            if !found.iter().any(|f| f == s) {
                errors.push(format!(
                    "socket '{s}' is in the manifest but not in the GLB"
                ));
            }
        }
    }
    // foot_plants (optional manifest array for footstep SFX synchronization)
    let mut foot_plants_out: Vec<Json> = Vec::new();
    if let Some(raw_fp) = want.manifest.as_ref().and_then(|m| m.get("foot_plants")) {
        let Some(arr) = raw_fp.as_arr() else {
            errors.push("manifest foot_plants must be an array".into());
            // continue to build report
            return Err("manifest foot_plants must be an array".into());
        };
        let mut prev_time: Option<f64> = None;
        for (i, item) in arr.iter().enumerate() {
            match crate::kinematics::FootPlant::from_json(item) {
                Ok(fp) => {
                    if let Some(pt) = prev_time {
                        if fp.time + 1e-9 < pt {
                            errors.push(format!(
                                "foot_plants[{i}] time {:.4} precedes previous foot_plant {:.4}",
                                fp.time, pt
                            ));
                        }
                    }
                    prev_time = Some(fp.time);
                    foot_plants_out.push(fp.to_json());
                }
                Err(e) => errors.push(format!("foot_plants[{i}]: {e}")),
            }
        }
    }
    let v3j = |v: [f64; 3]| Json::Arr(v.iter().map(|x| Json::num(*x)).collect());
    Ok(Json::obj(vec![
        ("ok".into(), Json::Bool(errors.is_empty())),
        ("height".into(), Json::num(height)),
        (
            "expected_height".into(),
            expected_height.map_or(Json::Null, Json::num),
        ),
        (
            "bounds".into(),
            if has_mesh {
                Json::obj(vec![("min".into(), v3j(lo)), ("max".into(), v3j(hi))])
            } else {
                Json::Null
            },
        ),
        ("joints".into(), Json::num(joints.len() as f64)),
        (
            "clips".into(),
            Json::Arr(clips.iter().map(|c| Json::s(c)).collect()),
        ),
        ("sockets".into(), Json::Arr(socket_rows)),
        ("foot_plants".into(), Json::Arr(foot_plants_out)),
        (
            "errors".into(),
            Json::Arr(errors.iter().map(|e| Json::s(e)).collect()),
        ),
        (
            "warnings".into(),
            Json::Arr(warnings.iter().map(|e| Json::s(e)).collect()),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_manifest_resolves_its_own_contract_and_requires_it() {
        let dir = std::env::temp_dir().join(format!("arpc-sidecars-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let manifest = dir.join("hero.manifest.json");
        let contract = dir.join("custom.json");
        let load = || load_expected("hero.glb", manifest.to_str(), None, None);
        std::fs::write(&manifest, r#"{"animation_contract":"custom.json"}"#).unwrap();
        assert!(load().unwrap_err().contains("custom.json"));
        std::fs::write(&contract, r#"{"clips":{"Walk":{}}}"#).unwrap();
        assert_eq!(load().unwrap().contract.unwrap().clips[0].name, "Walk");
        std::fs::remove_file(contract).unwrap();
        std::fs::remove_file(manifest).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn invalid_hierarchies_have_no_world_transforms() {
        for doc in [
            r#"[{"children":[1]},{"children":[0]}]"#,
            r#"[{"children":[2]},{"children":[2]},{}]"#,
            r#"[{"children":[-1]}]"#,
        ] {
            let nodes = crate::json::parse(doc).unwrap();
            assert!(world_matrices(nodes.as_arr().unwrap()).is_err());
        }
    }

    #[test]
    fn socket_names_follow_the_convention() {
        for ok in [
            "SOCKET_hand.R",
            "SOCKET_hand.l",
            "SOCKET_weapon_tip",
            "SOCKET_seat_driver",
            "SOCKET_foot2.L",
        ] {
            assert!(socket_name_ok(ok), "{ok}");
        }
        for bad in [
            "SOCKET_",
            "SOCKET_Hand.R",
            "socket_hand",
            "SOCKET_hand-r",
            "SOCKET_.L",
            "SOCKET_2nd",
        ] {
            assert!(!socket_name_ok(bad), "{bad}");
        }
    }

    #[test]
    fn trs_world_matrices_compose_parent_first() {
        let doc = crate::json::parse(
            r#"{"nodes": [{"children": [1], "translation": [0, 1, 0], "rotation": [0, 0.7071068, 0, 0.7071068]},
                          {"translation": [1, 0, 0], "scale": [2, 2, 2]}]}"#,
        )
        .unwrap();
        let (w, _) = world_matrices(array(&doc, "nodes")).unwrap();
        // the child's +X offset, turned 90 deg about Y by the parent, lands on -Z
        let p = apply(&w[1], [0.0; 3], 1.0);
        assert!(
            (p[0]).abs() < 1e-6 && (p[1] - 1.0).abs() < 1e-6 && (p[2] + 1.0).abs() < 1e-6,
            "{p:?}"
        );
        let x = apply(&w[1], [1.0, 0.0, 0.0], 0.0);
        assert!((x[2] + 2.0).abs() < 1e-5, "{x:?}");
    }

    #[test]
    fn delivery_check_validates_manifest_foot_plants_on_stickman_glb() {
        let rig_def = crate::presets::stickman_2d("stick");
        let morph = crate::skin::MorphRig::from_rig_def(
            &rig_def,
            crate::skin::PlanarPlane::Xz,
            0.25,
        )
        .unwrap();
        let verts = vec![[-0.2, 0.0], [0.2, 0.0], [0.2, 1.78], [-0.2, 1.78]];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        let weights = morph.bind_2d_lbs(&verts, 4).unwrap();
        let glb = crate::gltf::morph_rig_glb(
            &morph,
            &verts,
            &tris,
            &weights,
            &crate::export_profiles::lampiao_gltf(),
        )
        .unwrap();
        let cycle = crate::kinematics::generate_procedural_cycle(
            &rig_def,
            &crate::kinematics::CycleConfig::default(),
        )
        .unwrap();
        let manifest = crate::gltf::sidecar_manifest_with_foot_plants(
            &rig_def,
            &crate::export_profiles::lampiao_gltf(),
            &[],
            &cycle.foot_plants,
            "stick.glb",
        );
        let rep = check(
            &glb,
            &Expected {
                manifest: Some(manifest),
                contract: None,
                height: Some(1.78),
            },
        )
        .unwrap();
        assert_eq!(rep.get("ok"), Some(&Json::Bool(true)), "{rep:?}");
        assert_eq!(
            rep.get("foot_plants").and_then(Json::as_arr).map(Vec::len),
            Some(cycle.foot_plants.len())
        );

        // Out-of-order foot_plants fail delivery check.
        let bad_manifest = crate::json::parse(
            r#"{"foot_plants":[{"time":1.0,"frame":30,"side":"l","pos":[0,0,0]},{"time":0.5,"frame":15,"side":"r","pos":[0,0,0]}]}"#,
        )
        .unwrap();
        let bad_rep = check(
            &glb,
            &Expected {
                manifest: Some(bad_manifest),
                contract: None,
                height: Some(1.78),
            },
        )
        .unwrap();
        assert_eq!(bad_rep.get("ok"), Some(&Json::Bool(false)));
    }
}
