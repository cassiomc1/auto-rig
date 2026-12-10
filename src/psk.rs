// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Unreal ActorX PSK (skeletal mesh) and PSA (animation) writer and reader.
//!
//! Layout from Epic's ActorX reference exporter (`Vertebrate.h`, BSD-3-Clause,
//! github.com/gildor2/ActorX); no third-party addon code was used.
//!
//! - Every chunk starts with a 32-byte header: `ChunkID[20]`, `TypeFlag`,
//!   `DataSize` (bytes per record) and `DataCount`; all little-endian, structs
//!   packed to 4 bytes.
//! - PSK chunks: `ACTRHEAD`, `PNTS0000` (12), `VTXW0000` (16), `FACE0000`
//!   (12), `MATT0000` (88), `REFSKELT` (120), `RAWWEIGHTS` (12).
//! - PSA chunks: `ANIMHEAD`, `BONENAMES` (120), `ANIMINFO` (168), `ANIMKEYS`
//!   (32, frame-major: all bones of frame 0, then frame 1, ...).
//! - Bone transforms are parent-relative (the root's is world).
//! - Orientation convention (assumption, not verified by importing into
//!   Unreal): the reference exporter writes 3ds Max quaternions for child
//!   bones and conjugates only the root. Max quaternions are taken to use the
//!   left-handed rotation sense, so in the standard right-hand convention used
//!   here the **root** is stored plain and **children** conjugated.
//! - Faces are written 0,2,1. The reference exporter swaps corners 1 and 2
//!   when its computed normal `(V0-V1) x (V2-V0)` is anti-parallel to Max's
//!   face normal, which is the case for counter-clockwise front faces.
//! - Positions are written in the source's right-handed Z-up axes, as the
//!   reference exporter does; mirroring into Unreal's left-handed space is
//!   left to the importer.
//! - Indices are 16-bit, so a PSK holds at most 65535 points and wedges.

use crate::export_profiles::{rename_for_profile, ExportProfile};
use crate::json::Json;
use crate::mathx::{bone_world_matrix, mat4_to_quat, Quat, Vec3};
use crate::rigdef::RigDef;
use crate::skeleton::derive_deform_bones;
use crate::skin::VertexWeights;
use std::collections::HashMap;

/// TypeFlag written by the reference exporter (PSA version 2, 21 March 2003).
pub const TYPE_FLAG: i32 = 2_003_321;
const NAME_LEN: usize = 64;

/// A bone in PSK order (parents before children). `parent` is the parent's
/// index; the root points at itself (index 0).
#[derive(Debug, Clone, PartialEq)]
pub struct PskBone {
    pub name: String,
    pub parent: usize,
    /// Parent-relative translation (world for the root).
    pub position: Vec3,
    /// Parent-relative rotation in the plain (unconjugated) convention.
    pub rotation: Quat,
    pub length: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PskWedge {
    pub point: u32,
    pub u: f32,
    pub v: f32,
    pub material: u8,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PskFace {
    pub wedges: [u32; 3],
    pub material: u8,
    pub smoothing_groups: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PskWeight {
    pub weight: f32,
    pub point: u32,
    pub bone: u32,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Psk {
    pub points: Vec<Vec3>,
    pub wedges: Vec<PskWedge>,
    pub faces: Vec<PskFace>,
    pub materials: Vec<String>,
    pub bones: Vec<PskBone>,
    pub weights: Vec<PskWeight>,
}

/// One local transform per bone per frame (plain convention).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsaKey {
    pub position: Vec3,
    pub rotation: Quat,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PsaSequence {
    pub name: String,
    pub group: String,
    pub fps: f32,
    /// `frames[f][bone]`, every frame holding one key per PSA bone.
    pub frames: Vec<Vec<PsaKey>>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Psa {
    pub bones: Vec<PskBone>,
    pub sequences: Vec<PsaSequence>,
}

// ---------------------------------------------------------------------------
// Binary helpers
// ---------------------------------------------------------------------------

struct Writer(Vec<u8>);

impl Writer {
    fn header(&mut self, id: &str, size: usize, count: usize) -> Result<(), String> {
        self.name(id, 20)?;
        self.i32(TYPE_FLAG);
        self.i32(i32::try_from(size).map_err(|_| "chunk record too large")?);
        self.i32(i32::try_from(count).map_err(|_| "chunk count too large")?);
        Ok(())
    }
    fn name(&mut self, text: &str, len: usize) -> Result<(), String> {
        if !text.is_ascii() || text.len() >= len {
            return Err(format!(
                "name '{text}' must be ASCII and shorter than {len} bytes"
            ));
        }
        let mut buf = vec![0u8; len];
        buf[..text.len()].copy_from_slice(text.as_bytes());
        self.0.extend_from_slice(&buf);
        Ok(())
    }
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn vec3(&mut self, v: Vec3) {
        self.f32(v.x);
        self.f32(v.y);
        self.f32(v.z);
    }
    fn quat(&mut self, q: Quat) {
        self.f32(q.x);
        self.f32(q.y);
        self.f32(q.z);
        self.f32(q.w);
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("offset overflow")?;
        let out = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| format!("truncated file at byte {}", self.pos))?;
        self.pos = end;
        Ok(out)
    }
    fn arr4(&mut self) -> Result<[u8; 4], String> {
        let b = self.take(4)?;
        Ok([b[0], b[1], b[2], b[3]])
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.arr4()?))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.arr4()?))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.arr4()?))
    }
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn name(&mut self, len: usize) -> Result<String, String> {
        let raw = self.take(len)?;
        let end = raw.iter().position(|b| *b == 0).unwrap_or(len);
        Ok(String::from_utf8_lossy(&raw[..end]).into_owned())
    }
    fn vec3(&mut self) -> Result<Vec3, String> {
        Ok(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }
    fn quat(&mut self) -> Result<Quat, String> {
        Ok(Quat {
            x: self.f32()?,
            y: self.f32()?,
            z: self.f32()?,
            w: self.f32()?,
        })
    }
}

/// A chunk header as read from a file.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkInfo {
    pub id: String,
    pub type_flag: i32,
    pub data_size: usize,
    pub data_count: usize,
    pub offset: usize,
}

/// Walk the chunk headers of a PSK or PSA file.
pub fn read_chunks(bytes: &[u8]) -> Result<Vec<ChunkInfo>, String> {
    let mut r = Reader {
        data: bytes,
        pos: 0,
    };
    let mut out = Vec::new();
    while r.pos < bytes.len() {
        let id = r.name(20)?;
        let type_flag = r.i32()?;
        let size = usize::try_from(r.i32()?).map_err(|_| format!("chunk {id}: negative size"))?;
        let count = usize::try_from(r.i32()?).map_err(|_| format!("chunk {id}: negative count"))?;
        let offset = r.pos;
        let len = size
            .checked_mul(count)
            .ok_or_else(|| format!("chunk {id}: size overflow"))?;
        r.take(len)?;
        out.push(ChunkInfo {
            id,
            type_flag,
            data_size: size,
            data_count: count,
            offset,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Bones
// ---------------------------------------------------------------------------

/// Orientation as stored on disk: plain for the root (index 0), conjugated
/// for children. The mapping is its own inverse, so it also reads back.
fn stored(rotation: Quat, bone_index: usize) -> Quat {
    let q = rotation.normalized();
    if bone_index == 0 {
        q
    } else {
        q.conjugate()
    }
}

fn validate_bones(bones: &[PskBone]) -> Result<(), String> {
    if bones.is_empty() {
        return Err("a PSK/PSA needs at least one bone".into());
    }
    for (i, b) in bones.iter().enumerate() {
        let root = i == 0;
        if root && b.parent != 0 {
            return Err("bone 0 must be the root (parent index 0)".into());
        }
        if !root && b.parent >= i {
            return Err(format!(
                "bone '{}' must come after its parent (index {} >= {i})",
                b.name, b.parent
            ));
        }
        if !(b.position.is_finite() && b.length.is_finite()) {
            return Err(format!("bone '{}' has non-finite values", b.name));
        }
    }
    Ok(())
}

fn write_bone(w: &mut Writer, bones: &[PskBone], i: usize) -> Result<(), String> {
    let b = &bones[i];
    let children = bones
        .iter()
        .enumerate()
        .filter(|(j, c)| *j != 0 && c.parent == i)
        .count();
    w.name(&b.name, NAME_LEN)?;
    w.u32(0); // Flags
    w.i32(children as i32);
    w.i32(b.parent as i32);
    w.quat(stored(b.rotation, i));
    w.vec3(b.position);
    w.f32(b.length);
    w.vec3(Vec3::new(0.0, 0.0, 0.0)); // X/Y/ZSize (unused by importers)
    Ok(())
}

fn read_bone(r: &mut Reader, i: usize) -> Result<PskBone, String> {
    let name = r.name(NAME_LEN)?;
    let _flags = r.u32()?;
    let _children = r.i32()?;
    let parent = usize::try_from(r.i32()?).map_err(|_| format!("bone {i}: negative parent"))?;
    let q = r.quat()?;
    let position = r.vec3()?;
    let length = r.f32()?;
    let _size = r.vec3()?;
    Ok(PskBone {
        name,
        parent,
        position,
        rotation: stored(q, i),
        length,
    })
}

// ---------------------------------------------------------------------------
// PSK
// ---------------------------------------------------------------------------

/// Serialize a PSK.
pub fn write_psk(psk: &Psk) -> Result<Vec<u8>, String> {
    validate_bones(&psk.bones)?;
    if psk.points.len() > 65_535 || psk.wedges.len() > 65_535 {
        return Err("PSK holds at most 65535 points and wedges (16-bit indices)".into());
    }
    if psk.materials.is_empty() && !psk.faces.is_empty() {
        return Err("faces need at least one material".into());
    }
    for (i, wd) in psk.wedges.iter().enumerate() {
        if wd.point as usize >= psk.points.len() {
            return Err(format!("wedge {i} points past the point list"));
        }
    }
    for (i, f) in psk.faces.iter().enumerate() {
        if f.wedges.iter().any(|x| *x as usize >= psk.wedges.len())
            || f.material as usize >= psk.materials.len()
        {
            return Err(format!("face {i} has an out-of-range wedge or material"));
        }
    }
    for (i, wt) in psk.weights.iter().enumerate() {
        if wt.point as usize >= psk.points.len() || wt.bone as usize >= psk.bones.len() {
            return Err(format!("weight {i} has an out-of-range point or bone"));
        }
    }
    let mut w = Writer(Vec::new());
    w.header("ACTRHEAD", 0, 0)?;
    w.header("PNTS0000", 12, psk.points.len())?;
    for p in &psk.points {
        w.vec3(*p);
    }
    w.header("VTXW0000", 16, psk.wedges.len())?;
    for wd in &psk.wedges {
        w.u16(wd.point as u16);
        w.u16(0); // padding
        w.f32(wd.u);
        w.f32(wd.v);
        w.u8(wd.material);
        w.u8(0); // reserved
        w.u16(0); // padding
    }
    w.header("FACE0000", 12, psk.faces.len())?;
    for f in &psk.faces {
        for x in f.wedges {
            w.u16(x as u16);
        }
        w.u8(f.material);
        w.u8(0); // AuxMatIndex
        w.u32(f.smoothing_groups);
    }
    w.header("MATT0000", 88, psk.materials.len())?;
    for (i, m) in psk.materials.iter().enumerate() {
        w.name(m, NAME_LEN)?;
        w.i32(i as i32); // TextureIndex
        w.u32(0); // PolyFlags
        w.i32(0); // AuxMaterial
        w.u32(0); // AuxFlags
        w.i32(0); // LodBias
        w.i32(0); // LodStyle
    }
    w.header("REFSKELT", 120, psk.bones.len())?;
    for i in 0..psk.bones.len() {
        write_bone(&mut w, &psk.bones, i)?;
    }
    w.header("RAWWEIGHTS", 12, psk.weights.len())?;
    for wt in &psk.weights {
        w.f32(wt.weight);
        w.i32(wt.point as i32);
        w.i32(wt.bone as i32);
    }
    Ok(w.0)
}

fn expect_size(c: &ChunkInfo, size: usize) -> Result<(), String> {
    if c.data_count > 0 && c.data_size != size {
        return Err(format!(
            "chunk {} has record size {} (expected {size})",
            c.id, c.data_size
        ));
    }
    Ok(())
}

/// Parse a PSK (unknown trailing chunks such as VERTEXCOLOR are skipped).
pub fn read_psk(bytes: &[u8]) -> Result<Psk, String> {
    let chunks = read_chunks(bytes)?;
    if chunks.first().map(|c| c.id.as_str()) != Some("ACTRHEAD") {
        return Err("not a PSK: first chunk must be ACTRHEAD".into());
    }
    let mut psk = Psk::default();
    for c in &chunks {
        let mut r = Reader {
            data: bytes,
            pos: c.offset,
        };
        match c.id.as_str() {
            "PNTS0000" => {
                expect_size(c, 12)?;
                for _ in 0..c.data_count {
                    psk.points.push(r.vec3()?);
                }
            }
            "VTXW0000" => {
                expect_size(c, 16)?;
                for _ in 0..c.data_count {
                    let point = u32::from(r.u16()?);
                    r.u16()?;
                    let u = r.f32()?;
                    let v = r.f32()?;
                    let material = r.u8()?;
                    r.u8()?;
                    r.u16()?;
                    psk.wedges.push(PskWedge {
                        point,
                        u,
                        v,
                        material,
                    });
                }
            }
            "FACE0000" => {
                expect_size(c, 12)?;
                for _ in 0..c.data_count {
                    let wedges = [
                        u32::from(r.u16()?),
                        u32::from(r.u16()?),
                        u32::from(r.u16()?),
                    ];
                    let material = r.u8()?;
                    r.u8()?;
                    let smoothing_groups = r.u32()?;
                    psk.faces.push(PskFace {
                        wedges,
                        material,
                        smoothing_groups,
                    });
                }
            }
            "MATT0000" => {
                expect_size(c, 88)?;
                for _ in 0..c.data_count {
                    psk.materials.push(r.name(NAME_LEN)?);
                    r.take(24)?;
                }
            }
            "REFSKELT" => {
                expect_size(c, 120)?;
                for i in 0..c.data_count {
                    psk.bones.push(read_bone(&mut r, i)?);
                }
            }
            "RAWWEIGHTS" => {
                expect_size(c, 12)?;
                for _ in 0..c.data_count {
                    let weight = r.f32()?;
                    let point = u32::try_from(r.i32()?).map_err(|_| "negative weight point")?;
                    let bone = u32::try_from(r.i32()?).map_err(|_| "negative weight bone")?;
                    psk.weights.push(PskWeight {
                        weight,
                        point,
                        bone,
                    });
                }
            }
            _ => {}
        }
    }
    validate_bones(&psk.bones)?;
    Ok(psk)
}

// ---------------------------------------------------------------------------
// PSA
// ---------------------------------------------------------------------------

/// Serialize a PSA.
pub fn write_psa(psa: &Psa) -> Result<Vec<u8>, String> {
    validate_bones(&psa.bones)?;
    let n = psa.bones.len();
    for s in &psa.sequences {
        if s.frames.is_empty() {
            return Err(format!("sequence '{}' has no frames", s.name));
        }
        if !(s.fps.is_finite() && s.fps > 0.0) {
            return Err(format!("sequence '{}' needs a positive frame rate", s.name));
        }
        if let Some(f) = s.frames.iter().position(|fr| fr.len() != n) {
            return Err(format!(
                "sequence '{}' frame {f} must have one key per bone ({n})",
                s.name
            ));
        }
    }
    let mut w = Writer(Vec::new());
    w.header("ANIMHEAD", 0, 0)?;
    w.header("BONENAMES", 120, n)?;
    for i in 0..n {
        write_bone(&mut w, &psa.bones, i)?;
    }
    w.header("ANIMINFO", 168, psa.sequences.len())?;
    let mut first_frame = 0usize;
    for s in &psa.sequences {
        let frames = s.frames.len();
        w.name(&s.name, NAME_LEN)?;
        w.name(&s.group, NAME_LEN)?;
        w.i32(n as i32); // TotalBones
        w.i32(0); // RootInclude / ScaleInclude
        w.i32(0); // KeyCompressionStyle
        w.i32((frames * n) as i32); // KeyQuotum
        w.f32(1.0); // KeyReduction
        w.f32(frames as f32); // TrackTime (frames)
        w.f32(s.fps); // AnimRate
        w.i32(0); // StartBone
        w.i32(first_frame as i32); // FirstRawFrame
        w.i32(frames as i32); // NumRawFrames
        first_frame += frames;
    }
    w.header("ANIMKEYS", 32, first_frame * n)?;
    for s in &psa.sequences {
        for frame in &s.frames {
            for (i, k) in frame.iter().enumerate() {
                w.vec3(k.position);
                w.quat(stored(k.rotation, i));
                w.f32(1.0); // Time: the reference exporter writes 1 per key
            }
        }
    }
    Ok(w.0)
}

/// Parse a PSA.
pub fn read_psa(bytes: &[u8]) -> Result<Psa, String> {
    let chunks = read_chunks(bytes)?;
    if chunks.first().map(|c| c.id.as_str()) != Some("ANIMHEAD") {
        return Err("not a PSA: first chunk must be ANIMHEAD".into());
    }
    let find = |id: &str| chunks.iter().find(|c| c.id == id);
    let mut psa = Psa::default();
    if let Some(c) = find("BONENAMES") {
        expect_size(c, 120)?;
        let mut r = Reader {
            data: bytes,
            pos: c.offset,
        };
        for i in 0..c.data_count {
            psa.bones.push(read_bone(&mut r, i)?);
        }
    }
    validate_bones(&psa.bones)?;
    let mut infos = Vec::new();
    if let Some(c) = find("ANIMINFO") {
        expect_size(c, 168)?;
        let mut r = Reader {
            data: bytes,
            pos: c.offset,
        };
        for _ in 0..c.data_count {
            let name = r.name(NAME_LEN)?;
            let group = r.name(NAME_LEN)?;
            let total_bones = r.i32()?;
            r.take(12)?;
            let _reduction = r.f32()?;
            let _track_time = r.f32()?;
            let fps = r.f32()?;
            let _start_bone = r.i32()?;
            let first = r.i32()?;
            let count = r.i32()?;
            if total_bones as usize != psa.bones.len() || first < 0 || count < 0 {
                return Err(format!("sequence '{name}' has an inconsistent header"));
            }
            infos.push((name, group, fps, first as usize, count as usize));
        }
    }
    let keys = find("ANIMKEYS").ok_or("PSA has no ANIMKEYS chunk")?;
    expect_size(keys, 32)?;
    let n = psa.bones.len();
    for (name, group, fps, first, count) in infos {
        if (first + count) * n > keys.data_count {
            return Err(format!("sequence '{name}' points past ANIMKEYS"));
        }
        let mut r = Reader {
            data: bytes,
            pos: keys.offset + first * n * 32,
        };
        let mut frames = Vec::with_capacity(count);
        for _ in 0..count {
            let mut frame = Vec::with_capacity(n);
            for i in 0..n {
                let position = r.vec3()?;
                let q = r.quat()?;
                let _time = r.f32()?;
                frame.push(PsaKey {
                    position,
                    rotation: stored(q, i),
                });
            }
            frames.push(frame);
        }
        psa.sequences.push(PsaSequence {
            name,
            group,
            fps,
            frames,
        });
    }
    Ok(psa)
}

// ---------------------------------------------------------------------------
// From a RigDef
// ---------------------------------------------------------------------------

/// Optional mesh bound to the rig: positions, triangles, optional per-vertex
/// UVs, and per-vertex weights keyed by deform bone name.
#[derive(Debug, Clone, Default)]
pub struct PskMeshInput {
    pub positions: Vec<Vec3>,
    pub triangles: Vec<[usize; 3]>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub weights: Vec<VertexWeights>,
    pub material: String,
}

/// Build a PSK from a rig's deform skeleton under an export profile (bone
/// names via the profile; positions scaled by `unit_scale`, e.g. 100 for
/// meters -> Unreal centimeters). Without a mesh a single degenerate-free
/// dummy triangle bound to the root is added, because Unreal refuses a
/// skeletal mesh without geometry.
pub fn psk_from_rig(
    rig: &RigDef,
    profile: &ExportProfile,
    unit_scale: f32,
    mesh: Option<&PskMeshInput>,
) -> Result<Psk, String> {
    if !(unit_scale.is_finite() && unit_scale > 0.0) {
        return Err("unit_scale must be positive".into());
    }
    let deform: Vec<_> = derive_deform_bones(rig)
        .into_iter()
        .filter(|b| b.use_deform)
        .collect();
    if deform.is_empty() {
        return Err("rig has no deform bones".into());
    }
    // Topological order; several roots get a synthetic "root" parent.
    let index: HashMap<&str, usize> = deform
        .iter()
        .enumerate()
        .map(|(i, b)| (b.name.as_str(), i))
        .collect();
    let parent_of = |i: usize| -> Option<usize> {
        deform[i]
            .parent
            .as_deref()
            .and_then(|p| index.get(p).copied())
    };
    let roots: Vec<usize> = (0..deform.len())
        .filter(|&i| parent_of(i).is_none())
        .collect();
    let synthetic = roots.len() > 1;
    let mut order: Vec<usize> = Vec::with_capacity(deform.len());
    let mut stack: Vec<usize> = roots.iter().rev().copied().collect();
    while let Some(i) = stack.pop() {
        order.push(i);
        let mut kids: Vec<usize> = (0..deform.len())
            .filter(|&j| parent_of(j) == Some(i))
            .collect();
        kids.reverse();
        stack.extend(kids);
    }
    if order.len() != deform.len() {
        return Err("deform hierarchy has a cycle".into());
    }
    let offset = usize::from(synthetic);
    let mut psk_index: HashMap<usize, usize> = HashMap::new();
    for (k, &i) in order.iter().enumerate() {
        psk_index.insert(i, k + offset);
    }
    let world: Vec<_> = deform
        .iter()
        .map(|b| bone_world_matrix(b.head, b.tail, 0.0))
        .collect();
    let mut bones = Vec::with_capacity(order.len() + offset);
    if synthetic {
        bones.push(PskBone {
            name: "root".into(),
            parent: 0,
            position: Vec3::new(0.0, 0.0, 0.0),
            rotation: Quat::IDENTITY,
            length: 1.0,
        });
    }
    let mut names: HashMap<String, usize> = HashMap::new();
    for &i in &order {
        let b = &deform[i];
        let (local, parent) = match parent_of(i) {
            Some(p) => (world[p].inverse().mul(world[i]), psk_index[&p]),
            None => (world[i], 0),
        };
        let name = rename_for_profile(profile, &b.name);
        if names.insert(name.clone(), bones.len()).is_some() {
            return Err(format!("two bones export as '{name}'"));
        }
        bones.push(PskBone {
            name,
            parent,
            position: local.mul_point(Vec3::new(0.0, 0.0, 0.0)) * unit_scale,
            rotation: mat4_to_quat(&local),
            length: (b.tail - b.head).length() * unit_scale,
        });
    }
    let mut psk = Psk {
        bones,
        ..Psk::default()
    };
    match mesh {
        Some(m) => {
            let deform_to_psk: HashMap<&str, usize> = order
                .iter()
                .map(|&i| (deform[i].name.as_str(), psk_index[&i]))
                .collect();
            if m.weights.len() != m.positions.len() {
                return Err("mesh weights must align with positions".into());
            }
            psk.points = m.positions.iter().map(|p| *p * unit_scale).collect();
            psk.materials.push(if m.material.is_empty() {
                "material".into()
            } else {
                m.material.clone()
            });
            for (i, _) in m.positions.iter().enumerate() {
                let uv = m
                    .uvs
                    .as_ref()
                    .and_then(|u| u.get(i))
                    .copied()
                    .unwrap_or([0.0, 0.0]);
                psk.wedges.push(PskWedge {
                    point: i as u32,
                    u: uv[0],
                    v: uv[1],
                    material: 0,
                });
            }
            for (i, t) in m.triangles.iter().enumerate() {
                if t.iter().any(|&v| v >= m.positions.len()) {
                    return Err(format!("triangle {i} is out of range"));
                }
                // Unreal expects clockwise winding: swap two corners.
                psk.faces.push(PskFace {
                    wedges: [t[0] as u32, t[2] as u32, t[1] as u32],
                    material: 0,
                    smoothing_groups: 1,
                });
            }
            for (vi, w) in m.weights.iter().enumerate() {
                for (bone, weight) in w {
                    if !(weight.is_finite() && *weight > 0.0) {
                        continue;
                    }
                    let b = deform_to_psk
                        .get(bone.as_str())
                        .ok_or_else(|| format!("vertex {vi} weights unknown bone '{bone}'"))?;
                    psk.weights.push(PskWeight {
                        weight: *weight,
                        point: vi as u32,
                        bone: *b as u32,
                    });
                }
            }
        }
        None => {
            let s = 0.01 * unit_scale;
            psk.points = vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(s, 0.0, 0.0),
                Vec3::new(0.0, s, 0.0),
            ];
            psk.materials.push("dummy".into());
            for p in 0..3 {
                psk.wedges.push(PskWedge {
                    point: p,
                    u: 0.0,
                    v: 0.0,
                    material: 0,
                });
                psk.weights.push(PskWeight {
                    weight: 1.0,
                    point: p,
                    bone: 0,
                });
            }
            psk.faces.push(PskFace {
                wedges: [0, 2, 1],
                material: 0,
                smoothing_groups: 1,
            });
        }
    }
    Ok(psk)
}

/// Rest-pose PSA sequence for a PSK skeleton (one frame per bone pose),
/// useful as a bind-pose clip and as a format round-trip check.
pub fn rest_sequence(bones: &[PskBone], name: &str, frames: usize, fps: f32) -> PsaSequence {
    let key: Vec<PsaKey> = bones
        .iter()
        .map(|b| PsaKey {
            position: b.position,
            rotation: b.rotation,
        })
        .collect();
    PsaSequence {
        name: name.into(),
        group: "None".into(),
        fps,
        frames: vec![key; frames.max(1)],
    }
}

/// Summary used by the MCP layer and validators.
pub fn describe(bytes: &[u8]) -> Result<Json, String> {
    let chunks = read_chunks(bytes)?;
    let kind = match chunks.first().map(|c| c.id.as_str()) {
        Some("ACTRHEAD") => "psk",
        Some("ANIMHEAD") => "psa",
        _ => return Err("not a PSK/PSA file".into()),
    };
    let mut out = vec![
        ("kind".to_string(), Json::s(kind)),
        (
            "chunks".to_string(),
            Json::Arr(
                chunks
                    .iter()
                    .map(|c| {
                        Json::obj(vec![
                            ("id".into(), Json::s(&c.id)),
                            ("type_flag".into(), Json::num(f64::from(c.type_flag))),
                            ("data_size".into(), Json::num(c.data_size as f64)),
                            ("data_count".into(), Json::num(c.data_count as f64)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ];
    let bone_names =
        |bones: &[PskBone]| Json::Arr(bones.iter().map(|b| Json::s(&b.name)).collect());
    if kind == "psk" {
        let psk = read_psk(bytes)?;
        out.push(("points".into(), Json::num(psk.points.len() as f64)));
        out.push(("faces".into(), Json::num(psk.faces.len() as f64)));
        out.push(("weights".into(), Json::num(psk.weights.len() as f64)));
        out.push(("bones".into(), bone_names(&psk.bones)));
    } else {
        let psa = read_psa(bytes)?;
        out.push(("bones".into(), bone_names(&psa.bones)));
        out.push((
            "sequences".into(),
            Json::Arr(
                psa.sequences
                    .iter()
                    .map(|s| {
                        Json::obj(vec![
                            ("name".into(), Json::s(&s.name)),
                            ("frames".into(), Json::num(s.frames.len() as f64)),
                            ("fps".into(), Json::num(f64::from(s.fps))),
                        ])
                    })
                    .collect(),
            ),
        ));
    }
    Ok(Json::obj(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export_profiles;
    use crate::presets;

    fn close(a: Quat, b: Quat) -> bool {
        let d = (a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w).abs();
        (1.0 - d).abs() < 1e-5
    }

    #[test]
    fn record_sizes_match_the_reference_layout() {
        let rig = presets::human("hero");
        let psk = psk_from_rig(&rig, &export_profiles::unreal_psk(), 100.0, None).unwrap();
        let bytes = write_psk(&psk).unwrap();
        let chunks = read_chunks(&bytes).unwrap();
        let ids: Vec<_> = chunks
            .iter()
            .map(|c| (c.id.as_str(), c.data_size))
            .collect();
        assert_eq!(
            ids,
            vec![
                ("ACTRHEAD", 0),
                ("PNTS0000", 12),
                ("VTXW0000", 16),
                ("FACE0000", 12),
                ("MATT0000", 88),
                ("REFSKELT", 120),
                ("RAWWEIGHTS", 12),
            ]
        );
        assert!(chunks.iter().all(|c| c.type_flag == TYPE_FLAG));
        let expected = 7 * 32 + 3 * 12 + 3 * 16 + 12 + 88 + psk.bones.len() * 120 + 3 * 12;
        assert_eq!(bytes.len(), expected);
    }

    #[test]
    fn psk_roundtrip_and_world_reconstruction() {
        let rig = presets::human("hero");
        let profile = export_profiles::unreal_psk();
        let psk = psk_from_rig(&rig, &profile, 100.0, None).unwrap();
        let back = read_psk(&write_psk(&psk).unwrap()).unwrap();
        assert_eq!(back.bones.len(), psk.bones.len());
        for (a, b) in psk.bones.iter().zip(&back.bones) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.parent, b.parent);
            assert!((a.position - b.position).length() < 1e-4);
            assert!(close(a.rotation, b.rotation), "{}", a.name);
        }
        // Chaining local transforms reproduces each deform bone's world head.
        let deform = derive_deform_bones(&rig);
        let mut world_pos: Vec<Vec3> = Vec::new();
        let mut world_rot: Vec<Quat> = Vec::new();
        for (i, b) in back.bones.iter().enumerate() {
            if i == 0 {
                world_pos.push(b.position);
                world_rot.push(b.rotation);
            } else {
                let p = world_rot[b.parent].to_mat4().mul_vec3(b.position) + world_pos[b.parent];
                world_pos.push(p);
                world_rot.push(world_rot[b.parent].mul(b.rotation));
            }
        }
        let pelvis = back.bones.iter().position(|b| b.name == "pelvis").unwrap();
        let root = deform.iter().find(|b| b.name == "root.x").unwrap();
        assert!((world_pos[pelvis] - root.head * 100.0).length() < 1e-2);
        let upper = back
            .bones
            .iter()
            .position(|b| b.name == "upperarm_l")
            .unwrap();
        let arm = deform.iter().find(|b| b.name == "arm_stretch.l").unwrap();
        assert!((world_pos[upper] - arm.head * 100.0).length() < 1e-2);
        // The bone's world Y axis points along head -> tail.
        let y = world_rot[upper]
            .to_mat4()
            .mul_vec3(Vec3::new(0.0, 1.0, 0.0));
        assert!((y - (arm.tail - arm.head).normalized()).length() < 1e-3);
    }

    #[test]
    fn root_plain_children_conjugated_on_disk() {
        let q = Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), 0.5);
        let bones = vec![
            PskBone {
                name: "a".into(),
                parent: 0,
                position: Vec3::new(0.0, 0.0, 0.0),
                rotation: q,
                length: 1.0,
            },
            PskBone {
                name: "b".into(),
                parent: 0,
                position: Vec3::new(0.0, 1.0, 0.0),
                rotation: q,
                length: 1.0,
            },
        ];
        let psk = Psk {
            bones,
            ..Psk::default()
        };
        let bytes = write_psk(&psk).unwrap();
        let skel = read_chunks(&bytes)
            .unwrap()
            .into_iter()
            .find(|c| c.id == "REFSKELT")
            .unwrap();
        let z_of = |bone: usize| {
            let at = skel.offset + bone * 120 + 64 + 12 + 8;
            f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        assert!(z_of(0) > 0.0, "root stored plain");
        assert!(z_of(1) < 0.0, "child stored conjugated");
    }

    #[test]
    fn psa_roundtrip_frame_major() {
        let rig = presets::human("hero");
        let psk = psk_from_rig(&rig, &export_profiles::unreal_psk(), 100.0, None).unwrap();
        let mut walk = rest_sequence(&psk.bones, "walk", 3, 30.0);
        walk.frames[1][2].rotation = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), 0.3);
        let idle = rest_sequence(&psk.bones, "idle", 2, 24.0);
        let psa = Psa {
            bones: psk.bones.clone(),
            sequences: vec![walk.clone(), idle],
        };
        let bytes = write_psa(&psa).unwrap();
        let back = read_psa(&bytes).unwrap();
        assert_eq!(back.sequences.len(), 2);
        assert_eq!(back.sequences[0].frames.len(), 3);
        assert_eq!(back.sequences[1].frames.len(), 2);
        assert_eq!(back.sequences[1].fps, 24.0);
        assert!(close(
            back.sequences[0].frames[1][2].rotation,
            walk.frames[1][2].rotation
        ));
        let info = describe(&bytes).unwrap();
        assert_eq!(info.get("kind").and_then(Json::as_str), Some("psa"));
        assert!(write_psa(&Psa {
            bones: psk.bones.clone(),
            sequences: vec![PsaSequence {
                frames: vec![vec![]],
                ..walk
            }],
        })
        .is_err());
    }

    #[test]
    fn mesh_export_and_validation_errors() {
        let rig = presets::human("hero");
        let mesh = PskMeshInput {
            positions: vec![
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.1, 0.0, 1.0),
                Vec3::new(0.0, 0.1, 1.0),
            ],
            triangles: vec![[0, 1, 2]],
            uvs: None,
            weights: vec![vec![("root.x".into(), 1.0)]; 3],
            material: "skin".into(),
        };
        let psk = psk_from_rig(&rig, &export_profiles::unreal_psk(), 100.0, Some(&mesh)).unwrap();
        assert_eq!(psk.points.len(), 3);
        assert_eq!(psk.weights.len(), 3);
        assert_eq!(psk.faces[0].wedges, [0, 2, 1]);
        let back = read_psk(&write_psk(&psk).unwrap()).unwrap();
        assert_eq!(back.materials, vec!["skin".to_string()]);
        let bad = PskMeshInput {
            weights: vec![vec![("ghost".into(), 1.0)]; 3],
            ..mesh
        };
        assert!(psk_from_rig(&rig, &export_profiles::unreal_psk(), 100.0, Some(&bad)).is_err());
        assert!(read_psk(b"garbage").is_err());
        assert!(read_psk(&[0u8; 31]).is_err());
        let mut long = psk.clone();
        long.bones[0].name = "x".repeat(64);
        assert!(write_psk(&long).is_err());
    }
}
