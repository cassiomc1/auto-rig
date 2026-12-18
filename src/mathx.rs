// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Small vector/matrix/quaternion helpers and bone-roll math.
//!
//! Conventions: character faces -Y, up is +Z, `.l` = +X, `.r` = -X.
//! Bone local +Y runs head -> tail (SPEC section 2.11).

use std::ops::{Add, Mul, Neg, Sub};

pub const MIN_BONE_LENGTH: f32 = 1e-4;
pub const FORWARD: Vec3 = Vec3::new(0.0, -1.0, 0.0);
pub const UP: Vec3 = Vec3::new(0.0, 0.0, 1.0);

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Vec3 { x, y, z }
    }
    pub fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }
    pub fn normalized(self) -> Vec3 {
        let len = self.length();
        if len < MIN_BONE_LENGTH {
            Vec3::new(0.0, 0.0, 0.0)
        } else {
            self * (1.0 / len)
        }
    }
    pub fn lerp(self, o: Vec3, t: f32) -> Vec3 {
        self + (o - self) * t
    }
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
    pub fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
    pub fn angle(self, other: Vec3) -> f32 {
        let dot = self.dot(other);
        let len_product = self.length() * other.length();
        if len_product < MIN_BONE_LENGTH {
            return 0.0;
        }
        (dot / len_product).clamp(-1.0, 1.0).acos()
    }
}

/// Parse a finite `[x, y, z]`.
pub fn parse_vec3(v: &crate::json::Json, label: &str) -> Result<Vec3, String> {
    let a = v
        .as_arr()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("{label} must be an array of 3 numbers"))?;
    let mut out = [0.0f32; 3];
    for (i, x) in a.iter().enumerate() {
        let n = x
            .as_f64()
            .ok_or_else(|| format!("{label}[{i}] must be a number"))?;
        out[i] = n as f32;
        if !out[i].is_finite() {
            return Err(format!(
                "{label}[{i}] must be finite and representable as f32"
            ));
        }
    }
    Ok(Vec3::new(out[0], out[1], out[2]))
}

impl Add for Vec3 {
    type Output = Vec3;
    fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for Vec3 {
    type Output = Vec3;
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f32> for Vec3 {
    type Output = Vec3;
    fn mul(self, s: f32) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Neg for Vec3 {
    type Output = Vec3;
    fn neg(self) -> Vec3 {
        Vec3::new(-self.x, -self.y, -self.z)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Quat {
    pub const IDENTITY: Quat = Quat {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };
    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Quat {
        let a = axis.normalized();
        let half = angle * 0.5;
        let s = half.sin();
        Quat {
            x: a.x * s,
            y: a.y * s,
            z: a.z * s,
            w: half.cos(),
        }
    }
    #[allow(
        clippy::should_implement_trait,
        reason = "Explicit method keeps quaternion multiplication distinct from scalar/elementwise ops"
    )]
    pub fn mul(self, o: Quat) -> Quat {
        Quat {
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
        }
    }
    pub fn conjugate(self) -> Quat {
        Quat {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }
    pub fn normalized(self) -> Quat {
        let len = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if len < 1e-8 {
            Quat::IDENTITY
        } else {
            Quat {
                x: self.x / len,
                y: self.y / len,
                z: self.z / len,
                w: self.w / len,
            }
        }
    }
    /// Quaternion rotating +Y onto the given (unit) direction, shortest arc.
    pub fn align_y(direction: Vec3) -> Quat {
        let y = Vec3::new(0.0, 1.0, 0.0);
        let d = direction.normalized();
        let dot = y.dot(d).clamp(-1.0, 1.0);
        if dot > 0.9999 {
            return Quat::IDENTITY;
        }
        if dot < -0.9999 {
            return Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), std::f32::consts::PI);
        }
        let axis = y.cross(d).normalized();
        let angle = dot.acos();
        Quat::from_axis_angle(axis, angle)
    }
    /// Twist angle (radians about local +Y) of the swing-twist decomposition.
    pub fn y_twist_angle(self) -> f32 {
        let q = self.normalized();
        let (y, w) = if q.w < 0.0 { (-q.y, -q.w) } else { (q.y, q.w) };
        2.0 * y.atan2(w)
    }
    pub fn slerp(self, o: Quat, t: f32) -> Quat {
        let t = t.clamp(0.0, 1.0);
        let mut b = o;
        let mut dot = self.x * b.x + self.y * b.y + self.z * b.z + self.w * b.w;
        if dot < 0.0 {
            b = Quat {
                x: -b.x,
                y: -b.y,
                z: -b.z,
                w: -b.w,
            };
            dot = -dot;
        }
        if dot > 0.9995 {
            return Quat {
                x: self.x + (b.x - self.x) * t,
                y: self.y + (b.y - self.y) * t,
                z: self.z + (b.z - self.z) * t,
                w: self.w + (b.w - self.w) * t,
            }
            .normalized();
        }
        let theta = dot.clamp(-1.0, 1.0).acos();
        let sin_theta = theta.sin();
        if sin_theta.abs() < 1e-6 {
            return self;
        }
        let a = ((1.0 - t) * theta).sin() / sin_theta;
        let bcoef = (t * theta).sin() / sin_theta;
        Quat {
            x: self.x * a + b.x * bcoef,
            y: self.y * a + b.y * bcoef,
            z: self.z * a + b.z * bcoef,
            w: self.w * a + b.w * bcoef,
        }
    }
    pub fn to_mat4(self) -> Mat4 {
        let q = self.normalized();
        let (x, y, z, w) = (q.x, q.y, q.z, q.w);
        Mat4::from_rows([
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
                0.0,
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
                0.0,
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
                0.0,
            ],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }
    pub fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }
}

/// Row-major 4x4 matrix: `m[row * 4 + col]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat4 {
    pub m: [f32; 16],
}

impl Mat4 {
    pub const IDENTITY: Mat4 = Mat4 {
        m: [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ],
    };
    pub fn from_rows(rows: [[f32; 4]; 4]) -> Mat4 {
        let mut m = [0.0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                m[r * 4 + c] = rows[r][c];
            }
        }
        Mat4 { m }
    }
    pub fn translation(p: Vec3) -> Mat4 {
        Mat4::from_rows([
            [1.0, 0.0, 0.0, p.x],
            [0.0, 1.0, 0.0, p.y],
            [0.0, 0.0, 1.0, p.z],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }
    #[allow(
        clippy::should_implement_trait,
        reason = "Explicit method keeps matrix multiplication distinct from mul_point/mul_vec3"
    )]
    pub fn mul(self, o: Mat4) -> Mat4 {
        let mut out = [0.0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += self.m[r * 4 + k] * o.m[k * 4 + c];
                }
                out[r * 4 + c] = sum;
            }
        }
        Mat4 { m: out }
    }
    pub fn mul_point(self, p: Vec3) -> Vec3 {
        let v = [
            self.m[0] * p.x + self.m[1] * p.y + self.m[2] * p.z + self.m[3],
            self.m[4] * p.x + self.m[5] * p.y + self.m[6] * p.z + self.m[7],
            self.m[8] * p.x + self.m[9] * p.y + self.m[10] * p.z + self.m[11],
        ];
        let w = self.m[12] * p.x + self.m[13] * p.y + self.m[14] * p.z + self.m[15];
        if w.abs() > 1e-8 && (w - 1.0).abs() > 1e-8 {
            Vec3::new(v[0] / w, v[1] / w, v[2] / w)
        } else {
            Vec3::new(v[0], v[1], v[2])
        }
    }
    pub fn mul_vec3(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0] * v.x + self.m[1] * v.y + self.m[2] * v.z,
            self.m[4] * v.x + self.m[5] * v.y + self.m[6] * v.z,
            self.m[8] * v.x + self.m[9] * v.y + self.m[10] * v.z,
        )
    }
    pub fn transposed(self) -> Mat4 {
        let mut out = [0.0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                out[r * 4 + c] = self.m[c * 4 + r];
            }
        }
        Mat4 { m: out }
    }
    /// General 4x4 inverse (Gauss-Jordan with partial pivoting).
    /// Returns identity for (near-)singular matrices.
    #[allow(
        clippy::needless_range_loop,
        reason = "Gauss-Jordan 4x4 elimination indexes rows and pivot columns directly"
    )]
    pub fn inverse(self) -> Mat4 {
        let mut a = [[0.0f32; 8]; 4];
        for r in 0..4 {
            for c in 0..4 {
                a[r][c] = self.m[r * 4 + c];
            }
            a[r][4 + r] = 1.0;
        }
        for col in 0..4 {
            // Pivot selection.
            let mut pivot = col;
            let mut best = a[col][col].abs();
            for r in (col + 1)..4 {
                if a[r][col].abs() > best {
                    best = a[r][col].abs();
                    pivot = r;
                }
            }
            if best < 1e-12 {
                return Mat4::IDENTITY;
            }
            if pivot != col {
                a.swap(col, pivot);
            }
            let div = a[col][col];
            for c in 0..8 {
                a[col][c] /= div;
            }
            for r in 0..4 {
                if r == col {
                    continue;
                }
                let factor = a[r][col];
                if factor.abs() < 1e-12 {
                    continue;
                }
                for c in 0..8 {
                    let v = a[col][c] * factor;
                    a[r][c] -= v;
                }
            }
        }
        let mut out = [0.0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                out[r * 4 + c] = a[r][4 + c];
            }
        }
        Mat4 { m: out }
    }
    pub fn det(self) -> f32 {
        // Determinant via LU-style expansion on first row (4x4, small).
        let m = &self.m;
        let minor3 = |rows: [usize; 3], cols: [usize; 3], mat: &[f32; 16]| -> f32 {
            let a = mat[rows[0] * 4 + cols[0]];
            let b = mat[rows[0] * 4 + cols[1]];
            let c = mat[rows[0] * 4 + cols[2]];
            let d = mat[rows[1] * 4 + cols[0]];
            let e = mat[rows[1] * 4 + cols[1]];
            let f = mat[rows[1] * 4 + cols[2]];
            let g = mat[rows[2] * 4 + cols[0]];
            let h = mat[rows[2] * 4 + cols[1]];
            let i = mat[rows[2] * 4 + cols[2]];
            a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
        };
        m[0] * minor3([1, 2, 3], [1, 2, 3], m) - m[1] * minor3([1, 2, 3], [0, 2, 3], m)
            + m[2] * minor3([1, 2, 3], [0, 1, 3], m)
            - m[3] * minor3([1, 2, 3], [0, 1, 2], m)
    }
    pub fn to_column_major_array(self) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                out[c * 4 + r] = self.m[r * 4 + c];
            }
        }
        out
    }
}

pub fn bone_direction(head: Vec3, tail: Vec3) -> Result<Vec3, String> {
    let d = tail - head;
    if d.length() < MIN_BONE_LENGTH {
        return Err("bone has (near-)zero length".to_string());
    }
    Ok(d.normalized())
}

/// Orthonormal frame (columns x, y, z) with Y along the bone and Z as close
/// as possible to `preferred`.
pub fn bone_frame(head: Vec3, tail: Vec3, preferred: Vec3) -> (Vec3, Vec3, Vec3) {
    let y = bone_direction(head, tail).unwrap_or(Vec3::new(0.0, 1.0, 0.0));
    let mut pref = preferred;
    if y.dot(pref).abs() > 0.999 {
        pref = Vec3::new(1.0, 0.0, 0.0);
    }
    let mut x = pref.cross(y);
    if x.length() < MIN_BONE_LENGTH {
        x = Vec3::new(1.0, 0.0, 0.0);
    }
    x = x.normalized();
    let z = x.cross(y).normalized();
    (x, y, z)
}

pub fn frame_to_quat(x: Vec3, y: Vec3, z: Vec3) -> Quat {
    // Matrix with columns x,y,z (row-major storage) -> quaternion.
    let m = Mat4::from_rows([
        [x.x, y.x, z.x, 0.0],
        [x.y, y.y, z.y, 0.0],
        [x.z, y.z, z.z, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    mat4_to_quat(&m)
}

pub fn mat4_to_quat(m: &Mat4) -> Quat {
    let (m00, m01, m02) = (m.m[0], m.m[1], m.m[2]);
    let (m10, m11, m12) = (m.m[4], m.m[5], m.m[6]);
    let (m20, m21, m22) = (m.m[8], m.m[9], m.m[10]);
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        Quat {
            w: 0.25 * s,
            x: (m21 - m12) / s,
            y: (m02 - m20) / s,
            z: (m10 - m01) / s,
        }
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        Quat {
            w: (m21 - m12) / s,
            x: 0.25 * s,
            y: (m01 + m10) / s,
            z: (m02 + m20) / s,
        }
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        Quat {
            w: (m02 - m20) / s,
            x: (m01 + m10) / s,
            y: 0.25 * s,
            z: (m12 + m21) / s,
        }
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        Quat {
            w: (m10 - m01) / s,
            x: (m02 + m20) / s,
            y: (m12 + m21) / s,
            z: 0.25 * s,
        }
    };
    q.normalized()
}

/// Roll (radians about bone Y) aligning the bone frame to `preferred`.
pub fn roll_from_direction(head: Vec3, tail: Vec3, preferred: Vec3) -> f32 {
    let (x, y, z) = bone_frame(head, tail, preferred);
    let frame_q = frame_to_quat(x, y, z);
    let align = Quat::align_y(y);
    align.conjugate().mul(frame_q).y_twist_angle()
}

/// Roll aligning bone Z to the bend-plane normal of a joint chain, falling
/// back to `preferred` for straight chains.
pub fn roll_from_plane(head: Vec3, middle: Vec3, tail: Vec3, preferred: Vec3) -> f32 {
    let a = middle - head;
    let b = tail - middle;
    if a.length() < MIN_BONE_LENGTH || b.length() < MIN_BONE_LENGTH {
        return roll_from_direction(head, tail, preferred);
    }
    let normal = a.cross(b);
    if normal.length() < MIN_BONE_LENGTH {
        return roll_from_direction(head, tail, preferred);
    }
    roll_from_direction(head, tail, normal.normalized())
}

/// World rest matrix of a bone: translation at head, rotation from the bone
/// frame twisted by `roll` about local Y.
pub fn bone_world_matrix(head: Vec3, tail: Vec3, roll: f32) -> Mat4 {
    let (x, y, z) = bone_frame(head, tail, FORWARD);
    let frame_q = frame_to_quat(x, y, z);
    let twist = Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), roll);
    let rot = frame_q.mul(twist);
    Mat4::translation(head).mul(rot.to_mat4())
}

pub fn mirror_point(p: Vec3) -> Vec3 {
    Vec3::new(-p.x, p.y, p.z)
}

pub fn mirror_matrix(m: Mat4) -> Mat4 {
    let flip = Mat4::from_rows([
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    flip.mul(m).mul(flip)
}

pub fn closest_point_on_line(point: Vec3, head: Vec3, tail: Vec3) -> Vec3 {
    let dir = tail - head;
    let len_sq = dir.length_squared();
    if len_sq < MIN_BONE_LENGTH {
        return head;
    }
    let t = ((point - head).dot(dir) / len_sq).clamp(0.0, 1.0);
    head + dir * t
}

pub fn plane_normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let n = (b - a).cross(c - b);
    if n.length() < MIN_BONE_LENGTH {
        UP
    } else {
        n.normalized()
    }
}

pub fn inward_offset(surface_point: Vec3, inward_direction: Vec3, half_thickness: f32) -> Vec3 {
    if inward_direction.length() < MIN_BONE_LENGTH {
        surface_point
    } else {
        surface_point + inward_direction.normalized() * half_thickness
    }
}

pub fn angle_between(a: Vec3, b: Vec3) -> f32 {
    if a.length() < MIN_BONE_LENGTH || b.length() < MIN_BONE_LENGTH {
        return 0.0;
    }
    a.normalized().dot(b.normalized()).clamp(-1.0, 1.0).acos()
}

/// Blend between two matrices element-wise (from Auto-Rig Pro maths_geo.py).
pub fn matrix_blend(m1: &Mat4, m2: &Mat4, factor: f32) -> Mat4 {
    let t = factor.clamp(0.0, 1.0);
    let mut out = [0.0f32; 16];
    for i in 0..16 {
        out[i] = m1.m[i] + t * (m2.m[i] - m1.m[i]);
    }
    Mat4 { m: out }
}

/// Damped track: minimal rotation to point Y-axis toward target (from Auto-Rig Pro).
/// Returns rotation matrix preserving translation from `matrix`.
pub fn damped_track(matrix: &Mat4, target: Vec3, fac: f32) -> Mat4 {
    let curr_pos = Vec3::new(matrix.m[3], matrix.m[7], matrix.m[11]);
    let current_y = Vec3::new(matrix.m[1], matrix.m[5], matrix.m[9]).normalized();
    let desired_y = (target - curr_pos).normalized();

    let dot = current_y.dot(desired_y).clamp(-1.0, 1.0);

    let result = if dot > 0.999999 {
        *matrix
    } else if dot < -0.999999 {
        let up = Vec3::new(matrix.m[0], matrix.m[4], matrix.m[8]).normalized();
        let right = up.cross(desired_y).normalized();
        let new_up = desired_y.cross(right).normalized();
        Mat4::from_rows([
            [new_up.x, desired_y.x, right.x, curr_pos.x],
            [new_up.y, desired_y.y, right.y, curr_pos.y],
            [new_up.z, desired_y.z, right.z, curr_pos.z],
            [0.0, 0.0, 0.0, 1.0],
        ])
    } else {
        let axis = current_y.cross(desired_y).normalized();
        let angle = dot.acos();
        let rotation = Quat::from_axis_angle(axis, angle).to_mat4();
        let rotated = rotation.mul(*matrix);
        Mat4::from_rows([
            [rotated.m[0], rotated.m[1], rotated.m[2], curr_pos.x],
            [rotated.m[4], rotated.m[5], rotated.m[6], curr_pos.y],
            [rotated.m[8], rotated.m[9], rotated.m[10], curr_pos.z],
            [0.0, 0.0, 0.0, 1.0],
        ])
    };

    if (fac - 1.0).abs() < 1e-6 {
        result
    } else {
        matrix_blend(matrix, &result, fac)
    }
}

/// LookAt with up vector: creates rotation matrix pointing Y toward target (from Auto-Rig Pro).
pub fn lookat_up(eye: Vec3, target: Vec3, up_axis: Vec3) -> Mat4 {
    let forward = (target - eye).normalized();
    let up = up_axis.normalized();
    let right = up.cross(forward).normalized();
    let new_up = forward.cross(right).normalized();

    Mat4::from_rows([
        [new_up.x, forward.x, right.x, eye.x],
        [new_up.y, forward.y, right.y, eye.y],
        [new_up.z, forward.z, right.z, eye.z],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

/// Signed angle between two vectors given a normal (from Auto-Rig Pro maths_geo.py).
pub fn signed_angle(u: Vec3, v: Vec3, normal: Vec3) -> f32 {
    let n = normal.normalized();
    let u_n = u.normalized();
    let v_n = v.normalized();

    let angle = u_n.dot(v_n).clamp(-1.0, 1.0).acos();
    let cross = u_n.cross(v_n);

    if cross.length() < 1e-6 {
        if u_n.dot(v_n) > 0.0 {
            0.0
        } else {
            let arbitrary = if u_n.z.abs() < 0.9 {
                u_n.cross(Vec3::new(0.0, 0.0, 1.0)).normalized()
            } else {
                u_n.cross(Vec3::new(1.0, 0.0, 0.0)).normalized()
            };
            if arbitrary.dot(n) < 0.0 {
                -angle
            } else {
                angle
            }
        }
    } else if cross.angle(n) < 1.0 {
        -angle
    } else {
        angle
    }
}

/// Convert vector + roll to 3x3 rotation matrix (from Auto-Rig Pro maths_geo.py).
/// Returns 4x4 matrix with 3x3 rotation in upper-left.
pub fn vec_roll_to_mat3(vec: Vec3, roll: f32) -> Mat4 {
    let nor = vec.normalized();
    let target = Vec3::new(0.0, 0.1, 0.0);
    let axis = target.cross(nor);

    let b_matrix = if axis.length_squared() > 1e-10 {
        let axis_n = axis.normalized();
        let theta = target.dot(nor).clamp(-1.0, 1.0).acos();
        Quat::from_axis_angle(axis_n, theta).to_mat4()
    } else {
        let updown = if target.dot(nor) > 0.0 { 1.0 } else { -1.0 };
        Mat4::from_rows([
            [updown, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    };

    let r_matrix = Quat::from_axis_angle(nor, roll).to_mat4();
    r_matrix.mul(b_matrix)
}

/// Extract roll angle from a rotation matrix given the Y-axis direction (from Auto-Rig Pro).
pub fn mat3_to_vec_roll(mat: &Mat4) -> f32 {
    let vec = Vec3::new(mat.m[1], mat.m[5], mat.m[9]);
    let vecmat = vec_roll_to_mat3(vec, 0.0);
    let vecmat_inv = vecmat.inverse();
    let rollmat = vecmat_inv.mul(*mat);
    rollmat.m[2].atan2(rollmat.m[10])
}

/// Project point onto plane (from Auto-Rig Pro maths_geo.py).
pub fn project_point_onto_plane(q: Vec3, p: Vec3, n: Vec3) -> Vec3 {
    let n_n = n.normalized();
    let dist = (q - p).dot(n_n);
    q - n_n * dist
}

/// Get pole angle for IK chain (from Auto-Rig Pro maths_geo.py).
pub fn get_pole_angle(head: Vec3, tail: Vec3, _ik_target: Vec3, pole_location: Vec3) -> f32 {
    let pole_normal = (tail - head).cross(pole_location - head);
    let projected_pole_axis = pole_normal.cross(tail - head);
    let x_axis = Vec3::new(1.0, 0.0, 0.0);
    signed_angle(x_axis, projected_pole_axis, tail - head)
}

/// Smooth interpolation using cosine (from Auto-Rig Pro maths_geo.py).
pub fn smooth_interpolate(value: f32, linear: f32, repeat: i32) -> f32 {
    let mut value_smooth = value;
    let base_value = value;

    for _ in 0..repeat {
        value_smooth = ((value_smooth * std::f32::consts::PI + std::f32::consts::PI).cos() + 1.0) / 2.0;
    }

    let result = value_smooth * (1.0 - linear) + base_value * linear;

    if linear >= 0.0 {
        result
    } else {
        let smooth_x6 = smooth_interpolate(base_value, 0.0, 4);
        let fac = linear.abs();
        result * (1.0 - fac) + smooth_x6 * fac
    }
}

/// Round interpolation using cosine (from Auto-Rig Pro maths_geo.py).
pub fn round_interpolate(value: f32, linear: f32, repeat: i32) -> f32 {
    let mut v = value.abs();
    let base_value = v;

    for _ in 0..repeat {
        let smooth1 = (v / 2.0 * std::f32::consts::PI + std::f32::consts::PI).cos() + 1.0;
        let smooth2 = (smooth1 / 2.0 * std::f32::consts::PI + std::f32::consts::PI).cos() + 1.0;
        v = (smooth1 + smooth2) * 0.5;
    }

    let result = v * (1.0 - linear) + base_value * linear;

    if linear >= 0.0 {
        result
    } else {
        let smooth_x6 = round_interpolate(base_value, 0.0, 4);
        let fac = linear.abs();
        result * (1.0 - fac) + smooth_x6 * fac
    }
}

/// Get closest point between two skew lines (from Auto-Rig Pro maths_geo.py).
/// Returns (point_on_line1, point_on_line2, distance).
pub fn get_closest_point_between_lines(
    p1: Vec3,
    d1: Vec3,
    p2: Vec3,
    d2: Vec3,
    tol: f32,
) -> Option<(Vec3, Vec3, f32)> {
    let w0 = p2 - p1;
    let a = d1.dot(d1);
    let b = d1.dot(d2);
    let c = d2.dot(d2);
    let e = w0.dot(d1);
    let f = w0.dot(d2);
    let denom = a * c - b * b;

    if denom.abs() < tol {
        return None;
    }

    let s = (b * f - c * e) / denom;
    let t = (a * f - b * e) / denom;

    let closest1 = p1 + d1 * s;
    let closest2 = p2 + d2 * t;
    let distance = (closest2 - closest1).length();

    Some((closest1, closest2, distance))
}

/// Get intersection of line and plane (from Auto-Rig Pro maths_geo.py).
/// Line: p + t*dir, Plane: point on plane + normal.
pub fn get_line_plane_intersection(
    line_point: Vec3,
    line_dir: Vec3,
    plane_point: Vec3,
    plane_normal: Vec3,
) -> Option<Vec3> {
    let n = plane_normal.normalized();
    let denom = line_dir.dot(n);

    if denom.abs() < 1e-8 {
        return None;
    }

    let t = (plane_point - line_point).dot(n) / denom;
    Some(line_point + line_dir * t)
}

/// Project point onto line and return the factor (from Auto-Rig Pro maths_geo.py).
/// Returns (factor_from_a, factor_from_b) where negative means outside the segment.
pub fn get_point_projection_onto_line_factor(a: Vec3, b: Vec3, p: Vec3) -> (f32, f32) {
    ((p - a).dot(b - a), (p - b).dot(b - a))
}

/// Project point onto line segment (from Auto-Rig Pro maths_geo.py).
pub fn project_point_onto_line(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ap = p - a;
    let ab = b - a;
    let ab_len_sq = ab.dot(ab);
    if ab_len_sq < MIN_BONE_LENGTH {
        return a;
    }
    a + ab * (ap.dot(ab) / ab_len_sq)
}

/// Project vector onto another vector (from Auto-Rig Pro maths_geo.py).
pub fn project_vector_onto_vector(a: Vec3, b: Vec3) -> Vec3 {
    let b_len_sq = b.dot(b);
    if b_len_sq < MIN_BONE_LENGTH {
        return Vec3::new(0.0, 0.0, 0.0);
    }
    let temp = a.dot(b) / b_len_sq;
    b * temp
}

/// Catmull-Rom spline interpolation (from Auto-Rig Pro maths_geo.py).
/// Returns points along the spline from p1 to p2.
pub fn catmull_rom_spline(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, num_points: usize) -> Vec<Vec3> {
    let mut result = Vec::with_capacity(num_points);
    let n = num_points.max(2);

    for i in 0..n {
        let t = i as f32 / (n - 1) as f32;
        let t2 = t * t;
        let t3 = t2 * t;

        let f0 = -0.5 * t3 + t2 - 0.5 * t;
        let f1 = 1.5 * t3 - 2.5 * t2 + 1.0;
        let f2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t;
        let f3 = 0.5 * t3 - 0.5 * t2;

        let point = Vec3::new(
            p0.x * f0 + p1.x * f1 + p2.x * f2 + p3.x * f3,
            p0.y * f0 + p1.y * f1 + p2.y * f2 + p3.y * f3,
            p0.z * f0 + p1.z * f1 + p2.z * f2 + p3.z * f3,
        );
        result.push(point);
    }

    result
}

/// Generate Catmull-Rom curve through a series of points (from Auto-Rig Pro maths_geo.py).
pub fn generate_catrom_curve(points: &[Vec3], num_points: usize, closed: bool) -> Vec<Vec3> {
    let n = points.len();
    if n < 2 {
        return points.to_vec();
    }

    let mut curve = Vec::new();

    for i in 0..n {
        let p0 = if i == 0 {
            if closed { points[n - 1] } else { points[0] }
        } else {
            points[i - 1]
        };
        let p1 = points[i];
        let p2 = if closed {
            points[(i + 1) % n]
        } else if i >= n - 1 {
            points[i]
        } else {
            points[i + 1]
        };
        let p3 = if closed {
            points[(i + 2) % n]
        } else if i >= n - 2 {
            points[i]
        } else {
            points[i + 2]
        };

        let segment = catmull_rom_spline(p0, p1, p2, p3, num_points);
        curve.extend(segment);
    }

    if !curve.is_empty() {
        curve.pop();
    }

    curve
}

/// Rotate point around axis by angle (from Auto-Rig Pro maths_geo.py).
pub fn rotate_point(point: Vec3, axis: Vec3, origin: Vec3, angle: f32) -> Vec3 {
    let axis_n = axis.normalized();
    let q = Quat::from_axis_angle(axis_n, angle);
    let relative = point - origin;
    let rotated = q.to_mat4().mul_vec3(relative);
    rotated + origin
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec3_ops() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(4.0, 5.0, 6.0);
        assert_eq!(a.dot(b), 32.0);
        assert_eq!(a.cross(b), Vec3::new(-3.0, 6.0, -3.0));
        assert!((a.length() - 14f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn mat4_inverse_roundtrip() {
        let m = Mat4::translation(Vec3::new(1.0, 2.0, 3.0))
            .mul(Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), 0.5).to_mat4());
        let id = m.mul(m.inverse());
        for r in 0..4 {
            for c in 0..4 {
                let expect = if r == c { 1.0 } else { 0.0 };
                assert!((id.m[r * 4 + c] - expect).abs() < 1e-4, "r{r}c{c}");
            }
        }
        assert!(m.det() > 0.99 && m.det() < 1.01);
    }

    #[test]
    fn roll_is_finite_and_deterministic() {
        let r1 = roll_from_plane(
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.3, 0.0, 0.5),
            Vec3::new(0.35, 0.0, 0.1),
            FORWARD,
        );
        let r2 = roll_from_plane(
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.3, 0.0, 0.5),
            Vec3::new(0.35, 0.0, 0.1),
            FORWARD,
        );
        assert!(r1.is_finite());
        assert_eq!(r1, r2);
    }

    #[test]
    fn mirror_point_flips_x() {
        assert_eq!(
            mirror_point(Vec3::new(2.0, 3.0, 4.0)),
            Vec3::new(-2.0, 3.0, 4.0)
        );
    }

    #[test]
    fn matrix_blend_midpoint() {
        let m1 = Mat4::IDENTITY;
        let m2 = Mat4::translation(Vec3::new(2.0, 0.0, 0.0));
        let blended = matrix_blend(&m1, &m2, 0.5);
        assert!((blended.m[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn signed_angle_perpendicular() {
        let u = Vec3::new(1.0, 0.0, 0.0);
        let v = Vec3::new(0.0, 1.0, 0.0);
        let n = Vec3::new(0.0, 0.0, 1.0);
        let angle = signed_angle(u, v, n);
        assert!((angle.abs() - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
    }

    #[test]
    fn project_point_onto_plane_basic() {
        let q = Vec3::new(1.0, 2.0, 3.0);
        let p = Vec3::new(0.0, 0.0, 0.0);
        let n = Vec3::new(0.0, 0.0, 1.0);
        let projected = project_point_onto_plane(q, p, n);
        assert!((projected.z).abs() < 1e-6);
        assert!((projected.x - 1.0).abs() < 1e-6);
        assert!((projected.y - 2.0).abs() < 1e-6);
    }

    #[test]
    fn closest_point_between_parallel_lines() {
        let p1 = Vec3::new(0.0, 0.0, 0.0);
        let d1 = Vec3::new(1.0, 0.0, 0.0);
        let p2 = Vec3::new(0.0, 1.0, 0.0);
        let d2 = Vec3::new(1.0, 0.0, 0.0);
        let result = get_closest_point_between_lines(p1, d1, p2, d2, 1e-8);
        assert!(result.is_none());
    }

    #[test]
    fn line_plane_intersection_basic() {
        let line_point = Vec3::new(0.0, 0.0, -1.0);
        let line_dir = Vec3::new(0.0, 0.0, 1.0);
        let plane_point = Vec3::new(0.0, 0.0, 0.0);
        let plane_normal = Vec3::new(0.0, 0.0, 1.0);
        let intersection = get_line_plane_intersection(line_point, line_dir, plane_point, plane_normal);
        assert!(intersection.is_some());
        let p = intersection.unwrap();
        assert!(p.z.abs() < 1e-6);
    }

    #[test]
    fn catmull_rom_spline_endpoints() {
        let p0 = Vec3::new(0.0, 0.0, 0.0);
        let p1 = Vec3::new(1.0, 0.0, 0.0);
        let p2 = Vec3::new(2.0, 1.0, 0.0);
        let p3 = Vec3::new(3.0, 0.0, 0.0);
        let points = catmull_rom_spline(p0, p1, p2, p3, 10);
        assert_eq!(points.len(), 10);
        assert!((points[0].x - 1.0).abs() < 0.1);
    }
}
