//! Analytic geometry and linear algebra primitives.
//!
//! Everything the renderer needs from mathematics lives here: vectors in R^2,
//! R^3 and homogeneous R^4, and 4x4 matrices acting as affine/projective maps.
//! These are the objects of the pipeline; the rest of the program just composes
//! them.

use std::ops::{Add, Mul, Sub};

#[derive(Clone, Copy, Debug, Default)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Vec2 {
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

impl Vec3 {
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Euclidean inner product <a,b> = a.x b.x + a.y b.y + a.z b.z.
    pub fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    /// Vector (cross) product. The result is orthogonal to both operands and
    /// its length equals the area of the parallelogram they span; this is what
    /// we use to build surface normals.
    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    /// Euclidean norm sqrt(<v,v>).
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    /// Returns v / |v| (the unit vector). Guards against the zero vector.
    pub fn normalized(self) -> Vec3 {
        let l = self.length();
        if l > 1e-12 {
            Vec3::new(self.x / l, self.y / l, self.z / l)
        } else {
            self
        }
    }

    pub fn scale(self, s: f32) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }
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

impl Vec4 {
    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Embeds an affine point of R^3 into projective space as (x,y,z,1).
    pub fn from_point(p: Vec3) -> Self {
        Self::new(p.x, p.y, p.z, 1.0)
    }

    /// Perspective divide: maps a homogeneous point (x,y,z,w) back to the affine
    /// chart by dividing through by w. This single division is what turns a
    /// linear map in R^4 into the non-linear perspective projection in R^3.
    pub fn perspective_divide(self) -> Vec3 {
        Vec3::new(self.x / self.w, self.y / self.w, self.z / self.w)
    }
}

/// A 4x4 matrix stored row-major: `m[row][col]`.
#[derive(Clone, Copy, Debug)]
pub struct Mat4 {
    pub m: [[f32; 4]; 4],
}

impl Mat4 {
    pub fn zero() -> Self {
        Mat4 { m: [[0.0; 4]; 4] }
    }

    pub fn identity() -> Self {
        let mut r = Mat4::zero();
        for i in 0..4 {
            r.m[i][i] = 1.0;
        }
        r
    }

    /// Matrix * column-vector. This is the action y = M x of the linear map M
    /// on a homogeneous vector x.
    pub fn mul_vec(&self, v: Vec4) -> Vec4 {
        let c = [v.x, v.y, v.z, v.w];
        let mut o = [0.0f32; 4];
        for r in 0..4 {
            o[r] = self.m[r][0] * c[0]
                + self.m[r][1] * c[1]
                + self.m[r][2] * c[2]
                + self.m[r][3] * c[3];
        }
        Vec4::new(o[0], o[1], o[2], o[3])
    }

    pub fn translation(t: Vec3) -> Self {
        let mut r = Mat4::identity();
        r.m[0][3] = t.x;
        r.m[1][3] = t.y;
        r.m[2][3] = t.z;
        r
    }

    pub fn scale_uniform(s: f32) -> Self {
        let mut r = Mat4::identity();
        r.m[0][0] = s;
        r.m[1][1] = s;
        r.m[2][2] = s;
        r
    }

    /// Rotation about the x-axis by `a` radians (right-handed).
    pub fn rotation_x(a: f32) -> Self {
        let (s, c) = a.sin_cos();
        let mut r = Mat4::identity();
        r.m[1][1] = c;
        r.m[1][2] = -s;
        r.m[2][1] = s;
        r.m[2][2] = c;
        r
    }

    /// Rotation about the y-axis by `a` radians (right-handed).
    pub fn rotation_y(a: f32) -> Self {
        let (s, c) = a.sin_cos();
        let mut r = Mat4::identity();
        r.m[0][0] = c;
        r.m[0][2] = s;
        r.m[2][0] = -s;
        r.m[2][2] = c;
        r
    }

    /// Camera / "look-at" matrix. Builds an orthonormal basis (right, up,
    /// forward) at `eye` and expresses world points in that frame. This is a
    /// change of basis (rigid motion of R^3): the inverse of the camera's pose.
    pub fn look_at(eye: Vec3, center: Vec3, up: Vec3) -> Self {
        let z = (eye - center).normalized(); // points from scene toward camera
        let x = up.cross(z).normalized(); // right
        let y = z.cross(x); // true up (already unit)
        let mut r = Mat4::identity();
        r.m[0][0] = x.x;
        r.m[0][1] = x.y;
        r.m[0][2] = x.z;
        r.m[1][0] = y.x;
        r.m[1][1] = y.y;
        r.m[1][2] = y.z;
        r.m[2][0] = z.x;
        r.m[2][1] = z.y;
        r.m[2][2] = z.z;
        r.m[0][3] = -x.dot(eye);
        r.m[1][3] = -y.dot(eye);
        r.m[2][3] = -z.dot(eye);
        r
    }

    /// Symmetric orthographic projection (used for the directional-light shadow
    /// pass). Maps the box [-r,r] x [-r,r] x [near,far] (in view space) onto the
    /// clip cube. Unlike perspective it preserves parallelism: w stays 1, so
    /// there is no foreshortening — appropriate for a far-away directional light.
    pub fn orthographic(r: f32, near: f32, far: f32) -> Self {
        let mut m = Mat4::identity();
        m.m[0][0] = 1.0 / r;
        m.m[1][1] = 1.0 / r;
        m.m[2][2] = -2.0 / (far - near);
        m.m[2][3] = -(far + near) / (far - near);
        m
    }

    /// Perspective projection matrix mapping a view-space frustum to the clip
    /// cube. After multiplication the w-component holds -z_eye, so the later
    /// perspective divide produces foreshortening proportional to depth.
    pub fn perspective(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Self {
        let f = 1.0 / (fov_y_rad * 0.5).tan();
        let mut r = Mat4::zero();
        r.m[0][0] = f / aspect;
        r.m[1][1] = f;
        r.m[2][2] = (far + near) / (near - far);
        r.m[2][3] = (2.0 * far * near) / (near - far);
        r.m[3][2] = -1.0;
        r
    }

    /// Transforms a direction (e.g. a normal) by the upper-left 3x3 block only,
    /// ignoring translation. Valid for rotations and uniform scales, which is
    /// all we apply to the model.
    pub fn transform_dir(&self, d: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0][0] * d.x + self.m[0][1] * d.y + self.m[0][2] * d.z,
            self.m[1][0] * d.x + self.m[1][1] * d.y + self.m[1][2] * d.z,
            self.m[2][0] * d.x + self.m[2][1] * d.y + self.m[2][2] * d.z,
        )
    }
}

impl Mul for Mat4 {
    type Output = Mat4;
    /// Matrix product (composition of the two linear maps).
    fn mul(self, o: Mat4) -> Mat4 {
        let mut r = Mat4::zero();
        for i in 0..4 {
            for j in 0..4 {
                let mut s = 0.0;
                for k in 0..4 {
                    s += self.m[i][k] * o.m[k][j];
                }
                r.m[i][j] = s;
            }
        }
        r
    }
}
