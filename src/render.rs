//! The rendering pipeline — the heart of the project.
//!
//! Every routine here is built solely on `Framebuffer::set_pixel` / `set_pixel_z`.
//! No OS or library drawing is used. The stages mirror the tinyrenderer guide:
//!   1. line drawing (Bresenham)                     — wireframe mode
//!   2. vertex transform  (model -> view -> clip)    — matrix algebra
//!   3. perspective divide + viewport                — projective geometry
//!   4. triangle rasterization via barycentric coords
//!   5. z-buffer hidden-surface removal
//!   6. perspective-correct interpolation of uv & normals
//!   7. Lambertian shading + texture lookup

use crate::framebuffer::{pack_rgb, Framebuffer};
use crate::geometry::{Mat4, Vec2, Vec3, Vec4};
use crate::model::Model;

/// User-controlled view parameters fed in from the window/input layer.
#[derive(Clone, Copy)]
pub struct Camera {
    pub yaw: f32,   // rotation about world Y (radians)
    pub pitch: f32, // rotation about world X (radians)
    pub pan_x: f32, // screen-plane translation
    pub pan_y: f32,
    pub zoom: f32, // >1 closer, <1 farther
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            yaw: 0.0,
            pitch: 0.0,
            pan_x: 0.0,
            pan_y: 0.0,
            zoom: 1.0,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum DrawMode {
    Wireframe,
    Shaded,
}

// ---------------------------------------------------------------------------
// Stage 1: Bresenham line drawing (integer-only DDA).
// ---------------------------------------------------------------------------

/// Draw the segment [a,b] using Bresenham's algorithm: it walks one pixel along
/// the major axis at a time and uses an integer error accumulator to decide when
/// to step along the minor axis, so no floating point or division is needed.
pub fn line(mut x0: i32, mut y0: i32, x1: i32, y1: i32, rgb: u32, fb: &mut Framebuffer) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        fb.set_pixel(x0, y0, rgb);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

// ---------------------------------------------------------------------------
// Barycentric coordinates.
// ---------------------------------------------------------------------------

/// Barycentric coordinates of point (px,py) w.r.t. screen triangle (a,b,c).
///
/// We solve, in homogeneous form, for weights (1-u-v, v, u) such that the point
/// equals a*(1-u-v) + b*v + c*u. The two coordinate equations are encoded as
/// vectors and a single cross product yields the solution up to scale. If the
/// triangle is degenerate (zero area) the z-component vanishes and we return a
/// point flagged as outside.
#[inline]
fn barycentric(a: Vec2, b: Vec2, c: Vec2, px: f32, py: f32) -> Vec3 {
    let vx = Vec3::new(c.x - a.x, b.x - a.x, a.x - px);
    let vy = Vec3::new(c.y - a.y, b.y - a.y, a.y - py);
    let u = vx.cross(vy);
    if u.z.abs() < 1e-6 {
        return Vec3::new(-1.0, 1.0, 1.0); // degenerate -> treat as outside
    }
    Vec3::new(1.0 - (u.x + u.y) / u.z, u.y / u.z, u.x / u.z)
}

// ---------------------------------------------------------------------------
// Per-vertex data carried through the pipeline.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct VsOut {
    screen: Vec3, // x,y in pixels, z in NDC depth
    inv_w: f32,   // 1 / clip.w, for perspective-correct interpolation
    world_n: Vec3,
    uv: Vec2,
}

/// Rasterize one triangle with z-buffering, perspective-correct texture/normal
/// interpolation and Lambertian shading.
fn raster_triangle(
    v: [VsOut; 3],
    diffuse: Option<&crate::model::Texture>,
    kd: Vec3,
    light_dir: Vec3,
    fb: &mut Framebuffer,
) {
    // Screen-space bounding box, clamped to the framebuffer.
    let sx = [v[0].screen.x, v[1].screen.x, v[2].screen.x];
    let sy = [v[0].screen.y, v[1].screen.y, v[2].screen.y];
    let min_x = sx.iter().cloned().fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
    let max_x = sx
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(fb.width as f32 - 1.0) as i32;
    let min_y = sy.iter().cloned().fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
    let max_y = sy
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(fb.height as f32 - 1.0) as i32;
    if min_x > max_x || min_y > max_y {
        return;
    }

    let a = Vec2::new(v[0].screen.x, v[0].screen.y);
    let b = Vec2::new(v[1].screen.x, v[1].screen.y);
    let c = Vec2::new(v[2].screen.x, v[2].screen.y);

    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let bc = barycentric(a, b, c, x as f32 + 0.5, y as f32 + 0.5);
            if bc.x < 0.0 || bc.y < 0.0 || bc.z < 0.0 {
                continue; // outside the triangle
            }

            // Depth is linear in screen space in NDC z; interpolate directly.
            let z = bc.x * v[0].screen.z + bc.y * v[1].screen.z + bc.z * v[2].screen.z;

            // Perspective-correct interpolation: weight each attribute by 1/w,
            // interpolate, then divide by the interpolated 1/w. This is what
            // keeps textures from "swimming" on slanted surfaces.
            let w = bc.x * v[0].inv_w + bc.y * v[1].inv_w + bc.z * v[2].inv_w;
            if w.abs() < 1e-12 {
                continue;
            }
            let inv = 1.0 / w;
            let uv = Vec2::new(
                (bc.x * v[0].uv.x * v[0].inv_w
                    + bc.y * v[1].uv.x * v[1].inv_w
                    + bc.z * v[2].uv.x * v[2].inv_w)
                    * inv,
                (bc.x * v[0].uv.y * v[0].inv_w
                    + bc.y * v[1].uv.y * v[1].inv_w
                    + bc.z * v[2].uv.y * v[2].inv_w)
                    * inv,
            );
            let n = Vec3::new(
                (bc.x * v[0].world_n.x * v[0].inv_w
                    + bc.y * v[1].world_n.x * v[1].inv_w
                    + bc.z * v[2].world_n.x * v[2].inv_w)
                    * inv,
                (bc.x * v[0].world_n.y * v[0].inv_w
                    + bc.y * v[1].world_n.y * v[1].inv_w
                    + bc.z * v[2].world_n.y * v[2].inv_w)
                    * inv,
                (bc.x * v[0].world_n.z * v[0].inv_w
                    + bc.y * v[1].world_n.z * v[1].inv_w
                    + bc.z * v[2].world_n.z * v[2].inv_w)
                    * inv,
            )
            .normalized();

            // Base color: texture sample if present, else the material's Kd.
            let base = match diffuse {
                Some(tex) => tex.sample(uv.x, uv.y),
                None => kd,
            };

            // Lambert's cosine law, made two-sided (|cos|) so that back-facing
            // triangles that survive the z-test are still shaded sensibly, plus
            // a small ambient term so nothing is pure black.
            let diff = n.dot(light_dir).abs();
            let intensity = 0.15 + 0.85 * diff;

            fb.set_pixel_z(
                x,
                y,
                z,
                pack_rgb(base.x * intensity, base.y * intensity, base.z * intensity),
            );
        }
    }
}

/// Render the whole model into `fb`. This composes the model/view/projection
/// matrices from the camera state, projects every triangle, and rasterizes it.
pub fn render(model: &Model, cam: &Camera, mode: DrawMode, fb: &mut Framebuffer) {
    fb.clear(0x202428); // dark gray background

    let w = fb.width as f32;
    let h = fb.height as f32;
    let aspect = w / h.max(1.0);

    // --- Model matrix: center, fit to a unit sphere, then user rotation/pan ---
    let fit = 1.0 / model.radius;
    let center_to_origin = Mat4::translation(model.center.scale(-1.0));
    let model_m = Mat4::translation(Vec3::new(cam.pan_x, cam.pan_y, 0.0))
        * Mat4::rotation_x(cam.pitch)
        * Mat4::rotation_y(cam.yaw)
        * Mat4::scale_uniform(fit)
        * center_to_origin;

    // --- View matrix: camera backs away from the origin; zoom moves it in ---
    let dist = 3.0 / cam.zoom;
    let eye = Vec3::new(0.0, 0.0, dist);
    let view = Mat4::look_at(eye, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));

    // --- Projection ---
    let proj = Mat4::perspective(45.0_f32.to_radians(), aspect, 0.1, 100.0);

    let mvp = proj * view * model_m;

    // Light fixed in world space, coming from the upper-front.
    let light_dir = Vec3::new(0.4, 0.5, 1.0).normalized();

    for face in &model.faces {
        // Transform the three corners into clip space.
        let mut vs = [VsOut {
            screen: Vec3::default(),
            inv_w: 0.0,
            world_n: Vec3::new(0.0, 0.0, 1.0),
            uv: Vec2::default(),
        }; 3];

        let mut clipped = false;
        // Compute a geometric normal as a fallback when the OBJ has none.
        let p0 = model.positions[face.corners[0].v];
        let p1 = model.positions[face.corners[1].v];
        let p2 = model.positions[face.corners[2].v];
        let geo_n = (p1 - p0).cross(p2 - p0);

        for i in 0..3 {
            let corner = face.corners[i];
            let pos = model.positions[corner.v];
            let clip = mvp.mul_vec(Vec4::from_point(pos));

            // Reject triangles crossing behind the camera (simple near reject).
            if clip.w <= 1e-5 {
                clipped = true;
                break;
            }
            let ndc = clip.perspective_divide();
            let screen = Vec3::new(
                (ndc.x + 1.0) * 0.5 * w,
                (1.0 - ndc.y) * 0.5 * h, // flip Y: NDC up vs. raster down
                ndc.z,
            );

            let n = match corner.vn {
                Some(idx) => model.normals[idx],
                None => geo_n,
            };
            let world_n = model_m.transform_dir(n).normalized();

            let uv = match corner.vt {
                Some(idx) => model.uvs[idx],
                None => Vec2::default(),
            };

            vs[i] = VsOut {
                screen,
                inv_w: 1.0 / clip.w,
                world_n,
                uv,
            };
        }
        if clipped {
            continue;
        }

        match mode {
            DrawMode::Wireframe => {
                let p: Vec<(i32, i32)> = vs
                    .iter()
                    .map(|o| (o.screen.x as i32, o.screen.y as i32))
                    .collect();
                line(p[0].0, p[0].1, p[1].0, p[1].1, 0x00FF66, fb);
                line(p[1].0, p[1].1, p[2].0, p[2].1, 0x00FF66, fb);
                line(p[2].0, p[2].1, p[0].0, p[0].1, 0x00FF66, fb);
            }
            DrawMode::Shaded => {
                let material = &model.materials[face.material];
                let diffuse = material
                    .diffuse
                    .as_ref()
                    .or(model.fallback_diffuse.as_ref());
                raster_triangle(vs, diffuse, material.kd, light_dir, fb);
            }
        }
    }
}
