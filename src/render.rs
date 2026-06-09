//! The rendering pipeline — the heart of the project.
//!
//! Every routine here is built solely on `Framebuffer::set_pixel` / `set_pixel_z`.
//! No OS or library drawing is used. The stages mirror the tinyrenderer guide
//! and are individually switchable through the `flags` array (see `pipeline`):
//!   0. points                    — just the projected vertices
//!   1. wireframe                 — Bresenham lines
//!   2. filled triangles          — barycentric rasterization, NO depth test
//!   3. z-buffer                   — hidden-surface removal
//!   4. texture                    — perspective-correct uv lookup
//!   5. lighting                   — Lambert diffuse + ambient
//!   6. normal mapping             — tangent- or object-space normal perturbation
//!   7. specular                   — Phong highlight
//!   8. shadow mapping             — second depth pass from the light
//!   9. SSAO                       — screen-space ambient occlusion post-process

use crate::framebuffer::{pack_rgb, Framebuffer};
use crate::geometry::{Mat4, Vec2, Vec3, Vec4};
use crate::model::{Model, Texture};
use crate::pipeline::{self, N};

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
    screen: Vec3,    // x,y in pixels, z in NDC depth
    inv_w: f32,      // 1 / clip.w, for perspective-correct interpolation
    world_n: Vec3,   // world-space shading normal
    world_p: Vec3,   // world-space position (for specular & shadows)
    uv: Vec2,
}

/// Depth-only image rendered from the light's point of view. A fragment is in
/// shadow if something nearer the light already occupies its light-space pixel.
struct ShadowMap {
    width: i32,
    height: i32,
    depth: Vec<f32>,
    light_vp: Mat4, // world -> light clip
}

/// All per-triangle constants the fragment stage needs.
struct Frag<'a> {
    flags: &'a [bool; N],
    diffuse: Option<&'a Texture>,
    spec_map: Option<&'a Texture>,
    nm_tangent: Option<&'a Texture>,
    nm_global: Option<&'a Texture>,
    kd: Vec3,
    ks: f32,
    shininess: f32,
    tangent: Vec3,      // world-space face tangent (for tangent normal maps)
    flat_intensity: f32, // flat per-face shade used before lighting is enabled
    light_dir: Vec3,    // world space, points toward the light
    eye: Vec3,          // world-space camera position
    model_m: Mat4,
    shadow: Option<&'a ShadowMap>,
}

const AMBIENT: f32 = 0.2;

// ---------------------------------------------------------------------------
// Stages 2-8: triangle rasterization with optional shading features.
// ---------------------------------------------------------------------------

fn raster_triangle(v: [VsOut; 3], f: &Frag, fb: &mut Framebuffer) {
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

    let use_z = f.flags[pipeline::ZBUFFER];
    let use_tex = f.flags[pipeline::TEXTURE];
    let use_light = f.flags[pipeline::LIGHTING];
    let use_nm = f.flags[pipeline::NORMALMAP];
    let use_spec = f.flags[pipeline::SPECULAR];
    let use_shadow = f.flags[pipeline::SHADOW];

    let a = Vec2::new(v[0].screen.x, v[0].screen.y);
    let b = Vec2::new(v[1].screen.x, v[1].screen.y);
    let c = Vec2::new(v[2].screen.x, v[2].screen.y);

    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let bc = barycentric(a, b, c, x as f32 + 0.5, y as f32 + 0.5);
            if bc.x < 0.0 || bc.y < 0.0 || bc.z < 0.0 {
                continue; // outside the triangle
            }

            // Depth is linear in NDC z across screen space; interpolate directly.
            let z = bc.x * v[0].screen.z + bc.y * v[1].screen.z + bc.z * v[2].screen.z;

            // Perspective-correct interpolation: weight each attribute by 1/w,
            // interpolate, then divide by the interpolated 1/w. This keeps
            // textures from "swimming" on slanted surfaces.
            let w = bc.x * v[0].inv_w + bc.y * v[1].inv_w + bc.z * v[2].inv_w;
            if w.abs() < 1e-12 {
                continue;
            }
            let inv = 1.0 / w;
            let lerp = |g: fn(&VsOut) -> f32| -> f32 {
                (bc.x * g(&v[0]) * v[0].inv_w
                    + bc.y * g(&v[1]) * v[1].inv_w
                    + bc.z * g(&v[2]) * v[2].inv_w)
                    * inv
            };

            let uv = Vec2::new(lerp(|o| o.uv.x), lerp(|o| o.uv.y));
            let world_p = Vec3::new(lerp(|o| o.world_p.x), lerp(|o| o.world_p.y), lerp(|o| o.world_p.z));
            let mut n = Vec3::new(
                lerp(|o| o.world_n.x),
                lerp(|o| o.world_n.y),
                lerp(|o| o.world_n.z),
            )
            .normalized();

            // --- Stage 6: normal mapping -----------------------------------
            if use_nm {
                if let Some(tex) = f.nm_tangent {
                    // Build the surface's Darboux frame and rotate the sampled
                    // tangent-space normal into world space.
                    let t = (f.tangent - n.scale(n.dot(f.tangent))).normalized();
                    let bts = n.cross(t);
                    let tn = tex.sample_normal(uv.x, uv.y);
                    n = (t.scale(tn.x) + bts.scale(tn.y) + n.scale(tn.z)).normalized();
                } else if let Some(tex) = f.nm_global {
                    // Object-space normal: decode then carry into world space.
                    let on = tex.sample_normal(uv.x, uv.y);
                    n = f.model_m.transform_dir(on).normalized();
                }
            }

            // --- Base albedo (Stage 4) -------------------------------------
            let base = match (use_tex, f.diffuse) {
                (true, Some(tex)) => tex.sample(uv.x, uv.y),
                _ => f.kd,
            };

            // --- Intensity --------------------------------------------------
            let intensity_rgb = if use_light {
                // Stage 8: shadow factor multiplies only the direct terms.
                let lit = if use_shadow {
                    if let Some(sm) = f.shadow {
                        if in_shadow(world_p, sm) {
                            0.0
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    }
                } else {
                    1.0
                };

                let ndl = n.dot(f.light_dir);
                let diff = ndl.abs(); // two-sided Lambert (robust to winding)
                let mut inten = AMBIENT + (1.0 - AMBIENT) * diff * lit;

                // Stage 7: Phong specular highlight.
                if use_spec {
                    // Reflect the light about the normal: r = 2 n (n·l) − l.
                    let r = (n.scale(2.0 * ndl) - f.light_dir).normalized();
                    let view = (f.eye - world_p).normalized();
                    let s = r.dot(view).max(0.0).powf(f.shininess);
                    let ksamp = match f.spec_map {
                        Some(t) => t.sample(uv.x, uv.y).x,
                        None => 1.0,
                    };
                    inten += f.ks * ksamp * s * lit;
                }
                inten
            } else if !use_tex {
                // Pre-texture stages: flat per-face shade so geometry is visible.
                f.flat_intensity
            } else {
                1.0 // textured but unlit: show the texture as-is
            };

            let color = pack_rgb(
                base.x * intensity_rgb,
                base.y * intensity_rgb,
                base.z * intensity_rgb,
            );

            if use_z {
                fb.set_pixel_z(x, y, z, color);
            } else {
                fb.set_pixel(x, y, color); // Stage 2: no hidden-surface removal
            }
        }
    }
}

/// Test a world-space point against the shadow map: project it into light clip
/// space and compare its depth with the nearest surface the light could see.
fn in_shadow(world_p: Vec3, sm: &ShadowMap) -> bool {
    let clip = sm.light_vp.mul_vec(Vec4::from_point(world_p));
    if clip.w.abs() < 1e-8 {
        return false;
    }
    let ndc = clip.perspective_divide();
    let sx = ((ndc.x + 1.0) * 0.5 * sm.width as f32) as i32;
    let sy = ((1.0 - ndc.y) * 0.5 * sm.height as f32) as i32;
    if sx < 0 || sy < 0 || sx >= sm.width || sy >= sm.height {
        return false;
    }
    let stored = sm.depth[(sy * sm.width + sx) as usize];
    // Slope-independent constant bias to fight self-shadowing acne.
    let bias = 0.003;
    ndc.z - bias > stored
}

// ---------------------------------------------------------------------------
// Shadow pass: depth-only rasterization from the light.
// ---------------------------------------------------------------------------

fn render_shadow_map(model: &Model, model_m: Mat4, light_dir: Vec3) -> ShadowMap {
    let res = 1024;
    let mut depth = vec![f32::INFINITY; (res * res) as usize];

    // Place an orthographic "camera" at the light, looking at the origin (the
    // model has been fit to a unit sphere there). Parallel projection matches a
    // distant directional light: no foreshortening.
    let eye = light_dir.scale(2.0);
    let up = if light_dir.x.abs() < 0.99 {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let light_view = Mat4::look_at(eye, Vec3::new(0.0, 0.0, 0.0), up);
    let light_proj = Mat4::orthographic(1.6, 0.1, 4.0);
    let light_vp = light_proj * light_view;
    let light_mvp = light_vp * model_m;

    for face in &model.faces {
        let mut p = [Vec3::default(); 3];
        let mut ok = true;
        for i in 0..3 {
            let pos = model.positions[face.corners[i].v];
            let clip = light_mvp.mul_vec(Vec4::from_point(pos));
            if clip.w.abs() < 1e-8 {
                ok = false;
                break;
            }
            let ndc = clip.perspective_divide();
            p[i] = Vec3::new(
                (ndc.x + 1.0) * 0.5 * res as f32,
                (1.0 - ndc.y) * 0.5 * res as f32,
                ndc.z,
            );
        }
        if !ok {
            continue;
        }

        let a = Vec2::new(p[0].x, p[0].y);
        let b = Vec2::new(p[1].x, p[1].y);
        let c = Vec2::new(p[2].x, p[2].y);
        let min_x = p.iter().map(|q| q.x).fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
        let max_x = p.iter().map(|q| q.x).fold(f32::NEG_INFINITY, f32::max).ceil().min(res as f32 - 1.0) as i32;
        let min_y = p.iter().map(|q| q.y).fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
        let max_y = p.iter().map(|q| q.y).fold(f32::NEG_INFINITY, f32::max).ceil().min(res as f32 - 1.0) as i32;
        if min_x > max_x || min_y > max_y {
            continue;
        }
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let bc = barycentric(a, b, c, x as f32 + 0.5, y as f32 + 0.5);
                if bc.x < 0.0 || bc.y < 0.0 || bc.z < 0.0 {
                    continue;
                }
                let z = bc.x * p[0].z + bc.y * p[1].z + bc.z * p[2].z;
                let idx = (y * res + x) as usize;
                if z < depth[idx] {
                    depth[idx] = z;
                }
            }
        }
    }

    ShadowMap {
        width: res,
        height: res,
        depth,
        light_vp,
    }
}

// ---------------------------------------------------------------------------
// Stage 9: SSAO post-process.
// ---------------------------------------------------------------------------

/// Screen-space ambient occlusion. For each pixel we sample a ring of nearby
/// depth-buffer values; a neighbour that sits noticeably closer to the camera
/// is treated as a local occluder. The fraction of occluding samples estimates
/// how much of the hemisphere above the surface is blocked, and we darken the
/// pixel accordingly. It is a screen-space approximation of the ambient
/// occlusion integral over the upper hemisphere.
fn apply_ssao(fb: &mut Framebuffer) {
    let w = fb.width;
    let h = fb.height;
    let depth = fb.depth.clone();
    let src = fb.color.clone();

    // Sample offsets (two rings) in pixels.
    let offsets: [(i32, i32); 8] = [
        (6, 0), (-6, 0), (0, 6), (0, -6),
        (9, 9), (9, -9), (-9, 9), (-9, -9),
    ];
    let strength = 0.8;
    let falloff = 0.02; // NDC-z difference at which occlusion saturates

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let dc = depth[idx];
            if !dc.is_finite() {
                continue; // background
            }
            let mut occ = 0.0f32;
            let mut count = 0.0f32;
            for (ox, oy) in offsets {
                let nx = x + ox;
                let ny = y + oy;
                if nx < 0 || ny < 0 || nx >= w || ny >= h {
                    continue;
                }
                let dn = depth[(ny * w + nx) as usize];
                count += 1.0;
                if dn.is_finite() && dn < dc {
                    // Neighbour is closer => potential occluder.
                    occ += ((dc - dn) / falloff).clamp(0.0, 1.0);
                }
            }
            if count == 0.0 {
                continue;
            }
            let ao = 1.0 - strength * (occ / count);
            // Modulate the existing color by the occlusion factor.
            let p = src[idx];
            let r = ((p >> 16) & 0xFF) as f32 * ao;
            let g = ((p >> 8) & 0xFF) as f32 * ao;
            let b = (p & 0xFF) as f32 * ao;
            fb.color[idx] = (((r as u32) & 0xFF) << 16) | (((g as u32) & 0xFF) << 8) | ((b as u32) & 0xFF);
        }
    }
}

// ---------------------------------------------------------------------------
// Top-level frame assembly.
// ---------------------------------------------------------------------------

/// Render the whole model into `fb`, obeying the pipeline `flags`. This composes
/// the model/view/projection matrices from the camera, optionally renders a
/// shadow map, projects every triangle, rasterizes it, and optionally applies
/// SSAO.
pub fn render(model: &Model, cam: &Camera, flags: &[bool; N], fb: &mut Framebuffer) {
    fb.clear(0x202428); // dark gray background

    // Highest enabled stage along the main chain decides the draw primitive.
    let max_main = (0..=pipeline::LIGHTING).rev().find(|&i| flags[i]);
    let max_main = match max_main {
        Some(m) => m,
        None => return, // nothing selected
    };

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

    // --- Optional shadow pass ---
    let shadow = if flags[pipeline::SHADOW] && max_main >= pipeline::TRIANGLES {
        Some(render_shadow_map(model, model_m, light_dir))
    } else {
        None
    };

    let line_color = 0x00FF66;

    for face in &model.faces {
        // Geometric (face) normal as a fallback and for flat shading.
        let p0 = model.positions[face.corners[0].v];
        let p1 = model.positions[face.corners[1].v];
        let p2 = model.positions[face.corners[2].v];
        let geo_n = (p1 - p0).cross(p2 - p0);

        let mut vs = [VsOut {
            screen: Vec3::default(),
            inv_w: 0.0,
            world_n: Vec3::new(0.0, 0.0, 1.0),
            world_p: Vec3::default(),
            uv: Vec2::default(),
        }; 3];

        let mut clipped = false;
        for i in 0..3 {
            let corner = face.corners[i];
            let pos = model.positions[corner.v];
            let clip = mvp.mul_vec(Vec4::from_point(pos));
            if clip.w <= 1e-5 {
                clipped = true; // crosses behind the camera; simple near reject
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
            let world_p = mul_point(&model_m, pos);
            let uv = match corner.vt {
                Some(idx) => model.uvs[idx],
                None => Vec2::default(),
            };

            vs[i] = VsOut {
                screen,
                inv_w: 1.0 / clip.w,
                world_n,
                world_p,
                uv,
            };
        }
        if clipped {
            continue;
        }

        match max_main {
            pipeline::POINTS => {
                for o in &vs {
                    fb.set_pixel(o.screen.x as i32, o.screen.y as i32, line_color);
                }
            }
            pipeline::WIREFRAME => {
                let p: Vec<(i32, i32)> = vs
                    .iter()
                    .map(|o| (o.screen.x as i32, o.screen.y as i32))
                    .collect();
                line(p[0].0, p[0].1, p[1].0, p[1].1, line_color, fb);
                line(p[1].0, p[1].1, p[2].0, p[2].1, line_color, fb);
                line(p[2].0, p[2].1, p[0].0, p[0].1, line_color, fb);
            }
            _ => {
                let material = &model.materials[face.material];

                // Flat per-face shade (used before lighting is switched on).
                let world_geo_n = model_m.transform_dir(geo_n).normalized();
                let flat_intensity = AMBIENT + (1.0 - AMBIENT) * world_geo_n.dot(light_dir).abs();

                // World-space face tangent for tangent-space normal maps.
                let tangent = face_tangent(&vs);

                let frag = Frag {
                    flags,
                    diffuse: material.diffuse.as_deref(),
                    spec_map: material.specular.as_deref(),
                    nm_tangent: material.normal_tangent.as_deref(),
                    nm_global: material.normal_global.as_deref(),
                    kd: material.kd,
                    ks: material.ks,
                    shininess: material.shininess,
                    tangent,
                    flat_intensity,
                    light_dir,
                    eye,
                    model_m,
                    shadow: shadow.as_ref(),
                };
                raster_triangle(vs, &frag, fb);
            }
        }
    }

    // --- Stage 9: SSAO post-process (needs the populated depth buffer) ---
    if flags[pipeline::SSAO] && flags[pipeline::ZBUFFER] {
        apply_ssao(fb);
    }
}

/// Transform an affine point by a 4x4 matrix (homogeneous w=1) and return the
/// affine result. Unlike `transform_dir` this includes translation.
fn mul_point(m: &Mat4, p: Vec3) -> Vec3 {
    let v = m.mul_vec(Vec4::from_point(p));
    Vec3::new(v.x, v.y, v.z)
}

/// World-space tangent of a triangle, solving the 2x2 system that relates the
/// edge vectors to their uv differences:  T = (e1 dv2 − e2 dv1) / det.
fn face_tangent(vs: &[VsOut; 3]) -> Vec3 {
    let e1 = vs[1].world_p - vs[0].world_p;
    let e2 = vs[2].world_p - vs[0].world_p;
    let du1 = vs[1].uv.x - vs[0].uv.x;
    let dv1 = vs[1].uv.y - vs[0].uv.y;
    let du2 = vs[2].uv.x - vs[0].uv.x;
    let dv2 = vs[2].uv.y - vs[0].uv.y;
    let det = du1 * dv2 - du2 * dv1;
    if det.abs() < 1e-8 {
        // Degenerate uv mapping: fall back to an arbitrary tangent.
        return Vec3::new(1.0, 0.0, 0.0);
    }
    let f = 1.0 / det;
    (e1.scale(dv2) - e2.scale(dv1)).scale(f)
}
