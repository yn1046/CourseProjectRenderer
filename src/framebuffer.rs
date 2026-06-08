//! The raster target.
//!
//! This is the *only* place that "touches the screen": a flat array of pixels
//! plus a parallel depth (z) buffer. The single primitive `set_pixel` is the
//! one drawing operation we permit ourselves — analogous to the guide writing
//! one texel into a TGA. Lines, triangles, shading and texturing are all built
//! on top of it. The finished color buffer is later handed to the OS verbatim
//! for display (a memory copy, not drawing).

pub struct Framebuffer {
    pub width: i32,
    pub height: i32,
    /// 0x00RRGGBB per pixel. In little-endian memory the bytes are B,G,R,0,
    /// which is exactly the layout a 32-bit Windows DIB expects.
    pub color: Vec<u32>,
    /// Depth per pixel in NDC z (-1 near .. +1 far). Smaller = closer.
    pub depth: Vec<f32>,
}

impl Framebuffer {
    pub fn new(width: i32, height: i32) -> Self {
        let n = (width.max(1) * height.max(1)) as usize;
        Self {
            width: width.max(1),
            height: height.max(1),
            color: vec![0; n],
            depth: vec![f32::INFINITY; n],
        }
    }

    pub fn resize(&mut self, width: i32, height: i32) {
        self.width = width.max(1);
        self.height = height.max(1);
        let n = (self.width * self.height) as usize;
        self.color = vec![0; n];
        self.depth = vec![f32::INFINITY; n];
    }

    pub fn clear(&mut self, rgb: u32) {
        for c in self.color.iter_mut() {
            *c = rgb;
        }
        for d in self.depth.iter_mut() {
            *d = f32::INFINITY;
        }
    }

    /// THE primitive. Plot one colored point. Bounds-checked; out-of-range
    /// writes are silently ignored (clipping at the pixel level).
    #[inline]
    pub fn set_pixel(&mut self, x: i32, y: i32, rgb: u32) {
        if x < 0 || y < 0 || x >= self.width || y >= self.height {
            return;
        }
        let idx = (y * self.width + x) as usize;
        self.color[idx] = rgb;
    }

    /// Depth-tested plot used by the triangle rasterizer: writes the point only
    /// if it is nearer than whatever already occupies that pixel.
    #[inline]
    pub fn set_pixel_z(&mut self, x: i32, y: i32, z: f32, rgb: u32) {
        if x < 0 || y < 0 || x >= self.width || y >= self.height {
            return;
        }
        let idx = (y * self.width + x) as usize;
        if z < self.depth[idx] {
            self.depth[idx] = z;
            self.color[idx] = rgb;
        }
    }
}

/// Pack 0..1 linear floats into a 0x00RRGGBB pixel, clamping to [0,1].
#[inline]
pub fn pack_rgb(r: f32, g: f32, b: f32) -> u32 {
    let q = |v: f32| -> u32 { (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32 };
    (q(r) << 16) | (q(g) << 8) | q(b)
}
