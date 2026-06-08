//! Wavefront .obj / .mtl loading.
//!
//! An .obj file is just lists of numbers: vertex positions (`v`), texture
//! coordinates (`vt`), normals (`vn`) and faces (`f`) that index into those
//! lists. The .mtl file maps material names to colors and texture image paths.
//! This module turns those text files into the geometric data the pipeline
//! consumes. No rendering happens here.

use crate::geometry::{Vec2, Vec3};
use std::path::{Path, PathBuf};

/// One corner of a triangle: indices into the position / uv / normal arrays.
#[derive(Clone, Copy)]
pub struct Corner {
    pub v: usize,
    pub vt: Option<usize>,
    pub vn: Option<usize>,
}

pub struct Face {
    pub corners: [Corner; 3],
    pub material: usize, // index into Model::materials
}

pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<Vec3>, // linear-ish 0..1 RGB
}

impl Texture {
    /// Nearest-neighbour sample with the standard OBJ convention that v=0 is the
    /// bottom of the image while image rows count from the top.
    pub fn sample(&self, u: f32, v: f32) -> Vec3 {
        let uu = u.fract();
        let vv = v.fract();
        let u = if uu < 0.0 { uu + 1.0 } else { uu };
        let v = if vv < 0.0 { vv + 1.0 } else { vv };
        let x = ((u * self.width as f32) as i32).clamp(0, self.width as i32 - 1);
        let y = (((1.0 - v) * self.height as f32) as i32).clamp(0, self.height as i32 - 1);
        self.pixels[(y as u32 * self.width + x as u32) as usize]
    }
}

pub struct Material {
    pub name: String,
    pub kd: Vec3, // diffuse color, used when no texture is present
    pub diffuse: Option<Texture>,
}

impl Material {
    fn default_named(name: &str) -> Self {
        Material {
            name: name.to_string(),
            kd: Vec3::new(0.8, 0.8, 0.8),
            diffuse: None,
        }
    }
}

pub struct Model {
    pub positions: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub normals: Vec<Vec3>,
    pub faces: Vec<Face>,
    pub materials: Vec<Material>,
    /// Texture used for any material that has no diffuse map of its own. Many
    /// models (e.g. the tinyrenderer heads) ship no .mtl at all and instead
    /// rely on the naming convention `<objname>_diffuse.tga`; this captures it.
    pub fallback_diffuse: Option<Texture>,
    /// Geometric center of the bounding box (for framing the view).
    pub center: Vec3,
    /// Half-diagonal of the bounding box (a radius used to fit the model).
    pub radius: f32,
}

impl Model {
    pub fn load(obj_path: &Path) -> Result<Model, String> {
        // Read as raw bytes and decode lossily: some exporters (e.g. 3ds Max)
        // emit comments in non-UTF-8 encodings, which would otherwise abort the
        // load. Only the ASCII keywords and numbers matter to us.
        let bytes = std::fs::read(obj_path)
            .map_err(|e| format!("cannot read {}: {e}", obj_path.display()))?;
        let text = String::from_utf8_lossy(&bytes);
        let dir = obj_path.parent().unwrap_or_else(|| Path::new("."));

        let mut positions: Vec<Vec3> = Vec::new();
        let mut uvs: Vec<Vec2> = Vec::new();
        let mut normals: Vec<Vec3> = Vec::new();
        let mut faces: Vec<Face> = Vec::new();
        let mut materials: Vec<Material> = Vec::new();

        // Always have a fallback material at index 0.
        materials.push(Material::default_named("__default"));
        let mut current_material = 0usize;

        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut it = line.split_whitespace();
            let tag = it.next().unwrap_or("");
            match tag {
                "v" => {
                    let p = parse3(&mut it);
                    positions.push(Vec3::new(p[0], p[1], p[2]));
                }
                "vt" => {
                    let t = parse3(&mut it);
                    uvs.push(Vec2::new(t[0], t[1]));
                }
                "vn" => {
                    let n = parse3(&mut it);
                    normals.push(Vec3::new(n[0], n[1], n[2]));
                }
                "f" => {
                    // Collect every corner, then fan-triangulate the polygon.
                    let mut poly: Vec<Corner> = Vec::new();
                    for tok in it {
                        if let Some(c) =
                            parse_corner(tok, positions.len(), uvs.len(), normals.len())
                        {
                            poly.push(c);
                        }
                    }
                    for k in 1..poly.len().saturating_sub(1) {
                        faces.push(Face {
                            corners: [poly[0], poly[k], poly[k + 1]],
                            material: current_material,
                        });
                    }
                }
                "mtllib" => {
                    let name = line[tag.len()..].trim();
                    let mtl_path = dir.join(name);
                    load_mtl(&mtl_path, dir, &mut materials);
                }
                "usemtl" => {
                    let name = line[tag.len()..].trim();
                    current_material = materials
                        .iter()
                        .position(|m| m.name == name)
                        .unwrap_or(0);
                }
                _ => {}
            }
        }

        if positions.is_empty() {
            return Err("no vertices found in OBJ".to_string());
        }

        // Axis-aligned bounding box -> center and radius for view framing.
        let mut min = positions[0];
        let mut max = positions[0];
        for p in &positions {
            min.x = min.x.min(p.x);
            min.y = min.y.min(p.y);
            min.z = min.z.min(p.z);
            max.x = max.x.max(p.x);
            max.y = max.y.max(p.y);
            max.z = max.z.max(p.z);
        }
        let center = (min + max).scale(0.5);
        let radius = (max - min).scale(0.5).length().max(1e-6);

        // If no material supplied a usable texture, fall back to common
        // conventions so models shipped without a proper .mtl still get skinned.
        let has_any_texture = materials.iter().any(|m| m.diffuse.is_some());
        let fallback_diffuse = if has_any_texture {
            None
        } else {
            find_fallback_diffuse(obj_path, dir)
        };

        Ok(Model {
            positions,
            uvs,
            normals,
            faces,
            materials,
            fallback_diffuse,
            center,
            radius,
        })
    }
}

const IMAGE_EXTS: [&str; 8] = ["png", "jpg", "jpeg", "tga", "bmp", "tif", "tiff", "gif"];

fn is_image(path: &Path) -> bool {
    match path.extension().and_then(|e| e.to_str()) {
        Some(ext) => IMAGE_EXTS.contains(&ext.to_lowercase().as_str()),
        None => false,
    }
}

/// Locate a diffuse texture for models that did not name one explicitly.
///   1. The tinyrenderer convention `<objstem>_diffuse.<ext>` next to the .obj.
///   2. Otherwise, if the folder holds exactly one real image (ignoring obvious
///      preview/normal/spec/glow maps), use it. This rescues models whose .mtl
///      points at a texture filename that does not exist on disk.
fn find_fallback_diffuse(obj_path: &Path, dir: &Path) -> Option<Texture> {
    if let Some(stem) = obj_path.file_stem().and_then(|s| s.to_str()) {
        for ext in IMAGE_EXTS {
            let cand = dir.join(format!("{stem}_diffuse.{ext}"));
            if cand.exists() {
                if let Some(t) = decode_image(&cand) {
                    return Some(t);
                }
            }
        }
    }

    // Collect candidate images, skipping non-color maps and preview renders.
    let skip = [
        "_nm", "_normal", "_spec", "_gloss", "_glow", "_sss", "_ao", "_bump",
        "_disp", "_rough", "_metal", "render", "preview", "thumb",
    ];
    let mut candidates: Vec<PathBuf> = Vec::new();
    collect_images(dir, &skip, &mut candidates, 0);
    if candidates.len() == 1 {
        return decode_image(&candidates[0]);
    }
    None
}

fn collect_images(dir: &Path, skip: &[&str], out: &mut Vec<PathBuf>, depth: u32) {
    if depth > 3 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_images(&p, skip, out, depth + 1);
        } else if is_image(&p) {
            let name = p
                .file_stem()
                .map(|s| s.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if !skip.iter().any(|s| name.contains(s)) {
                out.push(p);
            }
        }
    }
}

fn parse3<'a>(it: &mut impl Iterator<Item = &'a str>) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for o in out.iter_mut() {
        if let Some(tok) = it.next() {
            *o = tok.parse().unwrap_or(0.0);
        }
    }
    out
}

/// Parse a single `f` token of the form `v`, `v/vt`, `v//vn` or `v/vt/vn`.
/// OBJ indices are 1-based; negative values are relative to the current end.
fn parse_corner(tok: &str, nv: usize, nvt: usize, nvn: usize) -> Option<Corner> {
    let mut parts = tok.split('/');
    let v = resolve_index(parts.next()?, nv)?;
    let vt = parts.next().and_then(|s| resolve_index(s, nvt));
    let vn = parts.next().and_then(|s| resolve_index(s, nvn));
    Some(Corner { v, vt, vn })
}

fn resolve_index(s: &str, count: usize) -> Option<usize> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let i: i64 = s.parse().ok()?;
    if i > 0 {
        Some((i - 1) as usize)
    } else if i < 0 {
        Some((count as i64 + i) as usize)
    } else {
        None
    }
}

fn load_mtl(path: &Path, base_dir: &Path, materials: &mut Vec<Material>) {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => return,
    };
    let text = String::from_utf8_lossy(&bytes);
    let mut cur: Option<usize> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let tag = it.next().unwrap_or("");
        match tag {
            "newmtl" => {
                let name = line[tag.len()..].trim().to_string();
                materials.push(Material::default_named(&name));
                cur = Some(materials.len() - 1);
            }
            "Kd" => {
                if let Some(i) = cur {
                    let c = parse3(&mut it);
                    materials[i].kd = Vec3::new(c[0], c[1], c[2]);
                }
            }
            "map_Kd" => {
                if let Some(i) = cur {
                    let file = mtl_texture_path(line);
                    if let Some(tex) = load_texture(base_dir, &file) {
                        materials[i].diffuse = Some(tex);
                    }
                }
            }
            _ => {}
        }
    }
}

/// `map_Kd` may carry options like `-s 5 5 5` or `-bm 0.5` before the filename,
/// and the filename itself can contain spaces. Strip leading `-flag value...`
/// groups and treat the remainder as the path.
fn mtl_texture_path(line: &str) -> String {
    // Remove the leading "map_Kd".
    let rest = line["map_Kd".len()..].trim();
    let mut tokens: Vec<&str> = rest.split_whitespace().collect();
    while let Some(&first) = tokens.first() {
        if first.starts_with('-') {
            // Drop the flag and its numeric arguments (everything until the next
            // non-numeric token, which begins the filename).
            tokens.remove(0);
            while let Some(&t) = tokens.first() {
                if t.parse::<f32>().is_ok() {
                    tokens.remove(0);
                } else {
                    break;
                }
            }
        } else {
            break;
        }
    }
    tokens.join(" ")
}

/// Resolve and decode a texture. OBJ paths often use Windows backslashes; we
/// normalize them. If the exact file is missing we try the same directory by
/// basename (handy when a material points at a slightly wrong filename).
fn load_texture(base_dir: &Path, rel: &str) -> Option<Texture> {
    let rel_norm = rel.replace('\\', "/");
    let candidate = base_dir.join(&rel_norm);
    if candidate.exists() {
        return decode_image(&candidate);
    }
    // The exact path is missing (wrong case, moved into a subfolder, etc.).
    // Match by basename, case-insensitively, anywhere under the model folder.
    let want_name = Path::new(&rel_norm)
        .file_name()?
        .to_string_lossy()
        .to_lowercase();
    let found = find_by_name(base_dir, &want_name)?;
    decode_image(&found)
}

/// Recursively search `dir` for an image whose basename equals `want_lower`.
fn find_by_name(dir: &Path, want_lower: &str) -> Option<PathBuf> {
    let rd = std::fs::read_dir(dir).ok()?;
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if let Some(found) = find_by_name(&p, want_lower) {
                return Some(found);
            }
        } else if is_image(&p) {
            if let Some(name) = p.file_name() {
                if name.to_string_lossy().to_lowercase() == want_lower {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn decode_image(path: &Path) -> Option<Texture> {
    let img = image::open(path).ok()?.to_rgb8();
    let (width, height) = img.dimensions();
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for p in img.pixels() {
        pixels.push(Vec3::new(
            p[0] as f32 / 255.0,
            p[1] as f32 / 255.0,
            p[2] as f32 / 255.0,
        ));
    }
    Some(Texture {
        width,
        height,
        pixels,
    })
}
