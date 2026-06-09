//! Wavefront .obj / .mtl loading.
//!
//! An .obj file is just lists of numbers: vertex positions (`v`), texture
//! coordinates (`vt`), normals (`vn`) and faces (`f`) that index into those
//! lists. The .mtl file maps material names to colors and texture image paths.
//! This module turns those text files into the geometric data the pipeline
//! consumes. No rendering happens here.
//!
//! Beyond the diffuse color/texture this loader also recognises the auxiliary
//! image maps used by the later pipeline stages:
//!   * tangent-space normal maps  (mtl `map_Bump`/`bump`/`norm`, or `*_nm_tangent.*`)
//!   * object-space normal maps   (the tinyrenderer `*_nm.*` convention)
//!   * specular maps              (mtl `map_Ks`, or `*_spec.*`)

use crate::geometry::{Vec2, Vec3};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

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
    pub pixels: Vec<Vec3>, // raw 0..1 RGB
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

    /// Sample a normal map and decode the stored RGB in [0,1] to a direction in
    /// [-1,1]^3 (the usual `2c - 1` affine remap of the unit cube).
    pub fn sample_normal(&self, u: f32, v: f32) -> Vec3 {
        let c = self.sample(u, v);
        Vec3::new(2.0 * c.x - 1.0, 2.0 * c.y - 1.0, 2.0 * c.z - 1.0)
    }
}

pub struct Material {
    pub name: String,
    pub kd: Vec3,          // diffuse color, used when no diffuse texture is present
    pub ks: f32,           // specular coefficient (scalar weight on the highlight)
    pub shininess: f32,    // Phong exponent
    pub diffuse: Option<Rc<Texture>>,
    /// Tangent-space normal map (perturbations expressed in the surface's local
    /// Darboux frame). Requires a per-triangle TBN basis to use.
    pub normal_tangent: Option<Rc<Texture>>,
    /// Object-space normal map (the normal is stored directly in model space).
    pub normal_global: Option<Rc<Texture>>,
    /// Specular intensity map (grayscale; we read the red channel).
    pub specular: Option<Rc<Texture>>,
}

impl Material {
    fn default_named(name: &str) -> Self {
        Material {
            name: name.to_string(),
            kd: Vec3::new(0.8, 0.8, 0.8),
            ks: 0.4,
            shininess: 32.0,
            diffuse: None,
            normal_tangent: None,
            normal_global: None,
            specular: None,
        }
    }
}

pub struct Model {
    pub positions: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub normals: Vec<Vec3>,
    pub faces: Vec<Face>,
    pub materials: Vec<Material>,
    /// Geometric center of the bounding box (for framing the view).
    pub center: Vec3,
    /// Half-diagonal of the bounding box (a radius used to fit the model).
    pub radius: f32,
    /// Whether any material carries a normal map / specular map. Drives which
    /// menu checkboxes are available.
    pub has_normal_map: bool,
    pub has_specular: bool,
}

/// A texture decode cache so a map referenced by several materials is loaded
/// (and stored) only once, shared through `Rc`.
type Cache = HashMap<PathBuf, Rc<Texture>>;

impl Model {
    /// Load a single .obj (plus its .mtl and textures).
    pub fn load(obj_path: &Path) -> Result<Model, String> {
        let mut cache: Cache = HashMap::new();
        let m = load_one(obj_path, &mut cache)?;
        Ok(finalize(vec![m]))
    }

    /// Load **every** top-level `.obj` in `dir` and merge them into one scene.
    /// Many assets split a character across several files (body / head / eyes);
    /// this stitches them back together by concatenating their index arrays with
    /// the appropriate offsets — the geometric content of "disjoint union".
    pub fn load_folder(dir: &Path) -> Result<Model, String> {
        let mut objs: Vec<PathBuf> = Vec::new();
        let rd = std::fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file()
                && p.extension()
                    .and_then(|x| x.to_str())
                    .map(|x| x.eq_ignore_ascii_case("obj"))
                    .unwrap_or(false)
            {
                objs.push(p);
            }
        }
        objs.sort();
        if objs.is_empty() {
            return Err(format!("no .obj files in {}", dir.display()));
        }

        let mut cache: Cache = HashMap::new();
        let mut parts: Vec<SubModel> = Vec::new();
        for obj in &objs {
            match load_one(obj, &mut cache) {
                Ok(m) => parts.push(m),
                Err(_) => {} // skip a bad file rather than abort the whole scene
            }
        }
        if parts.is_empty() {
            return Err("no loadable .obj files in folder".to_string());
        }
        Ok(finalize(parts))
    }
}

/// Intermediate per-file result before merging and bounding-box computation.
struct SubModel {
    positions: Vec<Vec3>,
    uvs: Vec<Vec2>,
    normals: Vec<Vec3>,
    faces: Vec<Face>,
    materials: Vec<Material>,
}

/// Merge one-or-more sub-models, recompute the scene bounding box and the
/// availability flags. Index arrays are concatenated with offsets so that face
/// corners keep pointing at the right vertices.
fn finalize(parts: Vec<SubModel>) -> Model {
    let mut positions: Vec<Vec3> = Vec::new();
    let mut uvs: Vec<Vec2> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut faces: Vec<Face> = Vec::new();
    let mut materials: Vec<Material> = Vec::new();

    for mut part in parts {
        let v_off = positions.len();
        let vt_off = uvs.len();
        let vn_off = normals.len();
        let mat_off = materials.len();

        positions.append(&mut part.positions);
        uvs.append(&mut part.uvs);
        normals.append(&mut part.normals);
        materials.append(&mut part.materials);

        for f in part.faces {
            let mut c = f.corners;
            for corner in c.iter_mut() {
                corner.v += v_off;
                corner.vt = corner.vt.map(|i| i + vt_off);
                corner.vn = corner.vn.map(|i| i + vn_off);
            }
            faces.push(Face {
                corners: c,
                material: f.material + mat_off,
            });
        }
    }

    let (center, radius) = if positions.is_empty() {
        (Vec3::default(), 1.0)
    } else {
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
        (center, radius)
    };

    let has_normal_map = materials
        .iter()
        .any(|m| m.normal_tangent.is_some() || m.normal_global.is_some());
    let has_specular = materials.iter().any(|m| m.specular.is_some());

    Model {
        positions,
        uvs,
        normals,
        faces,
        materials,
        center,
        radius,
        has_normal_map,
        has_specular,
    }
}

/// Parse one .obj into a `SubModel`, resolving its .mtl and applying the
/// filename-convention fallbacks for models shipped without a usable .mtl.
fn load_one(obj_path: &Path, cache: &mut Cache) -> Result<SubModel, String> {
    // Read as raw bytes and decode lossily: some exporters emit comments in
    // non-UTF-8 encodings; only the ASCII keywords and numbers matter to us.
    let bytes =
        std::fs::read(obj_path).map_err(|e| format!("cannot read {}: {e}", obj_path.display()))?;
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
                    if let Some(c) = parse_corner(tok, positions.len(), uvs.len(), normals.len()) {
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
                load_mtl(&mtl_path, dir, &mut materials, cache);
            }
            "usemtl" => {
                let name = line[tag.len()..].trim();
                current_material = materials.iter().position(|m| m.name == name).unwrap_or(0);
            }
            _ => {}
        }
    }

    if positions.is_empty() {
        return Err("no vertices found in OBJ".to_string());
    }

    apply_convention_maps(obj_path, dir, &mut materials, cache);

    Ok(SubModel {
        positions,
        uvs,
        normals,
        faces,
        materials,
    })
}

const IMAGE_EXTS: [&str; 8] = ["png", "jpg", "jpeg", "tga", "bmp", "tif", "tiff", "gif"];

fn is_image(path: &Path) -> bool {
    match path.extension().and_then(|e| e.to_str()) {
        Some(ext) => IMAGE_EXTS.contains(&ext.to_lowercase().as_str()),
        None => false,
    }
}

/// Fill in maps that no .mtl named, using the tinyrenderer filename conventions
/// next to the .obj:
///   `<stem>_diffuse.*`     → diffuse
///   `<stem>_nm_tangent.*`  → tangent-space normal map
///   `<stem>_nm.*`          → object-space normal map
///   `<stem>_spec.*`        → specular map
/// As a last resort, if the folder holds exactly one plain color image, use it
/// as the diffuse map (rescues models whose .mtl points at a missing file).
fn apply_convention_maps(obj_path: &Path, dir: &Path, materials: &mut [Material], cache: &mut Cache) {
    let stem = obj_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();

    let conv_diffuse = find_suffixed(dir, &stem, "_diffuse", cache);
    let conv_nm_tan = find_suffixed(dir, &stem, "_nm_tangent", cache);
    let conv_nm = find_suffixed(dir, &stem, "_nm", cache);
    let conv_spec = find_suffixed(dir, &stem, "_spec", cache);

    // Single-image fallback for diffuse only.
    let single_diffuse = if conv_diffuse.is_none() && materials.iter().all(|m| m.diffuse.is_none()) {
        let skip = [
            "_nm", "_normal", "_spec", "_gloss", "_glow", "_sss", "_ao", "_bump", "_disp",
            "_rough", "_metal", "render", "preview", "thumb",
        ];
        let mut cands: Vec<PathBuf> = Vec::new();
        collect_images(dir, &skip, &mut cands, 0);
        if cands.len() == 1 {
            decode_cached(&cands[0], cache)
        } else {
            None
        }
    } else {
        None
    };

    for m in materials.iter_mut() {
        if m.diffuse.is_none() {
            if let Some(t) = conv_diffuse.clone().or_else(|| single_diffuse.clone()) {
                m.diffuse = Some(t);
            }
        }
        if m.normal_tangent.is_none() {
            if let Some(t) = conv_nm_tan.clone() {
                m.normal_tangent = Some(t);
            }
        }
        if m.normal_global.is_none() {
            if let Some(t) = conv_nm.clone() {
                m.normal_global = Some(t);
            }
        }
        if m.specular.is_none() {
            if let Some(t) = conv_spec.clone() {
                m.specular = Some(t);
            }
        }
    }
}

/// Look for `<stem><suffix>.<ext>` next to the .obj for each known extension.
/// `_nm` must not also match `_nm_tangent`, so the caller orders specifically
/// and this function checks an exact stem.
fn find_suffixed(dir: &Path, stem: &str, suffix: &str, cache: &mut Cache) -> Option<Rc<Texture>> {
    for ext in IMAGE_EXTS {
        let cand = dir.join(format!("{stem}{suffix}.{ext}"));
        if cand.exists() {
            if let Some(t) = decode_cached(&cand, cache) {
                return Some(t);
            }
        }
    }
    None
}

fn collect_images(dir: &Path, skip: &[&str], out: &mut Vec<PathBuf>, depth: u32) {
    if depth > 3 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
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

fn load_mtl(path: &Path, base_dir: &Path, materials: &mut Vec<Material>, cache: &mut Cache) {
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
            "Ks" => {
                if let Some(i) = cur {
                    let c = parse3(&mut it);
                    materials[i].ks = (c[0] + c[1] + c[2]) / 3.0;
                }
            }
            "Ns" => {
                if let Some(i) = cur {
                    if let Some(tok) = it.next() {
                        if let Ok(n) = tok.parse::<f32>() {
                            materials[i].shininess = n.max(1.0);
                        }
                    }
                }
            }
            "map_Kd" => {
                if let Some(i) = cur {
                    let file = mtl_texture_path(line, tag);
                    if let Some(tex) = load_texture(base_dir, &file, cache) {
                        materials[i].diffuse = Some(tex);
                    }
                }
            }
            "map_Ks" => {
                if let Some(i) = cur {
                    let file = mtl_texture_path(line, tag);
                    if let Some(tex) = load_texture(base_dir, &file, cache) {
                        materials[i].specular = Some(tex);
                    }
                }
            }
            // Normal/bump maps. In .mtl these are conventionally tangent-space.
            "map_Bump" | "map_bump" | "bump" | "norm" => {
                if let Some(i) = cur {
                    let file = mtl_texture_path(line, tag);
                    if let Some(tex) = load_texture(base_dir, &file, cache) {
                        materials[i].normal_tangent = Some(tex);
                    }
                }
            }
            _ => {}
        }
    }
}

/// A map line may carry options like `-s 5 5 5` or `-bm 0.5` before the
/// filename, and the filename itself can contain spaces. Strip the leading tag,
/// then drop leading `-flag value...` groups; the remainder is the path.
fn mtl_texture_path(line: &str, tag: &str) -> String {
    let rest = line[tag.len()..].trim();
    let mut tokens: Vec<&str> = rest.split_whitespace().collect();
    while let Some(&first) = tokens.first() {
        if first.starts_with('-') {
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
fn load_texture(base_dir: &Path, rel: &str, cache: &mut Cache) -> Option<Rc<Texture>> {
    let rel_norm = rel.replace('\\', "/");
    let candidate = base_dir.join(&rel_norm);
    if candidate.exists() {
        return decode_cached(&candidate, cache);
    }
    let want_name = Path::new(&rel_norm)
        .file_name()?
        .to_string_lossy()
        .to_lowercase();
    let found = find_by_name(base_dir, &want_name)?;
    decode_cached(&found, cache)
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

/// Decode through the cache so repeated references share one `Rc<Texture>`.
fn decode_cached(path: &Path, cache: &mut Cache) -> Option<Rc<Texture>> {
    let key = path.to_path_buf();
    if let Some(t) = cache.get(&key) {
        return Some(t.clone());
    }
    let tex = decode_image(path)?;
    let rc = Rc::new(tex);
    cache.insert(key, rc.clone());
    Some(rc)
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
