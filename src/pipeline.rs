//! Pipeline-stage bookkeeping — the *logic* of the feature menu, kept entirely
//! separate from any window/OS code so it can be reasoned about (and unit
//! tested) on its own.
//!
//! Mathematically this is a small partial order. Each rendering stage depends on
//! one "parent" stage that must run before it; the parent relation induces a
//! forest (here, almost a single chain with two side-branches). The menu must
//! keep the set of enabled stages **downward closed** under this order:
//!
//!   * enabling a stage forces its whole ancestor chain on, and
//!   * disabling a stage forces its whole descendant subtree off.
//!
//! That single invariant is exactly the consistency the user asked for.

pub const POINTS: usize = 0;
pub const WIREFRAME: usize = 1;
pub const TRIANGLES: usize = 2;
pub const ZBUFFER: usize = 3;
pub const TEXTURE: usize = 4;
pub const LIGHTING: usize = 5;
pub const NORMALMAP: usize = 6;
pub const SPECULAR: usize = 7;
pub const SHADOW: usize = 8;
pub const SSAO: usize = 9;

pub const N: usize = 10;

/// Human-readable labels for the on-screen menu.
pub const NAMES: [&str; N] = [
    "Points",
    "Wireframe",
    "Triangles (flat)",
    "Z-buffer",
    "Texture",
    "Lighting (Lambert)",
    "Normal mapping",
    "Specular (Phong)",
    "Shadow mapping",
    "SSAO",
];

/// `PARENT[i]` is the stage that must be enabled for stage `i` to make sense,
/// or `-1` for a root. This is the Hasse diagram of the dependency order:
///
/// ```text
///   points → wireframe → triangles → z-buffer → texture → lighting ─┬─ normal map
///                                        │                          ├─ specular
///                                        │                          └─ shadow
///                                        └─ ssao
/// ```
pub const PARENT: [i32; N] = [-1, 0, 1, 2, 3, 4, 5, 5, 5, 3];

/// Is stage `i` selectable at all? The two normal-/specular-map stages are only
/// meaningful when the model actually ships such a map.
pub fn available(i: usize, has_nm: bool, has_spec: bool) -> bool {
    match i {
        NORMALMAP => has_nm,
        SPECULAR => has_spec,
        _ => true,
    }
}

/// Enable stage `i` and, transitively, every ancestor it requires.
pub fn enable(flags: &mut [bool; N], i: usize) {
    let mut k = i as i32;
    while k >= 0 {
        flags[k as usize] = true;
        k = PARENT[k as usize];
    }
}

/// True iff `j` lies in the subtree rooted at `i` (i.e. `i` is an ancestor of
/// `j`, or `i == j`). Walking parent pointers upward is O(depth).
fn is_descendant(j: usize, i: usize) -> bool {
    let mut k = j as i32;
    while k >= 0 {
        if k as usize == i {
            return true;
        }
        k = PARENT[k as usize];
    }
    false
}

/// Disable stage `i` and every stage that (transitively) depends on it.
pub fn disable(flags: &mut [bool; N], i: usize) {
    for j in 0..N {
        if is_descendant(j, i) {
            flags[j] = false;
        }
    }
}

/// Toggle a stage, respecting availability and propagating the dependency
/// invariant in whichever direction the toggle goes.
pub fn toggle(flags: &mut [bool; N], i: usize, has_nm: bool, has_spec: bool) {
    if !available(i, has_nm, has_spec) {
        return;
    }
    if flags[i] {
        disable(flags, i);
    } else {
        enable(flags, i);
    }
}

/// A sensible default selection for a freshly loaded model: the full main chain
/// up to Lambert lighting, plus whatever optional maps exist, plus shadows.
/// SSAO is left off because it is the most expensive post-process.
pub fn default_flags(has_nm: bool, has_spec: bool) -> [bool; N] {
    let mut f = [false; N];
    enable(&mut f, LIGHTING);
    if has_nm {
        enable(&mut f, NORMALMAP);
    }
    if has_spec {
        enable(&mut f, SPECULAR);
    }
    enable(&mut f, SHADOW);
    f
}
