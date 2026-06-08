//! Win32 host for the software renderer.
//!
//! This file does NOT do any rendering. It only:
//!   * opens a window and a child "Open model..." button,
//!   * translates mouse/keyboard gestures into camera parameters,
//!   * asks `render` to fill our pixel buffer (which uses only set_pixel),
//!   * hands the finished buffer to the OS for display (StretchDIBits = a memory
//!     blit of an already-drawn image, not a drawing call).
//!
//! Gestures:
//!   * hold LEFT mouse + drag  -> rotate the model
//!   * hold RIGHT mouse + drag -> pan (translate) the model
//!   * mouse wheel             -> zoom in / out
//!   * arrow keys              -> rotate by 30 degrees
//!   * W                       -> toggle wireframe / shaded
//!   * R                       -> reset the view

#![windows_subsystem = "windows"]

mod framebuffer;
mod geometry;
mod model;
mod render;

use std::ffi::OsString;
use std::os::windows::ffi::OsStringExt;
use std::path::{Path, PathBuf};

use framebuffer::Framebuffer;
use model::Model;
use render::{Camera, DrawMode};

use windows::core::*;
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Controls::Dialogs::*;
use windows::Win32::UI::Input::KeyboardAndMouse::{ReleaseCapture, SetCapture};
use windows::Win32::UI::WindowsAndMessaging::*;

const BUTTON_ID: usize = 1001;

// Virtual-key codes (avoids pulling in an extra crate feature).
const VK_LEFT: usize = 0x25;
const VK_UP: usize = 0x26;
const VK_RIGHT: usize = 0x27;
const VK_DOWN: usize = 0x28;
const VK_W: usize = 0x57;
const VK_R: usize = 0x52;

struct AppState {
    fb: Framebuffer,
    model: Option<Model>,
    cam: Camera,
    mode: DrawMode,
    dirty: bool,
    left_down: bool,
    right_down: bool,
    last_mouse: (i32, i32),
    hwnd: HWND,
}

impl AppState {
    fn new() -> Self {
        AppState {
            fb: Framebuffer::new(800, 600),
            model: None,
            cam: Camera::default(),
            mode: DrawMode::Shaded,
            dirty: true,
            left_down: false,
            right_down: false,
            last_mouse: (0, 0),
            hwnd: HWND::default(),
        }
    }

    fn load(&mut self, path: &Path) {
        match Model::load(path) {
            Ok(m) => {
                let faces = m.faces.len();
                let verts = m.positions.len();
                let mats = m.materials.len();
                self.model = Some(m);
                self.cam = Camera::default();
                self.dirty = true;
                self.set_title(&format!(
                    "Software Renderer  -  {}  ({} verts, {} tris, {} materials)",
                    path.file_name().unwrap_or_default().to_string_lossy(),
                    verts,
                    faces,
                    mats
                ));
            }
            Err(e) => {
                self.set_title(&format!("Software Renderer  -  load error: {e}"));
            }
        }
    }

    fn set_title(&self, s: &str) {
        let w = to_wide(s);
        unsafe {
            let _ = SetWindowTextW(self.hwnd, PCWSTR(w.as_ptr()));
        }
    }

    fn invalidate(&mut self) {
        self.dirty = true;
        unsafe {
            let _ = InvalidateRect(self.hwnd, None, FALSE);
        }
    }

    /// Re-run the pipeline into the framebuffer if anything changed.
    fn ensure_rendered(&mut self) {
        if !self.dirty {
            return;
        }
        if let Some(model) = &self.model {
            render::render(model, &self.cam, self.mode, &mut self.fb);
        } else {
            self.fb.clear(0x202428);
        }
        self.dirty = false;
    }

    /// Copy the finished color buffer to the window. This is the ONLY OS drawing
    /// call, and it merely blits pixels we already computed ourselves.
    fn present(&self, hdc: HDC) {
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: core::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: self.fb.width,
                biHeight: -self.fb.height, // negative => top-down rows
                biPlanes: 1,
                biBitCount: 32,
                biCompression: 0, // BI_RGB (uncompressed)
                ..Default::default()
            },
            ..Default::default()
        };
        unsafe {
            StretchDIBits(
                hdc,
                0,
                0,
                self.fb.width,
                self.fb.height,
                0,
                0,
                self.fb.width,
                self.fb.height,
                Some(self.fb.color.as_ptr() as *const _),
                &bmi,
                DIB_RGB_COLORS,
                SRCCOPY,
            );
        }
    }
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Headless verification: load the bundled model, render one frame and save it
/// as a PNG. Useful for grading/screenshots without opening a window.
/// Usage: `course_project_renderer --render-test [out.png]`
fn run_render_test(out: &str, obj: &str) -> Result<()> {
    let path = PathBuf::from(obj);
    let model = Model::load(&path).expect("failed to load sample model");
    let mut fb = Framebuffer::new(900, 700);
    let cam = Camera {
        yaw: 0.4,
        ..Camera::default()
    };
    render::render(&model, &cam, DrawMode::Shaded, &mut fb);

    let mut img = image::RgbImage::new(fb.width as u32, fb.height as u32);
    for y in 0..fb.height {
        for x in 0..fb.width {
            let p = fb.color[(y * fb.width + x) as usize];
            let r = ((p >> 16) & 0xFF) as u8;
            let g = ((p >> 8) & 0xFF) as u8;
            let b = (p & 0xFF) as u8;
            img.put_pixel(x as u32, y as u32, image::Rgb([r, g, b]));
        }
    }
    img.save(out).expect("failed to save PNG");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--render-test") {
        let out = args.get(2).map(String::as_str).unwrap_or("render_test.png");
        let obj = args
            .get(3)
            .map(String::as_str)
            .unwrap_or("models/girlobj/girl OBJ.obj");
        return run_render_test(out, obj);
    }
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let hinstance: HINSTANCE = instance.into();
        let class_name = w!("CourseRendererWindow");

        let wc = WNDCLASSW {
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            hInstance: hinstance,
            lpszClassName: class_name,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(wndproc),
            ..Default::default()
        };
        let atom = RegisterClassW(&wc);
        debug_assert!(atom != 0);

        // The AppState lives on the heap; the window owns the raw pointer and
        // frees it on WM_DESTROY.
        let state = Box::new(AppState::new());
        let state_ptr = Box::into_raw(state);

        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE::default(),
            class_name,
            w!("Software Renderer"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE | WS_CLIPCHILDREN,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            960,
            720,
            None,
            None,
            hinstance,
            Some(state_ptr as *const _),
        )?;

        let _ = UpdateWindow(hwnd);

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    Ok(())
}

unsafe fn state_from(hwnd: HWND) -> Option<&'static mut AppState> {
    let p = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut AppState;
    if p.is_null() {
        None
    } else {
        Some(&mut *p)
    }
}

extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    unsafe {
        match msg {
            WM_NCCREATE => {
                // Stash the AppState pointer passed via CreateWindowExW.
                let cs = lparam.0 as *const CREATESTRUCTW;
                let ptr = (*cs).lpCreateParams as *mut AppState;
                if !ptr.is_null() {
                    SetWindowLongPtrW(hwnd, GWLP_USERDATA, ptr as isize);
                    (*ptr).hwnd = hwnd;
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_CREATE => {
                // The "Open model..." button (a real child control).
                let instance = GetModuleHandleW(None).unwrap_or_default();
                let _ = CreateWindowExW(
                    WINDOW_EX_STYLE::default(),
                    w!("BUTTON"),
                    w!("Open model..."),
                    WS_VISIBLE | WS_CHILD | WINDOW_STYLE(BS_PUSHBUTTON as u32),
                    10,
                    10,
                    130,
                    30,
                    hwnd,
                    HMENU(BUTTON_ID as *mut core::ffi::c_void),
                    HINSTANCE(instance.0),
                    None,
                );
                // Try to auto-load the bundled sample model so the window isn't
                // empty on first launch.
                if let Some(s) = state_from(hwnd) {
                    let sample = PathBuf::from("models/girlobj/girl OBJ.obj");
                    if sample.exists() {
                        s.load(&sample);
                    } else {
                        s.set_title("Software Renderer  -  click 'Open model...' to load an .obj");
                    }
                }
                LRESULT(0)
            }
            WM_SIZE => {
                if let Some(s) = state_from(hwnd) {
                    let w = (lparam.0 & 0xFFFF) as i32;
                    let h = ((lparam.0 >> 16) & 0xFFFF) as i32;
                    if w > 0 && h > 0 {
                        s.fb.resize(w, h);
                        s.invalidate();
                    }
                }
                LRESULT(0)
            }
            WM_COMMAND => {
                let id = (wparam.0 & 0xFFFF) as usize;
                if id == BUTTON_ID {
                    if let Some(path) = open_file_dialog(hwnd) {
                        if let Some(s) = state_from(hwnd) {
                            s.load(&path);
                            s.invalidate();
                        }
                    }
                }
                LRESULT(0)
            }
            WM_LBUTTONDOWN => {
                if let Some(s) = state_from(hwnd) {
                    s.left_down = true;
                    s.last_mouse = mouse_xy(lparam);
                    SetCapture(hwnd);
                }
                LRESULT(0)
            }
            WM_LBUTTONUP => {
                if let Some(s) = state_from(hwnd) {
                    s.left_down = false;
                    if !s.right_down {
                        let _ = ReleaseCapture();
                    }
                }
                LRESULT(0)
            }
            WM_RBUTTONDOWN => {
                if let Some(s) = state_from(hwnd) {
                    s.right_down = true;
                    s.last_mouse = mouse_xy(lparam);
                    SetCapture(hwnd);
                }
                LRESULT(0)
            }
            WM_RBUTTONUP => {
                if let Some(s) = state_from(hwnd) {
                    s.right_down = false;
                    if !s.left_down {
                        let _ = ReleaseCapture();
                    }
                }
                LRESULT(0)
            }
            WM_MOUSEMOVE => {
                if let Some(s) = state_from(hwnd) {
                    let (x, y) = mouse_xy(lparam);
                    let dx = (x - s.last_mouse.0) as f32;
                    let dy = (y - s.last_mouse.1) as f32;
                    s.last_mouse = (x, y);
                    if s.left_down {
                        s.cam.yaw += dx * 0.01;
                        s.cam.pitch += dy * 0.01;
                        s.invalidate();
                    } else if s.right_down {
                        let k = 0.0025 / s.cam.zoom;
                        s.cam.pan_x += dx * k;
                        s.cam.pan_y -= dy * k; // screen Y is down, world Y is up
                        s.invalidate();
                    }
                }
                LRESULT(0)
            }
            WM_MOUSEWHEEL => {
                if let Some(s) = state_from(hwnd) {
                    let delta = ((wparam.0 >> 16) & 0xFFFF) as i16 as f32;
                    s.cam.zoom *= 1.1f32.powf(delta / 120.0);
                    s.cam.zoom = s.cam.zoom.clamp(0.05, 50.0);
                    s.invalidate();
                }
                LRESULT(0)
            }
            WM_KEYDOWN => {
                if let Some(s) = state_from(hwnd) {
                    let step = std::f32::consts::FRAC_PI_6; // 30 degrees
                    match wparam.0 {
                        VK_LEFT => s.cam.yaw -= step,
                        VK_RIGHT => s.cam.yaw += step,
                        VK_UP => s.cam.pitch -= step,
                        VK_DOWN => s.cam.pitch += step,
                        VK_W => {
                            s.mode = match s.mode {
                                DrawMode::Shaded => DrawMode::Wireframe,
                                DrawMode::Wireframe => DrawMode::Shaded,
                            }
                        }
                        VK_R => s.cam = Camera::default(),
                        _ => return LRESULT(0),
                    }
                    s.invalidate();
                }
                LRESULT(0)
            }
            WM_ERASEBKGND => LRESULT(1), // we paint every pixel; skip erase flicker
            WM_PAINT => {
                if let Some(s) = state_from(hwnd) {
                    s.ensure_rendered();
                    let mut ps = PAINTSTRUCT::default();
                    let hdc = BeginPaint(hwnd, &mut ps);
                    s.present(hdc);
                    let _ = EndPaint(hwnd, &ps);
                }
                LRESULT(0)
            }
            WM_DESTROY => {
                let p = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut AppState;
                if !p.is_null() {
                    drop(Box::from_raw(p));
                    SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                }
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }
}

fn mouse_xy(lparam: LPARAM) -> (i32, i32) {
    let x = (lparam.0 & 0xFFFF) as i16 as i32;
    let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as i32;
    (x, y)
}

fn open_file_dialog(hwnd: HWND) -> Option<PathBuf> {
    let mut buf = [0u16; 2048];
    // Filter: pairs of "label\0pattern\0", terminated by an extra \0.
    let filter = to_wide_filter(&["OBJ models", "*.obj", "All files", "*.*"]);
    let mut ofn = OPENFILENAMEW {
        lStructSize: core::mem::size_of::<OPENFILENAMEW>() as u32,
        hwndOwner: hwnd,
        lpstrFilter: PCWSTR(filter.as_ptr()),
        lpstrFile: PWSTR(buf.as_mut_ptr()),
        nMaxFile: buf.len() as u32,
        Flags: OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST,
        ..Default::default()
    };
    unsafe {
        if GetOpenFileNameW(&mut ofn).as_bool() {
            let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            let os = OsString::from_wide(&buf[..len]);
            Some(PathBuf::from(os))
        } else {
            None
        }
    }
}

fn to_wide_filter(parts: &[&str]) -> Vec<u16> {
    let mut v = Vec::new();
    for p in parts {
        v.extend(p.encode_utf16());
        v.push(0);
    }
    v.push(0); // double-null terminator
    v
}
