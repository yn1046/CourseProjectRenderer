//! Win32 host for the software renderer.
//!
//! This file does NOT do any 3-D rendering. It only:
//!   * opens a window, an "Open folder..." button and a checkbox menu,
//!   * translates mouse/keyboard gestures into camera parameters,
//!   * asks `render` to fill our pixel buffer (which uses only set_pixel),
//!   * hands the finished buffer to the OS for display (StretchDIBits = a memory
//!     blit of an already-drawn image, not a drawing call).
//!
//! The checkbox menu is plain GDI chrome (text + outlines) painted on top of the
//! blitted image; it is UI, not part of the rendering pipeline.
//!
//! Gestures:
//!   * hold LEFT mouse + drag  -> rotate the model
//!   * hold RIGHT mouse + drag -> pan (translate) the model
//!   * mouse wheel             -> zoom in / out
//!   * arrow keys              -> rotate by 30 degrees
//!   * R                       -> reset the view

#![windows_subsystem = "windows"]

mod framebuffer;
mod geometry;
mod model;
mod pipeline;
mod render;

use std::ffi::OsString;
use std::os::windows::ffi::OsStringExt;
use std::path::{Path, PathBuf};

use framebuffer::Framebuffer;
use model::Model;
use pipeline::N;
use render::Camera;

use windows::core::*;
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::Com::CoTaskMemFree;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Input::KeyboardAndMouse::{ReleaseCapture, SetCapture};
use windows::Win32::UI::Shell::{
    SHBrowseForFolderW, SHGetPathFromIDListW, BIF_RETURNONLYFSDIRS, BROWSEINFOW,
};
use windows::Win32::UI::WindowsAndMessaging::*;

const BUTTON_ID: usize = 1001;

// Virtual-key codes (avoids pulling in an extra crate feature).
const VK_LEFT: usize = 0x25;
const VK_UP: usize = 0x26;
const VK_RIGHT: usize = 0x27;
const VK_DOWN: usize = 0x28;
const VK_R: usize = 0x52;

// Checkbox-menu layout (in pixels).
const MENU_X: i32 = 12;
const MENU_Y: i32 = 72;
const ROW_H: i32 = 22;
const BOX: i32 = 14;
const MENU_W: i32 = 200;

struct AppState {
    fb: Framebuffer,
    model: Option<Model>,
    cam: Camera,
    flags: [bool; N],
    has_nm: bool,
    has_spec: bool,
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
            flags: pipeline::default_flags(false, false),
            has_nm: false,
            has_spec: false,
            dirty: true,
            left_down: false,
            right_down: false,
            last_mouse: (0, 0),
            hwnd: HWND::default(),
        }
    }

    /// Load either a folder (every .obj inside, merged) or a single .obj file.
    fn load_path(&mut self, path: &Path) {
        let res = if path.is_dir() {
            Model::load_folder(path)
        } else {
            Model::load(path)
        };
        match res {
            Ok(m) => {
                let faces = m.faces.len();
                let verts = m.positions.len();
                self.has_nm = m.has_normal_map;
                self.has_spec = m.has_specular;
                self.flags = pipeline::default_flags(self.has_nm, self.has_spec);
                self.model = Some(m);
                self.cam = Camera::default();
                self.dirty = true;
                self.set_title(&format!(
                    "Software Renderer  -  {}  ({} verts, {} tris{}{})",
                    path.file_name().unwrap_or_default().to_string_lossy(),
                    verts,
                    faces,
                    if self.has_nm { ", normal map" } else { "" },
                    if self.has_spec { ", specular map" } else { "" },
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

    /// Which menu row (if any) contains the point (mx,my)?
    fn menu_hit(&self, mx: i32, my: i32) -> Option<usize> {
        if mx < MENU_X || mx > MENU_X + MENU_W {
            return None;
        }
        for i in 0..N {
            let top = MENU_Y + i as i32 * ROW_H;
            if my >= top && my < top + ROW_H {
                return Some(i);
            }
        }
        None
    }

    /// Re-run the pipeline into the framebuffer if anything changed.
    fn ensure_rendered(&mut self) {
        if !self.dirty {
            return;
        }
        if let Some(model) = &self.model {
            render::render(model, &self.cam, &self.flags, &mut self.fb);
        } else {
            self.fb.clear(0x202428);
        }
        self.dirty = false;
    }

    /// Copy the finished color buffer to the window. This is the ONLY OS drawing
    /// call for the image itself, and it merely blits pixels we already computed.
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

    /// Draw the translucent pipeline checkbox menu with GDI primitives. Text is
    /// drawn in TRANSPARENT background mode so the rendered image shows through.
    fn draw_menu(&self, hdc: HDC) {
        let white = COLORREF(0x00FF_FFFF);
        let gray = COLORREF(0x0080_8080);
        let green = COLORREF(0x0066_FF00); // RGB(0,255,102) as 0x00BBGGRR

        unsafe {
            SetBkMode(hdc, TRANSPARENT);

            let pen_white = CreatePen(PS_SOLID, 1, white);
            let pen_gray = CreatePen(PS_SOLID, 1, gray);
            let null_brush = HBRUSH(GetStockObject(NULL_BRUSH).0);
            let green_brush = CreateSolidBrush(green);

            // Heading.
            SetTextColor(hdc, white);
            let title = to_wide("Pipeline (click to toggle):");
            let _ = TextOutW(hdc, MENU_X, MENU_Y - 20, &title[..title.len() - 1]);

            for i in 0..N {
                let avail = pipeline::available(i, self.has_nm, self.has_spec);
                let checked = self.flags[i];
                let top = MENU_Y + i as i32 * ROW_H;
                let by = top + (ROW_H - BOX) / 2;
                let box_pen = if avail { pen_white } else { pen_gray };

                // Box outline (transparent interior).
                SelectObject(hdc, HGDIOBJ(box_pen.0));
                SelectObject(hdc, HGDIOBJ(null_brush.0));
                let _ = Rectangle(hdc, MENU_X, by, MENU_X + BOX, by + BOX);

                // Filled mark when checked.
                if checked {
                    SelectObject(hdc, HGDIOBJ(green_brush.0));
                    SelectObject(hdc, HGDIOBJ(box_pen.0));
                    let _ = Rectangle(hdc, MENU_X + 3, by + 3, MENU_X + BOX - 3, by + BOX - 3);
                }

                // Label.
                let color = if !avail {
                    gray
                } else if checked {
                    green
                } else {
                    white
                };
                SetTextColor(hdc, color);
                let label = to_wide(pipeline::NAMES[i]);
                let _ = TextOutW(hdc, MENU_X + BOX + 6, top + 2, &label[..label.len() - 1]);
            }

            // Restore a stock pen and release the GDI objects we created.
            SelectObject(hdc, GetStockObject(BLACK_PEN));
            let _ = DeleteObject(HGDIOBJ(pen_white.0));
            let _ = DeleteObject(HGDIOBJ(pen_gray.0));
            let _ = DeleteObject(HGDIOBJ(green_brush.0));
        }
    }
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Headless verification: load a model (folder or file), render one frame and
/// save it as a PNG. Useful for grading/screenshots without opening a window.
/// Usage: `course_project_renderer --render-test [out.png] [path] [stages]`
/// where `stages` is an optional comma-separated list of stage indices to
/// enable (the dependency cascade is applied); omit it for the default set.
fn run_render_test(out: &str, path_str: &str, stages: Option<&str>) -> Result<()> {
    let path = PathBuf::from(path_str);
    let model = if path.is_dir() {
        Model::load_folder(&path)
    } else {
        Model::load(&path)
    }
    .expect("failed to load sample model");

    let mut fb = Framebuffer::new(900, 700);
    let cam = Camera {
        yaw: 0.4,
        ..Camera::default()
    };
    let flags = match stages {
        Some(list) => {
            let mut f = [false; N];
            for tok in list.split(',') {
                if let Ok(i) = tok.trim().parse::<usize>() {
                    if i < N {
                        pipeline::enable(&mut f, i);
                    }
                }
            }
            f
        }
        None => pipeline::default_flags(model.has_normal_map, model.has_specular),
    };
    render::render(&model, &cam, &flags, &mut fb);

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
        let path = args.get(3).map(String::as_str).unwrap_or("models/girlobj");
        let stages = args.get(4).map(String::as_str);
        return run_render_test(out, path, stages);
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
                // The "Open folder..." button (a real child control).
                let instance = GetModuleHandleW(None).unwrap_or_default();
                let _ = CreateWindowExW(
                    WINDOW_EX_STYLE::default(),
                    w!("BUTTON"),
                    w!("Open folder..."),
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
                // Auto-load the bundled sample folder so the window isn't empty.
                if let Some(s) = state_from(hwnd) {
                    let sample = PathBuf::from("models/girlobj");
                    if sample.exists() {
                        s.load_path(&sample);
                    } else {
                        s.set_title(
                            "Software Renderer  -  click 'Open folder...' to load a model",
                        );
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
                    if let Some(path) = open_folder_dialog(hwnd) {
                        if let Some(s) = state_from(hwnd) {
                            s.load_path(&path);
                            s.invalidate();
                        }
                    }
                }
                LRESULT(0)
            }
            WM_LBUTTONDOWN => {
                if let Some(s) = state_from(hwnd) {
                    let (x, y) = mouse_xy(lparam);
                    // A click in the menu toggles a stage rather than rotating.
                    if let Some(i) = s.menu_hit(x, y) {
                        pipeline::toggle(&mut s.flags, i, s.has_nm, s.has_spec);
                        s.invalidate();
                    } else {
                        s.left_down = true;
                        s.last_mouse = (x, y);
                        SetCapture(hwnd);
                    }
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
                    s.draw_menu(hdc);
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

/// Folder chooser via the classic shell browse dialog. Returns the selected
/// directory, or None if the user cancelled.
fn open_folder_dialog(hwnd: HWND) -> Option<PathBuf> {
    unsafe {
        let title = to_wide("Select a model folder (all .obj files inside are loaded)");
        let mut display = [0u16; 260];
        let bi = BROWSEINFOW {
            hwndOwner: hwnd,
            pidlRoot: std::ptr::null_mut(),
            pszDisplayName: PWSTR(display.as_mut_ptr()),
            lpszTitle: PCWSTR(title.as_ptr()),
            ulFlags: BIF_RETURNONLYFSDIRS,
            lpfn: None,
            lParam: LPARAM(0),
            iImage: 0,
        };
        let pidl = SHBrowseForFolderW(&bi);
        if pidl.is_null() {
            return None;
        }
        let mut path = [0u16; 260];
        let ok = SHGetPathFromIDListW(pidl, &mut path);
        CoTaskMemFree(Some(pidl as *const _));
        if !ok.as_bool() {
            return None;
        }
        let len = path.iter().position(|&c| c == 0).unwrap_or(path.len());
        Some(PathBuf::from(OsString::from_wide(&path[..len])))
    }
}
