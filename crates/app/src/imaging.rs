//! Pixels in and out with WIC: image previews (decoded on the preview
//! worker, scaled to the pane, EXIF orientation applied), PNG files
//! (screenshots, window captures, the self-test's corpus) and window
//! captures for the self-test.

use crate::model;
use windows::Win32::Foundation::{E_FAIL, GENERIC_READ, HWND, LPARAM, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::Graphics::Imaging::*;
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, IStream};
use windows::Win32::UI::WindowsAndMessaging::{GW_CHILD, GW_HWNDNEXT, GetClientRect, GetWindow, GetWindowRect, IsWindowVisible, SendMessageW, WM_PRINT, WM_PRINTCLIENT};
use windows::core::{Error, HSTRING, Interface, PROPVARIANT, Result, w};

/// Most pixels a preview decodes (larger images are not previewed).
const MAX_SOURCE_PIXELS: u64 = 160_000_000;
/// Previews never enlarge an image beyond this factor.
pub const MAX_UPSCALE: f32 = 2.0;

/// Premultiplied BGRA pixels, rows `width * 4` bytes apart.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pixels {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl Pixels {
    /// `[b, g, r, a]` at `(x, y)`.
    pub fn at(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let i = ((y * self.width + x) * 4) as usize;
        self.data.get(i..i + 4).map(|p| [p[0], p[1], p[2], p[3]])
    }
}

/// A decoded preview image: pixels at display size plus the source size.
#[derive(Clone, Debug, Default)]
pub struct Decoded {
    pub pixels: Pixels,
    pub source: (u32, u32),
}

fn fail(msg: impl std::fmt::Display) -> Error {
    Error::new(E_FAIL, msg.to_string())
}

pub fn wic() -> Result<IWICImagingFactory> {
    // SAFETY: plain COM creation (COM is initialised on every thread that calls this).
    unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER) }
}

/// The EXIF orientation (1–8) of a frame, when it has one.
fn orientation(frame: &IWICBitmapFrameDecode) -> Option<u16> {
    // SAFETY: COM calls on a local frame; the PROPVARIANT owns its value.
    unsafe {
        let reader = frame.GetMetadataQueryReader().ok()?;
        for name in [w!("/app1/ifd/{ushort=274}"), w!("/ifd/{ushort=274}")] {
            let mut v = PROPVARIANT::default();
            if reader.GetMetadataByName(name, &mut v).is_ok()
                && let Ok(o) = u16::try_from(&v)
            {
                return Some(o);
            }
        }
        None
    }
}

fn transform_of(orientation: u16) -> WICBitmapTransformOptions {
    match orientation {
        2 => WICBitmapTransformFlipHorizontal,
        3 => WICBitmapTransformRotate180,
        4 => WICBitmapTransformFlipVertical,
        5 => WICBitmapTransformOptions(WICBitmapTransformRotate90.0 | WICBitmapTransformFlipHorizontal.0),
        6 => WICBitmapTransformRotate90,
        7 => WICBitmapTransformOptions(WICBitmapTransformRotate270.0 | WICBitmapTransformFlipHorizontal.0),
        8 => WICBitmapTransformRotate270,
        _ => WICBitmapTransformRotate0,
    }
}

/// Decode the first frame of an image file, upright, scaled to fit a
/// `box_w`×`box_h` pixel box (aspect kept, at most [`MAX_UPSCALE`]×).
/// Runs on the preview worker (COM initialised there).
pub fn decode_scaled(path: &str, box_w: f32, box_h: f32) -> Result<Decoded> {
    let wic = wic()?;
    // SAFETY: COM objects created and used locally; buffers sized from the
    // sizes passed to CopyPixels.
    unsafe {
        let decoder = wic.CreateDecoderFromFilename(&HSTRING::from(path), None, GENERIC_READ, WICDecodeMetadataCacheOnDemand)?;
        let frame = decoder.GetFrame(0)?;
        let (mut w, mut h) = (0u32, 0u32);
        frame.GetSize(&mut w, &mut h)?;
        if w == 0 || h == 0 {
            return Err(fail("empty image"));
        }
        if w as u64 * h as u64 > MAX_SOURCE_PIXELS {
            return Err(fail(format!("{w}×{h} pixels is too large to preview")));
        }
        let mut source: IWICBitmapSource = frame.cast()?;
        let transform = orientation(&frame).map(transform_of).unwrap_or(WICBitmapTransformRotate0);
        if transform != WICBitmapTransformRotate0 {
            let rot = wic.CreateBitmapFlipRotator()?;
            rot.Initialize(&source, transform)?;
            source = rot.cast()?;
            source.GetSize(&mut w, &mut h)?;
        }
        let (tw, th) = model::fit_image(w, h, box_w, box_h, MAX_UPSCALE);
        if (tw, th) != (w, h) {
            let scaler = wic.CreateBitmapScaler()?;
            let mode = if tw < w { WICBitmapInterpolationModeFant } else { WICBitmapInterpolationModeLinear };
            scaler.Initialize(&source, tw, th, mode)?;
            source = scaler.cast()?;
        }
        let conv = wic.CreateFormatConverter()?;
        conv.Initialize(&source, &GUID_WICPixelFormat32bppPBGRA, WICBitmapDitherTypeNone, None, 0.0, WICBitmapPaletteTypeMedianCut)?;
        let stride = tw * 4;
        let mut data = vec![0u8; (stride * th) as usize];
        conv.CopyPixels(std::ptr::null(), stride, &mut data)?;
        Ok(Decoded { pixels: Pixels { width: tw, height: th, data }, source: (w, h) })
    }
}

/// Encode a WIC bitmap source as a PNG file.
pub fn save_png(wic: &IWICImagingFactory, source: &IWICBitmapSource, out: &str) -> Result<()> {
    // SAFETY: COM objects created and used locally on this thread.
    unsafe {
        let (mut w, mut h) = (0u32, 0u32);
        source.GetSize(&mut w, &mut h)?;
        let mut fmt = source.GetPixelFormat()?;
        let stream = wic.CreateStream()?;
        stream.InitializeFromFilename(&HSTRING::from(out), 0x4000_0000 /* GENERIC_WRITE */)?;
        let encoder = wic.CreateEncoder(&GUID_ContainerFormatPng, std::ptr::null())?;
        encoder.Initialize(&stream.cast::<IStream>()?, WICBitmapEncoderNoCache)?;
        let mut frame: Option<IWICBitmapFrameEncode> = None;
        encoder.CreateNewFrame(&mut frame, std::ptr::null_mut())?;
        let frame = frame.ok_or_else(|| fail("no PNG frame"))?;
        frame.Initialize(None)?;
        frame.SetSize(w, h)?;
        frame.SetPixelFormat(&mut fmt)?;
        frame.WriteSource(source, std::ptr::null())?;
        frame.Commit()?;
        encoder.Commit()
    }
}

/// Write BGRA pixels (alpha ignored) as a PNG file.
pub fn write_png(out: &str, px: &Pixels) -> Result<()> {
    let wic = wic()?;
    // SAFETY: the WIC bitmap copies the buffer, which outlives the call.
    let bmp = unsafe { wic.CreateBitmapFromMemory(px.width, px.height, &GUID_WICPixelFormat32bppBGR, px.width * 4, &px.data)? };
    save_png(&wic, &bmp.cast()?, out)
}

/// What a window shows: it draws itself into a memory bitmap
/// (`WM_PRINTCLIENT`, our Direct2D path), its child controls through
/// `WM_PRINT` at their positions. Works for hidden windows too.
pub fn window_pixels(hwnd: HWND) -> Result<Pixels> {
    const PRF_CHECKVISIBLE: isize = 0x1;
    const PRF_NONCLIENT: isize = 0x2;
    const PRF_CLIENT: isize = 0x4;
    const PRF_ERASEBKGND: isize = 0x8;
    const PRF_CHILDREN: isize = 0x10;
    // SAFETY: GDI objects created, used and released here; the windows are
    // ours (this thread); the DIB's bits live until DeleteObject.
    unsafe {
        let mut rc = RECT::default();
        GetClientRect(hwnd, &mut rc)?;
        let (w, h) = ((rc.right - rc.left).max(1), (rc.bottom - rc.top).max(1));
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // top-down
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mem = CreateCompatibleDC(None);
        let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
        let dib = match CreateDIBSection(mem, &bmi, DIB_RGB_COLORS, &mut bits, None, 0) {
            Ok(b) => b,
            Err(e) => {
                let _ = DeleteDC(mem);
                return Err(e);
            }
        };
        let old = SelectObject(mem, dib);
        SendMessageW(hwnd, WM_PRINTCLIENT, WPARAM(mem.0 as usize), LPARAM(PRF_CLIENT | PRF_ERASEBKGND));
        let mut child = GetWindow(hwnd, GW_CHILD).unwrap_or_default();
        while !child.0.is_null() {
            if IsWindowVisible(child).as_bool() {
                let mut cr = RECT::default();
                let _ = GetWindowRect(child, &mut cr);
                let mut pt = POINT { x: cr.left, y: cr.top };
                let _ = windows::Win32::Graphics::Gdi::ScreenToClient(hwnd, &mut pt);
                let mut prev = POINT::default();
                let _ = SetViewportOrgEx(mem, pt.x, pt.y, Some(&mut prev));
                SendMessageW(child, WM_PRINT, WPARAM(mem.0 as usize), LPARAM(PRF_CHECKVISIBLE | PRF_NONCLIENT | PRF_CLIENT | PRF_ERASEBKGND | PRF_CHILDREN));
                let _ = SetViewportOrgEx(mem, prev.x, prev.y, None);
            }
            child = GetWindow(child, GW_HWNDNEXT).unwrap_or_default();
        }
        let _ = GdiFlush();
        let len = (w * h * 4) as usize;
        let data = std::slice::from_raw_parts(bits as *const u8, len).to_vec();
        SelectObject(mem, old);
        let _ = DeleteObject(dib);
        let _ = DeleteDC(mem);
        Ok(Pixels { width: w as u32, height: h as u32, data })
    }
}

/// Capture a window (see [`window_pixels`]) into a PNG file.
pub fn capture_window(hwnd: HWND, out: &str) -> Result<()> {
    write_png(out, &window_pixels(hwnd)?)
}
