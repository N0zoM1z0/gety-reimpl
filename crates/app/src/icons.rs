//! Shell file-type icons as Direct2D bitmaps, looked up by extension only
//! (no disk access), cached by system image-list index and recreated with
//! the render target.

use crate::render::IconSource;
use crate::util::WStr;
use std::collections::HashMap;
use windows::Win32::Graphics::Direct2D::{ID2D1Bitmap, ID2D1RenderTarget};
use windows::Win32::Graphics::Imaging::*;
use windows::Win32::Storage::FileSystem::{FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_NORMAL};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::UI::Controls::{IImageList, ILD_TRANSPARENT};
use windows::Win32::UI::Shell::{SHFILEINFOW, SHGFI_SYSICONINDEX, SHGFI_USEFILEATTRIBUTES, SHGetFileInfoW, SHGetImageList, SHIL_EXTRALARGE};
use windows::Win32::UI::WindowsAndMessaging::DestroyIcon;

pub struct Icons {
    wic: Option<IWICImagingFactory>,
    list: Option<IImageList>,
    by_index: HashMap<i32, Option<ID2D1Bitmap>>,
    by_key: HashMap<String, Option<i32>>,
    /// Identity of the render target the bitmaps belong to.
    target: usize,
}

impl Icons {
    pub fn new() -> Icons {
        // SAFETY: COM is initialised on this thread at startup.
        let wic = unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).ok() };
        // SAFETY: plain query of the shared system image list.
        let list = unsafe { SHGetImageList::<IImageList>(SHIL_EXTRALARGE as i32).ok() };
        Icons { wic, list, by_index: HashMap::new(), by_key: HashMap::new(), target: 0 }
    }

    /// Drop the bitmaps (the render target is going away).
    pub fn release(&mut self) {
        self.by_index.clear();
        self.target = 0;
    }

    /// Look up (and cache) the image-list index of a type ahead of use.
    pub fn prefetch(&mut self, ext: &str, is_dir: bool) {
        let _ = self.index_for(ext, is_dir);
    }

    fn index_for(&mut self, ext: &str, is_dir: bool) -> Option<i32> {
        let key = if is_dir { "<folder>".to_string() } else { format!(".{ext}") };
        if let Some(i) = self.by_key.get(&key) {
            return *i;
        }
        let (query, attrs) = if is_dir { ("folder".to_string(), FILE_ATTRIBUTE_DIRECTORY) } else { (format!("file{key}"), FILE_ATTRIBUTE_NORMAL) };
        let q = WStr::new(&query);
        let mut sfi = SHFILEINFOW::default();
        // SAFETY: sfi is sized as declared; USEFILEATTRIBUTES means no disk access.
        let ok = unsafe { SHGetFileInfoW(q.pcwstr(), attrs, Some(&mut sfi), std::mem::size_of::<SHFILEINFOW>() as u32, SHGFI_SYSICONINDEX | SHGFI_USEFILEATTRIBUTES) };
        let index = (ok != 0).then_some(sfi.iIcon);
        self.by_key.insert(key, index);
        index
    }

    fn bitmap(&self, rt: &ID2D1RenderTarget, index: i32) -> Option<ID2D1Bitmap> {
        let (wic, list) = (self.wic.as_ref()?, self.list.as_ref()?);
        // SAFETY: the icon handle is destroyed after conversion; COM objects are local.
        unsafe {
            let hicon = list.GetIcon(index, ILD_TRANSPARENT.0).ok()?;
            let result = (|| -> windows::core::Result<ID2D1Bitmap> {
                let bmp = wic.CreateBitmapFromHICON(hicon)?;
                let conv = wic.CreateFormatConverter()?;
                conv.Initialize(&bmp, &GUID_WICPixelFormat32bppPBGRA, WICBitmapDitherTypeNone, None, 0.0, WICBitmapPaletteTypeMedianCut)?;
                rt.CreateBitmapFromWicBitmap(&conv, None)
            })();
            let _ = DestroyIcon(hicon);
            result.ok()
        }
    }
}

impl IconSource for Icons {
    fn icon(&mut self, rt: &ID2D1RenderTarget, ext: &str, is_dir: bool) -> Option<ID2D1Bitmap> {
        let id = windows::core::Interface::as_raw(rt) as usize;
        if id != self.target {
            self.by_index.clear();
            self.target = id;
        }
        let index = self.index_for(ext, is_dir)?;
        if let Some(b) = self.by_index.get(&index) {
            return b.clone();
        }
        let b = self.bitmap(rt, index);
        self.by_index.insert(index, b.clone());
        b
    }
}
