//! Image decoding with pure-Rust codecs (PNG, JPEG, GIF, BMP, TIFF, WebP).

use std::io::Cursor;

use image::{DynamicImage, ImageDecoder, ImageError, ImageFormat, ImageReader, Limits};

use crate::{Error, Image, MAX_PIXELS};

const SUPPORTED: [ImageFormat; 6] = [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::Gif, ImageFormat::Bmp, ImageFormat::Tiff, ImageFormat::WebP];

/// ISO-BMFF images (AVIF, HEIF/HEIC) are recognised so that they fail with
/// [`Error::Unsupported`] rather than a decode error.
fn isobmff_brand(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return None;
    }
    match &bytes[8..12] {
        b"avif" | b"avis" => Some("AVIF"),
        b"heic" | b"heix" | b"hevc" | b"hevx" | b"heim" | b"heis" | b"mif1" | b"msf1" => Some("HEIF"),
        _ => None,
    }
}

/// Decodes an image file held in memory to 8-bit RGB.
///
/// Supports PNG, JPEG, GIF (first frame), BMP, TIFF and WebP; other
/// formats (AVIF, HEIF, ...) fail with [`Error::Unsupported`]. Images with
/// more than [`MAX_PIXELS`] pixels fail with [`Error::TooLarge`] before
/// any pixel data is decoded. EXIF orientation (JPEG, TIFF, WebP, PNG) is
/// applied, 16-bit and float images are converted to 8 bits, grey to RGB,
/// and transparent images are composited over white.
pub fn decode_image(bytes: &[u8]) -> Result<Image, Error> {
    if let Some(name) = isobmff_brand(bytes) {
        return Err(Error::Unsupported(format!("{name} images are not supported")));
    }
    let format = image::guess_format(bytes).map_err(|_| Error::Unsupported("unknown image format".into()))?;
    if !SUPPORTED.contains(&format) || !format.reading_enabled() {
        return Err(Error::Unsupported(format!("{format:?} images are not supported")));
    }
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = Limits::default();
    // Enough for a MAX_PIXELS image with 16-bit RGBA samples.
    limits.max_alloc = Some(MAX_PIXELS * 8 + (64 << 20));
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(|e| map_err(e, None))?;
    let (width, height) = decoder.dimensions();
    if u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err(Error::TooLarge { width, height });
    }
    if width == 0 || height == 0 {
        return Err(Error::Decode("image has no pixels".into()));
    }
    let orientation = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder).map_err(|e| map_err(e, Some((width, height))))?;
    if let Some(o) = orientation {
        img.apply_orientation(o);
    }
    Ok(to_rgb(img))
}

fn map_err(e: ImageError, dims: Option<(u32, u32)>) -> Error {
    match e {
        ImageError::Unsupported(u) => Error::Unsupported(u.to_string()),
        ImageError::Limits(l) => match dims {
            Some((width, height)) => Error::TooLarge { width, height },
            None => Error::Decode(l.to_string()),
        },
        ImageError::IoError(io) => Error::Decode(io.to_string()),
        e => Error::Decode(e.to_string()),
    }
}

/// Converts any decoded image to RGB8; alpha is composited over white so
/// that dark text on a transparent background stays readable.
fn to_rgb(img: DynamicImage) -> Image {
    let (width, height) = (img.width(), img.height());
    let rgb = if img.color().has_alpha() {
        let rgba = img.into_rgba8().into_raw();
        let mut out = Vec::with_capacity(rgba.len() / 4 * 3);
        for px in rgba.chunks_exact(4) {
            let a = u32::from(px[3]);
            for &c in &px[..3] {
                out.push(((u32::from(c) * a + 255 * (255 - a) + 127) / 255) as u8);
            }
        }
        out
    } else {
        img.into_rgb8().into_raw()
    };
    Image { width, height, rgb }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageEncoder, RgbImage, Rgba, RgbaImage};

    /// A 5x3 test pattern with distinct colours per pixel.
    fn pattern() -> RgbImage {
        RgbImage::from_fn(5, 3, |x, y| image::Rgb([(x * 50) as u8, (y * 100) as u8, 200]))
    }

    fn encode(format: ImageFormat, img: &DynamicImage) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        img.write_to(&mut out, format).unwrap();
        out.into_inner()
    }

    fn assert_close(got: &Image, want: &RgbImage, tol: i32) {
        assert_eq!((got.width, got.height), want.dimensions());
        for (a, b) in got.rgb.iter().zip(want.as_raw()) {
            assert!((i32::from(*a) - i32::from(*b)).abs() <= tol, "{a} vs {b}");
        }
    }

    #[test]
    fn lossless_formats_roundtrip() {
        let want = pattern();
        let dynimg = DynamicImage::ImageRgb8(want.clone());
        for format in [ImageFormat::Png, ImageFormat::Bmp, ImageFormat::Tiff] {
            let got = decode_image(&encode(format, &dynimg)).unwrap_or_else(|e| panic!("{format:?}: {e}"));
            assert_close(&got, &want, 0);
        }
        // Lossless WebP stores RGBA; the alpha channel is opaque.
        let got = decode_image(&encode(ImageFormat::WebP, &DynamicImage::ImageRgba8(dynimg.to_rgba8()))).unwrap();
        assert_close(&got, &want, 0);
    }

    #[test]
    fn jpeg_and_gif() {
        // Flat colour survives JPEG and GIF quantisation almost exactly.
        let want = RgbImage::from_pixel(16, 8, image::Rgb([200, 60, 30]));
        let dynimg = DynamicImage::ImageRgb8(want.clone());
        assert_close(&decode_image(&encode(ImageFormat::Jpeg, &dynimg)).unwrap(), &want, 3);
        let gif = encode(ImageFormat::Gif, &DynamicImage::ImageRgba8(dynimg.to_rgba8()));
        assert_close(&decode_image(&gif).unwrap(), &want, 3);
    }

    #[test]
    fn grey_16bit_and_alpha() {
        let grey = image::ImageBuffer::<image::Luma<u16>, _>::from_pixel(2, 2, image::Luma([0x8080]));
        let got = decode_image(&encode(ImageFormat::Png, &DynamicImage::ImageLuma16(grey))).unwrap();
        assert_eq!(got.rgb, vec![0x80; 12]);
        // Transparent black over white -> white; half-transparent black -> mid grey.
        let rgba = RgbaImage::from_fn(2, 1, |x, _| if x == 0 { Rgba([0, 0, 0, 0]) } else { Rgba([0, 0, 0, 128]) });
        let got = decode_image(&encode(ImageFormat::Png, &DynamicImage::ImageRgba8(rgba))).unwrap();
        assert_eq!(got.rgb, vec![255, 255, 255, 127, 127, 127]);
    }

    #[test]
    fn exif_orientation_is_applied() {
        // A 2x1 JPEG (red, blue) tagged "rotate 90 CW" decodes as 1x2.
        let img = RgbImage::from_fn(16, 8, |x, _| if x < 8 { image::Rgb([255, 0, 0]) } else { image::Rgb([0, 0, 255]) });
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 95).write_image(img.as_raw(), 16, 8, image::ExtendedColorType::Rgb8).unwrap();
        // Minimal little-endian EXIF block with Orientation = 6.
        let mut exif = b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0".to_vec();
        let mut app1 = vec![0xFF, 0xE1];
        app1.extend_from_slice(&((exif.len() + 2) as u16).to_be_bytes());
        app1.append(&mut exif);
        let mut tagged = jpeg[..2].to_vec();
        tagged.extend_from_slice(&app1);
        tagged.extend_from_slice(&jpeg[2..]);
        let got = decode_image(&tagged).unwrap();
        assert_eq!((got.width, got.height), (8, 16));
        // Rotated clockwise: the left (red) half is now on top.
        assert!(got.rgb[0] > 200 && got.rgb[2] < 50, "{:?}", &got.rgb[..3]);
        let last = got.rgb.len() - 3;
        assert!(got.rgb[last] < 50 && got.rgb[last + 2] > 200);
    }

    #[test]
    fn rejects_unsupported_corrupt_and_huge() {
        let avif = b"\0\0\0\x1cftypavif\0\0\0\0avifmif1miaf";
        assert!(matches!(decode_image(avif), Err(Error::Unsupported(_))));
        assert!(matches!(decode_image(b"not an image at all"), Err(Error::Unsupported(_))));
        let mut png = encode(ImageFormat::Png, &DynamicImage::ImageRgb8(pattern()));
        png.truncate(png.len() - 20);
        assert!(matches!(decode_image(&png), Err(Error::Decode(_))));
        // A BMP header claiming 10000 x 10000 pixels (no pixel data needed).
        let mut bmp = Vec::new();
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&(54u32 + 3).to_le_bytes());
        bmp.extend_from_slice(&[0; 4]);
        bmp.extend_from_slice(&54u32.to_le_bytes());
        bmp.extend_from_slice(&40u32.to_le_bytes());
        bmp.extend_from_slice(&10_000i32.to_le_bytes());
        bmp.extend_from_slice(&10_000i32.to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&24u16.to_le_bytes());
        bmp.extend_from_slice(&[0; 24]);
        assert!(matches!(decode_image(&bmp), Err(Error::TooLarge { width: 10_000, height: 10_000 })));
    }
}
