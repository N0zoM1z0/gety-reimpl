//! Pixel operations on interleaved RGB8 buffers: resizing (OpenCV
//! `INTER_LINEAR` sampling), integer box shrinking, perspective crops and
//! 90-degree rotation.

/// An owned RGB8 raster used for intermediate images.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rgb {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

/// Source index and weight of the second tap for each destination
/// coordinate, with OpenCV's half-pixel mapping and edge clamping.
fn linear_taps(src: usize, dst: usize) -> Vec<(usize, usize, f32)> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5).max(0.0);
            let i = f.floor() as usize;
            if i + 1 >= src {
                (src - 1, src - 1, 0.0)
            } else {
                (i, i + 1, (f - i as f64) as f32)
            }
        })
        .collect()
}

/// Bilinear resize of an RGB8 image (`cv2.resize(..., INTER_LINEAR)`
/// sampling, results rounded to the nearest integer).
pub(crate) fn resize(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let xs = linear_taps(sw, dw);
    let ys = linear_taps(sh, dh);
    let mut out = vec![0u8; dw * dh * 3];
    // Horizontal pass per needed source row, cached for the two rows in use.
    let mut rows: [(usize, Vec<f32>); 2] = [(usize::MAX, vec![0.0; dw * 3]), (usize::MAX, vec![0.0; dw * 3])];
    let hpass = |y: usize, buf: &mut [f32]| {
        let row = &src[y * sw * 3..(y + 1) * sw * 3];
        for (x, &(x0, x1, wx)) in xs.iter().enumerate() {
            for c in 0..3 {
                let a = f32::from(row[x0 * 3 + c]);
                let b = f32::from(row[x1 * 3 + c]);
                buf[x * 3 + c] = a + (b - a) * wx;
            }
        }
    };
    for (y, &(y0, y1, wy)) in ys.iter().enumerate() {
        if rows[0].0 != y0 {
            if rows[1].0 == y0 {
                rows.swap(0, 1);
            } else {
                hpass(y0, &mut rows[0].1);
                rows[0].0 = y0;
            }
        }
        if rows[1].0 != y1 {
            hpass(y1, &mut rows[1].1);
            rows[1].0 = y1;
        }
        let (r0, r1) = (&rows[0].1, &rows[1].1);
        let dst = &mut out[y * dw * 3..(y + 1) * dw * 3];
        for i in 0..dw * 3 {
            let v = r0[i] + (r1[i] - r0[i]) * wy;
            dst[i] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Shrinks by an integer factor `k` with a box filter (the mean of each
/// `k x k` block; partial blocks at the right/bottom edge are averaged over
/// their pixels). Used before bilinear resizing when downscaling by 2x or
/// more, which bilinear sampling alone would alias.
pub(crate) fn shrink(src: &[u8], sw: usize, sh: usize, k: usize) -> (Vec<u8>, usize, usize) {
    let (dw, dh) = (sw.div_ceil(k), sh.div_ceil(k));
    let mut out = vec![0u8; dw * dh * 3];
    let mut acc = vec![0u32; dw * 3];
    for by in 0..dh {
        acc.iter_mut().for_each(|a| *a = 0);
        let y_end = ((by + 1) * k).min(sh);
        let rows = y_end - by * k;
        for y in by * k..y_end {
            let row = &src[y * sw * 3..(y + 1) * sw * 3];
            for (x, px) in row.chunks_exact(3).enumerate() {
                let b = x / k * 3;
                acc[b] += u32::from(px[0]);
                acc[b + 1] += u32::from(px[1]);
                acc[b + 2] += u32::from(px[2]);
            }
        }
        for bx in 0..dw {
            let n = (rows * (((bx + 1) * k).min(sw) - bx * k)) as u32;
            for c in 0..3 {
                out[(by * dw + bx) * 3 + c] = ((acc[bx * 3 + c] + n / 2) / n) as u8;
            }
        }
    }
    (out, dw, dh)
}

/// Solves the 3x3 homography (h33 = 1) mapping `from[i]` to `to[i]`
/// (`cv2.getPerspectiveTransform`). `None` for degenerate quads.
pub(crate) fn homography(from: [(f64, f64); 4], to: [(f64, f64); 4]) -> Option<[f64; 9]> {
    let mut a = [[0f64; 9]; 8];
    for i in 0..4 {
        let ((x, y), (u, v)) = (from[i], to[i]);
        a[i] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u, u];
        a[i + 4] = [0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v, v];
    }
    // Gaussian elimination with partial pivoting.
    for col in 0..8 {
        let piv = (col..8).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        for r in 0..8 {
            if r != col {
                let f = a[r][col] / a[col][col];
                if f != 0.0 {
                    for c in col..9 {
                        a[r][c] -= f * a[col][c];
                    }
                }
            }
        }
    }
    let mut h = [0f64; 9];
    for i in 0..8 {
        h[i] = a[i][8] / a[i][i];
    }
    h[8] = 1.0;
    Some(h)
}

/// Crops the quadrilateral `quad` (top-left, top-right, bottom-right,
/// bottom-left) to an axis-aligned `w x h` patch with a perspective warp
/// and bilinear sampling, replicating the border (`cv2.warpPerspective`
/// with `BORDER_REPLICATE`, as PaddleOCR's `get_rotate_crop_image` but
/// bilinear instead of bicubic).
pub(crate) fn warp_crop(img: &[u8], iw: usize, ih: usize, quad: [(f32, f32); 4], w: usize, h: usize) -> Option<Rgb> {
    let dst = [(0.0, 0.0), (w as f64, 0.0), (w as f64, h as f64), (0.0, h as f64)];
    let src = quad.map(|(x, y)| (f64::from(x), f64::from(y)));
    // Map destination pixels back to the source.
    let m = homography(dst, src)?;
    let mut px = vec![0u8; w * h * 3];
    let (maxx, maxy) = ((iw - 1) as f32, (ih - 1) as f32);
    for y in 0..h {
        for x in 0..w {
            let (xf, yf) = (x as f64, y as f64);
            let z = m[6] * xf + m[7] * yf + m[8];
            let z = if z.abs() < 1e-12 { 0.0 } else { 1.0 / z };
            let sx = (((m[0] * xf + m[1] * yf + m[2]) * z) as f32).clamp(0.0, maxx);
            let sy = (((m[3] * xf + m[4] * yf + m[5]) * z) as f32).clamp(0.0, maxy);
            let (x0, y0) = (sx.floor() as usize, sy.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(iw - 1), (y0 + 1).min(ih - 1));
            let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
            let o = (y * w + x) * 3;
            for c in 0..3 {
                let p = |xx: usize, yy: usize| f32::from(img[(yy * iw + xx) * 3 + c]);
                let top = p(x0, y0) + (p(x1, y0) - p(x0, y0)) * fx;
                let bot = p(x0, y1) + (p(x1, y1) - p(x0, y1)) * fx;
                px[o + c] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Some(Rgb { w, h, px })
}

/// Rotates 90 degrees counter-clockwise (`np.rot90`).
pub(crate) fn rot90_ccw(img: &Rgb) -> Rgb {
    let (w, h) = (img.h, img.w);
    let mut px = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            // new(y, x) = old(x, W - 1 - y)
            let s = (x * img.w + (img.w - 1 - y)) * 3;
            px[(y * w + x) * 3..][..3].copy_from_slice(&img.px[s..s + 3]);
        }
    }
    Rgb { w, h, px }
}

/// Rotates 180 degrees.
pub(crate) fn rot180(img: &Rgb) -> Rgb {
    let mut px = Vec::with_capacity(img.px.len());
    for p in img.px.chunks_exact(3).rev() {
        px.extend_from_slice(p);
    }
    Rgb { w: img.w, h: img.h, px }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gray(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let mut v = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let g = f(x, y);
                v.extend_from_slice(&[g, g, g]);
            }
        }
        v
    }

    #[test]
    fn resize_matches_opencv_sampling() {
        // 4 -> 2 halves by averaging pairs (taps at 0.5 and 2.5).
        let src = gray(4, 1, |x, _| [0, 100, 200, 250][x]);
        assert_eq!(resize(&src, 4, 1, 2, 1), gray(2, 1, |x, _| [50, 225][x]));
        // 2 -> 4 upscales with clamped edges: taps -0.25(->0), 0.25, 0.75, 1.25(->1).
        let src = gray(2, 1, |x, _| [0, 100][x]);
        assert_eq!(resize(&src, 2, 1, 4, 1), gray(4, 1, |x, _| [0, 25, 75, 100][x]));
        // Vertical direction too.
        let src = gray(1, 2, |_, y| [0, 100][y]);
        assert_eq!(resize(&src, 1, 2, 1, 4), gray(1, 4, |_, y| [0, 25, 75, 100][y]));
        let src = gray(3, 3, |x, y| (x * 10 + y * 50) as u8);
        assert_eq!(resize(&src, 3, 3, 3, 3), src);
    }

    #[test]
    fn shrink_averages_blocks() {
        let src = gray(5, 3, |x, y| (x * 10 + y * 100) as u8);
        let (out, w, h) = shrink(&src, 5, 3, 2);
        assert_eq!((w, h), (3, 2));
        // Block (0,0): 0,10,100,110 -> 55; edge block (2,1): x=4,y=2 -> 240.
        assert_eq!(out[0], 55);
        assert_eq!(out[(w + 2) * 3], 240);
    }

    #[test]
    fn homography_and_crop() {
        // Identity-like crop of an axis-aligned rectangle.
        let img = gray(10, 8, |x, y| (x * 20 + y) as u8);
        let crop = warp_crop(&img, 10, 8, [(2.0, 1.0), (6.0, 1.0), (6.0, 4.0), (2.0, 4.0)], 4, 3).unwrap();
        assert_eq!(crop.px, gray(4, 3, |x, y| ((x + 2) * 20 + y + 1) as u8));
        // A quad listed from the right edge reads the image mirrored.
        let crop = warp_crop(&img, 10, 8, [(6.0, 1.0), (2.0, 1.0), (2.0, 4.0), (6.0, 4.0)], 4, 3).unwrap();
        assert_eq!(&crop.px[..3], &[121, 121, 121]);
        // Degenerate quads are rejected.
        assert!(homography([(0.0, 0.0); 4], [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]).is_none());
        // A projective map sends each corner where asked.
        let from = [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)];
        let to = [(3.0, 2.0), (15.0, 1.0), (14.0, 9.0), (2.0, 7.0)];
        let m = homography(from, to).unwrap();
        for (f, t) in from.iter().zip(&to) {
            let z = m[6] * f.0 + m[7] * f.1 + m[8];
            assert!(((m[0] * f.0 + m[1] * f.1 + m[2]) / z - t.0).abs() < 1e-9);
            assert!(((m[3] * f.0 + m[4] * f.1 + m[5]) / z - t.1).abs() < 1e-9);
        }
    }

    #[test]
    fn rotations() {
        // 3x2 image: [a b c; d e f] -> CCW -> [c f; b e; a d].
        let img = Rgb { w: 3, h: 2, px: gray(3, 2, |x, y| (y * 3 + x) as u8) };
        let r = rot90_ccw(&img);
        assert_eq!((r.w, r.h), (2, 3));
        assert_eq!(r.px.chunks(3).map(|p| p[0]).collect::<Vec<_>>(), [2, 5, 1, 4, 0, 3]);
        let r = rot180(&img);
        assert_eq!(r.px.chunks(3).map(|p| p[0]).collect::<Vec<_>>(), [5, 4, 3, 2, 1, 0]);
    }
}
