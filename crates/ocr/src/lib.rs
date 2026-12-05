//! gy-ocr: cross-platform OCR for images in pure Rust.
//!
//! Text is detected and recognised with the open PaddleOCR PP-OCRv5 mobile
//! models (Apache-2.0) running on [`gy_infer`]; images are decoded with the
//! `image` crate's pure-Rust codecs. No C libraries and no platform OCR
//! APIs are involved, so the crate builds for every target `gy-infer`
//! supports.
//!
//! ```no_run
//! use std::path::Path;
//! let ocr = gy_ocr::Ocr::load(
//!     Path::new("PP-OCRv5_mobile_det/inference.onnx"),
//!     Path::new("PP-OCRv5_mobile_rec/inference.onnx"),
//!     Path::new("PP-OCRv5_mobile_rec/inference.yml"),
//!     2,
//! )?;
//! let img = gy_ocr::decode_image(&std::fs::read("scan.png")?)?;
//! let lines = ocr.recognize(&img)?;
//! println!("{}", gy_ocr::text_of(&lines));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Pipeline
//!
//! The standard PaddleOCR/RapidOCR pipeline (details, parameters and
//! measurements in `docs/ocr.md`):
//!
//! 1. Detection on the image scaled so that its shorter side is at most
//!    736 px (at least 64), sides rounded to multiples of 32, normalised
//!    with the ImageNet mean/std in BGR order; inputs over 1280 x 1280
//!    (long screenshots) run in overlapping tiles.
//! 2. DB post-processing: threshold 0.3, 8-connected components,
//!    minimum-area rectangles, mean-probability box score (>= 0.6), unclip
//!    by `area * 1.5 / perimeter`, scaled back to the image.
//! 3. A perspective crop of each box, rotated by 90 degrees when tall.
//! 4. Recognition 48 px high and at least 320 px wide, one crop per run,
//!    crops spread over the threads; CTC greedy decoding with the
//!    dictionary of the recogniser's `inference.yml`. Crops read with low
//!    confidence are read again upside down.
//! 5. Lines below a score of 0.5 are dropped and the rest sorted into
//!    reading order ([`text_of`]).

mod db;
mod decode;
mod error;
mod imgproc;
mod order;
mod rec;
mod yml;

use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use gy_infer::{Dim, Model, Options, Tensor};

pub use decode::decode_image;
pub use error::Error;
pub use order::text_of;

use db::DbParams;
use imgproc::Rgb;
use rec::RecConfig;

/// Largest image (in pixels) accepted by [`decode_image`] and
/// [`Ocr::recognize`]: 64 MP.
pub const MAX_PIXELS: u64 = 64 << 20;

/// An 8-bit RGB image, rows top to bottom, pixels interleaved.
#[derive(Clone, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    /// `width * height * 3` bytes.
    pub rgb: Vec<u8>,
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Image({}x{})", self.width, self.height)
    }
}

impl Image {
    /// Wraps an RGB buffer, checking its length and size.
    pub fn from_rgb(width: u32, height: u32, rgb: Vec<u8>) -> Result<Image, Error> {
        let img = Image { width, height, rgb };
        img.check()?;
        Ok(img)
    }

    fn check(&self) -> Result<(), Error> {
        let n = u64::from(self.width) * u64::from(self.height);
        if n > MAX_PIXELS {
            return Err(Error::TooLarge { width: self.width, height: self.height });
        }
        if n == 0 || self.rgb.len() as u64 != n * 3 {
            return Err(Error::Decode(format!("{}x{} image with {} bytes of RGB data", self.width, self.height, self.rgb.len())));
        }
        Ok(())
    }
}

/// Corners of a text box in image pixels, clockwise from top-left
/// (top-left, top-right, bottom-right, bottom-left).
pub type Quad = [(f32, f32); 4];

/// One recognised text line.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub text: String,
    /// Mean probability of the recognised characters (0..1).
    pub score: f32,
    /// The line's box (rotated or skewed for slanted text).
    pub quad: Quad,
}

/// Tunable parameters. The detection post-processing and normalisation
/// defaults are those of the PP-OCRv5 mobile detector's `inference.yml`
/// (which [`Ocr::load`] reads when it sits next to the model); input
/// sizing and batching are tuned for speed on CPUs (see `docs/ocr.md`).
#[derive(Clone, Debug)]
pub struct Params {
    /// Threads used by one [`Ocr::recognize`] call.
    pub threads: usize,
    /// The detector sees the image scaled so that its shorter side is at
    /// least `det_min_side` (small images are upscaled)...
    pub det_min_side: u32,
    /// ...and at most `det_max_short_side` (larger images are downscaled;
    /// the longer side is not limited, so long screenshots keep legible
    /// text)...
    pub det_max_short_side: u32,
    /// ...and at most `det_max_pixels` pixels; both sides are then rounded
    /// to multiples of 32.
    pub det_max_pixels: u64,
    /// Detector inputs with more than `det_tile`² pixels run in tiles of at
    /// most `det_tile` x `det_tile` (a multiple of 32, at least 256)
    /// overlapping by 128 px. The detector needs about 220 bytes per input
    /// pixel (~230 MB for 1312 x 736), so smaller tiles bound memory at the
    /// cost of some repeated work in the overlaps.
    pub det_tile: u32,
    /// Detector input normalisation (`NormalizeImage`), BGR channel order.
    pub det_mean: [f32; 3],
    pub det_std: [f32; 3],
    /// Probability threshold of the DB map (`PostProcess.thresh`).
    pub det_thresh: f32,
    /// Minimum mean probability of a box (`box_thresh`).
    pub det_box_thresh: f32,
    /// Box growth factor (`unclip_ratio`).
    pub det_unclip_ratio: f32,
    /// Maximum number of connected components examined (`max_candidates`).
    pub det_max_candidates: usize,
    /// Crops per recognition run. 1 (the default) is fastest on CPUs: no
    /// padding to the batch's widest crop, and activations stay in cache.
    pub rec_batch: usize,
    /// Widest recogniser input (pixels at 48 px height); longer lines are
    /// squeezed.
    pub rec_max_width: usize,
    /// Lines whose score is below this are dropped.
    pub rec_score_thresh: f32,
    /// Crops read with a score below this are read again rotated by 180
    /// degrees (upside-down text); that reading wins if it scores at least
    /// 0.85 and 0.1 more. 0 disables the retry.
    pub rec_flip_below: f32,
    /// Intermediate buffers the detector keeps between calls (bytes); the
    /// recogniser keeps a quarter of this per thread. See
    /// [`gy_infer::Options::keep_buffers`] and [`Ocr::release_buffers`].
    pub keep_buffers: usize,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            threads: 1,
            det_min_side: 64,
            det_max_short_side: 736,
            det_max_pixels: 8 << 20,
            det_tile: 1280,
            det_mean: [0.485, 0.456, 0.406],
            det_std: [0.229, 0.224, 0.225],
            det_thresh: 0.3,
            det_box_thresh: 0.6,
            det_unclip_ratio: 1.5,
            det_max_candidates: 1000,
            rec_batch: 1,
            rec_max_width: 3200,
            rec_score_thresh: 0.5,
            rec_flip_below: 0.8,
            keep_buffers: 32 << 20,
        }
    }
}

impl Params {
    /// Default parameters with `threads` threads.
    pub fn with_threads(threads: usize) -> Params {
        Params { threads: threads.max(1), ..Params::default() }
    }

    /// Overrides the DB post-processing and normalisation parameters with
    /// those of a detector `inference.yml` (`PostProcess` of a
    /// `DBPostProcess`, `NormalizeImage`). Other keys are ignored.
    pub fn read_det_yml(&mut self, path: &Path) -> Result<(), Error> {
        let src = std::fs::read_to_string(path)?;
        let doc = yml::parse(&src).map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        let post = doc.get("PostProcess").ok_or_else(|| Error::Config(format!("{}: no PostProcess section", path.display())))?;
        match post.get("name").and_then(yml::Yaml::as_str) {
            Some("DBPostProcess") => {}
            other => return Err(Error::Config(format!("{}: unsupported detection post-processing {other:?}", path.display()))),
        }
        let num = |v: Option<&yml::Yaml>, what: &str| -> Result<Option<f64>, Error> {
            match v {
                None => Ok(None),
                Some(v) => v.as_f64().map(Some).ok_or_else(|| Error::Config(format!("{}: {what} is not a number", path.display()))),
            }
        };
        if let Some(v) = num(post.get("thresh"), "thresh")? {
            self.det_thresh = v as f32;
        }
        if let Some(v) = num(post.get("box_thresh"), "box_thresh")? {
            self.det_box_thresh = v as f32;
        }
        if let Some(v) = num(post.get("unclip_ratio"), "unclip_ratio")? {
            self.det_unclip_ratio = v as f32;
        }
        if let Some(v) = num(post.get("max_candidates"), "max_candidates")? {
            self.det_max_candidates = v as usize;
        }
        let norm = doc.get("PreProcess").and_then(|p| p.get("transform_ops")).and_then(|o| o.find_op("NormalizeImage"));
        if let Some(norm) = norm {
            let triple = |key: &str| -> Result<Option<[f32; 3]>, Error> {
                let Some(seq) = norm.get(key).and_then(yml::Yaml::as_seq) else { return Ok(None) };
                let v: Vec<f32> = seq.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect();
                match v.as_slice() {
                    [a, b, c] => Ok(Some([*a, *b, *c])),
                    _ => Err(Error::Config(format!("{}: NormalizeImage.{key} needs three numbers", path.display()))),
                }
            };
            if let Some(m) = triple("mean")? {
                self.det_mean = m;
            }
            if let Some(s) = triple("std")? {
                self.det_std = s;
            }
            match norm.get("order").and_then(yml::Yaml::as_str) {
                None | Some("hwc") => {}
                Some(order) => return Err(Error::Config(format!("{}: unsupported NormalizeImage.order {order}", path.display()))),
            }
        }
        Ok(())
    }
}

/// A loaded OCR engine (detector + recogniser). `Ocr` is `Send + Sync`;
/// concurrent [`Ocr::recognize`] calls are independent.
pub struct Ocr {
    det: Model,
    rec: Model,
    cfg: RecConfig,
    params: Params,
}

impl std::fmt::Debug for Ocr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ocr").field("classes", &(self.cfg.dict.len() + 1)).field("params", &self.params).finish()
    }
}

impl Ocr {
    /// Loads the detector `det`, the recogniser `rec` and its configuration
    /// `rec_yml` (`inference.yml` with the character dictionary). If the
    /// detector's directory has an `inference.yml`, its post-processing and
    /// normalisation parameters are used.
    pub fn load(det: &Path, rec: &Path, rec_yml: &Path, threads: usize) -> Result<Ocr, Error> {
        let mut params = Params::with_threads(threads);
        let det_yml = det.with_file_name("inference.yml");
        if det_yml.is_file() {
            params.read_det_yml(&det_yml)?;
        }
        Self::load_with(det, rec, rec_yml, params)
    }

    /// Loads with explicit parameters (no detector `inference.yml` is read).
    pub fn load_with(det: &Path, rec: &Path, rec_yml: &Path, params: Params) -> Result<Ocr, Error> {
        let cfg = rec::read_rec_yml(rec_yml)?;
        let threads = params.threads.max(1);
        let det = Model::load_with(det, Options { threads, keep_buffers: params.keep_buffers, ..Options::default() })?;
        // Crops are recognised on `threads` threads in parallel, each run
        // single-threaded: faster than splitting one small run across threads.
        // Greedy CTC needs no normalised probabilities: the recogniser's
        // final softmax is skipped and applied only to the kept steps.
        let rec = Model::load_with(rec, Options { threads: 1, keep_buffers: params.keep_buffers / 4, output_logits: true })?;
        for (m, what, rank) in [(&det, "detector", 4), (&rec, "recogniser", 3)] {
            if m.inputs().len() != 1 || m.outputs().is_empty() {
                return Err(Error::Config(format!("{what} must have one input and an output")));
            }
            if m.outputs()[0].shape.as_ref().is_some_and(|s| s.len() != rank) {
                return Err(Error::Config(format!("{what} output must have rank {rank}")));
            }
        }
        if let Some(Dim::Fixed(c)) = rec.outputs()[0].shape.as_ref().and_then(|s| s.last()) {
            check_classes(*c, cfg.dict.len())?;
        }
        Ok(Ocr { det, rec, cfg, params: Params { threads, ..params } })
    }

    /// The parameters in use.
    pub fn params(&self) -> &Params {
        &self.params
    }

    /// Frees intermediate buffers kept between calls (e.g. when idle).
    pub fn release_buffers(&self) {
        self.det.release_buffers();
        self.rec.release_buffers();
    }

    /// Detects and recognises text; lines are returned in reading order
    /// (see [`text_of`]).
    pub fn recognize(&self, img: &Image) -> Result<Vec<Line>, Error> {
        let boxes = self.detect(img)?;
        let crops: Vec<Option<Rgb>> = boxes.iter().map(|(q, _)| crop(img, q)).collect();
        let mut texts = self.recognize_crops(&crops)?;
        // Upside-down text reads as low-confidence garbage: read such crops
        // again rotated by 180 degrees and keep the better reading.
        let retry: Vec<usize> = (0..crops.len()).filter(|&i| crops[i].is_some() && texts[i].1 < self.params.rec_flip_below).collect();
        if !retry.is_empty() {
            let flipped: Vec<Option<Rgb>> = retry.iter().map(|&i| crops[i].as_ref().map(imgproc::rot180)).collect();
            for (&i, again) in retry.iter().zip(self.recognize_crops(&flipped)?) {
                if again.1 >= FLIP_MIN_SCORE && again.1 > texts[i].1 + FLIP_MARGIN {
                    texts[i] = again;
                }
            }
        }
        let mut lines: Vec<Line> = Vec::new();
        for ((quad, _), (text, score)) in boxes.into_iter().zip(texts) {
            let text = text.trim();
            if score >= self.params.rec_score_thresh && !text.is_empty() {
                lines.push(Line { text: text.to_string(), score, quad });
            }
        }
        let quads: Vec<Quad> = lines.iter().map(|l| l.quad).collect();
        let mut slots: Vec<Option<Line>> = lines.into_iter().map(Some).collect();
        Ok(order::rows(&quads).into_iter().flatten().filter_map(|i| slots[i].take()).collect())
    }

    /// Text detection only: boxes (corners clockwise from top-left, in
    /// image pixels) with their detection scores, in no particular order.
    pub fn detect(&self, img: &Image) -> Result<Vec<(Quad, f32)>, Error> {
        img.check()?;
        let p = &self.params;
        let (sw, sh) = (img.width as usize, img.height as usize);
        let (dw, dh) = det_size(sw, sh, p.det_min_side as usize, p.det_max_short_side as usize, p.det_max_pixels as usize);
        let k = (sw / dw).min(sh / dh);
        let resized = if k >= 2 {
            let (small, w, h) = imgproc::shrink(&img.rgb, sw, sh, k);
            imgproc::resize(&small, w, h, dw, dh)
        } else {
            imgproc::resize(&img.rgb, sw, sh, dw, dh)
        };
        let mut prob = vec![0f32; dw * dh];
        let side = (p.det_tile as usize / 32 * 32).max(256);
        let (tw, th) = if dw * dh <= side * side { (dw, dh) } else { (dw.min(side), dh.min(side)) };
        for &ty in &tile_starts(dh, th) {
            for &tx in &tile_starts(dw, tw) {
                let input = det_input(&resized, dw, (tx, ty, tw, th), p.det_mean, p.det_std);
                let out = run_model(&self.det, input)?;
                let (_, tile) = out.into_iter().next().ok_or_else(|| Error::Config("detector returned nothing".into()))?;
                if tile.shape() != [1, 1, th, tw] {
                    return Err(Error::Config(format!("detector output shape {:?}, expected [1, 1, {th}, {tw}]", tile.shape())));
                }
                let tile = tile.as_f32().ok_or_else(|| Error::Config("detector output is not f32".into()))?;
                // Overlapping tiles keep the larger probability: every pixel
                // is at least DET_OVERLAP / 2 from the edge of some tile.
                for (y, row) in tile.chunks_exact(tw).enumerate() {
                    let dst = &mut prob[(ty + y) * dw + tx..][..tw];
                    for (d, &v) in dst.iter_mut().zip(row) {
                        *d = d.max(v);
                    }
                }
            }
        }
        drop(resized);
        let db = DbParams { thresh: p.det_thresh, box_thresh: p.det_box_thresh, unclip_ratio: p.det_unclip_ratio, max_candidates: p.det_max_candidates };
        Ok(db::boxes_from_map(&prob, dw, dh, sw, sh, &db))
    }

    /// Recognises crops (`None` = empty crop) in batches of crops with
    /// similar aspect ratios, widest batches first, on `threads` threads;
    /// returns text and score per crop.
    fn recognize_crops(&self, crops: &[Option<Rgb>]) -> Result<Vec<(String, f32)>, Error> {
        let ratio = |c: &Option<Rgb>| c.as_ref().map_or(0.0, |c| c.w as f32 / c.h as f32);
        let mut order: Vec<usize> = (0..crops.len()).filter(|&i| crops[i].is_some()).collect();
        order.sort_by(|&a, &b| ratio(&crops[b]).total_cmp(&ratio(&crops[a])));
        let batches: Vec<&[usize]> = order.chunks(self.params.rec_batch.max(1)).collect();
        let results = Mutex::new(vec![(String::new(), 0.0); crops.len()]);
        let next = AtomicUsize::new(0);
        let work = || -> Result<(), Error> {
            loop {
                let Some(batch) = batches.get(next.fetch_add(1, Ordering::Relaxed)) else { return Ok(()) };
                let decoded = self.recognize_batch(batch.iter().map(|&i| crops[i].as_ref().expect("filtered")))?;
                let mut r = results.lock().unwrap_or_else(|e| e.into_inner());
                for (&i, d) in batch.iter().zip(decoded) {
                    r[i] = d;
                }
            }
        };
        let workers = self.params.threads.min(batches.len()).max(1);
        std::thread::scope(|s| {
            let handles: Vec<_> = (1..workers).map(|_| s.spawn(work)).collect();
            let mut res = work();
            for h in handles {
                res = res.and(h.join().unwrap_or_else(|_| Err(Error::Internal("recognition thread panicked".into()))));
            }
            res
        })?;
        Ok(results.into_inner().unwrap_or_else(|e| e.into_inner()))
    }

    fn recognize_batch<'a>(&self, crops: impl Iterator<Item = &'a Rgb> + Clone) -> Result<Vec<(String, f32)>, Error> {
        let (h, n) = (self.cfg.height, crops.clone().count());
        let w = rec::batch_width(crops.clone().map(|c| c.w as f32 / c.h as f32), h, self.cfg.width, self.params.rec_max_width);
        let slot = 3 * h * w;
        let mut data = vec![0f32; n * slot];
        for (c, dst) in crops.zip(data.chunks_exact_mut(slot)) {
            rec::fill_input(c, h, w, dst);
        }
        let input = Tensor::F32 { shape: vec![n, 3, h, w], data };
        let out = run_model(&self.rec, input)?;
        let (name, probs) = out.into_iter().next().ok_or_else(|| Error::Config("recogniser returned nothing".into()))?;
        let logits = self.rec.returns_logits(&name);
        let shape = probs.shape().to_vec();
        if shape.len() != 3 || shape[0] != n {
            return Err(Error::Config(format!("recogniser output shape {shape:?}")));
        }
        check_classes(shape[2], self.cfg.dict.len())?;
        let probs = probs.into_f32().ok_or_else(|| Error::Config("recogniser output is not f32".into()))?;
        Ok(probs.chunks_exact(shape[1] * shape[2]).map(|p| rec::ctc_decode(p, shape[2], &self.cfg.dict, logits)).collect())
    }
}

/// Runs a single-input model. A panic inside the inference engine (a bug)
/// becomes [`Error::Internal`] instead of taking the caller down.
fn run_model(model: &Model, input: Tensor) -> Result<Vec<(String, Tensor)>, Error> {
    let name = model.inputs()[0].name.as_str();
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| model.run(&[(name, input)]))) {
        Ok(r) => Ok(r?),
        Err(p) => {
            let msg = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
            Err(Error::Internal(format!("inference panicked: {}", msg.unwrap_or_default())))
        }
    }
}

/// An upside-down reading replaces the original only if it is confident
/// and clearly better: short words often read as other words when rotated
/// ("Open" -> "uado" scores 0.99), but such crops score high upright and are
/// never retried; upside-down lines score about 0.4-0.6 as read and 0.95+
/// rotated.
const FLIP_MIN_SCORE: f32 = 0.85;
const FLIP_MARGIN: f32 = 0.1;

/// Classes are blank + dictionary (+ space when the model has one more).
fn check_classes(classes: usize, dict: usize) -> Result<(), Error> {
    if classes == dict + 1 || classes == dict + 2 {
        Ok(())
    } else {
        Err(Error::Config(format!("recogniser has {classes} classes but the dictionary has {dict} entries")))
    }
}

/// Overlap of detector tiles ([`Params::det_tile`]).
const DET_OVERLAP: usize = 128;

/// Start offsets of `tile`-long windows covering `0..n` with at least
/// `DET_OVERLAP` overlap; the last window ends at `n`. All offsets are
/// multiples of 32 when `n` and `tile` are.
fn tile_starts(n: usize, tile: usize) -> Vec<usize> {
    if n <= tile {
        return vec![0];
    }
    let step = tile.saturating_sub(DET_OVERLAP).max(32);
    let mut v: Vec<usize> = (0..).map(|i| i * step).take_while(|&s| s + tile < n).collect();
    v.push(n - tile);
    v
}

/// Detector input size: scaled so that the shorter side is at least
/// `min_side` and at most `max_short`, and the area at most `max_pixels`;
/// then both sides rounded to multiples of 32 (as PaddleOCR rounds), at
/// least 64 (gy-infer's PP-OCRv5 detector needs that: a 32-px-wide input
/// reaches a depthwise convolution with a 1-px map and panics).
fn det_size(w: usize, h: usize, min_side: usize, max_short: usize, max_pixels: usize) -> (usize, usize) {
    let (wf, hf) = (w as f64, h as f64);
    let short = wf.min(hf);
    let ratio = if short < min_side as f64 {
        min_side as f64 / short
    } else if short > max_short as f64 {
        max_short as f64 / short
    } else {
        1.0
    };
    let (mut rw, mut rh) = ((wf * ratio).trunc(), (hf * ratio).trunc());
    if rw * rh > max_pixels as f64 {
        let r = (max_pixels as f64 / (rw * rh)).sqrt();
        rw = (rw * r).trunc();
        rh = (rh * r).trunc();
    }
    let round32 = |v: f64| (((v / 32.0).round_ties_even() * 32.0) as usize).max(64);
    let (mut dw, mut dh) = (round32(rw), round32(rh));
    // Absurd aspect ratios: the 64 px minimum must not blow the budget.
    if dw * dh > max_pixels.max(64 * 64) {
        if dw > dh {
            dw = (max_pixels / dh / 32 * 32).max(64);
        } else {
            dh = (max_pixels / dw / 32 * 32).max(64);
        }
    }
    (dw, dh)
}

/// NCHW f32 detector input from the `(x, y, w, h)` region of an RGB image
/// `stride` pixels wide: channels in BGR order, `(v / 255 - mean) / std`.
fn det_input(rgb: &[u8], stride: usize, (x0, y0, w, h): (usize, usize, usize, usize), mean: [f32; 3], std: [f32; 3]) -> Tensor {
    let plane = w * h;
    let mut data = vec![0f32; 3 * plane];
    let lut: Vec<[f32; 256]> = (0..3)
        .map(|c| {
            let mut t = [0f32; 256];
            for (v, x) in t.iter_mut().enumerate() {
                *x = (v as f32 * (1.0 / 255.0) - mean[c]) / std[c];
            }
            t
        })
        .collect();
    let (b, rest) = data.split_at_mut(plane);
    let (g, r) = rest.split_at_mut(plane);
    for y in 0..h {
        let row = &rgb[((y0 + y) * stride + x0) * 3..][..w * 3];
        for (x, px) in row.chunks_exact(3).enumerate() {
            let i = y * w + x;
            b[i] = lut[0][px[2] as usize];
            g[i] = lut[1][px[1] as usize];
            r[i] = lut[2][px[0] as usize];
        }
    }
    Tensor::F32 { shape: vec![1, 3, h, w], data }
}

/// Perspective crop of a text box (PaddleOCR `get_rotate_crop_image`):
/// the patch is as wide as the box's longer horizontal side and as tall as
/// its longer vertical side; patches at least 1.5 times taller than wide
/// are rotated 90 degrees counter-clockwise.
fn crop(img: &Image, q: &Quad) -> Option<Rgb> {
    let d = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).hypot(a.1 - b.1);
    let w = d(q[0], q[1]).max(d(q[2], q[3])) as usize;
    let h = d(q[0], q[3]).max(d(q[1], q[2])) as usize;
    if w == 0 || h == 0 {
        return None;
    }
    let c = imgproc::warp_crop(&img.rgb, img.width as usize, img.height as usize, *q, w, h)?;
    Some(if h as f32 / w as f32 >= 1.5 { imgproc::rot90_ccw(&c) } else { c })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn det_sizes() {
        const MP: usize = 8 << 20;
        // A 1920x1080 screenshot: shorter side 736 (1308 rounds to 1312).
        assert_eq!(det_size(1920, 1080, 64, 736, MP), (1312, 736));
        // Small images keep their size or are upscaled to a 64 px shorter
        // side (400 / 32 = 12.5 rounds to 12, like Python's round()).
        assert_eq!(det_size(640, 480, 64, 736, MP), (640, 480));
        assert_eq!(det_size(200, 32, 64, 736, MP), (384, 64));
        // Long screenshots keep their scale along the long side.
        assert_eq!(det_size(1080, 8000, 64, 736, MP), (736, 5440));
        // The pixel budget applies after the side limits.
        assert_eq!(det_size(4000, 30000, 64, 736, MP), (736, 5504));
        assert_eq!(det_size(4000, 30000, 64, 736, 1 << 20), (384, 2720));
        // Extreme aspect ratios stay within the budget and >= 64.
        assert_eq!(det_size(5000, 10, 64, 736, MP), (32000, 64));
        assert_eq!(det_size(1_000_000, 10, 64, 736, MP), (131_072, 64));
        assert_eq!(det_size(48, 80, 16, 736, MP), (64, 64));
    }

    #[test]
    fn tiles_cover_with_overlap() {
        assert_eq!(tile_starts(736, 1280), [0]);
        assert_eq!(tile_starts(1280, 1280), [0]);
        assert_eq!(tile_starts(1312, 1280), [0, 32]);
        assert_eq!(tile_starts(5440, 1280), [0, 1152, 2304, 3456, 4160]);
        for n in (64..5000).step_by(32) {
            let tile = n.min(1280);
            let t = tile_starts(n, tile);
            assert_eq!(t[0], 0);
            assert_eq!(t.last().unwrap() + tile, n);
            assert!(t.windows(2).all(|w| w[1] > w[0] && w[1] - w[0] <= 1280 - DET_OVERLAP && w[1] % 32 == 0));
        }
    }

    #[test]
    fn det_input_is_bgr_normalised() {
        // A 3x1 image (red, blue, white); the region skips the first pixel.
        let t = det_input(&[255, 0, 0, 0, 0, 255, 255, 255, 255], 3, (1, 0, 2, 1), [0.5; 3], [0.5; 3]);
        let Tensor::F32 { shape, data } = t else { panic!() };
        assert_eq!(shape, [1, 3, 1, 2]);
        // Blue plane: blue -> 1, white -> 1; red plane: blue -> -1.
        assert_eq!(&data[0..2], &[1.0, 1.0]);
        assert_eq!(&data[4..6], &[-1.0, 1.0]);
    }

    #[test]
    fn image_checks() {
        assert!(Image::from_rgb(2, 2, vec![0; 12]).is_ok());
        assert!(matches!(Image::from_rgb(2, 2, vec![0; 11]), Err(Error::Decode(_))));
        assert!(matches!(Image::from_rgb(0, 2, vec![]), Err(Error::Decode(_))));
        assert!(matches!(Image::from_rgb(1 << 14, 1 << 14, vec![]), Err(Error::TooLarge { .. })));
    }

    #[test]
    fn crops_rotate_tall_boxes() {
        let img = Image::from_rgb(20, 40, (0..20 * 40 * 3).map(|i| (i % 251) as u8).collect()).unwrap();
        let c = crop(&img, &[(2.0, 2.0), (12.0, 2.0), (12.0, 32.0), (2.0, 32.0)]).unwrap();
        assert_eq!((c.w, c.h), (30, 10));
        let c = crop(&img, &[(2.0, 2.0), (12.0, 2.0), (12.0, 10.0), (2.0, 10.0)]).unwrap();
        assert_eq!((c.w, c.h), (10, 8));
    }

    #[test]
    fn ocr_is_send_and_sync() {
        fn check<T: Send + Sync>() {}
        check::<Ocr>();
    }
}
