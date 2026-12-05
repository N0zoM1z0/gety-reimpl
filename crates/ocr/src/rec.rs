//! Text recognition: configuration (`inference.yml`), input preparation
//! and CTC greedy decoding.

use std::path::Path;

use crate::Error;
use crate::imgproc::{Rgb, resize};
use crate::yml::{self, Yaml};

/// What the recogniser's `inference.yml` provides.
#[derive(Clone, Debug)]
pub(crate) struct RecConfig {
    /// Input height (`RecResizeImg.image_shape[1]`, 48).
    pub height: usize,
    /// Minimum batch width (`RecResizeImg.image_shape[2]`, 320).
    pub width: usize,
    /// `PostProcess.character_dict`; class `i` (1-based) is `dict[i - 1]`.
    pub dict: Vec<String>,
}

pub(crate) fn read_rec_yml(path: &Path) -> Result<RecConfig, Error> {
    let src = std::fs::read_to_string(path)?;
    let doc = yml::parse(&src).map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
    let post = doc.get("PostProcess").ok_or_else(|| Error::Config("no PostProcess section".into()))?;
    match post.get("name").and_then(Yaml::as_str) {
        None | Some("CTCLabelDecode") => {}
        Some(name) => return Err(Error::Config(format!("unsupported recognition post-processing {name}"))),
    }
    let dict: Vec<String> = post
        .get("character_dict")
        .and_then(Yaml::as_seq)
        .ok_or_else(|| Error::Config("no PostProcess.character_dict".into()))?
        .iter()
        .map(|v| match v {
            Yaml::Str(s) => Ok(s.clone()),
            other => Err(Error::Config(format!("character_dict entry {other:?} is not a string"))),
        })
        .collect::<Result<_, _>>()?;
    if dict.is_empty() {
        return Err(Error::Config("empty character_dict".into()));
    }
    let shape: Option<Vec<usize>> = doc
        .get("PreProcess")
        .and_then(|p| p.get("transform_ops"))
        .and_then(|ops| ops.find_op("RecResizeImg"))
        .and_then(|op| op.get("image_shape"))
        .and_then(Yaml::as_seq)
        .map(|s| s.iter().filter_map(|v| v.as_f64().map(|f| f as usize)).collect());
    let (height, width) = match shape.as_deref() {
        Some([3, h, w]) if *h > 0 && *w > 0 => (*h, *w),
        None => (48, 320),
        Some(s) => return Err(Error::Config(format!("unsupported RecResizeImg.image_shape {s:?}"))),
    };
    Ok(RecConfig { height, width, dict })
}

/// Batch input width: the widest aspect ratio in the batch (at least the
/// configured width), capped at `max_width` (PaddleOCR `resize_norm_img`).
pub(crate) fn batch_width(ratios: impl Iterator<Item = f32>, height: usize, min_width: usize, max_width: usize) -> usize {
    let max_ratio = ratios.fold(min_width as f32 / height as f32, f32::max);
    ((height as f32 * max_ratio) as usize).clamp(1, max_width.max(1))
}

/// Writes one crop into its `3 x height x width` slot of the batch tensor:
/// resized to `height` keeping the aspect ratio (at most `width`), scaled
/// to `[-1, 1]`, channels in BGR order, padded on the right with zeros
/// (the slot must be zeroed).
pub(crate) fn fill_input(crop: &Rgb, height: usize, width: usize, dst: &mut [f32]) {
    debug_assert_eq!(dst.len(), 3 * height * width);
    let ratio = crop.w as f32 / crop.h as f32;
    let rw = ((height as f32 * ratio).ceil() as usize).clamp(1, width);
    let px = resize(&crop.px, crop.w, crop.h, rw, height);
    let plane = height * width;
    for y in 0..height {
        for x in 0..rw {
            let s = (y * rw + x) * 3;
            for c in 0..3 {
                // Channel 0 is blue.
                let v = f32::from(px[s + 2 - c]) / 255.0;
                dst[c * plane + y * width + x] = (v - 0.5) / 0.5;
            }
        }
    }
}

/// CTC greedy decoding of one `steps x classes` matrix of probabilities
/// or, with `logits`, of the values before the softmax: the arg-max class
/// per step, repeats collapsed, blanks (class 0) dropped. Class `i` maps to
/// `dict[i - 1]`; class `dict.len() + 1`, if present, is a space. Returns
/// the text and the mean probability of the kept steps (0 if none); from
/// logits, only the kept steps' probabilities are computed.
pub(crate) fn ctc_decode(values: &[f32], classes: usize, dict: &[String], logits: bool) -> (String, f32) {
    let mut text = String::new();
    let (mut sum, mut n) = (0f32, 0usize);
    let mut prev = usize::MAX;
    for row in values.chunks_exact(classes) {
        // First maximum, like numpy's argmax.
        let Some((best, max)) = gy_infer::argmax(row) else { break };
        if best != 0 && best != prev {
            match dict.get(best - 1) {
                Some(s) => text.push_str(s),
                None => text.push(' '),
            }
            sum += if logits { gy_infer::softmax_peak(row, max) } else { max };
            n += 1;
        }
        prev = best;
    }
    (text, if n == 0 { 0.0 } else { sum / n as f32 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn onehot(seq: &[(usize, f32)], classes: usize) -> Vec<f32> {
        let mut v = vec![0.0; seq.len() * classes];
        for (t, &(c, p)) in seq.iter().enumerate() {
            let rest = (1.0 - p) / (classes - 1) as f32;
            for k in 0..classes {
                v[t * classes + k] = if k == c { p } else { rest };
            }
        }
        v
    }

    #[test]
    fn ctc_collapses_repeats_and_blanks() {
        let dict: Vec<String> = ["a", "b", "l"].iter().map(|s| s.to_string()).collect();
        // classes: 0 blank, 1 a, 2 b, 3 l, 4 space
        let seq = [(0, 0.9), (2, 0.8), (2, 0.6), (1, 1.0), (0, 0.9), (3, 0.9), (0, 0.5), (3, 0.7), (4, 0.9), (1, 0.6), (1, 0.9)];
        let (text, score) = ctc_decode(&onehot(&seq, 5), 5, &dict, false);
        assert_eq!(text, "ball a");
        // Kept steps: b 0.8, a 1.0, l 0.9, l 0.7, space 0.9, a 0.6.
        assert!((score - (0.8 + 1.0 + 0.9 + 0.7 + 0.9 + 0.6) / 6.0).abs() < 1e-6);
        // The same from logits (ln p, any per-step offset).
        let logits: Vec<f32> = onehot(&seq, 5).iter().enumerate().map(|(i, p)| p.ln() + (i / 5) as f32).collect();
        let (text, from_logits) = ctc_decode(&logits, 5, &dict, true);
        assert_eq!(text, "ball a");
        assert!((from_logits - score).abs() < 1e-6, "{from_logits} vs {score}");
        let (text, score) = ctc_decode(&onehot(&[(0, 0.9), (0, 0.9)], 5), 5, &dict, false);
        assert_eq!((text.as_str(), score), ("", 0.0));
        // Ties resolve to the lowest class.
        let (text, _) = ctc_decode(&[0.1, 0.45, 0.45], 3, &["x".to_string(), "y".to_string()], false);
        assert_eq!(text, "x");
    }

    #[test]
    fn batch_width_follows_widest_crop() {
        assert_eq!(batch_width([2.0, 3.0].into_iter(), 48, 320, 3200), 320);
        assert_eq!(batch_width([2.0, 10.0].into_iter(), 48, 320, 3200), 480);
        assert_eq!(batch_width([100.0].into_iter(), 48, 320, 3200), 3200);
    }

    #[test]
    fn input_is_resized_normalised_and_padded() {
        // A 4x2 crop: left half black, right half white, red channel marks.
        let mut px = Vec::new();
        for _y in 0..2 {
            for x in 0..4 {
                px.extend_from_slice(if x < 2 { &[255, 0, 0] } else { &[255, 255, 255] });
            }
        }
        let crop = Rgb { w: 4, h: 2, px };
        let (h, w) = (4, 10);
        let mut dst = vec![0.0; 3 * h * w];
        fill_input(&crop, h, w, &mut dst);
        // Resized to 8 x 4; channel 0 (blue) is -1 on the left, +1 on the right.
        let plane = h * w;
        assert_eq!(dst[0], -1.0);
        assert_eq!(dst[7], 1.0);
        // Channel 2 (red) is 1 everywhere inside the crop.
        assert!(dst[2 * plane..2 * plane + 8].iter().all(|&v| v == 1.0));
        // Padding stays 0.
        assert_eq!(dst[8], 0.0);
        assert_eq!(dst[9], 0.0);
    }
}
