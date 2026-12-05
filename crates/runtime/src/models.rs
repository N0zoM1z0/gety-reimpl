//! Model files: pinned open models downloaded on first use, or a folder
//! the user points to (for example the reference's installed embedding
//! model, read in place).
//!
//! | Model | Source (pinned revision) | Licence |
//! | --- | --- | --- |
//! | multilingual-e5-small (int8 ONNX) | `Xenova/multilingual-e5-small` | MIT |
//! | PP-OCRv5 mobile detection | `PaddlePaddle/PP-OCRv5_mobile_det_onnx` | Apache-2.0 |
//! | PP-OCRv5 mobile recognition + dictionary | `PaddlePaddle/PP-OCRv5_mobile_rec_onnx` | Apache-2.0 |
//!
//! Every file is checked against its size and SHA-256 before use; an
//! interrupted download resumes.

use std::path::{Path, PathBuf};

pub struct Asset {
    pub path: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub struct ModelSpec {
    /// Folder under `<data>/models/`.
    pub dir: &'static str,
    pub assets: &'static [Asset],
}

pub const E5_SMALL: ModelSpec = ModelSpec {
    dir: "multilingual-e5-small",
    assets: &[
        Asset {
            path: "tokenizer.json",
            url: "https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/tokenizer.json",
            size: 17_082_730,
            sha256: "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
        },
        Asset {
            path: "onnx/model_quantized.onnx",
            url: "https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/onnx/model_quantized.onnx",
            size: 118_308_185,
            sha256: "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
        },
    ],
};

pub const OCR_DET: ModelSpec = ModelSpec {
    dir: "pp-ocrv5-mobile-det",
    assets: &[Asset {
        path: "inference.onnx",
        url: "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/e6f4fa85f00e168c862bc462aebca69eef9b3d3d/inference.onnx",
        size: 4_826_518,
        sha256: "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
    }],
};

pub const OCR_REC: ModelSpec = ModelSpec {
    dir: "pp-ocrv5-mobile-rec",
    assets: &[
        Asset {
            path: "inference.onnx",
            url: "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx/resolve/ed152b8b495f84de93cda5709d768548a9127622/inference.onnx",
            size: 16_534_782,
            sha256: "da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092",
        },
        Asset {
            path: "inference.yml",
            url: "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx/resolve/ed152b8b495f84de93cda5709d768548a9127622/inference.yml",
            size: 148_345,
            sha256: "5dfeb2777f6d0db8177d8128a8acfcf6e6276dc4ac73ea3bf0dc06d6a5e85d8e",
        },
    ],
};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub(crate) fn parse_hex32(s: &str) -> Option<[u8; 32]> {
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

/// Whether every file of `spec` is present (size only; downloads verify).
pub fn present(models: &Path, spec: &ModelSpec) -> bool {
    spec.assets.iter().all(|a| std::fs::metadata(models.join(spec.dir).join(a.path)).is_ok_and(|m| m.len() == a.size))
}

/// Download whatever is missing of `spec` into `<models>/<dir>/`.
pub fn ensure(models: &Path, spec: &ModelSpec) -> Result<PathBuf, String> {
    let dir = models.join(spec.dir);
    let client = gy_net::Client::new();
    for a in spec.assets {
        let dest = dir.join(a.path);
        if std::fs::metadata(&dest).is_ok_and(|m| m.len() == a.size) {
            continue;
        }
        let expect = gy_net::Expect { size: Some(a.size), sha256: parse_hex32(a.sha256), sha512: None, max_size: Some(a.size) };
        let url = a.url;
        gy_host::engine::log(&format!("downloading {url}"));
        let got = client.download(url, &dest, &expect, &mut |_| {}).map_err(|e| format!("download of {url} failed: {e}"))?;
        let (_, sha, _) = gy_net::digest_file(&got.path).map_err(|e| e.to_string())?;
        if hex(&sha) != a.sha256 {
            let _ = std::fs::remove_file(&got.path);
            return Err(format!("{} does not match its pinned hash", a.path));
        }
    }
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_and_hashes_are_well_formed() {
        for spec in [&E5_SMALL, &OCR_DET, &OCR_REC] {
            for a in spec.assets {
                assert!(a.url.starts_with("https://huggingface.co/"));
                assert!(a.url.ends_with(a.path), "{}", a.url);
                assert!(parse_hex32(a.sha256).is_some());
            }
        }
        assert!(E5_SMALL.assets[1].url.contains("/resolve/761b726"));
    }
}
