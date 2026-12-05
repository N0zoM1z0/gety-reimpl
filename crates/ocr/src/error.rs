//! Error type.

use std::fmt;

/// Errors returned by image decoding, model loading and recognition.
#[derive(Debug)]
pub enum Error {
    /// Reading a model or configuration file failed.
    Io(std::io::Error),
    /// Loading or running an ONNX model failed.
    Model(gy_infer::Error),
    /// A model configuration (`inference.yml`) is missing data or malformed,
    /// or a model's shape does not fit it.
    Config(String),
    /// The image data is corrupt or truncated.
    Decode(String),
    /// The image format is recognised but not supported (e.g. AVIF), or not
    /// recognised at all.
    Unsupported(String),
    /// The image has more pixels than [`crate::MAX_PIXELS`].
    TooLarge { width: u32, height: u32 },
    /// A bug: the inference engine panicked.
    Internal(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Model(e) => write!(f, "model error: {e}"),
            Error::Config(m) => write!(f, "invalid OCR configuration: {m}"),
            Error::Decode(m) => write!(f, "cannot decode image: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported image: {m}"),
            Error::TooLarge { width, height } => write!(f, "image too large: {width}x{height}"),
            Error::Internal(m) => write!(f, "internal error: {m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Model(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<gy_infer::Error> for Error {
    fn from(e: gy_infer::Error) -> Self {
        Error::Model(e)
    }
}
