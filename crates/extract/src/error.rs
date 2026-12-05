//! The crate's error type.

use std::fmt;

/// Why a document could not be turned into text.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// Reading the file failed.
    Io(std::io::Error),
    /// The format (or this variant of it) is not handled.
    Unsupported(String),
    /// A text file whose bytes look like binary data.
    Binary,
    /// The document is password protected or encrypted.
    Encrypted,
    /// The container or markup is damaged beyond recovery.
    Malformed(String),
    /// Decompression limits were exceeded (zip bomb protection).
    TooLarge(String),
    /// PDF extraction needs PDFium and no usable library was found.
    PdfiumUnavailable(String),
    /// An extractor panicked. This is a bug; the panic is caught at the API
    /// boundary so that one bad file cannot take an indexer down.
    Internal(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
            Error::Binary => f.write_str("binary data, not text"),
            Error::Encrypted => f.write_str("document is encrypted"),
            Error::Malformed(m) => write!(f, "malformed document: {m}"),
            Error::TooLarge(m) => write!(f, "document too large: {m}"),
            Error::PdfiumUnavailable(m) => write!(f, "PDFium unavailable: {m}"),
            Error::Internal(m) => write!(f, "internal extractor error: {m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

/// Marker carried inside an [`std::io::Error`] when a decompression limit
/// trips while a parser is pulling bytes through a reader.
#[derive(Debug)]
pub(crate) struct LimitExceeded(pub(crate) &'static str);

impl fmt::Display for LimitExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for LimitExceeded {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        if let Some(limit) = e.get_ref().and_then(|i| i.downcast_ref::<LimitExceeded>()) {
            return Error::TooLarge(limit.0.to_owned());
        }
        Error::Io(e)
    }
}

impl From<zip::result::ZipError> for Error {
    fn from(e: zip::result::ZipError) -> Self {
        match e {
            zip::result::ZipError::Io(io) => io.into(),
            zip::result::ZipError::InvalidPassword => Error::Encrypted,
            zip::result::ZipError::UnsupportedArchive(m) if m.contains("assword") => {
                Error::Encrypted
            }
            other => Error::Malformed(format!("zip: {other}")),
        }
    }
}

/// Maps a quick-xml error: I/O errors (including decompression limits)
/// propagate, syntax errors are reported as `None` so callers can keep what
/// they extracted so far.
pub(crate) fn xml_error(e: quick_xml::Error) -> Option<Error> {
    match e {
        quick_xml::Error::Io(io) => {
            let inner = std::io::Error::new(io.kind(), io.to_string());
            if let Some(limit) = io.get_ref().and_then(|i| i.downcast_ref::<LimitExceeded>()) {
                return Some(Error::TooLarge(limit.0.to_owned()));
            }
            Some(Error::Io(inner))
        }
        _ => None,
    }
}

pub type Result<T> = std::result::Result<T, Error>;
