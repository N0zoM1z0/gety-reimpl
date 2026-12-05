//! Shared domain types used across the gety-reimpl crates: document ids
//! and types, match strategies, Win32 file attributes, time conversions.
//!
//! Everything here is plain data with no OS coupling so that every crate
//! above it builds and tests on any host.

pub mod attributes;
pub mod doc;
pub mod time;

pub use attributes::FileAttributes;
pub use doc::{DocType, FileRef, MatchStrategies};

/// Errors shared by the library crates.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// A persisted file (index segment, settings) has an unexpected layout.
    Format(String),
    /// A caller passed an argument the operation cannot accept.
    Invalid(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Format(m) => write!(f, "format error: {m}"),
            Error::Invalid(m) => write!(f, "invalid argument: {m}"),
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

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
