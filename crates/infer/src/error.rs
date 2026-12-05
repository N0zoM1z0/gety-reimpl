//! Error type.

use std::fmt;

/// Errors returned by loading or running a model.
#[derive(Debug)]
pub enum Error {
    /// Reading the model or an external data file failed.
    Io(std::io::Error),
    /// The file is not a well-formed ONNX protobuf.
    Parse(String),
    /// The graph uses an operator, attribute or data type this engine does
    /// not implement.
    Unsupported(String),
    /// The graph is malformed (dangling inputs, cycles, bad attributes).
    Graph(String),
    /// Run-time inputs or intermediate values have the wrong type or shape.
    Shape(String),
}

/// Result alias used throughout the crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Parse(m) => write!(f, "invalid ONNX model: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
            Error::Graph(m) => write!(f, "invalid graph: {m}"),
            Error::Shape(m) => write!(f, "shape/type error: {m}"),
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

/// Shorthand for building a [`Error::Shape`] result.
macro_rules! shape_err {
    ($($t:tt)*) => { $crate::error::Error::Shape(format!($($t)*)) };
}
pub(crate) use shape_err;
