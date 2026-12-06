//! Search: the query scope, the retrieval paths and their fusion.
//!
//! A query runs up to three retrieval paths — [`title`] (file names in the
//! catalog), content (the full-text index) and semantic (the vector index)
//! — each producing its own ranking over in-[`scope::Scope`] documents.
//! [`fuse()`] combines them with the reference's weighted reciprocal-rank
//! fusion into the final order and `match_score`.

pub mod fuse;
pub mod scope;
pub mod title;

pub use fuse::{Fused, fuse};
pub use scope::Scope;
pub use title::TitleHit;
