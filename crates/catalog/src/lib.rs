//! The document catalog: every folder and document of the file-system
//! sources, in one compact columnar table.
//!
//! * [`table`] — [`Catalog`], the struct-of-arrays rows (names, tree,
//!   metadata, file references, document type and extraction state).
//! * [`filetype`] — the built-in document types and their policies.
//! * [`filter`] — which entries a source indexes (built-in and user rules).
//! * [`snapshot`] — fast on-disk persistence of a catalog.
//!
//! Indexers (folder walker and watchers in `gy-fs`, the NTFS MFT/USN reader
//! in `gy-ntfs`) write into it; the title search scans it.

pub mod filetype;
pub mod filter;
pub mod snapshot;
pub mod table;

pub use filetype::{FileType, Policies, TypePolicy};
pub use filter::{Filter, FilterSettings, glob_match, word_components};
pub use table::{Catalog, Change, ChildIndex, DocState, EntryId, Meta, NO_PARENT, SEP, flag};
