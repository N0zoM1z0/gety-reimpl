//! NTFS indexing.
//!
//! * [`mft`] — portable Master File Table reader (any `Read + Seek` source).
//! * [`usn`] — USN change-journal record parsing.
//! * [`volume`] — an NTFS volume inside a `Catalog`: build, live updates,
//!   persisted resume state.
//! * [`win`] (Windows) — volume enumeration, handle acquisition (direct or
//!   through `gy-service`), journal queries and the live journal reader.

pub mod mft;
pub mod usn;
pub mod volume;
#[cfg(windows)]
pub mod win;
