//! Document identity and classification as the reference exposes them.
//!
//! See `docs/reverse-engineering/02-storage.md` for the observed formats.

use std::fmt;
use std::str::FromStr;

/// A file-system document id: the 64-bit file reference of a file or folder
/// (NTFS: 16-bit sequence number in the high bits, 48-bit MFT record number
/// in the low bits; other file systems map their inode number into it).
///
/// The reference spells it as lower-case hexadecimal without padding, for
/// example `1700000003d4ab` (sequence `0x17`, record `0x3d4ab`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FileRef(pub u64);

impl FileRef {
    pub const fn new(record: u64, sequence: u16) -> Self {
        FileRef(((sequence as u64) << 48) | (record & 0xFFFF_FFFF_FFFF))
    }

    pub const fn record(self) -> u64 {
        self.0 & 0xFFFF_FFFF_FFFF
    }

    pub const fn sequence(self) -> u16 {
        (self.0 >> 48) as u16
    }
}

impl fmt::Display for FileRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:x}", self.0)
    }
}

impl FromStr for FileRef {
    type Err = crate::Error;

    fn from_str(s: &str) -> crate::Result<Self> {
        if s.is_empty() || s.len() > 16 {
            return Err(crate::Error::Invalid(format!("not a file reference: {s:?}")));
        }
        u64::from_str_radix(s, 16)
            .map(FileRef)
            .map_err(|_| crate::Error::Invalid(format!("not a file reference: {s:?}")))
    }
}

/// The `doc_type` of a document: `file:<ext>` for files (extension in lower
/// case, empty when the name has none), `fs:folder` for folders, and free
/// text chosen by custom connectors otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DocType {
    File(String),
    Folder,
    Other(String),
}

impl DocType {
    /// The type of a file name: its extension after the last dot, folded to
    /// lower case.
    pub fn for_file_name(name: &str) -> Self {
        let ext = match name.rfind('.') {
            Some(i) if i + 1 < name.len() => &name[i + 1..],
            _ => "",
        };
        DocType::File(ext.to_lowercase())
    }

    pub fn extension(&self) -> Option<&str> {
        match self {
            DocType::File(e) => Some(e),
            _ => None,
        }
    }
}

impl fmt::Display for DocType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DocType::File(e) => write!(f, "file:{e}"),
            DocType::Folder => f.write_str("fs:folder"),
            DocType::Other(s) => f.write_str(s),
        }
    }
}

impl From<&str> for DocType {
    fn from(s: &str) -> Self {
        if let Some(e) = s.strip_prefix("file:") {
            DocType::File(e.to_string())
        } else if s == "fs:folder" {
            DocType::Folder
        } else {
            DocType::Other(s.to_string())
        }
    }
}

/// Which retrieval paths matched a search result (`matched_strategies` in
/// the reference's search response, a bit set).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MatchStrategies(pub u32);

impl MatchStrategies {
    pub const TITLE: Self = MatchStrategies(1);
    pub const CONTENT: Self = MatchStrategies(2);
    pub const SEMANTIC: Self = MatchStrategies(4);

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        MatchStrategies(self.0 | other.0)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl std::ops::BitOr for MatchStrategies {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl std::ops::BitOrAssign for MatchStrategies {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = self.union(rhs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_ref_round_trips_reference_spelling() {
        for s in ["1700000003d4ab", "e00000007f1bb", "10000000004fd6", "5"] {
            let r: FileRef = s.parse().unwrap();
            assert_eq!(r.to_string(), s);
        }
        let r: FileRef = "1700000003d4ab".parse().unwrap();
        assert_eq!(r.sequence(), 0x17);
        assert_eq!(r.record(), 0x3d4ab);
        assert_eq!(FileRef::new(0x3d4ab, 0x17), r);
        assert!("".parse::<FileRef>().is_err());
        assert!("xyz".parse::<FileRef>().is_err());
        assert!("10000000000000000".parse::<FileRef>().is_err());
    }

    #[test]
    fn doc_type_spelling() {
        assert_eq!(DocType::for_file_name("Report.PDF").to_string(), "file:pdf");
        assert_eq!(DocType::for_file_name("archive.tar.gz").to_string(), "file:gz");
        assert_eq!(DocType::for_file_name("Makefile").to_string(), "file:");
        assert_eq!(DocType::for_file_name("trailing.").to_string(), "file:");
        assert_eq!(DocType::from("fs:folder"), DocType::Folder);
        assert_eq!(DocType::from("file:md").extension(), Some("md"));
        assert_eq!(DocType::from("notion:page").to_string(), "notion:page");
    }

    #[test]
    fn strategies_are_a_bit_set() {
        let all = MatchStrategies::TITLE | MatchStrategies::CONTENT | MatchStrategies::SEMANTIC;
        assert_eq!(all.0, 7);
        assert!(all.contains(MatchStrategies::CONTENT));
        assert!(!MatchStrategies::CONTENT.contains(MatchStrategies::TITLE));
        assert!(MatchStrategies::default().is_empty());
    }
}
