//! Win32 file attribute bits (`FILE_ATTRIBUTE_*`), kept as a transparent
//! newtype so the values can flow straight from MFT records or
//! `FindFirstFileW` data without translation.

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct FileAttributes(pub u32);

impl FileAttributes {
    pub const READONLY: u32 = 0x0001;
    pub const HIDDEN: u32 = 0x0002;
    pub const SYSTEM: u32 = 0x0004;
    pub const DIRECTORY: u32 = 0x0010;
    pub const ARCHIVE: u32 = 0x0020;
    pub const DEVICE: u32 = 0x0040;
    pub const NORMAL: u32 = 0x0080;
    pub const TEMPORARY: u32 = 0x0100;
    pub const SPARSE_FILE: u32 = 0x0200;
    pub const REPARSE_POINT: u32 = 0x0400;
    pub const COMPRESSED: u32 = 0x0800;
    pub const OFFLINE: u32 = 0x1000;
    pub const NOT_CONTENT_INDEXED: u32 = 0x2000;
    pub const ENCRYPTED: u32 = 0x4000;
    pub const INTEGRITY_STREAM: u32 = 0x8000;

    #[inline]
    pub const fn contains(self, bits: u32) -> bool {
        self.0 & bits == bits
    }

    #[inline]
    pub const fn intersects(self, bits: u32) -> bool {
        self.0 & bits != 0
    }

    #[inline]
    pub const fn is_dir(self) -> bool {
        self.intersects(Self::DIRECTORY)
    }
}

impl std::fmt::Debug for FileAttributes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const NAMES: [(u32, &str); 15] = [
            (FileAttributes::READONLY, "R"),
            (FileAttributes::HIDDEN, "H"),
            (FileAttributes::SYSTEM, "S"),
            (FileAttributes::DIRECTORY, "D"),
            (FileAttributes::ARCHIVE, "A"),
            (FileAttributes::DEVICE, "V"),
            (FileAttributes::NORMAL, "N"),
            (FileAttributes::TEMPORARY, "T"),
            (FileAttributes::SPARSE_FILE, "P"),
            (FileAttributes::REPARSE_POINT, "L"),
            (FileAttributes::COMPRESSED, "C"),
            (FileAttributes::OFFLINE, "O"),
            (FileAttributes::NOT_CONTENT_INDEXED, "I"),
            (FileAttributes::ENCRYPTED, "E"),
            (FileAttributes::INTEGRITY_STREAM, "G"),
        ];
        write!(f, "FileAttributes(")?;
        for (bit, name) in NAMES {
            if self.0 & bit != 0 {
                f.write_str(name)?;
            }
        }
        write!(f, ")")
    }
}
