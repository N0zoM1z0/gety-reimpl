//! Windows plumbing: NTFS volume enumeration, read-only volume handles
//! (opened directly when elevated, otherwise brokered by `gy-service`), and
//! USN journal access.

use crate::usn::{self, UsnRecord};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, RawHandle};
use windows_sys::Win32::Storage::FileSystem::{GetDriveTypeW, GetLogicalDrives, GetVolumeInformationW};
use windows_sys::Win32::System::IO::{CancelIoEx, DeviceIoControl};

/// Named pipe served by `gy-service`.
pub const BROKER_PIPE: &str = r"\\.\pipe\gy-volume-broker";

const FSCTL_QUERY_USN_JOURNAL: u32 = 0x0009_00F4;
const FSCTL_READ_USN_JOURNAL: u32 = 0x0009_00BB;
const FILE_SHARE_ALL: u32 = 0x1 | 0x2 | 0x4;
const DRIVE_REMOVABLE: u32 = 2;
const DRIVE_FIXED: u32 = 3;
const ERROR_ACCESS_DENIED: i32 = 5;

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NtfsVolume {
    /// Drive letter, upper case.
    pub letter: char,
    pub label: String,
    pub removable: bool,
}

impl NtfsVolume {
    /// Root as shown in results (`C:`).
    pub fn root(&self) -> String {
        format!("{}:", self.letter)
    }
}

/// Mounted NTFS volumes with a drive letter (fixed and removable drives).
pub fn ntfs_volumes() -> Vec<NtfsVolume> {
    // SAFETY: no arguments.
    let mask = unsafe { GetLogicalDrives() };
    let mut out = Vec::new();
    for i in 0..26u32 {
        if mask & (1 << i) == 0 {
            continue;
        }
        let letter = (b'A' + i as u8) as char;
        let root = wide(&format!("{letter}:\\"));
        // SAFETY: NUL-terminated path.
        let ty = unsafe { GetDriveTypeW(root.as_ptr()) };
        if ty != DRIVE_FIXED && ty != DRIVE_REMOVABLE {
            continue;
        }
        let mut label = [0u16; 261];
        let mut fs = [0u16; 261];
        // SAFETY: buffers are sized as declared; optional out-params are null.
        let ok = unsafe {
            GetVolumeInformationW(
                root.as_ptr(),
                label.as_mut_ptr(),
                label.len() as u32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                fs.as_mut_ptr(),
                fs.len() as u32,
            )
        };
        if ok == 0 {
            continue;
        }
        let z = |b: &[u16]| String::from_utf16_lossy(&b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())]);
        if z(&fs) == "NTFS" {
            out.push(NtfsVolume { letter, label: z(&label), removable: ty == DRIVE_REMOVABLE });
        }
    }
    out
}

/// Open `\\.\X:` for reading. Needs an elevated token.
pub fn open_volume_direct(letter: char) -> io::Result<File> {
    OpenOptions::new().read(true).share_mode(FILE_SHARE_ALL).open(format!(r"\\.\{}:", letter.to_ascii_uppercase()))
}

/// Ask `gy-service` for a read-only handle to `X:`; it opens the volume and
/// duplicates the handle into this process.
pub fn broker_open_volume(letter: char) -> io::Result<File> {
    let pipe = OpenOptions::new().read(true).write(true).open(BROKER_PIPE).map_err(|e| {
        io::Error::new(e.kind(), format!("volume broker not available ({e}); install it with `gy-service install` from an elevated prompt"))
    })?;
    let mut w = &pipe;
    writeln!(w, "OPEN {}", letter.to_ascii_uppercase())?;
    let mut line = String::new();
    BufReader::new(&pipe).read_line(&mut line)?;
    let line = line.trim();
    match line.strip_prefix("OK ") {
        Some(h) => {
            let raw = u64::from_str_radix(h, 16).map_err(|_| io::Error::other(format!("bad broker reply: {line}")))?;
            // SAFETY: the broker duplicated a fresh handle into our process
            // and transferred ownership to us.
            Ok(unsafe { File::from_raw_handle(raw as usize as RawHandle) })
        }
        None => Err(io::Error::new(io::ErrorKind::PermissionDenied, line.strip_prefix("ERR ").unwrap_or(line).to_string())),
    }
}

/// Direct open when elevated, otherwise through the broker.
pub fn open_volume(letter: char) -> io::Result<File> {
    match open_volume_direct(letter) {
        Ok(f) => Ok(f),
        Err(e) if e.raw_os_error() == Some(ERROR_ACCESS_DENIED) => broker_open_volume(letter),
        Err(e) => Err(e),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JournalInfo {
    pub journal_id: u64,
    pub first_usn: i64,
    pub next_usn: i64,
}

fn ioctl(vol: &File, code: u32, input: &[u8], output: &mut [u8]) -> io::Result<usize> {
    let mut returned = 0u32;
    // SAFETY: buffers are valid for the given lengths; synchronous call.
    let ok = unsafe {
        DeviceIoControl(
            vol.as_raw_handle() as _,
            code,
            input.as_ptr().cast(),
            input.len() as u32,
            output.as_mut_ptr().cast(),
            output.len() as u32,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 { Err(io::Error::last_os_error()) } else { Ok(returned as usize) }
}

pub fn query_journal(vol: &File) -> io::Result<JournalInfo> {
    let mut out = [0u8; 80];
    ioctl(vol, FSCTL_QUERY_USN_JOURNAL, &[], &mut out)?;
    let u = |o: usize| u64::from_le_bytes(out[o..o + 8].try_into().unwrap());
    Ok(JournalInfo { journal_id: u(0), first_usn: u(8) as i64, next_usn: u(16) as i64 })
}

/// Read journal records from `start`. With `wait`, blocks until at least
/// one record is available (cancel from another thread with [`cancel_io`]).
/// Returns the USN to continue from and the records.
pub fn read_journal(vol: &File, journal_id: u64, start: i64, wait: bool, buf: &mut [u8]) -> io::Result<(i64, Vec<UsnRecord>)> {
    // READ_USN_JOURNAL_DATA_V0: StartUsn, ReasonMask, ReturnOnlyOnClose,
    // Timeout, BytesToWaitFor, UsnJournalID.
    let mut req = Vec::with_capacity(40);
    req.extend_from_slice(&start.to_le_bytes());
    req.extend_from_slice(&usn::REASON_MASK.to_le_bytes());
    req.extend_from_slice(&0u32.to_le_bytes());
    req.extend_from_slice(&0u64.to_le_bytes());
    req.extend_from_slice(&(if wait { 1u64 } else { 0 }).to_le_bytes());
    req.extend_from_slice(&journal_id.to_le_bytes());
    let n = ioctl(vol, FSCTL_READ_USN_JOURNAL, &req, buf)?;
    let (next, records) = usn::parse_buffer(&buf[..n]);
    Ok((next as i64, records))
}

/// Cancel a blocking [`read_journal`] running on another thread.
pub fn cancel_io(vol: &File) {
    // SAFETY: cancels all I/O issued on this handle; harmless if none.
    unsafe { CancelIoEx(vol.as_raw_handle() as _, std::ptr::null()) };
}

/// Number of hard links of the file at `path` (`None` when it cannot be
/// opened). The index keeps one name per MFT record: the other links of a
/// file with several are not in it.
pub fn link_count(path: &std::path::Path) -> Option<u32> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle};
    const FILE_READ_ATTRIBUTES: u32 = 0x80;
    let f = std::fs::OpenOptions::new().access_mode(FILE_READ_ATTRIBUTES).open(path).ok()?;
    // SAFETY: a zeroed plain-data struct filled by the call on our handle.
    unsafe {
        let mut info: BY_HANDLE_FILE_INFORMATION = std::mem::zeroed();
        (GetFileInformationByHandle(f.as_raw_handle() as _, &mut info) != 0).then_some(info.nNumberOfLinks)
    }
}
