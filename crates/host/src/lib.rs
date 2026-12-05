//! The gety-reimpl host.
//!
//! One process owns the profile: settings, sources, the document catalog,
//! the extraction pipeline and the indexes ([`engine`]), the search
//! service ([`search`]) and its three front doors, which all go through one
//! method dispatcher ([`rpc`]):
//!
//! * the CLI socket ([`ipc`]) — a named pipe on Windows, a Unix socket
//!   elsewhere — announced in `run/host.json`;
//! * the REST API under `/api/v1` and the MCP server under `/mcp`
//!   ([`http`], [`mcp`]), on `127.0.0.1` (optionally the LAN), with keys.
//!
//! The extraction, full-text and semantic engines are plugged in through
//! the traits of [`plug`].

pub mod custom;
pub mod engine;
pub mod http;
pub mod ipc;
pub mod keys;
pub mod mcp;
#[cfg(windows)]
pub mod ntfs;
pub mod paths;
pub mod plug;
pub mod rpc;
pub mod search;
pub mod settings;

pub use custom::{CUSTOM_BIT, CustomDoc, CustomOp};
pub use engine::{Engine, Parts, SourceConfig, Workspace};
pub use paths::Paths;
pub use rpc::RpcExtension;

/// Current Unix time in seconds.
pub fn now_unix() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

/// Current local time as RFC 3339.
pub fn now_rfc3339() -> String {
    let now = gy_core::time::now_filetime();
    gy_core::time::filetime_to_rfc3339(now - now % 10_000_000, local_offset_secs(now_unix()))
}

/// A Unix time (seconds) as local RFC 3339.
pub fn unix_to_rfc3339(t: u64) -> String {
    gy_core::time::filetime_to_rfc3339(gy_core::time::unix_to_filetime(t as i64), local_offset_secs(t as i64))
}

/// Offset of local time from UTC at the Unix time `t`, in seconds
/// (daylight saving time included).
pub fn local_offset_secs(t: i64) -> i32 {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{FILETIME, SYSTEMTIME};
        use windows_sys::Win32::System::Time::{FileTimeToSystemTime, SystemTimeToFileTime, SystemTimeToTzSpecificLocalTime};
        let ft = gy_core::time::unix_to_filetime(t);
        let f = FILETIME { dwLowDateTime: ft as u32, dwHighDateTime: (ft >> 32) as u32 };
        // SAFETY: zeroed SYSTEMTIMEs are valid out-parameters; pointers are to locals.
        unsafe {
            let mut utc: SYSTEMTIME = std::mem::zeroed();
            let mut local: SYSTEMTIME = std::mem::zeroed();
            if FileTimeToSystemTime(&f, &mut utc) == 0 || SystemTimeToTzSpecificLocalTime(std::ptr::null(), &utc, &mut local) == 0 {
                return 0;
            }
            let mut lf: FILETIME = std::mem::zeroed();
            if SystemTimeToFileTime(&local, &mut lf) == 0 {
                return 0;
            }
            let l = (lf.dwHighDateTime as u64) << 32 | lf.dwLowDateTime as u64;
            ((l as i64 - ft as i64) / 10_000_000) as i32
        }
    }
    #[cfg(unix)]
    {
        let tt = t as libc::time_t;
        // SAFETY: zeroed tm is a valid out-parameter; localtime_r is thread-safe.
        unsafe {
            let mut tm: libc::tm = std::mem::zeroed();
            if libc::localtime_r(&tt, &mut tm).is_null() {
                return 0;
            }
            tm.tm_gmtoff as i32
        }
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = t;
        0
    }
}
