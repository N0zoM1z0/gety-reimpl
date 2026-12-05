//! Named-pipe server handing out read-only volume handles.

use std::io;
use std::os::windows::io::AsRawHandle;
use std::sync::atomic::{AtomicBool, Ordering};
use windows_sys::Win32::Foundation::{CloseHandle, DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::Security::Authorization::ConvertStringSecurityDescriptorToSecurityDescriptorW;
use windows_sys::Win32::Security::{PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES};
use windows_sys::Win32::Storage::FileSystem::{FlushFileBuffers, PIPE_ACCESS_DUPLEX, ReadFile, WriteFile};
use windows_sys::Win32::System::Pipes::{
    ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, GetNamedPipeClientProcessId, PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS,
    PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcess, PROCESS_DUP_HANDLE};

const ERROR_PIPE_CONNECTED: i32 = 535;
/// LocalSystem and Administrators: full access; interactive users: read/write.
const PIPE_SDDL: &str = "D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;IU)";

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

/// Owned Win32 handle.
struct Owned(HANDLE);

impl Drop for Owned {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: we own the handle.
            unsafe { CloseHandle(self.0) };
        }
    }
}

/// Serve requests until `stop` is set (the service stop path also connects
/// once to unblock the pending `ConnectNamedPipe`).
pub fn serve(stop: &AtomicBool) -> io::Result<()> {
    let name = wide(gy_ntfs::win::BROKER_PIPE);
    let sddl = wide(PIPE_SDDL);
    let mut sd: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
    // SAFETY: valid SDDL string; `sd` receives a LocalAlloc'd descriptor.
    if unsafe { ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.as_ptr(), 1, &mut sd, std::ptr::null_mut()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let sa = SECURITY_ATTRIBUTES { nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32, lpSecurityDescriptor: sd, bInheritHandle: 0 };

    let result = loop {
        if stop.load(Ordering::SeqCst) {
            break Ok(());
        }
        // SAFETY: valid name and security attributes.
        let pipe = unsafe {
            CreateNamedPipeW(
                name.as_ptr(),
                PIPE_ACCESS_DUPLEX,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                PIPE_UNLIMITED_INSTANCES,
                512,
                512,
                0,
                &sa,
            )
        };
        if pipe == INVALID_HANDLE_VALUE {
            break Err(io::Error::last_os_error());
        }
        let pipe = Owned(pipe);
        // SAFETY: synchronous connect on our own pipe instance.
        let connected = unsafe { ConnectNamedPipe(pipe.0, std::ptr::null_mut()) } != 0
            || io::Error::last_os_error().raw_os_error() == Some(ERROR_PIPE_CONNECTED);
        if !connected || stop.load(Ordering::SeqCst) {
            continue;
        }
        let reply = match read_request(&pipe) {
            Ok(req) => handle(&pipe, &req),
            Err(e) => format!("ERR {e}"),
        };
        let line = format!("{reply}\n");
        let mut written = 0u32;
        // SAFETY: writing a small buffer to the connected pipe.
        unsafe {
            WriteFile(pipe.0, line.as_ptr(), line.len() as u32, &mut written, std::ptr::null_mut());
            FlushFileBuffers(pipe.0);
            DisconnectNamedPipe(pipe.0);
        }
    };
    // SAFETY: frees the descriptor allocated above.
    unsafe { LocalFree(sd) };
    result
}

fn read_request(pipe: &Owned) -> io::Result<String> {
    let mut buf = [0u8; 64];
    let mut len = 0usize;
    while len < buf.len() {
        let mut n = 0u32;
        // SAFETY: reading into the unused tail of `buf`.
        let ok = unsafe { ReadFile(pipe.0, buf[len..].as_mut_ptr(), (buf.len() - len) as u32, &mut n, std::ptr::null_mut()) };
        if ok == 0 || n == 0 {
            break;
        }
        len += n as usize;
        if buf[..len].contains(&b'\n') {
            break;
        }
    }
    let s = std::str::from_utf8(&buf[..len]).map_err(|_| io::Error::other("request is not UTF-8"))?;
    Ok(s.lines().next().unwrap_or("").trim().to_string())
}

fn handle(pipe: &Owned, req: &str) -> String {
    let Some(arg) = req.strip_prefix("OPEN ") else {
        return "ERR unknown request".into();
    };
    let mut chars = arg.chars();
    let (Some(letter), None) = (chars.next(), chars.next()) else {
        return "ERR expected a drive letter".into();
    };
    let letter = letter.to_ascii_uppercase();
    if !letter.is_ascii_uppercase() || !gy_ntfs::win::ntfs_volumes().iter().any(|v| v.letter == letter) {
        return format!("ERR {letter}: is not a mounted NTFS volume");
    }
    let mut pid = 0u32;
    // SAFETY: querying our own connected pipe.
    if unsafe { GetNamedPipeClientProcessId(pipe.0, &mut pid) } == 0 {
        return format!("ERR cannot identify client: {}", io::Error::last_os_error());
    }
    // SAFETY: plain Win32 call; the handle is owned below.
    let client = Owned(unsafe { OpenProcess(PROCESS_DUP_HANDLE, 0, pid) });
    if client.0.is_null() {
        return format!("ERR cannot open client process: {}", io::Error::last_os_error());
    }
    let volume = match gy_ntfs::win::open_volume_direct(letter) {
        Ok(f) => f,
        Err(e) => return format!("ERR cannot open {letter}: {e}"),
    };
    let mut target: HANDLE = std::ptr::null_mut();
    // SAFETY: duplicates our read-only volume handle into the client.
    let ok = unsafe {
        DuplicateHandle(GetCurrentProcess(), volume.as_raw_handle() as HANDLE, client.0, &mut target, 0, 0, DUPLICATE_SAME_ACCESS)
    };
    if ok == 0 {
        return format!("ERR DuplicateHandle failed: {}", io::Error::last_os_error());
    }
    format!("OK {:x}", target as usize)
}
