//! The CLI socket: one JSON request line in, one JSON response line out.
//!
//! The endpoint is `npipe://<name>` (Windows named pipe, local clients
//! only) or `unix://<path>` and is announced in `run/host.json` together
//! with the pid and the API address, like the reference's host record.

use crate::engine::Engine;
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Write};
use std::sync::Arc;

/// Serve the endpoint on a background thread.
pub fn serve(engine: Arc<Engine>, endpoint: &str) -> io::Result<()> {
    imp::serve(engine, endpoint)
}

/// Send one request to a running host.
pub fn call(endpoint: &str, request: &Value) -> io::Result<Value> {
    let mut stream = imp::connect(endpoint)?;
    let mut line = serde_json::to_vec(request).map_err(io::Error::other)?;
    line.push(b'\n');
    stream.write_all(&line)?;
    stream.flush()?;
    let mut resp = String::new();
    BufReader::new(stream).read_line(&mut resp)?;
    serde_json::from_str(&resp).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn handle<S: io::Read + Write>(engine: &Engine, stream: S) -> io::Result<()> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    while reader.read_line(&mut line)? > 0 {
        let resp = match serde_json::from_str::<Value>(&line) {
            Ok(req) => engine.dispatch(&req),
            Err(e) => json!({"ok": false, "error": {"kind": "request_validation_failed", "message": e.to_string()}}),
        };
        let mut out = serde_json::to_vec(&resp).map_err(io::Error::other)?;
        out.push(b'\n');
        reader.get_mut().write_all(&out)?;
        reader.get_mut().flush()?;
        line.clear();
    }
    Ok(())
}

/// Write `run/host.json`.
pub fn write_host_record(engine: &Engine, endpoint: &str, api: &str) -> io::Result<()> {
    let rec = json!({
        "version": 1,
        "kind": "gety-reimpl",
        "pid": std::process::id(),
        "app_version": env!("CARGO_PKG_VERSION"),
        "started_at": crate::now_rfc3339(),
        "endpoint": endpoint,
        "api": api,
    });
    crate::paths::write_atomic(&engine.paths.host_record(), &serde_json::to_vec_pretty(&rec).map_err(io::Error::other)?)
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::FromRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_PIPE_CONNECTED, GetLastError, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_FIRST_PIPE_INSTANCE, PIPE_ACCESS_DUPLEX};
    use windows_sys::Win32::System::Pipes::{
        ConnectNamedPipe, CreateNamedPipeW, PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES,
        PIPE_WAIT, WaitNamedPipeW,
    };

    fn pipe_path(endpoint: &str) -> io::Result<String> {
        let name = endpoint.strip_prefix("npipe://").ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "expected npipe://name"))?;
        Ok(format!(r"\\.\pipe\{name}"))
    }

    fn wide(s: &str) -> Vec<u16> {
        std::ffi::OsStr::new(s).encode_wide().chain([0]).collect()
    }

    fn create(path: &[u16], first: bool) -> io::Result<std::fs::File> {
        let flags = PIPE_ACCESS_DUPLEX | if first { FILE_FLAG_FIRST_PIPE_INSTANCE } else { 0 };
        // SAFETY: NUL-terminated name; default security (the creating user,
        // SYSTEM and administrators); remote clients rejected.
        let h = unsafe {
            CreateNamedPipeW(
                path.as_ptr(),
                flags,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                PIPE_UNLIMITED_INSTANCES,
                64 << 10,
                64 << 10,
                0,
                std::ptr::null(),
            )
        };
        if h == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: a fresh handle we own.
        Ok(unsafe { std::fs::File::from_raw_handle(h) })
    }

    pub fn serve(engine: Arc<Engine>, endpoint: &str) -> io::Result<()> {
        let path = wide(&pipe_path(endpoint)?);
        let mut next = create(&path, true)?;
        std::thread::Builder::new().name("gy-ipc".into()).spawn(move || {
            loop {
                use std::os::windows::io::AsRawHandle;
                // SAFETY: valid pipe handle; synchronous connect.
                let ok = unsafe { ConnectNamedPipe(next.as_raw_handle(), std::ptr::null_mut()) } != 0
                    // SAFETY: plain call.
                    || unsafe { GetLastError() } == ERROR_PIPE_CONNECTED;
                let conn = next;
                next = match create(&path, false) {
                    Ok(f) => f,
                    Err(_) => return,
                };
                if ok {
                    let e = engine.clone();
                    std::thread::spawn(move || {
                        let _ = handle(&e, conn);
                    });
                }
            }
        })?;
        Ok(())
    }

    pub fn connect(endpoint: &str) -> io::Result<std::fs::File> {
        let path = pipe_path(endpoint)?;
        for _ in 0..50 {
            match std::fs::OpenOptions::new().read(true).write(true).open(&path) {
                Ok(f) => return Ok(f),
                Err(e) if e.raw_os_error() == Some(231) => {
                    // ERROR_PIPE_BUSY: wait for a free instance.
                    let w = wide(&path);
                    // SAFETY: NUL-terminated name.
                    unsafe { WaitNamedPipeW(w.as_ptr(), 200) };
                }
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(io::ErrorKind::TimedOut, "the host is busy"))
    }
}

#[cfg(unix)]
mod imp {
    use super::*;
    use std::os::unix::net::{UnixListener, UnixStream};

    fn sock_path(endpoint: &str) -> io::Result<&str> {
        endpoint.strip_prefix("unix://").ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "expected unix:///path"))
    }

    pub fn serve(engine: Arc<Engine>, endpoint: &str) -> io::Result<()> {
        let path = sock_path(endpoint)?;
        if UnixStream::connect(path).is_ok() {
            return Err(io::Error::new(io::ErrorKind::AddrInUse, "another host is running"));
        }
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path)?;
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        }
        std::thread::Builder::new().name("gy-ipc".into()).spawn(move || {
            for conn in listener.incoming().flatten() {
                let e = engine.clone();
                std::thread::spawn(move || {
                    let _ = handle(&e, conn);
                });
            }
        })?;
        Ok(())
    }

    pub fn connect(endpoint: &str) -> io::Result<UnixStream> {
        UnixStream::connect(sock_path(endpoint)?)
    }
}
