//! Change watchers: report which directories below a root changed.
//!
//! Watchers do not interpret events; they hand batches of directory paths
//! to the host, which re-synchronises each with [`crate::sync_path`] (one
//! level: a directory's own entries, and new subdirectories whole). A
//! burst of events is coalesced for [`DEBOUNCE`] before a batch is sent.
//! When the platform drops events (buffer overflow, queue overflow) the
//! batch is a [`Batch::rescan`], which makes the host re-walk the source.
//!
//! * Windows: one thread per root blocked in `ReadDirectoryChangesW`
//!   (recursive), cancelled with `CancelIoEx` on drop.
//! * Linux: inotify with a watch per directory, added as directories
//!   appear.
//! * Other systems: the root is reported every [`POLL_INTERVAL`].

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

/// Quiet time before a batch is delivered.
pub const DEBOUNCE: Duration = Duration::from_millis(800);
/// Rescan period where no native watcher exists.
pub const POLL_INTERVAL: Duration = Duration::from_secs(300);

/// A batch of changed directories below one root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    pub root: PathBuf,
    pub dirs: Vec<PathBuf>,
    /// Events were lost (or there is no native watcher): every directory
    /// below the root may have changed, not just `dirs`.
    pub rescan: bool,
}

/// Watches one root until dropped.
pub struct Watcher {
    stop: Arc<AtomicBool>,
    #[cfg(windows)]
    handle: Option<std::fs::File>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Watcher {
    /// Start watching `root`; batches arrive on the returned receiver.
    pub fn start(root: &Path) -> std::io::Result<(Watcher, Receiver<Batch>)> {
        let (tx, rx) = channel();
        let w = Self::start_with(root, tx)?;
        Ok((w, rx))
    }

    /// Start watching `root`, sending batches to `tx` (several watchers may
    /// share one channel).
    pub fn start_with(root: &Path, tx: Sender<Batch>) -> std::io::Result<Watcher> {
        imp::start(root.to_path_buf(), tx)
    }
}

impl Drop for Watcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        #[cfg(windows)]
        if let Some(h) = self.handle.take() {
            use std::os::windows::io::AsRawHandle;
            // SAFETY: valid handle; cancels the blocking ReadDirectoryChangesW
            // issued by the watcher thread on the same handle.
            unsafe { windows_sys::Win32::System::IO::CancelIoEx(h.as_raw_handle(), std::ptr::null()) };
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
            drop(h);
        }
        #[cfg(not(windows))]
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Collects directories and flushes them after a quiet period.
struct Coalescer {
    root: PathBuf,
    dirs: BTreeSet<PathBuf>,
    rescan: bool,
    tx: Sender<Batch>,
}

impl Coalescer {
    fn new(root: PathBuf, tx: Sender<Batch>) -> Coalescer {
        Coalescer { root, dirs: BTreeSet::new(), rescan: false, tx }
    }

    fn add(&mut self, dir: PathBuf) {
        self.dirs.insert(dir);
    }

    /// Events were dropped: the next batch asks for a full re-walk.
    fn lost(&mut self) {
        self.rescan = true;
    }

    fn flush(&mut self) -> bool {
        if self.dirs.is_empty() && !self.rescan {
            return true;
        }
        let dirs: Vec<PathBuf> = std::mem::take(&mut self.dirs).into_iter().collect();
        // A re-walk subsumes the directories (each is synced one level
        // deep, so the root does not stand for the ones below it).
        let rescan = std::mem::take(&mut self.rescan);
        let dirs = if rescan { Vec::new() } else { dirs };
        self.tx.send(Batch { root: self.root.clone(), dirs, rescan }).is_ok()
    }
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use std::sync::Mutex;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_NOTIFY_CHANGE_DIR_NAME, FILE_NOTIFY_CHANGE_FILE_NAME, FILE_NOTIFY_CHANGE_LAST_WRITE, FILE_NOTIFY_CHANGE_SIZE,
        ReadDirectoryChangesW,
    };

    const FILE_LIST_DIRECTORY: u32 = 1;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;

    pub fn start(root: PathBuf, tx: Sender<Batch>) -> std::io::Result<Watcher> {
        let dir = std::fs::OpenOptions::new()
            .access_mode(FILE_LIST_DIRECTORY)
            .share_mode(7)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(&root)?;
        // The thread issues its reads on this very handle, so `CancelIoEx`
        // in `Drop` reaches them; `Drop` joins the thread before closing it.
        let raw = dir.as_raw_handle() as usize;
        let stop = Arc::new(AtomicBool::new(false));
        let pending = Arc::new(Mutex::new(Coalescer::new(root.clone(), tx)));
        // Flusher: delivers a batch once events stop arriving for DEBOUNCE.
        let last = Arc::new(Mutex::new(std::time::Instant::now()));
        {
            let (pending, last, stop) = (pending.clone(), last.clone(), stop.clone());
            std::thread::Builder::new().name("gy-fs-flush".into()).spawn(move || {
                while !stop.load(Ordering::SeqCst) {
                    std::thread::sleep(DEBOUNCE / 4);
                    if last.lock().unwrap().elapsed() >= DEBOUNCE && !pending.lock().unwrap().flush() {
                        return;
                    }
                }
            })?;
        }
        let stop2 = stop.clone();
        let thread = std::thread::Builder::new().name("gy-fs-watch".into()).spawn(move || {
            let mut buf = vec![0u32; 16 << 10]; // 64 KiB, DWORD aligned
            while !stop2.load(Ordering::SeqCst) {
                let mut returned = 0u32;
                // SAFETY: synchronous call on a directory handle we own; the
                // buffer is DWORD-aligned and writable for its byte length.
                let ok = unsafe {
                    ReadDirectoryChangesW(
                        raw as windows_sys::Win32::Foundation::HANDLE,
                        buf.as_mut_ptr().cast(),
                        (buf.len() * 4) as u32,
                        1,
                        FILE_NOTIFY_CHANGE_FILE_NAME
                            | FILE_NOTIFY_CHANGE_DIR_NAME
                            | FILE_NOTIFY_CHANGE_LAST_WRITE
                            | FILE_NOTIFY_CHANGE_SIZE,
                        &mut returned,
                        std::ptr::null_mut(),
                        None,
                    )
                };
                if ok == 0 || stop2.load(Ordering::SeqCst) {
                    return;
                }
                let mut p = pending.lock().unwrap();
                if returned == 0 {
                    // Overflow: events were lost.
                    p.lost();
                } else {
                    // SAFETY: reinterpreting our own buffer as bytes.
                    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), returned as usize) };
                    for rel in parse_notify(bytes) {
                        let full = root.join(&rel);
                        p.add(full.parent().map(Path::to_path_buf).unwrap_or_else(|| root.clone()));
                        // A changed directory may be a new or renamed tree.
                        p.add(full);
                    }
                }
                *last.lock().unwrap() = std::time::Instant::now();
            }
        })?;
        Ok(Watcher { stop, handle: Some(dir), thread: Some(thread) })
    }

    /// Relative paths of a FILE_NOTIFY_INFORMATION chain.
    fn parse_notify(b: &[u8]) -> Vec<String> {
        let mut out = Vec::new();
        let mut off = 0usize;
        while off + 12 <= b.len() {
            let next = u32::from_le_bytes(b[off..off + 4].try_into().unwrap()) as usize;
            let len = u32::from_le_bytes(b[off + 8..off + 12].try_into().unwrap()) as usize;
            if off + 12 + len > b.len() {
                break;
            }
            let units: Vec<u16> = b[off + 12..off + 12 + len].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            out.push(String::from_utf16_lossy(&units));
            if next == 0 {
                break;
            }
            off += next;
        }
        out
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    const MASK: u32 = libc::IN_CREATE
        | libc::IN_DELETE
        | libc::IN_MOVED_FROM
        | libc::IN_MOVED_TO
        | libc::IN_CLOSE_WRITE
        | libc::IN_DELETE_SELF
        | libc::IN_MOVE_SELF
        | libc::IN_ONLYDIR;

    struct Inotify {
        fd: i32,
        wds: HashMap<i32, PathBuf>,
    }

    impl Inotify {
        fn add_tree(&mut self, dir: &Path) {
            let mut stack = vec![dir.to_path_buf()];
            while let Some(d) = stack.pop() {
                let Ok(c) = CString::new(d.as_os_str().as_bytes()) else { continue };
                // SAFETY: valid inotify fd and NUL-terminated path.
                let wd = unsafe { libc::inotify_add_watch(self.fd, c.as_ptr(), MASK) };
                if wd < 0 {
                    continue;
                }
                self.wds.insert(wd, d.clone());
                if let Ok(rd) = std::fs::read_dir(&d) {
                    for e in rd.flatten() {
                        if e.file_type().is_ok_and(|t| t.is_dir()) {
                            stack.push(e.path());
                        }
                    }
                }
            }
        }
    }

    impl Drop for Inotify {
        fn drop(&mut self) {
            // SAFETY: closing the fd we own.
            unsafe { libc::close(self.fd) };
        }
    }

    pub fn start(root: PathBuf, tx: Sender<Batch>) -> std::io::Result<Watcher> {
        // SAFETY: plain syscall.
        let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let mut ino = Inotify { fd, wds: HashMap::new() };
        ino.add_tree(&root);
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let thread = std::thread::Builder::new().name("gy-fs-watch".into()).spawn(move || {
            let mut co = Coalescer::new(root.clone(), tx);
            let mut buf = vec![0u8; 64 << 10];
            let mut quiet_since: Option<std::time::Instant> = None;
            while !stop2.load(Ordering::SeqCst) {
                let mut pfd = libc::pollfd { fd: ino.fd, events: libc::POLLIN, revents: 0 };
                // SAFETY: one valid pollfd.
                let r = unsafe { libc::poll(&mut pfd, 1, 200) };
                if r > 0 {
                    // SAFETY: reading into our buffer from our fd.
                    let n = unsafe { libc::read(ino.fd, buf.as_mut_ptr().cast(), buf.len()) };
                    if n > 0 {
                        let mut off = 0usize;
                        let n = n as usize;
                        while off + 16 <= n {
                            let wd = i32::from_ne_bytes(buf[off..off + 4].try_into().unwrap());
                            let mask = u32::from_ne_bytes(buf[off + 4..off + 8].try_into().unwrap());
                            let len = u32::from_ne_bytes(buf[off + 12..off + 16].try_into().unwrap()) as usize;
                            let name_bytes = &buf[off + 16..(off + 16 + len).min(n)];
                            let name = String::from_utf8_lossy(name_bytes.split(|&b| b == 0).next().unwrap_or(&[])).into_owned();
                            if mask & libc::IN_Q_OVERFLOW != 0 {
                                co.lost();
                            } else if let Some(dir) = ino.wds.get(&wd).cloned() {
                                co.add(dir.clone());
                                if mask & libc::IN_ISDIR != 0 && mask & (libc::IN_CREATE | libc::IN_MOVED_TO) != 0 {
                                    let child = dir.join(&name);
                                    ino.add_tree(&child);
                                    co.add(child);
                                }
                                if mask & (libc::IN_DELETE_SELF | libc::IN_IGNORED) != 0 {
                                    ino.wds.remove(&wd);
                                }
                            }
                            off += 16 + len;
                        }
                        quiet_since = Some(std::time::Instant::now());
                    }
                } else if let Some(t) = quiet_since
                    && t.elapsed() >= DEBOUNCE
                {
                    quiet_since = None;
                    if !co.flush() {
                        return;
                    }
                }
            }
        })?;
        Ok(Watcher { stop, thread: Some(thread) })
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod imp {
    use super::*;

    pub fn start(root: PathBuf, tx: Sender<Batch>) -> std::io::Result<Watcher> {
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let thread = std::thread::Builder::new().name("gy-fs-poll".into()).spawn(move || {
            let mut waited = Duration::ZERO;
            while !stop2.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(200));
                waited += Duration::from_millis(200);
                if waited >= POLL_INTERVAL {
                    waited = Duration::ZERO;
                    if tx.send(Batch { root: root.clone(), dirs: Vec::new(), rescan: true }).is_err() {
                        return;
                    }
                }
            }
        })?;
        Ok(Watcher { stop, thread: Some(thread) })
    }
}

#[cfg(all(test, any(windows, target_os = "linux")))]
mod tests {
    use super::*;

    #[test]
    fn reports_changed_directories() {
        let dir = std::env::temp_dir().join(format!("gy-watch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let (w, rx) = Watcher::start(&dir).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        std::fs::write(dir.join("sub/new.md"), b"x").unwrap();
        let batch = rx.recv_timeout(Duration::from_secs(10)).expect("a batch");
        assert_eq!(batch.root, dir);
        assert!(batch.dirs.iter().any(|d| d.ends_with("sub")), "{batch:?}");
        // Changes in the root and below it in one burst: both reported.
        std::fs::write(dir.join("top.md"), b"x").unwrap();
        std::fs::write(dir.join("sub/deeper.md"), b"x").unwrap();
        let mut seen = BTreeSet::new();
        while let Ok(b) = rx.recv_timeout(Duration::from_secs(3)) {
            assert!(!b.rescan, "{b:?}");
            seen.extend(b.dirs);
            if seen.contains(&dir) && seen.contains(&dir.join("sub")) {
                break;
            }
        }
        assert!(seen.contains(&dir) && seen.contains(&dir.join("sub")), "{seen:?}");
        drop(w);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn lost_events_ask_for_a_rescan() {
        let (tx, rx) = channel();
        let mut co = Coalescer::new(PathBuf::from("/r"), tx);
        co.add(PathBuf::from("/r/a"));
        co.lost();
        assert!(co.flush());
        assert_eq!(rx.recv().unwrap(), Batch { root: PathBuf::from("/r"), dirs: Vec::new(), rescan: true });
        co.add(PathBuf::from("/r"));
        co.add(PathBuf::from("/r/a"));
        assert!(co.flush());
        assert_eq!(rx.recv().unwrap(), Batch { root: PathBuf::from("/r"), dirs: vec![PathBuf::from("/r"), PathBuf::from("/r/a")], rescan: false });
        // Nothing pending: nothing sent.
        assert!(co.flush());
        assert!(rx.try_recv().is_err());
    }
}
