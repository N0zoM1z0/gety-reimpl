//! One poll: spawn Deno with the runner, send the StartFrame, read frames,
//! enforce the idle timeout, cancel by closing stdin and kill after a
//! grace period.

use crate::wire::{self, Frame, MAX_FRAME_BYTES, Update};
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

/// A poll without any frame for this long is hung.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(600);
/// How long a cancelled runner may take to exit before it is killed.
pub const CANCEL_GRACE: Duration = Duration::from_secs(5);

/// Shared cancel flag of a running poll.
#[derive(Clone, Debug, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn new() -> CancelToken {
        CancelToken::default()
    }
    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// Everything needed to start the runner.
pub struct Launch {
    pub deno: PathBuf,
    /// Arguments after `deno`: `run`, flags, runner, root, entry.
    pub args: Vec<String>,
    pub cwd: PathBuf,
    /// Variables to set (after removing the inherited ones in `env_remove`).
    pub env: Vec<(String, String)>,
    /// Inherited variables to drop: exact names, or prefixes ending in `*`.
    pub env_remove: Vec<String>,
    /// The StartFrame line (without newline).
    pub start_frame: Vec<u8>,
    pub idle_timeout: Duration,
    pub cancel_grace: Duration,
}

/// How a poll ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// `poll_done` and a clean exit.
    Done,
    Cancelled,
    Failed(String),
}

/// Receives what the runner sends.
pub trait Sink {
    /// A batch; `state` is `Some` when the frame carries a checkpoint.
    /// An error fails the poll.
    fn batch(&mut self, updates: Vec<Update>, state: Option<Value>) -> Result<(), String>;
    fn log(&mut self, level: &str, message: &str);
}

enum Msg {
    Line(Vec<u8>),
    TooLong,
    ReadError(String),
}

/// Run one poll to its end.
pub fn run(l: Launch, cancel: &CancelToken, sink: &mut dyn Sink) -> Outcome {
    let mut cmd = Command::new(&l.deno);
    cmd.args(&l.args).current_dir(&l.cwd).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    for (k, _) in std::env::vars_os() {
        let k = k.to_string_lossy();
        let drop = l.env_remove.iter().any(|r| match r.strip_suffix('*') {
            Some(prefix) => k.starts_with(prefix),
            None => *k == **r,
        });
        if drop {
            cmd.env_remove(k.as_ref());
        }
    }
    for (k, v) in &l.env {
        cmd.env(k, v);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return Outcome::Failed(format!("failed to spawn Deno process: {e}")),
    };
    let mut stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    // stderr: forwarded to the log, the tail kept for error messages.
    let (etx, erx) = mpsc::channel::<String>();
    if let Some(err) = stderr {
        std::thread::Builder::new()
            .name("gy-deno-stderr".into())
            .spawn(move || {
                let mut r = BufReader::new(err);
                let mut buf = Vec::new();
                loop {
                    buf.clear();
                    match r.by_ref().take(64 * 1024).read_until(b'\n', &mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            let line = String::from_utf8_lossy(&buf).trim_end().to_string();
                            if !line.is_empty() && etx.send(line).is_err() {
                                break;
                            }
                        }
                    }
                }
            })
            .ok();
    }

    // stdout: lines, each within the frame budget.
    let (tx, rx) = mpsc::channel::<Msg>();
    if let Some(out) = stdout {
        std::thread::Builder::new()
            .name("gy-deno-stdout".into())
            .spawn(move || {
                let mut r = BufReader::with_capacity(256 * 1024, out);
                loop {
                    let mut buf = Vec::new();
                    match r.by_ref().take(MAX_FRAME_BYTES as u64 + 1).read_until(b'\n', &mut buf) {
                        Ok(0) => break,
                        Ok(_) => {
                            if buf.last() == Some(&b'\n') {
                                buf.pop();
                                if buf.last() == Some(&b'\r') {
                                    buf.pop();
                                }
                            } else if buf.len() > MAX_FRAME_BYTES {
                                let _ = tx.send(Msg::TooLong);
                                break;
                            }
                            if tx.send(Msg::Line(buf)).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Msg::ReadError(e.to_string()));
                            break;
                        }
                    }
                }
            })
            .ok();
    }

    let mut stderr_tail: Vec<String> = Vec::new();
    let drain_stderr = |sink: &mut dyn Sink, tail: &mut Vec<String>| {
        while let Ok(line) = erx.try_recv() {
            sink.log("stderr", &line);
            tail.push(line);
            if tail.len() > 20 {
                tail.remove(0);
            }
        }
    };

    if let Some(w) = stdin.as_mut() {
        let mut frame = l.start_frame.clone();
        frame.push(b'\n');
        if let Err(e) = w.write_all(&frame).and_then(|_| w.flush()) {
            let _ = child.kill();
            let _ = child.wait();
            drain_stderr(sink, &mut stderr_tail);
            return Outcome::Failed(format!("failed to write StartFrame to stdin: {e}{}", tail_text(&stderr_tail)));
        }
    }

    let mut last_activity = Instant::now();
    let mut terminal: Option<Result<(), String>> = None;
    // Once the poll is being stopped: its outcome and when to kill.
    let mut stopping: Option<(Outcome, Instant)> = None;
    let mut stdout_open = true;
    loop {
        drain_stderr(sink, &mut stderr_tail);
        if stopping.is_none() {
            let why = if cancel.is_cancelled() {
                Some(Outcome::Cancelled)
            } else if last_activity.elapsed() >= l.idle_timeout {
                Some(Outcome::Failed(if stdout_open {
                    format!("no frame from the connector for {} s; the poll was cancelled as hung", l.idle_timeout.as_secs())
                } else {
                    format!("the connector did not exit within {} s", l.idle_timeout.as_secs())
                }))
            } else {
                None
            };
            if let Some(o) = why {
                // Closing stdin is the cancel signal; the runner gets a grace period.
                drop(stdin.take());
                stopping = Some((o, Instant::now() + l.cancel_grace));
            }
        }
        if stopping.as_ref().is_some_and(|(_, deadline)| Instant::now() >= *deadline) {
            let _ = child.kill();
            break;
        }
        if !stdout_open {
            match child.try_wait() {
                Ok(None) => std::thread::sleep(Duration::from_millis(20)),
                _ => break,
            }
            continue;
        }
        let msg = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(m) => m,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => {
                stdout_open = false;
                drop(stdin.take());
                continue;
            }
        };
        last_activity = Instant::now();
        let parsed = match msg {
            Msg::Line(b) => wire::parse_frame(&b).map_err(|e| format!("invalid IPC frame: {e}")),
            Msg::TooLong => Err(format!("frame exceeded max line size of {MAX_FRAME_BYTES} bytes")),
            Msg::ReadError(e) => Err(format!("stdout read error: {e}")),
        };
        let failure = match parsed {
            Err(e) => Some(e),
            // While stopping only log lines matter.
            Ok(Frame::Log { level, message }) => {
                sink.log(&level, &message);
                None
            }
            Ok(_) if stopping.is_some() => None,
            Ok(_) if terminal.is_some() => Some("the connector sent a frame after its terminal frame".to_string()),
            Ok(Frame::Batch { updates, state }) => sink.batch(updates, state).err(),
            Ok(Frame::PollDone) => {
                terminal = Some(Ok(()));
                None
            }
            Ok(Frame::Error { message, stack, permission }) => {
                if let Some(s) = &stack {
                    sink.log("error", s);
                }
                terminal = Some(Err(match permission {
                    Some(p) => p.message(),
                    None => message,
                }));
                None
            }
        };
        if let Some(f) = failure
            && stopping.is_none()
        {
            drop(stdin.take());
            stopping = Some((Outcome::Failed(f), Instant::now() + l.cancel_grace));
        }
    }
    let status = child.wait().ok();
    // Give the stderr reader a moment to deliver the last lines.
    std::thread::sleep(Duration::from_millis(20));
    drain_stderr(sink, &mut stderr_tail);
    if let Some((o, _)) = stopping {
        return o;
    }
    let code = status.map(|s| s.code().map(|c| c.to_string()).unwrap_or_else(|| "a signal".into())).unwrap_or_else(|| "?".into());
    match terminal {
        Some(Ok(())) if status.is_some_and(|s| s.success()) => Outcome::Done,
        Some(Ok(())) => Outcome::Failed(format!("the connector exited with {code} after poll_done")),
        Some(Err(m)) => Outcome::Failed(m),
        None => Outcome::Failed(format!("the connector exited ({code}) without poll_done{}", tail_text(&stderr_tail))),
    }
}

fn tail_text(tail: &[String]) -> String {
    if tail.is_empty() { String::new() } else { format!(": {}", tail[tail.len().saturating_sub(5)..].join(" | ")) }
}
