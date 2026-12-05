//! The data-sharing prompt: with `general.data_sharing_control` set to
//! `ask_every_time`, an API or MCP client's request for document data
//! waits for the user's answer here (Yes / No). Prompts appear one at a
//! time, on top of other windows; an unanswered prompt cancels the request
//! after two minutes. Never installed in self-tests.

use crate::i18n::{S, sharing_what, t, tf};
use crate::util::WStr;
use gy_host::plug::{Consent, SharingGate};
use std::sync::Mutex;
use std::sync::mpsc;
use std::time::Duration;
use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{IDYES, MB_ICONQUESTION, MB_SETFOREGROUND, MB_TOPMOST, MB_YESNO, MessageBoxW};

/// How long a request waits for an answer.
const WAIT: Duration = Duration::from_secs(120);

#[derive(Default)]
pub struct Prompt {
    /// One prompt at a time.
    turn: Mutex<()>,
}

impl SharingGate for Prompt {
    fn ask(&self, client: &str, what: &str) -> Consent {
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        let text = tf(S::ShareAsk, &[&client, &sharing_what(what)]);
        let (tx, rx) = mpsc::channel();
        let spawned = std::thread::Builder::new().name("gy-share-prompt".into()).spawn(move || {
            let body = WStr::new(&text);
            let title = WStr::new(t(S::ShareTitle));
            // SAFETY: an ownerless modal message box; the strings outlive the call.
            let r = unsafe { MessageBoxW(HWND::default(), body.pcwstr(), title.pcwstr(), MB_YESNO | MB_ICONQUESTION | MB_TOPMOST | MB_SETFOREGROUND) };
            let _ = tx.send(if r == IDYES { Consent::Allow } else { Consent::Deny });
        });
        if spawned.is_err() {
            return Consent::Cancel;
        }
        rx.recv_timeout(WAIT).unwrap_or(Consent::Cancel)
    }
}
