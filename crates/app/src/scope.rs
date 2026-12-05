//! The scope wizard's portable part: the places it offers, which paths
//! "Index" adds, and the small app state file that remembers the wizard
//! was answered (`<profile>/app-state.json`, the app's own; the host's
//! settings stay in the reference's shape).
//!
//! The wizard is offered when the app starts with no source at all and
//! the user has not answered it before (Index, Skip or closing it).

#![cfg_attr(not(windows), allow(dead_code))] // used by the Windows UI modules

use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// What a candidate place is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A known folder (Documents, Desktop, Downloads, Pictures).
    Known,
    /// A whole fixed drive.
    Drive,
    /// Picked with "Add folder…".
    Added,
}

/// One place the wizard offers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub kind: Kind,
    pub label: String,
    pub path: String,
    pub checked: bool,
}

impl Candidate {
    pub fn new(kind: Kind, label: impl Into<String>, path: impl Into<String>, checked: bool) -> Candidate {
        Candidate { kind, label: label.into(), path: path.into(), checked }
    }

    /// The folder list holds known and added folders; drives have their own.
    pub fn is_drive(&self) -> bool {
        self.kind == Kind::Drive
    }
}

/// A path for comparisons: forward slashes as backslashes, no trailing
/// separator (but `C:\` keeps its own), lower case.
fn norm(p: &str) -> String {
    let mut s = p.trim().replace('/', "\\").to_lowercase();
    while s.len() > 3 && s.ends_with('\\') {
        s.pop();
    }
    if s.len() == 2 && s.ends_with(':') {
        s.push('\\');
    }
    s
}

/// Whether `inner` is `outer` or lies inside it (Windows rules: case
/// does not matter, `\` and `/` are the same).
pub fn is_within(inner: &str, outer: &str) -> bool {
    let (i, o) = (norm(inner), norm(outer));
    if i == o {
        return true;
    }
    let prefix = if o.ends_with('\\') { o } else { format!("{o}\\") };
    i.starts_with(&prefix)
}

/// The paths "Index" adds: the checked candidates in order, without
/// duplicates and without places inside another chosen place (the outer
/// source covers them).
pub fn plan(cands: &[Candidate]) -> Vec<String> {
    let chosen: Vec<&Candidate> = cands.iter().filter(|c| c.checked && !c.path.trim().is_empty()).collect();
    let mut out: Vec<String> = Vec::new();
    for (k, c) in chosen.iter().enumerate() {
        let covered = chosen.iter().enumerate().any(|(j, o)| {
            j != k && is_within(&c.path, &o.path) && (norm(&c.path) != norm(&o.path) || j < k)
        });
        if !covered {
            out.push(c.path.clone());
        }
    }
    out
}

/// Whether `path` is already offered.
pub fn listed(cands: &[Candidate], path: &str) -> bool {
    cands.iter().any(|c| norm(&c.path) == norm(path))
}

/// The leaf name of a folder (`C:\a\Notes` → `Notes`, `D:\` → `D:\`).
pub fn leaf(path: &str) -> String {
    let t = path.trim_end_matches(['\\', '/']);
    match t.rsplit(['\\', '/']).next() {
        Some(l) if !l.is_empty() && !l.ends_with(':') => l.to_string(),
        _ => path.to_string(),
    }
}

/// `GB`-style size for drive labels.
pub fn drive_size(bytes: u64) -> String {
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let g = bytes as f64 / GB;
    if g >= 1024.0 { format!("{:.1} TB", g / 1024.0) } else if g >= 10.0 { format!("{g:.0} GB") } else { format!("{g:.1} GB") }
}

/// Candidates for screenshots and documentation (no real user paths).
pub fn sample_candidates() -> Vec<Candidate> {
    use crate::i18n::{S, t};
    vec![
        Candidate::new(Kind::Known, t(S::KnownDocuments), r"C:\Users\you\Documents", true),
        Candidate::new(Kind::Known, t(S::KnownDesktop), r"C:\Users\you\Desktop", true),
        Candidate::new(Kind::Known, t(S::KnownDownloads), r"C:\Users\you\Downloads", true),
        Candidate::new(Kind::Known, t(S::KnownPictures), r"C:\Users\you\Pictures", false),
        Candidate::new(Kind::Drive, format!("{} (C:) \u{00B7} 476 GB", t(S::DriveLocal)), r"C:\", false),
        Candidate::new(Kind::Drive, "Data (D:) \u{00B7} 1.8 TB", r"D:\", false),
    ]
}

// ---------------------------------------------------------------- app state

/// The app's own small state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AppState {
    /// The scope wizard was answered (Index, Skip or closed).
    pub wizard_done: bool,
}

pub fn state_path(profile: &Path) -> PathBuf {
    profile.join("app-state.json")
}

fn read_json(path: &Path) -> Value {
    std::fs::read(path).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).filter(Value::is_object).unwrap_or_else(|| json!({}))
}

pub fn load_state(path: &Path) -> AppState {
    let v = read_json(path);
    AppState { wizard_done: v["wizard_done"].as_bool().unwrap_or(false) }
}

/// Write the state, keeping fields this version does not know.
pub fn save_state(path: &Path, st: &AppState) -> std::io::Result<()> {
    let mut v = read_json(path);
    v["wizard_done"] = json!(st.wizard_done);
    let bytes = serde_json::to_vec_pretty(&v).map_err(std::io::Error::other)?;
    gy_host::paths::write_atomic(path, &bytes)
}

/// Whether the wizard should be offered at startup.
pub fn should_offer(source_count: usize, st: &AppState) -> bool {
    source_count == 0 && !st.wizard_done
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(path: &str, checked: bool) -> Candidate {
        Candidate::new(Kind::Known, leaf(path), path, checked)
    }

    #[test]
    fn plans_checked_places_without_overlap() {
        let cands = vec![
            c(r"C:\Users\me\Documents", true),
            c(r"C:\Users\me\Desktop", false),
            c(r"C:\Users\me\Downloads", true),
            c(r"c:\users\me\documents\", true), // the same folder again
            c(r"C:\Users\me\Documents\Notes", true), // inside Documents
            c(r"C:\Users\me\Documents2", true), // a sibling, not inside
            Candidate::new(Kind::Drive, "D:", r"D:\", true),
            c(r"D:\Work", true), // inside the D: drive
            c("", true),
        ];
        assert_eq!(plan(&cands), vec![r"C:\Users\me\Documents", r"C:\Users\me\Downloads", r"C:\Users\me\Documents2", r"D:\"]);
        assert!(plan(&cands.iter().map(|x| Candidate { checked: false, ..x.clone() }).collect::<Vec<_>>()).is_empty());
        // A checked drive swallows folders on it, whatever the order.
        let cands = vec![c(r"C:\a", true), Candidate::new(Kind::Drive, "C:", "C:", true)];
        assert_eq!(plan(&cands), vec!["C:".to_string()]);
    }

    #[test]
    fn paths_compare_like_windows() {
        assert!(is_within(r"C:\A\b", r"c:\a"));
        assert!(is_within(r"C:/A/b/", r"C:\a\"));
        assert!(is_within(r"C:\a", r"C:\a"));
        assert!(!is_within(r"C:\ab", r"C:\a"));
        assert!(is_within(r"D:\x", r"D:\"));
        assert!(is_within(r"D:\x", "D:"));
        assert!(!is_within(r"E:\x", r"D:\"));
        assert!(listed(&[c(r"C:\a\", false)], "c:/A"));
        assert_eq!(leaf(r"C:\Users\me\Notes\"), "Notes");
        assert_eq!(leaf(r"D:\"), r"D:\");
        assert_eq!(drive_size(512 << 30), "512 GB");
        assert_eq!(drive_size(3 << 29), "1.5 GB");
        assert_eq!(drive_size(2 << 40), "2.0 TB");
        assert!(sample_candidates().iter().any(Candidate::is_drive));
    }

    #[test]
    fn state_round_trip() {
        let dir = std::env::temp_dir().join(format!("gy-app-state-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = state_path(&dir);
        let _ = std::fs::remove_file(&p);
        let st = load_state(&p);
        assert_eq!(st, AppState::default());
        assert!(should_offer(0, &st));
        assert!(!should_offer(1, &st));
        std::fs::write(&p, br#"{"other": 5}"#).unwrap();
        save_state(&p, &AppState { wizard_done: true }).unwrap();
        let st = load_state(&p);
        assert!(st.wizard_done && !should_offer(0, &st));
        let v: Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        assert_eq!(v["other"], 5); // unknown fields are kept
        std::fs::write(&p, b"not json").unwrap();
        assert_eq!(load_state(&p), AppState::default());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
