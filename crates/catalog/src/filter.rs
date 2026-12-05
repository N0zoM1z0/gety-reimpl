//! Which file-system entries a source indexes.
//!
//! Mirrors the reference's `fs_index_settings`: three built-in exclusions
//! (hidden, system and temporary files) plus user rules — file-name globs,
//! path globs, excluded extensions and excluded folders. A folder that is
//! excluded is skipped with everything below it.
//!
//! Built-in rules, measured with a probe corpus indexed by the reference
//! (`tools/oracle/probe_filter.py`, `docs/reverse-engineering/04-search.md`):
//!
//! * hidden: the `HIDDEN` attribute, or a name starting with `.` (files and
//!   folders, every platform);
//! * system: the `SYSTEM` attribute;
//! * temporary: Office owner files (`~$*`), any file or folder name with a
//!   *word component* (split at separators, digits and camelCase humps,
//!   case-insensitive) equal to `cache`, `cached`, `log`, `logs`, `temp` or
//!   `tmp` — `probeTmpFile.txt` and `MyLogFolder` are excluded,
//!   `precachepost.txt` is not — and folders named `node_modules` or
//!   `venv`;
//! * always: the operating system's own folders (`%SystemRoot%`,
//!   `%ProgramData%`, `%ProgramFiles%`, `%ProgramFiles(x86)%`,
//!   `%USERPROFILE%\AppData`, `Windows.old`, `$WINDOWS.~BT`,
//!   `$Windows.~WS`, and folders named `WindowsApps`, `Windows Kits`,
//!   `Program Files`, `Program Files (x86)`, `ProgramData`) plus two
//!   chat-app databases (`**/nt_qq/nt_db/**`, `**/PDD/CmtData/**`), as
//!   listed in the reference binary.

use gy_core::FileAttributes;

/// User-facing filter settings (`fs_index_settings`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilterSettings {
    pub hidden_files: bool,
    pub system_files: bool,
    pub temp_files: bool,
    pub filename_glob_patterns: Vec<String>,
    pub path_glob_patterns: Vec<String>,
    pub exclude_exts: Vec<String>,
    pub exclude_folders: Vec<String>,
}

impl Default for FilterSettings {
    fn default() -> Self {
        FilterSettings {
            hidden_files: true,
            system_files: true,
            temp_files: true,
            filename_glob_patterns: Vec::new(),
            path_glob_patterns: Vec::new(),
            exclude_exts: Vec::new(),
            exclude_folders: Vec::new(),
        }
    }
}

/// Folder names excluded wherever they occur.
const SYSTEM_DIR_NAMES: &[&str] = &["windowsapps", "windows kits", "program files", "program files (x86)", "programdata"];
/// Absolute folders excluded, with environment variables expanded at run time.
const SYSTEM_DIR_PATHS: &[&str] = &[
    "%SystemDrive%\\Windows.old",
    "%SystemDrive%\\$WINDOWS.~BT",
    "%SystemDrive%\\$Windows.~WS",
    "%ProgramData%",
    "%SystemRoot%",
    "%USERPROFILE%\\AppData",
    "%ProgramW6432%",
    "%ProgramFiles(x86)%",
];
const BUILTIN_PATH_GLOBS: &[&str] = &["**/nt_qq/nt_db/**", "**/pdd/cmtdata/**"];
const TEMP_WORDS: &[&str] = &["cache", "cached", "log", "logs", "temp", "tmp"];
const TEMP_DIR_NAMES: &[&str] = &["node_modules", "venv"];

/// A glob compiled once: its lower-cased characters and a run of literal
/// characters every match contains (a cheap test before matching).
#[derive(Clone, Debug, Default)]
struct Glob {
    chars: Vec<char>,
    literal: String,
}

impl Glob {
    fn new(pattern: &str) -> Glob {
        let chars: Vec<char> = pattern.to_lowercase().chars().collect();
        let literal = required_literal(&chars);
        Glob { chars, literal }
    }

    /// `text` must be lower-cased already.
    fn matches(&self, text: &str) -> bool {
        text.contains(self.literal.as_str()) && glob_at(&self.chars, &text.chars().collect::<Vec<_>>())
    }
}

/// The longest run of characters a glob matches only literally: every
/// matching text contains it. A `/` right after `**` is left out (`**/`
/// also matches nothing), classes and wildcards end a run.
fn required_literal(p: &[char]) -> String {
    let (mut best, mut cur) = (String::new(), String::new());
    let mut flush = |cur: &mut String| {
        if cur.len() > best.len() {
            best = cur.clone();
        }
        cur.clear();
    };
    let mut i = 0;
    while i < p.len() {
        match p[i] {
            '*' => {
                flush(&mut cur);
                let deep = p.get(i + 1) == Some(&'*');
                i += if deep { 2 } else { 1 };
                if deep && p.get(i) == Some(&'/') {
                    i += 1;
                }
            }
            '?' => {
                flush(&mut cur);
                i += 1;
            }
            '[' => {
                flush(&mut cur);
                // A class matches one character; an unterminated one is a
                // literal `[`, left out to stay on the safe side.
                i = class(p, i, '\0').map_or(i + 1, |(_, next)| next);
            }
            c => {
                cur.push(c);
                i += 1;
            }
        }
    }
    flush(&mut cur);
    best
}

thread_local! {
    /// Scratch for lower-cased names and normalised paths.
    static SCRATCH: std::cell::RefCell<(String, String)> = const { std::cell::RefCell::new((String::new(), String::new())) };
}

/// `name` lower-cased into `out` (ASCII without allocating).
fn lower_into(name: &str, out: &mut String) {
    out.clear();
    if name.is_ascii() {
        out.push_str(name);
        out.make_ascii_lowercase();
    } else {
        out.push_str(&name.to_lowercase());
    }
}

/// [`normalize_path`] into `out` (ASCII without allocating).
fn normalize_into(p: &str, out: &mut String) {
    out.clear();
    if !p.is_ascii() {
        out.push_str(&normalize_path(p));
        return;
    }
    out.extend(p.bytes().map(|b| if b == b'\\' { '/' } else { b.to_ascii_lowercase() as char }));
    while out.ends_with('/') {
        out.pop();
    }
    if out.is_empty() {
        out.push('/');
    }
}

/// Compiled filter.
#[derive(Clone, Debug, Default)]
pub struct Filter {
    s: FilterSettings,
    exts: Vec<String>,
    /// User folders plus the expanded built-in system folders.
    folders: Vec<String>,
    name_globs: Vec<Glob>,
    /// Built-in and user path globs, normalised.
    path_globs: Vec<Glob>,
}

impl Filter {
    pub fn new(s: FilterSettings) -> Filter {
        let exts = s.exclude_exts.iter().map(|e| e.trim_start_matches('.').to_lowercase()).collect();
        let mut folders: Vec<String> = s.exclude_folders.iter().map(|f| normalize_path(f)).collect();
        folders.extend(SYSTEM_DIR_PATHS.iter().filter_map(|p| expand_env(p)).map(|p| normalize_path(&p)));
        let name_globs = s.filename_glob_patterns.iter().map(|g| Glob::new(g)).collect();
        let path_globs = BUILTIN_PATH_GLOBS.iter().map(|g| Glob::new(g)).chain(s.path_glob_patterns.iter().map(|g| Glob::new(&normalize_path(g)))).collect();
        Filter { s, exts, folders, name_globs, path_globs }
    }

    pub fn settings(&self) -> &FilterSettings {
        &self.s
    }

    /// The filter for a source rooted at `root`: excluded folders that
    /// contain the root (a source the user added inside `AppData`, say) do
    /// not apply to it — only exclusions below the root do.
    pub fn for_root(&self, root: &str) -> Filter {
        let r = normalize_path(root);
        let folders = self
            .folders
            .iter()
            .filter(|f| !(r == **f || (r.starts_with(f.as_str()) && r.as_bytes().get(f.len()) == Some(&b'/'))))
            .cloned()
            .collect();
        Filter { folders, ..self.clone() }
    }

    /// Whether an entry is excluded. `path` is its full path, `name` its
    /// last component.
    pub fn excludes(&self, path: &str, name: &str, attrs: FileAttributes, is_dir: bool) -> bool {
        if self.s.hidden_files && (attrs.intersects(FileAttributes::HIDDEN) || name.starts_with('.')) {
            return true;
        }
        if self.s.system_files && attrs.intersects(FileAttributes::SYSTEM) {
            return true;
        }
        // Called for every entry of every walk: compiled globs, scratch
        // buffers instead of fresh strings, cheap tests first.
        SCRATCH.with(|s| {
            let (lname, p) = &mut *s.borrow_mut();
            lower_into(name, lname);
            // A temp word is a word component; a name holding none of them
            // as a substring has none.
            let temp_word = || ["cache", "log", "temp", "tmp"].iter().any(|w| lname.contains(w)) && word_components(name).any(|w| TEMP_WORDS.iter().any(|t| t.eq_ignore_ascii_case(w)));
            if self.s.temp_files && (lname.starts_with("~$") || (is_dir && TEMP_DIR_NAMES.contains(&lname.as_str())) || temp_word()) {
                return true;
            }
            if is_dir && SYSTEM_DIR_NAMES.contains(&lname.as_str()) {
                return true;
            }
            if !is_dir && let Some(e) = ext_of(lname) && self.exts.iter().any(|x| x == e) {
                return true;
            }
            if self.name_globs.iter().any(|g| g.matches(lname)) {
                return true;
            }
            normalize_into(path, p);
            if self.path_globs.iter().any(|g| g.matches(p)) {
                return true;
            }
            is_dir && self.folders.iter().any(|f| p == f || (p.starts_with(f.as_str()) && p.as_bytes().get(f.len()) == Some(&b'/')))
        })
    }
}

/// Word components of a name: runs of letters or digits, split at every
/// other character, at letter/digit changes and at camelCase humps
/// (`probeTmpFile` → `probe`, `Tmp`, `File`; `HTTPServer` → `HTTP`, `Server`).
pub fn word_components(name: &str) -> impl Iterator<Item = &str> {
    let chars: Vec<(usize, char)> = name.char_indices().collect();
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (k, &(i, c)) in chars.iter().enumerate() {
        if !c.is_alphanumeric() {
            if let Some(s) = start.take() {
                out.push(&name[s..i]);
            }
            continue;
        }
        if let Some(s) = start {
            let prev = chars[k - 1].1;
            let next = chars.get(k + 1).map(|&(_, n)| n);
            let hump = (prev.is_lowercase() && c.is_uppercase())
                || (prev.is_uppercase() && c.is_uppercase() && next.is_some_and(|n| n.is_lowercase()))
                || prev.is_numeric() != c.is_numeric();
            if hump {
                out.push(&name[s..i]);
                start = Some(i);
            }
        } else {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        out.push(&name[s..]);
    }
    out.into_iter()
}

/// Expand `%VAR%` references; `None` when a variable is not set (the
/// folder does not exist on this system).
fn expand_env(p: &str) -> Option<String> {
    let mut out = String::new();
    let mut rest = p;
    while let Some(i) = rest.find('%') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        let j = after.find('%')?;
        out.push_str(&std::env::var(&after[..j]).ok()?);
        rest = &after[j + 1..];
    }
    out.push_str(rest);
    Some(out)
}

fn ext_of(lname: &str) -> Option<&str> {
    lname.rfind('.').map(|i| &lname[i + 1..]).filter(|e| !e.is_empty())
}

/// Lower case, forward slashes, no trailing slash.
fn normalize_path(p: &str) -> String {
    let s = p.replace('\\', "/").to_lowercase();
    let t = s.trim_end_matches('/');
    if t.is_empty() { "/".into() } else { t.to_string() }
}

/// Case-insensitive glob: `*` (any run without `/`), `**` (any run),
/// `?` (one char), `[abc]`/`[a-z]`/`[!a]` (classes).
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_lowercase().chars().collect();
    let t: Vec<char> = text.to_lowercase().chars().collect();
    glob_at(&p, &t)
}

fn glob_at(p: &[char], t: &[char]) -> bool {
    let Some(&first) = p.first() else { return t.is_empty() };
    match first {
        '*' => {
            let deep = p.get(1) == Some(&'*');
            let rest = &p[if deep { 2 } else { 1 }..];
            // `**/` also matches zero directories.
            if deep && rest.first() == Some(&'/') && glob_at(&rest[1..], t) {
                return true;
            }
            for k in 0..=t.len() {
                if glob_at(rest, &t[k..]) {
                    return true;
                }
                if k < t.len() && !deep && t[k] == '/' {
                    break;
                }
            }
            false
        }
        '?' => !t.is_empty() && t[0] != '/' && glob_at(&p[1..], &t[1..]),
        '[' => match (t.first(), class(p, 0, t.first().copied().unwrap_or('\0'))) {
            (Some(_), Some((true, next))) => glob_at(&p[next..], &t[1..]),
            (Some(_), Some((false, _))) | (None, Some(_)) => false,
            // Unterminated class: a literal `[`.
            (_, None) => t.first() == Some(&'[') && glob_at(&p[1..], &t[1..]),
        },
        c => t.first() == Some(&c) && glob_at(&p[1..], &t[1..]),
    }
}

/// Match `c` against the class starting at `p[at] == '['`; returns
/// (matched, index after `]`), or `None` when the class is unterminated.
fn class(p: &[char], at: usize, c: char) -> Option<(bool, usize)> {
    let mut i = at + 1;
    let negate = matches!(p.get(i), Some('!') | Some('^'));
    if negate {
        i += 1;
    }
    let mut matched = false;
    let mut first = true;
    while i < p.len() && (p[i] != ']' || first) {
        first = false;
        if i + 2 < p.len() && p[i + 1] == '-' && p[i + 2] != ']' {
            if p[i] <= c && c <= p[i + 2] {
                matched = true;
            }
            i += 3;
        } else {
            if p[i] == c {
                matched = true;
            }
            i += 1;
        }
    }
    if i >= p.len() {
        return None;
    }
    Some((matched != negate, i + 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_globs_match_like_glob_match() {
        assert_eq!(required_literal(&"**/nt_qq/nt_db/**".chars().collect::<Vec<_>>()), "nt_qq/nt_db/");
        assert_eq!(required_literal(&"[a-c]x*.tmp".chars().collect::<Vec<_>>()), ".tmp");
        let patterns = ["*.bak", "**/node_modules/**", "**/build", "c:/src/**/*.md", "file?.txt", "[a-c]*.txt", "[!a-c]*.txt", "a[", "a/**/b", "**/nt_qq/nt_db/**", "d:/archive/**", "**"];
        let texts = [
            "Report.BAK", "dir/report.bak", "c:/src/app/node_modules/x/y.js", "build", "a/build", "c:/src/a/b/c.md", "file1.txt", "file12.txt", "b.txt", "z.txt", "a[", "a/b",
            "a/x/y/b", "c:/users/me/nt_qq/nt_db/msg.db", "c:/users/me/nt_qq/nt_db", "d:/archive", "d:/archive/old.zip", "", "Ünïcode/Node_Modules/x",
        ];
        for p in patterns {
            let g = Glob::new(p);
            for t in texts {
                assert_eq!(g.matches(&t.to_lowercase()), glob_match(p, t), "{p} vs {t}");
            }
        }
    }

    #[test]
    fn globs() {
        assert!(glob_match("*.bak", "Report.BAK"));
        assert!(!glob_match("*.bak", "dir/report.bak"));
        assert!(glob_match("**/node_modules/**", "c:/src/app/node_modules/x/y.js"));
        assert!(glob_match("**/build", "build"));
        assert!(glob_match("c:/src/**/*.md", "c:/src/a/b/c.md"));
        assert!(glob_match("file?.txt", "file1.txt") && !glob_match("file?.txt", "file12.txt"));
        assert!(glob_match("[a-c]*.txt", "b.txt") && !glob_match("[!a-c]*.txt", "b.txt"));
        assert!(glob_match("a[", "a["));
        assert!(glob_match("*", "") && !glob_match("?", ""));
    }

    #[test]
    fn word_splitting() {
        fn w(n: &str) -> Vec<&str> {
            word_components(n).collect()
        }
        assert_eq!(w("probeTmpFile.txt"), ["probe", "Tmp", "File", "txt"]);
        assert_eq!(w("probe_cache_under.txt"), ["probe", "cache", "under", "txt"]);
        assert_eq!(w("HTTPServer2x"), ["HTTP", "Server", "2", "x"]);
        assert_eq!(w("MyLogFolder"), ["My", "Log", "Folder"]);
        assert_eq!(w("报告 2024.txt"), ["报告", "2024", "txt"]);
    }

    #[test]
    fn builtins_match_the_probe() {
        let f = Filter::new(FilterSettings::default());
        let a = FileAttributes(FileAttributes::ARCHIVE);
        let d = FileAttributes(FileAttributes::DIRECTORY);
        // Excluded by the reference.
        for n in ["cache probe.txt", "probeCachedFile.txt", "probe_logs_under.txt", "tmp probe.txt", "~$owner probe.docx", ".dotfile probe.txt"] {
            assert!(f.excludes(&format!("C:\\p\\{n}"), n, a, false), "{n}");
        }
        for n in ["MyCacheFolder", "logs", "node_modules", "venv", ".dotfolder", "Program Files", "WindowsApps"] {
            assert!(f.excludes(&format!("C:\\p\\{n}"), n, d, true), "{n}");
        }
        assert!(f.excludes("C:\\x\\h.txt", "h.txt", FileAttributes(FileAttributes::HIDDEN), false));
        assert!(f.excludes("C:\\x\\s.txt", "s.txt", FileAttributes(FileAttributes::SYSTEM), false));
        assert!(f.excludes("D:\\u\\nt_qq\\nt_db\\x.txt", "x.txt", a, false));
        // Indexed by the reference.
        for n in ["caches probe.txt", "precachepost probe.txt", "backup probe.txt", "dot.leading probe.txt", "_underscore probe.txt", "node_modules probe.txt"] {
            assert!(!f.excludes(&format!("C:\\p\\{n}"), n, a, false), "{n}");
        }
        for n in ["build", "dist", "env", "site", "packages", "vendor"] {
            assert!(!f.excludes(&format!("C:\\p\\{n}"), n, d, true), "{n}");
        }
        assert!(!f.excludes("C:\\x\\r.txt", "r.txt", FileAttributes(FileAttributes::READONLY), false));
    }

    #[test]
    fn user_rules() {
        let a = FileAttributes(FileAttributes::ARCHIVE);
        let d = FileAttributes(FileAttributes::DIRECTORY);
        let f = Filter::new(FilterSettings {
            hidden_files: false,
            temp_files: false,
            exclude_exts: vec![".PDF".into()],
            filename_glob_patterns: vec!["draft*".into()],
            path_glob_patterns: vec!["**/archive/**".into()],
            exclude_folders: vec!["D:\\Secret\\".into()],
            ..Default::default()
        });
        assert!(!f.excludes("C:\\x\\h.txt", "h.txt", FileAttributes(FileAttributes::HIDDEN), false));
        assert!(!f.excludes("C:\\x\\tmp.txt", "tmp.txt", a, false));
        assert!(f.excludes("C:\\x\\a.pdf", "a.pdf", a, false));
        assert!(f.excludes("C:\\x\\Draft v2.docx", "Draft v2.docx", a, false));
        assert!(f.excludes("C:\\x\\Archive\\old\\a.md", "a.md", a, false));
        assert!(f.excludes("D:\\secret", "secret", d, true));
        assert!(f.excludes("d:\\Secret\\inner", "inner", d, true));
        assert!(!f.excludes("D:\\SecretSauce", "SecretSauce", d, true));
        let inside = f.for_root("D:\\Secret\\Project");
        assert!(!inside.excludes("D:\\Secret\\Project\\docs", "docs", d, true));
    }
}
