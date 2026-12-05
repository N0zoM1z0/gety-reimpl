//! Line-level editing of an `[mcp_servers.<name>]` table in a TOML file
//! (Codex's `config.toml`): every other line is kept exactly as written.
//! Our table carries a marker comment; a table or key of that name without
//! it belongs to the user and is never changed.

pub(crate) const MARK: &str = "# Managed by gety-reimpl";

pub(crate) enum Found {
    None,
    /// Our table: lines `start..end`.
    Ours(usize, usize),
    /// Something of that name we did not write.
    Foreign,
}

/// The dotted name of a table header line (`[a.b]` → `a.b`, quotes
/// dropped), or `None` when the line is not a table header.
fn header(line: &str) -> Option<String> {
    let t = line.trim();
    let t = t.split_once(" #").map_or(t, |(h, _)| h).trim_end();
    if t.starts_with("[[") || !t.starts_with('[') || !t.ends_with(']') {
        return None;
    }
    let inner = &t[1..t.len() - 1];
    let ok = !inner.is_empty() && inner.chars().all(|c| c.is_ascii_alphanumeric() || "_-.\" ".contains(c));
    ok.then(|| inner.split('.').map(|p| p.trim().trim_matches('"')).collect::<Vec<_>>().join("."))
}

fn is_header_line(line: &str) -> bool {
    header(line).is_some() || line.trim_start().starts_with("[[")
}

pub(crate) fn find(text: &str, name: &str) -> Found {
    let lines: Vec<&str> = text.lines().collect();
    let ours = format!("mcp_servers.{name}");
    let sub = format!("{ours}.");
    let mut current: Option<String> = None;
    let mut found = Found::None;
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if is_header_line(line) {
            current = header(line);
            match current.as_deref() {
                Some(h) if h == ours => {
                    let end = (i + 1..lines.len()).find(|&j| is_header_line(lines[j])).unwrap_or(lines.len());
                    if !lines[i + 1..end].iter().any(|l| l.trim_start().starts_with(MARK)) || matches!(found, Found::Ours(..)) {
                        return Found::Foreign;
                    }
                    found = Found::Ours(i, end);
                    i = end;
                    continue;
                }
                Some(h) if h.starts_with(&sub) => return Found::Foreign,
                _ => {}
            }
        } else {
            let key = line.trim_start().split('=').next().unwrap_or("").trim().trim_matches('"');
            let defines = match current.as_deref() {
                None => key == ours || key.starts_with(&sub) || (key == "mcp_servers" && line.contains(name)),
                Some("mcp_servers") => key == name || key.starts_with(&format!("{name}.")),
                _ => false,
            };
            if line.contains('=') && defines {
                return Found::Foreign;
            }
        }
        i += 1;
    }
    found
}

fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04X}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn block(name: &str, url: &str, auth: &str, nl: &str) -> String {
    [
        format!("[mcp_servers.{name}]"),
        format!("{MARK}: `url` and `http_headers` are rewritten when the port or key changes."),
        format!("url = {}", quote(url)),
        format!("http_headers = {{ Authorization = {} }}", quote(auth)),
    ]
    .join(nl)
        + nl
}

/// The text with our table added or replaced.
pub(crate) fn upsert(text: &str, name: &str, url: &str, auth: &str) -> Result<String, String> {
    let nl = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let new = block(name, url, auth, nl);
    match find(text, name) {
        Found::Foreign => Err(format!("config.toml already defines `mcp_servers.{name}`, not written by gety-reimpl; remove it first")),
        Found::Ours(s, e) => {
            let lines: Vec<&str> = text.split_inclusive('\n').collect();
            // Keep blank lines that separated our table from the next one.
            let trailing = lines[s..e].iter().rev().take_while(|l| l.trim().is_empty()).count();
            let mut out: String = lines[..s].concat();
            out.push_str(&new);
            out.push_str(&lines[e - trailing..].concat());
            Ok(out)
        }
        Found::None => {
            let mut out = text.to_string();
            if !out.is_empty() && !out.ends_with('\n') {
                out.push_str(nl);
            }
            if !out.trim().is_empty() {
                out.push_str(nl);
            }
            out.push_str(&new);
            Ok(out)
        }
    }
}

/// The text without our table; `Ok(None)` when it is not there.
pub(crate) fn remove(text: &str, name: &str) -> Result<Option<String>, String> {
    match find(text, name) {
        Found::None => Ok(None),
        Found::Foreign => Err(format!("`mcp_servers.{name}` in config.toml was not written by gety-reimpl")),
        Found::Ours(s, e) => {
            let lines: Vec<&str> = text.split_inclusive('\n').collect();
            // Drop one blank line before the table when it ends the file or
            // another blank line follows, so no gap is left behind.
            let s = if s > 0 && lines[s - 1].trim().is_empty() && (e == lines.len() || lines[e - 1].trim().is_empty()) { s - 1 } else { s };
            Ok(Some(lines[..s].concat() + &lines[e..].concat()))
        }
    }
}
