//! The runner's stdout frames (protocol 0.2.0) and the documents they
//! carry, converted into the host's [`CustomDoc`]s.

use crate::manifest::DocLink;
use gy_host::{CustomDoc, CustomOp};
use serde_json::{Map, Value};

/// Version string both sides compare exactly.
pub const PROTOCOL_VERSION: &str = "0.2.0";
/// Budget of one stdout frame and of the StartFrame, newline included.
pub const MAX_FRAME_BYTES: usize = 16 << 20;
/// Characters kept of a permission denial's target.
pub const MAX_PERMISSION_TARGET_CHARS: usize = 512;

#[derive(Clone, Debug, PartialEq)]
pub enum Frame {
    /// `state`: `Some` when the frame carries a checkpoint (even `null`).
    Batch { updates: Vec<Update>, state: Option<Value> },
    Log { level: String, message: String },
    PollDone,
    Error { message: String, stack: Option<String>, permission: Option<Denial> },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Update {
    Upsert(Box<WireDoc>),
    Delete(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Denial {
    pub kind: String,
    pub target: String,
}

impl Denial {
    /// The stable message a denied access fails the poll with.
    pub fn message(&self) -> String {
        match self.kind.as_str() {
            "write" | "sys" | "ffi" | "import" => format!("permission denied: {} access to {:?} is not available to sandboxed connectors", self.kind, self.target),
            k => format!("permission denied: {k} access to {:?} is not granted by the connector's manifest", self.target),
        }
    }
}

/// A document as a connector sends it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WireDoc {
    pub id: String,
    pub title: String,
    pub content: Option<String>,
    pub content_format: Option<String>,
    pub metadata: Value,
    pub doc_updated_at: Option<String>,
    pub parent_id: Option<String>,
    pub hide_from_search: bool,
    pub doc_type: Option<String>,
    pub original_file_size: Option<u64>,
}

/// Parse one stdout line (without its newline).
pub fn parse_frame(line: &[u8]) -> Result<Frame, String> {
    if line.iter().all(|b| b.is_ascii_whitespace()) {
        return Err("blank or whitespace-only line on stdout".into());
    }
    let text = std::str::from_utf8(line).map_err(|_| "stdout line is not valid UTF-8".to_string())?;
    let v: Value = serde_json::from_str(text).map_err(|e| format!("invalid JSON on stdout line: {e}"))?;
    let Value::Object(mut o) = v else { return Err("runner message must be a JSON object".into()) };
    let ty = o.get("type").and_then(Value::as_str).ok_or("runner message is missing string field `type`")?.to_string();
    match ty.as_str() {
        "batch" => {
            let updates = match o.remove("updates") {
                Some(Value::Array(a)) => a,
                Some(_) => return Err("batch `updates` must be an array".into()),
                None => return Err("batch message is missing `updates`".into()),
            };
            let updates = updates.into_iter().enumerate().map(|(i, u)| parse_update(u).map_err(|e| format!("batch update {i}: {e}"))).collect::<Result<Vec<_>, _>>()?;
            Ok(Frame::Batch { updates, state: o.remove("state") })
        }
        "poll_done" => {
            if o.len() != 1 {
                return Err("poll_done must not carry extra fields".into());
            }
            Ok(Frame::PollDone)
        }
        "error" => {
            let message = o.get("message").and_then(Value::as_str).ok_or("error message is missing `message`")?.to_string();
            let stack = match o.get("stack") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => return Err("error stack must be a string".into()),
            };
            let permission = match o.get("permission") {
                None | Some(Value::Null) => None,
                Some(Value::Object(p)) => {
                    let kind = p.get("kind").and_then(Value::as_str).ok_or("error permission is missing `kind`")?;
                    if !["read", "write", "net", "env", "run", "sys", "ffi", "import"].contains(&kind) {
                        return Err(format!("unknown permission kind `{kind}`"));
                    }
                    let target: String = p.get("target").and_then(Value::as_str).unwrap_or("").chars().take(MAX_PERMISSION_TARGET_CHARS).collect();
                    Some(Denial { kind: kind.to_string(), target })
                }
                Some(_) => return Err("error permission must be an object".into()),
            };
            Ok(Frame::Error { message, stack, permission })
        }
        "log" => {
            let level = o.get("level").and_then(Value::as_str).ok_or("log message is missing `level`")?;
            if !["debug", "info", "warn", "error"].contains(&level) {
                return Err(format!("unknown log level `{level}`"));
            }
            let message = o.get("message").and_then(Value::as_str).ok_or("log message is missing `message`")?.to_string();
            Ok(Frame::Log { level: level.to_string(), message })
        }
        other => Err(format!("unknown runner message type `{other}`")),
    }
}

fn parse_update(u: Value) -> Result<Update, String> {
    let Value::Object(mut o) = u else { return Err("an update must be an object".into()) };
    match o.get("kind").and_then(Value::as_str) {
        Some("upsert") => match o.remove("doc") {
            Some(Value::Object(d)) => parse_doc(d).map(|d| Update::Upsert(Box::new(d))),
            _ => Err("upsert is missing its `doc` object".into()),
        },
        Some("delete") => match o.get("id") {
            Some(Value::String(id)) => Ok(Update::Delete(id.clone())),
            _ => Err("delete is missing its string `id`".into()),
        },
        Some(k) => Err(format!("unknown update kind `{k}`")),
        None => Err("update is missing string field `kind`".into()),
    }
}

fn opt_str(d: &Map<String, Value>, k: &str) -> Result<Option<String>, String> {
    match d.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("`{k}` must be a string")),
    }
}

fn parse_doc(mut d: Map<String, Value>) -> Result<WireDoc, String> {
    let id = match d.get("id") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => return Err("doc is missing a non-empty string `id`".into()),
    };
    let title = match d.get("title") {
        Some(Value::String(s)) => s.clone(),
        _ => return Err(format!("doc `{id}` is missing string `title`")),
    };
    let at = |e: String| format!("doc `{id}`: {e}");
    let content_format = opt_str(&d, "content_format").map_err(at)?;
    if let Some(f) = &content_format
        && f != "plaintext"
        && f != "markdown"
    {
        return Err(at(format!("unknown content_format `{f}`")));
    }
    let hide_from_search = match d.get("hide_from_search") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(at("`hide_from_search` must be a boolean".into())),
    };
    let original_file_size = match d.get("original_file_size") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().ok_or_else(|| at("`original_file_size` must be a non-negative integer".into()))?),
    };
    Ok(WireDoc {
        content: opt_str(&d, "content").map_err(at)?,
        content_format,
        doc_updated_at: opt_str(&d, "doc_updated_at").map_err(at)?,
        parent_id: opt_str(&d, "parent_id").map_err(at)?,
        doc_type: opt_str(&d, "doc_type").map_err(at)?,
        hide_from_search,
        original_file_size,
        metadata: d.remove("metadata").unwrap_or(Value::Null),
        id,
        title,
    })
}

/// Strict RFC 3339 date-time: `YYYY-MM-DDTHH:MM:SS[.frac](Z|±HH:MM)`.
pub fn is_rfc3339(s: &str) -> bool {
    let b = s.as_bytes();
    let digits = |r: std::ops::Range<usize>| b.get(r).is_some_and(|x| x.iter().all(u8::is_ascii_digit));
    if b.len() < 20 || !digits(0..4) || b[4] != b'-' || !digits(5..7) || b[7] != b'-' || !digits(8..10) || !matches!(b[10], b'T' | b't' | b' ') {
        return false;
    }
    if !digits(11..13) || b[13] != b':' || !digits(14..16) || b[16] != b':' || !digits(17..19) {
        return false;
    }
    let mut i = 19;
    if b[i] == b'.' {
        let start = i + 1;
        i = start;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    let ok_offset = match &b[i..] {
        [b'Z' | b'z'] => true,
        [b'+' | b'-', h1, h2, b':', m1, m2] => [h1, h2, m1, m2].iter().all(|c| c.is_ascii_digit()),
        _ => false,
    };
    ok_offset && gy_core::time::parse_iso8601(s, 0, false).is_some()
}

/// What a wire update does to the host's documents.
pub fn to_op(u: Update, link: Option<&DocLink>) -> Result<CustomOp, String> {
    let d = match u {
        Update::Delete(id) => return Ok(CustomOp::Delete(id)),
        Update::Upsert(d) => *d,
    };
    if d.hide_from_search {
        return Ok(CustomOp::Delete(d.id));
    }
    if let Some(t) = &d.doc_updated_at
        && !is_rfc3339(t)
    {
        return Err(format!("doc `{}`: doc_updated_at `{t}` is not an RFC 3339 date-time with an offset", d.id));
    }
    if let Some(c) = d.metadata.get("created_at")
        && !c.is_null()
        && !c.as_str().is_some_and(is_rfc3339)
    {
        return Err(format!("doc `{}`: metadata.created_at must be an RFC 3339 date-time", d.id));
    }
    let url = link.and_then(|l| {
        let v = match l.field.as_str() {
            "id" => Some(d.id.clone()),
            "title" => Some(d.title.clone()),
            "doc_type" => d.doc_type.clone(),
            "parent_id" => d.parent_id.clone(),
            "doc_updated_at" => d.doc_updated_at.clone(),
            f => d.metadata.get(f).and_then(Value::as_str).map(str::to_string),
        };
        v.filter(|s| !s.is_empty())
    });
    Ok(CustomOp::Upsert(CustomDoc {
        id: d.id,
        title: d.title,
        doc_type: d.doc_type.filter(|t| !t.is_empty()).unwrap_or_else(|| "other".into()),
        updated_at: d.doc_updated_at.unwrap_or_default(),
        content: d.content,
        markdown: d.content_format.as_deref() == Some("markdown"),
        url,
        metadata: d.metadata,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn frame(v: Value) -> Result<Frame, String> {
        parse_frame(v.to_string().as_bytes())
    }

    #[test]
    fn frames() {
        let f = frame(json!({"type": "batch", "updates": [
            {"kind": "upsert", "doc": {"id": "a", "title": "A", "content": "x", "content_format": "markdown", "metadata": {"url": "https://x/a"}}},
            {"kind": "delete", "id": "b"}
        ], "state": {"cursor": 2}}))
        .unwrap();
        let Frame::Batch { updates, state } = f else { panic!() };
        assert_eq!(updates.len(), 2);
        assert_eq!(state, Some(json!({"cursor": 2})));
        assert_eq!(frame(json!({"type": "batch", "updates": [], "state": null})).unwrap(), Frame::Batch { updates: vec![], state: Some(Value::Null) });
        assert_eq!(frame(json!({"type": "batch", "updates": []})).unwrap(), Frame::Batch { updates: vec![], state: None });
        assert_eq!(frame(json!({"type": "poll_done"})).unwrap(), Frame::PollDone);
        assert_eq!(frame(json!({"type": "log", "level": "warn", "message": "m"})).unwrap(), Frame::Log { level: "warn".into(), message: "m".into() });
        let e = frame(json!({"type": "error", "message": "boom", "stack": null, "permission": {"kind": "net", "target": "x.com:443"}})).unwrap();
        let Frame::Error { permission: Some(p), .. } = e else { panic!() };
        assert_eq!(p.message(), "permission denied: net access to \"x.com:443\" is not granted by the connector's manifest");
        assert_eq!(Denial { kind: "write".into(), target: "/etc/x".into() }.message(), "permission denied: write access to \"/etc/x\" is not available to sandboxed connectors");

        let bad = |v: Value| frame(v).unwrap_err();
        assert!(bad(json!([1])).contains("must be a JSON object"));
        assert!(bad(json!({"updates": []})).contains("missing string field `type`"));
        assert!(bad(json!({"type": "batch"})).contains("missing `updates`"));
        assert!(bad(json!({"type": "poll_done", "x": 1})).contains("extra fields"));
        assert!(bad(json!({"type": "error"})).contains("missing `message`"));
        assert!(bad(json!({"type": "error", "message": "m", "stack": 1})).contains("stack must be a string"));
        assert!(bad(json!({"type": "log", "message": "m"})).contains("missing `level`"));
        assert!(bad(json!({"type": "log", "level": "info"})).contains("missing `message`"));
        assert!(bad(json!({"type": "progress"})).contains("unknown runner message type"));
        assert!(bad(json!({"type": "batch", "updates": [{"kind": "patch"}]})).contains("unknown update kind"));
        assert!(bad(json!({"type": "batch", "updates": [{"kind": "upsert", "doc": {"id": "a"}}]})).contains("title"));
        assert!(bad(json!({"type": "batch", "updates": [{"kind": "upsert", "doc": {"id": "a", "title": "t", "content_format": "html"}}]})).contains("content_format"));
        assert!(parse_frame(b"  ").unwrap_err().contains("blank"));
        assert!(parse_frame(b"{nope").unwrap_err().contains("invalid JSON"));
        assert!(parse_frame(&[0xff, 0xfe]).unwrap_err().contains("UTF-8"));
    }

    #[test]
    fn rfc3339() {
        for ok in ["2026-11-30T10:00:00Z", "2026-11-30T10:00:00.123+01:00", "2026-11-30t10:00:00-05:30"] {
            assert!(is_rfc3339(ok), "{ok}");
        }
        for bad in ["2026-11-30", "2026-11-30T10:00:00", "2026-11-30T10:00Z", "2026-13-30T10:00:00Z", "yesterday", "2026-11-30T10:00:00+0100"] {
            assert!(!is_rfc3339(bad), "{bad}");
        }
    }

    #[test]
    fn docs_to_ops() {
        let link = DocLink { kind: "url".into(), field: "url".into() };
        let d = WireDoc { id: "a".into(), title: "A".into(), metadata: json!({"url": "https://x/a"}), content_format: Some("markdown".into()), ..Default::default() };
        let CustomOp::Upsert(c) = to_op(Update::Upsert(Box::new(d.clone())), Some(&link)).unwrap() else { panic!() };
        assert_eq!((c.url.as_deref(), c.markdown, c.doc_type.as_str()), (Some("https://x/a"), true, "other"));
        let CustomOp::Upsert(c) = to_op(Update::Upsert(Box::new(d.clone())), None).unwrap() else { panic!() };
        assert_eq!(c.url, None);
        let by_id = DocLink { kind: "url".into(), field: "id".into() };
        let CustomOp::Upsert(c) = to_op(Update::Upsert(Box::new(d.clone())), Some(&by_id)).unwrap() else { panic!() };
        assert_eq!(c.url.as_deref(), Some("a"));
        let hidden = WireDoc { hide_from_search: true, ..d.clone() };
        assert_eq!(to_op(Update::Upsert(Box::new(hidden)), None).unwrap(), CustomOp::Delete("a".into()));
        let bad_time = WireDoc { doc_updated_at: Some("last week".into()), ..d.clone() };
        assert!(to_op(Update::Upsert(Box::new(bad_time)), None).unwrap_err().contains("RFC 3339"));
        let bad_created = WireDoc { metadata: json!({"created_at": 5}), ..d };
        assert!(to_op(Update::Upsert(Box::new(bad_created)), None).unwrap_err().contains("created_at"));
        assert_eq!(to_op(Update::Delete("z".into()), None).unwrap(), CustomOp::Delete("z".into()));
    }
}
