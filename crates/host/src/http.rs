//! A small HTTP/1.1 server for the REST API and MCP.
//!
//! Routes (bearer key from `gy api add` / `gy mcp add`):
//!
//! ```text
//! POST     /api/v1/search                         search, the reference's SearchQuery body
//! GET      /api/v1/search?query=…                 the same from a query string (ours; the reference: 405)
//! GET      /api/v1/connectors                     sources
//! GET      /api/v1/connectors/{id}/docs/{doc}     document content
//! GET      /api/v1/connectors/{id}/docs/{doc}/file the original file
//! GET      /api/v1/workspaces                     saved searches
//! GET      /api/v1/status                         host status (ours)
//! POST     /mcp                                   MCP (streamable HTTP, JSON responses)
//! GET      /                                      the web UI (a single page using the REST API)
//! ```
//!
//! REST answers use the reference's envelope, checked against it live:
//! `{"ok": true, "data": …, "error": null, "message": null, "ts": <ms>}`,
//! errors `{"ok": false, "data": null, "error": "UNAUTHORIZED", "message":
//! "…", "ts": …}` with 401, 400 (`REQUEST_VALIDATION_FAILED`), 404
//! (`RESOURCE_NOT_FOUND`), 403 (data sharing) or 500. Search data is
//! `{length, results, semantic_status, total}`, a document
//! `{connector_id, doc_id, doc: {…}}`, connectors use camelCase fields.
//!
//! Connections are kept alive; requests are parsed strictly (bounded
//! header and body sizes). Only loopback clients are accepted unless
//! `general.api_lan_access_enabled` is set.

use crate::engine::Engine;
use crate::keys::Group;
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;

const MAX_HEADER: usize = 64 << 10;
const MAX_BODY: usize = 16 << 20;

pub struct Request {
    pub method: String,
    pub path: String,
    pub query: Vec<(String, String)>,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

pub struct Response {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
    pub headers: Vec<(String, String)>,
}

impl Response {
    pub fn json(status: u16, v: &Value) -> Response {
        Response { status, content_type: "application/json".into(), body: serde_json::to_vec(v).unwrap_or_default(), headers: Vec::new() }
    }

    fn empty(status: u16) -> Response {
        Response { status, content_type: "text/plain".into(), body: Vec::new(), headers: Vec::new() }
    }
}

/// Bind and serve on a background thread; returns the bound address.
pub fn serve(engine: Arc<Engine>, port: u16, lan: bool) -> io::Result<SocketAddr> {
    let ip = if lan { "0.0.0.0" } else { "127.0.0.1" };
    let listener = TcpListener::bind((ip, port)).or_else(|_| TcpListener::bind((ip, 0)))?;
    let addr = listener.local_addr()?;
    std::thread::Builder::new().name("gy-http".into()).spawn(move || {
        for conn in listener.incoming().flatten() {
            let e = engine.clone();
            std::thread::spawn(move || {
                let _ = connection(&e, conn, lan);
            });
        }
    })?;
    Ok(addr)
}

fn connection(engine: &Engine, stream: TcpStream, lan: bool) -> io::Result<()> {
    let peer = stream.peer_addr()?;
    if !lan && !peer.ip().is_loopback() {
        return Ok(());
    }
    stream.set_read_timeout(Some(std::time::Duration::from_secs(120)))?;
    stream.set_nodelay(true)?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut out = stream;
    loop {
        let Some(req) = read_request(&mut reader)? else { return Ok(()) };
        let close = req.header("connection").is_some_and(|v| v.eq_ignore_ascii_case("close"));
        let resp = route(engine, &req);
        write_response(&mut out, &resp, close)?;
        if close {
            return Ok(());
        }
    }
}

fn read_request<R: BufRead>(r: &mut R) -> io::Result<Option<Request>> {
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad request line"));
    };
    let mut headers = Vec::new();
    let mut size = line.len();
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 {
            return Ok(None);
        }
        size += h.len();
        if size > MAX_HEADER {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "headers too large"));
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let len: usize = headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("content-length")).and_then(|(_, v)| v.parse().ok()).unwrap_or(0);
    if len > MAX_BODY {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "body too large"));
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    let (path, qs) = target.split_once('?').unwrap_or((target, ""));
    let query = qs
        .split('&')
        .filter(|s| !s.is_empty())
        .map(|kv| {
            let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
            (percent_decode(k), percent_decode(v))
        })
        .collect();
    Ok(Some(Request { method: method.to_string(), path: percent_decode(path), query, headers, body }))
}

fn write_response<W: Write>(w: &mut W, r: &Response, close: bool) -> io::Result<()> {
    let reason = match r.status {
        200 => "OK",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Error",
    };
    let mut head = format!(
        "HTTP/1.1 {} {reason}\r\nContent-Type: {}\r\nContent-Length: {}\r\n{}",
        r.status,
        r.content_type,
        r.body.len(),
        if close { "Connection: close\r\n" } else { "" }
    );
    for (k, v) in &r.headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    // One write per response: a separate small header segment followed by
    // the body would wait for the client's delayed ACK (Nagle).
    let mut buf = Vec::with_capacity(head.len() + r.body.len());
    buf.extend_from_slice(head.as_bytes());
    buf.extend_from_slice(&r.body);
    w.write_all(&buf)?;
    w.flush()
}

pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                match u8::from_str_radix(&s[i + 1..i + 3], 16) {
                    Ok(v) => out.push(v),
                    Err(_) => out.extend_from_slice(&b[i..i + 3]),
                }
                i += 3;
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The group and name of the request's bearer key.
fn auth(engine: &Engine, req: &Request) -> Option<(Group, String)> {
    let h = req.header("authorization")?;
    let token = h.strip_prefix("Bearer ").or_else(|| h.strip_prefix("bearer "))?;
    engine.keys.verify_named(token.trim())
}

/// The reference's REST envelope around `data`, or around an error.
fn envelope(status: u16, data: Value, error: Option<(&str, &str)>) -> Response {
    let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
    let (error, message) = match error {
        Some((code, msg)) => (json!(code), json!(msg)),
        None => (Value::Null, Value::Null),
    };
    Response::json(status, &json!({"ok": status < 400, "data": data, "error": error, "message": message, "ts": ts}))
}

fn rest_error(status: u16, code: &str, message: &str) -> Response {
    envelope(status, Value::Null, Some((code, message)))
}

/// An engine answer as a REST response, its result reshaped by `shape`.
fn rpc_response(v: Value, shape: impl FnOnce(Value) -> Value) -> Response {
    if v["ok"] == Value::Bool(true) {
        return envelope(200, shape(v["result"].clone()), None);
    }
    let kind = v["error"]["kind"].as_str().unwrap_or("internal_error");
    let status = match kind {
        "resource_not_found" | "workspace_not_found" => 404,
        "request_validation_failed" | "unsupported_page_retrieval" | "page_out_of_range" | "out_of_scope" => 400,
        "data_sharing_declined" | "data_sharing_cancelled" | "data_sharing_unavailable" => 403,
        _ => 500,
    };
    let message = v["error"]["message"].as_str().unwrap_or("");
    let message = if kind == "request_validation_failed" { format!("Failed to deserialize the JSON body into the target type: {message}") } else { message.to_string() };
    rest_error(status, &kind.to_uppercase(), &message)
}

/// Search data as the reference's REST API gives it.
fn rest_search(r: Value) -> Value {
    let mut d = json!({"length": r["length"], "results": r["results"], "semantic_status": r["semantic_status"], "total": r["total_count"]});
    if !r["facets"].is_null() {
        d["facets"] = r["facets"].clone();
    }
    d
}

/// A source as the reference's REST API lists connectors.
fn rest_connector(engine: &Engine, c: &Value) -> Value {
    let id = c["id"].as_str().unwrap_or("");
    let config = engine.sources().into_iter().find(|s| s.id == id);
    let kind = c["type"].as_str().unwrap_or("folder");
    let docs = c["documents"].as_u64().unwrap_or(0);
    let extracted = c["extracted"].as_u64().unwrap_or(0);
    let folders = config.as_ref().and_then(|s| engine.source_root(s)).map_or(0, |r| {
        let cat = engine.catalog.read().unwrap();
        cat.live_ids().filter(|&i| i != r && cat.is_dir(i) && cat.is_within(i, r)).count() as u64
    });
    let enabled = c["enabled"].as_bool().unwrap_or(true);
    let state = if !enabled {
        "stopped"
    } else if extracted < docs || engine.pending() > 0 {
        "updating"
    } else {
        "running"
    };
    let type_key = match kind {
        "ntfs" => "root_volume",
        k => k,
    };
    json!({
        "id": id,
        "name": c["name"],
        "connectorTypeKey": type_key,
        "description": if type_key == "custom" { Value::Null } else { json!(format!("{type_key}-description")) },
        "enabled": enabled,
        "lastUpdateTime": Value::Null,
        "searchableDocCount": docs,
        "totalDocCount": docs + folders,
        "status": {"state": state, "detail": Value::Null},
        "connectorSettings": {"ocr": {"enabled": engine.settings.bool("general.ocr.enabled")}},
    })
}

/// A document as the reference's REST API gives it.
fn rest_doc(d: Value) -> Value {
    let mut doc = json!({
        "id": d["doc_id"],
        "title": d["title"],
        "content": d["content"],
        "content_format": d["content_format"],
        "doc_type": d["doc_type"],
        "doc_updated_at": d["update_time"],
        "extraction_status": d["extraction_status"],
        "hide_from_search": false,
        "link": if d["path"].is_string() { json!({"type": "file", "data": d["path"]}) } else { json!({"type": "url", "data": d["url"]}) },
        "metadata": if d["metadata"].is_object() { d["metadata"].clone() } else { json!({}) },
        "original_file_size": d["size"],
        "parent_id": d["parent_id"],
    });
    if !d["page_context"].is_null() {
        doc["page_context"] = d["page_context"].clone();
    }
    json!({"connector_id": d["connector_id"], "doc_id": d["doc_id"], "doc": doc})
}

/// The web UI: one self-contained page; it asks for an API key and uses
/// the REST API, so it carries no privileges of its own.
const WEB_UI: &str = include_str!("web/index.html");

fn route(engine: &Engine, req: &Request) -> Response {
    if req.method == "GET" && (req.path == "/" || req.path == "/index.html") {
        let mut r = Response { status: 200, content_type: "text/html; charset=utf-8".into(), body: WEB_UI.as_bytes().to_vec(), headers: Vec::new() };
        r.headers.push(("Content-Security-Policy".into(), "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'".into()));
        r.headers.push(("X-Frame-Options".into(), "DENY".into()));
        return r;
    }
    let segs: Vec<&str> = req.path.trim_matches('/').split('/').collect();
    if segs.first() == Some(&"mcp") {
        let Some((Group::Mcp, client)) = auth(engine, req) else {
            return Response::json(401, &json!({"error": {"code": "UNAUTHORIZED", "message": "a valid MCP key is required"}}));
        };
        return match req.method.as_str() {
            "POST" => crate::mcp::handle_http(engine, &req.body, &client),
            "DELETE" => Response::empty(204),
            _ => Response::empty(405),
        };
    }
    if segs.len() < 2 || segs[0] != "api" || segs[1] != "v1" {
        return rest_error(404, "RESOURCE_NOT_FOUND", "no such route");
    }
    let Some((Group::Api, client)) = auth(engine, req) else {
        return rest_error(401, "UNAUTHORIZED", "Unauthorized");
    };
    let q = |k: &str| req.query.iter().find(|(a, _)| a == k).map(|(_, v)| v.clone());
    let body_query = || serde_json::from_slice::<Value>(&req.body).ok().and_then(|v| v["query"].as_str().map(String::from));
    // Document data needs the user's consent when they asked to be asked.
    let shares = match (req.method.as_str(), &segs[2..]) {
        ("POST", ["search"]) => Some(format!("search results for \"{}\"", body_query().unwrap_or_default())),
        (_, ["search"]) => Some(format!("search results for \"{}\"", q("query").or_else(|| q("q")).unwrap_or_default())),
        ("GET", ["connectors", _, "docs", d, ..]) => Some(format!("the content of document {d}")),
        _ => None,
    };
    if let Some(what) = shares
        && let Err(e) = engine.check_sharing(&client, &what)
    {
        return rpc_response(e, |v| v);
    }
    let qs = |k: &str| -> Vec<String> { req.query.iter().filter(|(a, _)| a == k).flat_map(|(_, v)| v.split(',').map(str::to_string)).collect() };
    match (req.method.as_str(), &segs[2..]) {
        ("GET", ["search"]) => {
            let params = json!({
                "query": q("query").or_else(|| q("q")).unwrap_or_default(),
                "limit": q("limit").and_then(|v| v.parse::<u64>().ok()),
                "offset": q("offset").and_then(|v| v.parse::<u64>().ok()).unwrap_or(0),
                "semantic": q("semantic").map(|v| v != "false"),
                "connectors": qs("connector"),
                "extensions": qs("ext"),
                "match_scope": qs("match_scope"),
                "folders": qs("folder"),
                "workspace": q("workspace"),
                "sort_by": q("sort_by"),
                "sort_order": q("sort_order"),
                "update_time_from": q("update_time_from"),
                "update_time_to": q("update_time_to"),
                "facets": q("facets").is_some_and(|v| v != "false"),
            });
            rpc_response(engine.dispatch(&json!({"method": "search", "params": params})), rest_search)
        }
        ("POST", ["search"]) => match serde_json::from_slice::<Value>(&req.body) {
            Ok(p) => rpc_response(engine.dispatch(&json!({"method": "search", "params": p})), rest_search),
            Err(e) => rest_error(400, "REQUEST_VALIDATION_FAILED", &format!("Failed to parse the request body as JSON: {e}")),
        },
        ("GET", ["connectors"]) => rpc_response(engine.dispatch(&json!({"method": "connector.list"})), |v| {
            json!(v.as_array().map(|list| list.iter().map(|c| rest_connector(engine, c)).collect::<Vec<_>>()).unwrap_or_default())
        }),
        ("GET", ["workspaces"]) => rpc_response(engine.dispatch(&json!({"method": "workspace.list"})), |v| v),
        ("GET", ["status"]) => rpc_response(engine.dispatch(&json!({"method": "status"})), |v| v),
        ("GET", ["connectors", c, "docs", d]) => {
            let n = |k: &str| q(k).and_then(|v| v.parse::<u64>().ok());
            rpc_response(
                engine.dispatch(&json!({"method": "doc.get", "params": {
                    "connector_id": c, "doc_id": d, "page_start": n("page_start"), "page_end": n("page_end"), "offset": n("offset")}})),
                rest_doc,
            )
        }
        ("GET", ["connectors", c, "docs", d, "file"]) => match engine.find_doc(c, d) {
            Some(id) => {
                let path = engine.catalog.read().unwrap().path(id);
                match std::fs::read(&path) {
                    Ok(bytes) => Response { status: 200, content_type: mime_for(&path).into(), body: bytes, headers: Vec::new() },
                    Err(_) => rest_error(404, "RESOURCE_NOT_FOUND", "the file is gone"),
                }
            }
            None => rest_error(404, "RESOURCE_NOT_FOUND", "please check your connector id or doc id"),
        },
        _ => rest_error(404, "RESOURCE_NOT_FOUND", "no such route"),
    }
}

fn mime_for(path: &str) -> &'static str {
    let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "txt" | "md" => "text/plain; charset=utf-8",
        "html" | "htm" => "text/html; charset=utf-8",
        "pdf" => "application/pdf",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes() {
        assert_eq!(percent_decode("a%20b+c%E9%A2%84"), "a b c预");
        assert_eq!(percent_decode("100%"), "100%");
        let raw = b"GET /api/v1/search?query=%E9%A2%84%E7%AE%97&limit=5 HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\n\r\n";
        let req = read_request(&mut BufReader::new(&raw[..])).unwrap().unwrap();
        assert_eq!(req.path, "/api/v1/search");
        assert_eq!(req.query[0], ("query".to_string(), "预算".to_string()));
        assert_eq!(req.header("AUTHORIZATION"), Some("Bearer k"));
    }
}
