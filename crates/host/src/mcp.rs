//! MCP server (JSON-RPC 2.0 over streamable HTTP, JSON responses; the
//! stdio bridge `gy mcp-proxy` forwards to it).
//!
//! Tools mirror the reference: `Search`, `GetDoc`, `ListConnectors`,
//! `ListWorkspaces`. Results are returned as one text content item holding
//! JSON. There are no usage limits.

use crate::engine::Engine;
use crate::http::Response;
use serde_json::{Value, json};

pub const PROTOCOL_VERSION: &str = "2025-03-26";

const SEARCH_DESC: &str = "Search the user's documents indexed by Gety (local folders and drives). \
If snippets are not enough, call GetDoc for the full document. To restrict to a source, find its name with \
ListConnectors and pass it in `connectors`. To search inside a directory, pass its absolute path in `folders` \
(a source's rootPath or a folder below it); paths that are not indexed match nothing. When the user names a \
saved place (\"in Project A\", \"@Project A\"), call ListWorkspaces and pass the name as `workspace`; other \
arguments join it, and its saved time replaces `update_time_filter`.";

pub fn tools() -> Value {
    json!([
        {
            "name": "Search",
            "description": SEARCH_DESC,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search text: words, a phrase or a question."},
                    "connectors": {"type": "array", "items": {"type": "string"}, "description": "Source names to search (default: all)."},
                    "folders": {"type": "array", "items": {"type": "string"}, "description": "Absolute folder paths to search inside."},
                    "file_extensions": {"type": "array", "items": {"type": "string"}, "description": "Extensions without the dot, e.g. pdf."},
                    "workspace": {"type": "string", "description": "Name of a saved workspace."},
                    "update_time_filter": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}},
                        "description": "ISO 8601 dates or date-times."},
                    "semantic": {"type": "boolean", "description": "Use semantic search (default true)."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "offset": {"type": "integer", "minimum": 0}
                },
                "required": ["query"]
            }
        },
        {
            "name": "GetDoc",
            "description": "Retrieve the full content of a document from a search result. `offset` is a character offset \
                into the content, for continuing long documents.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "connector_id": {"type": "string"},
                    "doc_id": {"type": "string"},
                    "offset": {"type": "integer", "minimum": 0},
                    "page_start": {"type": "integer", "minimum": 1},
                    "page_end": {"type": "integer", "minimum": 1}
                },
                "required": ["connector_id", "doc_id"]
            }
        },
        {"name": "ListConnectors", "description": "List the indexed sources with their names and root paths.",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": "ListWorkspaces", "description": "List the saved workspaces (named sets of places and filters).",
         "inputSchema": {"type": "object", "properties": {}}}
    ])
}

/// Maximum characters of document text returned by one `GetDoc` call.
const GETDOC_CHARS: usize = 60_000;

fn call_tool(engine: &Engine, name: &str, args: &Value, client: &str) -> Value {
    let what = match name {
        "Search" => Some(format!("search results for \"{}\"", args.get("query").and_then(Value::as_str).unwrap_or(""))),
        "GetDoc" => Some(format!("the content of document {}", args.get("doc_id").and_then(Value::as_str).unwrap_or("?"))),
        _ => None,
    };
    if let Some(what) = what
        && let Err(e) = engine.check_sharing(client, &what)
    {
        return json!({"content": [{"type": "text", "text": serde_json::to_string(&e["error"]).unwrap_or_default()}], "isError": true});
    }
    let rpc = match name {
        "Search" => {
            let mut p = json!({
                "query": args.get("query").cloned().unwrap_or(json!("")),
                "connectors": args.get("connectors").cloned().unwrap_or(json!([])),
                "folders": args.get("folders").cloned().unwrap_or(json!([])),
                "extensions": args.get("file_extensions").cloned().unwrap_or(json!([])),
                "workspace": args.get("workspace").cloned().unwrap_or(Value::Null),
                "semantic": args.get("semantic").cloned().unwrap_or(Value::Null),
                "limit": args.get("limit").cloned().unwrap_or(json!(10)),
                "offset": args.get("offset").cloned().unwrap_or(json!(0)),
            });
            if let Some(f) = args.get("update_time_filter") {
                p["update_time_from"] = f.get("from").cloned().unwrap_or(Value::Null);
                p["update_time_to"] = f.get("to").cloned().unwrap_or(Value::Null);
            }
            let r = engine.dispatch(&json!({"method": "search", "params": p}));
            if r["ok"] == Value::Bool(true) {
                let results: Vec<Value> = r["result"]["results"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .map(|x| {
                                json!({
                                    "connector_id": x["connector_id"], "doc_id": x["doc_id"], "title": x["title"]["text"],
                                    "path": x["meta_info"]["doc_link"]["data"], "update_time": x["update_time"],
                                    "snippets": x["snippets"].as_array().map(|s| s.iter().map(|y| y["highlighted_text"]["text"].clone()).collect::<Vec<_>>()),
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                json!({"ok": true, "result": {"total_count": r["result"]["total_count"], "results": results}})
            } else {
                r
            }
        }
        "GetDoc" => {
            let r = engine.dispatch(&json!({"method": "doc.get", "params": args}));
            if r["ok"] == Value::Bool(true) {
                let mut res = r["result"].clone();
                let text = res["content"].as_str().unwrap_or("").to_string();
                let total = text.chars().count();
                if total > GETDOC_CHARS {
                    let cut: String = text.chars().take(GETDOC_CHARS).collect();
                    res["content"] = json!(cut);
                    res["truncated"] = json!(true);
                    res["next_offset"] = json!(args.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize + GETDOC_CHARS);
                }
                json!({"ok": true, "result": res})
            } else {
                r
            }
        }
        "ListConnectors" => engine.dispatch(&json!({"method": "connector.list"})),
        "ListWorkspaces" => engine.dispatch(&json!({"method": "workspace.list"})),
        other => return json!({"content": [{"type": "text", "text": format!("unknown tool {other}")}], "isError": true}),
    };
    if rpc["ok"] == Value::Bool(true) {
        json!({"content": [{"type": "text", "text": serde_json::to_string(&rpc["result"]).unwrap_or_default()}]})
    } else {
        json!({"content": [{"type": "text", "text": serde_json::to_string(&rpc["error"]).unwrap_or_default()}], "isError": true})
    }
}

/// Handle one JSON-RPC message; `None` for notifications.
pub fn handle(engine: &Engine, msg: &Value) -> Option<Value> {
    handle_as(engine, msg, "MCP client")
}

/// [`handle`] for the client named `client` (its key's name), which
/// data-sharing prompts show.
pub fn handle_as(engine: &Engine, msg: &Value, client: &str) -> Option<Value> {
    let id = msg.get("id").cloned()?;
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or(json!({}));
    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": params.get("protocolVersion").and_then(Value::as_str).unwrap_or(PROTOCOL_VERSION),
            "capabilities": {"tools": {"listChanged": false}},
            "serverInfo": {"name": "gety", "version": env!("CARGO_PKG_VERSION")},
            "instructions": "Gety searches the user's own documents on this machine. Use Search, then GetDoc for details."
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": tools()})),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            Ok(call_tool(engine, name, params.get("arguments").unwrap_or(&json!({})), client))
        }
        "resources/list" => Ok(json!({"resources": []})),
        "prompts/list" => Ok(json!({"prompts": []})),
        _ => Err(json!({"code": -32601, "message": format!("method not found: {method}")})),
    };
    Some(match result {
        Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
        Err(e) => json!({"jsonrpc": "2.0", "id": id, "error": e}),
    })
}

pub fn handle_http(engine: &Engine, body: &[u8], client: &str) -> Response {
    let Ok(msg) = serde_json::from_slice::<Value>(body) else {
        return Response::json(400, &json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": "parse error"}}));
    };
    let reply = match &msg {
        Value::Array(batch) => {
            let out: Vec<Value> = batch.iter().filter_map(|m| handle_as(engine, m, client)).collect();
            if out.is_empty() { None } else { Some(Value::Array(out)) }
        }
        m => handle_as(engine, m, client),
    };
    match reply {
        Some(v) => Response::json(200, &v),
        None => Response { status: 202, content_type: "application/json".into(), body: Vec::new(), headers: Vec::new() },
    }
}
