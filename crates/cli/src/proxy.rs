//! `gy mcp-proxy`: lets stdio-only MCP clients use the host's HTTP MCP
//! endpoint. Each JSON-RPC line read from stdin is POSTed to the endpoint
//! with the key; responses go to stdout, one per line. The URL defaults to
//! the host's API address from `run/host.json`.

use serde_json::Value;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;

pub fn run(url: Option<String>, key: Option<String>) -> Result<i32, Box<dyn std::error::Error>> {
    let url = match url {
        Some(u) => u,
        None => {
            let rec: Value = serde_json::from_slice(&std::fs::read(gy_host::Paths::default_location().host_record())?)?;
            let api = rec["api"].as_str().ok_or("the host record has no API address")?;
            format!("{}/mcp", api.trim_end_matches("/api/v1"))
        }
    };
    let key = key.ok_or("an MCP key is required (--key or GY_MCP_KEY; create one with `gy mcp add <name>`)")?;
    let rest = url.strip_prefix("http://").ok_or("only http:// endpoints are supported")?;
    let (hostport, path) = rest.split_once('/').map(|(h, p)| (h, format!("/{p}"))).unwrap_or((rest, "/".into()));
    let mut conn: Option<BufReader<TcpStream>> = None;
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let body = post(&mut conn, hostport, &path, &key, line.as_bytes())?;
        if !body.is_empty() {
            out.write_all(&body)?;
            out.write_all(b"\n")?;
            out.flush()?;
        }
    }
    Ok(0)
}

fn post(conn: &mut Option<BufReader<TcpStream>>, hostport: &str, path: &str, key: &str, body: &[u8]) -> std::io::Result<Vec<u8>> {
    for attempt in 0..2 {
        if conn.is_none() {
            *conn = Some(BufReader::new(TcpStream::connect(hostport)?));
        }
        let c = conn.as_mut().unwrap();
        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: {hostport}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let sent = c.get_mut().write_all(head.as_bytes()).and_then(|_| c.get_mut().write_all(body));
        match sent.and_then(|_| read_response(c)) {
            Ok(b) => return Ok(b),
            Err(e) if attempt == 0 => {
                let _ = e;
                *conn = None; // the server closed a kept-alive connection; reconnect once
            }
            Err(e) => return Err(e),
        }
    }
    Ok(Vec::new())
}

fn read_response<R: BufRead>(r: &mut R) -> std::io::Result<Vec<u8>> {
    let mut status = String::new();
    if r.read_line(&mut status)? == 0 {
        return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "connection closed"));
    }
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        r.read_line(&mut h)?;
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    if !status.contains(" 200") && !status.contains(" 202") {
        let msg = String::from_utf8_lossy(&body).into_owned();
        return Ok(format!(r#"{{"jsonrpc":"2.0","id":null,"error":{{"code":-32000,"message":{}}}}}"#, serde_json::to_string(&format!("{} {msg}", status.trim())).unwrap_or_default()).into_bytes());
    }
    Ok(body)
}
