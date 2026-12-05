//! `gy-oracle http-bench`: search latency through a REST API (the
//! reference's or ours) over one kept-alive HTTP/1.1 connection, measured
//! from the first byte sent to the last byte of the body. Standard library
//! only, so the same client measures both hosts.
//!
//! ```text
//! gy-oracle http-bench --endpoint http://127.0.0.1:31226/api/v1 --key KEY --queries FILE
//!                      [--warmup 1] [--rounds 2] [--limit 20] [--max-requests 90] [--sample FILE]
//! ```
//!
//! Every request is `POST <endpoint>/search` with the reference's
//! `SearchQuery` body `{"query": …, "limit": …, "semantic_search": false}`
//! (the reference answers GET with 405).
//! A request answered with a quota error stops the run (the reference's free
//! plan counts searches); the summary says how many were measured.

use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

pub struct Opts {
    pub endpoint: String,
    pub key: String,
    pub queries: Vec<String>,
    pub warmup: usize,
    pub rounds: usize,
    pub limit: usize,
    pub max_requests: usize,
    /// Where to save the first response body.
    pub sample: Option<String>,
}

pub fn parse(args: &[String]) -> io::Result<Opts> {
    let mut o = Opts { endpoint: String::new(), key: String::new(), queries: Vec::new(), warmup: 1, rounds: 2, limit: 20, max_requests: 90, sample: None };
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().ok_or_else(|| io::Error::other(format!("{} needs a value", args[i])))?;
        let num = |v: &str| v.parse::<usize>().map_err(|_| io::Error::other(format!("{} needs a number", args[i])));
        match args[i].as_str() {
            "--endpoint" => o.endpoint = v,
            "--key" => o.key = v,
            "--queries" => o.queries = read_queries(&v)?,
            "--warmup" => o.warmup = num(&v)?,
            "--rounds" => o.rounds = num(&v)?,
            "--limit" => o.limit = num(&v)?,
            "--max-requests" => o.max_requests = num(&v)?,
            "--sample" => o.sample = Some(v),
            other => return Err(io::Error::other(format!("unknown option {other}"))),
        }
        i += 2;
    }
    if o.endpoint.is_empty() || o.queries.is_empty() {
        return Err(io::Error::other("http-bench needs --endpoint and --queries"));
    }
    Ok(o)
}

pub fn read_queries(path: &str) -> io::Result<Vec<String>> {
    Ok(std::fs::read_to_string(path)?.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(String::from).collect())
}

/// `http://host:port/path` → (`host:port`, `/path`).
fn split_url(url: &str) -> io::Result<(String, String)> {
    let rest = url.strip_prefix("http://").ok_or_else(|| io::Error::other("only http:// endpoints"))?;
    let (host, path) = rest.split_once('/').map_or((rest, ""), |(h, p)| (h, p));
    Ok((host.to_string(), format!("/{}", path.trim_end_matches('/'))))
}

struct Conn {
    host: String,
    reader: Option<BufReader<TcpStream>>,
}

impl Conn {
    /// One request (`body`: a JSON POST, else a GET); returns the status
    /// code and the response body.
    fn send(&mut self, path: &str, key: &str, body: Option<&str>) -> io::Result<(u16, Vec<u8>)> {
        if self.reader.is_none() {
            let s = TcpStream::connect(&self.host)?;
            s.set_nodelay(true)?;
            s.set_read_timeout(Some(Duration::from_secs(120)))?;
            self.reader = Some(BufReader::new(s));
        }
        let r = self.reader.as_mut().expect("connected");
        let req = match body {
            Some(b) => format!(
                "POST {path} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{b}",
                self.host,
                b.len()
            ),
            None => format!("GET {path} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {key}\r\nConnection: keep-alive\r\n\r\n", self.host),
        };
        r.get_mut().write_all(req.as_bytes())?;
        let mut line = String::new();
        r.read_line(&mut line)?;
        let status: u16 = line.split_whitespace().nth(1).and_then(|c| c.parse().ok()).ok_or_else(|| io::Error::other(format!("bad status line {line:?}")))?;
        let (mut len, mut chunked, mut close) = (None, false, false);
        loop {
            line.clear();
            r.read_line(&mut line)?;
            let l = line.trim_end();
            if l.is_empty() {
                break;
            }
            if let Some((k, v)) = l.split_once(':') {
                let (k, v) = (k.trim().to_ascii_lowercase(), v.trim().to_ascii_lowercase());
                match k.as_str() {
                    "content-length" => len = v.parse::<usize>().ok(),
                    "transfer-encoding" => chunked = v.contains("chunked"),
                    "connection" => close = v == "close",
                    _ => {}
                }
            }
        }
        let mut body = Vec::new();
        if chunked {
            loop {
                line.clear();
                r.read_line(&mut line)?;
                let n = usize::from_str_radix(line.trim().split(';').next().unwrap_or("0"), 16).map_err(|_| io::Error::other("bad chunk size"))?;
                if n == 0 {
                    // Trailer lines until the empty one.
                    loop {
                        line.clear();
                        r.read_line(&mut line)?;
                        if line.trim_end().is_empty() {
                            break;
                        }
                    }
                    break;
                }
                let start = body.len();
                body.resize(start + n, 0);
                r.read_exact(&mut body[start..])?;
                line.clear();
                r.read_line(&mut line)?;
            }
        } else if let Some(n) = len {
            body.resize(n, 0);
            r.read_exact(&mut body)?;
        } else {
            r.read_to_end(&mut body)?;
            close = true;
        }
        if close {
            self.reader = None;
        }
        Ok((status, body))
    }
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() as f64 * p) as usize).min(sorted.len() - 1)]
}

pub fn run(o: &Opts) -> io::Result<Value> {
    let (host, base) = split_url(&o.endpoint)?;
    let mut conn = Conn { host, reader: None };
    let mut times: Vec<f64> = Vec::new();
    let mut per_query: Vec<Vec<f64>> = vec![Vec::new(); o.queries.len()];
    let mut counts: Vec<Value> = vec![Value::Null; o.queries.len()];
    let (mut requests, mut stopped) = (0usize, None);
    let mut first: Option<Value> = None;
    'rounds: for round in 0..o.warmup + o.rounds {
        for (qi, q) in o.queries.iter().enumerate() {
            if requests >= o.max_requests {
                stopped = Some("max-requests reached".to_string());
                break 'rounds;
            }
            let path = format!("{base}/search");
            let req = json!({"query": q, "limit": o.limit, "semantic_search": false}).to_string();
            let t = Instant::now();
            let (status, body) = conn.send(&path, &o.key, Some(&req))?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            requests += 1;
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let text = String::from_utf8_lossy(&body).to_lowercase();
            if status != 200 {
                stopped = Some(format!("HTTP {status} for {q:?}: {}", String::from_utf8_lossy(&body).chars().take(300).collect::<String>()));
                if text.contains("quota") {
                    break 'rounds;
                }
                return Err(io::Error::other(stopped.unwrap()));
            }
            if first.is_none() {
                if let Some(path) = &o.sample {
                    std::fs::write(path, &body)?;
                }
                first = Some(v.clone());
            }
            // Ours answers the result itself, the reference {ok, data, …}.
            let inner = |v: &Value, k: &str| v.get(k).or_else(|| v.get("data").and_then(|d| d.get(k))).or_else(|| v.get("result").and_then(|d| d.get(k))).cloned();
            let total = ["total_count", "total"].iter().find_map(|k| inner(&v, k));
            counts[qi] = total.unwrap_or(Value::Null);
            if round >= o.warmup {
                times.push(ms);
                per_query[qi].push(ms);
            }
        }
    }
    if times.is_empty() {
        if o.rounds == 0 && requests > 0 {
            return Ok(json!({"endpoint": o.endpoint, "requests": requests, "measured": 0, "stopped": stopped}));
        }
        return Err(io::Error::other(format!("nothing measured ({})", stopped.unwrap_or_default())));
    }
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    let first = first.unwrap_or(Value::Null);
    let keys: Vec<String> = first.as_object().map(|m| m.keys().cloned().collect()).unwrap_or_default();
    let semantic_status = ["semantic_search_status", "semantic_status"]
        .iter()
        .find_map(|k| first.get(*k).or_else(|| first.get("data").and_then(|d| d.get(*k))).cloned())
        .unwrap_or(Value::Null);
    let queries: Vec<Value> = o
        .queries
        .iter()
        .zip(per_query.iter_mut())
        .zip(&counts)
        .map(|((q, t), c)| {
            t.sort_by(f64::total_cmp);
            json!({"query": q, "median_ms": if t.is_empty() { Value::Null } else { json!((t[t.len() / 2] * 100.0).round() / 100.0) }, "total": c})
        })
        .collect();
    let r2 = |x: f64| (x * 100.0).round() / 100.0;
    Ok(json!({
        "endpoint": o.endpoint,
        "requests": requests,
        "measured": times.len(),
        "p50_ms": r2(pct(&sorted, 0.5)),
        "p90_ms": r2(pct(&sorted, 0.9)),
        "p99_ms": r2(pct(&sorted, 0.99)),
        "max_ms": r2(*sorted.last().unwrap()),
        "mean_ms": r2(times.iter().sum::<f64>() / times.len() as f64),
        "stopped": stopped,
        "response_keys": keys,
        "semantic_status": semantic_status,
        "queries": queries,
    }))
}

/// `GET`s (and one unauthorised search) against a REST API, saved raw as
/// one JSON object `{request: {status, body}}`: the shapes of the other
/// routes and of errors. `doc` names a document as `connector_id/doc_id`.
pub fn probe(endpoint: &str, key: &str, doc: Option<&str>) -> io::Result<Value> {
    let (host, base) = split_url(endpoint)?;
    let mut conn = Conn { host, reader: None };
    let mut out = serde_json::Map::new();
    let mut get = |name: &str, path: String, key: &str, body: Option<&str>| -> io::Result<()> {
        let (status, b) = conn.send(&path, key, body)?;
        let v: Value = serde_json::from_slice(&b).unwrap_or_else(|_| json!(String::from_utf8_lossy(&b).chars().take(2000).collect::<String>()));
        out.insert(name.into(), json!({"status": status, "body": v}));
        Ok(())
    };
    get("connectors", format!("{base}/connectors"), key, None)?;
    get("workspaces", format!("{base}/workspaces"), key, None)?;
    get("search_bad_key", format!("{base}/search"), "not-a-key", Some(r#"{"query": "x"}"#))?;
    get("search_bad_body", format!("{base}/search"), key, Some(r#"{"limit": "many"}"#))?;
    get("search_get", format!("{base}/search?query=x"), key, None)?;
    if let Some(d) = doc {
        get("doc", format!("{base}/connectors/{d}"), key, None)?;
        get("doc_pages", format!("{base}/connectors/{d}?page_start=1&page_end=1"), key, None)?;
        get("doc_missing", format!("{base}/connectors/{}/docs/0", d.split('/').next().unwrap_or("x")), key, None)?;
    }
    Ok(Value::Object(out))
}
