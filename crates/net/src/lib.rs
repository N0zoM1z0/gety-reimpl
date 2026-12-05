//! Blocking HTTP(S) for gety-reimpl: connector installs, the Deno runtime
//! and model downloads.
//!
//! * [`Client::get`] follows redirects itself (up to [`MAX_REDIRECTS`]),
//!   choosing the proxy per hop, and reports the final URL.
//! * The proxy comes from `HTTPS_PROXY` / `HTTP_PROXY` (either case; an
//!   `https` URL falls back to `HTTP_PROXY`), and `NO_PROXY` lists hosts
//!   reached directly. Only `http://` proxies (HTTP `CONNECT`) are used.
//! * [`Client::download`] writes `<dest>.part`, resumes it with a `Range`
//!   request after an interruption (within a call and across calls), checks
//!   the expected size, SHA-256 and SHA-512, and renames it into place only
//!   when everything matches.
//!
//! TLS is rustls with the Mozilla root store (`webpki-roots`), so builds do
//! not depend on the platform's certificate store.

pub mod hash;
pub mod url;

use std::fmt;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;
use ureq::Agent;

pub use url::Url;

/// Redirect hops followed before giving up.
pub const MAX_REDIRECTS: usize = 10;

#[derive(Debug)]
pub enum Error {
    /// The URL cannot be used.
    InvalidUrl(String),
    /// The server answered with a status outside 2xx.
    Status { status: u16, url: String },
    /// Connection, TLS or protocol failure.
    Transport(String),
    Io(io::Error),
    /// The body is larger than the caller allows.
    TooLarge { url: String, limit: u64 },
    /// Size or digest of a download does not match.
    Verify(String),
    TooManyRedirects(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidUrl(u) => write!(f, "invalid URL {u}"),
            Error::Status { status, url } => write!(f, "{url} returned HTTP {status}"),
            Error::Transport(m) => write!(f, "{m}"),
            Error::Io(e) => write!(f, "{e}"),
            Error::TooLarge { url, limit } => write!(f, "{url} is larger than {limit} bytes"),
            Error::Verify(m) => write!(f, "{m}"),
            Error::TooManyRedirects(u) => write!(f, "too many redirects from {u}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Error {
        Error::Io(e)
    }
}

impl Error {
    /// Whether the resource does not exist (HTTP 404/410).
    pub fn is_not_found(&self) -> bool {
        matches!(self, Error::Status { status: 404 | 410, .. })
    }

    /// Whether retrying later could help (network trouble, 5xx, 429).
    pub fn is_transient(&self) -> bool {
        match self {
            Error::Transport(_) | Error::Io(_) => true,
            Error::Status { status, .. } => *status >= 500 || *status == 429 || *status == 408,
            _ => false,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// A response whose headers have arrived; the body is read on demand.
pub struct Response {
    pub status: u16,
    /// URL of the last hop (after redirects).
    pub url: String,
    headers: Vec<(String, String)>,
    body: ureq::BodyReader<'static>,
}

impl Response {
    /// First value of a header (name compared case-insensitively).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    pub fn content_length(&self) -> Option<u64> {
        self.header("content-length").and_then(|v| v.trim().parse().ok())
    }

    /// The body, at most `limit` bytes.
    pub fn bytes(mut self, limit: u64) -> Result<Vec<u8>> {
        if self.content_length().is_some_and(|n| n > limit) {
            return Err(Error::TooLarge { url: self.url, limit });
        }
        let mut out = Vec::new();
        (&mut self.body).take(limit + 1).read_to_end(&mut out).map_err(|e| Error::Transport(format!("reading {}: {e}", self.url)))?;
        if out.len() as u64 > limit {
            return Err(Error::TooLarge { url: self.url, limit });
        }
        Ok(out)
    }

    pub fn reader(&mut self) -> &mut dyn Read {
        &mut self.body
    }
}

/// What a download must match.
#[derive(Clone, Debug, Default)]
pub struct Expect {
    pub size: Option<u64>,
    pub sha256: Option<[u8; 32]>,
    pub sha512: Option<[u8; 64]>,
    /// Refuse bodies larger than this.
    pub max_size: Option<u64>,
}

/// A finished download.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Downloaded {
    pub path: PathBuf,
    pub size: u64,
    pub sha256: [u8; 32],
    pub sha512: [u8; 64],
    /// Bytes reused from an earlier partial download.
    pub resumed_from: u64,
}

/// Progress of a download: bytes on disk so far and the total when known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    pub done: u64,
    pub total: Option<u64>,
}

/// Where requests go.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProxyChoice {
    /// From `HTTPS_PROXY` / `HTTP_PROXY` / `NO_PROXY`.
    Environment,
    /// Always connect directly.
    Direct,
    /// This proxy for every host (`http://host:port`).
    Url(String),
}

/// Proxy settings resolved from the environment or given explicitly.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProxyConfig {
    pub https: Option<String>,
    pub http: Option<String>,
    /// `NO_PROXY` entries, lowercase.
    pub no_proxy: Vec<String>,
}

impl ProxyConfig {
    /// Read the environment.
    pub fn from_env() -> ProxyConfig {
        let var = |names: &[&str]| names.iter().find_map(|n| std::env::var(n).ok().filter(|v| !v.trim().is_empty()));
        let http = var(&["HTTP_PROXY", "http_proxy"]);
        let https = var(&["HTTPS_PROXY", "https_proxy"]).or_else(|| http.clone());
        let no_proxy = var(&["NO_PROXY", "no_proxy"]).map(|v| parse_no_proxy(&v)).unwrap_or_default();
        ProxyConfig { https, http, no_proxy }
    }

    /// The proxy for a URL, or `None` to connect directly.
    pub fn for_url(&self, url: &Url) -> Option<&str> {
        if bypass(&self.no_proxy, &url.host) {
            return None;
        }
        let p = if url.scheme == "https" { self.https.as_deref() } else { self.http.as_deref() }?;
        // Only HTTP CONNECT proxies are supported; ignore SOCKS and others.
        let scheme = p.split_once("://").map(|(s, _)| s.to_ascii_lowercase());
        match scheme.as_deref() {
            None | Some("http") => Some(p),
            _ => None,
        }
    }
}

fn parse_no_proxy(v: &str) -> Vec<String> {
    v.split([',', ' ']).map(|e| e.trim().to_ascii_lowercase()).filter(|e| !e.is_empty()).collect()
}

/// `NO_PROXY` matching: `*` matches everything; `example.com`,
/// `.example.com` and `*.example.com` match the domain and its
/// subdomains; an entry may carry a port, which is ignored.
fn bypass(entries: &[String], host: &str) -> bool {
    let host = host.trim_start_matches('[').trim_end_matches(']').to_ascii_lowercase();
    entries.iter().any(|e| {
        if e == "*" {
            return true;
        }
        let e = if e.starts_with('[') {
            e.split(']').next().unwrap_or("").trim_start_matches('[')
        } else if e.matches(':').count() == 1 {
            e.split(':').next().unwrap_or("")
        } else {
            e.as_str()
        };
        let d = e.trim_start_matches('*').trim_start_matches('.');
        !d.is_empty() && (host == d || host.ends_with(&format!(".{d}")))
    })
}

/// A blocking HTTP client. Cheap to clone.
#[derive(Clone)]
pub struct Client {
    direct: Agent,
    proxied: Vec<(String, Agent)>,
    proxy: ProxyConfig,
    user_agent: String,
}

impl Default for Client {
    fn default() -> Self {
        Client::new()
    }
}

impl Client {
    /// A client using the proxy from the environment.
    pub fn new() -> Client {
        Client::with_proxy(ProxyChoice::Environment)
    }

    pub fn with_proxy(choice: ProxyChoice) -> Client {
        let user_agent = format!("gety-reimpl/{}", env!("CARGO_PKG_VERSION"));
        let proxy = match choice {
            ProxyChoice::Environment => ProxyConfig::from_env(),
            ProxyChoice::Direct => ProxyConfig::default(),
            ProxyChoice::Url(u) => ProxyConfig { https: Some(u.clone()), http: Some(u), no_proxy: Vec::new() },
        };
        let mut proxied = Vec::new();
        for p in [&proxy.https, &proxy.http].into_iter().flatten() {
            if proxied.iter().any(|(u, _)| u == p) {
                continue;
            }
            if let Ok(px) = ureq::Proxy::new(p) {
                proxied.push((p.clone(), agent(&user_agent, Some(px))));
            }
        }
        Client { direct: agent(&user_agent, None), proxied, proxy, user_agent }
    }

    pub fn user_agent(&self) -> &str {
        &self.user_agent
    }

    pub fn proxy_config(&self) -> &ProxyConfig {
        &self.proxy
    }

    fn agent_for(&self, url: &Url) -> &Agent {
        match self.proxy.for_url(url) {
            Some(p) => self.proxied.iter().find(|(u, _)| u == p).map(|(_, a)| a).unwrap_or(&self.direct),
            None => &self.direct,
        }
    }

    /// One request without following redirects.
    fn send(&self, url: &Url, headers: &[(&str, &str)]) -> Result<Response> {
        let mut req = self.agent_for(url).get(url.as_str());
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        let resp = req.call().map_err(|e| Error::Transport(format!("GET {}: {e}", url.as_str())))?;
        let status = resp.status().as_u16();
        let headers = resp.headers().iter().map(|(k, v)| (k.as_str().to_string(), String::from_utf8_lossy(v.as_bytes()).into_owned())).collect();
        let (_, body) = resp.into_parts();
        Ok(Response { status, url: url.as_str().to_string(), headers, body: body.into_reader() })
    }

    /// GET following redirects. Statuses outside 2xx are errors.
    pub fn get(&self, url: &str, headers: &[(&str, &str)]) -> Result<Response> {
        let r = self.get_any(url, headers)?;
        if !(200..300).contains(&r.status) {
            return Err(Error::Status { status: r.status, url: r.url });
        }
        Ok(r)
    }

    /// GET following redirects; any final status is returned.
    pub fn get_any(&self, url: &str, headers: &[(&str, &str)]) -> Result<Response> {
        let mut u = Url::parse(url).ok_or_else(|| Error::InvalidUrl(url.to_string()))?;
        for _ in 0..=MAX_REDIRECTS {
            let r = self.send(&u, headers)?;
            if !matches!(r.status, 301 | 302 | 303 | 307 | 308) {
                return Ok(r);
            }
            let loc = r.header("location").ok_or_else(|| Error::Transport(format!("{} redirected without a Location", u.as_str())))?;
            u = u.join(loc).ok_or_else(|| Error::InvalidUrl(loc.to_string()))?;
        }
        Err(Error::TooManyRedirects(url.to_string()))
    }

    /// Where `url` redirects to (one hop), or `None` when it does not.
    pub fn redirect_target(&self, url: &str) -> Result<Option<String>> {
        let u = Url::parse(url).ok_or_else(|| Error::InvalidUrl(url.to_string()))?;
        let r = self.send(&u, &[])?;
        match r.status {
            301 | 302 | 303 | 307 | 308 => Ok(r.header("location").and_then(|l| u.join(l)).map(|x| x.as_str().to_string())),
            s if (200..300).contains(&s) => Ok(None),
            s => Err(Error::Status { status: s, url: url.to_string() }),
        }
    }

    /// The body of `url`, at most `limit` bytes.
    pub fn get_bytes(&self, url: &str, limit: u64) -> Result<Vec<u8>> {
        self.get(url, &[])?.bytes(limit)
    }

    /// Download `url` to `dest`, resuming `<dest>.part` when present, and
    /// verify it against `expect`. `progress` sees every chunk written.
    pub fn download(&self, url: &str, dest: &Path, expect: &Expect, progress: &mut dyn FnMut(Progress)) -> Result<Downloaded> {
        let part = part_path(dest);
        if let Some(dir) = dest.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut attempts = 0;
        let mut resumed_from = None;
        loop {
            attempts += 1;
            match self.download_once(url, &part, expect, progress, &mut resumed_from) {
                Ok(()) => break,
                // A dropped connection keeps the partial file: try again from where it stopped.
                Err(e) if e.is_transient() && attempts < 4 => {
                    std::thread::sleep(Duration::from_millis(500 * attempts));
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        let (size, sha256, sha512) = digest_file(&part)?;
        let fail = |msg: String| {
            let _ = std::fs::remove_file(&part);
            Err(Error::Verify(msg))
        };
        if let Some(n) = expect.size
            && n != size
        {
            return fail(format!("{url}: expected {n} bytes, got {size}"));
        }
        if let Some(h) = expect.sha256
            && h != sha256
        {
            return fail(format!("{url}: SHA-256 mismatch (expected {}, got {})", hash::hex(&h), hash::hex(&sha256)));
        }
        if let Some(h) = expect.sha512
            && h != sha512
        {
            return fail(format!("{url}: SHA-512 mismatch (expected {}, got {})", hash::hex(&h), hash::hex(&sha512)));
        }
        if dest.exists() {
            std::fs::remove_file(dest)?;
        }
        std::fs::rename(&part, dest)?;
        Ok(Downloaded { path: dest.to_path_buf(), size, sha256, sha512, resumed_from: resumed_from.unwrap_or(0) })
    }

    fn download_once(&self, url: &str, part: &Path, expect: &Expect, progress: &mut dyn FnMut(Progress), resumed_from: &mut Option<u64>) -> Result<()> {
        let have = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
        if let Some(n) = expect.size {
            if have == n {
                resumed_from.get_or_insert(have);
                return Ok(());
            }
            if have > n {
                std::fs::remove_file(part)?;
                return self.download_once(url, part, expect, progress, resumed_from);
            }
        }
        let range = format!("bytes={have}-");
        let headers: Vec<(&str, &str)> = if have > 0 { vec![("Range", range.as_str())] } else { Vec::new() };
        let mut r = self.get_any(url, &headers)?;
        let mut offset = 0;
        match r.status {
            206 if have > 0 => {
                // Content-Range: bytes <start>-<end>/<total>
                let start = r.header("content-range").and_then(|v| v.trim().strip_prefix("bytes ")).and_then(|v| v.split('-').next()).and_then(|v| v.trim().parse::<u64>().ok());
                if start != Some(have) {
                    // A range we did not ask for: start over.
                    drop(r);
                    std::fs::remove_file(part)?;
                    return self.download_once(url, part, expect, progress, resumed_from);
                }
                offset = have;
            }
            416 if have > 0 => {
                // Nothing left to send: the partial file may already be complete.
                if expect.size.is_none() {
                    resumed_from.get_or_insert(have);
                    return Ok(());
                }
                std::fs::remove_file(part)?;
                return self.download_once(url, part, expect, progress, resumed_from);
            }
            s if (200..300).contains(&s) => {}
            s => return Err(Error::Status { status: s, url: r.url }),
        }
        resumed_from.get_or_insert(offset);
        let total = expect.size.or_else(|| r.content_length().map(|n| n + offset));
        if let (Some(max), Some(t)) = (expect.max_size, total)
            && t > max
        {
            return Err(Error::TooLarge { url: url.to_string(), limit: max });
        }
        let mut file = std::fs::OpenOptions::new().create(true).write(true).truncate(offset == 0).append(offset > 0).open(part)?;
        let mut done = offset;
        progress(Progress { done, total });
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            let n = match r.reader().read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    file.flush()?;
                    return Err(Error::Transport(format!("reading {url}: {e}")));
                }
            };
            file.write_all(&buf[..n])?;
            done += n as u64;
            if let Some(max) = expect.max_size
                && done > max
            {
                drop(file);
                let _ = std::fs::remove_file(part);
                return Err(Error::TooLarge { url: url.to_string(), limit: max });
            }
            progress(Progress { done, total });
        }
        file.sync_all()?;
        Ok(())
    }
}

fn agent(user_agent: &str, proxy: Option<ureq::Proxy>) -> Agent {
    Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(0)
        .user_agent(user_agent)
        .proxy(proxy)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build()
        .into()
}

/// `<dest>.part`.
pub fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

/// Size, SHA-256 and SHA-512 of a file.
pub fn digest_file(path: &Path) -> io::Result<(u64, [u8; 32], [u8; 64])> {
    let mut f = std::fs::File::open(path)?;
    let mut a = hash::Sha256::new();
    let mut b = hash::Sha512::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut n = 0u64;
    loop {
        let k = f.read(&mut buf)?;
        if k == 0 {
            break;
        }
        a.update(&buf[..k]);
        b.update(&buf[..k]);
        n += k as u64;
    }
    Ok((n, a.finish(), b.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_proxy_matching() {
        let e = parse_no_proxy("localhost, .corp.example,*.internal,10.0.0.1:8080,[::1]");
        assert!(bypass(&e, "localhost"));
        assert!(bypass(&e, "a.corp.example"));
        assert!(bypass(&e, "corp.example"));
        assert!(bypass(&e, "x.internal"));
        assert!(bypass(&e, "10.0.0.1"));
        assert!(bypass(&e, "[::1]"));
        assert!(!bypass(&e, "example.com"));
        assert!(!bypass(&e, "notlocalhost"));
        assert!(bypass(&["*".into()], "anything"));
    }

    #[test]
    fn proxy_selection() {
        let p = ProxyConfig { https: Some("http://proxy:3128".into()), http: None, no_proxy: vec!["example.org".into()] };
        assert_eq!(p.for_url(&Url::parse("https://github.com/x").unwrap()), Some("http://proxy:3128"));
        assert_eq!(p.for_url(&Url::parse("http://github.com/x").unwrap()), None);
        assert_eq!(p.for_url(&Url::parse("https://api.example.org/").unwrap()), None);
        let s = ProxyConfig { https: Some("socks5h://127.0.0.1:1080".into()), ..Default::default() };
        assert_eq!(s.for_url(&Url::parse("https://github.com/").unwrap()), None);
    }
}
