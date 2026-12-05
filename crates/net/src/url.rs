//! Just enough URL handling for downloads: split an absolute `http(s)` URL
//! into its parts and resolve a redirect's `Location` against it.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Url {
    /// Lowercase `http` or `https`.
    pub scheme: String,
    /// Host without port; IPv6 literals keep their brackets.
    pub host: String,
    pub port: Option<u16>,
    /// Path with query, starting with `/` (fragment dropped).
    pub path: String,
    full: String,
}

impl Url {
    /// Parse an absolute `http://` or `https://` URL.
    pub fn parse(s: &str) -> Option<Url> {
        let s = s.trim();
        let (scheme, rest) = s.split_once("://")?;
        let scheme = scheme.to_ascii_lowercase();
        if scheme != "http" && scheme != "https" {
            return None;
        }
        let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let authority = &rest[..end];
        let mut path = rest[end..].split('#').next().unwrap_or("").to_string();
        if path.is_empty() || path.starts_with('?') {
            path.insert(0, '/');
        }
        // Drop user info.
        let hostport = authority.rsplit_once('@').map(|(_, h)| h).unwrap_or(authority);
        let (host, port) = if hostport.starts_with('[') {
            let close = hostport.find(']')?;
            let host = &hostport[..=close];
            let port = hostport[close + 1..].strip_prefix(':');
            (host, port)
        } else {
            match hostport.rsplit_once(':') {
                Some((h, p)) => (h, Some(p)),
                None => (hostport, None),
            }
        };
        if host.is_empty() || host.chars().any(|c| c.is_whitespace() || c == '/' || c == '\\') {
            return None;
        }
        let port = match port {
            Some("") | None => None,
            Some(p) => Some(p.parse::<u16>().ok()?),
        };
        let host = host.to_ascii_lowercase();
        if path.chars().any(|c| c == ' ' || c.is_control()) {
            return None;
        }
        let full = match port {
            Some(p) => format!("{scheme}://{host}:{p}{path}"),
            None => format!("{scheme}://{host}{path}"),
        };
        Some(Url { scheme, host, port, path, full })
    }

    pub fn as_str(&self) -> &str {
        &self.full
    }

    /// `host` or `host:port` as written in the URL.
    pub fn authority(&self) -> String {
        match self.port {
            Some(p) => format!("{}:{p}", self.host),
            None => self.host.clone(),
        }
    }

    /// Resolve a reference (absolute, scheme-relative, absolute-path or
    /// relative-path) against this URL.
    pub fn join(&self, reference: &str) -> Option<Url> {
        let r = reference.trim();
        if r.contains("://") {
            return Url::parse(r);
        }
        if let Some(rest) = r.strip_prefix("//") {
            return Url::parse(&format!("{}://{rest}", self.scheme));
        }
        let base = format!("{}://{}", self.scheme, self.authority());
        if r.starts_with('/') {
            return Url::parse(&format!("{base}{r}"));
        }
        if let Some(q) = r.strip_prefix('?') {
            let p = self.path.split('?').next().unwrap_or("/");
            return Url::parse(&format!("{base}{p}?{q}"));
        }
        let dir = self.path.split('?').next().unwrap_or("/");
        let dir = &dir[..dir.rfind('/').map(|i| i + 1).unwrap_or(0)];
        let mut segs: Vec<&str> = dir.split('/').filter(|s| !s.is_empty()).collect();
        let (rpath, query) = match r.split_once('?') {
            Some((p, q)) => (p, Some(q)),
            None => (r, None),
        };
        let parts: Vec<&str> = rpath.split('/').collect();
        for (i, seg) in parts.iter().enumerate() {
            match *seg {
                "." => {}
                ".." => {
                    segs.pop();
                }
                "" if i + 1 < parts.len() => {}
                s => segs.push(s),
            }
        }
        let mut path = format!("/{}", segs.join("/"));
        if rpath.ends_with('/') && !path.ends_with('/') {
            path.push('/');
        }
        if let Some(q) = query {
            path.push('?');
            path.push_str(q);
        }
        Url::parse(&format!("{base}{path}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse() {
        let u = Url::parse("HTTPS://GitHub.com/denoland/deno/releases?x=1#frag").unwrap();
        assert_eq!((u.scheme.as_str(), u.host.as_str(), u.port, u.path.as_str()), ("https", "github.com", None, "/denoland/deno/releases?x=1"));
        let u = Url::parse("http://user:pw@127.0.0.1:8080").unwrap();
        assert_eq!((u.host.as_str(), u.port, u.path.as_str()), ("127.0.0.1", Some(8080), "/"));
        let u = Url::parse("http://[::1]:9/a").unwrap();
        assert_eq!((u.host.as_str(), u.port), ("[::1]", Some(9)));
        assert!(Url::parse("ftp://x/").is_none());
        assert!(Url::parse("https:///x").is_none());
        assert!(Url::parse("https://h:99999/").is_none());
    }

    #[test]
    fn join() {
        let b = Url::parse("https://github.com/o/r/releases/latest").unwrap();
        assert_eq!(b.join("https://objects.example/x?sig=1").unwrap().as_str(), "https://objects.example/x?sig=1");
        assert_eq!(b.join("/o/r/releases/tag/v1.2.0").unwrap().as_str(), "https://github.com/o/r/releases/tag/v1.2.0");
        assert_eq!(b.join("tag/v1").unwrap().as_str(), "https://github.com/o/r/releases/tag/v1");
        assert_eq!(b.join("../x").unwrap().as_str(), "https://github.com/o/r/x");
        assert_eq!(b.join("//cdn.example/y").unwrap().as_str(), "https://cdn.example/y");
        assert_eq!(b.join("?page=2").unwrap().as_str(), "https://github.com/o/r/releases/latest?page=2");
    }
}
