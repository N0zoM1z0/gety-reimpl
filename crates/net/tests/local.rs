//! Downloads against a small local HTTP server: redirects, ranges, resume
//! after a dropped connection, verification failures. No network needed.

use gy_net::{Client, Expect, ProxyChoice, hash};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn payload() -> Vec<u8> {
    (0..300_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect()
}

struct Server {
    base: String,
    flaky_hits: Arc<AtomicUsize>,
}

fn serve() -> Server {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://127.0.0.1:{}", l.local_addr().unwrap().port());
    let flaky_hits = Arc::new(AtomicUsize::new(0));
    let hits = flaky_hits.clone();
    std::thread::spawn(move || {
        let body = payload();
        for s in l.incoming() {
            let Ok(mut s) = s else { continue };
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut line = String::new();
            if r.read_line(&mut line).is_err() {
                continue;
            }
            let path = line.split_whitespace().nth(1).unwrap_or("/").to_string();
            let mut range = None;
            loop {
                let mut h = String::new();
                if r.read_line(&mut h).is_err() || h.trim().is_empty() {
                    break;
                }
                if let Some(v) = h.to_ascii_lowercase().strip_prefix("range: bytes=") {
                    range = v.trim().trim_end_matches('-').parse::<usize>().ok();
                }
            }
            let send = |s: &mut std::net::TcpStream, status: &str, extra: &str, data: &[u8]| {
                let _ = write!(s, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{extra}\r\n", data.len());
                let _ = s.write_all(data);
            };
            match path.as_str() {
                "/file" | "/flaky" => {
                    let start = range.unwrap_or(0);
                    if start >= body.len() {
                        send(&mut s, "416 Range Not Satisfiable", "", b"");
                        continue;
                    }
                    let (status, extra) = if range.is_some() {
                        ("206 Partial Content", format!("Content-Range: bytes {start}-{}/{}\r\n", body.len() - 1, body.len()))
                    } else {
                        ("200 OK", String::new())
                    };
                    if path == "/flaky" && hits.fetch_add(1, Ordering::SeqCst) == 0 {
                        // Promise everything, deliver a third, hang up.
                        let _ = write!(s, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{extra}\r\n", body.len() - start);
                        let _ = s.write_all(&body[start..start + 100_000]);
                        continue;
                    }
                    send(&mut s, status, &extra, &body[start..]);
                }
                "/redirect" => send(&mut s, "302 Found", "Location: /hop\r\n", b""),
                "/hop" => {
                    let port = s.local_addr().unwrap().port();
                    send(&mut s, "301 Moved", &format!("Location: http://127.0.0.1:{port}/file\r\n"), b"")
                }
                "/loop" => send(&mut s, "302 Found", "Location: /loop\r\n", b""),
                "/small" => send(&mut s, "200 OK", "", b"{\"ok\":true}"),
                _ => send(&mut s, "404 Not Found", "", b"nope"),
            }
        }
    });
    Server { base, flaky_hits }
}

fn tmp(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("gy-net-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn get_follows_redirects_and_reports_errors() {
    let s = serve();
    let c = Client::with_proxy(ProxyChoice::Direct);
    let r = c.get(&format!("{}/redirect", s.base), &[]).unwrap();
    assert!(r.url.ends_with("/file"), "{}", r.url);
    assert_eq!(r.bytes(1 << 20).unwrap(), payload());
    assert_eq!(c.get_bytes(&format!("{}/small", s.base), 100).unwrap(), b"{\"ok\":true}");
    assert!(matches!(c.get_bytes(&format!("{}/small", s.base), 5), Err(gy_net::Error::TooLarge { .. })));
    let e = c.get_bytes(&format!("{}/missing", s.base), 100).unwrap_err();
    assert!(e.is_not_found(), "{e}");
    assert!(matches!(c.get_bytes(&format!("{}/loop", s.base), 100), Err(gy_net::Error::TooManyRedirects(_))));
    assert_eq!(c.redirect_target(&format!("{}/redirect", s.base)).unwrap().unwrap(), format!("{}/hop", s.base));
    assert_eq!(c.redirect_target(&format!("{}/small", s.base)).unwrap(), None);
}

#[test]
fn download_verifies_and_resumes() {
    let s = serve();
    let c = Client::with_proxy(ProxyChoice::Direct);
    let dir = tmp("dl");
    let body = payload();
    let expect = Expect { size: Some(body.len() as u64), sha256: Some(hash::sha256(&body)), sha512: Some(hash::sha512(&body)), max_size: None };

    // Fresh download through a redirect, with progress.
    let dest = dir.join("a.bin");
    let mut last = None;
    let d = c.download(&format!("{}/redirect", s.base), &dest, &expect, &mut |p| last = Some(p)).unwrap();
    assert_eq!(d.size, body.len() as u64);
    assert_eq!(std::fs::read(&dest).unwrap(), body);
    assert_eq!(last.unwrap().done, body.len() as u64);
    assert!(!gy_net::part_path(&dest).exists());

    // Resume a partial file left by an earlier run.
    let dest = dir.join("b.bin");
    std::fs::write(gy_net::part_path(&dest), &body[..123_456]).unwrap();
    let d = c.download(&format!("{}/file", s.base), &dest, &expect, &mut |_| {}).unwrap();
    assert_eq!(d.resumed_from, 123_456);
    assert_eq!(std::fs::read(&dest).unwrap(), body);

    // The connection drops after a third: the retry continues from there.
    let dest = dir.join("c.bin");
    let d = c.download(&format!("{}/flaky", s.base), &dest, &expect, &mut |_| {}).unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), body);
    assert!(s.flaky_hits.load(Ordering::SeqCst) >= 2);
    assert_eq!(d.sha512, hash::sha512(&body));

    // Wrong digest: refused, nothing left behind.
    let dest = dir.join("d.bin");
    let bad = Expect { sha256: Some([0; 32]), ..Default::default() };
    let e = c.download(&format!("{}/file", s.base), &dest, &bad, &mut |_| {}).unwrap_err();
    assert!(matches!(e, gy_net::Error::Verify(_)), "{e}");
    assert!(!dest.exists() && !gy_net::part_path(&dest).exists());

    // Size limit.
    let small = Expect { max_size: Some(1000), ..Default::default() };
    let e = c.download(&format!("{}/file", s.base), &dir.join("e.bin"), &small, &mut |_| {}).unwrap_err();
    assert!(matches!(e, gy_net::Error::TooLarge { .. }), "{e}");
    let _ = std::fs::remove_dir_all(dir);
}
