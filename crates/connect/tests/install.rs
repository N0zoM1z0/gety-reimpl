//! Installers against a local stand-in for GitHub Releases and the npm
//! registry: previews, verified installs, refusals, `outdated`, version
//! switches with resyncs. No network and no Deno needed.

mod common;

use gy_connect::install::Endpoints;
use gy_connect::{Connectors, Options};
use gy_host::{CustomDoc, CustomOp, Engine};
use gy_net::{Client, ProxyChoice, hash};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

const ID: &str = "gy-sample-notes";

fn sample_manifest(version: &str, sync_version: Option<u32>) -> Value {
    let mut m: Value = serde_json::from_slice(&std::fs::read(common::sample_dir().join("manifest.json")).unwrap()).unwrap();
    m["version"] = json!(version);
    if let Some(s) = sync_version {
        m["sync_version"] = json!(s);
    }
    m
}

fn zip_of(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut w = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for (name, data) in entries {
        w.start_file(*name, zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated)).unwrap();
        w.write_all(data).unwrap();
    }
    w.finish().unwrap().into_inner()
}

fn tar_block(name: &str, size: usize) -> [u8; 512] {
    let mut b = [0u8; 512];
    b[..name.len()].copy_from_slice(name.as_bytes());
    b[100..108].copy_from_slice(b"0000644\0");
    b[124..136].copy_from_slice(format!("{size:011o}\0").as_bytes());
    b[156] = b'0';
    b[257..263].copy_from_slice(b"ustar\0");
    b[148..156].copy_from_slice(b"        ");
    let sum: u32 = b.iter().map(|&x| x as u32).sum();
    b[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    b
}

fn tgz_of(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut tar = Vec::new();
    for (name, data) in entries {
        tar.extend_from_slice(&tar_block(&format!("package/{name}"), data.len()));
        tar.extend_from_slice(data);
        tar.resize(tar.len().div_ceil(512) * 512, 0);
    }
    tar.extend_from_slice(&[0u8; 1024]);
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    gz.write_all(&tar).unwrap();
    gz.finish().unwrap()
}

/// Path → (status, body, redirect target).
type Routes = Arc<Mutex<HashMap<String, (u16, Vec<u8>, Option<String>)>>>;

struct Fake {
    base: String,
    files: Routes,
}

impl Fake {
    fn put(&self, path: &str, body: Vec<u8>) {
        self.files.lock().unwrap().insert(path.to_string(), (200, body, None));
    }
    fn redirect(&self, path: &str, to: &str) {
        self.files.lock().unwrap().insert(path.to_string(), (302, Vec::new(), Some(to.to_string())));
    }
}

fn serve() -> Fake {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://127.0.0.1:{}", l.local_addr().unwrap().port());
    let files: Routes = Arc::default();
    let f = files.clone();
    std::thread::spawn(move || {
        for s in l.incoming() {
            let Ok(mut s) = s else { continue };
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut line = String::new();
            let _ = r.read_line(&mut line);
            let path = line.split_whitespace().nth(1).unwrap_or("/").to_string();
            loop {
                let mut h = String::new();
                if r.read_line(&mut h).is_err() || h.trim().is_empty() {
                    break;
                }
            }
            let entry = f.lock().unwrap().get(&path).cloned();
            let (status, body, loc) = match (path.starts_with("/npm-down/"), entry) {
                (true, _) => (503, b"down".to_vec(), None),
                (_, Some(e)) => e,
                _ => (404, b"not found".to_vec(), None),
            };
            let loc = loc.map(|l| format!("Location: {l}\r\n")).unwrap_or_default();
            let _ = write!(s, "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n{loc}\r\n", body.len());
            let _ = s.write_all(&body);
        }
    });
    Fake { base, files }
}

fn setup(tag: &str, fake: &Fake) -> (std::path::PathBuf, Arc<Engine>, Arc<Connectors>) {
    let base = common::temp(tag);
    let e = common::engine(&base);
    let opts = Options {
        client: Client::with_proxy(ProxyChoice::Direct),
        endpoints: Endpoints { github: format!("{}/gh", fake.base), npm: vec![format!("{}/npm-down", fake.base), format!("{}/npm", fake.base)] },
        deno_root: Some(base.join("no-deno")),
        ..Default::default()
    };
    let c = gy_connect::attach(&e, opts);
    (base, e, c)
}

fn call(e: &Engine, method: &str, params: Value) -> Value {
    let r = e.dispatch(&json!({"method": method, "params": params}));
    assert_eq!(r["ok"], true, "{method}: {r}");
    r["result"].clone()
}

fn fails(e: &Engine, method: &str, params: Value) -> String {
    let r = e.dispatch(&json!({"method": method, "params": params}));
    assert_eq!(r["ok"], false, "{method} should fail: {r}");
    r["error"]["message"].as_str().unwrap_or("").to_string()
}

fn record(e: &Engine) -> Value {
    e.sources().into_iter().find(|s| s.id == ID).map(|s| s.extra).unwrap_or(Value::Null)
}

fn seed_doc_and_state(e: &Engine) {
    e.custom_apply(ID, vec![CustomOp::Upsert(CustomDoc {
        id: "seed".into(),
        title: "Seed".into(),
        doc_type: "sample:note".into(),
        updated_at: String::new(),
        content: Some("seed".into()),
        markdown: false,
        url: None,
        metadata: Value::Null,
    })])
    .unwrap();
    let mut extra = record(e);
    extra["last_state"] = json!({"round": 7});
    e.set_source_extra(ID, extra).unwrap();
}

#[test]
fn github_releases() {
    let fake = serve();
    let main = std::fs::read(common::sample_dir().join("main.ts")).unwrap();
    let mut zips = HashMap::new();
    for (v, sync) in [("1.0.0", None), ("1.1.0", Some(2))] {
        let m = serde_json::to_vec_pretty(&sample_manifest(v, sync)).unwrap();
        let z = zip_of(&[("manifest.json", &m), ("main.ts", &main)]);
        fake.put(&format!("/gh/acme/sample/releases/download/v{v}/manifest.json"), m.clone());
        fake.put(&format!("/gh/acme/sample/releases/download/v{v}/{ID}-{v}.zip"), z.clone());
        zips.insert(v, z);
    }
    fake.redirect("/gh/acme/sample/releases/latest", "/gh/acme/sample/releases/tag/v1.0.0");
    // A package whose manifest differs from the asset by one space.
    let m = serde_json::to_vec_pretty(&sample_manifest("1.0.0", None)).unwrap();
    let mut spaced = m.clone();
    spaced.push(b' ');
    fake.put("/gh/acme/tampered/releases/download/v1.0.0/manifest.json", m.clone());
    fake.put(&format!("/gh/acme/tampered/releases/download/v1.0.0/{ID}-1.0.0.zip"), zip_of(&[("manifest.json", &spaced), ("main.ts", &main)]));
    let (base, e, _c) = setup("github", &fake);
    let code = base.join("profile/data/connectors").join(ID).join("code");

    let p = call(&e, "connector.install", json!({"github": "https://github.com/acme/sample", "dry_run": true}));
    assert_eq!((p["version"].as_str(), &p["origin"]), (Some("1.0.0"), &json!({"type": "github", "repo": "acme/sample", "tag": "v1.0.0"})), "{p}");
    assert!(!code.exists(), "the preview downloads only manifest.json");

    let tampered = fails(&e, "connector.install", json!({"github": "acme/tampered", "version": "1.0.0"}));
    assert!(tampered.contains("byte-for-byte"), "{tampered}");
    assert!(e.sources().is_empty());
    assert!(fails(&e, "connector.install", json!({"github": "acme/missing"})).contains("not found"));

    let r = call(&e, "connector.install", json!({"github": "acme/sample", "expect_id": ID, "expect_version": "1.0.0"}));
    assert_eq!(r["version"], "1.0.0", "{r}");
    assert_eq!(record(&e)["digest"], format!("sha256:{}", hash::hex(&hash::sha256(&zips["1.0.0"]))));
    assert!(code.join("1.0.0/main.ts").is_file());
    assert!(fails(&e, "connector.install", json!({"github": "acme/sample"})).contains("already installed"));

    // Latest moves on: outdated, preview, switch with resync.
    assert_eq!(call(&e, "connector.outdated", json!({}))["updates"], json!([]));
    fake.redirect("/gh/acme/sample/releases/latest", "/gh/acme/sample/releases/tag/v1.1.0");
    let o = call(&e, "connector.outdated", json!({}));
    assert_eq!(o["updates"][0]["available"], "1.1.0", "{o}");
    seed_doc_and_state(&e);
    let pv = call(&e, "connector.update", json!({"id": ID, "dry_run": true}));
    assert_eq!(pv["status"], "preview");
    assert_eq!(pv["preview"]["resync"], json!(["sync_version_changed"]), "{pv}");
    assert_eq!(e.custom_count(ID), 1, "a preview changes nothing");
    let u = call(&e, "connector.update", json!({"id": ID}));
    assert_eq!((u["status"].as_str(), u["to"].as_str(), &u["resynced"]), (Some("updated"), Some("1.1.0"), &json!(true)), "{u}");
    assert_eq!(e.custom_count(ID), 0);
    assert_eq!(record(&e)["last_state"], Value::Null);
    assert!(code.join("1.1.0/main.ts").is_file() && !code.join("1.0.0").exists());
    assert_eq!(call(&e, "connector.update", json!({"id": ID}))["status"], "current");
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn npm_packages() {
    let fake = serve();
    let main = std::fs::read(common::sample_dir().join("main.ts")).unwrap();
    let mut versions = serde_json::Map::new();
    for (v, sync, deprecated) in [("0.9.0", None, None), ("1.0.0", None, None), ("1.1.0", Some(2), None), ("1.1.5", Some(2), Some("broken")), ("1.2.0-beta.1", Some(2), None)] {
        let gety = sample_manifest(v, sync);
        let pkg = serde_json::to_vec(&json!({"name": "@acme/sample", "version": v, "gety": gety})).unwrap();
        let tgz = tgz_of(&[("package.json", &pkg), ("main.ts", &main)]);
        let path = format!("/npm/tarballs/sample-{v}.tgz");
        let integrity = format!("sha512-{}", hash::base64_encode(&hash::sha512(&tgz)));
        fake.put(&path, tgz);
        let mut info = json!({"name": "@acme/sample", "version": v, "gety": gety, "dist": {"tarball": format!("{}{path}", fake.base), "integrity": integrity}});
        if let Some(d) = deprecated {
            info["deprecated"] = json!(d);
        }
        versions.insert(v.to_string(), info);
    }
    fake.put("/npm/@acme%2fsample", serde_json::to_vec(&json!({"name": "@acme/sample", "dist-tags": {"latest": "1.0.0"}, "versions": versions})).unwrap());

    // A tarball whose package.json disagrees with the registry, and one with a wrong digest.
    let gety = sample_manifest("1.0.0", None);
    let mut other = gety.clone();
    other["permissions"] = json!({"net": ["*"]});
    let tgz = tgz_of(&[("package.json", &serde_json::to_vec(&json!({"name": "@acme/swap", "version": "1.0.0", "gety": other})).unwrap()), ("main.ts", &main)]);
    let integrity = format!("sha512-{}", hash::base64_encode(&hash::sha512(&tgz)));
    fake.put("/npm/tarballs/swap.tgz", tgz);
    let dist = |t: &str, i: &str| json!({"tarball": format!("{}/npm/tarballs/{t}", fake.base), "integrity": i});
    fake.put("/npm/@acme%2fswap", serde_json::to_vec(&json!({"dist-tags": {"latest": "1.0.0"}, "versions": {"1.0.0": {"gety": gety, "dist": dist("swap.tgz", &integrity)}}})).unwrap());
    let wrong = format!("sha512-{}", hash::base64_encode(&[0u8; 64]));
    fake.put("/npm/@acme%2fbad", serde_json::to_vec(&json!({"dist-tags": {"latest": "1.0.0"}, "versions": {"1.0.0": {"gety": gety, "dist": dist("sample-1.0.0.tgz", &wrong)}}})).unwrap());

    let (base, e, _c) = setup("npm", &fake);
    let code = base.join("profile/data/connectors").join(ID).join("code");

    let p = call(&e, "connector.install", json!({"npm": "https://www.npmjs.com/package/@acme/sample", "dry_run": true}));
    assert_eq!((p["version"].as_str(), &p["origin"]), (Some("1.0.0"), &json!({"type": "npm", "package": "@acme/sample"})), "{p}");
    assert!(fails(&e, "connector.install", json!({"npm": "@acme/swap"})).contains("differs"));
    assert!(fails(&e, "connector.install", json!({"npm": "@acme/bad"})).contains("SHA-512 mismatch"));
    assert!(fails(&e, "connector.install", json!({"npm": "@acme/sample@3.0.0"})).contains("3.0.0"));
    assert!(e.sources().is_empty());

    let r = call(&e, "connector.install", json!({"npm": "@acme/sample"}));
    assert_eq!(r["version"], "1.0.0", "{r}");
    assert!(code.join("1.0.0/package.json").is_file() && code.join("1.0.0/main.ts").is_file());
    let o = call(&e, "connector.outdated", json!({}));
    assert_eq!(o["updates"][0]["available"], "1.1.0", "deprecated and pre-release versions are skipped: {o}");
    let vs = call(&e, "connector.versions", json!({"id": ID}));
    let list = vs["versions"].as_array().unwrap();
    assert_eq!(list.len(), 5);
    assert!(list.iter().any(|v| v["version"] == "1.1.5" && v["deprecated"] == "broken"));
    assert!(list.iter().any(|v| v["version"] == "1.0.0" && v["current"] == true));
    assert!(list.iter().any(|v| v["version"] == "1.1.0" && v["update"] == true));

    // An upgrade with the same sync format keeps documents and state …
    seed_doc_and_state(&e);
    let u = call(&e, "connector.update", json!({"id": ID, "version": "1.2.0-beta.1", "dry_run": true}));
    assert_eq!(u["preview"]["resync"], json!(["sync_version_changed"]));
    // … a downgrade always resyncs.
    let u = call(&e, "connector.update", json!({"id": ID, "version": "0.9.0"}));
    assert_eq!((u["to"].as_str(), &u["resynced"]), (Some("0.9.0"), &json!(true)), "{u}");
    assert_eq!(u["preview"]["resync"], json!(["downgrade"]));
    assert_eq!(e.custom_count(ID), 0);
    assert!(code.join("0.9.0/main.ts").is_file() && !code.join("1.0.0").exists());
    assert_eq!(record(&e)["version"], "0.9.0");
    seed_doc_and_state(&e);
    let u = call(&e, "connector.update", json!({"id": ID, "version": "1.0.0"}));
    assert_eq!(u["resynced"], false, "{u}");
    assert_eq!(e.custom_count(ID), 1);
    assert_eq!(record(&e)["last_state"], json!({"round": 7}));

    assert_eq!(call(&e, "connector.remove", json!({"id": ID}))["removed"], true);
    assert!(!code.exists());
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn local_folder_validation() {
    let fake = serve();
    let (base, e, _c) = setup("local", &fake);
    let dir = base.join("broken");
    std::fs::create_dir_all(&dir).unwrap();
    assert!(fails(&e, "connector.install", json!({"path": dir})).contains("manifest file not found"));
    let mut m = sample_manifest("1.0.0", None);
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&m).unwrap()).unwrap();
    assert!(fails(&e, "connector.install", json!({"path": dir})).contains("entry"));
    std::fs::write(dir.join("main.ts"), b"export default class {}").unwrap();
    m["config"]["fields"][0]["required"] = json!(true);
    m["config"]["fields"][0]["default_value"] = Value::Null;
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&m).unwrap()).unwrap();
    let p = call(&e, "connector.install", json!({"path": dir, "dry_run": true}));
    assert_eq!(p["needs_input"], json!(["topic"]));
    assert!(fails(&e, "connector.install", json!({"path": dir})).contains("settings to fill in"));
    assert!(fails(&e, "connector.install", json!({"path": dir, "set": {"nope": 1}})).contains("not declared"));
    let r = call(&e, "connector.install", json!({"path": dir, "set": {"topic": "x"}}));
    assert_eq!(r["origin"]["type"], "local_folder");
    assert!(fails(&e, "connector.update", json!({"id": ID})).contains("nothing to update"));
    assert!(fails(&e, "connector.install", json!({"path": dir, "github": "a/b"})).contains("exactly one"));
    e.stop();
    let _ = std::fs::remove_dir_all(base);
}
