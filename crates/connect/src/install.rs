//! Where connector code comes from: a linked local folder, a GitHub
//! Release (two assets, never the API) or an npm package (the `gety`
//! object of `package.json`). Resolving a source reads only the manifest
//! (the preview); fetching downloads, verifies and unpacks the code.

use crate::archive::{self, Limits, MAX_PACKAGE_BYTES};
use crate::manifest::{APP_VERSION, Manifest};
use crate::semver::Version;
use gy_net::{Client, Expect, hash};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Default npm registries, tried in order (npmmirror as the fallback).
pub const NPM_REGISTRIES: &[&str] = &["https://registry.npmjs.org", "https://registry.npmmirror.com"];

/// Where an installed connector came from (`extra.origin`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Origin {
    LocalFolder { path: String },
    Github { repo: String, tag: String },
    Npm { package: String },
}

/// What the user asked to install.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    Local(PathBuf),
    Github { repo: String, tag: Option<String> },
    Npm { package: String, version: Option<String> },
}

impl Source {
    /// `owner/repo`, `https://github.com/owner/repo[.git]` or a Release
    /// link `…/releases/tag/<tag>`; `version` is a tag or a version.
    pub fn github(input: &str, version: Option<&str>) -> Result<Source, String> {
        let s = input.trim().trim_end_matches('/');
        let path = match s.split_once("://") {
            Some((_, rest)) => {
                let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
                if !host.eq_ignore_ascii_case("github.com") && !host.eq_ignore_ascii_case("www.github.com") {
                    return Err(format!("{input} is not a github.com link"));
                }
                path
            }
            None => s.strip_prefix("github.com/").unwrap_or(s),
        };
        let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
        if parts.len() < 2 {
            return Err(format!("expected owner/repo, a repository link or a Release link, got {input}"));
        }
        let (owner, repo) = (parts[0], parts[1].trim_end_matches(".git"));
        let ok = |x: &str| !x.is_empty() && x.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b));
        if !ok(owner) || !ok(repo) {
            return Err(format!("{owner}/{repo} is not a GitHub repository name"));
        }
        let mut tag = match &parts[2..] {
            [] => None,
            ["releases"] | ["releases", "latest"] => None,
            ["releases", "tag", t] => Some(t.to_string()),
            _ => return Err(format!("{input} is not a repository or Release link")),
        };
        if let Some(v) = version.filter(|v| !v.trim().is_empty()) {
            tag = Some(v.trim().to_string());
        }
        Ok(Source::Github { repo: format!("{owner}/{repo}"), tag })
    }

    /// `name`, `@scope/name`, `name@1.2.0` or an npmjs.com package link
    /// (`…/package/<name>[/v/<version>]`); `version` must be exact.
    pub fn npm(input: &str, version: Option<&str>) -> Result<Source, String> {
        let s = input.trim().trim_end_matches('/');
        let (name, mut ver) = if let Some((_, rest)) = s.split_once("://") {
            let rest = rest.split(['?', '#']).next().unwrap_or("");
            let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
            if !host.ends_with("npmjs.com") {
                return Err(format!("{input} is not an npmjs.com package link"));
            }
            let path = path.strip_prefix("package/").ok_or_else(|| format!("{input} is not an npmjs.com package link"))?;
            match path.split_once("/v/") {
                Some((n, v)) => (n.to_string(), Some(v.to_string())),
                None => (path.to_string(), None),
            }
        } else {
            // The version separator is the last `@` that is not the scope's.
            match s[1..].rfind('@').map(|i| i + 1) {
                Some(i) => (s[..i].to_string(), Some(s[i + 1..].to_string())),
                None => (s.to_string(), None),
            }
        };
        if let Some(v) = version.filter(|v| !v.trim().is_empty()) {
            ver = Some(v.trim().to_string());
        }
        if let Some(v) = &ver {
            let v = v.strip_prefix('v').unwrap_or(v);
            if Version::parse(v).is_none() {
                return Err(format!("{v} is not an exact version; dist-tags and ranges are not supported"));
            }
            ver = Some(v.to_string());
        }
        if !valid_npm_name(&name) {
            return Err(format!("{name} is not an npm package name"));
        }
        Ok(Source::Npm { package: name, version: ver })
    }
}

fn valid_npm_name(n: &str) -> bool {
    let ok = |p: &str| !p.is_empty() && !p.starts_with('.') && p.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-_.~".contains(&b));
    match n.strip_prefix('@') {
        Some(rest) => rest.split_once('/').is_some_and(|(s, p)| ok(s) && ok(p)),
        None => ok(n) && n.len() <= 214,
    }
}

/// Endpoints (overridable for tests and mirrors).
#[derive(Clone, Debug)]
pub struct Endpoints {
    pub github: String,
    pub npm: Vec<String>,
}

impl Default for Endpoints {
    fn default() -> Self {
        Endpoints::from_env()
    }
}

impl Endpoints {
    /// `GY_GITHUB_URL` and `GY_NPM_REGISTRY` (comma-separated) override
    /// the defaults.
    pub fn from_env() -> Endpoints {
        let github = std::env::var("GY_GITHUB_URL").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| "https://github.com".into());
        let npm = std::env::var("GY_NPM_REGISTRY")
            .ok()
            .filter(|v| !v.is_empty())
            .map(|v| v.split(',').map(|s| s.trim().trim_end_matches('/').to_string()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_else(|| NPM_REGISTRIES.iter().map(|s| s.to_string()).collect());
        Endpoints { github: github.trim_end_matches('/').to_string(), npm }
    }
}

/// A source resolved to one version, with its manifest (the preview).
#[derive(Clone, Debug)]
pub struct Resolved {
    pub manifest: Manifest,
    pub kind: Resolution,
}

#[derive(Clone, Debug)]
pub enum Resolution {
    Local { path: PathBuf },
    Github { repo: String, tag: String, manifest_bytes: Vec<u8> },
    Npm { package: String, version: String, tarball: String, integrity: [u8; 64], deprecated: Option<String> },
}

impl Resolved {
    pub fn origin(&self) -> Origin {
        match &self.kind {
            Resolution::Local { path } => Origin::LocalFolder { path: path.to_string_lossy().into_owned() },
            Resolution::Github { repo, tag, .. } => Origin::Github { repo: repo.clone(), tag: tag.clone() },
            Resolution::Npm { package, .. } => Origin::Npm { package: package.clone() },
        }
    }
}

/// Read a connector folder's manifest (`manifest.json`, or the `gety`
/// object of `package.json` for npm packages).
pub fn read_manifest(dir: &Path, npm: bool) -> Result<Manifest, String> {
    if npm {
        let p = dir.join("package.json");
        let bytes = std::fs::read(&p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
        let pkg: Value = serde_json::from_slice(&bytes).map_err(|e| format!("package.json is not valid JSON: {e}"))?;
        let gety = pkg.get("gety").filter(|g| g.is_object()).ok_or("package.json has no `gety` manifest object")?;
        return Manifest::from_value(gety.clone());
    }
    let p = dir.join("manifest.json");
    let bytes = std::fs::read(&p).map_err(|e| if e.kind() == std::io::ErrorKind::NotFound { format!("manifest file not found: {}", p.display()) } else { format!("failed to read manifest: {e}") })?;
    Manifest::parse(&bytes)
}

/// Resolve a source to a version and its manifest, downloading nothing
/// but the manifest (GitHub) or the registry metadata (npm).
pub fn resolve(client: &Client, ep: &Endpoints, source: &Source) -> Result<Resolved, String> {
    match source {
        Source::Local(dir) => {
            let dir = std::fs::canonicalize(dir).map_err(|e| format!("cannot open {}: {e}", dir.display()))?;
            let dir = strip_verbatim(dir);
            if !dir.is_dir() {
                return Err(format!("{} is not a folder", dir.display()));
            }
            let manifest = read_manifest(&dir, false)?;
            let entry = dir.join(&manifest.entry);
            if !entry.is_file() {
                return Err(format!("the manifest's entry {} does not exist", entry.display()));
            }
            Ok(Resolved { manifest, kind: Resolution::Local { path: dir } })
        }
        Source::Github { repo, tag } => {
            let tag = match tag {
                Some(t) => t.clone(),
                None => latest_github_tag(client, ep, repo)?,
            };
            // A version given without `v` may be tagged with one, and vice versa.
            let mut tags = vec![tag.clone()];
            if let Some(t) = tag.strip_prefix('v') {
                tags.push(t.to_string());
            } else {
                tags.push(format!("v{tag}"));
            }
            let mut last = String::new();
            for t in tags {
                let url = format!("{}/{repo}/releases/download/{t}/manifest.json", ep.github);
                match client.get_bytes(&url, 1 << 20) {
                    Ok(bytes) => {
                        let manifest = Manifest::parse(&bytes)?;
                        let v = manifest.version.to_string();
                        if t != v && t != format!("v{v}") {
                            return Err(format!("Release {t} carries manifest version {v}; the tag must be the version, optionally prefixed with v"));
                        }
                        return Ok(Resolved { manifest, kind: Resolution::Github { repo: repo.clone(), tag: t, manifest_bytes: bytes } });
                    }
                    Err(e) if e.is_not_found() => last = format!("{repo} has no Release {t} with a manifest.json asset"),
                    Err(e) => return Err(format!("downloading manifest.json of {repo} {t}: {e}")),
                }
            }
            Err(last)
        }
        Source::Npm { package, version } => {
            let (meta, registry) = npm_metadata(client, ep, package, version.as_deref())?;
            let version = match version {
                Some(v) => v.clone(),
                None => meta.pointer("/dist-tags/latest").and_then(Value::as_str).ok_or_else(|| format!("{package} has no `latest` dist-tag"))?.to_string(),
            };
            let info = meta.pointer(&format!("/versions/{}", version.replace('~', "~0").replace('/', "~1"))).ok_or_else(|| format!("{package} has no version {version} on {registry}"))?;
            npm_resolved(package, &version, info)
        }
    }
}

fn npm_resolved(package: &str, version: &str, info: &Value) -> Result<Resolved, String> {
    let gety = info.get("gety").filter(|g| g.is_object()).ok_or_else(|| format!("{package}@{version} has no `gety` manifest object in its package.json"))?;
    let manifest = Manifest::from_value(gety.clone())?;
    let pv = Version::parse(version).ok_or_else(|| format!("{package} version {version} is not SemVer"))?;
    if manifest.version != pv {
        return Err(format!("gety.version {} does not equal the package version {version}", manifest.version));
    }
    let tarball = info.pointer("/dist/tarball").and_then(Value::as_str).ok_or_else(|| format!("{package}@{version} lists no tarball"))?.to_string();
    let integrity = info.pointer("/dist/integrity").and_then(Value::as_str).and_then(hash::sri_sha512).ok_or_else(|| format!("the registry lists no sha512 integrity for {package}@{version}"))?;
    let deprecated = info.get("deprecated").and_then(Value::as_str).map(str::to_string);
    Ok(Resolved { manifest, kind: Resolution::Npm { package: package.to_string(), version: version.to_string(), tarball, integrity, deprecated } })
}

/// The tag of the Release GitHub marks as Latest, from the redirect of
/// `/releases/latest` (no API call).
fn latest_github_tag(client: &Client, ep: &Endpoints, repo: &str) -> Result<String, String> {
    let url = format!("{}/{repo}/releases/latest", ep.github);
    let loc = client.redirect_target(&url).map_err(|e| if e.is_not_found() { format!("{repo} was not found on GitHub") } else { format!("finding the latest Release of {repo}: {e}") })?;
    let loc = loc.ok_or_else(|| format!("{repo} has no published Release"))?;
    let tag = loc.split("/releases/tag/").nth(1).map(|t| t.split(['?', '#']).next().unwrap_or("")).filter(|t| !t.is_empty());
    tag.map(|t| t.to_string()).ok_or_else(|| format!("{repo} has no published Release"))
}

/// The registry document of a package (and which registry answered).
/// A registry that fails, lacks the package or lacks the wanted version
/// makes way for the next.
pub fn npm_metadata(client: &Client, ep: &Endpoints, package: &str, version: Option<&str>) -> Result<(Value, String), String> {
    let mut errors = Vec::new();
    for reg in &ep.npm {
        let url = format!("{reg}/{}", package.replacen('/', "%2f", 1));
        match client.get(&url, &[("Accept", "application/json")]).and_then(|r| r.bytes(64 << 20)) {
            Ok(bytes) => {
                let Ok(v) = serde_json::from_slice::<Value>(&bytes) else {
                    errors.push(format!("{reg}: the metadata is not valid JSON"));
                    continue;
                };
                if let Some(ver) = version
                    && v.pointer(&format!("/versions/{ver}")).is_none()
                {
                    errors.push(format!("{reg}: no version {ver}"));
                    continue;
                }
                return Ok((v, reg.clone()));
            }
            Err(e) if e.is_not_found() => errors.push(format!("{reg}: {package} not found")),
            Err(e) => errors.push(format!("{reg}: {e}")),
        }
    }
    Err(format!("npm registry unavailable for {package} ({})", errors.join("; ")))
}

/// Code fetched into a directory of its own.
#[derive(Clone, Debug)]
pub struct Fetched {
    pub code_dir: PathBuf,
    /// `sha256:<hex>` of the downloaded package (none for local folders).
    pub digest: Option<String>,
}

/// Download, verify and unpack the code of `r` into `dest` (replaced).
/// Local folders are linked: their path is returned as is.
pub fn fetch(client: &Client, ep: &Endpoints, r: &Resolved, dest: &Path) -> Result<Fetched, String> {
    let (staging, pkg) = match &r.kind {
        Resolution::Local { path } => return Ok(Fetched { code_dir: path.clone(), digest: None }),
        _ => (sibling(dest, ".staging"), sibling(dest, ".download")),
    };
    let _ = std::fs::remove_dir_all(&staging);
    let _ = std::fs::remove_file(&pkg);
    let result = (|| -> Result<String, String> {
        match &r.kind {
            Resolution::Local { .. } => unreachable!(),
            Resolution::Github { repo, tag, manifest_bytes } => {
                let base = format!("{}/{repo}/releases/download/{tag}", ep.github);
                let zip_url = format!("{base}/{}-{}.zip", r.manifest.id, r.manifest.version);
                let d = client
                    .download(&zip_url, &pkg, &Expect { max_size: Some(MAX_PACKAGE_BYTES), ..Default::default() }, &mut |_| {})
                    .map_err(|e| format!("downloading {zip_url}: {e}"))?;
                archive::extract_zip(&pkg, &staging, Limits::default())?;
                // The asset again: what the user reviewed must be what runs.
                let again = client.get_bytes(&format!("{base}/manifest.json"), 1 << 20).map_err(|e| format!("downloading manifest.json again: {e}"))?;
                let packaged = std::fs::read(staging.join("manifest.json")).map_err(|_| "the code package has no manifest.json at its root".to_string())?;
                if again != *manifest_bytes || packaged != *manifest_bytes {
                    return Err("the code package's manifest.json is not byte-for-byte identical to the Release's manifest.json asset".into());
                }
                let m = Manifest::parse(&packaged)?;
                if m.id != r.manifest.id || m.version != r.manifest.version {
                    return Err("the code package's id or version differs from the reviewed one".into());
                }
                Ok(format!("sha256:{}", hash::hex(&d.sha256)))
            }
            Resolution::Npm { package, version, tarball, integrity, .. } => {
                let d = client
                    .download(tarball, &pkg, &Expect { sha512: Some(*integrity), max_size: Some(MAX_PACKAGE_BYTES), ..Default::default() }, &mut |_| {})
                    .map_err(|e| format!("downloading {package}@{version}: {e}"))?;
                archive::extract_npm_tgz(&pkg, &staging, Limits::default())?;
                let packaged: Value = serde_json::from_slice(&std::fs::read(staging.join("package.json")).map_err(|_| "the tarball has no package.json".to_string())?)
                    .map_err(|e| format!("the tarball's package.json is not valid JSON: {e}"))?;
                if packaged.get("gety") != Some(&r.manifest.json) {
                    return Err("the tarball's `gety` manifest differs from the one the registry lists".into());
                }
                Ok(format!("sha256:{}", hash::hex(&d.sha256)))
            }
        }
    })();
    let _ = std::fs::remove_file(&pkg);
    let digest = match result {
        Ok(d) => d,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    let entry = staging.join(&r.manifest.entry);
    if !entry.is_file() {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(format!("the package has no entry file {}", r.manifest.entry));
    }
    if dest.exists() {
        std::fs::remove_dir_all(dest).map_err(|e| format!("replace {}: {e}", dest.display()))?;
    }
    std::fs::rename(&staging, dest).map_err(|e| format!("install {}: {e}", dest.display()))?;
    Ok(Fetched { code_dir: dest.to_path_buf(), digest: Some(digest) })
}

fn sibling(p: &Path, suffix: &str) -> PathBuf {
    let mut s = p.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

/// `\\?\C:\x` → `C:\x` (canonicalize on Windows adds the prefix).
fn strip_verbatim(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\")
        && !rest.starts_with("UNC\\")
    {
        return PathBuf::from(rest);
    }
    p
}

/// A version offered as an update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub version: String,
    pub deprecated: Option<String>,
    pub compatible: bool,
}

/// Every published version of an npm package with its standing.
pub fn npm_versions(meta: &Value) -> Vec<Candidate> {
    let mut out: Vec<(Version, Candidate)> = meta
        .get("versions")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(k, info)| {
            let v = Version::parse(k)?;
            let compatible = info
                .pointer("/gety/min_gety_app_version")
                .and_then(Value::as_str)
                .and_then(Version::parse)
                .is_some_and(|m| m.precedence(&APP_VERSION).is_le());
            let deprecated = info.get("deprecated").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
            Some((v, Candidate { version: k.clone(), deprecated, compatible: compatible && info.get("gety").is_some() }))
        })
        .collect();
    out.sort_by(|a, b| a.0.precedence(&b.0));
    out.into_iter().map(|(_, c)| c).collect()
}

/// The update for `current`: the highest version above it that is not a
/// pre-release, not deprecated and runs on this app.
pub fn npm_update(meta: &Value, current: &Version) -> Option<String> {
    npm_versions(meta)
        .into_iter()
        .filter(|c| c.compatible && c.deprecated.is_none())
        .filter_map(|c| Version::parse(&c.version).map(|v| (v, c.version)))
        .filter(|(v, _)| !v.is_prerelease() && v.precedence(current).is_gt())
        .max_by(|a, b| a.0.precedence(&b.0))
        .map(|(_, s)| s)
}

/// Resolve an npm version from already-fetched metadata.
pub fn npm_resolve_in(meta: &Value, package: &str, version: &str) -> Result<Resolved, String> {
    let info = meta.pointer(&format!("/versions/{version}")).ok_or_else(|| format!("{package} has no version {version}"))?;
    npm_resolved(package, version, info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn github_inputs() {
        let g = |i: &str, v: Option<&str>| Source::github(i, v);
        assert_eq!(g("acme/notes", None).unwrap(), Source::Github { repo: "acme/notes".into(), tag: None });
        assert_eq!(g("https://github.com/acme/notes.git", None).unwrap(), Source::Github { repo: "acme/notes".into(), tag: None });
        assert_eq!(g("https://github.com/acme/notes/releases/tag/v1.2.0", None).unwrap(), Source::Github { repo: "acme/notes".into(), tag: Some("v1.2.0".into()) });
        assert_eq!(g("acme/notes", Some("1.3.0")).unwrap(), Source::Github { repo: "acme/notes".into(), tag: Some("1.3.0".into()) });
        assert!(g("acme", None).is_err());
        assert!(g("https://gitlab.com/acme/notes", None).is_err());
        assert!(g("https://github.com/acme/notes/tree/main", None).is_err());
    }

    #[test]
    fn npm_inputs() {
        let n = |i: &str, v: Option<&str>| Source::npm(i, v);
        assert_eq!(n("gety-linear", None).unwrap(), Source::Npm { package: "gety-linear".into(), version: None });
        assert_eq!(n("@acme/gety-linear@1.3.0-beta.1", None).unwrap(), Source::Npm { package: "@acme/gety-linear".into(), version: Some("1.3.0-beta.1".into()) });
        assert_eq!(n("@acme/gety-linear", Some("1.2.0")).unwrap(), Source::Npm { package: "@acme/gety-linear".into(), version: Some("1.2.0".into()) });
        assert_eq!(
            n("https://www.npmjs.com/package/@acme/gety-linear/v/1.3.0", None).unwrap(),
            Source::Npm { package: "@acme/gety-linear".into(), version: Some("1.3.0".into()) }
        );
        assert_eq!(n("https://www.npmjs.com/package/x", None).unwrap(), Source::Npm { package: "x".into(), version: None });
        assert!(n("x@latest", None).unwrap_err().contains("not an exact version"));
        assert!(n("x@^1.2.0", None).is_err());
        assert!(n("Bad Name", None).is_err());
    }

    #[test]
    fn npm_update_rules() {
        let gety = |min: &str| json!({"min_gety_app_version": min});
        let meta = json!({"versions": {
            "1.0.0": {"gety": gety("0.7.0")},
            "1.1.0": {"gety": gety("0.7.0"), "deprecated": "broken"},
            "1.2.0": {"gety": gety("0.7.0")},
            "1.3.0-beta.1": {"gety": gety("0.7.0")},
            "2.0.0": {"gety": gety("9.0.0")},
            "1.2.5": {}
        }});
        let cur = Version::parse("1.0.0").unwrap();
        assert_eq!(npm_update(&meta, &cur).as_deref(), Some("1.2.0"));
        assert_eq!(npm_update(&meta, &Version::parse("1.2.0").unwrap()), None);
        let all = npm_versions(&meta);
        assert_eq!(all.iter().map(|c| c.version.as_str()).collect::<Vec<_>>(), ["1.0.0", "1.1.0", "1.2.0", "1.2.5", "1.3.0-beta.1", "2.0.0"]);
        assert!(!all[5].compatible);
    }
}
