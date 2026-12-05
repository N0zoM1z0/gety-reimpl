//! EPUB 2/3: spine-order XHTML converted to Markdown, one page per spine
//! item (`number` is the 1-based spine position).

use std::collections::HashMap;
use std::io::{Read, Seek};

use quick_xml::events::Event;

use crate::error::{Error, Result};
use crate::md::Md;
use crate::package::{Package, resolve};
use crate::{Extracted, Kind, Options, html, xml};

struct Item {
    href: String,
    media: String,
}

pub(crate) fn extract<R: Read + Seek>(pkg: &mut Package<R>, opts: &Options) -> Result<Extracted> {
    let mut opf = None;
    if let Some(mut rd) = pkg.xml("META-INF/container.xml")? {
        let mut buf = Vec::new();
        while let Some(ev) = xml::next(&mut rd, &mut buf)? {
            if let Event::Start(e) | Event::Empty(e) = &ev {
                if xml::local(e.name().as_ref()) == b"rootfile" {
                    opf = xml::attr(e, b"full-path");
                    break;
                }
            }
        }
    }
    let opf = match opf {
        Some(p) => resolve("", &p),
        None => pkg
            .names()
            .into_iter()
            .find(|n| n.to_ascii_lowercase().ends_with(".opf"))
            .ok_or_else(|| Error::Malformed("EPUB without a package document".into()))?,
    };
    let mut manifest: HashMap<String, Item> = HashMap::new();
    let mut spine: Vec<String> = Vec::new();
    let mut title: Option<String> = None;
    {
        let Some(mut rd) = pkg.xml(&opf)? else {
            return Err(Error::Malformed(format!("missing package document {opf}")));
        };
        let mut buf = Vec::new();
        let mut in_title = false;
        let mut t = String::new();
        while let Some(ev) = xml::next(&mut rd, &mut buf)? {
            match &ev {
                Event::Start(e) | Event::Empty(e) => match xml::local(e.name().as_ref()) {
                    b"item" => {
                        if let (Some(id), Some(href)) = (xml::attr(e, b"id"), xml::attr(e, b"href"))
                        {
                            let media = xml::attr(e, b"media-type").unwrap_or_default();
                            if manifest.len() < 100_000 {
                                manifest.insert(
                                    id,
                                    Item {
                                        href: resolve(&opf, &href),
                                        media,
                                    },
                                );
                            }
                        }
                    }
                    b"itemref" => {
                        if let Some(id) = xml::attr(e, b"idref") {
                            if spine.len() < 100_000 {
                                spine.push(id);
                            }
                        }
                    }
                    b"title" if title.is_none() && matches!(ev, Event::Start(_)) => in_title = true,
                    _ => {}
                },
                Event::End(e) if in_title && xml::local(e.name().as_ref()) == b"title" => {
                    in_title = false;
                    let s = t.split_whitespace().collect::<Vec<_>>().join(" ");
                    if !s.is_empty() {
                        title = Some(s);
                    }
                }
                ev if in_title => {
                    if let Some(s) = xml::event_text(ev) {
                        t.push_str(&s);
                    }
                }
                _ => {}
            }
        }
    }
    let encrypted = encrypted_resources(pkg)?;
    let mut md = Md::new(opts.max_bytes);
    for (i, id) in spine.iter().enumerate() {
        let Some(item) = manifest.get(id) else {
            continue;
        };
        let media = item.media.to_ascii_lowercase();
        let lower = item.href.to_ascii_lowercase();
        let is_html = media.contains("html")
            || (media.is_empty()
                && (lower.ends_with(".xhtml")
                    || lower.ends_with(".html")
                    || lower.ends_with(".htm")));
        if !is_html {
            continue;
        }
        if encrypted.iter().any(|e| e == &item.href) {
            return Err(Error::Encrypted);
        }
        md.begin_page(i as u32 + 1);
        if let Some(data) = pkg.read(&item.href)? {
            let src = html::decode_bytes(&data);
            html::convert(&src, &mut md);
        }
        md.end_page();
        if md.is_full() {
            break;
        }
    }
    Ok(crate::finish_md(md, Kind::Epub, title))
}

/// Resources listed in `META-INF/encryption.xml` with a real cipher (font
/// obfuscation algorithms are ignored).
fn encrypted_resources<R: Read + Seek>(pkg: &mut Package<R>) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let Some(mut rd) = pkg.xml("META-INF/encryption.xml")? else {
        return Ok(out);
    };
    let mut buf = Vec::new();
    let mut obfuscation = false;
    while let Some(ev) = xml::next(&mut rd, &mut buf)? {
        if let Event::Start(e) | Event::Empty(e) = &ev {
            match xml::local(e.name().as_ref()) {
                b"EncryptedData" => obfuscation = false,
                b"EncryptionMethod" => {
                    let alg = xml::attr(e, b"Algorithm").unwrap_or_default();
                    obfuscation = alg.contains("idpf.org/2008/embedding")
                        || alg.contains("ns.adobe.com/pdf/enc#RC");
                }
                b"CipherReference" if !obfuscation => {
                    if let Some(uri) = xml::attr(e, b"URI") {
                        out.push(resolve("", &uri));
                    }
                }
                _ => {}
            }
        }
    }
    Ok(out)
}
