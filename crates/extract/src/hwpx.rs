//! Hancom HWPX (OWPML): zip + XML. Sections are read in the order of the
//! package manifest's spine (`Contents/content.hpf`), falling back to
//! `Contents/section<N>.xml` by number. Paragraphs, tables, tabs and line
//! breaks are kept; text boxes and notes nested inside a paragraph are
//! written as their own blocks before it.

use std::collections::HashMap;
use std::io::{Read, Seek};

use quick_xml::events::Event;

use crate::error::{Error, Result};
use crate::md::{BlockStyle, Md, Saved};
use crate::package::{Package, XmlReader, resolve};
use crate::{Extracted, Kind, Options, xml};

fn sections<R: Read + Seek>(pkg: &mut Package<R>) -> Result<(Vec<String>, Option<String>)> {
    let manifest = "Contents/content.hpf";
    let mut items: HashMap<String, String> = HashMap::new();
    let mut spine: Vec<String> = Vec::new();
    let mut title = None;
    if let Some(mut rd) = pkg.xml(manifest)? {
        let mut buf = Vec::new();
        let mut in_title = false;
        let mut t = String::new();
        while let Some(ev) = xml::next(&mut rd, &mut buf)? {
            match &ev {
                Event::Start(e) | Event::Empty(e) => match xml::local(e.name().as_ref()) {
                    b"item" => {
                        if let (Some(id), Some(href)) = (xml::attr(e, b"id"), xml::attr(e, b"href"))
                        {
                            // HWPX writers use package-root paths; accept
                            // manifest-relative ones too.
                            items.insert(id, href);
                        }
                    }
                    b"itemref" => {
                        if let Some(id) = xml::attr(e, b"idref") {
                            spine.push(id);
                        }
                    }
                    b"title" if matches!(ev, Event::Start(_)) => in_title = true,
                    _ => {}
                },
                Event::End(e) if in_title && xml::local(e.name().as_ref()) == b"title" => {
                    in_title = false;
                    let s = t.split_whitespace().collect::<Vec<_>>().join(" ");
                    if !s.is_empty() && title.is_none() {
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
    let mut parts: Vec<String> = Vec::new();
    for href in spine.iter().filter_map(|id| items.get(id)) {
        if !href.to_ascii_lowercase().contains("section") {
            continue;
        }
        let rooted = resolve("", href);
        let relative = resolve(manifest, href);
        if pkg.index(&rooted).is_some() {
            parts.push(rooted);
        } else if pkg.index(&relative).is_some() {
            parts.push(relative);
        }
    }
    if parts.is_empty() {
        let mut found: Vec<(u32, String)> = pkg
            .names()
            .into_iter()
            .filter_map(|n| {
                let num = n
                    .strip_prefix("Contents/section")?
                    .strip_suffix(".xml")?
                    .parse()
                    .ok()?;
                Some((num, n))
            })
            .collect();
        found.sort();
        parts = found.into_iter().map(|(_, n)| n).collect();
    }
    Ok((parts, title))
}

fn convert(mut rd: XmlReader<'_>, md: &mut Md) -> Result<()> {
    let mut buf = Vec::new();
    let mut in_t = 0u32;
    let mut skip = 0u32;
    let mut saved: Vec<Saved> = Vec::new();
    while let Some(ev) = xml::next(&mut rd, &mut buf)? {
        match &ev {
            Event::Start(e) | Event::Empty(e) => {
                let empty = matches!(ev, Event::Empty(_));
                if skip > 0 {
                    if !empty {
                        skip += 1;
                    }
                    continue;
                }
                match xml::local(e.name().as_ref()) {
                    b"t" if !empty => in_t += 1,
                    b"tab" => md.tab(),
                    b"lineBreak" => md.line_break(),
                    b"nbSpace" | b"fwSpace" => md.text_raw(" "),
                    b"hyphen" => md.text_raw("-"),
                    b"tbl" | b"drawText" | b"footNote" | b"endNote" if !empty => {
                        if saved.len() < 16 {
                            saved.push(md.push_context());
                            if xml::local(e.name().as_ref()) == b"tbl" {
                                md.table_start();
                            }
                        } else {
                            skip = 1;
                        }
                    }
                    b"tr" if !empty => md.row_start(),
                    b"tc" if !empty => md.cell_start(1),
                    b"cellSpan" => {
                        let span = xml::attr(e, b"colSpan")
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(1);
                        md.cell_span(span);
                    }
                    b"secPr" | b"colPr" | b"linesegarray" | b"shapeComment" | b"fieldBegin"
                    | b"pic"
                        if !empty =>
                    {
                        skip = 1
                    }
                    _ => {}
                }
            }
            Event::End(e) => {
                if skip > 0 {
                    skip -= 1;
                    continue;
                }
                match xml::local(e.name().as_ref()) {
                    b"t" => in_t = in_t.saturating_sub(1),
                    b"p" => {
                        md.end_block(&BlockStyle::PARA);
                    }
                    b"tc" => md.cell_end(),
                    b"tr" => md.row_end(),
                    b"tbl" => {
                        md.table_end(&BlockStyle::PARA);
                        if let Some(s) = saved.pop() {
                            md.pop_context(s);
                        }
                    }
                    b"drawText" | b"footNote" | b"endNote" => {
                        if let Some(s) = saved.pop() {
                            md.pop_context(s);
                        }
                    }
                    _ => {}
                }
            }
            ev => {
                if in_t > 0 && skip == 0 {
                    if let Some(t) = xml::event_text(ev) {
                        md.text_raw(&t);
                    }
                }
            }
        }
        if md.is_full() {
            break;
        }
    }
    while let Some(s) = saved.pop() {
        md.pop_context(s);
    }
    md.end_block(&BlockStyle::PARA);
    Ok(())
}

pub(crate) fn extract<R: Read + Seek>(pkg: &mut Package<R>, opts: &Options) -> Result<Extracted> {
    let (parts, title) = sections(pkg)?;
    if parts.is_empty() {
        return Err(Error::Malformed("HWPX without sections".into()));
    }
    let mut md = Md::new(opts.max_bytes);
    for part in parts {
        if let Some(rd) = pkg.xml(&part)? {
            convert(rd, &mut md)?;
        }
        if md.is_full() {
            break;
        }
    }
    Ok(crate::finish_md(md, Kind::Hwpx, title))
}
