//! PresentationML (PPTX, PPTM, PPSX, templates) to Markdown, one page per
//! slide in `presentation.xml` order with the speaker notes appended.

use std::collections::HashMap;
use std::io::{Read, Seek};

use quick_xml::events::Event;

use crate::error::Result;
use crate::md::{BlockStyle, Inline, Md};
use crate::package::{Package, XmlReader};
use crate::{Extracted, Kind, Options, xml};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shape {
    Title,
    Text,
    Ignore,
}

/// Placeholder types that carry no slide content of their own.
fn ignored_placeholder(t: &str) -> bool {
    matches!(t, "sldNum" | "dt" | "ftr" | "hdr" | "sldImg")
}

fn convert(
    mut rd: XmlReader<'_>,
    md: &mut Md,
    notes: bool,
    links: &HashMap<String, String>,
) -> Result<()> {
    let mut buf = Vec::new();
    let mut shapes: Vec<Shape> = Vec::new();
    let mut skip = 0u32;
    let mut in_t = false;
    let mut run_link = false;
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
                    b"sp" | b"cxnSp" if !empty => {
                        if shapes.len() < 256 {
                            shapes.push(if notes { Shape::Ignore } else { Shape::Text });
                        }
                    }
                    b"ph" => {
                        if let Some(s) = shapes.last_mut() {
                            let t = xml::attr(e, b"type").unwrap_or_default();
                            *s = if notes {
                                if t == "body" {
                                    Shape::Text
                                } else {
                                    Shape::Ignore
                                }
                            } else if t == "title" || t == "ctrTitle" {
                                Shape::Title
                            } else if ignored_placeholder(&t) {
                                Shape::Ignore
                            } else {
                                Shape::Text
                            };
                        }
                    }
                    b"txBody" if !empty && shapes.last() == Some(&Shape::Ignore) => skip = 1,
                    b"pic" | b"Fallback" | b"bodyPr" | b"lstStyle" | b"pPr" | b"endParaRPr"
                    | b"spPr" | b"style" | b"extLst" | b"tcPr" | b"tblPr" | b"tblGrid"
                        if !empty =>
                    {
                        skip = 1
                    }
                    b"t" if !empty => in_t = true,
                    b"br" => md.line_break(),
                    b"tbl" if !empty => md.table_start(),
                    b"tr" if !empty => md.row_start(),
                    b"tc" => {
                        let span = xml::attr(e, b"gridSpan")
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(1);
                        md.cell_start(span);
                        if empty {
                            md.cell_end();
                        }
                    }
                    b"hlinkClick" if !run_link => {
                        let url = xml::attr_q(e, b"r:id")
                            .or_else(|| xml::attr(e, b"id"))
                            .and_then(|id| links.get(&id).cloned());
                        if url.is_some() {
                            md.open(Inline::Link, url);
                            run_link = true;
                        }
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
                    b"t" => in_t = false,
                    b"r" | b"fld" => {
                        if run_link {
                            md.close(Inline::Link);
                            run_link = false;
                        }
                    }
                    b"p" => {
                        if shapes.last() == Some(&Shape::Title) && !md.in_table() {
                            md.soft_space();
                        } else {
                            md.end_block(&BlockStyle::PARA);
                        }
                    }
                    b"tc" => md.cell_end(),
                    b"tr" => md.row_end(),
                    b"tbl" => md.table_end(&BlockStyle::PARA),
                    b"sp" | b"cxnSp" => {
                        if shapes.pop() == Some(Shape::Title) {
                            md.end_block(&BlockStyle::heading(1));
                        } else {
                            md.end_block(&BlockStyle::PARA);
                        }
                    }
                    _ => {}
                }
            }
            ev => {
                if in_t && skip == 0 {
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
    while md.in_table() {
        md.table_end(&BlockStyle::PARA);
    }
    md.end_block(&BlockStyle::PARA);
    Ok(())
}

fn hyperlinks(rels: &[crate::package::Rel]) -> HashMap<String, String> {
    rels.iter()
        .filter(|r| r.typ.ends_with("/hyperlink") && r.external)
        .map(|r| (r.id.clone(), r.target.clone()))
        .collect()
}

pub(crate) fn extract<R: Read + Seek>(pkg: &mut Package<R>, opts: &Options) -> Result<Extracted> {
    let pres = pkg
        .root_target("/officeDocument")?
        .unwrap_or_else(|| "ppt/presentation.xml".to_owned());
    let rels = pkg.rels(&pres)?;
    let mut order: Vec<String> = Vec::new();
    if let Some(mut rd) = pkg.xml(&pres)? {
        let mut buf = Vec::new();
        while let Some(ev) = xml::next(&mut rd, &mut buf)? {
            if let Event::Start(e) | Event::Empty(e) = &ev {
                if xml::local(e.name().as_ref()) == b"sldId" {
                    if let Some(id) = xml::attr_q(e, b"r:id").or_else(|| xml::attr(e, b"id")) {
                        order.push(id);
                    }
                }
            }
        }
    }
    let mut slides: Vec<String> = order
        .iter()
        .filter_map(|id| rels.iter().find(|r| &r.id == id).map(|r| r.target.clone()))
        .collect();
    if slides.is_empty() {
        let mut names: Vec<(u32, String)> = pkg
            .names()
            .into_iter()
            .filter_map(|n| {
                let num = n
                    .strip_prefix("ppt/slides/slide")?
                    .strip_suffix(".xml")?
                    .parse()
                    .ok()?;
                Some((num, n))
            })
            .collect();
        names.sort();
        slides = names.into_iter().map(|(_, n)| n).collect();
    }
    let mut md = Md::new(opts.max_bytes);
    for (i, slide) in slides.iter().enumerate() {
        md.begin_page(i as u32 + 1);
        let srels = pkg.rels(slide)?;
        let links = hyperlinks(&srels);
        if let Some(rd) = pkg.xml(slide)? {
            convert(rd, &mut md, false, &links)?;
        }
        if let Some(notes) = srels
            .iter()
            .find(|r| r.typ.ends_with("/notesSlide"))
            .map(|r| r.target.clone())
        {
            let nlinks = hyperlinks(&pkg.rels(&notes)?);
            if let Some(rd) = pkg.xml(&notes)? {
                convert(rd, &mut md, true, &nlinks)?;
            }
        }
        md.end_page();
        if md.is_full() {
            break;
        }
    }
    let title = pkg.core_title()?;
    Ok(crate::finish_md(md, Kind::Pptx, title))
}
