//! PowerPoint 97-2003 binary presentations.
//!
//! `Current User` points at the newest `UserEditAtom`; walking the edit
//! chain and applying the persist directories oldest-first yields the live
//! offset of every persist object. The document's slide list
//! (`SlideListWithText`, instance 0) gives slide order and the outline text
//! of placeholders; each slide container adds the text of its own shapes
//! (`ClientTextbox` atoms) and its notes. Without a usable persist chain,
//! every text atom outside master slides is collected into one page.

use std::collections::HashMap;
use std::ops::Range;

use crate::cfb::{Cfb, le};
use crate::error::{Error, Result};
use crate::md::{BlockStyle, Md};
use crate::{Extracted, Kind, Options};

const RT_DOCUMENT: u16 = 0x03E8;
const RT_SLIDE: u16 = 0x03EE;
const RT_SLIDE_ATOM: u16 = 0x03EF;
const RT_NOTES: u16 = 0x03F0;
const RT_SLIDE_PERSIST_ATOM: u16 = 0x03F3;
const RT_MAIN_MASTER: u16 = 0x03F8;
const RT_TEXT_HEADER: u16 = 0x0F9F;
const RT_TEXT_CHARS: u16 = 0x0FA0;
const RT_TEXT_BYTES: u16 = 0x0FA8;
const RT_SLIDE_LIST: u16 = 0x0FF0;
const RT_USER_EDIT: u16 = 0x0FF5;
const RT_PERSIST_DIR: u16 = 0x1772;

#[derive(Clone, Debug)]
struct Rec {
    container: bool,
    instance: u16,
    typ: u16,
    body: Range<usize>,
}

fn rec_at(d: &[u8], off: usize, limit: usize) -> Option<Rec> {
    let vi = le::u16(d, off)?;
    let typ = le::u16(d, off + 2)?;
    let len = le::u32(d, off + 4)? as usize;
    let start = off + 8;
    if start > limit {
        return None;
    }
    let end = start.saturating_add(len).min(limit);
    Some(Rec {
        container: vi & 0xF == 0xF,
        instance: vi >> 4,
        typ,
        body: start..end,
    })
}

/// Visits records depth-first in stream order inside `range`.
fn walk(d: &[u8], range: Range<usize>, mut f: impl FnMut(&Rec) -> bool) {
    let mut stack: Vec<(usize, usize)> = vec![(range.start, range.end.min(d.len()))];
    while let Some(top) = stack.last_mut() {
        let (pos, end) = *top;
        if pos + 8 > end {
            stack.pop();
            continue;
        }
        let Some(rec) = rec_at(d, pos, end) else {
            stack.pop();
            continue;
        };
        top.0 = rec.body.end.max(pos + 8);
        let descend = f(&rec);
        if descend && rec.container && stack.len() < 64 && !rec.body.is_empty() {
            stack.push((rec.body.start, rec.body.end));
        }
    }
}

/// Text of a TextCharsAtom / TextBytesAtom.
fn atom_text(d: &[u8], rec: &Rec) -> Option<String> {
    let body = d.get(rec.body.clone())?;
    match rec.typ {
        RT_TEXT_CHARS => {
            let units: Vec<u16> = body
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            Some(String::from_utf16_lossy(&units))
        }
        RT_TEXT_BYTES => Some(body.iter().map(|&b| char::from(b)).collect()),
        _ => None,
    }
}

/// Text type from a TextHeaderAtom: 0 title, 6 centered title.
fn is_title(t: u32) -> bool {
    t == 0 || t == 6
}

fn emit(md: &mut Md, text: &str, title: bool) {
    if title {
        let t: String = text
            .chars()
            .map(|c| {
                if matches!(c, '\r' | '\u{b}' | '\n') {
                    ' '
                } else {
                    c
                }
            })
            .collect();
        md.text_raw(&t);
        md.end_block(&BlockStyle::heading(1));
        return;
    }
    for par in text.split('\r') {
        let par: String = par
            .chars()
            .map(|c| if c == '\u{b}' { '\n' } else { c })
            .collect();
        md.text_raw(&par);
        md.end_block(&BlockStyle::PARA);
    }
}

/// Collects `(is_title, text)` from every text atom under `range`.
fn texts_in(d: &[u8], range: Range<usize>) -> Vec<(bool, String)> {
    let mut out = Vec::new();
    let mut kind = 4u32;
    walk(d, range, |r| {
        match r.typ {
            RT_TEXT_HEADER => kind = le::u32(d, r.body.start).unwrap_or(4),
            RT_TEXT_CHARS | RT_TEXT_BYTES => {
                if let Some(t) = atom_text(d, r) {
                    out.push((is_title(kind), t));
                }
            }
            _ => {}
        }
        true
    });
    out
}

/// persist id → stream offset, and the document's persist id.
fn persist_directory(d: &[u8], current_user: &[u8]) -> Result<Option<(HashMap<u32, usize>, u32)>> {
    let Some(token) = le::u32(current_user, 12) else {
        return Ok(None);
    };
    if token == 0xF3D1_C4DF {
        return Err(Error::Encrypted);
    }
    let Some(mut off) = le::u32(current_user, 16).map(|o| o as usize) else {
        return Ok(None);
    };
    let mut edits: Vec<(usize, u32)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    while seen.insert(off) && edits.len() < 4096 {
        let Some(rec) = rec_at(d, off, d.len()) else {
            break;
        };
        if rec.typ != RT_USER_EDIT {
            break;
        }
        let b = rec.body.start;
        let (Some(last), Some(dir), Some(doc)) =
            (le::u32(d, b + 8), le::u32(d, b + 12), le::u32(d, b + 16))
        else {
            break;
        };
        edits.push((dir as usize, doc));
        if last == 0 {
            break;
        }
        off = last as usize;
    }
    let Some(&(_, doc_ref)) = edits.first() else {
        return Ok(None);
    };
    let mut map = HashMap::new();
    for &(dir, _) in edits.iter().rev() {
        let Some(rec) = rec_at(d, dir, d.len()) else {
            continue;
        };
        if rec.typ != RT_PERSIST_DIR {
            continue;
        }
        let mut p = rec.body.start;
        while p + 4 <= rec.body.end {
            let hdr = le::u32(d, p).unwrap_or(0);
            let (first, count) = (hdr & 0xF_FFFF, (hdr >> 20) as usize);
            p += 4;
            for k in 0..count {
                if p + 4 > rec.body.end {
                    break;
                }
                map.insert(first + k as u32, le::u32(d, p).unwrap_or(0) as usize);
                p += 4;
            }
            if map.len() > 1_000_000 {
                break;
            }
        }
    }
    Ok(Some((map, doc_ref)))
}

struct Slide {
    persist: u32,
    outline: Vec<(bool, String)>,
}

fn container(d: &[u8], map: &HashMap<u32, usize>, id: u32, typ: u16) -> Option<Rec> {
    let off = *map.get(&id)?;
    rec_at(d, off, d.len()).filter(|r| r.typ == typ)
}

fn structured(d: &[u8], map: &HashMap<u32, usize>, doc_ref: u32, md: &mut Md) -> bool {
    let Some(doc) = container(d, map, doc_ref, RT_DOCUMENT) else {
        return false;
    };
    let mut slides: Vec<Slide> = Vec::new();
    let mut notes: HashMap<u32, u32> = HashMap::new();
    let mut list: Option<u16> = None;
    let mut list_end = 0usize;
    let mut kind = 4u32;
    walk(d, doc.body.clone(), |r| {
        if r.body.start >= list_end {
            list = None;
        }
        match r.typ {
            RT_SLIDE_LIST => {
                list = Some(r.instance);
                list_end = r.body.end;
                return true;
            }
            RT_SLIDE_PERSIST_ATOM => {
                let persist = le::u32(d, r.body.start).unwrap_or(0);
                match list {
                    Some(0) => slides.push(Slide {
                        persist,
                        outline: Vec::new(),
                    }),
                    Some(2) => {
                        if let Some(id) = le::u32(d, r.body.start + 12) {
                            notes.insert(id, persist);
                        }
                    }
                    _ => {}
                }
            }
            RT_TEXT_HEADER => kind = le::u32(d, r.body.start).unwrap_or(4),
            RT_TEXT_CHARS | RT_TEXT_BYTES if list == Some(0) => {
                if let (Some(s), Some(t)) = (slides.last_mut(), atom_text(d, r)) {
                    s.outline.push((is_title(kind), t));
                }
            }
            _ => {}
        }
        // Only the document's own lists matter; skip nested containers
        // such as the environment or the exObjList.
        list.is_some()
    });
    if slides.is_empty() {
        return false;
    }
    for (i, s) in slides.iter().enumerate() {
        md.begin_page(i as u32 + 1);
        for (title, t) in &s.outline {
            emit(md, t, *title);
        }
        if let Some(slide) = container(d, map, s.persist, RT_SLIDE) {
            let mut notes_id = 0;
            walk(d, slide.body.clone(), |r| {
                if r.typ == RT_SLIDE_ATOM {
                    notes_id = le::u32(d, r.body.start + 16).unwrap_or(0);
                }
                false
            });
            for (title, t) in texts_in(d, slide.body.clone()) {
                emit(md, &t, title);
            }
            if notes_id != 0 {
                if let Some(n) = notes
                    .get(&notes_id)
                    .and_then(|&p| container(d, map, p, RT_NOTES))
                {
                    for (_, t) in texts_in(d, n.body.clone()) {
                        emit(md, &t, false);
                    }
                }
            }
        }
        md.end_page();
        if md.is_full() {
            break;
        }
    }
    true
}

/// Every text atom outside master slides, in stream order.
fn fallback(d: &[u8], md: &mut Md) {
    md.begin_page(1);
    let mut kind = 4u32;
    walk(d, 0..d.len(), |r| {
        match r.typ {
            RT_MAIN_MASTER => return false,
            RT_TEXT_HEADER => kind = le::u32(d, r.body.start).unwrap_or(4),
            RT_TEXT_CHARS | RT_TEXT_BYTES => {
                if let Some(t) = atom_text(d, r) {
                    emit(md, &t, is_title(kind));
                }
            }
            _ => {}
        }
        !md.is_full()
    });
    md.end_page();
}

pub(crate) fn extract(cfb: &Cfb<'_>, opts: &Options) -> Result<Extracted> {
    let d = cfb.read("PowerPoint Document").ok_or_else(|| {
        Error::Malformed("PowerPoint binary: no PowerPoint Document stream".into())
    })?;
    let cu = cfb.read("Current User").unwrap_or_default();
    let mut md = Md::new(opts.max_bytes);
    let done = match persist_directory(&d, &cu)? {
        Some((map, doc_ref)) => structured(&d, &map, doc_ref, &mut md),
        None => false,
    };
    if !done {
        md = Md::new(opts.max_bytes);
        fallback(&d, &mut md);
    }
    Ok(crate::finish_md(md, Kind::Ppt, cfb.summary_title()))
}
