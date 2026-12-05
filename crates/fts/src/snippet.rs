//! Snippets rebuilt from the stored text.
//!
//! The document is re-tokenized with `gy-text` (its ASCII fast path); tokens matching a query
//! term are *hits*. Windows of at most [`WINDOW`] UTF-16 code units are
//! chosen greedily: the densest cluster of hits (most distinct terms, then
//! most hits, then earliest) becomes the core of the first window, which is
//! widened with context on both sides without cutting a token (starting at
//! a sentence or line start when one is in reach); the next window is
//! chosen the same way among the hits outside the windows already taken.
//!
//! Texts longer than [`CHUNK`] are searched chunk by chunk (cut at
//! whitespace): the first chunk that matches the query gives the snippets,
//! so a book costs what its first matching 16 KiB cost. Chunks without any
//! query term are skipped after a fast scan.
//!
//! Highlights cover each hit token; a token matched only by a prefix term
//! is highlighted over the typed prefix (as the reference does), and hits
//! joined by punctuation without whitespace (`parse_config_file`, `预算`)
//! form one highlight. For Markdown, heading markers at line starts are
//! removed and runs of blank lines collapse to one line break; offsets and
//! lengths still describe the original span.

use crate::{Format, Snippet};
use gy_text::{Query, fold_char, for_each_token_fast, is_searchable};

/// Maximum window length in UTF-16 code units.
pub const WINDOW: usize = 160;

struct Tok {
    b0: usize,
    b1: usize,
    u0: usize,
    u1: usize,
    /// Bit `i` set: matches term `i` (first 64 terms).
    hits: u64,
    /// Byte end of the highlight (the token end unless only a prefix matched).
    hl_end: usize,
    searchable: bool,
}

/// Longest text searched for snippets as a whole.
pub const CHUNK: usize = 16 * 1024;

/// Up to `max` snippets of `text` for `q`, best first (in the first chunk
/// that matches, for texts over [`CHUNK`] bytes).
pub fn snippets(text: &str, format: Format, q: &Query, max: usize) -> Vec<Snippet> {
    if text.len() <= CHUNK {
        return snippets_whole(text, format, q, max);
    }
    let (mut start, mut u16_start) = (0usize, 0usize);
    let (mut buf, mut lower) = (String::new(), Vec::new());
    // Built once: `terms()` allocates and de-duplicates.
    let terms = q.terms();
    let mut folded = String::new();
    while start < text.len() {
        let end = chunk_end(text, start);
        let chunk = &text[start..end];
        let mut any = false;
        if may_hold(chunk, &terms, &mut folded) {
            gy_text::for_each_term(chunk, &mut buf, &mut lower, |t| {
                any = any || terms.iter().any(|qt| if qt.prefix { t.starts_with(qt.text.as_bytes()) } else { t == qt.text.as_bytes() });
            });
        }
        if any {
            let mut found = snippets_whole(chunk, format, q, max);
            if !found.is_empty() {
                for s in &mut found {
                    s.utf16_offset += u16_start;
                    s.hit_offset += start;
                }
                return found;
            }
        }
        u16_start += gy_text::utf16_len(chunk);
        start = end;
    }
    Vec::new()
}

/// End of the chunk starting at `start`: the last ASCII whitespace in the
/// second half of the next [`CHUNK`] bytes (tokens never span it), else a
/// character boundary.
fn chunk_end(text: &str, start: usize) -> usize {
    let limit = start + CHUNK;
    if limit >= text.len() {
        return text.len();
    }
    let b = text.as_bytes();
    (start + CHUNK / 2..limit).rev().find(|&i| matches!(b[i], b' ' | b'\t'..=b'\r')).map(|i| i + 1).unwrap_or_else(|| crate::store::floor_char_boundary(text, limit).max(start + 1))
}

/// The start of `text` as a snippet without highlights: at most `max`
/// UTF-16 units (cut anywhere, as the reference cuts its leads), trailing
/// whitespace dropped; `None` for blank text.
pub fn lead(text: &str, max: usize) -> Option<Snippet> {
    let (mut units, mut end) = (0, 0);
    for (i, c) in text.char_indices() {
        if units + c.len_utf16() > max {
            break;
        }
        units += c.len_utf16();
        end = i + c.len_utf8();
    }
    let t = text[..end].trim_end();
    (!t.trim_start().is_empty()).then(|| Snippet { text: t.to_string(), utf16_offset: 0, utf16_len: gy_text::utf16_len(t), highlights: Vec::new(), hit_offset: 0, page: None })
}

/// Whether `text` can hold a token matching one of `terms`. Every token
/// of ASCII text is a lower-cased piece of it (letter and digit runs), so
/// an ASCII text holding none of the terms as a substring, case folded,
/// has no match: a vectorised substring search rules it out far faster
/// than tokenising. Other text is assumed to match.
fn may_hold(text: &str, terms: &[&gy_text::QueryTerm], folded: &mut String) -> bool {
    if !text.is_ascii() {
        return true;
    }
    folded.clear();
    folded.push_str(text);
    folded.make_ascii_lowercase();
    terms.iter().any(|t| folded.contains(t.text.as_str()))
}

/// Snippets of `text` searched as a whole.
fn snippets_whole(text: &str, format: Format, q: &Query, max: usize) -> Vec<Snippet> {
    if max == 0 || q.is_empty() {
        return Vec::new();
    }
    let terms = q.terms();
    if !may_hold(text, &terms, &mut String::new()) {
        return Vec::new();
    }
    let mut present = vec![false; terms.len()];
    let mut toks: Vec<Tok> = Vec::new();
    let (mut bpos, mut upos) = (0usize, 0usize);
    let (mut buf, mut lower) = (String::new(), Vec::new());
    let advance = |to: usize, bpos: &mut usize, upos: &mut usize| {
        *upos += gy_text::utf16_len(&text[*bpos..to]);
        *bpos = to;
    };
    for_each_token_fast(text, &mut buf, &mut lower, |t, s, e| {
        advance(s, &mut bpos, &mut upos);
        let u0 = upos;
        advance(e, &mut bpos, &mut upos);
        let mut hits = 0u64;
        let mut exact = false;
        let mut prefix_len = 0usize;
        let searchable = is_searchable(t);
        if searchable {
            for (i, term) in terms.iter().enumerate() {
                let m = if term.prefix { t.starts_with(term.text.as_str()) } else { t == term.text };
                if m {
                    present[i] = true;
                    if i < 64 {
                        hits |= 1 << i;
                    }
                    if term.prefix && term.text.len() < t.len() {
                        prefix_len = prefix_len.max(term.text.len());
                    } else {
                        exact = true;
                    }
                }
            }
        }
        let hl_end = if hits != 0 && !exact { prefix_end(text, s, e, prefix_len) } else { e };
        toks.push(Tok { b0: s, b1: e, u0, u1: upos, hits, hl_end, searchable });
    });
    // The document must match the query.
    let matched = q.words.iter().any(|w| {
        w.iter().all(|t| terms.iter().position(|o| o.text == t.text && o.prefix == t.prefix).is_some_and(|i| present[i]))
    });
    if !matched {
        return Vec::new();
    }
    let hits: Vec<usize> = (0..toks.len()).filter(|&i| toks[i].hits != 0).collect();
    // Free regions (token index ranges) not covered by a chosen window.
    let mut regions = vec![(0usize, toks.len())];
    let mut out = Vec::new();
    while out.len() < max {
        let mut best: Option<(u32, usize, usize, usize, usize)> = None; // (terms, hits, start, i, j) over `hits`
        let mut best_region = 0;
        for (ri, &(lo, hi)) in regions.iter().enumerate() {
            let a = hits.partition_point(|&h| h < lo);
            let b = hits.partition_point(|&h| h < hi);
            let mut j = a;
            for i in a..b {
                j = j.max(i);
                while j + 1 < b && toks[hits[j + 1]].u1 - toks[hits[i]].u0 <= WINDOW {
                    j += 1;
                }
                let mut m = 0u64;
                for &h in &hits[i..=j] {
                    m |= toks[h].hits;
                }
                let cand = (m.count_ones(), j - i + 1, toks[hits[i]].u0, i, j);
                let better = match best {
                    None => true,
                    Some(bst) => (cand.0, cand.1) > (bst.0, bst.1) || ((cand.0, cand.1) == (bst.0, bst.1) && cand.2 < bst.2),
                };
                if better {
                    best = Some(cand);
                    best_region = ri;
                }
            }
        }
        let Some((_, _, _, i, j)) = best else { break };
        let (lo, hi) = regions[best_region];
        let (ws, we) = widen(text, &toks, hits[i], hits[j], lo, hi);
        out.push(render(text, format, &toks, ws, we, terms.len()));
        regions.splice(best_region..=best_region, [(lo, ws), (we + 1, hi)].into_iter().filter(|r| r.0 < r.1));
    }
    out
}

/// Byte offset in `text[s..e]` where the folded token reaches `n` bytes.
fn prefix_end(text: &str, s: usize, e: usize, n: usize) -> usize {
    let mut folded = 0;
    let mut f = ['\0'; 4];
    for (i, c) in text[s..e].char_indices() {
        if folded >= n {
            return s + i;
        }
        let k = fold_char(c, &mut f);
        folded += f[..k].iter().map(|c| c.len_utf8()).sum::<usize>();
    }
    e
}

/// Whether token `k` starts a sentence or a line.
fn starts_sentence(text: &str, toks: &[Tok], k: usize) -> bool {
    if k == 0 {
        return true;
    }
    let gap = &text[toks[k - 1].b1..toks[k].b0];
    if gap.contains('\n') {
        return true;
    }
    let prev = &text[toks[k - 1].b0..toks[k - 1].b1];
    matches!(prev, "." | "!" | "?" | "。" | "！" | "？" | ";" | "；") && (!gap.is_empty() || !prev.is_ascii())
}

/// Widen the hit cluster `a..=b` (token indices) to a window inside
/// `lo..hi`; returns the first and last token of the window.
fn widen(text: &str, toks: &[Tok], a: usize, b: usize, lo: usize, hi: usize) -> (usize, usize) {
    let core = toks[b].u1 - toks[a].u0;
    if core >= WINDOW {
        return (a, b);
    }
    let room = WINDOW - core;
    // Left context: up to half the room, from a sentence start if possible.
    let mut kmin = a;
    while kmin > lo && toks[a].u0 - toks[kmin - 1].u0 <= room / 2 {
        kmin -= 1;
    }
    let mut ws = (kmin..=a).find(|&k| starts_sentence(text, toks, k)).unwrap_or(kmin);
    // Right context: whatever fits.
    let mut we = b;
    while we + 1 < hi && toks[we + 1].u1 - toks[ws].u0 <= WINDOW {
        we += 1;
    }
    // Reached the end of the region: give the rest of the room to the left.
    if we + 1 >= hi {
        let mut k = ws;
        while k > lo && toks[we].u1 - toks[k - 1].u0 <= WINDOW {
            k -= 1;
        }
        if k < ws {
            ws = (k..=ws).find(|&x| starts_sentence(text, toks, x)).unwrap_or(k);
        }
    }
    (ws, we)
}

/// Build the snippet for tokens `ws..=we` of a query of `n_terms` terms.
fn render(text: &str, format: Format, toks: &[Tok], ws: usize, we: usize, n_terms: usize) -> Snippet {
    let (start, end) = (toks[ws].b0, toks[we].b1);
    // Highlights as byte ranges of the original text, merged across
    // punctuation-only joins.
    let mut hl: Vec<(usize, usize)> = Vec::new();
    let mut last_hit: Option<usize> = None;
    // The whole query, its terms in order and apart by whitespace only, is
    // one highlight (the reference highlights "quarterly budget report"
    // whole, but "quarterly budget" or "report budget" word by word).
    let phrase_at = |k: usize| {
        (2..=64).contains(&n_terms)
            && k + n_terms - 1 <= we
            && (0..n_terms).all(|i| toks[k + i].hits & (1 << i) != 0)
            && (k..k + n_terms - 1).all(|x| text[toks[x].b1..toks[x + 1].b0].chars().all(char::is_whitespace))
    };
    let mut k = ws;
    while k <= we {
        let t = &toks[k];
        if t.hits == 0 {
            k += 1;
            continue;
        }
        // A phrase counts as one hit, which may still join its neighbours.
        let last = if phrase_at(k) { k + n_terms - 1 } else { k };
        let joined = last_hit.is_some_and(|p| {
            toks[p].hl_end == toks[p].b1 && (p..k).all(|x| toks[x].b1 == toks[x + 1].b0 && (x == p || !toks[x].searchable))
        });
        match hl.last_mut() {
            Some(r) if joined => r.1 = toks[last].hl_end,
            _ => hl.push((t.b0, toks[last].hl_end)),
        }
        last_hit = Some(last);
        k = last + 1;
    }
    let kept = match format {
        Format::Plain => vec![(start, end)],
        Format::Markdown => markdown_kept(text, start, end),
    };
    // Map original byte offsets to UTF-16 offsets in the snippet text.
    let mut snippet = String::with_capacity(end - start);
    let mut anchors: Vec<(usize, usize)> = Vec::with_capacity(kept.len()); // (orig start, out u16 start)
    let mut u = 0;
    for &(a, b) in &kept {
        anchors.push((a, u));
        snippet.push_str(&text[a..b]);
        u += gy_text::utf16_len(&text[a..b]);
    }
    let map = |p: usize| -> usize {
        let i = kept.partition_point(|&(a, _)| a <= p).saturating_sub(1);
        let (a, b) = kept[i];
        anchors[i].1 + gy_text::utf16_len(&text[a..p.clamp(a, b)])
    };
    let hit_offset = hl.first().map_or(start, |h| h.0);
    let highlights = hl.into_iter().map(|(a, b)| map(a)..map(b)).filter(|r| r.start < r.end).collect();
    Snippet { text: snippet, utf16_offset: toks[ws].u0, utf16_len: toks[we].u1 - toks[ws].u0, highlights, hit_offset, page: None }
}

/// Byte ranges of `text[start..end]` kept for a Markdown snippet: heading
/// markers at line starts dropped, blank-line runs reduced to one `\n`.
fn markdown_kept(text: &str, start: usize, end: usize) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let line_start_at = |p: usize| -> bool {
        let before = &text[..p];
        let line = before.rfind('\n').map_or(before, |i| &before[i + 1..]);
        line.bytes().all(|c| c == b' ' || c == b'\t')
    };
    let mut kept: Vec<(usize, usize)> = Vec::new();
    let keep = |a: usize, b: usize, kept: &mut Vec<(usize, usize)>| {
        if a < b {
            match kept.last_mut() {
                Some(r) if r.1 == a => r.1 = b,
                _ => kept.push((a, b)),
            }
        }
    };
    let mut p = start;
    let mut at_line_start = line_start_at(start);
    while p < end {
        let c = bytes[p];
        if at_line_start && c == b'#' {
            let mut q = p;
            while q < end && bytes[q] == b'#' && q - p < 6 {
                q += 1;
            }
            if q < end && (bytes[q] == b' ' || bytes[q] == b'\t') {
                while q < end && (bytes[q] == b' ' || bytes[q] == b'\t') {
                    q += 1;
                }
                p = q;
                at_line_start = false;
                continue;
            }
        }
        if c == b'\n' {
            let mut q = p + 1;
            let mut newlines = 1;
            while q < end && bytes[q].is_ascii_whitespace() {
                newlines += (bytes[q] == b'\n') as usize;
                q += 1;
            }
            if newlines >= 2 {
                keep(p, p + 1, &mut kept);
                p = q;
            } else {
                keep(p, p + 1, &mut kept);
                p += 1;
            }
            at_line_start = true;
            continue;
        }
        let w = text[p..].chars().next().map_or(1, char::len_utf8);
        keep(p, p + w, &mut kept);
        if c != b' ' && c != b'\t' && c != b'\r' {
            at_line_start = false;
        }
        p += w;
    }
    if kept.is_empty() {
        kept.push((start, start));
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_whole_query_phrase_is_one_highlight() {
        let text = "The quarterly budget report is late. A quarterly budget, then the report budget.";
        let s = snippets(text, Format::Plain, &Query::parse("quarterly budget report"), 1);
        // As the reference: the phrase whole; a partial or reordered run word by word.
        assert_eq!(hl(&s[0]), ["quarterly budget report", "quarterly", "budget", "report", "budget"]);
        let s = snippets("季度 预算 报表 和 预算", Format::Plain, &Query::parse("季度 预算 报表"), 1);
        assert_eq!(hl(&s[0]), ["季度 预算 报表", "预算"]);
        // One-term queries are unchanged.
        assert_eq!(hl(&snippets("galaxy galaxy", Format::Plain, &Query::parse("galaxy"), 1)[0]), ["galaxy", "galaxy"]);
    }

    #[test]
    fn leads_are_cut_by_utf16_units() {
        let l = lead("Title-only match: the body talks about something else.\n", 162).unwrap();
        assert_eq!((l.text.as_str(), l.utf16_offset, l.utf16_len), ("Title-only match: the body talks about something else.", 0, 54));
        assert!(l.highlights.is_empty());
        // Cut inside a word; a character of two units is not split.
        assert_eq!(lead("abcdef", 4).unwrap().text, "abcd");
        assert_eq!(lead("ab😀cd", 3).unwrap().text, "ab");
        assert_eq!(lead("ab😀cd", 4).unwrap().utf16_len, 4);
        assert!(lead(" \n ", 162).is_none());
    }

    #[test]
    fn pre_filter_never_hides_a_match() {
        let mut f = String::new();
        let q = Query::parse("war résumé budg*");
        let t = q.terms();
        assert!(may_hold("The WAR ended.", &t, &mut f));
        assert!(may_hold("Budgets were cut", &t, &mut f));
        // Folded terms: "résumé" is searched as "resume".
        assert!(may_hold("My RESUME", &t, &mut f));
        assert!(!may_hold("Nothing to see here.", &t, &mut f));
        // Non-ASCII text is always tokenised.
        assert!(may_hold("Rien à voir.", &t, &mut f));
        let cjk = Query::parse("预算");
        assert!(!may_hold("no budget here", &cjk.terms(), &mut f));
        // Long text whose only match is far in still gets its snippet.
        let long = format!("{}the war began", "filler words here ".repeat(5000));
        assert_eq!(snippets(&long, Format::Plain, &Query::parse("war"), 2).len(), 1);
    }

    fn hl(s: &Snippet) -> Vec<String> {
        let u: Vec<u16> = s.text.encode_utf16().collect();
        s.highlights.iter().map(|r| String::from_utf16(&u[r.clone()]).unwrap()).collect()
    }

    fn check_offsets(text: &str, s: &Snippet) {
        let u: Vec<u16> = text.encode_utf16().collect();
        assert!(s.utf16_len <= WINDOW || s.highlights.len() == 1, "window too long");
        assert!(s.utf16_offset + s.utf16_len <= u.len());
        let orig = String::from_utf16(&u[s.utf16_offset..s.utf16_offset + s.utf16_len]).unwrap();
        // Never cuts a token: the span starts and ends at token boundaries.
        let toks = gy_text::tokens(text);
        let start_byte = String::from_utf16(&u[..s.utf16_offset]).unwrap().len();
        let end_byte = start_byte + orig.len();
        assert!(toks.iter().any(|t| t.start == start_byte), "starts inside a token");
        assert!(toks.iter().any(|t| t.end == end_byte), "ends inside a token");
    }

    #[test]
    fn highlights_prefixes_and_joins() {
        let text = "Galaxy has a galaxy. See parse_config_file and 预算预算 here.";
        let q = Query::parse("gal");
        let s = snippets(text, Format::Plain, &q, 2);
        assert_eq!(s.len(), 1);
        assert_eq!(hl(&s[0]), ["Gal", "gal"]);
        let s = snippets(text, Format::Plain, &Query::parse("parse_config_file"), 2);
        assert_eq!(hl(&s[0]), ["parse_config_file"]);
        let s = snippets(text, Format::Plain, &Query::parse("预算"), 2);
        assert_eq!(hl(&s[0]), ["预算预算"]);
        check_offsets(text, &s[0]);
        assert!(snippets(text, Format::Plain, &Query::parse("nebula"), 2).is_empty());
        // A word needs all its tokens.
        assert!(snippets(text, Format::Plain, &Query::parse("parse_nebula"), 2).is_empty());
        let s = snippets("Café crème", Format::Plain, &Query::parse("caf"), 1);
        assert_eq!(hl(&s[0]), ["Caf"]);
    }

    #[test]
    fn markdown_cleanup() {
        let text = "# résumé galaxy\n\n\nGalaxy has has when by when in telescope.\nPlanet nebula.";
        let s = snippets(text, Format::Markdown, &Query::parse("galaxy"), 2);
        assert_eq!(s[0].text, "résumé galaxy\nGalaxy has has when by when in telescope.\nPlanet nebula.");
        assert_eq!(hl(&s[0]), ["galaxy", "Galaxy"]);
        assert_eq!((s[0].utf16_offset, s[0].utf16_len), (0, text.encode_utf16().count()));
        let s = snippets(text, Format::Plain, &Query::parse("galaxy"), 2);
        assert!(s[0].text.starts_with("# résumé"));
    }

    #[test]
    fn windows_are_bounded_and_disjoint() {
        let filler = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor. ";
        let mut text = String::new();
        for i in 0..30 {
            text.push_str(filler);
            if i == 3 {
                text.push_str("alpha beta. ");
            }
            if i == 20 {
                text.push_str("alpha gamma beta alpha. ");
            }
            if i == 25 {
                text.push_str("测试alpha。");
            }
        }
        let q = Query::parse("alpha beta");
        let s = snippets(&text, Format::Plain, &q, 3);
        assert_eq!(s.len(), 3);
        // The densest cluster (two terms, three hits) comes first.
        assert!(s[0].text.contains("alpha gamma beta alpha"), "{:?}", s[0].text);
        assert_eq!(hl(&s[0]).len(), 3);
        for x in &s {
            check_offsets(&text, x);
            assert!(x.utf16_len <= WINDOW);
        }
        for (i, a) in s.iter().enumerate() {
            for b in &s[i + 1..] {
                let (a0, a1) = (a.utf16_offset, a.utf16_offset + a.utf16_len);
                let (b0, b1) = (b.utf16_offset, b.utf16_offset + b.utf16_len);
                assert!(a1 <= b0 || b1 <= a0, "overlap");
            }
        }
        assert_eq!(snippets(&text, Format::Plain, &q, 1).len(), 1);
        assert!(snippets(&text, Format::Plain, &q, 0).is_empty());
    }

    #[test]
    fn utf16_offsets_with_astral_chars() {
        let text = "😀😀 alpha 😀 beta";
        let s = snippets(text, Format::Plain, &Query::parse("beta"), 1);
        assert_eq!(hl(&s[0]), ["beta"]);
        check_offsets(text, &s[0]);
        let u: Vec<u16> = text.encode_utf16().collect();
        assert_eq!(String::from_utf16(&u[s[0].utf16_offset..s[0].utf16_offset + s[0].utf16_len]).unwrap(), s[0].text);
    }
}
