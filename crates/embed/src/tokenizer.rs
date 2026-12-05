//! The tokenizer pipeline of an XLM-R style `tokenizer.json`.
//!
//! ```text
//! text ─► added-token split ─► per segment: Precompiled charsmap ─► collapse spaces
//!      ─► Metaspace (" "→"▁", prepend "▁", split before each "▁") ─► unigram Viterbi
//!      ─► truncation ─► template (<s> … </s>)
//! ```
//!
//! Everything runs as one streaming pass per segment: normalized chars are
//! produced with their alignment (the byte range of the original text they
//! come from), collected into the current pre-token ("piece") and the piece
//! is segmented as soon as the next "▁" starts a new one. Memory stays
//! proportional to the longest piece, not to the document.
//!
//! Alignment follows the reference's Hugging Face implementation exactly,
//! including its quirks: a replaced grapheme maps to the alignment of the
//! original char at the replacement cursor, inserted chars share the
//! alignment of the char before the cursor, chars removed at the very start
//! of a segment shift every later alignment of that segment, a collapsed run
//! of spaces takes the alignment of its last space, and the prepended "▁"
//! shares the first char's alignment. A token's offsets are the start of its
//! first char's alignment and the end of its last char's alignment.

use std::collections::{HashMap, VecDeque};
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

use crate::Error;
use crate::charsmap::{CharsMap, base64_decode};
use crate::grapheme::cluster_end;
use crate::unigram::{Scratch, Unigram};

/// Token ids and, for every token, the byte range of the original text it
/// was produced from (`(0, 0)` for special tokens added by the template).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Encoding {
    pub ids: Vec<u32>,
    pub offsets: Vec<(usize, usize)>,
}

impl Encoding {
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// A right-padded batch in the layout an ONNX/BERT encoder expects
/// (`batch × seq_len`, row-major).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Batch {
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    pub batch: usize,
    pub seq_len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Prepend {
    Always,
    First,
    Never,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Direction {
    Right,
    Left,
}

struct AddedToken {
    content: String,
    id: u32,
    lstrip: bool,
    rstrip: bool,
}

/// A tokenizer loaded from a Hugging Face `tokenizer.json` with a
/// SentencePiece unigram model (XLM-RoBERTa, multilingual E5 and friends).
pub struct Tokenizer {
    added: Vec<AddedToken>,
    added_first: [bool; 256],
    charsmap: Option<CharsMap>,
    collapse_spaces: bool,
    replacement: char,
    prepend: Prepend,
    split: bool,
    model: Unigram,
    pieces: Vec<String>,
    added_by_id: HashMap<u32, usize>,
    vocab_size: usize,
    prefix_ids: Vec<u32>,
    suffix_ids: Vec<u32>,
    truncation: Option<(usize, Direction)>,
    pad_id: u32,
}

#[derive(Deserialize)]
struct FileJson {
    #[serde(default)]
    added_tokens: Vec<AddedJson>,
    normalizer: Option<Value>,
    pre_tokenizer: Option<Value>,
    post_processor: Option<Value>,
    truncation: Option<Value>,
    padding: Option<Value>,
    model: ModelJson,
}

#[derive(Deserialize)]
struct AddedJson {
    id: u32,
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
}

#[derive(Deserialize)]
struct ModelJson {
    #[serde(rename = "type")]
    kind: Option<String>,
    unk_id: Option<u32>,
    vocab: Vec<(String, f64)>,
    #[serde(default)]
    byte_fallback: bool,
}

fn unsupported(what: impl Into<String>) -> Error {
    Error::Unsupported(what.into())
}

impl Tokenizer {
    /// Loads a `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Tokenizer, Error> {
        let text = std::fs::read_to_string(path)?;
        Tokenizer::from_json(&text)
    }

    /// Parses the contents of a `tokenizer.json` file.
    pub fn from_json(json: &str) -> Result<Tokenizer, Error> {
        let file: FileJson = serde_json::from_str(json).map_err(|e| Error::Format(format!("tokenizer.json: {e}")))?;
        if let Some(kind) = &file.model.kind
            && kind != "Unigram"
        {
            return Err(unsupported(format!("model type {kind}")));
        }

        let mut added = Vec::new();
        let mut added_first = [false; 256];
        for a in &file.added_tokens {
            if a.normalized || a.single_word {
                return Err(unsupported(format!(
                    "added token {:?} with normalized/single_word",
                    a.content
                )));
            }
            if a.content.is_empty() {
                continue;
            }
            added_first[a.content.as_bytes()[0] as usize] = true;
            added.push(AddedToken {
                content: a.content.clone(),
                id: a.id,
                lstrip: a.lstrip,
                rstrip: a.rstrip,
            });
        }

        let (charsmap, collapse_spaces) = parse_normalizer(file.normalizer.as_ref())?;
        let (replacement, prepend, split) = parse_pre_tokenizer(file.pre_tokenizer.as_ref())?;
        let (prefix_ids, suffix_ids) = parse_post_processor(file.post_processor.as_ref())?;

        let truncation = match &file.truncation {
            None | Some(Value::Null) => None,
            Some(t) => {
                let max = t
                    .get("max_length")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| unsupported("truncation without max_length"))?;
                let dir = match t.get("direction").and_then(Value::as_str) {
                    Some("Left") => Direction::Left,
                    _ => Direction::Right,
                };
                if t.get("stride").and_then(Value::as_u64).unwrap_or(0) != 0 {
                    return Err(unsupported("truncation stride"));
                }
                Some((max as usize, dir))
            }
        };
        let pad_id = file
            .padding
            .as_ref()
            .and_then(|p| p.get("pad_id"))
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .or_else(|| {
                file.model
                    .vocab
                    .iter()
                    .position(|(p, _)| p == "<pad>")
                    .map(|i| i as u32)
            })
            .unwrap_or(0);

        let model = Unigram::new(&file.model.vocab, file.model.unk_id, file.model.byte_fallback);
        let pieces: Vec<String> = file.model.vocab.into_iter().map(|(p, _)| p).collect();
        let mut added_by_id = HashMap::new();
        for (i, a) in added.iter().enumerate() {
            added_by_id.insert(a.id, i);
        }
        let mut distinct: std::collections::HashSet<&str> = pieces.iter().map(String::as_str).collect();
        distinct.extend(added.iter().map(|a| a.content.as_str()));
        let vocab_size = distinct.len();

        Ok(Tokenizer {
            added,
            added_first,
            charsmap,
            collapse_spaces,
            replacement,
            prepend,
            split,
            model,
            pieces,
            added_by_id,
            vocab_size,
            prefix_ids,
            suffix_ids,
            truncation,
            pad_id,
        })
    }

    /// Number of distinct tokens, added tokens included.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        if let Some(a) = self.added.iter().find(|a| a.content == token) {
            return Some(a.id);
        }
        self.model.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        if let Some(&i) = self.added_by_id.get(&id) {
            return Some(&self.added[i].content);
        }
        self.pieces.get(id as usize).map(String::as_str)
    }

    /// Padding id (from the file's padding section, else the `<pad>` piece).
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    /// Maximum sequence length applied by [`Tokenizer::encode`] (special
    /// tokens included), if the file enables truncation.
    pub fn max_length(&self) -> Option<usize> {
        self.truncation.map(|t| t.0)
    }

    /// Overrides the file's truncation (right side, special tokens included).
    pub fn set_max_length(&mut self, max: Option<usize>) {
        self.truncation = max.map(|m| (m, Direction::Right));
    }

    /// Approximate heap size of the loaded model.
    pub fn heap_bytes(&self) -> usize {
        self.model.heap_bytes() + self.pieces.iter().map(|p| p.len() + 24).sum::<usize>()
    }

    /// Encodes `text` like the reference: tokens, truncation from the file
    /// (if any) and, with `add_special`, the `<s> … </s>` template.
    pub fn encode(&self, text: &str, add_special: bool) -> Encoding {
        let mut enc = self.tokenize(text);
        if let Some((max, dir)) = self.truncation {
            let added = if add_special {
                self.prefix_ids.len() + self.suffix_ids.len()
            } else {
                0
            };
            let keep = max.saturating_sub(added);
            if enc.ids.len() > keep {
                match dir {
                    Direction::Right => {
                        enc.ids.truncate(keep);
                        enc.offsets.truncate(keep);
                    }
                    Direction::Left => {
                        let cut = enc.ids.len() - keep;
                        enc.ids.drain(..cut);
                        enc.offsets.drain(..cut);
                    }
                }
            }
        }
        if add_special && !(self.prefix_ids.is_empty() && self.suffix_ids.is_empty()) {
            let mut ids = Vec::with_capacity(enc.ids.len() + self.prefix_ids.len() + self.suffix_ids.len());
            let mut offsets = Vec::with_capacity(ids.capacity());
            ids.extend_from_slice(&self.prefix_ids);
            offsets.extend(self.prefix_ids.iter().map(|_| (0, 0)));
            ids.extend_from_slice(&enc.ids);
            offsets.extend_from_slice(&enc.offsets);
            ids.extend_from_slice(&self.suffix_ids);
            offsets.extend(self.suffix_ids.iter().map(|_| (0, 0)));
            enc = Encoding { ids, offsets };
        }
        enc
    }

    /// [`Tokenizer::encode`] for several texts (sequentially; callers that
    /// want threads can split the slice).
    pub fn encode_batch(&self, texts: &[&str], add_special: bool) -> Vec<Encoding> {
        texts.iter().map(|t| self.encode(t, add_special)).collect()
    }

    /// The raw token stream of `text`: no special tokens, no truncation.
    /// This is what the text splitter works on.
    pub fn tokenize(&self, text: &str) -> Encoding {
        thread_local! {
            static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
        }
        let mut enc = Encoding::default();
        SCRATCH.with(|cell| {
            // The emit callback below never re-enters the tokenizer, so the
            // borrow cannot be taken twice; fall back to a fresh scratch anyway.
            let mut fresh = Scratch::default();
            let mut guard = cell.try_borrow_mut();
            let scratch = match guard.as_deref_mut() {
                Ok(s) => s,
                Err(_) => &mut fresh,
            };
            self.tokenize_with(text, scratch, &mut |id, a, b| {
                enc.ids.push(id);
                enc.offsets.push((a, b));
            });
        });
        enc
    }

    /// Pads encodings on the right to the longest one (`pad_id`, mask 0).
    pub fn pad(&self, encodings: &[Encoding]) -> Batch {
        pad_batch(encodings, self.pad_id)
    }

    fn tokenize_with(&self, text: &str, scratch: &mut Scratch, emit: &mut dyn FnMut(u32, usize, usize)) {
        let bytes = text.as_bytes();
        let mut seg_start = 0;
        let mut i = 0;
        while i < bytes.len() {
            if !self.added_first[bytes[i] as usize] {
                i += 1;
                continue;
            }
            let Some(a) = self
                .added
                .iter()
                .filter(|a| bytes[i..].starts_with(a.content.as_bytes()))
                .max_by_key(|a| a.content.len())
            else {
                i += 1;
                continue;
            };
            let mut start = i;
            let mut end = i + a.content.len();
            if a.lstrip {
                start = seg_start + text[seg_start..start].trim_end().len();
            }
            if a.rstrip {
                end = text.len() - text[end..].trim_start().len();
            }
            if seg_start < start {
                self.segment(text, seg_start, start, scratch, emit);
            }
            emit(a.id, start, end);
            seg_start = end;
            i = end;
        }
        if seg_start < bytes.len() {
            self.segment(text, seg_start, bytes.len(), scratch, emit);
        }
    }

    /// Normalizes, pre-tokenizes and segments `text[start..end]`.
    fn segment(
        &self,
        text: &str,
        start: usize,
        end: usize,
        scratch: &mut Scratch,
        emit: &mut dyn FnMut(u32, usize, usize),
    ) {
        let mut st = Stream {
            tok: self,
            scratch,
            emit,
            seg_start: start as u32,
            old: VecDeque::new(),
            last_consumed: None,
            pending: None,
            space_run: None,
            started: false,
            piece: String::new(),
            piece_align: Vec::new(),
        };
        let s = &text[start..end];
        match &self.charsmap {
            None => {
                for (j, c) in s.char_indices() {
                    let a = (start + j) as u32;
                    st.collapse(c, (a, a + c.len_utf8() as u32));
                }
            }
            Some(map) => {
                let mut i = 0;
                let mut buf = [0u8; 4];
                while i < s.len() {
                    let e = cluster_end(s, i);
                    let g = &s[i..e];
                    let base = (start + i) as u32;
                    let mut n_chars = 0;
                    for (j, c) in g.char_indices() {
                        st.old.push_back((base + j as u32, base + (j + c.len_utf8()) as u32));
                        n_chars += 1;
                    }
                    // Whole cluster first (short clusters only), then char by char.
                    let whole = if g.len() < 6 { map.transform(g) } else { None };
                    if let Some(norm) = whole {
                        st.replace(n_chars, norm);
                    } else if n_chars == 1 && g.len() < 6 {
                        st.entry(g.chars().next().unwrap(), 0);
                    } else {
                        for c in g.chars() {
                            match map.transform(c.encode_utf8(&mut buf)) {
                                Some(norm) => st.replace(1, norm),
                                None => st.entry(c, 0),
                            }
                        }
                    }
                    i = e;
                }
                if let Some((c, ch)) = st.pending.take() {
                    st.apply(c, ch);
                }
            }
        }
        st.finish();
    }
}

/// One segment's streaming state.
struct Stream<'a> {
    tok: &'a Tokenizer,
    scratch: &'a mut Scratch,
    emit: &'a mut dyn FnMut(u32, usize, usize),
    seg_start: u32,
    /// Original chars read but not yet consumed by the replacement cursor.
    old: VecDeque<(u32, u32)>,
    last_consumed: Option<(u32, u32)>,
    /// Last transformation entry `(char, change)`; a following removal may
    /// still adjust its change.
    pending: Option<(char, i32)>,
    /// Alignment of the last space of a run being collapsed.
    space_run: Option<(u32, u32)>,
    /// Whether the Metaspace stage has seen a char of this segment.
    started: bool,
    piece: String,
    /// Alignment of every byte of `piece`.
    piece_align: Vec<(u32, u32)>,
}

impl Stream<'_> {
    /// A grapheme (or char) of `old_count` chars replaced by `norm`.
    fn replace(&mut self, old_count: usize, norm: &str) {
        let new_count = norm.chars().count();
        if new_count == 0 {
            // Removal: the previous entry absorbs it. At the start of a
            // segment there is none and the removal is lost (reference quirk).
            if let Some(p) = self.pending.as_mut() {
                p.1 -= old_count as i32;
            }
            return;
        }
        let diff = new_count as i32 - old_count as i32;
        for (k, c) in norm.chars().enumerate() {
            let mut change = 0;
            if diff > 0 && k >= new_count - diff as usize {
                change = 1;
            }
            if k == new_count - 1 && diff < 0 {
                change += diff;
            }
            self.entry(c, change);
        }
    }

    fn entry(&mut self, c: char, change: i32) {
        if let Some((pc, pch)) = self.pending.replace((c, change)) {
            self.apply(pc, pch);
        }
    }

    fn apply(&mut self, c: char, change: i32) {
        let align = if change > 0 {
            self.last_consumed.unwrap_or((self.seg_start, self.seg_start))
        } else {
            match self.old.front() {
                Some(&a) => a,
                None => self.last_consumed.unwrap_or((self.seg_start, self.seg_start)),
            }
        };
        if change <= 0 {
            for _ in 0..(1 - change) {
                match self.old.pop_front() {
                    Some(a) => self.last_consumed = Some(a),
                    None => break,
                }
            }
        }
        self.collapse(c, align);
    }

    /// The `Replace(" {2,}", " ")` normalizer.
    #[inline]
    fn collapse(&mut self, c: char, align: (u32, u32)) {
        if !self.tok.collapse_spaces {
            self.meta(c, align);
            return;
        }
        if c == ' ' {
            self.space_run = Some(align);
            return;
        }
        if let Some(a) = self.space_run.take() {
            self.meta(' ', a);
        }
        self.meta(c, align);
    }

    /// The Metaspace pre-tokenizer.
    #[inline]
    fn meta(&mut self, c: char, align: (u32, u32)) {
        let r = self.tok.replacement;
        let c = if c == ' ' { r } else { c };
        if !self.started {
            self.started = true;
            let prepend = match self.tok.prepend {
                Prepend::Always => true,
                Prepend::First => self.seg_start == 0,
                Prepend::Never => false,
            };
            if prepend && c != r {
                self.push_piece(r, align);
            }
        } else if c == r && self.tok.split && !self.piece.is_empty() {
            self.flush();
        }
        self.push_piece(c, align);
    }

    #[inline]
    fn push_piece(&mut self, c: char, align: (u32, u32)) {
        self.piece.push(c);
        for _ in 0..c.len_utf8() {
            self.piece_align.push(align);
        }
    }

    fn flush(&mut self) {
        let align = &self.piece_align;
        let emit = &mut *self.emit;
        self.tok.model.tokenize(&self.piece, self.scratch, |id, a, b| {
            emit(id, align[a].0 as usize, align[b - 1].1 as usize);
        });
        self.piece.clear();
        self.piece_align.clear();
    }

    fn finish(&mut self) {
        if let Some(a) = self.space_run.take() {
            self.meta(' ', a);
        }
        if !self.piece.is_empty() {
            self.flush();
        }
    }
}

/// Right-pads encodings to the longest one.
pub fn pad_batch(encodings: &[Encoding], pad_id: u32) -> Batch {
    let seq_len = encodings.iter().map(Encoding::len).max().unwrap_or(0);
    let mut b = Batch {
        input_ids: Vec::with_capacity(seq_len * encodings.len()),
        attention_mask: Vec::with_capacity(seq_len * encodings.len()),
        batch: encodings.len(),
        seq_len,
    };
    for e in encodings {
        b.input_ids.extend(e.ids.iter().map(|&i| i as i64));
        b.input_ids
            .extend(std::iter::repeat_n(pad_id as i64, seq_len - e.len()));
        b.attention_mask.extend(std::iter::repeat_n(1, e.len()));
        b.attention_mask.extend(std::iter::repeat_n(0, seq_len - e.len()));
    }
    b
}

fn parse_normalizer(v: Option<&Value>) -> Result<(Option<CharsMap>, bool), Error> {
    let mut list = Vec::new();
    match v {
        None | Some(Value::Null) => {}
        Some(n) if n.get("type").and_then(Value::as_str) == Some("Sequence") => {
            for item in n.get("normalizers").and_then(Value::as_array).into_iter().flatten() {
                list.push(item);
            }
        }
        Some(n) => list.push(n),
    }
    let mut charsmap = None;
    let mut collapse = false;
    for n in list {
        match n.get("type").and_then(Value::as_str) {
            Some("Precompiled") if !collapse && charsmap.is_none() => {
                if let Some(b64) = n.get("precompiled_charsmap").and_then(Value::as_str)
                    && !b64.is_empty()
                {
                    charsmap = Some(CharsMap::from_bytes(&base64_decode(b64)?)?);
                }
            }
            Some("Replace")
                if !collapse
                    && n.get("pattern").and_then(|p| p.get("Regex")).and_then(Value::as_str) == Some(" {2,}")
                    && n.get("content").and_then(Value::as_str) == Some(" ") =>
            {
                collapse = true;
            }
            _ => return Err(unsupported(format!("normalizer {n}"))),
        }
    }
    Ok((charsmap, collapse))
}

fn parse_pre_tokenizer(v: Option<&Value>) -> Result<(char, Prepend, bool), Error> {
    let Some(p) = v.filter(|p| !p.is_null()) else {
        return Err(unsupported("tokenizer without a Metaspace pre-tokenizer"));
    };
    if p.get("type").and_then(Value::as_str) != Some("Metaspace") {
        return Err(unsupported(format!("pre-tokenizer {p}")));
    }
    let replacement = p
        .get("replacement")
        .and_then(Value::as_str)
        .and_then(|s| {
            let mut it = s.chars();
            let c = it.next()?;
            it.next().is_none().then_some(c)
        })
        .unwrap_or('\u{2581}');
    let prepend = match (
        p.get("prepend_scheme").and_then(Value::as_str),
        p.get("add_prefix_space").and_then(Value::as_bool),
    ) {
        (Some("always"), _) => Prepend::Always,
        (Some("first"), _) => Prepend::First,
        (Some("never"), _) => Prepend::Never,
        (Some(other), _) => return Err(unsupported(format!("Metaspace prepend_scheme {other}"))),
        (None, Some(false)) => Prepend::Never,
        (None, _) => Prepend::Always,
    };
    let split = p.get("split").and_then(Value::as_bool).unwrap_or(true);
    Ok((replacement, prepend, split))
}

fn parse_post_processor(v: Option<&Value>) -> Result<(Vec<u32>, Vec<u32>), Error> {
    let Some(p) = v.filter(|p| !p.is_null()) else {
        return Ok((Vec::new(), Vec::new()));
    };
    match p.get("type").and_then(Value::as_str) {
        Some("TemplateProcessing") => {
            let specials = p.get("special_tokens").and_then(Value::as_object);
            let ids_of = |name: &str| -> Result<Vec<u32>, Error> {
                let ids = specials
                    .and_then(|m| m.get(name))
                    .and_then(|t| t.get("ids"))
                    .and_then(Value::as_array)
                    .ok_or_else(|| unsupported(format!("template special token {name}")))?;
                Ok(ids.iter().filter_map(Value::as_u64).map(|i| i as u32).collect())
            };
            let (mut prefix, mut suffix) = (Vec::new(), Vec::new());
            let mut seen_a = false;
            for item in p.get("single").and_then(Value::as_array).into_iter().flatten() {
                if let Some(s) = item.get("SpecialToken") {
                    let name = s.get("id").and_then(Value::as_str).unwrap_or_default();
                    let ids = ids_of(name)?;
                    if seen_a { suffix.extend(ids) } else { prefix.extend(ids) }
                } else if item.get("Sequence").is_some() {
                    seen_a = true;
                }
            }
            Ok((prefix, suffix))
        }
        Some("RobertaProcessing") | Some("BertProcessing") => {
            let id = |k: &str| {
                p.get(k)
                    .and_then(|x| x.get(1))
                    .and_then(Value::as_u64)
                    .map(|i| i as u32)
            };
            match (id("cls"), id("sep")) {
                (Some(c), Some(s)) => Ok((vec![c], vec![s])),
                _ => Err(unsupported("post-processor without cls/sep")),
            }
        }
        _ => Err(unsupported(format!("post-processor {p}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny tokenizer.json with no charsmap: exercises the Metaspace,
    /// space collapsing, added tokens and the template.
    fn tiny() -> Tokenizer {
        Tokenizer::from_json(&tiny_json()).unwrap()
    }

    fn tiny_json() -> String {
        let json = r#"{
          "added_tokens": [
            {"id": 0, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
          ],
          "normalizer": {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "},
          "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
          "post_processor": {"type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}, "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}}},
          "truncation": {"direction": "Right", "max_length": 5, "strategy": "LongestFirst", "stride": 0},
          "model": {"type": "Unigram", "unk_id": 3, "vocab": [["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0],
            ["▁", -2.0], ["▁a", -1.0], ["b", -1.5], ["▁ab", -2.0], ["c", -3.0]]}
        }"#;
        json.to_string()
    }

    #[test]
    fn piece_memo_is_per_model() {
        let a = tiny();
        // Same pieces, but "▁ab" now loses against "▁a" + "b".
        let b = Tokenizer::from_json(&tiny_json().replace(r#"["▁ab", -2.0]"#, r#"["▁ab", -9.0]"#)).unwrap();
        for _ in 0..3 {
            assert_eq!(a.tokenize("ab ab").ids, [7, 7]);
            assert_eq!(b.tokenize("ab ab").ids, [5, 6, 5, 6]);
        }
    }

    #[test]
    fn pipeline_on_tiny_vocab() {
        let t = tiny();
        assert_eq!(t.vocab_size(), 9);
        assert_eq!(
            t.tokenize("ab"),
            Encoding {
                ids: vec![7],
                offsets: vec![(0, 2)]
            }
        );
        // Collapsed spaces take the alignment of the last space.
        assert_eq!(t.tokenize("a   ab").offsets, [(0, 1), (3, 6)]);
        // Trailing space becomes a lone "▁".
        assert_eq!(t.tokenize("a ").ids, [5, 4]);
        // Added tokens split the text; each segment gets its own "▁".
        let e = t.tokenize("a</s>c");
        assert_eq!(e.ids, [5, 2, 4, 8]);
        assert_eq!(e.offsets, [(0, 1), (1, 5), (5, 6), (5, 6)]);
        // Template and truncation (5 incl. specials).
        let e = t.encode("a a a a a", true);
        assert_eq!(e.ids, [0, 5, 5, 5, 2]);
        assert_eq!(e.offsets[0], (0, 0));
        assert_eq!(t.encode("", true).ids, [0, 2]);
        assert_eq!(t.id_to_token(7), Some("\u{2581}ab"));
        assert_eq!(t.token_to_id("</s>"), Some(2));
        let b = t.pad(&[t.encode("a", true), t.encode("a a", true)]);
        assert_eq!(b.input_ids, [0, 5, 2, 1, 0, 5, 5, 2]);
        assert_eq!(b.attention_mask, [1, 1, 1, 0, 1, 1, 1, 1]);
    }
}
