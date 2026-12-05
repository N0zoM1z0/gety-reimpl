//! A small reader for the block-style YAML subset that PaddleOCR/PaddleX
//! write as `inference.yml`: nested maps and sequences (including the
//! compact `- - x` and `- key: value` forms and sequences indented like
//! their key), plain, single- and double-quoted scalars, anchors (ignored)
//! and aliases (read as null). Flow collections (`[a, b]`, `{a: b}`) are
//! kept as plain strings; multi-line scalars are not supported.

/// A parsed YAML node. Scalars stay strings; callers parse numbers.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Yaml {
    Null,
    Str(String),
    Seq(Vec<Yaml>),
    Map(Vec<(String, Yaml)>),
}

impl Yaml {
    /// The value of `key` if this is a map.
    pub(crate) fn get(&self, key: &str) -> Option<&Yaml> {
        match self {
            Yaml::Map(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub(crate) fn as_seq(&self) -> Option<&[Yaml]> {
        match self {
            Yaml::Seq(s) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Yaml::Str(s) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn as_f64(&self) -> Option<f64> {
        self.as_str()?.trim().parse().ok()
    }

    /// The first map in a sequence of single-key maps (PaddleOCR's
    /// `transform_ops`) whose key is `key`, e.g. `NormalizeImage`.
    pub(crate) fn find_op(&self, key: &str) -> Option<&Yaml> {
        self.as_seq()?.iter().find_map(|item| item.get(key))
    }
}

struct Line {
    indent: usize,
    text: String,
    no: usize,
}

/// Parses a document. Errors carry the 1-based line number.
pub(crate) fn parse(src: &str) -> Result<Yaml, String> {
    let mut lines = Vec::new();
    for (i, raw) in src.lines().enumerate() {
        let raw = raw.trim_end_matches('\r');
        let trimmed = raw.trim_start_matches(' ');
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed == "---" || trimmed == "..." || trimmed.starts_with('%') {
            continue;
        }
        if trimmed.starts_with('\t') {
            return Err(format!("line {}: tab indentation", i + 1));
        }
        lines.push(Line { indent: raw.len() - trimmed.len(), text: trimmed.to_string(), no: i + 1 });
    }
    let mut p = Parser { lines, pos: 0 };
    if p.lines.is_empty() {
        return Ok(Yaml::Null);
    }
    let indent = p.lines[0].indent;
    let v = p.node(indent)?;
    if let Some(l) = p.lines.get(p.pos) {
        return Err(format!("line {}: unexpected content", l.no));
    }
    Ok(v)
}

struct Parser {
    lines: Vec<Line>,
    pos: usize,
}

fn is_seq_item(text: &str) -> bool {
    text == "-" || text.starts_with("- ")
}

/// Splits `key: value` (value possibly empty) outside quotes.
fn split_key(text: &str) -> Option<(String, &str)> {
    let bytes = text.as_bytes();
    let key_end = match bytes.first() {
        Some(b'\'') | Some(b'"') => {
            let q = bytes[0];
            let mut i = 1;
            loop {
                match bytes.get(i) {
                    None => return None,
                    Some(&b) if b == q => {
                        if q == b'\'' && bytes.get(i + 1) == Some(&b'\'') {
                            i += 2;
                            continue;
                        }
                        break i + 1;
                    }
                    Some(b'\\') if q == b'"' => i += 2,
                    Some(_) => i += 1,
                }
            }
        }
        _ => {
            let mut i = 0;
            loop {
                match text[i..].find(':') {
                    None => return None,
                    Some(j) => {
                        let at = i + j;
                        if at + 1 == text.len() || bytes[at + 1] == b' ' {
                            break at;
                        }
                        i = at + 1;
                    }
                }
            }
        }
    };
    let rest = &text[key_end..];
    let rest = rest.strip_prefix(':')?;
    if !(rest.is_empty() || rest.starts_with(' ')) {
        return None;
    }
    let key = scalar(&text[..key_end]).ok()?;
    let key = match key {
        Yaml::Str(s) => s,
        _ => String::new(),
    };
    Some((key, trim_start(rest)))
}

impl Parser {
    fn peek(&self) -> Option<&Line> {
        self.lines.get(self.pos)
    }

    /// Parses the node starting at the current line, which must be indented
    /// by exactly `indent`.
    fn node(&mut self, indent: usize) -> Result<Yaml, String> {
        let Some(line) = self.peek() else { return Ok(Yaml::Null) };
        if line.indent != indent {
            return Ok(Yaml::Null);
        }
        if is_seq_item(&line.text) {
            self.seq(indent)
        } else if split_key(&line.text).is_some() {
            self.map(indent)
        } else {
            let v = scalar(&line.text).map_err(|e| format!("line {}: {e}", line.no))?;
            self.pos += 1;
            Ok(v)
        }
    }

    /// The value of a key or item whose inline part is empty: a nested
    /// block (deeper indentation), or a sequence at the parent's
    /// indentation when `seq_at` allows it (`key:\n- a`).
    fn block_value(&mut self, parent: usize, seq_at_parent: bool) -> Result<Yaml, String> {
        match self.peek() {
            Some(l) if l.indent > parent => {
                let ind = l.indent;
                self.node(ind)
            }
            Some(l) if seq_at_parent && l.indent == parent && is_seq_item(&l.text) => self.seq(parent),
            _ => Ok(Yaml::Null),
        }
    }

    /// Inline value text after `key:` or `- `: anchors are dropped, aliases
    /// become null, an empty remainder means a nested block follows.
    fn inline(&mut self, rest: &str, parent: usize, seq_at_parent: bool, no: usize) -> Result<Yaml, String> {
        let mut rest = rest;
        if rest.starts_with('&') {
            rest = rest.find(' ').map_or("", |i| trim_start(&rest[i..]));
        }
        if rest.starts_with('*') {
            return Ok(Yaml::Null);
        }
        if rest.is_empty() || rest.starts_with('#') {
            return self.block_value(parent, seq_at_parent);
        }
        scalar(rest).map_err(|e| format!("line {no}: {e}"))
    }

    fn map(&mut self, indent: usize) -> Result<Yaml, String> {
        let mut out = Vec::new();
        while let Some(line) = self.peek() {
            if line.indent != indent || is_seq_item(&line.text) {
                break;
            }
            let no = line.no;
            let text = line.text.clone();
            let Some((key, rest)) = split_key(&text) else {
                return Err(format!("line {no}: expected `key: value`"));
            };
            self.pos += 1;
            let v = self.inline(rest, indent, true, no)?;
            out.push((key, v));
        }
        Ok(Yaml::Map(out))
    }

    fn seq(&mut self, indent: usize) -> Result<Yaml, String> {
        let mut out = Vec::new();
        while let Some(line) = self.peek() {
            if line.indent != indent || !is_seq_item(&line.text) {
                break;
            }
            let rest = trim_start(&line.text[1..]).to_string();
            let no = line.no;
            if rest.is_empty() || rest.starts_with('&') || rest.starts_with('*') || rest.starts_with('#') {
                self.pos += 1;
                out.push(self.inline(&rest, indent, false, no)?);
                continue;
            }
            // Compact nested node (`- - x`, `- key: v`): reread the rest of
            // the line as a node indented to where the rest starts.
            let offset = line.text.len() - rest.len();
            if is_seq_item(&rest) || split_key(&rest).is_some() {
                let l = &mut self.lines[self.pos];
                l.indent += offset;
                l.text = rest;
                let ind = l.indent;
                out.push(self.node(ind)?);
            } else {
                self.pos += 1;
                out.push(scalar(&rest).map_err(|e| format!("line {no}: {e}"))?);
            }
        }
        Ok(Yaml::Seq(out))
    }
}

/// Parses one scalar: quoted (with YAML escapes) or plain (trailing ` #`
/// comment removed; `~`/`null` read as null).
fn scalar(text: &str) -> Result<Yaml, String> {
    let text = trim(text);
    if let Some(body) = text.strip_prefix('\'') {
        let mut out = String::new();
        let mut chars = body.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\'' {
                if chars.peek() == Some(&'\'') {
                    chars.next();
                    out.push('\'');
                    continue;
                }
                return trailing(chars.collect::<String>().as_str()).map(|_| Yaml::Str(out));
            }
            out.push(c);
        }
        return Err("unterminated single-quoted scalar".into());
    }
    if let Some(body) = text.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = body.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => return trailing(chars.as_str()).map(|_| Yaml::Str(out)),
                '\\' => {
                    let e = chars.next().ok_or("unterminated escape")?;
                    let hex = |chars: &mut std::str::Chars<'_>, n: usize| -> Result<char, String> {
                        let s: String = chars.by_ref().take(n).collect();
                        u32::from_str_radix(&s, 16).ok().and_then(char::from_u32).ok_or_else(|| format!("bad escape \\{e}{s}"))
                    };
                    out.push(match e {
                        '0' => '\0',
                        'a' => '\x07',
                        'b' => '\x08',
                        't' | '\t' => '\t',
                        'n' => '\n',
                        'v' => '\x0b',
                        'f' => '\x0c',
                        'r' => '\r',
                        'e' => '\x1b',
                        ' ' => ' ',
                        '"' => '"',
                        '/' => '/',
                        '\\' => '\\',
                        'N' => '\u{85}',
                        '_' => '\u{a0}',
                        'L' => '\u{2028}',
                        'P' => '\u{2029}',
                        'x' => hex(&mut chars, 2)?,
                        'u' => hex(&mut chars, 4)?,
                        'U' => hex(&mut chars, 8)?,
                        other => return Err(format!("unknown escape \\{other}")),
                    });
                }
                c => out.push(c),
            }
        }
        return Err("unterminated double-quoted scalar".into());
    }
    let plain = match text.find(" #") {
        Some(i) => trim(&text[..i]),
        None => text,
    };
    Ok(match plain {
        "~" | "null" | "Null" | "NULL" => Yaml::Null,
        s => Yaml::Str(s.to_string()),
    })
}

/// YAML whitespace is only space and tab; `str::trim` would also strip
/// dictionary entries such as U+3000 (ideographic space).
fn trim(s: &str) -> &str {
    s.trim_matches([' ', '\t'])
}

fn trim_start(s: &str) -> &str {
    s.trim_start_matches([' ', '\t'])
}

fn trailing(rest: &str) -> Result<(), String> {
    let rest = trim(rest);
    if rest.is_empty() || rest.starts_with('#') { Ok(()) } else { Err(format!("unexpected text after quoted scalar: {rest}")) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &str) -> Yaml {
        Yaml::Str(v.into())
    }

    #[test]
    fn paddle_layout() {
        let doc = "\
Global:
  model_name: PP-OCRv5_mobile_rec
Hpi:
  backend_configs:
    paddle_infer:
      trt_dynamic_shapes: &id001
        x:
        - - 1
          - 3
        - - 8
          - 3200
    tensorrt:
      dynamic_shapes: *id001
PreProcess:
  transform_ops:
  - DecodeImage:
      channel_first: false
      img_mode: BGR
  - DetLabelEncode: null
  - RecResizeImg:
      image_shape:
      - 3
      - 48
      - 320
PostProcess:
  name: CTCLabelDecode
  character_dict:
  - \u{3000}
  - a
  - '#'
  - ''''
  - '\"'
  - \"\\\\\"
  - \"\\u00e9\\t\"
  - ':'
  - C# # comment
  - 🇩🇪
";
        let y = parse(doc).unwrap();
        assert_eq!(y.get("Global").unwrap().get("model_name"), Some(&s("PP-OCRv5_mobile_rec")));
        let shapes = y.get("Hpi").unwrap().get("backend_configs").unwrap().get("paddle_infer").unwrap().get("trt_dynamic_shapes").unwrap();
        assert_eq!(
            shapes.get("x"),
            Some(&Yaml::Seq(vec![Yaml::Seq(vec![s("1"), s("3")]), Yaml::Seq(vec![s("8"), s("3200")])]))
        );
        assert_eq!(y.get("Hpi").unwrap().get("backend_configs").unwrap().get("tensorrt").unwrap().get("dynamic_shapes"), Some(&Yaml::Null));
        let ops = y.get("PreProcess").unwrap().get("transform_ops").unwrap();
        assert_eq!(ops.find_op("DecodeImage").unwrap().get("img_mode"), Some(&s("BGR")));
        assert_eq!(ops.find_op("DetLabelEncode"), Some(&Yaml::Null));
        let shape: Vec<f64> = ops.find_op("RecResizeImg").unwrap().get("image_shape").unwrap().as_seq().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(shape, [3.0, 48.0, 320.0]);
        let dict: Vec<&str> = y.get("PostProcess").unwrap().get("character_dict").unwrap().as_seq().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(dict, ["\u{3000}", "a", "#", "'", "\"", "\\", "é\t", ":", "C#", "🇩🇪"]);
    }

    #[test]
    fn errors_and_edge_cases() {
        assert!(parse("a: 'unterminated").is_err());
        assert!(parse("a: \"bad \\q\"").is_err());
        assert_eq!(parse("").unwrap(), Yaml::Null);
        assert_eq!(parse("a:\nb: 1").unwrap(), Yaml::Map(vec![("a".into(), Yaml::Null), ("b".into(), s("1"))]));
        assert_eq!(parse("url: http://x/y").unwrap().get("url"), Some(&s("http://x/y")));
        assert_eq!(parse("- a: 1\n  b: 2\n- c").unwrap(), Yaml::Seq(vec![Yaml::Map(vec![("a".into(), s("1")), ("b".into(), s("2"))]), s("c")]));
        assert_eq!(parse("k:\n  - x\n  - ~").unwrap().get("k"), Some(&Yaml::Seq(vec![s("x"), Yaml::Null])));
    }
}
