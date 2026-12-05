//! HTML character references: the HTML 4 named set, the frequent HTML 5
//! additions and numeric references (with the Windows-1252 remapping of
//! 0x80..0x9F that browsers apply).

use std::collections::HashMap;
use std::sync::OnceLock;

#[rustfmt::skip]
const NAMED: &[(&str, u32)] = &[
    // Markup-significant and HTML 4 "special" set.
    ("quot", 34), ("amp", 38), ("apos", 39), ("lt", 60), ("gt", 62),
    ("OElig", 338), ("oelig", 339), ("Scaron", 352), ("scaron", 353), ("Yuml", 376),
    ("circ", 710), ("tilde", 732), ("ensp", 8194), ("emsp", 8195), ("thinsp", 8201),
    ("zwnj", 8204), ("zwj", 8205), ("lrm", 8206), ("rlm", 8207), ("ndash", 8211),
    ("mdash", 8212), ("lsquo", 8216), ("rsquo", 8217), ("sbquo", 8218), ("ldquo", 8220),
    ("rdquo", 8221), ("bdquo", 8222), ("dagger", 8224), ("Dagger", 8225), ("permil", 8240),
    ("lsaquo", 8249), ("rsaquo", 8250), ("euro", 8364),
    // Latin-1.
    ("nbsp", 160), ("iexcl", 161), ("cent", 162), ("pound", 163), ("curren", 164),
    ("yen", 165), ("brvbar", 166), ("sect", 167), ("uml", 168), ("copy", 169),
    ("ordf", 170), ("laquo", 171), ("not", 172), ("shy", 173), ("reg", 174),
    ("macr", 175), ("deg", 176), ("plusmn", 177), ("sup2", 178), ("sup3", 179),
    ("acute", 180), ("micro", 181), ("para", 182), ("middot", 183), ("cedil", 184),
    ("sup1", 185), ("ordm", 186), ("raquo", 187), ("frac14", 188), ("frac12", 189),
    ("frac34", 190), ("iquest", 191), ("Agrave", 192), ("Aacute", 193), ("Acirc", 194),
    ("Atilde", 195), ("Auml", 196), ("Aring", 197), ("AElig", 198), ("Ccedil", 199),
    ("Egrave", 200), ("Eacute", 201), ("Ecirc", 202), ("Euml", 203), ("Igrave", 204),
    ("Iacute", 205), ("Icirc", 206), ("Iuml", 207), ("ETH", 208), ("Ntilde", 209),
    ("Ograve", 210), ("Oacute", 211), ("Ocirc", 212), ("Otilde", 213), ("Ouml", 214),
    ("times", 215), ("Oslash", 216), ("Ugrave", 217), ("Uacute", 218), ("Ucirc", 219),
    ("Uuml", 220), ("Yacute", 221), ("THORN", 222), ("szlig", 223), ("agrave", 224),
    ("aacute", 225), ("acirc", 226), ("atilde", 227), ("auml", 228), ("aring", 229),
    ("aelig", 230), ("ccedil", 231), ("egrave", 232), ("eacute", 233), ("ecirc", 234),
    ("euml", 235), ("igrave", 236), ("iacute", 237), ("icirc", 238), ("iuml", 239),
    ("eth", 240), ("ntilde", 241), ("ograve", 242), ("oacute", 243), ("ocirc", 244),
    ("otilde", 245), ("ouml", 246), ("divide", 247), ("oslash", 248), ("ugrave", 249),
    ("uacute", 250), ("ucirc", 251), ("uuml", 252), ("yacute", 253), ("thorn", 254),
    ("yuml", 255),
    // Greek, mathematical and other symbols.
    ("fnof", 402), ("Alpha", 913), ("Beta", 914), ("Gamma", 915), ("Delta", 916),
    ("Epsilon", 917), ("Zeta", 918), ("Eta", 919), ("Theta", 920), ("Iota", 921),
    ("Kappa", 922), ("Lambda", 923), ("Mu", 924), ("Nu", 925), ("Xi", 926),
    ("Omicron", 927), ("Pi", 928), ("Rho", 929), ("Sigma", 931), ("Tau", 932),
    ("Upsilon", 933), ("Phi", 934), ("Chi", 935), ("Psi", 936), ("Omega", 937),
    ("alpha", 945), ("beta", 946), ("gamma", 947), ("delta", 948), ("epsilon", 949),
    ("zeta", 950), ("eta", 951), ("theta", 952), ("iota", 953), ("kappa", 954),
    ("lambda", 955), ("mu", 956), ("nu", 957), ("xi", 958), ("omicron", 959),
    ("pi", 960), ("rho", 961), ("sigmaf", 962), ("sigma", 963), ("tau", 964),
    ("upsilon", 965), ("phi", 966), ("chi", 967), ("psi", 968), ("omega", 969),
    ("thetasym", 977), ("upsih", 978), ("piv", 982), ("bull", 8226), ("hellip", 8230),
    ("prime", 8242), ("Prime", 8243), ("oline", 8254), ("frasl", 8260), ("weierp", 8472),
    ("image", 8465), ("real", 8476), ("trade", 8482), ("alefsym", 8501), ("larr", 8592),
    ("uarr", 8593), ("rarr", 8594), ("darr", 8595), ("harr", 8596), ("crarr", 8629),
    ("lArr", 8656), ("uArr", 8657), ("rArr", 8658), ("dArr", 8659), ("hArr", 8660),
    ("forall", 8704), ("part", 8706), ("exist", 8707), ("empty", 8709), ("nabla", 8711),
    ("isin", 8712), ("notin", 8713), ("ni", 8715), ("prod", 8719), ("sum", 8721),
    ("minus", 8722), ("lowast", 8727), ("radic", 8730), ("prop", 8733), ("infin", 8734),
    ("ang", 8736), ("and", 8743), ("or", 8744), ("cap", 8745), ("cup", 8746),
    ("int", 8747), ("there4", 8756), ("sim", 8764), ("cong", 8773), ("asymp", 8776),
    ("ne", 8800), ("equiv", 8801), ("le", 8804), ("ge", 8805), ("sub", 8834),
    ("sup", 8835), ("nsub", 8836), ("sube", 8838), ("supe", 8839), ("oplus", 8853),
    ("otimes", 8855), ("perp", 8869), ("sdot", 8901), ("lceil", 8968), ("rceil", 8969),
    ("lfloor", 8970), ("rfloor", 8971), ("lang", 10216), ("rang", 10217), ("loz", 9674),
    ("spades", 9824), ("clubs", 9827), ("hearts", 9829), ("diams", 9830),
    // Frequent HTML 5 additions.
    ("AMP", 38), ("LT", 60), ("GT", 62), ("QUOT", 34), ("COPY", 169), ("REG", 174),
    ("TRADE", 8482), ("Tab", 9), ("NewLine", 10), ("excl", 33), ("num", 35),
    ("dollar", 36), ("percnt", 37), ("lpar", 40), ("rpar", 41), ("ast", 42),
    ("plus", 43), ("comma", 44), ("period", 46), ("sol", 47), ("colon", 58),
    ("semi", 59), ("equals", 61), ("quest", 63), ("commat", 64), ("lsqb", 91),
    ("lbrack", 91), ("bsol", 92), ("rsqb", 93), ("rbrack", 93), ("Hat", 94),
    ("lowbar", 95), ("grave", 96), ("lcub", 123), ("lbrace", 123), ("verbar", 124),
    ("vert", 124), ("rcub", 125), ("rbrace", 125), ("half", 189), ("centerdot", 183),
    ("hyphen", 8208), ("dash", 8208), ("hairsp", 8202), ("numsp", 8199),
    ("puncsp", 8200), ("emsp13", 8196), ("emsp14", 8197), ("ZeroWidthSpace", 8203),
    ("NoBreak", 8288), ("MediumSpace", 8287), ("NonBreakingSpace", 160), ("lsquor", 8218),
    ("ldquor", 8222), ("bullet", 8226), ("check", 10003), ("checkmark", 10003),
    ("cross", 10007), ("star", 9734), ("starf", 9733), ("nearr", 8599), ("dot", 729),
    ("deg", 176), ("micro", 181), ("larrhk", 8617), ("rarrhk", 8618), ("nldr", 8229),
    ("mldr", 8230), ("trie", 8796), ("ell", 8467), ("phone", 9742), ("female", 9792),
    ("male", 9794), ("sharp", 9839), ("flat", 9837), ("natural", 9838), ("copysr", 8471),
    ("ohm", 937), ("angst", 197), ("caret", 8257), ("bigstar", 9733), ("diamond", 8900),
    ("square", 9633), ("squ", 9633), ("rect", 9645), ("utri", 9653), ("dtri", 9663),
    ("ltri", 9667), ("rtri", 9657), ("sext", 10038), ("malt", 10016), ("frac13", 8531),
    ("frac23", 8532), ("frac15", 8533), ("frac18", 8539), ("frac38", 8540),
    ("frac58", 8541), ("frac78", 8542), ("inodot", 305), ("imath", 305), ("Lstrok", 321),
    ("lstrok", 322), ("Zcaron", 381), ("zcaron", 382), ("Ccaron", 268), ("ccaron", 269),
    ("Ecaron", 282), ("ecaron", 283), ("Rcaron", 344), ("rcaron", 345), ("Ncaron", 327),
    ("ncaron", 328), ("Scedil", 350), ("scedil", 351), ("Gbreve", 286), ("gbreve", 287),
    ("Idot", 304), ("Aogon", 260), ("aogon", 261), ("Eogon", 280), ("eogon", 281),
    ("Sacute", 346), ("sacute", 347), ("Zacute", 377), ("zacute", 378), ("Zdot", 379),
    ("zdot", 380), ("Nacute", 323), ("nacute", 324), ("Cacute", 262), ("cacute", 263),
];

/// Legacy references browsers also accept without the trailing semicolon.
fn legacy_without_semicolon(name: &str) -> bool {
    matches!(
        name,
        "amp" | "lt" | "gt" | "quot" | "AMP" | "LT" | "GT" | "QUOT" | "COPY" | "REG"
    ) || lookup(name).is_some_and(|c| (160..=255).contains(&(c as u32)))
}

fn table() -> &'static HashMap<&'static str, char> {
    static TABLE: OnceLock<HashMap<&'static str, char>> = OnceLock::new();
    TABLE.get_or_init(|| {
        NAMED
            .iter()
            .filter_map(|&(n, c)| char::from_u32(c).map(|c| (n, c)))
            .collect()
    })
}

pub(crate) fn lookup(name: &str) -> Option<char> {
    table().get(name).copied()
}

/// Windows-1252 interpretation of numeric references 0x80..0x9F.
const C1_REMAP: [u16; 32] = [
    0x20AC, 0x81, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039,
    0x0152, 0x8D, 0x017D, 0x8F, 0x90, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
    0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x9D, 0x017E, 0x0178,
];

pub(crate) fn numeric(v: u32) -> char {
    match v {
        0 => '\u{fffd}',
        0x80..=0x9f => {
            char::from_u32(u32::from(C1_REMAP[(v - 0x80) as usize])).unwrap_or('\u{fffd}')
        }
        _ => char::from_u32(v).unwrap_or('\u{fffd}'),
    }
}

/// Decodes character references in `s`, appending to `out`.
pub(crate) fn decode_into(s: &str, out: &mut String) {
    let b = s.as_bytes();
    let mut last = 0;
    let mut i = 0;
    while let Some(off) = memchr::memchr(b'&', &b[i..]) {
        let amp = i + off;
        i = amp + 1;
        let Some((ch, end)) = parse_ref(b, amp) else {
            continue;
        };
        out.push_str(&s[last..amp]);
        out.push(ch);
        last = end;
        i = end;
    }
    out.push_str(&s[last..]);
}

pub(crate) fn decode(s: &str) -> std::borrow::Cow<'_, str> {
    if memchr::memchr(b'&', s.as_bytes()).is_none() {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    decode_into(s, &mut out);
    std::borrow::Cow::Owned(out)
}

/// Parses a reference starting at `b[amp] == b'&'`; returns the character
/// and the index just past the reference.
fn parse_ref(b: &[u8], amp: usize) -> Option<(char, usize)> {
    let mut j = amp + 1;
    if b.get(j) == Some(&b'#') {
        j += 1;
        let hex = matches!(b.get(j), Some(b'x' | b'X'));
        if hex {
            j += 1;
        }
        let start = j;
        let mut v: u32 = 0;
        while let Some(&c) = b.get(j) {
            let d = match c {
                b'0'..=b'9' => u32::from(c - b'0'),
                b'a'..=b'f' if hex => u32::from(c - b'a' + 10),
                b'A'..=b'F' if hex => u32::from(c - b'A' + 10),
                _ => break,
            };
            v = v
                .saturating_mul(if hex { 16 } else { 10 })
                .saturating_add(d);
            j += 1;
        }
        if j == start {
            return None;
        }
        if b.get(j) == Some(&b';') {
            j += 1;
        }
        return Some((numeric(v.min(0x11_0000)), j));
    }
    let start = j;
    while j < b.len() && j - start < 32 && b[j].is_ascii_alphanumeric() {
        j += 1;
    }
    if j == start {
        return None;
    }
    // ASCII alphanumerics only, so this is a valid str slice.
    let name = std::str::from_utf8(&b[start..j]).ok()?;
    if b.get(j) == Some(&b';') {
        return lookup(name).map(|c| (c, j + 1));
    }
    if legacy_without_semicolon(name) {
        return lookup(name).map(|c| (c, j));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes() {
        assert_eq!(
            decode("a &amp; b &lt;c&gt; &eacute;&#233;&#xE9; &#150; &bogus; &copy 1"),
            "a & b <c> ééé – &bogus; © 1"
        );
        assert_eq!(decode("&#0;&#x110000;"), "\u{fffd}\u{fffd}");
        assert_eq!(decode("AT&T"), "AT&T");
        assert_eq!(decode("&"), "&");
    }
}
