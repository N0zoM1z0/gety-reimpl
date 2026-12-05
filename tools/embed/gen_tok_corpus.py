"""Generate the tokenizer parity corpus (one JSON string per line).

Usage:
    python3 -I tools/embed/gen_tok_corpus.py <tokenizer.json> <out.jsonl> [<text-dir> ...]

The corpus is written by this script, not taken from anywhere:

- hand-written cases: many scripts, accents, emoji and ZWJ sequences,
  full-width forms, ligatures, control chars, whitespace runs, CRLF, URLs,
  code identifiers, special-token text, empty and whitespace-only strings;
- every key of the tokenizer's SentencePiece normalization map
  (precompiled charsmap), in context and next to other keys (eight per
  line), so each normalization rule and its offset alignment is exercised;
- every Unicode scalar value of planes 0-3 and 14 in runs of 48, so each
  char's normalization and unknown-char handling is exercised;
- seeded random mixtures of all of the above;
- long inputs (a long word, a long mixed document);
- optionally every file below the given directories (e.g. the synthetic
  oracle corpus), whole and line by line.
"""

import base64
import json
import os
import random
import struct
import sys

HAND = [
    "", " ", "  ", "\t", "\n", "\r\n", " \t\n\r\x0b\x0c ", "   leading", "trailing   ", "a  b   c    d",
    "Hello, world! This is a test.", "The quick brown fox jumps over the lazy dog.",
    "我们在北京大学学习自然语言处理。", "日本語のテキストを分割します。カタカナとひらがな。", "한국어 형태소 분석기 테스트입니다.",
    "النص العربي مع التشكيل: مَرْحَبًا بِكُمْ", "हिन्दी पाठ का परीक्षण क्षत्रिय", "Привет, мир! Ёжик в тумане.",
    "Ελληνικά κείμενα με τόνους", "ภาษาไทยไม่มีช่องว่าง", "עברית עם ניקוד: שָׁלוֹם", "Tiếng Việt có dấu: Hà Nội",
    "café naïve résumé Zürich São Paulo crème brûlée façade jalapeño", "e\u0301 a\u0300 o\u0308 n\u0303",
    "ﬁnance ﬂow ﬀ ﬃ ﬄ Ǆ ǅ ǆ Ⅻ ⅻ ㎏ ㎡ ℃ № ™ ½ ¼ ²³", "ＡＢＣ　ｄｅｆ　１２３！？（）", "ｶﾀｶﾅ ﾊﾞﾋﾟ",
    "\U0001F600\U0001F44D\U0001F3FD \U0001F468\u200D\U0001F469\u200D\U0001F467\u200D\U0001F466 \U0001F1E8\U0001F1F3",
    "\u2764\ufe0f \u0031\ufe0f\u20e3 \U0001F3F3\ufe0f\u200d\U0001F308", "zero\u200bwidth\u200cjoin\u200dner\u2060",
    "\x00\x01\x02 control \x07\x08\x1b[0m \x7f\x80\x9f", "soft\u00adhyphen non\u00a0breaking\u202fspace",
    "line\u2028sep para\u2029sep nel\u0085x", "tab\tseparated\tvalues\n2\t3",
    "https://example.com/path?q=search%20index&lang=zh-CN#frag", "user@example.org", "C:\\Users\\name\\file.txt",
    "getUserName parse_config_file HTTPServer index_v2 fetchAll MAX_RETRY_COUNT xmlHttpRequest",
    "fn main() { println!(\"{}\", x.len()); } // comment", "SELECT * FROM chunks WHERE doc_iid = 42;",
    "3.14159 2,718 1e-9 -42 +7 1/2 50% $100 €20 ¥300", "2026-12-05T07:00:00+08:00",
    "<s> </s> <pad> <unk> <mask> <s></s><s>x</s>", "a<s>b", "<<s>>", "</s", "<mask>mask", "▁ ▁▁ x▁y",
    "＜s＞ ＜/s＞", "Supercalifragilisticexpialidocious" * 3, "a" * 300, "中" * 300, "\U0001F600" * 50,
    "mixed中文English日本語한국어العربيةрусский", "数字123和English混合ABC", "!!!???...,,,;;;:::",
    "\u3000\u3000全角空格\u3000", "\ufeffBOM at start", "\ud7a3\u1100\u1161\u11a8", "\u0915\u094d\u0937",
    "x\u0301\u0302\u0303\u0304\u0305\u0306", "\u00e9\u0301", "Å Å Å", "ﾞﾟ", "\u0f00\u0f01", "\U00010000\U0001d400\U0001d7ce",
]


def charsmap_keys(tokenizer_path):
    with open(tokenizer_path, encoding="utf-8") as fh:
        tj = json.load(fh)
    norm = tj.get("normalizer") or {}
    items = norm.get("normalizers", [norm]) if norm.get("type") == "Sequence" else [norm]
    b64 = next((n.get("precompiled_charsmap") for n in items if n.get("type") == "Precompiled"), None)
    if not b64:
        return []
    data = base64.b64decode(b64)
    size = struct.unpack("<I", data[:4])[0]
    units = struct.unpack(f"<{size // 4}I", data[4:4 + size])

    def offset(u):
        return (u >> 10) << ((u & (1 << 9)) >> 6)

    keys = []
    stack = [(offset(units[0]), b"")]
    while stack:
        node, prefix = stack.pop()
        for c in range(1, 256):
            pos = node ^ c
            if pos >= len(units):
                continue
            u = units[pos]
            if (u & 0x800000FF) != c:
                continue
            child = pos ^ offset(u)
            key = prefix + bytes([c])
            if (u >> 8) & 1:
                try:
                    keys.append(key.decode("utf-8"))
                except UnicodeDecodeError:
                    pass
            stack.append((child, key))
    return sorted(set(keys))


def scalar_runs():
    out = []
    for plane in (0, 1, 2, 3, 14):
        cps = [cp for cp in range(plane << 16, (plane + 1) << 16) if not 0xD800 <= cp <= 0xDFFF]
        for i in range(0, len(cps), 48):
            out.append("".join(chr(cp) for cp in cps[i:i + 48]))
    return out


def random_mixtures(keys, rng, n):
    pools = [
        list("abcdefghijklmnopqrstuvwxyz ABCXYZ0123456789.,;:!?'\"()[]{}<>/\\-_=+*&^%$#@~`|"),
        list("我们在北京大学学习自然语言处理日本語のテキストカタカナ한국어형태소"),
        list("éèêëàâäîïôöûüçñßøåæœ"), ["\u0301", "\u0308", "\u0300", "\u0327", "\u20e3", "\ufe0f", "\u200d"],
        [" ", "  ", "\t", "\n", "\r\n", "\r", "\u3000", "\u00a0", "\x0b", "\x0c", "\u2028", "\u0085"],
        ["\x00", "\x01", "\x1f", "\x7f", "\u200b", "\u00ad", "\ufeff", "\u2060"],
        ["\U0001F600", "\U0001F468", "\U0001F3FD", "\U0001F1E8", "\U0001F1F3", "\u2764", "\U0001F308"],
        ["<s>", "</s>", "<pad>", "<unk>", "<mask>", "▁", "▁▁"],
        keys or ["ﬁ"],
    ]
    out = []
    for _ in range(n):
        parts = []
        for _ in range(rng.randint(1, 40)):
            pool = rng.choice(pools)
            parts.append(rng.choice(pool))
        out.append("".join(parts))
    return out


def files_under(dirs):
    out = []
    for d in dirs:
        for root, _, names in os.walk(d):
            for name in sorted(names):
                try:
                    with open(os.path.join(root, name), encoding="utf-8", newline="") as fh:
                        text = fh.read()
                except (UnicodeDecodeError, OSError):
                    continue
                out.append(text)
                out.extend(line for line in text.splitlines(keepends=True) if line)
                out.append(name)
    return out


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    tokenizer_path, out_path, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
    rng = random.Random(20261205)
    keys = charsmap_keys(tokenizer_path)
    corpus = list(HAND)
    for i in range(0, len(keys), 8):
        group = keys[i:i + 8]
        corpus.append(" ".join(f"a{k}b" for k in group) + " " + "".join(group) + "\u0301")
        corpus.append(group[0])
    corpus.extend(scalar_runs())
    corpus.extend(random_mixtures(keys, rng, 4000))
    corpus.append("".join(rng.choice("abcdefghij") for _ in range(20000)))
    corpus.append(" ".join(random_mixtures(keys, rng, 3000)))
    corpus.extend(files_under(dirs))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for s in corpus:
            fh.write(json.dumps(s, ensure_ascii=True) + "\n")
    print(f"{len(corpus)} strings ({len(keys)} charsmap keys) -> {out_path}")


if __name__ == "__main__":
    main()
