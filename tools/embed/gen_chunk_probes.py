"""Generate Markdown probe documents for measuring the reference's chunker.

Usage:
    python3 -I tools/embed/gen_chunk_probes.py <out-dir> [--round2 | --validation]

Each probe isolates one question about how the reference cuts a document's
content into token windows (see docs/reverse-engineering/06-chunking.md):
where a paragraph break or a line break is accepted as a chunk end, what
happens without any break, how sentence punctuation is treated, how many
chunks a document of exactly N tokens gets, and edge cases (empty files,
CRLF, special-token text, a title that tokenizes into many tokens).

The filler words below are single tokens of the XLM-R SentencePiece
vocabulary ("▁the", "▁and", ...), so a probe's token positions are known
without running a tokenizer; `chunk_study.py` re-tokenizes and reports the
actual positions anyway. Index the folder with the oracle (Markdown has
semantic indexing on by default) and then run `chunk_study.py` on a copy of
the oracle profile's database. Nothing here comes from a real profile.
"""

import os
import random
import shutil
import sys

FILL = "the and of to in is was for on with".split()
LONG = "international information development university government".split()


def words(n, start=0, vocab=FILL):
    """n single-token words, space separated, no punctuation."""
    return " ".join(vocab[(start + i) % len(vocab)] for i in range(n))


def doc_with(k, sep, tail=400, vocab=FILL):
    """k filler tokens (indices 0..k-1), the separator, then filler."""
    return words(k, vocab=vocab) + sep + words(tail, start=3, vocab=vocab)


def probes():
    out = {}
    # Paragraph break as a bare "▁" token (blank line followed by CJK):
    # the "▁" is token k. Sweep k across the window's first half.
    for k in range(96, 136):
        out[f"p1 para k{k:03d}"] = doc_with(k, "\n\n中文 ")
    for k in (100, 115, 120, 124, 125, 126, 130):
        out[f"p1 para long k{k:03d}"] = doc_with(k, "\n\n中文 ", vocab=LONG)
    # Single line break: token k-1 is the last one before "\n".
    for k in (5, 20, 40, 48, 49, 50, 51, 52, 60, 80, 100, 110, 120, 123, 124, 125, 126, 127, 130, 150, 200, 249, 250):
        out[f"p2 line k{k:03d}"] = doc_with(k, "\nthe ")
    # No break at all: hard cut, with single-token and multi-token words.
    out["p3 hard single"] = words(700)
    out["p3 hard dumpling"] = " ".join(["dumpling"] * 300)
    out["p3 hard mixed"] = " ".join(["dumpling", "the", "international", "simmer", "of"] * 120)
    out["p3 hard cjk"] = "星系望远镜行星轨道星云彗星日食黑洞引力光谱观测站" * 40
    # Sentence punctuation without a newline, at token k (k=200).
    for name, sep in [("dot", ". "), ("bang", "! "), ("qmark", "? "), ("semi", "; "), ("comma", ", "),
                      ("colon", ": "), ("cjkstop", " 中文。中文 "), ("cjkcomma", " 中文，中文 ")]:
        out[f"p4 sent {name}"] = doc_with(200, sep)
    # Paragraph-break variants at k=200 (inside the second half).
    variants = [
        ("lf2 cjk", "\n\n中文 "), ("lf3 cjk", "\n\n\n中文 "), ("lf4 cjk", "\n\n\n\n中文 "),
        ("crlf2 cjk", "\r\n\r\n中文 "), ("lf sp lf cjk", "\n \n中文 "), ("sp lf2 cjk", " \n\n中文 "),
        ("lf2 sp cjk", "\n\n 中文 "), ("tab lf tab lf cjk", "\t\n\t\n中文 "), ("lf2 word", "\n\nthe "),
        ("lf2 hash", "\n\n# the "), ("lf2 pipe", "\n\n| the "), ("crlf word", "\r\nthe "),
        ("cr word", "\rthe "), ("lf cjk", "\n中文 "), ("ps cjk", " 中文 "), ("ls word", " the "),
        ("vt2 cjk", "\x0b\x0b中文 "), ("ff2 cjk", "\x0c\x0c中文 "), ("nel2 cjk", "\u0085\u0085中文 "),
        ("lf2 special", "\n\n<s> the "),
    ]
    for name, sep in variants:
        out[f"p5 var {name}"] = doc_with(200, sep)
    # Priority between kinds: paragraph at 140 and line at 240; line at 140
    # and paragraph at 240; paragraph in the first half and a line later.
    out["p6 para140 line240"] = words(140) + "\n\n中文 " + words(99, 3) + "\nthe " + words(300, 5)
    out["p6 line140 para240"] = words(141) + "\nthe " + words(98, 3) + "\n\n中文 " + words(300, 5)
    out["p6 para60 line100"] = words(60) + "\n\n中文 " + words(38, 3) + "\nthe " + words(300, 5)
    out["p6 para60 only"] = words(60) + "\n\n中文 " + words(400, 3)
    out["p6 line30 para90"] = words(31) + "\nthe " + words(58, 3) + "\n\n中文 " + words(400, 5)
    # Document lengths around the window size (tokens, no breaks).
    for n in (1, 248, 249, 250, 251, 252, 299, 300, 301, 449, 450, 451, 452):
        out[f"p7 len {n:03d}"] = words(n)
    # Edge cases.
    out["p8 empty"] = ""
    out["p8 blank lines"] = "\n\n\n"
    out["p8 spaces"] = "   "
    out["p8 one word"] = "hello"
    out["p8 special tokens"] = words(120) + " <s> </s> <pad> <unk> <mask> " + words(300, 2)
    out["p8 crlf doc"] = "\r\n".join(words(12, i) + "." for i in range(80)) + "\r\n"
    # A realistic long Markdown document for overall validation.
    rng = random.Random(20261205)
    lines = ["# Probe long document", ""]
    for sec in range(40):
        lines += [f"## Part {sec}", ""]
        for _ in range(rng.randint(2, 7)):
            r = rng.random()
            if r < 0.15:
                lines.append("- " + words(rng.randint(3, 12), rng.randint(0, 9)))
            elif r < 0.25:
                lines.append("".join(rng.choice("星系望远镜行星轨道星云彗星日食黑洞") for _ in range(rng.randint(5, 30))) + "。")
            elif r < 0.3:
                lines += ["```", "fn main() { println!(\"hi\"); }", "```"]
            elif r < 0.35:
                lines += ["| a | b |", "| --- | --- |", "| 1 | 2 |"]
            else:
                lines.append(words(rng.randint(5, 40), rng.randint(0, 9)).capitalize() + ".")
        lines.append("")
    out["p9 long markdown"] = "\n".join(lines) + "\n"
    return out


def probes2():
    """Second round: which punctuation ends a sentence, and the thresholds
    of the sentence level and of a break placed before a blank-line gap."""
    out = {}
    seps = [
        ("fw bang", "！"), ("fw qmark", "？"), ("fw semi", "；"), ("ellipsis", "…"), ("fw dot", "．"),
        ("halfwidth stop", "｡"), ("dot cjk", ".中文 "), ("bang cjk", "!中文 "), ("dot tab", ".\t"),
        ("dot nbsp", ". "), ("dot ideo", ".　"), ("dot quote", '." '), ("dot paren", ".) "),
        ("dot rquote", ".” "), ("cjkstop space", " 中文。 "), ("cjkstop word", " 中文。the "),
        ("dot3", "... "), ("dot word", ".the "), ("dot digit", ".5 "), ("dot lf cjk", ".\n中文 "),
        ("crlf cjk", "\r\n中文 "), ("cr cjk", "\r中文 "), ("lf3 hash", "\n\n\n# "), ("dot emoji", ".\U0001F600 "),
    ]
    for name, sep in seps:
        out[f"s2 sep {name}"] = doc_with(200, sep)
    for k in (100, 124, 125, 126):
        out[f"s2 dot k{k:03d}"] = doc_with(k, ". ")
    for k in (124, 125, 126, 127):
        out[f"s2 gap para k{k:03d}"] = doc_with(k, "\n\n\n中文 ")
    return out


def validation():
    """Third set, not designed around any rule: varied realistic Markdown
    documents (headings, lists, code, tables, quotes, CJK and Latin prose,
    abbreviations, decimals, URLs, emoji, CRLF files) of 300 to 20 000
    tokens, used only to check the finished splitter."""
    rng = random.Random(4242)
    en = ("the of and to in is was for on with as by at from this that which are be has have not it an or were "
          "their been more about when there can all also into other some time only search index model chunk "
          "token window overlap budget galaxy kitchen travel compiler runtime memory").split()
    zh = "我们 在 北京 大学 学习 自然 语言 处理 搜索 引擎 文档 向量 模型 分块 重叠 窗口 天文 望远镜".split()
    ja = "日本語 の テキスト を 分割 します カタカナ ひらがな 東京 検索".split()

    def sentence():
        r = rng.random()
        if r < 0.2:
            return "".join(rng.choice(zh) for _ in range(rng.randint(4, 30))) + rng.choice("。。。！？；，")
        if r < 0.27:
            return "".join(rng.choice(ja) for _ in range(rng.randint(3, 15))) + rng.choice("。！？")
        words = [rng.choice(en) for _ in range(rng.randint(3, 35))]
        if rng.random() < 0.15:
            words.insert(rng.randrange(len(words)), rng.choice(["e.g.", "i.e.", "3.14", "v2.0", "U.S.", "etc.",
                                                                 "https://example.com/a.b?c=d", "(see above)",
                                                                 "\"quoted.\"", "\U0001F600", "…", "--", "x86_64"]))
        s = " ".join(words)
        return s[:1].upper() + s[1:] + rng.choice([".", ".", ".", "!", "?", "", ":", ";", "...", ".)"])

    def paragraph():
        sep = rng.choice([" ", " ", "\n", "  "])
        return sep.join(sentence() for _ in range(rng.randint(1, 12)))

    out = {}
    for d in range(60):
        target = rng.choice([300, 600, 1200, 2500, 5000, 20000])
        blocks = [f"# Validation document {d}"]
        size = 0
        while size < target * 3:
            r = rng.random()
            if r < 0.08:
                block = "#" * rng.randint(2, 4) + " " + sentence().rstrip(".!?")
            elif r < 0.16:
                block = "\n".join(f"{rng.choice(['-', '*', '1.', '2.'])} {sentence()}" for _ in range(rng.randint(2, 8)))
            elif r < 0.21:
                block = "```\n" + "\n".join(f"let x{i} = {i} * 2; // {rng.choice(en)}" for i in range(rng.randint(2, 15))) + "\n```"
            elif r < 0.25:
                block = "| a | b |\n| --- | --- |\n" + "\n".join(f"| {rng.choice(en)} | {rng.randint(0, 999)} |" for _ in range(rng.randint(1, 6)))
            elif r < 0.29:
                block = "> " + sentence()
            elif r < 0.31:
                block = sentence() + "\n\n\n" + sentence()
            else:
                block = paragraph()
            blocks.append(block)
            size += len(block)
        text = "\n\n".join(blocks) + "\n"
        if d % 10 == 3:
            text = text.replace("\n", "\r\n")
        if d % 10 == 7:
            text = text.replace(". ", ".\t")
        out[f"v3 doc {d:02d}"] = text
    return out


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    root = sys.argv[1]
    if os.path.isdir(root):
        shutil.rmtree(root)
    os.makedirs(root)
    if sys.argv[2:] in (["--round2"], ["--validation"]):
        docs = probes2() if sys.argv[2] == "--round2" else validation()
        for name, text in docs.items():
            with open(os.path.join(root, name + ".md"), "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
        print(f"wrote {len(docs)} files under {root}")
        return
    docs = probes()
    for name, text in docs.items():
        with open(os.path.join(root, name + ".md"), "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
    # A title of one token per character ("▁a", "~", "b", "~", ...) that is
    # longer than one window: 252 characters + ".md" = 255 bytes.
    title = "~".join("abcdefghijklmnopqrstuvwxyz"[i % 26] for i in range(126)) + "~"
    with open(os.path.join(root, title + ".md"), "w", encoding="utf-8", newline="") as fh:
        fh.write("Title probe.\n")
    print(f"wrote {len(docs) + 1} files under {root}")


if __name__ == "__main__":
    main()
