"""Generate the deterministic synthetic corpus the oracle indexes.

Usage:
    python3 -I tools/oracle/gen_corpus.py <out-dir> [--docs N] [--seed S]

The corpus exercises what the comparison needs to see: titles and folder
names in several scripts and naming styles, term frequency and document
length variation (BM25), exact phrases versus the same words far apart
(proximity ranking), CJK text without spaces, accented Latin, code
identifiers, and several text formats (plain text, Markdown, HTML, JSON,
CSV, source code, logs). Nothing in it comes from a real profile.
"""

import argparse
import json
import os
import random
import shutil

TOPICS = {
    "astronomy": {
        "en": "galaxy telescope planet orbit nebula comet asteroid eclipse supernova observatory spectrum gravity".split(),
        "zh": "天文 星系 望远镜 行星 轨道 星云 彗星 日食 黑洞 引力 光谱 观测站".split(),
    },
    "cooking": {
        "en": "recipe noodle dumpling sauce garlic ginger oven simmer braise seasoning spoon kitchen".split(),
        "zh": "烹饪 菜谱 火锅 面条 饺子 调料 大蒜 生姜 红烧 清蒸 厨房 味道".split(),
    },
    "finance": {
        "en": "budget invoice audit revenue expense ledger forecast quarterly payroll dividend balance account".split(),
        "zh": "财务 报表 预算 发票 审计 收入 支出 账簿 季度 工资 分红 余额".split(),
    },
    "software": {
        "en": "compiler database index search query parser runtime thread cache latency memory kernel".split(),
        "zh": "软件 编译器 数据库 索引 搜索 查询 解析器 线程 缓存 延迟 内存 内核".split(),
    },
    "travel": {
        "en": "flight hotel visa itinerary passport luggage airport train museum harbor island mountain".split(),
        "zh": "旅行 机票 酒店 签证 行程 护照 行李 机场 火车 博物馆 港口 海岛".split(),
    },
}

FILLER = (
    "the of and to in is was for on with as by at from this that which are be has have not "
    "it an or were their been more about when there can all also into other some time only"
).split()

EXTRA = {
    "ja": "東京 旅行 検索 データベース 図書館 天気 料理 会議 資料 写真".split(),
    "ko": "검색 데이터베이스 여행 회의 자료 사진 날씨 요리 도서관 계획".split(),
    "accent": "café résumé naïve Zürich São Paulo crème brûlée façade jalapeño".split(),
    "code": "getUserName parse_config_file HTTPServer index_v2 fetchAll MAX_RETRY_COUNT xmlHttpRequest".split(),
}

# Phrases planted verbatim in some documents and scattered in others.
PHRASES = [
    "quarterly budget report",
    "black hole telescope",
    "garlic noodle recipe",
    "search index latency",
    "hotel visa itinerary",
    "季度 预算 报表",
    "红烧 面条 菜谱",
]

EXTS = ["txt", "md", "html", "json", "csv", "py", "rs", "log", "xml"]


def sentence(rng, words, n):
    out = []
    for _ in range(n):
        out.append(rng.choice(words) if rng.random() < 0.55 else rng.choice(FILLER))
    s = " ".join(out)
    return s[:1].upper() + s[1:] + "."


def zh_sentence(rng, words, n):
    return "".join(rng.choice(words) for _ in range(n)) + "。"


def body(rng, topic, length, lang):
    t = TOPICS[topic]
    parts = []
    for _ in range(length):
        r = rng.random()
        if lang == "zh" or (lang == "mixed" and r < 0.4):
            parts.append(zh_sentence(rng, t["zh"], rng.randint(4, 12)))
        else:
            parts.append(sentence(rng, t["en"], rng.randint(6, 16)))
        if rng.random() < 0.08:
            k = rng.choice(list(EXTRA))
            parts.append(" ".join(rng.sample(EXTRA[k], 3)) + ".")
    return parts


def plant(rng, parts, i):
    """Plant a phrase verbatim, scattered, or not at all; and vary term counts."""
    mode = i % 5
    phrase = PHRASES[i % len(PHRASES)]
    if mode == 0:
        parts.insert(rng.randrange(len(parts) + 1), f"See the {phrase} for details.")
    elif mode == 1:
        words = phrase.split()
        for w in words:
            parts.insert(rng.randrange(len(parts) + 1), f"Note on {w} here.")
    elif mode == 2:
        reps = 1 + (i // 5) % 8
        parts.extend([f"{phrase.split()[0]} again."] * reps)
    return parts


def render(ext, title, parts):
    text = " ".join(parts)
    if ext == "md":
        out = [f"# {title}", ""]
        for j, p in enumerate(parts):
            if j and j % 6 == 0:
                out += ["", f"## Section {j // 6}", ""]
            out.append(p)
        out += ["", f"[related](./{title}.md)"]
        return "\n".join(out) + "\n"
    if ext == "html":
        paras = "".join(f"<p>{p}</p>\n" for p in parts)
        return f"<!DOCTYPE html>\n<html><head><title>{title}</title></head>\n<body><h1>{title}</h1>\n{paras}</body></html>\n"
    if ext == "json":
        return json.dumps({"title": title, "paragraphs": parts}, ensure_ascii=False, indent=2) + "\n"
    if ext == "csv":
        rows = ["id,title,text"] + [f'{j},"{title}","{p}"' for j, p in enumerate(parts)]
        return "\n".join(rows) + "\n"
    if ext == "py":
        lines = [f'"""{title}"""', ""] + [f"# {p}" for p in parts] + ["", "def getUserName():", "    return 'x'", ""]
        return "\n".join(lines)
    if ext == "rs":
        lines = [f"//! {title}", ""] + [f"// {p}" for p in parts] + ["", "fn parse_config_file() {}", ""]
        return "\n".join(lines)
    if ext == "log":
        return "".join(f"2026-11-{(j % 28) + 1:02d} INFO {p}\n" for j, p in enumerate(parts))
    if ext == "xml":
        items = "".join(f"  <item>{p}</item>\n" for p in parts)
        return f'<?xml version="1.0" encoding="utf-8"?>\n<doc title="{title}">\n{items}</doc>\n'
    return text + "\n"


def title_for(rng, topic, i):
    t = TOPICS[topic]
    style = i % 7
    a, b = rng.sample(t["en"], 2)
    z1, z2 = rng.sample(t["zh"], 2)
    return [
        f"{a} {b} notes",
        f"{a}_{b}_{i}",
        f"{a.capitalize()}{b.capitalize()}Draft",
        f"{z1}{z2}笔记",
        f"{a}-{z1}-{2020 + i % 7}",
        f"{rng.choice(EXTRA['accent'])} {a}",
        f"{rng.choice(EXTRA['ja'] + EXTRA['ko'])} {b}",
    ][style]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--docs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    topics = sorted(TOPICS)
    for i in range(args.docs):
        topic = topics[i % len(topics)]
        lang = ["en", "en", "zh", "mixed"][(i // len(topics)) % 4]
        length = [2, 5, 12, 40][(i // 3) % 4]
        if i == 7:
            length = 1500  # one long document for snippet and length normalisation checks
        parts = plant(rng, body(rng, topic, length, lang), i)
        ext = EXTS[i % len(EXTS)]
        title = title_for(rng, topic, i)
        folder = os.path.join(args.out, topic, str(2020 + i % 5), ["drafts", "final", "归档"][i % 3])
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, f"{title}.{ext}"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(render(ext, title, parts))
    # Edge cases: empty file, name-only matches, an extension-less file.
    edge = os.path.join(args.out, "edge cases")
    os.makedirs(edge, exist_ok=True)
    open(os.path.join(edge, "empty galaxy.txt"), "w").close()
    with open(os.path.join(edge, "README"), "w", encoding="utf-8") as fh:
        fh.write("A file without an extension about the search index.\n")
    with open(os.path.join(edge, "quarterly budget report.txt"), "w", encoding="utf-8") as fh:
        fh.write("Title-only match: the body talks about something else entirely.\n")
    print(f"wrote {args.docs + 3} files under {args.out}")


if __name__ == "__main__":
    main()
