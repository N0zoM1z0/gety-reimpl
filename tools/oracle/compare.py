"""Compare our recorded search results with the reference's.

Usage:
    python3 -I tools/oracle/compare.py build/oracle/ref.jsonl build/ours/ours.jsonl [--semantic] [--show]

Both files hold one line per (query, semantic) pair in the reference CLI's
JSON shape. Documents are matched by path relative to the corpus folder.
Per query it reports whether the result sets agree, whether the order
agrees (documents with equal reference scores may swap), whether every
shared document has the same match_score (±1e-4), the same
matched_strategies, and how many snippets highlight the same words.
Exit status is non-zero when any set differs.
"""

import json
import sys


def key(path):
    p = (path or "").replace("\\", "/").lower()
    i = p.find("/gy-")
    return p[i:] if i >= 0 else p


def load(path, semantic):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("semantic") != semantic or "error" in r:
            continue
        out[r["query"]] = r["response"]["results"]
    return out


def words(snips):
    w = set()
    for s in snips:
        t = s["highlighted_text"]["text"].encode("utf-16-le")
        for h in s["highlighted_text"]["highlights"]:
            r = h["utf16_range"]
            w.add(t[2 * r["start"] : 2 * r["end"]].decode("utf-16-le", "replace").lower())
    return w


def main():
    semantic = "--semantic" in sys.argv
    show = "--show" in sys.argv
    ref = load(sys.argv[1], semantic)
    ours = load(sys.argv[2], semantic)
    stats = dict(queries=0, sets=0, order=0, scores=0, strategies=0, snippet_words=0)
    for q, rr in ref.items():
        if q not in ours:
            continue
        stats["queries"] += 1
        oo = ours[q]
        ra = {key(x["meta_info"]["doc_link"]["data"]): x for x in rr}
        oa = {key(x["meta_info"]["doc_link"]["data"]): x for x in oo}
        same_set = set(ra) == set(oa)
        stats["sets"] += same_set
        # Order: positions may differ only within runs of equal reference score.
        order_ok = same_set
        if same_set:
            for i, x in enumerate(oo):
                k = key(x["meta_info"]["doc_link"]["data"])
                if abs(ra[k]["match_score"] - rr[i]["match_score"]) > 1e-4:
                    order_ok = False
                    break
        stats["order"] += order_ok
        shared = set(ra) & set(oa)
        stats["scores"] += all(abs(ra[k]["match_score"] - oa[k]["match_score"]) < 1e-4 for k in shared)
        stats["strategies"] += all(ra[k]["matched_strategies"] == oa[k]["matched_strategies"] for k in shared)
        # Snippets present on both sides or neither, and every highlighted
        # reference word highlighted by us too.
        stats["snippet_words"] += all(words(ra[k]["snippets"]) <= words(oa[k]["snippets"]) and
                                      (not ra[k]["snippets"]) == (not oa[k]["snippets"]) for k in shared)
        if show and not (same_set and order_ok):
            print(f"DIFF {q!r}: sets {'=' if same_set else '≠'} order {'=' if order_ok else '≠'}")
            print("   ref ", [(x["title"]["text"][:22], round(x["match_score"], 3), x["matched_strategies"]) for x in rr[:6]])
            print("   ours", [(x["title"]["text"][:22], round(x["match_score"], 3), x["matched_strategies"]) for x in oo[:6]])
    n = stats["queries"]
    print(f"{'semantic' if semantic else 'lexical'} queries compared: {n}")
    for k in ("sets", "order", "scores", "strategies", "snippet_words"):
        print(f"  {k:14} {stats[k]}/{n}")
    sys.exit(0 if stats["sets"] == n else 1)


if __name__ == "__main__":
    main()
