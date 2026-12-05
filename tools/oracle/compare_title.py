"""Compare our title ranking with the reference's (tie-aware).

Usage:
    python3 -I tools/oracle/compare_title.py build/oracle/ref-paths.jsonl build/ours/title.jsonl

Reference title rankings come from tools/oracle/decompose.py (lexical runs
only). Ours come from `gy dev batch-title` (title, path, score per hit). Two
rankings agree when they contain the same documents and every reference
position holds a document whose score equals the score of the document we
put at that position — the reference breaks title-score ties
inconsistently between runs, so tied documents may come in either order.
Documents are matched by path (case-insensitive, separators normalised,
compared from the corpus folder on). Exit status is non-zero on any
disagreement.
"""

import json
import sys


def key(path):
    p = path.replace("\\", "/").lower()
    i = p.find("gy-oracle-corpus/")
    return p[i:] if i >= 0 else p


def main():
    ref = {}
    for line in open(sys.argv[1], encoding="utf-8"):
        r = json.loads(line)
        if r["semantic"] or not r.get("solved"):
            continue
        ref[r["query"]] = [key(r["docs"][d]["path"]) for d in r["title"]]
    ours = {}
    for line in open(sys.argv[2], encoding="utf-8"):
        r = json.loads(line)
        ours[r["query"]] = [(key(x["path"]), x["score"]) for x in r["results"]]
    agree = 0
    for q, want in ref.items():
        got = ours.get(q, [])
        score = dict(got)
        ok = sorted(want) == sorted(p for p, _ in got) and all(
            score.get(w) == got[i][1] for i, w in enumerate(want)
        )
        if ok:
            agree += 1
        else:
            print(f"DIFF {q!r}\n  ref  {want[:8]}\n  ours {[p for p, _ in got[:8]]}")
    print(f"title rankings identical (up to ties): {agree}/{len(ref)}")
    sys.exit(0 if agree == len(ref) else 1)


if __name__ == "__main__":
    main()
