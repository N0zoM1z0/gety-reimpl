"""Recover each retrieval path's ranking from recorded reference results.

Usage:
    python3 -I tools/oracle/decompose.py build/oracle/ref.jsonl > build/oracle/ref-paths.jsonl

The reference's `match_score` is 2/rank_title + 1/rank_content +
0.7/rank_semantic and `matched_strategies` says which paths returned the
document, so the per-path ranks of a complete result list (not truncated by
the limit) can be solved exactly: each path's ranks must form a permutation
of 1..n. Output, one line per (query, semantic) pair:

    {"query", "semantic", "complete", "title": [doc titles in title-rank order],
     "content": [...], "semantic_hits": [...], "docs": {doc_id: {"title", "path", ...}}}

Lists are given as doc ids; `docs` maps ids to their title and path. For a
truncated list the solver still tries (ranks may then exceed the visible
count) and `complete` is false.
"""

import itertools
import json
import sys

W = {1: 2.0, 2: 1.0, 4: 0.7}


def solve(results, complete):
    n = len(results)
    sizes = {b: sum(1 for x in results if x["matched_strategies"] & b) for b in W}
    if not complete:
        # Unknown how many hits each path had: allow ranks up to a margin.
        sizes = {b: max(s, 0) + 60 for b, s in sizes.items()}
    order = sorted(range(n), key=lambda i: bin(results[i]["matched_strategies"]).count("1"))
    used = {b: set() for b in W}
    assign = {}

    def bt(k):
        if k == n:
            return True
        i = order[k]
        x = results[i]
        bits = [b for b in W if x["matched_strategies"] & b]
        for combo in itertools.product(*[range(1, sizes[b] + 1) for b in bits]):
            if any(c in used[b] for b, c in zip(bits, combo)):
                continue
            if abs(sum(W[b] / c for b, c in zip(bits, combo)) - x["match_score"]) < 1e-4:
                for b, c in zip(bits, combo):
                    used[b].add(c)
                assign[i] = dict(zip(bits, combo))
                if bt(k + 1):
                    return True
                for b, c in zip(bits, combo):
                    used[b].discard(c)
                del assign[i]
        return False

    if not bt(0):
        return None
    lists = {}
    for b in W:
        ranked = sorted((r[b], i) for i, r in assign.items() if b in r)
        lists[b] = [results[i]["doc_id"] for _, i in ranked]
    return lists


def main():
    for line in open(sys.argv[1], encoding="utf-8"):
        r = json.loads(line)
        if "error" in r:
            continue
        resp = r["response"]
        res = resp["results"]
        complete = resp["total_count"] <= len(res)
        lists = solve(res, complete) if res else {1: [], 2: [], 4: []}
        docs = {x["doc_id"]: {"title": x["title"]["text"], "path": x["meta_info"]["doc_link"]["data"]} for x in res}
        out = {"query": r["query"], "semantic": r["semantic"], "complete": complete, "solved": lists is not None, "docs": docs}
        if lists is not None:
            out.update({"title": lists[1], "content": lists[2], "semantic_hits": lists[4]})
        print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
