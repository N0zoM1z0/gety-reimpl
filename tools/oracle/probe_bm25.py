"""Generate a probe corpus and query set for multi-term content ranking.

Usage:
    python3 -I tools/oracle/probe_bm25.py <out-dir> <queries-file>

Every document is exactly 100 tokens: query terms repeated a controlled
number of times, padded with unique filler words (so no filler matches and
lengths are equal). Three terms with different document frequencies —
alpha (5 documents), bravo (10), charlie (20) — appear alone with term
frequencies 1, 2, 3 … and together in a few mixed documents. The content-
only rankings of two- and three-term queries (in both word orders, with and
without the trailing prefix) then pin down how the reference weighs terms
against each other.
"""

import os
import shutil
import sys

LENGTH = 100


def doc(name, counts, out):
    words = []
    for term, n in counts.items():
        words += [term] * n
    i = 0
    while len(words) < LENGTH:
        words.append(f"zq{name}x{i}")
        i += 1
    with open(os.path.join(out, f"{name}.txt"), "w", encoding="utf-8") as fh:
        fh.write(" ".join(words) + "\n")


def main():
    out, qfile = sys.argv[1], sys.argv[2]
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    for k, tf in enumerate([1, 2, 4, 8, 16]):
        doc(f"a{k}", {"alpha": tf}, out)
    for k in range(10):
        doc(f"b{k}", {"bravo": k + 1}, out)
    for k in range(20):
        doc(f"c{k}", {"charlie": k + 1}, out)
    doc("m0", {"alpha": 1, "bravo": 1}, out)
    doc("m1", {"alpha": 2, "charlie": 2}, out)
    doc("m2", {"bravo": 3, "charlie": 3}, out)
    doc("m3", {"alpha": 1, "bravo": 1, "charlie": 1}, out)
    for k in range(20):
        doc(f"f{k}", {}, out)  # filler documents raise N
    queries = [
        "alpha", "bravo", "charlie",
        "alpha bravo", "bravo alpha", "alpha charlie", "charlie alpha", "bravo charlie", "charlie bravo",
        "alpha bravo charlie", "charlie bravo alpha",
        "alpha bravo ", "alph bravo", "alpha brav",
    ]
    with open(qfile, "w", encoding="utf-8") as fh:
        fh.write("\n".join(queries) + "\n")
    print(f"{len(os.listdir(out))} documents, {len(queries)} queries")


if __name__ == "__main__":
    main()
