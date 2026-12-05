"""Fetch the public documents of the real-document benchmark corpus.

    python3 -I tools/bench/fetch_real.py OUT_DIR

144 arXiv papers as PDF (25 recent ones from each of six categories,
through export.arxiv.org, one request every 3 s as arXiv asks of
automated clients) into OUT_DIR/arxiv and 40 Project Gutenberg books as
plain text (2 s apart) into OUT_DIR/books. Files already present are
skipped. For local tests only: the documents keep their own licences and
are never committed. scripts/perf-run.sh --corpus takes a folder with
these plus synthetic notes (tools/bench/gen_bulk.py), see
docs/performance-baseline.md.
"""
import os, re, sys, time, urllib.request, urllib.parse

UA = "gy-corpus-fetch/0.1 (local performance testing)"
out = sys.argv[1]
os.makedirs(os.path.join(out, "arxiv"), exist_ok=True)
os.makedirs(os.path.join(out, "books"), exist_ok=True)

def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

cats = ["cs.LG", "cs.CL", "physics.optics", "q-bio.NC", "math.PR", "econ.GN"]
ids = []
for c in cats:
    q = urllib.parse.urlencode({"search_query": f"cat:{c}", "start": 0, "max_results": 25, "sortBy": "submittedDate"})
    xml = get(f"http://export.arxiv.org/api/query?{q}").decode("utf-8", "replace")
    found = re.findall(r"<id>http://arxiv\.org/abs/([^<]+)</id>", xml)
    ids += [i for i in found if i not in ids]
    print(f"{c}: {len(found)} ids", flush=True)
    time.sleep(3)
for n, i in enumerate(ids):
    name = os.path.join(out, "arxiv", re.sub(r"[^0-9A-Za-z.]", "_", i) + ".pdf")
    if os.path.exists(name):
        continue
    try:
        data = get(f"http://export.arxiv.org/pdf/{i}")
        if data[:4] == b"%PDF":
            with open(name, "wb") as f:
                f.write(data)
    except Exception as e:
        print(f"arxiv {i}: {e}", flush=True)
    if n % 20 == 0:
        print(f"arxiv {n}/{len(ids)}", flush=True)
    time.sleep(3)

books = [1342, 84, 11, 1661, 2701, 98, 1952, 74, 345, 1080, 2542, 5200, 64317, 844, 16328, 1400, 76, 4300,
         2600, 1260, 768, 158, 174, 120, 219, 27827, 2554, 3207, 1232, 996, 205, 1497, 7370, 2591, 1184, 6130, 55, 43, 36, 30254]
for b in books:
    name = os.path.join(out, "books", f"pg{b}.txt")
    if os.path.exists(name):
        continue
    try:
        data = get(f"https://www.gutenberg.org/cache/epub/{b}/pg{b}.txt")
        with open(name, "wb") as f:
            f.write(data)
    except Exception as e:
        print(f"book {b}: {e}", flush=True)
    time.sleep(2)
print("done", flush=True)
