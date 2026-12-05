"""Measure search latency through the REST API with a kept-alive connection.

Usage: python3 -I tools/bench/query_bench.py API_URL API_KEY [ROUNDS] [--semantic] [--queries FILE]

Runs a fixed mix of single-word, prefix, multi-word and rare-word queries
ROUNDS times (default 5) after one warm-up round and prints p50/p90/p99 in
milliseconds plus the server-side result counts. `--queries FILE` takes the
queries from FILE instead (one per line, `#` comments).
"""

import http.client
import json
import statistics
import sys
import time
import urllib.parse

QUERIES = ["galaxy", "budget report", "telescope", "noodle recipe", "kernel latency", "gal", "inv", "the",
           "kalomi", "rateno", "search index query", "memory compiler", "garden travel", "zelbar", "quivos nu",
           "report", "index", "travel invoice", "dra", "fenstigu"]


def main():
    url = urllib.parse.urlparse(sys.argv[1])
    key = sys.argv[2]
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 5
    semantic = "--semantic" in sys.argv
    queries = QUERIES
    if "--queries" in sys.argv:
        with open(sys.argv[sys.argv.index("--queries") + 1], encoding="utf-8") as f:
            queries = [q.strip() for q in f if q.strip() and not q.lstrip().startswith("#")]
    conn = http.client.HTTPConnection(url.hostname, url.port)
    headers = {"Authorization": f"Bearer {key}"}
    base = url.path.rstrip("/")

    def run(q):
        qs = urllib.parse.urlencode({"query": q, "limit": 20, "semantic": "true" if semantic else "false"})
        t = time.perf_counter()
        conn.request("GET", f"{base}/search?{qs}", headers=headers)
        r = conn.getresponse()
        data = r.read()
        dt = (time.perf_counter() - t) * 1000
        if r.status != 200:
            raise SystemExit(f"HTTP {r.status}: {data[:200]!r}")
        return dt, (json.loads(data).get("data") or {}).get("total")

    for q in queries:
        run(q)
    times = []
    counts = {}
    for _ in range(rounds):
        for q in queries:
            dt, n = run(q)
            times.append(dt)
            counts[q] = n
    times.sort()
    pct = lambda p: times[min(len(times) - 1, int(p * len(times)))]
    print(f"{len(times)} queries: p50 {statistics.median(times):.2f} ms, p90 {pct(0.9):.2f} ms, p99 {pct(0.99):.2f} ms, max {times[-1]:.2f} ms")
    print("results:", ", ".join(f"{q}={n}" for q, n in counts.items()))


if __name__ == "__main__":
    main()
