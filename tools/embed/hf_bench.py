"""Single-thread throughput of Hugging Face `tokenizers` on a set of files.

Usage (inside re-cache/venv):
    python -I tools/embed/hf_bench.py <tokenizer.json> <file-or-dir>...

Counterpart of `cargo run --release -p gy-embed --example bench` with the
same arguments: every file is read as UTF-8 and encoded whole (no special
tokens, no truncation); the best of three runs is reported in MB/s.
"""

import os
import sys
import time

from tokenizers import Tokenizer


def collect(path, out):
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            collect(os.path.join(path, name), out)
    else:
        try:
            with open(path, encoding="utf-8", newline="") as fh:
                out.append(fh.read())
        except (UnicodeDecodeError, OSError):
            pass


def main():
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(sys.argv[1])
    tok.no_truncation()
    print(f"load: {(time.perf_counter() - t0) * 1e3:.0f} ms")
    texts = []
    for p in sys.argv[2:]:
        collect(p, texts)
    size = sum(len(t.encode("utf-8")) for t in texts)
    best = float("inf")
    tokens = 0
    for _ in range(3):
        t = time.perf_counter()
        tokens = sum(len(tok.encode(s, add_special_tokens=False).ids) for s in texts)
        best = min(best, time.perf_counter() - t)
    print(f"tokenize: {len(texts)} texts, {size / 1e6:.2f} MB, {tokens} tokens, {best:.3f} s = {size / 1e6 / best:.1f} MB/s")


if __name__ == "__main__":
    main()
