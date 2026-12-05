"""Tokenize a corpus with Hugging Face `tokenizers` and dump ids and offsets.

Usage (inside re-cache/venv, which has `tokenizers` installed):
    python -I tools/embed/hf_dump.py <tokenizer.json> <corpus.jsonl> <out.jsonl>

For every corpus line (a JSON string) one JSON object is written:

    {"ids": [...], "offsets": [[start, end], ...],      # no special tokens, no truncation
     "ids_special": [...], "offsets_special": [...]}    # add_special_tokens=True, file truncation

Offsets are UTF-8 byte ranges of the input (Python reports char offsets;
they are converted here). This output is the oracle for the Rust parity
test in crates/embed/tests/parity.rs. It also prints the single-thread
throughput of `encode` for the speed comparison.
"""

import json
import sys
import time

from tokenizers import Tokenizer


def byte_offsets(text, offsets):
    prefix = [0]
    for ch in text:
        prefix.append(prefix[-1] + len(ch.encode("utf-8")))
    n = len(text)
    out = []
    for s, e in offsets:
        # Python converts byte offsets to char offsets; a start it cannot map
        # is left in bytes, which only happens for empty ranges at the end.
        if s > n or e > n:
            out.append([s, e])
        else:
            out.append([prefix[s], prefix[e]])
    return out


def main():
    tok_path, corpus_path, out_path = sys.argv[1:4]
    plain = Tokenizer.from_file(tok_path)
    plain.no_truncation()
    plain.no_padding()
    special = Tokenizer.from_file(tok_path)
    special.no_padding()
    with open(corpus_path, encoding="utf-8") as fh:
        corpus = [json.loads(line) for line in fh]
    total_bytes = sum(len(s.encode("utf-8")) for s in corpus)
    t0 = time.perf_counter()
    plain_encs = [plain.encode(s, add_special_tokens=False) for s in corpus]
    dt = time.perf_counter() - t0
    with open(out_path, "w", encoding="utf-8") as out:
        for s, a in zip(corpus, plain_encs):
            b = special.encode(s, add_special_tokens=True)
            out.write(json.dumps({
                "ids": a.ids,
                "offsets": byte_offsets(s, a.offsets),
                "ids_special": b.ids,
                "offsets_special": byte_offsets(s, b.offsets),
            }) + "\n")
    print(f"{len(corpus)} strings, {total_bytes / 1e6:.2f} MB, encode {dt:.2f} s single-thread "
          f"= {total_bytes / 1e6 / dt:.2f} MB/s, vocab_size {plain.get_vocab_size()} -> {out_path}")


if __name__ == "__main__":
    main()
