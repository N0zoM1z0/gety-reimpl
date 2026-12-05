# Performance Baseline

## Reference (Gety 0.8.0, development machine)

| Metric | Value | Source |
| --- | ---: | --- |
| `Gety.exe` private bytes, window closed, 13,480 documents, models loaded | ~569 MB | `Get-Process` |
| WebView2 tree while the window is open | not measured yet (typical WebView2 apps on this machine: 150–300 MB) | — |
| Install size (binaries, runtime libraries, tokenizer) | ~284 MB | install folder |
| Models on disk: downloaded embedding + OCR + tokenizer (~186 MB) and the derived mappable copy of the embedding model (~118 MB) | ~304 MB | profile |
| Database for 13,480 documents (mostly images awaiting OCR) | 28 MB + 4 MB WAL | profile |
| Title table hydration at start | 13,480 rows in 65 ms | app log |
| Q4 embedding index build at start | 14,059 chunks in 626 ms | app log |
| Synthetic oracle corpus (101 text documents, 165 chunks) indexed incl. embeddings | about a minute, not timed precisely (boost on) | `scripts/oracle-run.sh` |

Search latency against the reference (2026-12-05), both hosts on the
Windows side over the same copy of the real-document corpus (20 184
files, below), semantic search off on both, measured by one client
(`gy-oracle http-bench`: `POST /api/v1/search` with the reference's body,
one kept-alive connection, 27 queries, one warm-up round, two measured):

| | p50 | p90 | p99 | mean |
| --- | ---: | ---: | ---: | ---: |
| Reference 0.8.0 (`gy-oracle bench`, AI indexing paused) | 131 ms | 373 ms | 509 ms | 183 ms |
| gety-reimpl (`gy.exe serve`, OCR and semantic off) | 21 ms | 39 ms | 52 ms | 23 ms |

Per query the reference is 2.5–36× slower (median 7×); phrases from the
books cost it 370–470 ms. The machine had other work running (load
average 7–8) during both runs.

## gety-reimpl

Measured on the development machine under WSL2 (Linux build, 20 logical
cores shared with other work, load average 5–9 during the runs;
2026-12-05 after the search changes below), with
`scripts/perf-run.sh` on 100 000 synthetic text/Markdown documents
(`tools/bench/gen_bulk.py`, ~2 KB each, Zipf vocabulary), semantic
indexing off; latency over the REST API with a kept-alive connection,
20 query shapes (single words, prefixes, two- and three-word queries,
rare words) × 5 rounds. Memory is Linux RSS / anonymous RSS (the
counterpart of Windows private bytes).

| Metric | Value |
| --- | ---: |
| Index 100 k documents (walk, extract, full text; 4 workers at low priority) | 5.5–7.4 s |
| Index on disk (catalog + full text incl. compressed text) | 113 MB for ~200 MB of text |
| Host idle after indexing | 25–28 MB RSS, 18–22 MB anonymous |
| Host idle after a restart | 30–32 MB RSS, 13–14 MB anonymous |
| Cold start to a serving host (100 k documents) | 40–160 ms, up to ~750 ms while other builds load the machine |
| Search latency, title + full text, 100 k documents | p50 6.2 ms, p90 9.7 ms, p99 11.5 ms |
| — per stage (`GY_TRACE=1`): title path | 0.5–3 ms |
| — full text, one word / several words (BM25, then the proximity re-rank of the top 200) | 1.2–1.8 ms / ~5 ms |
| — rendering 20 results with snippets | 1–1.5 ms |
| Semantic query incl. query embedding (multilingual-e5-small, 101 documents) | 3–10 ms |
| Host with the embedding model loaded | 82 MB RSS, 53 MB anonymous |
| Embedding throughput vs ONNX Runtime, reference model (`docs/inference.md`) | 1.3–2× faster |
| Desktop app idle (Windows, private bytes; `gy-app` self-test) | 12–17 MB |
| OCR, 1920×1080 screenshot (23 lines), 1 / 2 threads (`docs/ocr.md`) | 1.52 s / 0.98 s |
| OCR, A4 page at 150 DPI, 1 / 2 threads | 1.14 s / 0.82 s |
| OCR peak memory (models ~95 MB + one page or screenshot) | 280–320 MB, released when idle |

The synthetic corpus is a hard case for the proximity re-rank: its
common words occur in nearly every document, so all 200 candidates of a
two-word query hold both words and are re-tokenised; real corpora skip
the candidates holding a single term.

Search changes of 2026-12-05 (same corpus and script; before → after:
p50 6.0 → 6.2 ms, p90 12.4 → 9.7 ms, p99 15.5 → 11.5 ms, multi-word full
text 6–11 → ~5 ms; the earlier p99 of 27 ms was measured under heavier
load): BM25 scores segments on up to four threads for queries with 64 Ki
postings or more and decodes postings in batches, with score
accumulators pooled across queries (two-word BM25 3.3–4 → 1.9–2.4 ms);
the re-rank tokenises through the indexer's ASCII fast path; document
blocks are 8 KiB instead of 16 KiB (reading 200 candidates 3.2 → 2.1 ms,
index +4 %). `cargo run --release -p gy-fts --example bench -- search
<dir> QUERY...` times BM25 and the re-rank on an existing index.

### A real-document corpus

`scripts/perf-run.sh --corpus build/real/corpus --queries
tools/bench/real_queries.txt --name real` on 20 184 files, 612 MB: 144
arXiv papers as PDF (six fields, 504 MB with figures, ~50–150 KB of text
each), 40 public-domain books as plain text (Project Gutenberg, 30 MB,
up to 3.2 MB each) and 20 000 synthetic notes; 27 queries (paper topics,
phrases from the books, multi-word mostly). Downloaded for local tests
only (`tools/bench/fetch_real.py`), never committed; assembled as
`papers/`, `books/` and `notes/` (`gen_bulk.py OUT/notes 20000 11`).

| Metric | First run | After the fixes below |
| --- | ---: | ---: |
| Index (PDF text through PDFium, OCR and semantic off) | 31 s | 21–34 s |
| Index on disk | 41 MB | 41 MB |
| Search latency p50 / p90 / p99 | 152 / 393 / 699 ms | 12 / 22 / 31 ms |
| — full text of a multi-word query (median / max) | 76 / 321 ms | 4.5 / 29 ms |
| — rendering 20 results with snippets (median / max) | 25 / 504 ms | 4 / 16 ms |
| Host right after the queries | 226 MB RSS | 85 MB RSS (trimmed 3 s later) |
| Host idle after a restart and one round of queries | 174 MB anonymous | 13 MB anonymous |

The synthetic corpus hid all of this: its documents are 2 KB. Books and
papers made the proximity re-rank and the snippets read and re-tokenise
whole documents (a 3 MB book per result), and per-query threads left
the freed buffers in glibc's per-thread arenas. Fixes (2026-12-05):

- The re-rank scans the first 32 KiB of each candidate.
- Snippets of a page come from the first 16 KiB chunk of each document
  that matches; documents without a match there are searched chunk by
  chunk over their first 512 KiB (chunks without a query term skipped
  after a fast scan); matches further in give no snippet.
  `Index::snippets` for a single document still searches it all.
- Prefix reads decompress only what they need: blocks larger than the
  prefix are decoded as a stream, and new segments write their zstd
  frames as ~4 KiB compressed blocks (`TargetCBlockSize`), so a prefix of
  a large document costs that prefix, not the document (same size on
  disk).
- Snippets tokenise through the ASCII fast path (`for_each_token_fast`,
  identical tokens and offsets).
- The Linux host caps glibc at four malloc arenas and trims the heap 3 s
  after the last search.

The reference on the same corpus (`gy-oracle index`: AI indexing paused
before the folder is added, so only scanning and text extraction run;
no search): its database holds 162 MB plus a 7.8 MB write-ahead log —
the documents table with the plain text 100.4 MB, the FTS5 index 33.4
MB, PDF layout blocks 18.8 MB, 65 k semantic chunk rows still without
embeddings ~5 MB. Ours is 41 MB (compressed text and postings 40 MB,
catalog 1.4 MB): 24 % of the reference's database, 30 % of its text and
full-text tables. It took the reference 21 minutes on the Windows host
(reading from the temp folder, AI paused) against our 21–34 s on WSL2's
ext4 — not a like-for-like timing.

### Audit of 2026-12-05 (CPU, memory, lock hold times)

Found by reading the host and engines end to end; each fix measured A/B
on the same machine (interleaved runs, load average 4–8).

| Area | Problem | Fix | Effect |
| --- | --- | --- | --- |
| OCR deep pass | With OCR on, every PDF was extracted again, its text layer scanned again and, with no scanned page, the same text re-indexed and **re-embedded** | The fast pass's page ranges decide; a deep pass with nothing to add leaves index and vectors alone | Text PDFs: one extraction, one embedding |
| Content index | `maintain()` never ran: a segment per idle commit, deleted documents kept for ever | Merged on a background-priority thread after idle saves; merged segments capped at a quarter of the index (≥ 32 MiB) to keep parallel BM25 | 6 bursts of changes → 1 segment |
| Semantic queue | Every queued document held its whole text; enabling semantic search queued the text of every document | Jobs hold the title; the worker reads the text back from the content index | Backlog memory: titles only |
| Search lock | The query embedding (3–10 ms) ran under the catalog read lock (writer-preferring) | Embedding on its own thread before the lock, alongside title and content search | Lock held for the vector scan only |
| Title search | Every match sorted (two `mtime` reads per comparison) | Best 1000 selected, then sorted | 76 k matches: 11–15 → ~3.5 ms |
| Re-sync | `sync_dir` found children by scanning the whole catalog: directories × rows; names matched pairwise per directory | One-pass `ChildIndex` (tree epoch for other writers); hash maps for names and renames | 100 k files / 1 011 dirs: 0.65 → 0.55 s (grows with dirs × rows) |
| Walk filter | `Filter::excludes` allocated and re-lowered globs per entry | Globs compiled with a required literal; scratch buffers | 100 k entries 262–282 → 37–45 ms; re-sync 0.55 → 0.33 s; walk of 100 k files 270 ms |
| Prefix reads | A large document's whole compressed block was read for a 32 KiB prefix | Compressed bytes streamed through positioned reads | Re-rank reads of 200 candidates 2.7–2.9 → 1.5–1.6 ms |
| Snippets | Long documents: every 16 KiB chunk tokenised until a match; misses decompressed 512 KiB at once; the term list rebuilt per token | Substring pre-test on ASCII chunks; 128 KiB step before 512 KiB; terms built once | 20 book results: ~11 → ~8.7 ms |
| Vector scan | A hash lookup of the deleted-keys map per chunk | Once per document run | Fewer lookups by the chunks per document |

Correctness found on the way: a watcher batch with a change in the
source root dropped the subfolders' changes of the same burst, and lost
events re-synced only the root's top level (now a full re-walk); a
directory whose catalog slot was reused during a re-sync could be synced
at its old path, removing the new row's tree.

Left as is: the desktop preview of a very large document reads its whole
text (transient, user-paced); the first-chunk snippet pass tokenises
16 KiB per result (2.6–4 ms for 20 results).

## Targets

| Metric | Target |
| --- | ---: |
| Host private memory, idle, models unloaded (~100 k documents) | < 60 MB — met (12–19 MB) |
| Host private memory while embedding | < 150 MB — met (53 MB) |
| Title + content query, 100 k documents (p99) | < 20 ms — met (11–14 ms; 27 ms before 2026-12-05 under heavier load); real-document corpus 31 ms |
| Semantic query including query embedding (p99, CPU) | < 40 ms — met (≤ 10 ms on 101 documents) |
| Index size on disk vs reference database (text-heavy corpus) | ≤ 50 % — met: 41 MB vs 162–170 MB on the real-document corpus (24 %; 30 % of its text and full-text tables) |
| Embedding throughput vs reference ONNX Runtime CPU | ≥ 1× — met (1.3–2×) |
| Cold start → host ready (100 k documents) | < 300 ms — met when the machine is not saturated (40–160 ms) |
