# 04 — Search Behaviour (measured)

First measurements with the oracle (`scripts/oracle-run.sh`): the
synthetic corpus of `tools/oracle/gen_corpus.py` (303 files in 9 formats
under nested folders, English, Chinese, Japanese, Korean, accented Latin,
code identifiers), the queries of `tools/oracle/queries.txt`, each run with
and without semantic search, 50 results. Everything here is a hypothesis
confirmed on that data; the open questions at the end are next.

## What is searchable by default

- Only documents whose type has a text policy are indexed: in this corpus
  `txt`, `md` and `html` (101 of 303 files). `json`, `csv`, `py`, `rs`,
  `log`, `xml` and extension-less files get neither a title nor a content
  entry under the default policies.
- An empty `.txt` is still found by its title.
- Folders are stored (`fs:folder` rows) but never returned, and folder
  names do not match (`drafts`, `final`, `归档` → no results). (`2023` in
  the query set matches nothing because the generator never writes it;
  kept as a negative case.)
- HTML and Markdown are stored as Markdown (`content_format: markdown`),
  text as plain text.

## Built-in file-system filters (measured)

Probe corpus `tools/oracle/probe_filter.py` indexed by the reference into a
separate profile (index only, no searches), read back with
`tools/oracle/indexed_titles.py`; our filter reproduces the indexed set
exactly (170/170 probe documents, 101/101 corpus documents and 27 folders).

| Rule | Excluded | Kept |
| --- | --- | --- |
| hidden | `HIDDEN` attribute; any name starting with `.` (files and folders) | `dot.leading.txt` |
| system | `SYSTEM` attribute | `READONLY` |
| temporary | `~$*`; a *word component* `cache`, `cached`, `log`, `logs`, `temp`, `tmp` in a file or folder name (split at separators, digits and camelCase: `probeTmpFile.txt`, `probe_cache_under.txt`, `MyLogFolder/`); folders `node_modules`, `venv` | `caches`, `backup(s)`, `bak`, `precachepost.txt`, `_underscore.txt`, folders `build`, `dist`, `env`, `vendor` |
| always (strings in the binary) | `%SystemRoot%`, `%ProgramData%`, `%ProgramW6432%`, `%ProgramFiles(x86)%`, `%USERPROFILE%\AppData`, `%SystemDrive%\Windows.old`, `$WINDOWS.~BT`, `$Windows.~WS`; folders named `WindowsApps`, `Windows Kits`, `Program Files`, `Program Files (x86)`, `ProgramData`; `**/nt_qq/nt_db/**`, `**/PDD/CmtData/**` | — |

Built-in folder exclusions only apply *below* a source root: a source the
user adds inside `AppData\Local\Temp` is indexed in full, and the `Temp`
in its own path does not count (only entry names are split into words).

The binary also carries an extraction *priority* table (not a filter):
paths under `logs/`, `tmp/`, `cache(d)/`, `backups/`, `temp/`, `scoop/` and
names like `readme.*`, `license.*`, `*.log`, `config.*`, `*.bak`, `_*` are
extracted last; `OneDrive/`, `WeChat Files/`, `Downloads/`, `Documents/`,
`Desktop/`, `Important/`, `Projects/`, `Work/`, `Study/` first.

## Matching

| Observation | Evidence |
| --- | --- |
| Case-insensitive | `GALAXY` = `Galaxy` = `galaxy` (same results and scores, lexical) |
| Diacritics folded both ways | `cafe` = `café` |
| Prefix matching on terms, in titles and content | `gal`, `budg`, `teles` return exactly the lexical results of `galaxy`, `budget`, `telescope`; title highlights cover only the typed prefix (`budg` → 4 characters) |
| Underscores split identifiers, camelCase does not | `config` and `parse_config_file` return the same 15 documents; `getUserName` finds 16 documents but `user name` finds none |
| Content is OR over query terms | `galaxy recipe` (31) ⊇ `galaxy` (17) ∪ `recipe` (18) minus overlap |
| Titles need every term | `quarterly budget report` matches the title `quarterly budget report.txt` but not `invoice budget notes.md` (that one ranks by content only, although its title highlight shows `budget`) |
| CJK without spaces is found in content | `星系观测`, `望远镜`, `東京`, `검색` all match content |
| Some very frequent words find nothing | `the` (in almost every document) → 0 lexical results |

## Title ranking

The title path is the keyword scorer of the Listary lineage on the file
name (extension included):
`1000·chars(query) − 10·chars(name) − Σ(100 + 2·byte_offset + 300 if not at a word start)`,
every whitespace-separated keyword required as a contiguous run (so `budg`
matches `budget`), case and diacritics folded, Han characters also by
pinyin. Title ranks recovered from the recorded fused scores
(`tools/oracle/decompose.py`) agree with `gy-search` on 41/41 queries
(`tools/oracle/compare_title.py`). The reference orders equal title scores
inconsistently between runs (`galaxy_gravity_155.html` and
`galaxy_telescope_190.md` swap places), so ties are compared as sets; ours
put the newer file first. A fresh-profile run repeating each title-only
query twice (`build/oracle/ref-ties.jsonl`) shows the order is stable
within one reference process and changes between processes — and that the
reference ties more than the Listary-lineage score does: every
`…笔记.ext` title comes out in an arbitrary order whatever its length or
the keyword's position, where our scorer prefers shorter names and
earlier keywords. That part of the title order cannot be reproduced.

## Score fusion

`match_score` is a weighted **reciprocal-rank fusion** of the three
retrieval paths:

```text
score(doc) = 2.0 / rank_title(doc) + 1.0 / rank_content(doc) + 0.7 / rank_semantic(doc)
```

(a term is absent when the path did not return the document). Every
complete result list of the run (72 of 72; empty and truncated lists
excluded) decomposes exactly this way, with each path's ranks forming a
permutation of 1..n. Examples:

| Query | Document | Ranks (title, content, semantic) | Score |
| --- | --- | --- | ---: |
| `galaxy` | `empty galaxy.txt` | 1, –, – | 2.0 |
| `galaxy` | `résumé galaxy.md` | 2, 3, – | 2/2 + 1/3 = 1.3333 |
| `galaxy` | `galaxy_telescope_190.md` | 3, 16, – | 2/3 + 1/16 = 0.7292 |
| `预算` | `invoice-预算-2024.md` | 1, 1, – | 3.0 |
| `galaxy` (semantic) | `empty galaxy.txt` | 1, –, 2 | 2 + 0.35 = 2.35 |
| `the` (semantic) | ranks 1..4 | –, –, k | 0.7, 0.35, 0.2333, 0.175 |

`matched_strategies` sets bit 1/2/4 for each path that returned the
document. The final order is by score; each path's own ranking decides its
ranks.

## Semantic path

- Returns at most 30 chunk hits per query; hits are grouped per document
  (queries without any lexical match return 20–30 documents).
- Semantic hits are added on top of lexical ones, so turning semantic
  search on changes scores and order of lexical results too.

## Snippets and highlights

- Up to two snippets per result, each with its UTF-16 offset and length in
  the content and highlight ranges relative to the snippet text.
- Title-only matches carry no snippet when the content does not match.

## Full-text tokenizer and content matching (measured)

The reference's FTS5 index was read back through `fts5vocab` (stub
tokenizer registered with apsw; terms and per-document sizes only):

- **Tokens:** letter/digit runs (`getusername`, `v2`, `2024` — camelCase
  is not split), every CJK ideograph, kana, Hangul syllable and CJK
  punctuation mark on its own (`预`, `デ`, `ー`, `검`, `。`), every other
  visible character on its own (`#`, `_`, `.`, `(`). Folded to lower case
  with diacritics removed (`cafe`, `zurich`). Numbers of three or more
  digits are also indexed reversed behind a `\x01` marker at the same
  position (`\x014202`), presumably for suffix search; not reproduced yet.
  `gy-text` reproduces every document's token count (101/101).
- **Matching:** whitespace-separated words are alternatives; the
  searchable tokens of one word must all occur (anywhere); single-word
  stop words are dropped (`the`, `at`, `with` — `this` is kept although the
  stop list compiled into the binary contains it); only the last token of
  the query is a prefix (`we` does not match `were`, `budg` matches
  `budget`). All 41 recorded queries reproduce the reference's matching
  document sets.
- **Ranking:** FTS5 BM25 (k1 1.2, b 0.75, FTS5's clamped idf) with the
  document length in tokens reproduces every single-term content ranking.
  On top of it the reference rewards query terms that occur close
  together: a probe of equal-length documents with controlled term
  frequencies (`tools/oracle/probe_bm25.py`, content-only scope, fresh
  profile) shows documents with two adjacent query terms out-ranking
  higher-BM25 single-term documents. An additive bonus of
  `0.38 · (m − 1) / gap` (m distinct query terms present, gap = smallest
  token window holding one of each) reproduces every two-term ordering of
  the probe (11 of 13 lists end to end; three-term lists still differ) and
  is what gety-reimpl applies to the best 200 BM25 candidates. Word order
  does not matter. On the oracle corpus the full lexical lists agree on
  sets 41/41 and on order 26/41 — the rest come from title-score ties,
  which the reference orders inconsistently between runs, and from the
  multi-term weighting not fully explained yet (the reference registers
  `bm25_v2` and `min_interval_rank` auxiliary functions).
- **Snippets:** one or two per result, word-aligned windows of at most
  ~160 UTF-16 units around the best cluster of matches, Markdown heading
  markers removed.

## Open questions (next oracle rounds)

- Content ranking inside the content path: which of `bm25`, `bm25_v2`,
  `min_interval_rank` orders it, with which parameters; the role of
  proximity (planted phrases verbatim vs scattered).
- Why `the` finds nothing: stop-word list, document-frequency cut-off or a
  minimum term length.
- Title ranking: the keyword/pinyin scorer of the Listary lineage — check
  against the listary-reimpl matcher; pinyin queries.
- Tokenizer `simple` for CJK (unigram, bigram or dictionary), its "script
  normalisation" (migration 3), and how prefix matching is expressed in
  FTS5.
- Semantic: chunk size and overlap, query instruction prefixes (E5-style
  `query:`/`passage:`), similarity threshold, Q4 quantisation and
  re-scoring.
- File-type policies: the full default table of extracted types (PDF,
  Office, code, images).
- Filters, sort by update time, facets, folder scope, workspaces.

## Semantic retrieval

Measured on an oracle profile's own stored vectors
(`tools/oracle/probe_semantic.py`: the query embedded with ONNX Runtime,
the reference's int8 chunk vectors read from `chunks.embedding`):

- The query is embedded as `"query: " + text` (mean pooling, unit length)
  and quantised like the chunks, `round(x / max|x| · 127)`.
- A document's similarity is the best cosine between the int8 query and
  any of its int8 chunks (title chunk included). Other rules reproduce far
  fewer ranks: cosine with an f32 query 574/688, raw int8 dot products
  17/688, against 637/688 for the int8 cosine.
- At most **30 documents** are returned (not 30 chunks), best first, and
  only those with similarity **≥ 0.70**: on the queries cut by the
  threshold, the lowest similarity returned is 0.697 and the highest dropped
  0.700 — quantisation noise around 0.70. Queries such as `归档` or `budg`
  get no or a single semantic hit.
- The semantic rank enters the fusion as `0.7 / rank`.
- ONNX Runtime with basic graph optimisation reproduces the reference's
  ranks best (33/41 queries entirely, 30/41 with full optimisation): the
  dynamically quantised model amplifies float rounding, so implementations
  agree only to a cosine of ~0.995–0.999 per vector, and documents whose
  similarities differ in the third decimal can swap places.

Ours (`gy-semantic`, `gy-vector`) applies the same rules; stored scales are
`1/‖q‖`, so scores are exactly the int8 cosine. With the reference's
model read in place, our chunk vectors match the reference's at a median
cosine of 0.9976 (minimum 0.990); over the 41 recorded queries the semantic
document sets have a mean Jaccard of 0.94, 18/41 are identical, matched
strategies agree on 34/41 and the top five results on 27/41. The rest are
rank swaps between near-equal similarities.
