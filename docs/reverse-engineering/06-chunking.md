# 06 — Chunking and Stored Embeddings (measured)

How the reference cuts a document into the units it embeds for semantic
search (`chunks` table, see [02-storage.md](02-storage.md)) and how it
stores each vector. Everything here was measured on oracle profiles that
indexed synthetic text only:

| Profile | Corpus | Documents | Chunks |
| --- | --- | ---: | ---: |
| `%TEMP%\gy-oracle` | `tools/oracle/gen_corpus.py` (the search study corpus) | 101 | 165 |
| `%TEMP%\gy-oracle-probe-work` | `tools/embed/gen_chunk_probes.py` (round 1) | 128 | 536 |
| `%TEMP%\gy-oracle-probe-work2` | `gen_chunk_probes.py --round2` | 32 | 135 |
| `%TEMP%\gy-oracle-probe-work3` | `gen_chunk_probes.py --validation` (random Markdown, not designed around any rule) | 60 | 1709 |

`tools/embed/chunk_study.py` copies a profile database (with `-wal`/`-shm`)
to a temporary folder, exports documents and chunks as JSON lines and, with
`--report`, prints every chunk as a range of token indexes, which is how the
rules below were found. The probe corpora were indexed with
`gy-oracle run --queries <file with only "# none">`, i.e. without a single
search. The splitter of `gy-embed` reproduces every chunk of these profiles,
2545 of 2545 (`crates/embed/tests/chunks.rs`). The validation profile was
indexed after the rules had been written down; it matched 1707 of 1709
chunks on first contact, and the one divergent cut (plus the start of the
chunk after it) fixed the search extent of rule 1 below.

## Fields

Each document has up to two chunked fields, `chunks.field_iid`:

| `field_iid` | Field | Chunked when |
| ---: | --- | --- |
| 0 | title (the file name with its extension, e.g. `galaxy_telescope_190.md`) | always, for every indexed file type |
| 1 | extracted content (`index_idx_*.content`) | only when the file type's policy has semantic content indexing on |

(02-storage.md lists `field_iid` 0 as content; it is the title.)

With the default file-type policies plain text (`.txt`) and HTML are
embedded by title only (35 `.txt` and 33 `.html` documents → exactly one
chunk each, the title), while Markdown gets title and content chunks; the
reference's file-type registry marks Markdown, PDF, Word, PowerPoint,
Excel, WPS, HWP and images as semantic by default. An empty content (an
empty or whitespace-only file) gives no content chunk; the title chunk is
still stored.

Both fields go through the same splitter; a title longer than one window
(a 255-byte file name that tokenizes to 254 tokens) gets two title chunks.

## Tokens

A field is tokenized once with the embedding model's tokenizer (the
XLM-RoBERTa SentencePiece unigram tokenizer of `gety-embed-v0`, identical
to `intfloat/multilingual-e5-small`'s), without special tokens and without
the 512-token truncation of the tokenizer file. Token offsets are byte
ranges of the field text. All counts below are in these tokens.

## Windows

```text
s = 0
loop:
    if tokens left from s ≤ 250:  last chunk = tokens s..end, stop
    window = tokens s .. s+249
    cut = best break in the window (exclusive token index), see below
    chunk = tokens s .. cut-1
    s = cut − 50
```

- Window **250 tokens**, overlap **50 tokens**: the next chunk starts with
  the last 50 tokens of the previous one, wherever they fall (mid-word,
  mid-sentence: `dump|ling` splits are common).
- A document of up to 250 tokens is one chunk; 251 tokens give chunks of
  250 and 51 tokens (tokens 200–250).
- A break is accepted only if the chunk keeps **more than half the window**:
  `cut − s > 125`, i.e. at least 126 tokens. Swept per token on both sides
  of the limit for blank lines (k = 96…135), sentence ends and line breaks,
  with short (`▁the`) and long (`▁international`) tokens alike — the limit
  is in tokens, not characters.

## Choosing the break

Levels are tried in this order; within a level the latest acceptable
candidate in the window wins, and a lower level is consulted only when a
higher one has no acceptable candidate.

1. **Blank line.** Every non-overlapping `\n\n` (searched left to right)
   in the text from the window's first token up to the start of the first
   token after the window marks the position *p* right after it. The chunk
   ends with the last token that ends at or before *p*; the position is
   unusable when it falls strictly inside a token. A blank line right after
   the window's last token therefore ends the chunk there, at full length,
   and outranks earlier blank lines.
2. **Sentence end.** A token whose text ends with `.`, `!` or `?` and is
   followed by ASCII whitespace (space, tab, newline), or ends with `。`,
   `！` or `？`. The chunk ends with that token.
3. **Line break.** A token consisting only of whitespace that contains a
   `\n`, or is followed by one in the untokenized gap before the next token
   (the `\r` of a `\r\n`). The chunk ends with that token.
4. **Hard cut** after the window's last token (250 tokens).

How newline shapes come out (tokens shown with the original text they
cover):

| Text around the break | Tokens | Chunk ends |
| --- | --- | --- |
| `with\n\n中文` | `▁with` · gap `\n` · `▁`=`\n` · `中文` | after the `▁` (level 1) |
| `with\n\n\n中文` | `▁with` · gap `\n\n` · `▁`=`\n` · `中文` | after `▁with` (level 1: the first `\n\n` ends in the gap) |
| `with\n\nthe` (`\n\n` then a word) | `▁with` · gap `\n` · `▁the`=`\nthe` | nowhere: *p* falls inside `▁the`; a single `\n` before a word is never a break either |
| `with\n中文` | `▁with` · `▁`=`\n` · `中文` | after the `▁` (level 3) |
| `with\r\n中文` | `▁with` · `▁`=`\r` · gap `\n` · `中文` | after the `▁` (level 3) |
| `text.\n查询` | `.` · `▁`=`\n` · `查询` | after `.` (level 2 beats level 3) |

Measured sentence punctuation: `.` `!` `?` count before a space, tab or
newline but not before a no-break space, U+3000, a quote, a parenthesis,
a digit, a letter, an emoji or a CJK char (`e.g.x`, `./a.md`, `3.5`, `."`
are not breaks; `...` before a space is). `。` `！` `？` count before
anything. `;` `:` `,` `，` `；` `…` `．` `｡` never count. Form feed, U+2029
and NEL runs are not line breaks.

In Markdown documents (one sentence per line in the corpus) this means a
chunk usually ends after a heading line followed by a blank line when the
heading's blank line is a bare `▁` token (CJK or symbol after it), else at
the last sentence end in the window.

## Byte ranges and lengths

- `start_offset_bytes` is the start of the chunk's first token, except for
  the first chunk, which starts at byte 0.
- `end_offset_bytes` is the end of the chunk's last token, except for the
  last chunk, which ends at the end of the field (trailing text without
  tokens, such as the `\n` of a final `\r\n`, stays covered).
- `chunk_char_len` is the number of Unicode scalar values in the range.
- `chunk_idx` counts from 0 within each field.

Example (`galaxy_telescope_190.md`, 725 tokens):

| `chunk_idx` | Tokens | Bytes | Chars | Ended by |
| ---: | --- | --- | ---: | --- |
| 0 | 0–191 | 0–647 | 287 | blank line after `## Section 2` |
| 1 | 142–301 | 479–1013 | 204 | blank line after `## Section 3` |
| 2 | 252–498 | 851–1655 | 308 | blank line after `## Section 5` |
| 3 | 449–612 | 1498–2033 | 205 | blank line after `## Section 6` |
| 4 | 563–724 | 1871–2379 | 210 | end of document |

## Content normalization seen on the way

The stored Markdown content is not always the file's bytes: lines holding
only whitespace become empty (`\n \n` → `\n\n`, `\t\n\t\n` → `\t\n\n`,
`\r\n\r\n` → `\r\n\n`), runs of blank lines are limited (`\n\n\n\n` →
`\n\n\n`, a file of `\n\n\n` → `\n\n`), and a whitespace-only file is
stored empty. CRLF line ends inside text are kept. Chunk offsets refer to
the stored content. (Input for gy-extract; the splitter only sees the
stored text.)

## Stored vectors

- `embedding` is 384 signed bytes, `embedding_version` 4,
  `embedding_status` 1 once embedded (status 4 was not produced by these
  corpora).
- The code is **per-vector max-abs scaling**: `q = round(127 · x / max|x|)`.
  In all 2545 stored vectors of the four profiles the largest magnitude is
  exactly 127 and −128 never occurs; norms range 689–1185, so the scale is
  not a fixed `127 · x` of a unit vector. Cosine scoring makes the lost
  scale irrelevant; `dequantize` gives the unit vector of the code.
- Input text: `"passage: " + chunk text`, `<s> … </s>`, mean pooling of
  the last hidden state over the attention mask. Running the installed
  `model_uint8.onnx` (read in place) with ONNX Runtime on the CPU and this
  recipe reproduces 13 of 24 checked title vectors byte for byte and every
  other checked vector (titles and content) with cosine ≥ 0.996; without
  the prefix every vector gets worse (titles 0.94–0.98). The remaining
  differences are consistent with batched inference (the reference embeds
  padded batches and the model quantizes activations dynamically per
  batch) — a question for gy-infer, not for the code. Rounding ties never
  occurred, so round-half-away-from-zero and round-half-to-even agree.

## Open questions

- `embedding_status` 4 ("not embeddable") was never produced; candidates
  are model errors and over-long inputs.
- A blank-line position that lands exactly on the end of the window's last
  token when the following tokens end at the same byte (zero-width
  alignment) is clamped to the window in gy-embed; not observed.
- Default semantic policies for types other than txt, md and html are
  taken from the reference's registry, not measured.
