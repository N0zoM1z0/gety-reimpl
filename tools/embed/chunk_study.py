"""Export the reference's chunks from an oracle profile for the splitter test.

Usage:
    python3 -I tools/embed/chunk_study.py <profile-database-dir> <out.jsonl> [--report <tokenizer.json>]

<profile-database-dir> is an oracle profile's `data/database` folder. The
database and its `-wal`/`-shm` files are copied to a temporary directory
first and only the copy is opened (the reference may still be running on
the original). Only ordinary tables are read (`chunks` and the folder
connector's document table); the FTS5 tables need the reference's own
tokenizer and are never touched.

One JSON object per document of a `file:` type is written:

    {"title": ..., "doc_type": "file:md", "content_format": "markdown", "content": ...,
     "chunks": [[field_iid, start_offset_bytes, end_offset_bytes, chunk_char_len, chunk_idx,
                 embedding_status], ...]}

Use only profiles that indexed synthetic corpora (tools/oracle/gen_corpus.py,
tools/embed/gen_chunk_probes.py): the export contains document text.

With --report (needs `tokenizers`, e.g. re-cache/venv) every document is
also printed with its chunks as token-index ranges, the view used to work
out the splitting rules in docs/reverse-engineering/06-chunking.md.
"""

import json
import os
import shutil
import sqlite3
import sys
import tempfile


def export(db_dir, out_path):
    tmp = tempfile.mkdtemp(prefix="gy-chunks-")
    try:
        for suffix in ("", "-wal", "-shm"):
            src = os.path.join(db_dir, "gety_data_v1.db" + suffix)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(tmp, "gety_data_v1.db" + suffix))
        con = sqlite3.connect(os.path.join(tmp, "gety_data_v1.db"))
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'index_idx_%'")]
        docs = []
        for table in tables:
            index_iid = con.execute("SELECT iid FROM connectors WHERE id = ?", (table[len("index_idx_"):],)).fetchone()
            rows = con.execute(
                f'SELECT iid, title, doc_type, content_format, content FROM "{table}" '
                "WHERE doc_type LIKE 'file:%' ORDER BY iid").fetchall()
            for iid, title, doc_type, fmt, content in rows:
                chunks = con.execute(
                    "SELECT field_iid, start_offset_bytes, end_offset_bytes, chunk_char_len, chunk_idx, "
                    "embedding_status FROM chunks WHERE doc_iid = ? AND index_iid = ? "
                    "ORDER BY field_iid, chunk_idx", (iid, index_iid[0] if index_iid else 1)).fetchall()
                docs.append({"title": title, "doc_type": doc_type, "content_format": fmt,
                             "content": content or "", "chunks": [list(c) for c in chunks]})
        con.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"{len(docs)} documents, {sum(len(d['chunks']) for d in docs)} chunks -> {out_path}")
    return docs


def report(docs, tokenizer_path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    tok.no_truncation()
    for d in docs:
        for field, text in ((0, d["title"]), (1, d["content"])):
            enc = tok.encode(text, add_special_tokens=False)
            prefix = [0]
            for ch in text:
                prefix.append(prefix[-1] + len(ch.encode("utf-8")))
            offs = [(prefix[s], prefix[e]) for s, e in enc.offsets]
            parts = []
            for f, s, e, _, _, _ in d["chunks"]:
                if f != field:
                    continue
                si = next((i for i, o in enumerate(offs) if o[0] == s), "?%d" % s)
                ei = next((i for i in range(len(offs) - 1, -1, -1) if offs[i][1] == e), "?%d" % e)
                parts.append(f"[{si}..{ei}]")
            if parts:
                print(f"{d['title'][:40]:40s} f{field} n={len(offs):5d} {' '.join(parts)}")


def main():
    args = sys.argv[1:]
    if len(args) not in (2, 4):
        sys.exit(__doc__)
    docs = export(args[0], args[1])
    if len(args) == 4 and args[2] == "--report":
        report(docs, args[3])


if __name__ == "__main__":
    main()
