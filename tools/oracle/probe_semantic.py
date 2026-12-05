"""Infer the reference's semantic scoring from its own stored vectors.

Usage (re-cache/venv has onnxruntime, numpy and tokenizers):
    re-cache/venv/bin/python -I tools/oracle/probe_semantic.py MODEL_DIR GETY_DB REF_JSONL [none|basic|extended|all]

MODEL_DIR is the reference's gety-embed-v0 folder (read in place), GETY_DB
a copy of an oracle profile's gety_data_v1.db (synthetic corpus only) and
REF_JSONL the oracle's recorded results. The query is embedded with ONNX
Runtime ("query: " prefix, mean pooling); candidate similarity rules are
scored by how many semantic-only ranks (score 0.7/rank) they reproduce, and
the similarity cut-off is bracketed from the queries that return fewer
than 30 semantic documents.
"""

import json
import sqlite3
import sys

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

LEVELS = {
    "none": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


def main():
    model, db, ref_path = sys.argv[1:4]
    level = sys.argv[4] if len(sys.argv) > 4 else "basic"
    tok = Tokenizer.from_file(model + "/tokenizer.json")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.graph_optimization_level = LEVELS[level]
    sess = ort.InferenceSession(model + "/onnx/model_uint8.onnx", so, providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]

    def embed(text):
        ids = np.array([tok.encode(text).ids[:512]], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.zeros_like(ids)
        v = sess.run(None, feed)[0][0].mean(0)
        return v / np.linalg.norm(v)

    c = sqlite3.connect(db)
    rows = c.execute("select doc_iid, embedding from chunks where embedding_status = 1").fetchall()
    titles = {}
    for (t,) in c.execute("select name from sqlite_master where type = 'table' and name like 'index_idx_%'"):
        titles.update(dict(c.execute(f'select iid, title from "{t}"')))
    doc = [r[0] for r in rows]
    v8 = np.stack([np.frombuffer(r[1], dtype=np.int8).astype(np.float32) for r in rows])
    v8n = v8 / np.linalg.norm(v8, axis=1, keepdims=True)

    ref = {}
    for line in open(ref_path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("semantic") and "error" not in r:
            ref[r["query"]] = r["response"]["results"]
    qv = {q: embed("query: " + q) for q in ref}

    def q8(v):
        return np.round(v / np.abs(v).max() * 127)

    rules = {
        "cos(f32 query, int8 chunk)": lambda q: v8n @ q,
        "cos(int8 query, int8 chunk)": lambda q: v8n @ (q8(q) / np.linalg.norm(q8(q))),
        "dot(f32 query, raw int8 chunk)": lambda q: v8 @ q,
    }
    for name, f in rules.items():
        ok = tot = full = 0
        lo_in, hi_out = 9.0, -9.0
        for q, res in ref.items():
            best = {}
            for d, x in zip(doc, f(qv[q]).tolist()):
                best[d] = max(best.get(d, -1e30), x)
            ranked = sorted(best.items(), key=lambda t: -t[1])
            pos = {titles.get(d): i + 1 for i, (d, _) in enumerate(ranked)}
            good = True
            for x in res:
                if x["matched_strategies"] == 4:
                    tot += 1
                    if pos.get(x["title"]["text"]) == round(0.7 / x["match_score"]):
                        ok += 1
                    else:
                        good = False
            full += good
            n = sum(1 for x in res if x["matched_strategies"] & 4)
            if n < 30 and n < len(ranked):
                if n:
                    lo_in = min(lo_in, ranked[n - 1][1])
                hi_out = max(hi_out, ranked[n][1])
        print(f"{name:32} ranks {ok}/{tot}, queries fully {full}/{len(ref)}; "
              f"cut-off: lowest returned {lo_in:.4f}, highest dropped {hi_out:.4f}")


if __name__ == "__main__":
    main()
