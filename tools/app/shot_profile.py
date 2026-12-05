"""Prepare the screenshot profile and a search-response fixture.

Usage:
    python3 -I tools/app/shot_profile.py <shot dir (WSL path)> <shot dir (Windows path)> <fixture.json>

* `<shot dir>/home/data/connectors.json` gets one folder source: the
  synthetic corpus in `<shot dir>/corpus` (made by tools/oracle/gen_corpus.py).
* `<fixture.json>` gets a search response in the host's shape for the
  query "quarterly budget": every corpus document containing the phrase,
  with up to two snippets with UTF-16 highlight ranges and a spread of
  matched strategies (title / content / semantic) and
  `semantic_status: not_ready`. The full-text and semantic engines are not
  wired into the host yet; the fixture lets `--screenshot --results`
  check how snippets, badges and the notice render. Paths point at the
  real corpus files, so the preview shows their text.
"""

import json
import os
import re
import sys

TERMS = ["quarterly", "budget"]


def u16(s):
    return len(s.encode("utf-16-le")) // 2


def ranges(text):
    out = [{"utf16_range": {"start": u16(text[: m.start()]), "end": u16(text[: m.end()])}} for t in TERMS for m in re.finditer(t, text, re.I)]
    return sorted(out, key=lambda h: h["utf16_range"]["start"])


def main():
    shot_wsl, shot_win, out = sys.argv[1:4]
    corpus = os.path.join(shot_wsl, "corpus")
    win_corpus = shot_win + "\\corpus"
    source = [{"id": "folder_1", "kind": "folder", "name": "Corpus", "path": win_corpus, "enabled": True, "created_at": ""}]
    os.makedirs(os.path.join(shot_wsl, "home", "data"), exist_ok=True)
    with open(os.path.join(shot_wsl, "home", "data", "connectors.json"), "w") as f:
        json.dump(source, f, indent=2)

    hits = []
    for dirpath, _, files in sorted(os.walk(corpus)):
        for name in sorted(files):
            if not name.endswith((".txt", ".md")):
                continue
            path = os.path.join(dirpath, name)
            text = open(path, encoding="utf-8", errors="replace").read()
            found = [m.start() for m in re.finditer("quarterly budget", text, re.I)]
            if not found:
                continue
            snippets = []
            for at in found[:2]:
                a = max(0, at - 50)
                piece = text[a : at + 90]
                snippets.append({
                    "highlighted_text": {"text": piece, "highlights": ranges(piece)},
                    "utf16_chars_offset": u16(text[:a]),
                    "utf16_chars_len": u16(piece),
                })
            rel = os.path.relpath(path, corpus).replace("/", "\\")
            hits.append({
                "connector_id": "folder_1",
                "doc_id": "0",
                "doc_type": "file:" + name.rsplit(".", 1)[-1],
                "title": {"text": name, "highlights": ranges(name)},
                "update_time": "2026-11-28T09:30:00+01:00",
                "snippets": snippets,
                "matched_strategies": 0,
                "match_score": 0.0,
                "meta_info": {"doc_link": {"type": "file", "data": win_corpus + "\\" + rel}},
            })
    hits.sort(key=lambda h: (-len(h["title"]["highlights"]), h["title"]["text"]))
    for i, h in enumerate(hits):
        h["matched_strategies"] = [7, 3, 6, 2, 4, 2][i % 6] if h["title"]["highlights"] else [2, 6, 4][i % 3]
        h["match_score"] = round(3.0 / (i + 1), 4)
    result = {"total_count": len(hits), "offset": 0, "length": min(20, len(hits)), "semantic_status": "not_ready", "results": hits[:20]}
    with open(out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"profile {shot_win}\\home; fixture {out}: {len(hits)} documents contain 'quarterly budget'")


if __name__ == "__main__":
    main()
