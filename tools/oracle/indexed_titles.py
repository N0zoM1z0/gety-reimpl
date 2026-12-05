"""List the documents an oracle profile indexed (titles and paths).

Usage:
    python3 -I tools/oracle/indexed_titles.py <work-dir> [--folders]

<work-dir> is a gy-oracle work directory (containing data/database). The
database and its WAL are copied to a temporary directory first; the
document tables of every folder connector are read and printed as
`doc_type<TAB>path` lines (paths rebuilt from parent ids). Only the
reference's ordinary tables are touched (its FTS5 tokenizer is not
available here).
"""

import os
import shutil
import sqlite3
import sys
import tempfile


def main():
    work = sys.argv[1]
    folders = "--folders" in sys.argv
    src = os.path.join(work, "data", "database")
    with tempfile.TemporaryDirectory() as tmp:
        for n in os.listdir(src):
            if n.startswith("gety_data_v"):
                shutil.copy2(os.path.join(src, n), os.path.join(tmp, n))
        con = sqlite3.connect(os.path.join(tmp, "gety_data_v1.db"))
        tables = [r[0] for r in con.execute("select name from sqlite_master where type='table' and name like 'index_idx_%'")]
        for t in tables:
            rows = {r[0]: r[1:] for r in con.execute(f'select id, parent_id, title, doc_type from "{t}"')}

            def path(i, depth=0):
                p = rows.get(i)
                if p is None or depth > 64:
                    return ""
                parent, title, _ = p
                return (path(parent, depth + 1) + "/" if parent in rows else "") + title

            for i, (_, title, dtype) in sorted(rows.items(), key=lambda kv: path(kv[0])):
                if dtype == "fs:folder" and not folders:
                    continue
                print(f"{dtype}\t{path(i)}")
        con.close()


if __name__ == "__main__":
    main()
