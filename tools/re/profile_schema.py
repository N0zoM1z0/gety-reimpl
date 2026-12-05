"""Dump the SQLite schema and row counts of a reference Gety profile.

Usage:
    python -I tools/re/profile_schema.py <data-dir> <out-dir>

<data-dir> is a profile `data` folder; by default use the oracle's private
profile (%TEMP%\\gy-oracle\\data), which only ever indexed the synthetic
corpus. The database (with its WAL) is copied first so the live file is
never opened. Writes <out-dir>/schema.sql and <out-dir>/tables.tsv; the
copy is deleted afterwards. Tables whose virtual-table module is not
available here (the reference registers its own FTS5 tokenizer) are listed
with their shadow tables' counts.
"""

import os
import shutil
import sqlite3
import sys
import tempfile


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src = os.path.join(sys.argv[1], "database")
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name in os.listdir(src):
            if name.startswith("gety_data_v"):
                shutil.copy2(os.path.join(src, name), os.path.join(tmp, name))
        dbs = [n for n in os.listdir(tmp) if n.endswith(".db")]
        if not dbs:
            sys.exit(f"no gety_data_v*.db under {src}")
        con = sqlite3.connect(os.path.join(tmp, dbs[0]))
        rows = con.execute("select type, name, tbl_name, sql from sqlite_master order by rowid").fetchall()
        with open(os.path.join(out, "schema.sql"), "w", encoding="utf-8") as fh:
            for _, _, _, sql in rows:
                if sql:
                    fh.write(sql.strip() + ";\n\n")
        with open(os.path.join(out, "tables.tsv"), "w", encoding="utf-8") as fh:
            for typ, name, _, _ in rows:
                if typ != "table":
                    continue
                try:
                    n = con.execute(f'select count(*) from "{name}"').fetchone()[0]
                except sqlite3.Error as e:
                    n = f"? ({e})"
                fh.write(f"{name}\t{n}\n")
        con.close()
    print(f"schema and counts of {dbs[0]} -> {out}")


if __name__ == "__main__":
    main()
