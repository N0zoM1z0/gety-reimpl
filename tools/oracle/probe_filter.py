"""Generate a probe corpus for the reference's built-in file-system filters.

Usage:
    python3 -I tools/oracle/probe_filter.py <out-dir>
    (then index it with gy-oracle into a separate --work profile and list
    which titles made it into the document table: tools/oracle/indexed_titles.py)

Every candidate word appears as a whole file name word, inside a camelCase
name, as a substring of a longer word, and as a folder name, so the
indexed/missing pattern shows whether the rule matches word components,
substrings or folders. Hidden and system attributes are set with attrib.exe
when the output is on a Windows drive.
"""

import os
import shutil
import subprocess
import sys

WORDS = (
    "cache cached caches temp tmp backup backups bak log logs thumb thumbs thumbnail "
    "trash recycle crash dump debug release build dist target vendor node_modules "
    "venv env site packages history cookies session draft old copy archive test tests "
    "sample example demo private secret config settings readme license"
).split()


def write(path, text="probe text for the filter study\n"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main():
    out = sys.argv[1]
    if os.path.isdir(out):
        shutil.rmtree(out)
    for w in WORDS:
        cap = w.capitalize()
        write(os.path.join(out, "names", f"{w} probe.txt"))
        write(os.path.join(out, "names", f"probe{cap}File.txt"))
        write(os.path.join(out, "names", f"pre{w}post probe.txt"))
        write(os.path.join(out, "names", f"probe_{w}_under.txt"))
        write(os.path.join(out, "folders", w, f"inside {w} folder.txt"))
        write(os.path.join(out, "folders", f"My{cap}Folder", f"inside camel {w} folder.txt"))
    write(os.path.join(out, "names", "control probe.txt"))
    write(os.path.join(out, "attrs", "hidden probe.txt"))
    write(os.path.join(out, "attrs", "system probe.txt"))
    write(os.path.join(out, "attrs", "readonly probe.txt"))
    write(os.path.join(out, "attrs", "~$owner probe.docx"))
    write(os.path.join(out, "attrs", "dot.leading probe.txt"))
    write(os.path.join(out, "attrs", ".dotfile probe.txt"))
    write(os.path.join(out, "attrs", "_underscore probe.txt"))
    os.makedirs(os.path.join(out, ".dotfolder"), exist_ok=True)
    write(os.path.join(out, ".dotfolder", "inside dotfolder.txt"))
    write(os.path.join(out, "hiddenfolder", "inside hidden folder.txt"))
    if out.startswith("/mnt/"):
        win = subprocess.run(["wslpath", "-w", out], capture_output=True, text=True).stdout.strip()
        for args in (["+h", "attrs\\hidden probe.txt"], ["+s", "attrs\\system probe.txt"], ["+r", "attrs\\readonly probe.txt"], ["+h", "hiddenfolder"]):
            subprocess.run(["attrib.exe", args[0], win + "\\" + args[1]], stdin=subprocess.DEVNULL, capture_output=True)
    print(f"probe corpus written to {out}")


if __name__ == "__main__":
    main()
