"""Inventory the reference install: PE metadata, imports, Rust crates, module paths.

Usage:
    python -I tools/re/inventory.py <install-dir> <out-dir>

Writes <out-dir>/inventory.json with one record per PE file (size, SHA-256,
machine, subsystem, version resource, imported DLLs and functions, export
count) and, for Rust binaries, the crates.io packages and first-party
source paths left in panic locations. Needs `pefile`
(scripts/re-venv.sh). Output stays in re-cache/.
"""

import hashlib
import json
import os
import re
import sys

import pefile

CRATE = re.compile(rb"([A-Za-z0-9_-]+-\d+\.\d+\.\d+[A-Za-z0-9.+-]*)[\\/]src[\\/]")
FIRST_PARTY = re.compile(rb"((?:gety[A-Za-z0-9_-]*|libs|crates)[\\/][A-Za-z0-9_\\/.-]+?\.rs)")


def version_info(pe):
    out = {}
    for fi in getattr(pe, "FileInfo", []) or []:
        for entry in fi:
            for table in getattr(entry, "StringTable", []):
                for k, v in table.entries.items():
                    out[k.decode(errors="replace")] = v.decode(errors="replace")
    return out


def describe(path):
    data = open(path, "rb").read()
    pe = pefile.PE(data=data, fast_load=True)
    pe.parse_data_directories(
        directories=[
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"],
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"],
        ]
    )
    imports = {}
    for imp in getattr(pe, "DIRECTORY_ENTRY_IMPORT", []):
        imports[imp.dll.decode()] = sorted(i.name.decode() for i in imp.imports if i.name)
    exports = []
    if hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
        exports = [s.name.decode() if s.name else f"#{s.ordinal}" for s in pe.DIRECTORY_ENTRY_EXPORT.symbols]
    crates = sorted({m.decode() for m in CRATE.findall(data)})
    paths = sorted(
        {m.decode().replace("\\", "/") for m in FIRST_PARTY.findall(data) if b"registry" not in m and b"rustc" not in m}
    )
    return {
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "machine": {0x8664: "x64", 0x14C: "x86", 0xAA64: "arm64"}.get(pe.FILE_HEADER.Machine, hex(pe.FILE_HEADER.Machine)),
        "subsystem": {2: "gui", 3: "console"}.get(pe.OPTIONAL_HEADER.Subsystem, pe.OPTIONAL_HEADER.Subsystem),
        "version": version_info(pe),
        "sections": [(s.Name.rstrip(b"\0").decode(errors="replace"), s.Misc_VirtualSize) for s in pe.sections],
        "imports": imports,
        "exports": len(exports),
        "export_sample": exports[:20],
        "crates": crates,
        "source_paths": paths,
    }


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    result = {}
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            if f.lower().endswith((".exe", ".dll")):
                p = os.path.join(dirpath, f)
                rel = os.path.relpath(p, root).replace("\\", "/")
                result[rel] = describe(p)
                print(f"{rel}: {result[rel]['size']} bytes, {len(result[rel]['crates'])} crates, "
                      f"{len(result[rel]['source_paths'])} first-party paths")
    with open(os.path.join(out, "inventory.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main()
