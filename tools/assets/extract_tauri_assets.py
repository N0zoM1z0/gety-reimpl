"""Extract the web front end a Tauri 2 application embeds in its executable.

Usage:
    python -I tools/assets/extract_tauri_assets.py <app.exe> <out-dir>

Tauri's code generator stores the front end as a `phf` map from asset path
to brotli-compressed bytes. In the image the map's entries are an array of
`(&str, &[u8])`, i.e. four little-endian u64 words each: key pointer, key
length, value pointer, value length, with pointers as virtual addresses at
the preferred image base. The script finds the entry for `/index.html`,
walks the array in both directions while the words still look like an
entry, and writes every asset (decompressed when `brotli` is installed,
otherwise as `<name>.br`) plus `manifest.json`.

The output is vendor code: it stays in re-cache/ and is read for behaviour
only.
"""

import json
import os
import re
import struct
import sys

import pefile

try:
    import brotli
except ImportError:  # pragma: no cover - optional
    brotli = None


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    exe, out = sys.argv[1], sys.argv[2]
    data = open(exe, "rb").read()
    pe = pefile.PE(data=data, fast_load=True)
    base = pe.OPTIONAL_HEADER.ImageBase
    size = pe.OPTIONAL_HEADER.SizeOfImage

    def off2va(off):
        for s in pe.sections:
            if s.PointerToRawData <= off < s.PointerToRawData + s.SizeOfRawData:
                return base + s.VirtualAddress + off - s.PointerToRawData
        return None

    def va2off(va):
        rva = va - base
        for s in pe.sections:
            if s.VirtualAddress <= rva < s.VirtualAddress + max(s.Misc_VirtualSize, s.SizeOfRawData):
                return s.PointerToRawData + rva - s.VirtualAddress
        return None

    def entry(off):
        kp, kl, vp, vl = struct.unpack_from("<QQQQ", data, off)
        if not (base <= kp < base + size and 0 < kl < 512 and base <= vp < base + size and vl < 1 << 30):
            return None
        ko, vo = va2off(kp), va2off(vp)
        if ko is None or vo is None:
            return None
        try:
            key = data[ko : ko + kl].decode("utf-8")
        except UnicodeDecodeError:
            return None
        if not key.startswith("/"):
            return None
        return key, vo, vl

    key = b"/index.html"
    table = None
    for m in re.finditer(re.escape(key), data):
        va = off2va(m.start())
        if va is None:
            continue
        needle = struct.pack("<QQ", va, len(key))
        for h in re.finditer(re.escape(needle), data):
            if entry(h.start()) is None:
                continue
            start = h.start()
            while entry(start - 32) is not None:
                start -= 32
            end = h.start()
            while entry(end + 32) is not None:
                end += 32
            table = [entry(o) for o in range(start, end + 32, 32)]
            break
        if table:
            break
    if not table:
        sys.exit("no Tauri asset table found")

    manifest = []
    for name, off, length in table:
        raw = data[off : off + length]
        payload, suffix = raw, ".br"
        if brotli is not None:
            try:
                payload, suffix = brotli.decompress(raw), ""
            except brotli.error:
                payload, suffix = raw, ""
        path = os.path.join(out, name.lstrip("/") + suffix)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(payload)
        manifest.append({"path": name, "compressed": length, "size": len(payload)})
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"{len(manifest)} assets, {sum(m['size'] for m in manifest)} bytes -> {out}")


if __name__ == "__main__":
    main()
