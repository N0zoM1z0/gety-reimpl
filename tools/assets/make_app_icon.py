"""Draw the gety-reimpl application icon and write it as a multi-size ICO.

Usage:
    python3 -I tools/assets/make_app_icon.py crates/app/res/app.ico

The icon is drawn procedurally (no image assets, no dependencies): a
rounded square with a blue-to-violet gradient, a white page with text
lines and a magnifier over its corner. Each size is rendered with 4x4
supersampling and stored as a PNG entry (Windows Vista and later).
"""

import math
import struct
import sys
import zlib

SIZES = [16, 20, 24, 32, 40, 48, 64, 256]
SS = 4  # supersampling factor per axis


def rounded_rect(x, y, x0, y0, x1, y1, r):
    """Signed-ish inside test for a rounded rectangle."""
    cx = min(max(x, x0 + r), x1 - r)
    cy = min(max(y, y0 + r), y1 - r)
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r and x0 <= x <= x1 and y0 <= y <= y1


def seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    qx, qy = ax + t * dx, ay + t * dy
    return math.hypot(px - qx, py - qy)


def sample(u, v):
    """RGBA (0..1) of the icon at unit coordinates (u, v)."""
    if not rounded_rect(u, v, 0.03, 0.03, 0.97, 0.97, 0.22):
        return (0.0, 0.0, 0.0, 0.0)
    t = (u + v) / 2.0
    top = (0x3B / 255, 0x82 / 255, 0xF6 / 255)
    bottom = (0x6D / 255, 0x28 / 255, 0xD9 / 255)
    col = tuple(a + (b - a) * t for a, b in zip(top, bottom))
    white = (1.0, 1.0, 1.0)
    # Page with a folded corner.
    px0, py0, px1, py1 = 0.22, 0.17, 0.66, 0.78
    fold = 0.12
    on_page = px0 <= u <= px1 and py0 <= v <= py1 and not (u > px1 - fold and v < py0 + fold and (u - (px1 - fold)) > (v - py0))
    if on_page:
        col = white
        if u > px1 - fold and v < py0 + fold:
            col = (0.85, 0.88, 0.97)
        for ly, lx1 in ((0.38, 0.58), (0.48, 0.58), (0.58, 0.50)):
            if abs(v - ly) < 0.025 and px0 + 0.07 <= u <= lx1:
                col = (0.55, 0.60, 0.85)
    # Magnifier: ring plus handle, outlined in the gradient colour.
    cx, cy, r = 0.60, 0.60, 0.16
    d = math.hypot(u - cx, v - cy)
    handle = seg_dist(u, v, cx + r * 0.72, cy + r * 0.72, 0.84, 0.84)
    if d < r + 0.075 or handle < 0.085:
        col = tuple(a + (b - a) * t for a, b in zip(top, bottom))
    if d < r - 0.035:
        col = (0.93, 0.95, 1.0)
    if abs(d - r) <= 0.045 or handle < 0.05:
        col = white
    return (col[0], col[1], col[2], 1.0)


def render(size):
    rows = []
    for y in range(size):
        row = bytearray([0])  # PNG filter: none
        for x in range(size):
            acc = [0.0, 0.0, 0.0, 0.0]
            for sy in range(SS):
                for sx in range(SS):
                    u = (x + (sx + 0.5) / SS) / size
                    v = (y + (sy + 0.5) / SS) / size
                    r, g, b, a = sample(u, v)
                    acc[0] += r * a
                    acc[1] += g * a
                    acc[2] += b * a
                    acc[3] += a
            n = SS * SS
            a = acc[3] / n
            if a > 0:
                rgb = [min(255, round(c / acc[3] * 255)) for c in acc[:3]]
            else:
                rgb = [0, 0, 0]
            row += bytes(rgb + [round(a * 255)])
        rows.append(bytes(row))
    return png(size, b"".join(rows))


def png(size, raw):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "app.ico"
    images = [render(s) for s in SIZES]
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries = b""
    for s, data in zip(SIZES, images):
        dim = 0 if s >= 256 else s
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    with open(out, "wb") as f:
        f.write(header + entries + b"".join(images))
    print(f"wrote {out} ({', '.join(map(str, SIZES))} px)")


if __name__ == "__main__":
    main()
