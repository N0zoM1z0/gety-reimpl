#!/usr/bin/env python3
"""Generate synthetic OCR test cases for gy-ocr.

Each case is an image plus `<name>.expected.txt`: the text in reading order
(rows separated by newlines, items on one row by a space), as
`gy_ocr::text_of` should return it, and `<name>.items.txt` with every drawn
text item on its own line. `<name>.kind` says how strictly the tests
compare: `exact` (clear rendered text: the whole text must match),
`fuzzy` (item recall and character error rate thresholds) or `hard` (known
limitation; reported, not asserted).

Usage (from the repository root, with re-cache/venv):

    re-cache/venv/bin/python tools/ocr/cases.py --out re-cache/ocr-cases

Fonts come from /mnt/c/Windows/Fonts (Arial, Segoe UI, Times New Roman,
Consolas, Microsoft YaHei, SimSun) with /usr/share/fonts fallbacks
(DejaVu, Droid Sans Fallback). Requires pillow and numpy.
"""

import argparse
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIN = "/mnt/c/Windows/Fonts"
LINUX = "/usr/share/fonts/truetype"
FONTS = {
    "sans": [f"{WIN}/arial.ttf", f"{LINUX}/dejavu/DejaVuSans.ttf"],
    "sans_bold": [f"{WIN}/arialbd.ttf", f"{LINUX}/dejavu/DejaVuSans-Bold.ttf"],
    "ui": [f"{WIN}/segoeui.ttf", f"{LINUX}/dejavu/DejaVuSans.ttf"],
    "ui_bold": [f"{WIN}/segoeuib.ttf", f"{LINUX}/dejavu/DejaVuSans-Bold.ttf"],
    "serif": [f"{WIN}/times.ttf", f"{LINUX}/dejavu/DejaVuSerif.ttf"],
    "serif_bold": [f"{WIN}/timesbd.ttf", f"{LINUX}/dejavu/DejaVuSerif-Bold.ttf"],
    "mono": [f"{WIN}/consola.ttf", f"{LINUX}/dejavu/DejaVuSansMono.ttf"],
    "cjk": [f"{WIN}/msyh.ttc", f"{LINUX}/droid/DroidSansFallbackFull.ttf"],
    "cjk_serif": [f"{WIN}/simsun.ttc", f"{LINUX}/droid/DroidSansFallbackFull.ttf"],
}


def font(kind, size):
    for path in FONTS[kind]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    raise SystemExit(f"no font for {kind}")


class Canvas:
    """An image plus the text items drawn on it, for the expected files."""

    def __init__(self, w, h, bg=(255, 255, 255)):
        self.img = Image.new("RGB", (w, h), bg)
        self.draw = ImageDraw.Draw(self.img)
        self.items = []  # (bbox, text)

    def text(self, x, y, s, f, fill=(0, 0, 0)):
        self.draw.text((x, y), s, font=f, fill=fill)
        self.items.append((self.draw.textbbox((x, y), s, font=f), s))

    def expected(self):
        return reading_order(self.items)


def reading_order(items):
    """Rows as gy-ocr forms them: items sorted by vertical centre join the
    current row when their centre is within half the mean of their height
    and the row's mean height of the row's mean centre; rows top to
    bottom, items left to right."""
    geo = sorted(((b[1] + b[3]) / 2, b[0], max(b[3] - b[1], 1), s) for b, s in items)
    rows = []
    for cy, left, h, s in geo:
        if rows:
            r = rows[-1]
            rcy = sum(i[0] for i in r) / len(r)
            rh = sum(i[2] for i in r) / len(r)
            if abs(cy - rcy) < 0.5 * (h + rh) / 2:
                r.append((cy, left, h, s))
                continue
        rows.append([(cy, left, h, s)])
    return "\n".join(" ".join(i[3] for i in sorted(r, key=lambda i: i[1])) for r in rows)


def save(out, name, img, expected, kind, items=None, fmt="png", **kw):
    """Writes the image and its expected files. `items` defaults to the
    rows of `expected`; pass a Canvas's drawn items when rows hold several."""
    path = os.path.join(out, f"{name}.{fmt}")
    img.save(path, **kw)
    if items is None:
        items = expected.split("\n")
    elif isinstance(items, Canvas):
        items = [s for _, s in items.items]
    with open(os.path.join(out, f"{name}.expected.txt"), "w", encoding="utf-8") as f:
        f.write(expected + "\n")
    with open(os.path.join(out, f"{name}.items.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(items) + "\n")
    with open(os.path.join(out, f"{name}.kind"), "w") as f:
        f.write(kind + "\n")
    print(f"{path}: {img.size[0]}x{img.size[1]} {kind}")


EN = [
    "The quick brown fox jumps over the lazy dog.",
    "Invoice 2024-11 total: 1,234.56 EUR (paid)",
    "Search documents by meaning, not only keywords.",
    "Contact: support@example.com or +1 555-0100",
    "Version 3.14 released on 12 March 2025.",
]
ZH = [
    "本地文档搜索按文件名和全文查找",
    "语义搜索让你用自然语言提问",
    "支持图片中的文字识别功能",
    "数据只保存在你的电脑上",
    "今天天气很好我们去公园散步",
]
MIXED = [
    "版本 2.0 发布：支持 OCR 与语义搜索",
    "价格 1299 元，含税 13%",
    "用户手册 User Guide 第 3 章",
    "Windows 和 macOS 都可以使用",
]


def paragraph(lines, f, w, line_h, margin=40, bg=(255, 255, 255), fill=(0, 0, 0)):
    c = Canvas(w, margin * 2 + line_h * len(lines), bg)
    for i, s in enumerate(lines):
        c.text(margin, margin + i * line_h, s, f, fill)
    return c


def rotated(c, angle):
    """Rotates a canvas image (counter-clockwise, PIL convention) on white."""
    return c.img.rotate(angle, expand=True, fillcolor=(255, 255, 255), resample=Image.BICUBIC)


def screenshot():
    """A 1920x1080 desktop-app-like screen: title bar, sidebar, content,
    status bar, a dark panel."""
    c = Canvas(1920, 1080, (243, 243, 243))
    d = c.draw
    d.rectangle([0, 0, 1920, 40], fill=(32, 32, 32))
    ui, ui_b = font("ui", 15), font("ui_bold", 15)
    c.text(16, 10, "Gety Search - Documents", ui, (255, 255, 255))
    d.rectangle([0, 40, 300, 1040], fill=(230, 230, 230))
    side = ["Home", "Recent files", "Documents", "Pictures", "Settings"]
    for i, s in enumerate(side):
        c.text(24, 70 + i * 40, s, font("ui", 16), (30, 30, 30))
    c.text(340, 64, "Quarterly report summary", font("ui_bold", 28), (20, 20, 20))
    body = [
        "Revenue grew 12% year over year while costs stayed flat.",
        "The new search engine indexes 2 million files in 40 minutes.",
        "Open the settings page to choose which folders are indexed.",
        "Results are ranked by title, full text and meaning.",
    ]
    for i, s in enumerate(body):
        c.text(340, 130 + i * 30, s, font("ui", 17), (40, 40, 40))
    # A table-like block with two columns on the same rows.
    for i, (k, v) in enumerate([("Name", "report_2024.pdf"), ("Size", "2.4 MB"), ("Modified", "2024-11-05 14:32")]):
        c.text(340, 300 + i * 32, k, ui_b, (60, 60, 60))
        c.text(520, 300 + i * 32, v, ui, (60, 60, 60))
    # Dark panel with light text.
    d.rectangle([1200, 100, 1860, 420], fill=(30, 34, 42))
    for i, s in enumerate(["Dark mode panel", "Indexed: 1,024,768 files", "Last update 5 minutes ago"]):
        c.text(1230, 130 + i * 40, s, font("ui", 18), (220, 220, 220))
    # Buttons.
    for i, s in enumerate(["Open", "Cancel"]):
        x = 1580 + i * 140
        d.rounded_rectangle([x, 980, x + 120, 1016], radius=4, fill=(0, 103, 192))
        c.text(x + 30, 988, s, ui, (255, 255, 255))
    d.rectangle([0, 1040, 1920, 1080], fill=(0, 90, 158))
    c.text(16, 1050, "Ready - 3 items selected", font("ui", 14), (255, 255, 255))
    return c


def doc_page():
    """A document page (A4 at 150 dpi) with a heading and paragraphs."""
    c = Canvas(1240, 1754)
    c.text(120, 120, "Annual Report 2024", font("serif_bold", 44))
    para = [
        "This report describes the progress of the project during",
        "the year. The team rewrote the search engine in Rust and",
        "reduced the memory use of the indexer by a factor of four.",
        "",
        "Section 2: Results",
        "Search latency fell from 120 ms to 9 ms on average, and",
        "the index now fits in 300 MB for one million documents.",
    ]
    y = 220
    for s in para:
        if s:
            f = font("serif_bold", 30) if s.startswith("Section") else font("serif", 28)
            c.text(120, y, s, f)
        y += 44
    zh = ["第二部分：中文段落", "本报告介绍了项目在这一年中的进展情况。"]
    for s in zh:
        c.text(120, y, s, font("cjk_serif", 28))
        y += 46
    return c


def code_block():
    c = Canvas(900, 260, (250, 250, 250))
    lines = [
        "fn main() {",
        '    let total = items.iter().sum::<u64>();',
        '    println!("total = {total}");',
        "}",
    ]
    for i, s in enumerate(lines):
        # Leading spaces are not visible text; expected rows are trimmed.
        x = 30 + (len(s) - len(s.lstrip())) * 12
        c.text(x, 40 + i * 44, s.strip(), font("mono", 22), (20, 20, 20))
    return c


def noisy_photo(rng):
    """English text on a textured, slightly blurred background, saved as a
    low-quality JPEG."""
    c = paragraph(EN[:4], font("sans", 34), 1100, 56, margin=60, bg=(214, 206, 190), fill=(35, 30, 25))
    arr = np.asarray(c.img).astype(np.int16)
    arr = arr + rng.integers(-18, 19, size=arr.shape, dtype=np.int16)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    return img, c.expected()


def colored():
    c = Canvas(1000, 300, (255, 255, 255))
    d = c.draw
    d.rectangle([0, 0, 500, 150], fill=(20, 60, 160))
    c.text(40, 55, "White on blue", font("sans_bold", 36), (255, 255, 255))
    d.rectangle([500, 0, 1000, 150], fill=(250, 220, 60))
    d.rectangle([0, 150, 1000, 300], fill=(200, 30, 40))
    c.text(540, 55, "Red on yellow", font("sans_bold", 36), (200, 20, 20))
    c.text(40, 205, "Warning: disk almost full", font("sans", 36), (255, 240, 240))
    return c


def ui_sizes():
    """1920x1080 with UI text from 9 to 20 px (Segoe UI and Microsoft YaHei)
    spread over the screen, to measure detection of small text."""
    c = Canvas(1920, 1080, (255, 255, 255))
    words = ["Settings", "Open recent", "Search all files", "Last modified", "Show hidden items", "文件名称", "最近打开"]
    y = 30
    for size in [9, 10, 11, 12, 13, 14, 16, 18, 20]:
        for col in range(3):
            i = (size + col) % len(words)
            f = font("cjk" if words[i][0] > "\u2e7f" else "ui", size)
            c.text(60 + col * 640, y, f"{words[i]} {size}px", f, (30, 30, 30))
        y += 3 * size + 40
    return c


def long_page():
    """A 1080x6000 scrolling capture: paragraphs of 16 px UI text with
    headings all the way down (detected in tiles)."""
    c = Canvas(1080, 6000, (255, 255, 255))
    rng = random.Random(3)
    words = ("search index file folder result query meaning text image scan page note report "
             "update version setting window open close fast local private").split()
    y = 40
    n = 0
    while y < 5900:
        if n % 6 == 0:
            c.text(60, y, f"Section {n // 6 + 1}: Notes", font("ui_bold", 24), (20, 20, 20))
            y += 48
        line = " ".join(rng.choice(words) for _ in range(9))
        c.text(60, y, f"{n + 1}. {line}", font("ui", 16), (40, 40, 40))
        y += 30
        n += 1
    return c


def big_image():
    """6000x4000 (24 MP): the detector input is downscaled."""
    c = Canvas(6000, 4000, (250, 250, 245))
    for i, s in enumerate(["Large image test", "Downscaled before detection", "Total 98.5 percent"]):
        c.text(400, 600 + i * 900, s, font("sans", 200))
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="re-cache/ocr-cases")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(7)
    random.seed(7)

    c = paragraph(EN, font("sans", 28), 900, 46)
    save(a.out, "en_paragraph", c.img, c.expected(), "exact")
    c = paragraph(ZH, font("cjk", 30), 700, 50)
    save(a.out, "zh_paragraph", c.img, c.expected(), "exact")
    c = paragraph(MIXED, font("cjk", 28), 800, 48)
    save(a.out, "mixed", c.img, c.expected(), "exact")
    c = paragraph([EN[0]], font("sans", 24), 540, 30, margin=4)
    save(a.out, "single_line", c.img, c.expected(), "exact")

    c = paragraph(EN[:3], font("sans", 30), 900, 50)
    save(a.out, "rotated_8", rotated(c, 8), c.expected(), "exact")
    c = paragraph(EN[:3], font("sans", 30), 900, 50)
    save(a.out, "rotated_neg20", rotated(c, -20), c.expected(), "fuzzy")
    # Rotated 90 degrees clockwise: lines read top to bottom and the tall
    # crops rotate back upright. The vertical lines stand side by side, so
    # they form one row, ordered left to right.
    c = paragraph(EN[:2], font("sans", 30), 900, 50)
    save(a.out, "rotated_cw90", rotated(c, -90), " ".join(reversed(EN[:2])), "fuzzy", items=EN[:2])
    # Counter-clockwise and upside down: the crops come out upside down and
    # are read only through the 180-degree retry; the page's reading order
    # is not recovered.
    c = paragraph(EN[:2], font("sans", 30), 900, 50)
    save(a.out, "rotated_ccw90", rotated(c, 90), c.expected(), "hard")
    c = paragraph(EN[:2], font("sans", 30), 900, 50)
    save(a.out, "upside_down", rotated(c, 180), "\n".join(reversed(EN[:2])), "hard")

    c = screenshot()
    save(a.out, "screenshot", c.img, c.expected(), "fuzzy", items=c)
    c = doc_page()
    save(a.out, "doc_page", c.img, c.expected(), "fuzzy", items=c)
    c = code_block()
    save(a.out, "code", c.img, c.expected(), "fuzzy", items=c)
    img, exp = noisy_photo(rng)
    save(a.out, "noisy_jpeg", img, exp, "fuzzy", fmt="jpg", quality=60)
    c = colored()
    save(a.out, "colored", c.img, c.expected(), "exact", items=c)
    c = paragraph(["Small 11 px status text in a toolbar", "Another tiny line: 42 items, 3 selected"], font("ui", 11), 400, 18, margin=10)
    save(a.out, "small_text", c.img, c.expected(), "fuzzy")
    c = ui_sizes()
    save(a.out, "ui_sizes", c.img, c.expected(), "fuzzy", items=c)
    c = long_page()
    save(a.out, "long_page", c.img, c.expected(), "fuzzy", items=c)
    c = big_image()
    save(a.out, "big_image", c.img, c.expected(), "exact")
    # The same paragraph in every supported container format.
    c = paragraph(EN[:2], font("sans", 26), 700, 44)
    for fmt, kw in [("gif", {}), ("bmp", {}), ("tiff", {}), ("webp", {"lossless": True})]:
        save(a.out, f"format_{fmt}", c.img, c.expected(), "exact", fmt=fmt, **kw)


if __name__ == "__main__":
    main()
