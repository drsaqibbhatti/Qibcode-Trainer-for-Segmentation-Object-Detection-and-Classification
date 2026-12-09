"""Generate the QibVision application icon (PNG sizes + Windows .ico) from the QibCode brand mark.

Usage:  python build/make_icon.py [--svg path/to/custom_logo.svg] [--png path/to/custom_logo.png]

Without arguments the built-in icon (QibCode "Q" mark - blue ring, red tail - on the dark navy brand
background) is rendered. Output: qibvision/assets/icon.svg, icon_<size>.png, icon.png (256), icon.ico
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, "qibvision", "assets")

ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#1A2A55"/>
      <stop offset="0.55" stop-color="#0F1A3A"/>
      <stop offset="1" stop-color="#0B1226"/>
    </linearGradient>
    <radialGradient id="glow" cx="0.42" cy="0.40" r="0.55">
      <stop offset="0" stop-color="#3B7BEA" stop-opacity="0.28"/>
      <stop offset="1" stop-color="#3B7BEA" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <!-- rounded tile -->
  <rect x="4" y="4" width="248" height="248" rx="58" fill="url(#bg)"/>
  <rect x="4" y="4" width="248" height="248" rx="58" fill="url(#glow)"/>
  <rect x="9" y="9" width="238" height="238" rx="54" fill="none" stroke="#27325A" stroke-width="2"/>
  <!-- QibCode mark: blue ring + red tail (brand colours #3B7BEA / #F26B74), scaled from the 48px wordmark icon -->
  <g transform="translate(26 26) scale(4.25)" fill="none" stroke-width="7" stroke-linecap="round">
    <circle cx="22" cy="22" r="15" stroke="#3B7BEA"/>
    <path d="M30 30 38 38" stroke="#F26B74"/>
  </g>
  <!-- vision cue: lens dot in the ring -->
  <circle cx="119.5" cy="119.5" r="11" fill="#EEF1F8" opacity="0.92"/>
  <circle cx="115" cy="115" r="3.5" fill="#0B1226" opacity="0.55"/>
</svg>
"""


def render_svg_to_png(svg_path: str, size: int, out_path: str) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt, QRectF
    from PySide6.QtGui import QImage, QPainter, QColor, QGuiApplication
    from PySide6.QtSvg import QSvgRenderer

    app = QGuiApplication.instance() or QGuiApplication(sys.argv)
    renderer = QSvgRenderer(svg_path)
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(QColor(0, 0, 0, 0))
    painter = QPainter(img)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.SmoothPixmapTransform)
    renderer.render(painter, QRectF(0, 0, size, size))
    painter.end()
    img.save(out_path)


def png_to_sizes(png_path: str, size: int, out_path: str) -> None:
    from PIL import Image

    im = Image.open(png_path).convert("RGBA")
    im = im.resize((size, size), Image.LANCZOS)
    im.save(out_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--svg", help="custom logo SVG (square)")
    ap.add_argument("--png", help="custom logo PNG (square, >= 256 px)")
    args = ap.parse_args()
    os.makedirs(ASSETS, exist_ok=True)
    sizes = [16, 24, 32, 48, 64, 128, 256]

    svg_path = os.path.join(ASSETS, "icon.svg")
    if args.png:
        base = os.path.join(ASSETS, "icon_256.png")
        png_to_sizes(args.png, 256, base)
        for s in sizes:
            png_to_sizes(args.png, s, os.path.join(ASSETS, f"icon_{s}.png"))
    else:
        if args.svg:
            with open(args.svg, "r", encoding="utf-8") as f:
                svg_text = f.read()
        else:
            svg_text = ICON_SVG
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(svg_text)
        for s in sizes:
            render_svg_to_png(svg_path, s, os.path.join(ASSETS, f"icon_{s}.png"))
    import shutil

    shutil.copyfile(os.path.join(ASSETS, "icon_256.png"), os.path.join(ASSETS, "icon.png"))

    from PIL import Image

    base = Image.open(os.path.join(ASSETS, "icon_256.png")).convert("RGBA")
    base.save(os.path.join(ASSETS, "icon.ico"), format="ICO", sizes=[(s, s) for s in sizes])
    # Inno Setup wizard bitmap (BMP without alpha, composited on white)
    small = Image.new("RGBA", (55, 55), (255, 255, 255, 255))
    small.alpha_composite(base.resize((55, 55), Image.LANCZOS))
    small.convert("RGB").save(os.path.join(ASSETS, "wizard_small.bmp"), format="BMP")
    print("icon written to", ASSETS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
