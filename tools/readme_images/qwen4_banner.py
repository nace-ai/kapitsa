#!/usr/bin/env python3
# Renders the README's Qwen 4 launch banner (docs/assets/qwen4-banner-{light,dark}.svg) in the header's style: the same
# card, beam mark, colors and Geist Mono outlines as readme_images.py --headers, so it needs no fonts and no Chrome.
#   python3 tools/readme_images/qwen4_banner.py [--out DIR]
# It carries no speed number: the model's published facts only. The grid is 35 squares, one per billion parameters,
# with the 3 active per token in green.
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_images import ASSETS, HEADER, ROOT, Outlines, mark_body, num, svg_open  # noqa: E402

W, H = 1200, 360
TITLE = "Qwen 4 runs on Kapitsa"
DESC = ("Qwen4-35B-A3B runs on Kapitsa: a mixture-of-experts model by Qwen with 35B parameters, 3B of them active per "
        "token, image input, Apache 2.0. The grid shows 35 squares, one per billion parameters, 3 of them green.")
CHIPS = ["35B total", "3B active", "MoE", "vision", "Apache 2.0"]
ACTIVE = {4, 16, 30}  # which squares are green: spread out, as a router's picks are


def banner(glyphs, theme):
    t = HEADER[theme]
    g = Outlines(glyphs)
    P = lambda c: f'fill="{c}"'  # noqa: E731
    body = [f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="26" fill="{t["card"]}" stroke="{t["edge"]}" stroke-width="2"/>',
            '<g transform="translate(64 52) scale(0.42)" fill="none">'
            + mark_body(lambda k: f'fill="{t[k]}"', lambda k: f'stroke="{t[k]}"', "qwin") + "</g>",
            g.text("kapitsa", "semibold", 136, 87, 34, P(t["text"])),
            g.text("NEW MODEL", "semibold", 64, 150, 17, P(t["kmethod"]))]
    size = 56
    body += [g.text("Qwen 4", "semibold", 64, 216, size, P(t["main"])),
             g.text("runs on Kapitsa", "semibold", 64 + 7 * 0.6 * size, 216, size, P(t["text"])),
             g.text("Qwen4-35B-A3B, on your Mac", "regular", 64, 262, 22, P(t["muted"]))]
    x, fs = 64, 17
    for c in CHIPS:
        w = len(c) * 0.6 * fs + 28
        body += [f'<rect x="{num(x)}" y="290" width="{num(w)}" height="36" rx="18" fill="{t["bg"]}" stroke="{t["edge"]}" stroke-width="1.5"/>',
                 g.text(c, "regular", x + 14, 314, fs, P(t["text"]))]
        x += w + 10
    cell, gap, gx, gy = 30, 7, 884, 66
    for i in range(35):
        r, c = divmod(i, 7)
        fill = t["main"] if i in ACTIVE else t["bar"]
        body.append(f'<rect x="{gx + c * (cell + gap)}" y="{gy + r * (cell + gap)}" width="{cell}" height="{cell}" rx="6" fill="{fill}"/>')
    cap = "3B of 35B active per token"
    grid_w = 7 * cell + 6 * gap
    body.append(g.text(cap, "regular", gx + grid_w / 2 - len(cap) * 0.6 * 16 / 2, gy + 5 * (cell + gap) + 26, 16, P(t["muted"])))
    defs = (f'<linearGradient id="qwin" x1="0" x2="46.25" y1="0" y2="0" gradientUnits="userSpaceOnUse"><stop offset="0" '
            f'stop-color="{t["hi"]}" stop-opacity="0"/><stop offset="1" stop-color="{t["hi"]}"/></linearGradient>' + "".join(g.defs))
    return svg_open(W, H, TITLE, DESC) + f"<defs>{defs}</defs>" + "".join(body) + "</svg>\n"


def main():
    ap = argparse.ArgumentParser(description="Render the README's Qwen 4 launch banner (two SVG files)")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "assets")
    a = ap.parse_args()
    glyphs = json.loads((ASSETS / "geist-mono.json").read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        f = a.out / f"qwen4-banner-{theme}.svg"
        f.write_text(banner(glyphs, theme), encoding="utf-8")
        print("wrote", f)


if __name__ == "__main__":
    main()
