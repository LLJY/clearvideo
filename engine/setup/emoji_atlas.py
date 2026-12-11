#!/usr/bin/env python3
"""Build reactions.atlas from Noto Color Emoji; no image assets belong in the checkout.

CVRA v1, little endian: <4s6I> magic, version=1, flags=1 (premultiplied
sRGB RGBA8), width=512, height=128, glyph_count=4, FNV-1a32(payload).
Payload: four <5I> entries (id,x,y,w,h), then tightly packed RGBA8 rows.
IDs 0..3 are thumbs up, thumbs down, balloon, heart; each cell is 128².
Checksum covers the table and pixels, not the header. Native CBDT strike
109 is rendered with embedded_color, centred without resampling.
"""
import argparse
import struct
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

GLYPHS = ("\U0001f44d", "\U0001f44e", "\U0001f388", "\u2764\ufe0f")
HEADER = struct.Struct("<4s6I")
CELL = 128


def checksum(data):
    value = 2166136261
    for byte in data:
        value = ((value ^ byte) * 16777619) & 0xffffffff
    return value


def generate(path):
    font_path = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "Noto Color Emoji"], text=True).strip()
    font = ImageFont.truetype(font_path, 109)
    atlas = Image.new("RGBA", (4 * CELL, CELL))
    draw = ImageDraw.Draw(atlas)
    table = bytearray()
    for i, glyph in enumerate(GLYPHS):
        left, top, right, bottom = draw.textbbox((0, 0), glyph, font=font, embedded_color=True)
        # CBDT's advance includes side bearings; centre the actual ink, not the 136px advance.
        tile = Image.new("RGBA", (right - left, bottom - top))
        ImageDraw.Draw(tile).text((-left, -top), glyph, font=font, embedded_color=True)
        bounds = tile.getbbox()
        if bounds is None:
            raise ValueError(f"Noto Color Emoji has no ink for glyph {i}")
        tile = tile.crop(bounds)
        if max(tile.size) > CELL:
            raise ValueError("Noto Color Emoji native strike exceeds the atlas cell")
        atlas.paste(tile, (i * CELL + (CELL - tile.width) // 2, (CELL - tile.height) // 2))
        table.extend(struct.pack("<5I", i, i * CELL, 0, CELL, CELL))
    rgba = bytearray(atlas.tobytes())
    for i in range(0, len(rgba), 4):
        alpha = rgba[i + 3]
        for c in range(3):
            rgba[i + c] = (rgba[i + c] * alpha + 127) // 255
    payload = table + rgba
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(HEADER.pack(b"CVRA", 1, 1, 512, 128, 4, checksum(payload)) + payload)
    print(f"{path}: {path.stat().st_size} bytes, {font_path}, premultiplied RGBA8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path,
                        default=Path.home() / ".cache/clearvideo/reactions.atlas")
    generate(parser.parse_args().output)
