#!/usr/bin/python3
"""ClearVideo background images: any common picture format to the engine's one canonical file, `.cvbg`.

    offset 0  b"CVBG"
           4  u16 LE version = 1
           6  u16 LE flags = 0
           8  u32 LE width  = 1920
          12  u32 LE height = 1080
          16  width * height * 4 bytes RGBA8, sRGB-encoded, A = 255, rows top to bottom, no padding

The picture is turned upright (EXIF orientation; HEIF and JPEG XL carry their own, which their decoders apply),
converted to sRGB (its ICC profile, or its CICP colour description), flattened over white where it is transparent,
scaled to fill 1920x1080 and centre-cropped. The result is $XDG_DATA_HOME/clearvideo/backgrounds/<first 16 hex
digits of the sha256 of the source bytes>.cvbg, written atomically, next to a 64x36 PNG thumbnail whose iTXt "Title"
holds the source's file name (the tray's list of recent backgrounds). The same source always gives the same file;
the directory keeps the RECENT_LIMIT most recently used.

A picture of more than MAX_PIXELS is refused from its header, before anything decodes it. The external decoders run
within one deadline per picture and with limits on their memory and on the files they write; the command line caps
its own memory too (Pillow decodes in it). An SVG is rendered from its own bytes alone, so it cannot pull in the
files beside it or anything from the network.

The tray runs this file as a separate process, so a decoder's memory, crash or hang never reaches the tray:

    python3 tray/cvbg.py IMAGE...    convert; prints one .cvbg path per image, errors on stderr, exit 1 on any
    python3 tray/cvbg.py --formats   which formats this machine can read, and with what

Pillow is imported only for a conversion: the tray imports this module for its paths and helpers.
"""

import argparse
import hashlib
import io
import logging
import math
import os
import re
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import warnings
import zlib
from pathlib import Path
from typing import NamedTuple

WIDTH, HEIGHT = 1920, 1080
HEADER = struct.pack("<4sHHII", b"CVBG", 1, 0, WIDTH, HEIGHT)
FILE_SIZE = len(HEADER) + WIDTH * HEIGHT * 4
THUMB_SIZE = (64, 36)
RECENT_LIMIT = 5  # recent backgrounds kept on disk (8.3 MB each), all of them in the tray's menu
MAX_SOURCE_BYTES = 512 << 20
# Larger pictures are refused. 120 MP still takes the 108 MP photos of some phones; at that size the hungriest decoder
# (heif-dec, a 10-bit HEIC with alpha) needs 2.2 GB of address space and writes a 0.96 GB PNG.
MAX_PIXELS = 120_000_000
DECODER_TIMEOUT = 120  # seconds all the external decoder runs of one picture may take together
DECODER_MEMORY = 3 << 30  # address space of one decoder process (RLIMIT_AS)
# Address space of the converter process itself (its soft RLIMIT_AS), where Pillow decodes: the hungriest picture, a
# 120 MP 16-bit grey PNG with a colour key, needs 2.2 GiB; a 120 MP 16-bit RGBA PNG 2.0 GiB.
CONVERTER_MEMORY = 4 << 30
DECODER_FILE_SIZE = MAX_PIXELS * 8 + (64 << 20)  # one file a decoder writes (RLIMIT_FSIZE): a 16-bit RGBA PNG
DJXL_THREADS = 8  # djxl's address space grows with its threads: at MAX_PIXELS 2.6 GB with 24, 1.4 GB with 8, as fast

log = logging.getLogger("cvbg")


class ConvertError(Exception):
    """A message for the user: what is wrong with the file, or what to install."""


# ── Paths and files ───────────────────────────────────────────────────────────


def backgrounds_dir() -> Path:
    """$XDG_DATA_HOME/clearvideo/backgrounds; an unset or empty XDG_DATA_HOME means ~/.local/share."""
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "clearvideo" / "backgrounds"


def thumbnail_path(background: Path) -> Path:
    return background.with_suffix(".png")


def write_atomic(path: Path, chunks, mode: int = 0o644) -> None:
    """Atomic replace: a unique temp file in the same directory (several writers may race), fsync, rename, fsync the
    directory. A failure leaves the old file and no temp; a writer killed outright leaves its temp, which carries its
    process ID for remove_temps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=f".{os.getpid()}.tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            os.fchmod(f.fileno(), mode)  # mkstemp creates 0600
            for chunk in chunks:
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    try:  # make the rename itself durable; not every filesystem supports fsync on a directory
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def remove_temps(directory: Path, pid: int) -> None:
    """Delete the temp files that write_atomic left in `directory` when process `pid` was killed while writing."""
    for p in directory.glob(f".*.{pid}.tmp"):
        p.unlink(missing_ok=True)


def recent(directory: Path, limit: int = RECENT_LIMIT) -> list[Path]:
    """The backgrounds in `directory`, most recently used first (conversion and `touch` set the time)."""
    try:
        found = [(p.stat().st_mtime_ns, p) for p in directory.glob("*.cvbg")]
    except OSError:
        return []
    return [p for _, p in sorted(found, key=lambda t: (-t[0], t[1].name))[:limit]]


def touch(background: Path) -> None:
    """Mark a background as just used (the recent list's order)."""
    os.utime(background)


def prune(directory: Path, keep: int = RECENT_LIMIT) -> None:
    """Delete all but the `keep` most recently used backgrounds and their thumbnails."""
    kept = set(recent(directory, keep))
    for p in directory.glob("*.cvbg"):
        if p not in kept:
            thumbnail_path(p).unlink(missing_ok=True)
            p.unlink(missing_ok=True)


def is_background(path: Path) -> bool:
    """A file with a .cvbg header and size (what the engine checks before loading it)."""
    try:
        with path.open("rb") as f:
            return f.read(len(HEADER)) == HEADER and os.fstat(f.fileno()).st_size == FILE_SIZE
    except OSError:
        return False


# ── Formats ───────────────────────────────────────────────────────────────────


class Codec(NamedTuple):
    name: str  # the format, as the user knows it
    decoder: str  # what reads it
    package: str  # the pacman package that provides the decoder
    mime_types: tuple[str, ...]  # for the file chooser
    pillow: tuple[str, ...] = ()  # Pillow plugin names (the only ones it may use for this format)
    feature: str | None = None  # the Pillow feature the plugin needs
    command: str | None = None  # an external decoder
    probe: str | None = None  # the program that reads its size without decoding it


CODECS = {
    "JPEG": Codec("JPEG", "Pillow (libjpeg-turbo)", "python-pillow", ("image/jpeg",), ("JPEG", "MPO"), "jpg"),
    "PNG": Codec("PNG", "Pillow (zlib)", "python-pillow", ("image/png",), ("PNG",), "zlib"),
    "WebP": Codec("WebP", "Pillow (libwebp)", "libwebp", ("image/webp",), ("WEBP",), "webp"),
    "AVIF": Codec("AVIF", "Pillow (libavif)", "libavif", ("image/avif",), ("AVIF",), "avif"),
    "HEIF": Codec(
        "HEIC/HEIF", "heif-dec (libheif)", "libheif", ("image/heic", "image/heif"), command="heif-dec",
        probe="heif-info",
    ),
    "GIF": Codec("GIF", "Pillow", "python-pillow", ("image/gif",), ("GIF",)),
    "BMP": Codec("BMP", "Pillow", "python-pillow", ("image/bmp",), ("BMP",)),
    "TIFF": Codec("TIFF", "Pillow (libtiff)", "python-pillow", ("image/tiff",), ("TIFF",), "libtiff"),
    "JXL": Codec("JPEG XL", "djxl (libjxl)", "libjxl", ("image/jxl",), command="djxl", probe="jxlinfo"),
    "SVG": Codec(
        "SVG", "rsvg-convert (librsvg)", "librsvg", ("image/svg+xml", "image/svg+xml-compressed"),
        command="rsvg-convert",
    ),
}
MIME_TYPES = tuple(t for c in CODECS.values() for t in c.mime_types)
SUPPORTED = ", ".join(c.name for c in CODECS.values())

HEIF_BRANDS = frozenset((b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs", b"mif1", b"msf1"))


def available(codec: Codec) -> bool:
    if codec.command:
        return all(shutil.which(c) for c in (codec.command, codec.probe) if c)
    if codec.feature:
        from PIL import features

        return bool(features.check(codec.feature))
    return True


def sniff(data: bytes) -> str | None:
    """The CODECS key of a file's format, from its first bytes; None if it is none of them."""
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    if data.startswith(b"BM"):
        return "BMP"
    if data[:4] in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+"):
        return "TIFF"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WebP"
    if data.startswith(b"\xff\x0a") or data.startswith(b"\0\0\0\x0cJXL \r\n\x87\n"):
        return "JXL"
    if data[4:8] == b"ftyp":
        size = int.from_bytes(data[:4], "big")  # major brand, minor version, compatible brands
        brands = {data[8:12]} | {data[i : i + 4] for i in range(16, min(size, len(data)) - 3, 4)}
        if brands & {b"avif", b"avis"}:
            return "AVIF"
        if brands & HEIF_BRANDS:
            return "HEIF"
        return None
    head = data[:4096]
    if head.startswith(b"\x1f\x8b"):  # .svgz
        try:
            head = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(data, 4096)
        except zlib.error:
            return None
    text = head.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if text.startswith((b"<?xml", b"<svg", b"<!--", b"<!doctype svg")) and b"<svg" in text:
        return "SVG"
    return None


def webp_size(data: bytes) -> tuple[int, int] | None:
    """The canvas size in a WebP file's header (its first chunk: VP8 lossy, VP8L lossless or VP8X extended), None
    without one."""
    kind = data[12:16]
    if kind == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
        w, h = struct.unpack_from("<HH", data, 26)
        return w & 0x3FFF, h & 0x3FFF  # the top 2 bits are an upscaling hint
    if kind == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1
    if kind == b"VP8X" and len(data) >= 30:
        return int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1
    return None


# ── Colour ────────────────────────────────────────────────────────────────────

# CICP (ITU-T H.273) colour primaries, all with a D65 white point; 2 = unspecified, read as sRGB.
D65 = (0.3127, 0.3290)
BT709 = ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060))
PRIMARIES = {
    1: BT709,
    2: BT709,
    5: ((0.640, 0.330), (0.290, 0.600), (0.150, 0.060)),  # BT.601 625
    6: ((0.630, 0.340), (0.310, 0.595), (0.155, 0.070)),  # BT.601 525
    7: ((0.630, 0.340), (0.310, 0.595), (0.155, 0.070)),  # SMPTE 240M
    9: ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),  # BT.2020
    12: ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),  # Display P3
}
# CICP transfer characteristics as ICC parametric curves, type 3: Y = (aX + b)^g for X >= d, else cX.
SRGB_TRC = (2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045)
BT709_TRC = (1 / 0.45, 1 / 1.099, 0.099 / 1.099, 1 / 4.5, 0.081)
TRANSFERS = {
    1: BT709_TRC,
    2: SRGB_TRC,
    4: (2.2, 1.0, 0.0, 0.0, 0.0),
    5: (2.8, 1.0, 0.0, 0.0, 0.0),
    6: BT709_TRC,
    8: (1.0, 1.0, 0.0, 0.0, 0.0),
    13: SRGB_TRC,
    14: BT709_TRC,
    15: BT709_TRC,
}
HDR_TRANSFERS = {16: "PQ", 18: "HLG"}

ICC_D50 = (0.9642, 1.0, 0.8249)
BRADFORD = ((0.8951, 0.2664, -0.1614), (-0.7502, 1.7135, 0.0367), (0.0389, -0.0685, 1.0296))


def _mul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _apply(m, v):
    return tuple(sum(m[i][k] * v[k] for k in range(3)) for i in range(3))


def _inverse(m):
    (a, b, c), (d, e, f), (g, h, i) = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    adj = (
        (e * i - f * h, c * h - b * i, b * f - c * e),
        (f * g - d * i, a * i - c * g, c * d - a * f),
        (d * h - e * g, b * g - a * h, a * e - b * d),
    )
    return tuple(tuple(x / det for x in row) for row in adj)


def _xyz(xy):
    x, y = xy
    return (x / y, 1.0, (1 - x - y) / y)


def rgb_profile(description: str, primaries, trc, white=D65) -> bytes:
    """An ICC v4 matrix/TRC display profile: RGB `primaries` (xy) with `white`, one parametric curve (type 3) for
    the three channels. The colorants are Bradford-adapted to the D50 connection space, as ICC requires."""
    columns = [_xyz(p) for p in primaries]
    m = tuple(tuple(columns[j][i] for j in range(3)) for i in range(3))
    scale = _apply(_inverse(m), _xyz(white))
    rgb_to_xyz = tuple(tuple(m[i][j] * scale[j] for j in range(3)) for i in range(3))
    cone_src, cone_dst = _apply(BRADFORD, _xyz(white)), _apply(BRADFORD, ICC_D50)
    gain = tuple(tuple(cone_dst[i] / cone_src[i] if i == j else 0.0 for j in range(3)) for i in range(3))
    chad = _mul(_inverse(BRADFORD), _mul(gain, BRADFORD))
    colorants = _mul(chad, rgb_to_xyz)

    def s15(values):
        return b"".join(struct.pack(">i", round(v * 65536)) for v in values)

    def mluc(text):
        s = text.encode("utf-16-be")
        return b"mluc" + bytes(4) + struct.pack(">II2s2sII", 1, 12, b"en", b"US", len(s), 28) + s

    curve = b"para" + bytes(4) + struct.pack(">HH", 3, 0) + s15(trc)
    tags = [
        (b"desc", mluc(description)),
        (b"cprt", mluc("No copyright, use freely")),
        (b"wtpt", b"XYZ " + bytes(4) + s15(ICC_D50)),
        (b"chad", b"sf32" + bytes(4) + s15(v for row in chad for v in row)),
        (b"rXYZ", b"XYZ " + bytes(4) + s15(row[0] for row in colorants)),
        (b"gXYZ", b"XYZ " + bytes(4) + s15(row[1] for row in colorants)),
        (b"bXYZ", b"XYZ " + bytes(4) + s15(row[2] for row in colorants)),
        (b"rTRC", curve),
        (b"gTRC", curve),
        (b"bTRC", curve),
    ]
    table, data, offsets = [], b"", {}
    start = 128 + 4 + 12 * len(tags)
    for signature, body in tags:
        if body not in offsets:  # the three curves share one copy
            offsets[body] = start + len(data)
            data += body + bytes(-len(body) % 4)
        table.append(struct.pack(">4sII", signature, offsets[body], len(body)))
    # size, CMM, version 4.3, class, colour space, connection space, date, magic, platform, flags, manufacturer,
    # model, attributes, rendering intent; then the illuminant, creator, profile ID and reserved bytes.
    header = struct.pack(
        ">I4sI4s4s4s6H4s4IQI", start + len(data), b"lcms", 0x04300000, b"mntr", b"RGB ", b"XYZ ",
        2026, 1, 1, 0, 0, 0, b"acsp", 0, 0, 0, 0, 0, 0,
    )
    header += s15(ICC_D50) + bytes(4 + 16 + 28)
    return header + struct.pack(">I", len(tags)) + b"".join(table) + data


def cicp_profile(primaries: int, transfer: int) -> bytes | None:
    """The ICC profile of a CICP colour description; None for sRGB itself or one this does not know (read as
    sRGB). HDR transfers are an error: they need tone mapping."""
    if transfer in HDR_TRANSFERS:
        raise ConvertError(f"HDR images ({HDR_TRANSFERS[transfer]}) are not supported; use an SDR version")
    p, t = PRIMARIES.get(primaries), TRANSFERS.get(transfer)
    if p is None or t is None:
        log.warning("unknown colour description (primaries %d, transfer %d), read as sRGB", primaries, transfer)
        return None
    if p is BT709 and t is SRGB_TRC:
        return None
    return rgb_profile(f"CICP {primaries}/{transfer}", p, t)


def _boxes(data: bytes, start: int, end: int):
    """(type, payload start, end) of the ISOBMFF boxes in data[start:end]."""
    while start + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, start)
        head = 8
        if size == 1 and start + 16 <= end:
            size, head = struct.unpack_from(">Q", data, start + 8)[0], 16
        elif size == 0:
            size = end - start
        if size < head or start + size > end:
            return
        yield kind, start + head, start + size
        start += size


def heif_nclx(data: bytes) -> tuple[int, int] | None:
    """(primaries, transfer) of the first nclx colour property of a HEIF/AVIF file, None without one. The items of
    one picture (grid, tiles) share it; a file whose primary image has an ICC profile is read with that instead."""
    start, end = 0, len(data)
    for name, skip in ((b"meta", 4), (b"iprp", 0), (b"ipco", 0)):  # meta is a full box: version and flags first
        found = next(((s + skip, e) for kind, s, e in _boxes(data, start, end) if kind == name), None)
        if found is None:
            return None
        start, end = found
    for kind, s, e in _boxes(data, start, end):
        if kind == b"colr" and data[s : s + 4] == b"nclx" and e - s >= 8:
            return struct.unpack_from(">HH", data, s + 4)
    return None


def _png_chunks(data: bytes):
    """(type, data start, end) of a PNG's chunks, in order."""
    pos = 8
    while pos + 8 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, pos)
        yield kind, pos + 8, pos + 8 + length
        pos += 12 + length


def png_cicp(data: bytes) -> tuple[int, int] | None:
    """(primaries, transfer) of a PNG's cICP chunk (it comes before the image data), None without one."""
    for kind, start, end in _png_chunks(data):
        if kind == b"IDAT":
            return None
        if kind == b"cICP" and end - start >= 2:
            return data[start], data[start + 1]
    return None


def thumbnail_title(background: Path) -> str | None:
    """The source file name stored in a background's thumbnail (an uncompressed iTXt "Title", UTF-8: GdkPixbuf
    reads only Latin-1 tEXt), None if there is none."""
    try:
        data = thumbnail_path(background).read_bytes()
    except OSError:
        return None
    for kind, start, end in _png_chunks(data):
        # keyword, NUL, compression flag 0, method, language tag, NUL, translated keyword, NUL, text
        if kind == b"iTXt" and data.startswith(b"Title\0\0", start):
            fields = data[start + 8 : end].split(b"\0", 2)
            return fields[2].decode("utf-8", "replace") if len(fields) == 3 else None
    return None


# ── Decoding ──────────────────────────────────────────────────────────────────


class Decoded(NamedTuple):
    image: object  # a PIL.Image.Image (Pillow is imported lazily)
    upright: bool  # the decoder applied the orientation already; EXIF must not rotate it again
    profile: bytes | None  # the ICC profile to convert from (None: sRGB)


def _too_large() -> ConvertError:
    return ConvertError(f"the picture is larger than {MAX_PIXELS / 1e6:g} megapixels")


def _check_pixels(pixels: float) -> None:
    if pixels > MAX_PIXELS:
        raise _too_large()


def _pillow(data: bytes, codec: Codec):
    from PIL import ExifTags, Image

    if "WEBP" in codec.pillow and (size := webp_size(data)):
        _check_pixels(size[0] * size[1])  # libwebp allocates the canvas as Pillow opens the file, before Pillow checks
    im = Image.open(io.BytesIO(data), formats=codec.pillow)  # the header only; it refuses more than MAX_PIXELS
    if im.format in ("JPEG", "MPO"):
        # Decode at 1/2, 1/4 or 1/8 scale when that still covers the output: a 48 MP photo then costs 3 MP.
        w, h = im.size
        turned = im.getexif().get(ExifTags.Base.Orientation, 1) in (5, 6, 7, 8)
        scale = max(WIDTH / (h if turned else w), HEIGHT / (w if turned else h))
        if scale < 1:
            im.draft(None, (math.ceil(w * scale), math.ceil(h * scale)))
    im.load()  # TIFF applies its orientation here and drops the tag
    return im


def _within(value: int, limit: int) -> int:
    """`value`, or the resource limit `limit` if that is lower."""
    return value if limit == resource.RLIM_INFINITY else min(value, limit)


def _limit_decoder() -> None:
    """A decoder's preexec_fn: caps its address space (an allocation beyond it fails) and each file it writes (beyond
    it, SIGXFSZ), and turns off core dumps. A lower hard limit the converter inherited stays."""
    for res, value in (
        (resource.RLIMIT_AS, DECODER_MEMORY),
        (resource.RLIMIT_FSIZE, DECODER_FILE_SIZE),
        (resource.RLIMIT_CORE, 0),
    ):
        value = _within(value, resource.getrlimit(res)[1])
        resource.setrlimit(res, (value, value))


def _run(cmd: list[str], deadline: float, stdin: bytes | None = None) -> str:
    """Runs one decoder program within the picture's decoding deadline and the decoder limits; its standard output."""
    try:
        r = subprocess.run(
            cmd,
            input=stdin,
            capture_output=True,
            timeout=max(deadline - time.monotonic(), 0),
            preexec_fn=_limit_decoder,
        )
    except subprocess.TimeoutExpired:
        raise ConvertError(f"decoding took longer than {DECODER_TIMEOUT} s") from None
    if r.returncode != 0:
        lines = [ln.strip() for ln in (r.stderr or r.stdout).decode(errors="replace").splitlines() if ln.strip()]
        why = lines[-1] if lines else signal.strsignal(-r.returncode) if r.returncode < 0 else f"exit {r.returncode}"
        raise ConvertError(f"{cmd[0]} cannot read it ({why})")
    return r.stdout.decode(errors="replace")


def _open_png(path: Path):
    from PIL import Image

    im = Image.open(path, formats=("PNG",))
    im.load()
    return im


def _heif(src: Path, data: bytes, codec: Codec, tmp: Path, deadline: float):
    """heif-dec writes every top-level image (out-1.png, out-2.png, ...; the first one is used), so together they
    must fit MAX_PIXELS; heif-info lists them from the file's boxes."""
    info = _run([codec.probe, str(src)], deadline)
    _check_pixels(sum(int(w) * int(h) for w, h in re.findall(r"^image: (\d+)x(\d+)", info, re.M)))
    out = tmp / "out.png"
    _run([codec.command, "--quiet", "--png-compression-level", "0", str(src), str(out)], deadline)
    if not out.exists():
        out = tmp / "out-1.png"
    return _open_png(out)


def _jxl(src: Path, data: bytes, codec: Codec, tmp: Path, deadline: float):
    """djxl decodes every frame of an animation (they all land in the PNG), so frames x size must fit MAX_PIXELS;
    jxlinfo reads both from the headers."""
    info = _run([codec.probe, str(src)], deadline)
    w, h = map(int, re.search(r"^JPEG XL (?:image|animation), (\d+)x(\d+)", info, re.M).groups())
    _check_pixels(w * h * max(1, len(re.findall(r"^Frame:", info, re.M))))
    out = tmp / "out.png"
    cmd = [codec.command, str(src), str(out), "--bits_per_sample=8", f"--num_threads={DJXL_THREADS}", "--quiet"]
    _run(cmd, deadline)
    return _open_png(out)


def _svg(src: Path, data: bytes, codec: Codec, tmp: Path, deadline: float):
    """Rendered from its bytes on stdin: without a location of its own, librsvg resolves no reference but data: URLs,
    so no file beside it and nothing from the network gets in, and all of the picture is in the hash. Both runs
    render at most the output size, whatever size the drawing declares: once to fit (its aspect ratio), then to cover
    the page, centred."""
    fit = tmp / "fit.png"
    _run([codec.command, "-w", str(WIDTH), "-h", str(HEIGHT), "-a", "-o", str(fit), "-"], deadline, data)
    w, h = _open_png(fit).size
    scale = max(WIDTH / w, HEIGHT / h)
    cw, ch = w * scale, h * scale
    out = tmp / "out.png"
    cmd = [codec.command, f"--page-width={WIDTH}", f"--page-height={HEIGHT}", f"--width={cw:.3f}"]
    cmd += [f"--height={ch:.3f}", f"--left={(WIDTH - cw) / 2:.3f}", f"--top={(HEIGHT - ch) / 2:.3f}", "-a"]
    _run(cmd + ["-o", str(out), "-"], deadline, data)
    return _open_png(out)


EXTERNAL = {"HEIF": _heif, "JXL": _jxl, "SVG": _svg}


def decode(src: Path, data: bytes, key: str) -> Decoded:
    """The picture in `data` (the bytes of `src`), with the colour profile it is to be read in."""
    from PIL import Image

    codec = CODECS[key]
    if not available(codec):
        what = codec.command or f"Pillow with {codec.package}"
        raise ConvertError(f"{codec.name} needs {what}: install it with `sudo pacman -S {codec.package}`")
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS  # Pillow checks it as it opens a file, from the header,
    warnings.filterwarnings("error", category=Image.DecompressionBombWarning)  # but only warns up to twice that
    try:
        if codec.command:
            deadline = time.monotonic() + DECODER_TIMEOUT
            with tempfile.TemporaryDirectory(prefix="cvbg.") as tmp:
                im = EXTERNAL[key](src, data, codec, Path(tmp), deadline)
        else:
            im = _pillow(data, codec)
    except (ConvertError, MemoryError):
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise _too_large() from None
    except Exception as e:  # anything a decoder raises on a damaged file
        detail = str(e) or type(e).__name__
        raise ConvertError(f"cannot read this {codec.name} file, it may be damaged ({detail})") from None

    # A PNG's cICP overrides its ICC profile (PNG 3rd edition); in HEIF and AVIF, an ICC profile wins over nclx.
    if key == "PNG" and (cicp := png_cicp(data)):
        profile = cicp_profile(*cicp)
    elif icc := im.info.get("icc_profile"):
        profile = icc
    elif key in ("AVIF", "HEIF") and (nclx := heif_nclx(data)):
        profile = cicp_profile(*nclx)
    else:
        profile = None
    return Decoded(im, upright=codec.command is not None, profile=profile)


# ── Conversion ────────────────────────────────────────────────────────────────


def _grey8(im):
    """A grey picture of more than 8 bits as mode L, rounded: 16-bit 0..65535 (modes I;16*, and I, which Pillow also
    uses for 16-bit samples) or float 0..1 (F). A 16-bit colour key turns white, compared before the scaling."""
    from PIL import ImageMath

    deep = im if im.mode in ("I", "F") else im.convert("I")  # point() maps these two only
    scale = 255 if im.mode == "F" else 1 / 257
    out = deep.point(lambda v: v * scale + 0.5).convert("L")
    out.info.pop("transparency", None)  # composited below: kept, a key of 255 would turn the white transparent again
    if "transparency" in im.info:
        key = im.info["transparency"]
        out.paste(255, mask=ImageMath.lambda_eval(lambda a: a["equal"](a["im"], key) * 255, im=deep).convert("L"))
    return out


def flatten(im):
    """Mode L, RGB or CMYK of 8 bits, transparency (an alpha channel, or a colour key: PNG tRNS) composited over
    white. Done in the file's own colour space, before the profile is applied: white is white in every RGB and grey
    profile."""
    from PIL import Image

    if im.mode in ("I", "F") or im.mode.startswith("I;16"):
        return _grey8(im)
    if not im.has_transparency_data:
        if im.mode in ("L", "RGB", "CMYK"):
            return im
        try:
            return im.convert("L" if im.mode == "1" else "RGB")
        except ValueError:  # LAB, HSV
            raise ConvertError(f"its pixel format ({im.mode}) is not supported") from None
    grey = im.mode in ("1", "L", "LA", "La")
    im = im.convert("LA" if grey else "RGBA")
    out = Image.new("L" if grey else "RGB", im.size, "white")
    out.paste(im.convert(out.mode), mask=im.getchannel("A"))
    return out


def cover(im):
    """Scaled to fill WIDTH x HEIGHT and centre-cropped, in one resampling."""
    from PIL import Image

    w, h = im.size
    if (w, h) == (WIDTH, HEIGHT):
        return im
    scale = max(WIDTH / w, HEIGHT / h)
    cw, ch = WIDTH / scale, HEIGHT / scale
    left, top = (w - cw) / 2, (h - ch) / 2
    return im.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS, box=(left, top, left + cw, top + ch))


def to_srgb(im, profile: bytes | None):
    """RGB in sRGB, from `profile` (an RGB, grey or CMYK ICC profile matching the mode) or as is."""
    from PIL import ImageCms

    if profile is not None:
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            return ImageCms.profileToProfile(im, src, ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (OSError, ImageCms.PyCMSError) as e:  # a damaged profile, or one that does not fit the mode
            log.warning("ignoring the colour profile, reading the picture as sRGB: %s", e)
    return im.convert("RGB")


def render(decoded: Decoded):
    """The 1920x1080 sRGB RGB image of a decoded picture."""
    from PIL import ImageOps

    if not decoded.upright:
        ImageOps.exif_transpose(decoded.image, in_place=True)  # without a copy of an upright picture
    return to_srgb(cover(flatten(decoded.image)), decoded.profile)


def convert(src: Path, directory: Path | None = None) -> Path:
    """The .cvbg of the picture at `src`; reused (and marked as used) if this source was converted before."""
    from PIL import Image, PngImagePlugin

    directory = directory or backgrounds_dir()
    try:
        with src.open("rb") as f:
            if os.fstat(f.fileno()).st_size > MAX_SOURCE_BYTES:
                raise ConvertError(f"the file is larger than {MAX_SOURCE_BYTES >> 20} MB")
            data = f.read()
    except OSError as e:
        raise ConvertError(e.strerror or str(e)) from None
    out = directory / f"{hashlib.sha256(data).hexdigest()[:16]}.cvbg"
    if is_background(out):
        touch(out)
        return out
    key = sniff(data)
    if key is None:
        raise ConvertError(f"not a picture format ClearVideo reads ({SUPPORTED})")
    im = render(decode(src, data, key))

    name = os.fsencode(src.name).decode("utf-8", "replace")
    meta = PngImagePlugin.PngInfo()
    meta.add_itxt("Title", name)
    thumb = io.BytesIO()
    im.resize(THUMB_SIZE, Image.Resampling.LANCZOS).save(thumb, "PNG", pnginfo=meta)
    write_atomic(thumbnail_path(out), (thumb.getbuffer(),))  # first: a .cvbg on disk always has its thumbnail
    write_atomic(out, (HEADER, im.convert("RGBA").tobytes()))
    prune(directory)
    return out


# ── Command line ──────────────────────────────────────────────────────────────


def format_table() -> str:
    rows = [("Format", "Decoder", "Package", "Here")]
    rows += [(c.name, c.decoder, c.package, "yes" if available(c) else "no") for c in CODECS.values()]
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    return "\n".join("  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip() for r in rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Convert pictures into ClearVideo backgrounds (.cvbg).")
    ap.add_argument("images", nargs="*", type=Path, help="pictures to convert")
    ap.add_argument("--formats", action="store_true", help="list the formats this machine can read")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    if args.formats:
        print(format_table())
        return 0
    if not args.images:
        ap.error("no image given")
    failed = False
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)  # Pillow decodes here; each decoder sets its own limit
    resource.setrlimit(resource.RLIMIT_AS, (_within(CONVERTER_MEMORY, soft), hard))
    for src in args.images:
        try:
            print(convert(src), flush=True)
        except ConvertError as e:
            print(f"{src.name}: {e}", file=sys.stderr)
            failed = True
        except MemoryError:
            gib = CONVERTER_MEMORY / (1 << 30)
            print(f"{src.name}: converting it needs more than {gib:g} GiB of memory", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
