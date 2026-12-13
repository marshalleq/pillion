"""Fast, low-memory image decoding to a small RGB array.

The model only ever sees a few hundred to ~1500 pixels, so decoding a 100 MP
scan at full size is wasted work. libvips' ``thumbnail`` operator uses
shrink-on-load wherever the format allows it (JPEG DCT scaling, HEIF/WebP
embedded scaling, TIFF pyramids) and otherwise streams the image through a
box-filter reduce, so even a 600 MB TIFF is decoded with a small, constant
amount of memory. Raw files are handled with LibRaw (rawpy): the embedded
JPEG preview is used when it is large enough and in colour, otherwise the raw
data is demosaiced at half size.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("VIPS_WARNING", "0")
import pyvips  # noqa: E402

# Keep libvips from spinning up its own thread pool in every worker process;
# parallelism comes from the worker pool instead.
pyvips.concurrency_set(1)
pyvips.cache_set_max(0)

RAW_EXTENSIONS = {
    ".3fr", ".ari", ".arw", ".bay", ".cr2", ".cr3", ".crw", ".dcr", ".dng", ".erf",
    ".fff", ".iiq", ".k25", ".kdc", ".mef", ".mos", ".mrw", ".nef", ".nrw", ".orf",
    ".pef", ".raf", ".raw", ".rw2", ".rwl", ".sr2", ".srf", ".srw", ".x3f",
}
VIPS_EXTENSIONS = {
    ".jpg", ".jpeg", ".jpe", ".png", ".tif", ".tiff", ".webp", ".heic", ".heif",
    ".hif", ".avif", ".gif", ".jp2", ".j2k", ".jxl", ".ppm", ".pgm", ".pbm", ".pnm", ".bmp",
}
IMAGE_EXTENSIONS = RAW_EXTENSIONS | VIPS_EXTENSIONS


@dataclass
class Decoded:
    pixels: np.ndarray  # H x W x 3 uint8, sRGB
    source: str  # how it was obtained, for logging: vips | raw-preview | raw-demosaic


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _to_rgb8(im: pyvips.Image) -> pyvips.Image:
    """Normalise any vips image to 3-band 8-bit sRGB."""
    if im.hasalpha():
        im = im.flatten(background=[255, 255, 255] if im.bands > 2 else [255])
    interp = im.interpretation
    if interp in ("cmyk", "lab", "labs", "lch", "xyz", "scrgb", "hsv"):
        im = im.colourspace("srgb")
    elif interp in ("grey16", "rgb16"):
        im = im.colourspace("srgb")
    elif im.format not in ("uchar", "char"):
        # e.g. 16-bit or float without a proper interpretation tag
        im = im.colourspace("srgb") if im.bands >= 3 else im.colourspace("b-w")
    if im.format != "uchar":
        im = im.cast("uchar")
    if im.bands == 1:
        im = im.bandjoin([im, im])
    elif im.bands == 2:
        im = im[0].bandjoin([im[0], im[0]])
    elif im.bands > 3:
        im = im[:3]
    return im


def _vips_to_numpy(im: pyvips.Image) -> np.ndarray:
    im = _to_rgb8(im)
    return np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8,
                      shape=(im.height, im.width, im.bands))


def _thumb_file(path: str, long_edge: int, unlimited: bool = False) -> pyvips.Image:
    # size="down": never upscale; thumbnail auto-rotates using EXIF orientation
    # and imports embedded ICC profiles to sRGB.
    kw = {"option_string": "unlimited"} if unlimited else {}
    return pyvips.Image.thumbnail(path, long_edge, height=long_edge, size="down", **kw)


def _load_pillow(path: str, long_edge: int) -> Decoded:
    """Fallback for formats the bundled libvips lacks (PPM/PNM, BMP, odd files)."""
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as img:
        img.draft("RGB", (long_edge, long_edge))  # JPEG DCT scaling when possible
        img = ImageOps.exif_transpose(img)
        if img.mode in ("I;16", "I;16B", "I;16L", "I"):
            img = img.point(lambda v: v / 256).convert("L")
        img = img.convert("RGB")
        img.thumbnail((long_edge, long_edge))
        return Decoded(np.asarray(img).copy(), "pillow")


def _thumb_buffer(buf: bytes, long_edge: int, no_rotate: bool = False) -> pyvips.Image:
    return pyvips.Image.thumbnail_buffer(buf, long_edge, height=long_edge, size="down",
                                         no_rotate=no_rotate)


def _is_monochrome(rgb: np.ndarray) -> bool:
    small = rgb[:: max(1, rgb.shape[0] // 64), :: max(1, rgb.shape[1] // 64)].astype(np.int16)
    chroma = np.abs(small[..., 0] - small[..., 1]) + np.abs(small[..., 1] - small[..., 2])
    return float(chroma.mean()) < 3.0


_FLIP_TO_ROT = {3: 180, 5: 270, 6: 90}


def _load_raw(path: str, long_edge: int, allow_mono_preview: bool) -> Decoded:
    import rawpy

    with rawpy.imread(path) as raw:
        flip = raw.sizes.flip
        try:
            thumb = raw.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            thumb = None
        if thumb is not None:
            if thumb.format == rawpy.ThumbFormat.JPEG:
                # LibRaw reports the camera orientation; previews usually carry none.
                im = _thumb_buffer(bytes(thumb.data), long_edge, no_rotate=True)
            else:  # bitmap preview
                arr = np.ascontiguousarray(thumb.data)
                im = pyvips.Image.new_from_memory(arr.tobytes(), arr.shape[1], arr.shape[0],
                                                  arr.shape[2] if arr.ndim == 3 else 1, "uchar")
                im = im.thumbnail_image(long_edge, height=long_edge, size="down")
            big_enough = max(im.width, im.height) >= min(long_edge, 1024) * 0.9
            if big_enough:
                if flip in _FLIP_TO_ROT:
                    # thumbnail output is sequential-access; rotation needs random
                    # access, so materialise the (small) image first.
                    im = im.copy_memory().rotate(_FLIP_TO_ROT[flip])
                rgb = _vips_to_numpy(im)
                if allow_mono_preview or not _is_monochrome(rgb):
                    return Decoded(rgb, "raw-preview")
        # Fall back to demosaicing (slower: reads and processes the whole raw).
        rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8,
                              no_auto_bright=False, user_flip=None)
    im = pyvips.Image.new_from_memory(np.ascontiguousarray(rgb).tobytes(), rgb.shape[1],
                                      rgb.shape[0], 3, "uchar")
    im = im.thumbnail_image(long_edge, height=long_edge, size="down")
    return Decoded(_vips_to_numpy(im), "raw-demosaic")


HEIF_EXTENSIONS = {".heic", ".heif", ".hif"}


def _load_heif(path: str, long_edge: int) -> Decoded:
    # libvips' prebuilt wheels ship libheif without an HEVC decoder (patents),
    # so HEIC from phones and cameras is decoded with pillow-heif, which bundles
    # libde265. AVIF stays on libvips.
    import pillow_heif

    heif = pillow_heif.open_heif(path, convert_hdr_to_8bit=True)
    img = heif.to_pillow()
    img = img.convert("RGB")
    from PIL import ImageOps

    img = ImageOps.exif_transpose(img)
    arr = np.asarray(img)
    im = pyvips.Image.new_from_memory(arr.tobytes(), arr.shape[1], arr.shape[0], 3, "uchar")
    im = im.thumbnail_image(long_edge, height=long_edge, size="down")
    return Decoded(_vips_to_numpy(im), "heif")


def load(path: str | Path, long_edge: int, allow_mono_preview: bool = False) -> Decoded:
    """Decode ``path`` so that its longest side is at most ``long_edge`` px."""
    path = str(path)
    ext = os.path.splitext(path)[1].lower()
    if ext in RAW_EXTENSIONS:
        try:
            return _load_raw(path, long_edge, allow_mono_preview)
        except Exception:
            # Some "raw" containers (e.g. DNG from scanners) are plain TIFFs vips can read.
            pass
    if ext in HEIF_EXTENSIONS:
        try:
            return _load_heif(path, long_edge)
        except ValueError:
            # Not really HEIF: some phone exports are JPEGs with a .HEIC name.
            # Fall through to libvips, which detects the format from content.
            pass
    try:
        return Decoded(_vips_to_numpy(_thumb_file(path, long_edge)), "vips")
    except pyvips.Error as first:
        msg = str(first)
        if "beyond" in msg and "limit" in msg:
            # libtiff/libpng refuse very large metadata blocks unless asked.
            try:
                return Decoded(_vips_to_numpy(_thumb_file(path, long_edge, unlimited=True)), "vips")
            except pyvips.Error:
                pass
        try:
            return _load_pillow(path, long_edge)
        except Exception:
            raise first from None


def load_bytes(data: bytes, long_edge: int) -> Decoded:
    return Decoded(_vips_to_numpy(_thumb_buffer(data, long_edge)), "vips")


def to_square(rgb: np.ndarray, size: int) -> np.ndarray:
    """Resize (stretching, as RAM++ was trained) to size x size, uint8."""
    im = pyvips.Image.new_from_memory(rgb.tobytes(), rgb.shape[1], rgb.shape[0], 3, "uchar")
    im = im.resize(size / im.width, vscale=size / im.height, kernel="linear")
    if im.width != size or im.height != size:
        im = im.embed(0, 0, size, size, extend="copy")
    return _vips_to_numpy(im)


__all__ = ["Decoded", "IMAGE_EXTENSIONS", "RAW_EXTENSIONS", "is_image", "load", "load_bytes",
           "to_square"]
