"""Header checks and sizes for --vision-max-pixels: which images pass through, which exceed the cap, the scaled size."""
from __future__ import annotations

import math


def passthrough_format(data: bytes) -> str | None:
    """The decoder's native format matching `data`'s header, or None."""
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if data[:2] == b"BM":
        return "BMP"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    return None


def exceeds_pixel_cap(data: bytes, fmt: str, max_pixels: int) -> bool:
    """Header-only check whether a native-format image exceeds `max_pixels` without decoding pixels.
    A decompression bomb returns True so _converted refuses it before loading pixels; a corrupt header returns
    False so the decoder reports its own error."""
    try:
        import io
        from PIL import Image
    except ImportError:
        raise ValueError("resizing images (--vision-max-pixels) needs Pillow "
                         "(python -m pip install pillow)") from None
    try:
        with Image.open(io.BytesIO(data), formats=[fmt]) as im:
            return im.width * im.height > max_pixels
    except Image.DecompressionBombError:
        return True
    except Exception:  # noqa: BLE001 - corrupt native header: leave to the decoder's own error
        return False


def scaled_size(width: int, height: int, max_pixels: int) -> tuple[int, int]:
    """Aspect-preserving dimensions within `max_pixels` without upscaling."""
    scale = math.sqrt(max_pixels / (width * height))
    nw = max(1, min(width, int(width * scale)))
    nh = max(1, min(height, int(height * scale)))
    if nw * nh > max_pixels:
        if nw >= nh:
            nw = max(1, max_pixels // nh)
        else:
            nh = max(1, max_pixels // nw)
    return nw, nh
