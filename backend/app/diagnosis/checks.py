import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 10 * 1024 * 1024
MIN_SIDE = 224
MAX_PIXELS = 50_000_000
DARK_BELOW = 35.0
BLURRY_BELOW = 25.0


class InvalidImage(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def load_image(data: bytes) -> Image.Image:
    if not data:
        raise InvalidImage("empty_file", "the file is empty")
    if len(data) > MAX_BYTES:
        raise InvalidImage("too_large", "the file is larger than 10 MB")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ("JPEG", "PNG"):
            raise InvalidImage("wrong_format", "only JPEG and PNG photos are accepted")
        if img.width * img.height > MAX_PIXELS:
            raise InvalidImage("too_large", "the photo has more than 50 megapixels")
        img.load()
        img = ImageOps.exif_transpose(img).convert("RGB")
    except InvalidImage:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError,
            ValueError) as e:
        raise InvalidImage("broken_file", "the photo is broken or is not an image") from e
    if min(img.size) < MIN_SIDE:
        raise InvalidImage("too_small", f"the photo is smaller than {MIN_SIDE}x{MIN_SIDE} pixels")
    return img


def brightness_and_sharpness(img: Image.Image) -> tuple[float, float]:
    scale = 256 / min(img.size)
    small = img.convert("L").resize((max(256, round(img.width * scale)),
                                     max(256, round(img.height * scale))), Image.BILINEAR)
    g = np.asarray(small, dtype=np.float32)
    laplacian = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(g.mean()), float(laplacian.var())


def quality_problem(img: Image.Image) -> str | None:
    light, sharp = brightness_and_sharpness(img)
    if light < DARK_BELOW:
        return "dark"
    if sharp < BLURRY_BELOW:
        return "blurry"
    return None
