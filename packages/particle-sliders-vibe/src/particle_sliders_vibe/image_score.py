"""Native-resolution drawing-quality measurements for matched scenes."""
from io import BytesIO

from PIL import Image

URL = "https://api.nano-gpt.com/api/v1/decisions"
MODEL = "inception/mercury-decide"
# Four 256-pixel tiles cover a 512-pixel image exactly. Every image is read the same way:
# the reader refuses a PNG above about 180 KB, and tiles of this size stay under it.
TILE = 256
# A larger tile would have to be read as four smaller native pieces, which reads more leniently.
TILE_BYTES = 170_000
PIECE = 160
# Quality falls from one at the OFF image's own reading to zero this far above it.
SPAN = 0.30
STATE = "This is an unscaled crop from an anime illustration."
QUESTIONS = {
    "broken_drawing": {
        "type": "score",
        "instructions": (
            "How cleanly is this crop drawn? A finished drawing has continuous outlines, smooth deliberate "
            "shading and shapes that read as real things such as fabric, armor, skin, hair, walls or sky. A "
            "broken drawing shatters into jagged shards or facets with no meaning, has stray streaks of "
            "color, a smeared, missing or mask-like face, or smears forms together. Plain flat areas, and "
            "deliberate sharp designs such as spikes on armor, are fine when their outlines are clean."
        ),
        "criteria": [
            "Cleanly drawn throughout",
            "Mostly clean with a small jagged or smeared spot",
            "Noticeable shards, streaks or smears in part of the crop",
            "Shards, streaks or smears across most of the crop",
            "Fragments only; nothing is drawn properly",
        ],
    }
}


def _png(picture, box):
    buffer = BytesIO()
    picture.crop(box).save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def tiles(path, size=TILE):
    """Cover the image with native tiles, each a list of PNG pieces. Pixels are never resampled."""
    with Image.open(path) as source:
        picture = source.convert("RGB")
    width, height = picture.size
    if min(width, height) < size:
        raise ValueError("Image is smaller than one native tile")
    out = []
    for top in sorted({min(y, height - size) for y in range(0, height, size)}):
        for left in sorted({min(x, width - size) for x in range(0, width, size)}):
            whole = _png(picture, (left, top, left + size, top + size))
            if len(whole) <= TILE_BYTES:
                out.append([whole])
                continue
            out.append([_png(picture, (x, y, x + PIECE, y + PIECE))
                        for y in (top, top + size - PIECE) for x in (left, left + size - PIECE)])
    return out
