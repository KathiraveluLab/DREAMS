import logging

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


def open_upright(source) -> Image.Image:
    """Open an image as RGB with its EXIF orientation applied.

    Phones often store a photo sideways and record the rotation in EXIF, which
    ``Image.open`` ignores. If the EXIF data is unreadable, the photo is
    returned as stored.
    """
    with Image.open(source) as img:
        img.load()  # raise decode errors here, not inside the EXIF handling
        try:
            return ImageOps.exif_transpose(img).convert("RGB")
        except Exception as e:
            logger.warning("Could not apply EXIF orientation: %s", e)
            return img.convert("RGB")
