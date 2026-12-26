from PIL import Image, ImageFile
from app.core.errors import AppError


ALLOWED_MIMES = {
    "image/jpeg": {"JPEG", "MPO"},
    "image/png": {"PNG"},
    "image/webp": {"WEBP"},
}
ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP"}

MAX_SIDE = 16384
MAX_PIXELS = 50_000_000
MAX_SAMPLES = 128 * 1024 * 1024

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = False


def decode(file, mime: str) -> Image.Image:

    try:
        file.seek(0)

        try:
            img = Image.open(file)
        except Exception:
            raise AppError(422, "invalid_image") from None

        format = img.format

        if format not in ALLOWED_FORMATS:
            raise AppError(415, "unsupported_media_type") # Нет в списке допустимых форматов
        if format not in ALLOWED_MIMES[mime]:
            raise AppError(422, "invalid_image")          # MIME и содержимое не совпадают
        if getattr(img, "n_frames", 1) != 1:
            raise AppError(422, "invalid_image")          # Несколько кадров, а не единичное изображение

        width, height = img.size

        if any((
            width < 1, height < 1,
            width > MAX_SIDE, height > MAX_SIDE,
            width * height > MAX_PIXELS,
            width * height * len(img.getbands()) > MAX_SAMPLES
        )):
            raise AppError(422, "invalid_image")          # Неверный формат изображения

        img.load()
        return img.convert("RGB")

    except AppError:
        raise
    except MemoryError:
        raise
    except Exception:
        raise AppError(422, "invalid_image") from None