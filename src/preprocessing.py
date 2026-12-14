"""Image validation and preprocessing.

Inference transform mirrors the evaluation transform from notebook cell 9
(also used for the test loader and in the notebook's own single-image
prediction, cell 39)::

    transforms.Resize((224, 224))
    transforms.ToTensor()
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

Random augmentation from ``train_transform_robust`` is NOT applied at
inference. Normalisation is (0.5, 0.5, 0.5) / (0.5, 0.5, 0.5) -- not the
ImageNet statistics -- because that is what the notebook used.
"""

from __future__ import annotations

import io

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

NORM_MEAN = (0.5, 0.5, 0.5)
NORM_STD = (0.5, 0.5, 0.5)

ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png", "webp")
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "MPO"}  # MPO = multi-picture JPEG from phones
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PIXELS = 40_000_000           # reject decompression-bomb sized images
MIN_SIDE = 16

# Make Pillow raise (instead of warn) on absurdly large images.
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class ImageValidationError(ValueError):
    """Raised with a user-friendly message when an upload is not usable."""


def build_inference_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ]
    )


def load_image_from_bytes(data: bytes) -> Image.Image:
    """Decode, validate, EXIF-orient and RGB-convert an uploaded image."""
    if not data:
        raise ImageValidationError("The uploaded file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ImageValidationError(
            f"The file is too large ({len(data) / 1_048_576:.1f} MB). "
            f"Maximum allowed size is {MAX_FILE_BYTES // 1_048_576} MB."
        )

    # Pass 1: integrity check (verify() invalidates the image object).
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            probe.verify()
    except Image.DecompressionBombError:
        raise ImageValidationError("The image resolution is too large to process safely.")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise ImageValidationError("The file is not a valid image or is corrupted.")

    if fmt not in ALLOWED_FORMATS:
        raise ImageValidationError(
            f"Unsupported image format '{fmt}'. Please upload JPG, JPEG, PNG or WEBP."
        )

    # Pass 2: full decode.
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Image.DecompressionBombError:
        raise ImageValidationError("The image resolution is too large to process safely.")
    except (OSError, SyntaxError, ValueError):
        raise ImageValidationError("The image could not be decoded; it may be truncated or corrupted.")

    w, h = img.size
    if w < MIN_SIDE or h < MIN_SIDE:
        raise ImageValidationError(f"The image is too small ({w}x{h}). Please upload a larger photo.")

    img = ImageOps.exif_transpose(img)  # respect camera orientation
    # Same colour conversion as the notebook dataset: Image.open(...).convert('RGB').
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def preprocess(img: Image.Image, img_size: int = 224) -> torch.Tensor:
    """Return a ``[1, 3, img_size, img_size]`` float tensor."""
    tensor = build_inference_transform(img_size)(img).unsqueeze(0)
    expected = (1, 3, img_size, img_size)
    if tuple(tensor.shape) != expected:
        raise ImageValidationError(
            f"Preprocessed tensor has shape {tuple(tensor.shape)}, expected {expected}."
        )
    return tensor
