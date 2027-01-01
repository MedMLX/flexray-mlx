"""DICOM/raster radiograph loading, source-grid preview rendering, and mask restoration."""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pydicom
from medmlx_core.errors import InvalidInputError
from medmlx_core.images import exceeds_8_bits
from numpy.typing import NDArray
from PIL import Image, ImageOps

from flexray_mlx._types import FloatArray, IntArray, RealArray

if TYPE_CHECKING:
    from flexray_mlx._types import DicomDataset, DicomRuntime

DICOM_SUFFIXES = frozenset({".dcm", ".dicom"})
_DICOM_PREAMBLE_LENGTH = 128
_DICOM_MAGIC = b"DICM"


def is_dicom_path(path: str | Path) -> bool:
    """Return whether a path is a DICOM file by suffix or, without a suffix, DICM magic."""

    candidate = Path(path)
    if candidate.suffix.lower() in DICOM_SUFFIXES:
        return True
    if candidate.suffix or not candidate.is_file():
        return False
    try:
        with candidate.open("rb") as handle:
            handle.seek(_DICOM_PREAMBLE_LENGTH)
            return handle.read(len(_DICOM_MAGIC)) == _DICOM_MAGIC
    except OSError:
        return False


def _dicom_float(
    dataset: DicomDataset, tag: str, *, default: float, path: str | Path, reject_zero: bool = False
) -> float:
    """Read an optional numeric DICOM rescale attribute consistently."""
    raw: object = getattr(dataset, tag, None)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    if isinstance(raw, bool) or not isinstance(raw, int | float | str):
        raise ValueError(f"Invalid DICOM {tag} in {path}: {raw!r}.")
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"Invalid DICOM {tag} in {path}: {raw!r}.") from error
    if not math.isfinite(value):
        raise ValueError(f"Non-finite DICOM {tag} in {path}: {raw!r}.")
    if reject_zero and value == 0.0:
        return default
    return value


def _replace_non_finite(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Warn once and replace non-finite float64 pixels with zero."""
    finite = np.isfinite(values)
    if bool(finite.all()):
        return values
    warnings.warn(
        f"Image contains {int((~finite).sum())} non-finite pixel values; "
        "they were replaced with 0.",
        RuntimeWarning,
        stacklevel=2,
    )
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def load_dicom_grayscale(path: str | Path) -> FloatArray:
    """Read one single-frame DICOM into a 2D float32 image min-max scaled to [0, 1].

    Pixels are rescaled with ``RescaleSlope``/``RescaleIntercept`` when present
    (a missing, empty, or zero slope is treated as 1), RGB(A) is reduced to
    luma, and MONOCHROME1 is inverted. No VOI LUT or windowing is applied, so
    the full stored intensity range maps to [0, 1]. Declared multiple frames are
    rejected; without a frame count a 3D array with last dimension 3 or 4 is
    treated as color.

    Raises:
        ValueError: The file has no pixel data that pydicom can decode, or is not a
            single-frame 2D image.
    """

    dataset = cast("DicomRuntime", pydicom).dcmread(str(path))
    if "PixelData" not in dataset:
        raise ValueError(f"DICOM file has no pixel data: {path}.")
    if int(getattr(dataset, "NumberOfFrames", 1) or 1) > 1:
        raise ValueError(f"Only single-frame 2D DICOM images are supported: {path}.")
    try:
        pixels: RealArray = np.asarray(dataset.pixel_array)
    except (AttributeError, RuntimeError) as error:
        # A required image tag is missing, or no installed decoder reads the compression.
        raise ValueError(f"Cannot decode DICOM pixels in {path}: {error}") from error
    if pixels.ndim == 3 and pixels.shape[-1] in {3, 4}:
        rgb = pixels[..., :3].astype(np.float64, copy=False)
        pixels = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    if pixels.ndim != 2:
        raise ValueError(
            "Only single-frame 2D DICOM images are supported; got pixel shape "
            f"{pixels.shape} for {path}."
        )
    values = pixels.astype(np.float64, copy=False)
    slope = _dicom_float(dataset, "RescaleSlope", default=1.0, path=path, reject_zero=True)
    intercept = _dicom_float(dataset, "RescaleIntercept", default=0.0, path=path)
    values = _replace_non_finite(values * slope + intercept)
    if str(getattr(dataset, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        values = values.max() - values
    return scale_to_unit_range(values)


def scale_to_unit_range(values: RealArray) -> FloatArray:
    """Min-max scale one image into [0, 1] float32; a constant image becomes zeros."""

    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.integer):
        low, high = int(values.min()), int(values.max())
        origin = max(low, 0) + min(high, 0)
        values = values - np.asarray(origin, dtype=values.dtype)
    float_values = _replace_non_finite(np.asarray(values, dtype=np.float64))
    low = float(float_values.min())
    high = float(float_values.max())
    scaled = (
        (float_values - low) / (high - low) if high > low else np.zeros_like(float_values)
    )
    return scaled.astype(np.float32)


def scale_numpy_integer_range(
    array: RealArray, *, source_dtype: np.dtype[np.generic]
) -> FloatArray:
    """Scale an array to float32 by its source dtype (the ``zero_one`` scale mode).

    Unsigned integers of at most 16 bits divide by the dtype maximum; signed
    ones map the dtype range onto [0, 1]. Wider integers use data min-max.
    Booleans and floats are cast to float32 unchanged.
    """

    dtype = np.dtype(source_dtype)
    if np.issubdtype(dtype, np.bool_) or not np.issubdtype(dtype, np.integer):
        return np.asarray(array, dtype=np.float32)
    if dtype.itemsize > 2:
        return scale_to_unit_range(array)
    values = np.asarray(array, dtype=np.float32)
    limits = np.iinfo(cast(np.dtype[np.integer], dtype))
    if limits.min >= 0:
        return values / float(limits.max)
    return (values - float(limits.min)) / float(limits.max - limits.min)


def check_pixel_values(batch: FloatArray) -> FloatArray:
    """Replace non-finite pixels with 0 and warn; also warn on a constant sample."""

    finite = np.isfinite(batch)
    if not bool(finite.all()):
        warnings.warn(
            f"Image contains {int((~finite).sum())} non-finite pixel values; "
            "they were replaced with 0.",
            RuntimeWarning,
            stacklevel=2,
        )
        batch = np.nan_to_num(batch, nan=0.0, posinf=0.0, neginf=0.0)
    flat = batch.reshape(batch.shape[0], -1)
    if bool((flat.max(axis=1) == flat.min(axis=1)).any()):
        warnings.warn(
            "Image has no contrast (every pixel is identical).", RuntimeWarning, stacklevel=2
        )
    return batch


def _grayscale_pixels(image: Image.Image) -> RealArray:
    """Convert a Pillow image to a 2D grayscale array as upstream does.

    Applies the EXIF orientation and composites transparency over black. Modes
    ``1``, ``L``, ``F`` and the integer modes (``I``, ``I;16`` in either byte
    order) keep their values; other modes go through Pillow's ``convert("L")``.
    """
    image = ImageOps.exif_transpose(image)
    if (
        image.mode in {"RGBA", "LA", "PA"}
        or "transparency" in image.info
        or (image.palette is not None and image.palette.mode == "RGBA")
    ):
        canvas = Image.new("RGBA", image.size, (0, 0, 0, 255))
        image = Image.alpha_composite(canvas, image.convert("RGBA"))
    # Pillow's convert("L") clips the big-endian mode I;16B to 255.
    keep = image.mode in {"1", "L", "F"} or image.mode.startswith("I")
    pixels = np.array(image if keep else image.convert("L"), copy=True)
    return pixels.astype(pixels.dtype.newbyteorder("="), copy=False)


def _load_image_file(path: str | Path) -> Image.Image | FloatArray:
    """Load DICOM pixels or a detached Pillow raster image.

    Raises:
        InvalidInputError: A color image stores more than 8 bits per channel, which
            Pillow would cut to the high byte. 16-bit grayscale is accepted.
    """
    if is_dicom_path(path):
        return load_dicom_grayscale(path)
    with Image.open(path) as opened:
        grayscale = opened.mode == "F" or opened.mode.startswith("I")
        if exceeds_8_bits(opened) and not grayscale:
            raise InvalidInputError(
                f"{path} is a color image with more than 8 bits per channel; "
                "save it as 16-bit grayscale or 8-bit color"
            )
        opened.load()
        return opened.copy()


def load_grayscale_array(path: str | Path) -> RealArray:
    """Load one DICOM or Pillow radiograph as a 2D grayscale array."""
    image = _load_image_file(path)
    return _grayscale_pixels(image) if isinstance(image, Image.Image) else image


def display_image_from_array(array: RealArray) -> Image.Image:
    """Return the source radiograph as an 8-bit grayscale image on its own pixel grid.

    This is the image the exported mask overlays; it is not the model input.
    8-bit files and signed integers of 16 bits or fewer are scaled by their dtype
    range. A 16-bit unsigned image is divided by 2^k - 1 for the smallest k in
    8, 10, 12, 14 or 16 that holds its maximum, with no minimum subtraction. Wider
    integers, and floats outside [0, 1], are scaled by min-max. DICOM is min-max
    scaled on load.

    Raises:
        InvalidInputError: The image is not 2D after grayscale conversion.
    """
    if array.dtype.kind == "u" and array.dtype.itemsize == 2:
        # Divide by the full range of the smallest standard bit depth holding the data.
        peak = int(array.max())
        depth = next(bits for bits in (8, 10, 12, 14, 16) if peak <= 2**bits - 1)
        values = array.astype(np.float32) / float(2**depth - 1)
    else:
        values = scale_numpy_integer_range(array, source_dtype=array.dtype)
    if values.ndim != 2:
        raise InvalidInputError("FleXray requires a 2D radiograph")
    values = check_pixel_values(values[None, None])[0, 0]
    # Float files retain their intensity units in fxr; display those via its minmax rule.
    if np.issubdtype(array.dtype, np.floating) and (values.min() < 0 or values.max() > 1):
        values = scale_to_unit_range(values)
    return Image.fromarray(np.rint(values * 255).astype(np.uint8))


def restore_mask(
    probabilities: FloatArray,
    *,
    channel: int,
    pad_to_square: bool,
    source_size: tuple[int, int],
    threshold: float,
) -> Image.Image:
    """Threshold on the model grid, then map the decisions back to the source pixels.

    This inverts ``ImagePreprocessing.prepare``'s geometry: source pixel ``(y, x)``
    lies at ``(y + top, x + left)`` on the canvas the source was padded onto, and
    takes the model pixel whose footprint contains that pixel's center under the
    center-aligned resize, ``floor((c + 0.5) * n / canvas)``. Integer arithmetic
    keeps centers that fall exactly on a footprint boundary on the later pixel.
    Stretching the rounded ``content_box`` instead would move edges by up to half
    a model pixel along the padded axis.

    Args:
        probabilities: ``(61, H, W)`` float32 sigmoid probabilities on the model grid.
        channel: Index of the selected label in ``probabilities``.
        pad_to_square: Whether preprocessing centered the source on a square canvas.
        source_size: Source image ``(width, height)`` in pixels (Pillow order).
        threshold: Pixels with probability ``>= threshold`` are foreground.

    Returns:
        A mode ``L`` image of size ``source_size`` holding 0/1 values. Thresholding
        happens before the nearest-neighbor resize so that no new decision is
        created by interpolating probabilities.
    """

    width, height = source_size
    side = max(width, height)
    canvas_width, canvas_height = (side, side) if pad_to_square else (width, height)
    grid_height, grid_width = probabilities.shape[1:]

    def centers(size: int, canvas: int, grid: int) -> IntArray:
        offset = (canvas - size) // 2
        return ((2 * (np.arange(size, dtype=np.int64) + offset) + 1) * grid) // (2 * canvas)

    rows = centers(height, canvas_height, grid_height)
    columns = centers(width, canvas_width, grid_width)
    selected = (probabilities[channel] >= threshold).astype(np.uint8)
    return Image.fromarray(np.ascontiguousarray(selected[rows[:, None], columns]))
